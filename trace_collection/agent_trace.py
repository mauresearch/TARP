"""
agent_trace.py -- runs ReAct-style LLM agents on local Ollama models and logs
step-level traces (latency, tokens, actions, confidence, success).

These traces are the raw material for:
  (1) training the model-conditioned remaining-work predictor, and
  (2) driving the edge-fog-cloud scheduling simulator.

Tasks
  hotpot : multi-hop QA. Tools: search[query], open[title], finish[answer]
           (offline BM25 search over a local paragraph corpus -- no internet needed)
  gsm8k  : math word problems. Tools: calculate[expression], finish[number]

Model-selection policies (which model runs each step)
  fixed  : every step uses the same model; each question is run once per model
  random : each step picks a model uniformly at random from --models
           (needed so the predictor can learn how the model chosen at step t
            changes the rest of the trajectory)

Backends
  ollama : real models via the local Ollama server (default http://localhost:11434)
  mock   : synthetic models with different skill/speed, for testing the pipeline
           without a GPU. Mock traces must NOT be used for the paper.

Examples
  python agent_trace.py --backend mock --task both --n 20 --policy fixed
  python agent_trace.py --task hotpot --n 20 --policy fixed \
        --models qwen2.5:1.5b,qwen2.5:3b,qwen2.5:7b
  python agent_trace.py --task both --n 150 --policy random --repeats 2

The run can be stopped at any time (Ctrl+C) and restarted with the same command:
finished episodes are skipped.

SPYDER: edit the settings block below and press F5. No command-line arguments needed.
"""
# ==========================================================================
#                          SETTINGS  (edit here, then press F5)
# ==========================================================================
# Which stage to run. Normally you only change this one line:
#   "mock"   -> quick test with synthetic models (no GPU, a few seconds)
#   "pilot"  -> 10 questions per task, fixed policy          (60 runs)
#   "fixed"  -> 150 questions per task, fixed policy         (900 runs)
#   "random" -> 150 questions per task, random policy x2     (600 runs)
STAGE = "pilot"

# Ollama model names (must match the names shown by "ollama list")
MODELS = ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"]

# Advanced settings -- usually leave as they are
TASK = "both"          # "hotpot", "gsm8k" or "both"
MAX_STEPS = 8          # max agent steps per question
MAX_TOKENS = 256       # max generated tokens per step
TEMPERATURE = 0.2
NUM_CTX = 4096         # context length; use 2048 if "ollama ps" shows CPU usage
OLLAMA_HOST = "http://127.0.0.1:11434"   # 127.0.0.1, not "localhost": avoids a ~2 s delay per call on Windows
OFFSET = 0             # skip the first K questions of each task
SEED = 0

STAGES = {  # backend, policy, questions per task, repeats
    "mock":   ("mock",   "fixed",  10,  1),
    "pilot":  ("ollama", "fixed",  10,  1),
    "fixed":  ("ollama", "fixed",  150, 1),
    "random": ("ollama", "random", 150, 2),
}
# ==========================================================================

import argparse
import ast
import hashlib
import json
import math
import operator
import os
import platform
import random
import re
import string
import sys
import time
from collections import Counter

try:
    import requests
except ImportError:  # only needed for the ollama backend
    requests = None

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# --------------------------------------------------------------------------
# Prompts (few-shot examples written for this project)
# --------------------------------------------------------------------------
HOTPOT_SYSTEM = """You are a research agent that answers multi-hop questions using tools.
At every turn write exactly one Thought line and one Action line, then stop.

Available actions:
  search[query]   search the document collection; returns the top matching paragraphs
  open[title]     return the full paragraph with this exact title
  finish[answer]  give the final answer (a short phrase, not a sentence)

Tips:
- Search results show only parts of each paragraph. If the answer is not visible, use open[title] on the most relevant title.
- Do not repeat a search that already failed; change the keywords or open a page.
- The final answer must be exactly what the question asks for (a name, date, place or yes/no).

Format:
Thought: <your reasoning>
Action: <one action>

After each action you will receive an Observation. Do not write Observations yourself.

Example
Question: In which town was the author of "The Old Man and the Sea" born?
Thought: I need the author of "The Old Man and the Sea" first.
Action: search[The Old Man and the Sea]
Observation: [The Old Man and the Sea] The Old Man and the Sea is a novella written by the American author Ernest Hemingway in 1951 ...
Thought: The author is Ernest Hemingway. Now I need his birthplace.
Action: open[Ernest Hemingway]
Observation: [Ernest Hemingway] Ernest Miller Hemingway was an American novelist ... He was born in Oak Park, Illinois ...
Thought: Hemingway was born in Oak Park, Illinois.
Action: finish[Oak Park, Illinois]"""

GSM8K_SYSTEM = """You are a careful math agent that solves word problems using a calculator tool.
At every turn write exactly one Thought line and one Action line, then stop.

Available actions:
  calculate[expression]  evaluate an arithmetic expression (+ - * / // % ** and parentheses)
  finish[number]         give the final numeric answer (a number only, no units)

Format:
Thought: <your reasoning>
Action: <one action>

After each action you will receive an Observation. Do not write Observations yourself.

Example
Question: A shop sells pens for $3 each. Tom buys 4 pens and pays with a $20 bill. How much change does he get?
Thought: First compute the cost of 4 pens.
Action: calculate[4 * 3]
Observation: 12
Thought: The change is 20 minus 12.
Action: calculate[20 - 12]
Observation: 8
Thought: Tom gets 8 dollars back.
Action: finish[8]"""

F1_SUCCESS = 0.6   # HotpotQA: an answer counts as correct if EM, containment, or token-F1 >= this

TRACE_VERSION = "v2"   # changes whenever prompts/tools/scoring change; part of the output file name

TASK_TOOLS = {"hotpot": {"search", "open", "finish"},
              "gsm8k": {"calculate", "finish"}}


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tok(s):
    return TOKEN_RE.findall(s.lower())


class BM25Corpus:
    """Small dependency-free BM25 index over (title, text) paragraphs."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.by_title = {d["title"].casefold(): d for d in docs}
        self.tfs, self.lens = [], []
        df = Counter()
        for d in docs:
            toks = tok(d["title"]) * 2 + tok(d["text"])  # title counted twice
            tf = Counter(toks)
            self.tfs.append(tf)
            self.lens.append(len(toks))
            df.update(tf.keys())
        n = len(docs)
        self.avgdl = sum(self.lens) / max(n, 1)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, query, k=3):
        q = [w for w in tok(query) if w in self.idf]
        if not q:
            return []
        scores = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            dl = self.lens[i]
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [self.docs[i] for _, i in scores[:k]]


def first_chars(text, n):
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def snippet(text, query, idf=None, max_chars=400):
    """First sentence + the sentences that best match the query (like a search-engine snippet).
    Sentences are ranked by the IDF-weighted overlap with the query, so rare words
    (names, titles) count more than common ones."""
    sents = [x.strip() for x in SENT_RE.split(text) if x.strip()]
    if len(text) <= max_chars or len(sents) <= 1:
        return first_chars(text, max_chars)
    q = set(tok(query))
    w = (lambda t: idf.get(t, 0.0)) if idf else (lambda t: 1.0)

    def score(i):
        return sum(w(t) for t in q & set(tok(sents[i])))

    ranked = sorted(range(1, len(sents)), key=lambda i: (-score(i), i))
    keep, used = [0], len(sents[0])
    for i in ranked:
        if score(i) <= 0:
            break
        if used + len(sents[i]) > max_chars and len(keep) > 1:
            break
        keep.append(i)
        used += len(sents[i])
    out, prev = [], -1
    for i in sorted(keep):
        if prev >= 0 and i != prev + 1:
            out.append("...")
        out.append(sents[i])
        prev = i
    tail = " ..." if max(keep) < len(sents) - 1 else ""
    return first_chars(" ".join(out), max_chars + 250) + tail


def tool_search(corpus, arg):
    hits = corpus.search(arg, k=3)
    if not hits:
        return "No results found. Try different keywords.", False
    body = "\n".join(f"[{d['title']}] {snippet(d['text'], arg, corpus.idf)}" for d in hits)
    return body + "\n(Use open[title] to read a full paragraph.)", True


def tool_open(corpus, arg):
    d = corpus.by_title.get(arg.strip().strip('"').casefold())
    if d:
        return f"[{d['title']}] {first_chars(d['text'], 1500)}", True
    hits = corpus.search(arg, k=1)
    if hits:
        d = hits[0]
        return (f"No page titled '{arg}'. Closest match:\n"
                f"[{d['title']}] {first_chars(d['text'], 1500)}"), True
    return f"No page titled '{arg}'.", False


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        l, r = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(r) > 100:
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](l, r)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def tool_calculate(arg):
    expr = arg.replace(",", "").replace("$", "").replace("x", "*").replace("×", "*").replace("÷", "/")
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(])", r"(\1/100)", expr)  # 15% -> (15/100); 7 % 3 stays modulo
    try:
        v = _safe_eval(ast.parse(expr.strip(), mode="eval"))
        if isinstance(v, float):
            v = round(v, 6)
            if v.is_integer():
                v = int(v)
        return str(v), True
    except Exception as e:  # noqa: BLE001
        return f"Error: could not evaluate '{arg}' ({type(e).__name__}). Use only numbers and + - * / ( ).", False


# --------------------------------------------------------------------------
# Answer checking
# --------------------------------------------------------------------------
PUNCT = set(string.punctuation) | {"–", "—", "’", "‘", "“", "”"}


def normalize_answer(s):
    s = s.lower()
    s = "".join(" " if ch in PUNCT else ch for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def check_hotpot(pred, gold):
    em = float(normalize_answer(pred) == normalize_answer(gold))
    f1 = f1_score(pred, gold)
    ng, npred = normalize_answer(gold), normalize_answer(pred)
    cover = float(bool(ng) and ng in npred and len(npred.split()) <= len(ng.split()) + 5)
    gnum, pnum = re.findall(r"\d+", ng), re.findall(r"\d+", npred)
    same_numbers = bool(gnum) and sorted(gnum) == sorted(pnum) and len(npred.split()) <= len(ng.split()) + 3
    success = bool(em or cover or f1 >= F1_SUCCESS or same_numbers)
    return {"em": em, "f1": round(f1, 4), "cover": cover, "success": success}


def to_number(s):
    s = s.replace(",", "").replace("$", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


def check_gsm8k(pred, gold):
    p, g = to_number(pred), to_number(gold)
    if re.fullmatch(r"[\d\s.+\-*/()$,]+", pred.strip() or "x") and re.search(r"\d\s*[+\-*/]\s*[\d(]", pred):
        val, ok_expr = tool_calculate(pred)
        if ok_expr:
            p = float(val)
    ok = p is not None and g is not None and abs(p - g) < 1e-4 * max(1.0, abs(g))
    return {"em": float(ok), "f1": float(ok), "cover": float(ok), "success": bool(ok)}


# --------------------------------------------------------------------------
# Output parsing
# --------------------------------------------------------------------------
ACTION_RE = re.compile(r"Action\s*:\s*([A-Za-z_]+)\s*\[", re.IGNORECASE)
LOOSE_RE = re.compile(r"\b(search|open|calculate|finish)\s*\[", re.IGNORECASE)


def bracket_arg(text, start):
    """text[start] is just after '['; return (arg, end_index) of the matching ']' or (None, None)."""
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
    return None, None
FINAL_RE = re.compile(r"Final Answer\s*:\s*(.+)", re.IGNORECASE)


def parse_action(text):
    """Returns (action, arg, parse_mode, text_kept). parse_mode: strict | loose | none."""
    for rx, mode in ((ACTION_RE, "strict"), (LOOSE_RE, "loose")):
        for m in rx.finditer(text):
            arg, end = bracket_arg(text, m.end())
            if arg is not None:
                return m.group(1).lower(), arg.strip(), mode, text[:end]
    m = FINAL_RE.search(text)
    if m:
        return "finish", m.group(1).strip(), "loose", text[: m.end()]
    return None, None, "none", text


def thought_of(text):
    m = re.search(r"Thought\s*:\s*(.*)", text, re.IGNORECASE)
    return (m.group(1) if m else text.strip().split("\n")[0])[:300]


# --------------------------------------------------------------------------
# LLM backends
# --------------------------------------------------------------------------
class OllamaBackend:
    def __init__(self, host, num_ctx, keep_alive, logprobs, timeout):
        if requests is None:
            raise SystemExit("The 'requests' package is required: pip install requests")
        self.host = host.rstrip("/")
        self.num_ctx, self.keep_alive = num_ctx, keep_alive
        self.logprobs, self.timeout = logprobs, timeout
        self.logprobs_supported = None
        self.session = requests.Session()   # keep-alive: one TCP connection for all calls

    def info(self):
        try:
            v = requests.get(self.host + "/api/version", timeout=10).json().get("version")
            tags = requests.get(self.host + "/api/tags", timeout=10).json().get("models", [])
            return v, [m["name"] for m in tags]
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"Cannot reach Ollama at {self.host}: {e}\n"
                             "Start it (open the Ollama app or run 'ollama serve') and try again.")

    def chat(self, model, messages, temperature, seed, max_tokens, meta=None):
        body = {
            "model": model, "messages": messages, "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature, "seed": seed,
                        "num_predict": max_tokens, "num_ctx": self.num_ctx,
                        "stop": ["\nObservation:", "Observation:"]},
        }
        if self.logprobs:
            body["logprobs"] = True
        t0 = time.perf_counter()
        r = self.session.post(self.host + "/api/chat", json=body, timeout=self.timeout)
        wall = time.perf_counter() - t0
        r.raise_for_status()
        d = r.json()
        lps = [x.get("logprob") for x in (d.get("logprobs") or []) if x.get("logprob") is not None]
        if self.logprobs and self.logprobs_supported is None:
            self.logprobs_supported = bool(lps)
        ns = 1e-9
        return {
            "text": d.get("message", {}).get("content", ""),
            "prompt_tokens": d.get("prompt_eval_count", 0) or 0,
            "completion_tokens": d.get("eval_count", 0) or 0,
            "prompt_eval_s": (d.get("prompt_eval_duration", 0) or 0) * ns,
            "eval_s": (d.get("eval_duration", 0) or 0) * ns,
            "load_s": (d.get("load_duration", 0) or 0) * ns,
            "total_s": (d.get("total_duration", 0) or 0) * ns,
            "wall_s": wall,
            "logprobs": lps,
        }


class MockBackend:
    """Synthetic agents for pipeline testing. Skill and speed grow with model size."""
    PROFILES = {  # skill, decode tok/s, prompt tok/s
        "1.5b": (0.55, 95.0, 1600.0),
        "3b": (0.70, 62.0, 900.0),
        "7b": (0.84, 33.0, 450.0),
    }

    def info(self):
        return "mock", []

    def profile(self, model):
        for k, v in self.PROFILES.items():
            if k in model:
                return v
        return (0.7, 50.0, 800.0)

    def chat(self, model, messages, temperature, seed, max_tokens, meta=None):
        rng = random.Random(seed * 7919 + len(messages))
        skill, dec, pre = self.profile(model)
        task, gold = meta["task"], meta["gold"]
        plan = meta.setdefault("plan", self._plan(meta, rng))
        prog = meta.setdefault("progress", 0)
        r = rng.random()
        good = r < skill
        if good:
            act, arg = plan[min(prog, len(plan) - 1)]
            meta["progress"] = prog + 1
            text = f"Thought: step {prog + 1} of my plan.\nAction: {act}[{arg}]"
            lp = rng.gauss(-0.15, 0.08)
        elif r < skill + (1 - skill) * 0.15:
            text = "I think the answer might be related to the question but I am not sure."
            lp = rng.gauss(-1.1, 0.25)
        elif r < skill + (1 - skill) * 0.40 and prog >= len(plan) - 2:
            wrong = "unknown" if task == "hotpot" else str((to_number(gold) or 0) + rng.choice([-3, 1, 10]))
            text = f"Thought: I believe I know it.\nAction: finish[{wrong}]"
            lp = rng.gauss(-0.8, 0.25)
        else:
            if task == "hotpot":
                text = f"Thought: Let me look around.\nAction: search[{rng.choice(meta['question'].split())}]"
            else:
                text = f"Thought: Try something.\nAction: calculate[{rng.randint(2, 99)} * {rng.randint(2, 9)}]"
            lp = rng.gauss(-0.7, 0.25)
        ctx_tokens = sum(len(m["content"]) for m in messages) // 4
        ctoks = max(8, int(rng.gauss(len(text) / 4 + 25, 8)))
        pe, ev = ctx_tokens / pre, ctoks / dec
        return {"text": text, "prompt_tokens": ctx_tokens, "completion_tokens": ctoks,
                "prompt_eval_s": pe, "eval_s": ev, "load_s": 0.0, "total_s": pe + ev,
                "wall_s": pe + ev, "logprobs": [lp] * ctoks}

    @staticmethod
    def _plan(meta, rng):
        if meta["task"] == "hotpot":
            t = meta.get("gold_titles") or ["x", "y"]
            return [("search", meta["question"][:60]), ("open", t[-1]), ("finish", meta["gold"])]
        steps = [("calculate", f"{rng.randint(2, 50)} + {rng.randint(2, 50)}")
                 for _ in range(rng.randint(1, 3))]
        return steps + [("finish", meta["gold"])]


# --------------------------------------------------------------------------
# Episode runner
# --------------------------------------------------------------------------
def trim_history(messages, max_chars):
    """Keep the prompt inside the context window: shorten the OLDEST observations first
    (the latest two stay complete). Returns the number of observations shortened."""
    n = 0
    obs_idx = [i for i, m in enumerate(messages) if m["role"] == "user" and m["content"].startswith("Observation:")]
    for i in obs_idx[:-2]:
        if sum(len(m["content"]) for m in messages) <= max_chars:
            break
        c = messages[i]["content"]
        if len(c) > 260:
            messages[i]["content"] = c[:250].rsplit(" ", 1)[0] + " ...[shortened]"
            n += 1
    return n


def stable_seed(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def run_episode(task, item, policy, models, backend, corpus, args, rep):
    key = episode_key(task, item["qid"], policy, models, rep)
    seed = stable_seed(key, args.seed)
    rng = random.Random(seed)
    system = HOTPOT_SYSTEM if task == "hotpot" else GSM8K_SYSTEM
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Question: {item['question']}"}]
    meta = {"task": task, "gold": item["answer"], "question": item["question"],
            "gold_titles": item.get("gold_titles", [])}
    steps, pred, termination = [], None, "max_steps"
    consecutive_bad = 0
    last_action = None
    t_start = time.perf_counter()

    for t in range(1, args.max_steps + 1):
        model = models[0] if policy == "fixed" else rng.choice(models)
        ctx_chars = sum(len(m["content"]) for m in messages)
        out = None
        for attempt in range(3):
            try:
                out = backend.chat(model, messages, args.temperature, seed + t, args.max_tokens, meta)
                break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
        if out is None:
            termination = "error"
            steps.append({"t": t, "model": model, "error": err})
            break

        act, arg, mode, kept = parse_action(out["text"])
        valid = act in TASK_TOOLS[task]
        t_tool = time.perf_counter()
        obs_ok = False
        if not valid:
            obs = ("Invalid format. Reply with one Thought line and one Action line, e.g. "
                   + ("Action: search[query]" if task == "hotpot" else "Action: calculate[2 + 3]"))
        elif act == "finish":
            obs, obs_ok = None, True
        elif act == "search":
            obs, obs_ok = tool_search(corpus, arg)
        elif act == "open":
            obs, obs_ok = tool_open(corpus, arg)
        else:
            obs, obs_ok = tool_calculate(arg)
        tool_s = time.perf_counter() - t_tool

        lps = out["logprobs"]
        step = {
            "t": t, "model": model,
            "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
            "prompt_eval_s": round(out["prompt_eval_s"], 4), "eval_s": round(out["eval_s"], 4),
            "load_s": round(out["load_s"], 4), "llm_s": round(out["prompt_eval_s"] + out["eval_s"], 4),
            "total_s": round(out["total_s"], 4), "wall_s": round(out["wall_s"], 4),
            "ctx_chars": ctx_chars, "ctx_tokens_est": ctx_chars // 4,
            "thought": thought_of(out["text"]),
            "action": act if valid else "invalid", "arg": (arg or "")[:200],
            "parse_mode": mode if valid else "none",
            "repeated": (act, arg) == last_action,
            "obs_ok": obs_ok, "obs_chars": len(obs) if obs else 0,
            "tool_s": round(tool_s, 5),
            "mean_logprob": round(sum(lps) / len(lps), 4) if lps else None,
            "min_logprob": round(min(lps), 4) if lps else None,
        }
        steps.append(step)
        last_action = (act, arg)

        if valid and act == "finish":
            pred, termination = arg, "finish"
            break
        consecutive_bad = consecutive_bad + 1 if not valid else 0
        if consecutive_bad >= 3:
            termination = "format_fail"
            break
        messages.append({"role": "assistant", "content": kept.strip()})
        if valid and step["repeated"]:
            obs += "\n(You already ran this exact action. Try a different action.)"
        messages.append({"role": "user", "content": f"Observation: {obs}"})
        step["ctx_trimmed"] = trim_history(messages, int(args.num_ctx * 4 * 0.7))

    score = (check_hotpot if task == "hotpot" else check_gsm8k)(pred or "", item["answer"]) \
        if pred is not None else {"em": 0.0, "f1": 0.0, "cover": 0.0, "success": False}
    ok_steps = [s for s in steps if "error" not in s]
    return {
        "key": key, "task": task, "qid": item["qid"], "qtype": item.get("type", ""),
        "policy": policy, "models": models, "rep": rep, "seed": seed,
        "backend": args.backend, "version": TRACE_VERSION, "question": item["question"], "gold": item["answer"],
        "pred": pred, **score, "termination": termination, "n_steps": len(ok_steps),
        "models_used": [s["model"] for s in ok_steps],
        "llm_s": round(sum(s["llm_s"] for s in ok_steps), 4),
        "load_s": round(sum(s["load_s"] for s in ok_steps), 4),
        "tool_s": round(sum(s["tool_s"] for s in ok_steps), 5),
        "prompt_tokens": sum(s["prompt_tokens"] for s in ok_steps),
        "completion_tokens": sum(s["completion_tokens"] for s in ok_steps),
        "wall_s": round(time.perf_counter() - t_start, 3),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps": steps,
    }


def episode_key(task, qid, policy, models, rep):
    tag = models[0] if policy == "fixed" else "random(" + ",".join(models) + ")"
    return f"{task}|{qid}|{policy}|{tag}|r{rep}"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def gpu_name():
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def main():
    if STAGE not in STAGES:
        raise SystemExit(f"STAGE must be one of {list(STAGES)} (got '{STAGE}')")
    s_backend, s_policy, s_n, s_rep = STAGES[STAGE]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["hotpot", "gsm8k", "both"], default=TASK)
    ap.add_argument("--n", type=int, default=s_n, help="questions per task")
    ap.add_argument("--offset", type=int, default=OFFSET, help="skip the first K questions of each task")
    ap.add_argument("--policy", choices=["fixed", "random"], default=s_policy)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--repeats", type=int, default=s_rep, help="runs per (question, model/policy)")
    ap.add_argument("--max_steps", type=int, default=MAX_STEPS)
    ap.add_argument("--max_tokens", type=int, default=MAX_TOKENS, help="max generated tokens per step")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--backend", choices=["ollama", "mock"], default=s_backend)
    ap.add_argument("--host", default=OLLAMA_HOST)
    ap.add_argument("--num_ctx", type=int, default=NUM_CTX)
    ap.add_argument("--keep_alive", default="30m")
    ap.add_argument("--no_logprobs", action="store_true")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--out", default=None, help="output .jsonl (default: traces/<backend>_<policy>.jsonl)")
    # parse_known_args: Spyder/IPython may pass its own arguments; ignore them
    args, _unknown = ap.parse_known_args()
    print(f"STAGE = {STAGE}")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    tasks = ["hotpot", "gsm8k"] if args.task == "both" else [args.task]
    out = args.out or os.path.join(HERE, "traces", f"{args.backend}_{args.policy}_{TRACE_VERSION}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    if args.backend == "mock":
        backend = MockBackend()
        version, available = "mock", []
    else:
        backend = OllamaBackend(args.host, args.num_ctx, args.keep_alive, not args.no_logprobs, args.timeout)
        version, available = backend.info()
        missing = [m for m in models if m not in available and m + ":latest" not in available]
        if missing:
            print("These models are not installed in Ollama:", ", ".join(missing))
            print("Installed:", ", ".join(available) or "(none)")
            print("Install with e.g.:  ollama pull " + missing[0] + "   (or download the GGUF files and run install_models.py -- see README)")
            print("Or change MODELS at the top of this file to the names shown by 'ollama list'.")
            return

    items = {t: load_jsonl(os.path.join(DATA, f"tasks_{t}.jsonl"))[args.offset: args.offset + args.n]
             for t in tasks}
    corpus = BM25Corpus(load_jsonl(os.path.join(DATA, "hotpot_corpus.jsonl"))) if "hotpot" in tasks else None

    done = set()
    if os.path.exists(out):
        for r in load_jsonl(out):
            if r.get("termination") != "error":
                done.add(r["key"])

    # model loop outermost for 'fixed' so each model is loaded once
    groups = [[m] for m in models] if args.policy == "fixed" else [models]
    jobs = [(t, it, g, rep) for g in groups for t in tasks for it in items[t] for rep in range(args.repeats)]
    todo = [j for j in jobs if episode_key(j[0], j[1]["qid"], args.policy, j[2], j[3]) not in done]

    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(args), "models": models,
            "ollama_version": version, "python": sys.version.split()[0],
            "platform": platform.platform(), "cpu": platform.processor(), "gpu": gpu_name()}
    with open(out.replace(".jsonl", "") + ".meta.json", "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    print(f"Backend: {args.backend} ({version}) | policy: {args.policy} | models: {models}")
    print(f"Episodes: {len(jobs)} total, {len(jobs) - len(todo)} already done, {len(todo)} to run -> {out}")
    if args.backend == "mock":
        print("NOTE: mock traces are synthetic -- for testing only, never for the paper.")

    stats = Counter()
    t0 = time.perf_counter()
    try:
        with open(out, "a", encoding="utf-8") as f:
            for i, (task, item, group, rep) in enumerate(todo, 1):
                ep = run_episode(task, item, args.policy, group, backend, corpus, args, rep)
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                f.flush()
                stats["n"] += 1
                stats["ok"] += ep["success"]
                el = time.perf_counter() - t0
                eta = el / i * (len(todo) - i)
                tag = group[0] if args.policy == "fixed" else "random"
                print(f"[{i}/{len(todo)}] {task:6s} {tag:14s} steps={ep['n_steps']} "
                      f"{'OK ' if ep['success'] else 'bad'} {ep['termination']:11s} "
                      f"llm={ep['llm_s']:.1f}s | success so far {stats['ok']}/{stats['n']} | ETA {eta / 60:.1f} min")
                if i == 1 and args.backend == "ollama" and not args.no_logprobs \
                        and backend.logprobs_supported is False:
                    print("  (this Ollama version returns no logprobs; confidence features will be empty. "
                          "Update Ollama to enable them.)")
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue where it left off.")
    print(f"Done: {stats['ok']}/{stats['n']} successful episodes in this session. Output: {out}")


if __name__ == "__main__":
    main()
