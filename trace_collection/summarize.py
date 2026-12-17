"""
summarize.py -- summary tables and a flat step-level dataset from trace files.

Usage:
    python summarize.py                          (all traces/*.jsonl except mock_*)
    python summarize.py traces/mock_fixed.jsonl traces/mock_random.jsonl
    python summarize.py --include_mock

Writes:
    results/summary_by_model.csv   one row per (task, policy, model)
    results/first_step_effect.csv  random policy: outcome by the model used at step 1
    results/steps.csv              one row per agent step: features + labels
                                   (training data for the remaining-work predictor)
Only the Python standard library is needed.

SPYDER: press F5. Settings are below.
"""
# ==========================================================================
#                          SETTINGS  (edit here, then press F5)
# ==========================================================================
# False: summarise only real Ollama traces (if none exist yet, mock traces are used
#        automatically so you can check that everything works).
# True : include mock traces as well.
INCLUDE_MOCK = False

# Only trace files of this version are summarised (older pilot files are ignored)
VERSION = "v2"
# ==========================================================================

import argparse
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402
sys.path.insert(0, HERE)  # so "import agent_trace" works from Spyder


def load(paths):
    """Loads episodes and RE-SCORES them with the current answer checker in agent_trace.py,
    so improvements to the scoring rules never require re-running the models."""
    import agent_trace as A
    eps = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    if e.get("termination") == "error":
                        continue
                    if e.get("pred") is not None:
                        chk = A.check_hotpot if e["task"] == "hotpot" else A.check_gsm8k
                        e.update(chk(e["pred"], e["gold"]))
                    eps.append(e)
    return eps


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def row_stats(group):
    succ = [e["success"] for e in group]
    steps = [e["n_steps"] for e in group]
    lat = [e["llm_s"] + e["tool_s"] for e in group]
    ctok = [e["completion_tokens"] for e in group]
    ptok = [e["prompt_tokens"] for e in group]
    term = defaultdict(int)
    for e in group:
        term[e["termination"]] += 1
    return {
        "episodes": len(group),
        "success_rate": round(sum(succ) / len(group), 4),
        "mean_steps": round(st.mean(steps), 3),
        "mean_steps_success": round(st.mean([e["n_steps"] for e in group if e["success"]]), 3)
        if any(succ) else "",
        "mean_latency_s": round(st.mean(lat), 3),
        "p95_latency_s": round(pct(lat, 0.95), 3),
        "mean_completion_tokens": round(st.mean(ctok), 1),
        "mean_prompt_tokens": round(st.mean(ptok), 1),
        "latency_per_success_s": round(sum(lat) / max(1, sum(succ)), 3),
        "finish_rate": round(term["finish"] / len(group), 4),
        "max_steps_rate": round(term["max_steps"] / len(group), 4),
        "format_fail_rate": round(term["format_fail"] / len(group), 4),
    }


def step_rows(e):
    """Features describe the state *before* step t; labels describe what followed."""
    rows = []
    steps = [s for s in e["steps"] if "error" not in s]
    n = len(steps)
    for i, s in enumerate(steps):
        prev = steps[i - 1] if i > 0 else None
        after = steps[i:]
        rows.append({
            # identifiers
            "key": e["key"], "task": e["task"], "qid": e["qid"], "qtype": e.get("qtype", ""),
            "policy": e["policy"], "backend": e.get("backend", ""),
            # decision / features
            "t": s["t"], "model": s["model"], "model_size_b": model_size(s["model"]),
            "ctx_tokens_est": s["ctx_tokens_est"],
            "prev_action": prev["action"] if prev else "start",
            "prev_obs_ok": int(prev["obs_ok"]) if prev else "",
            "prev_repeated": int(prev["repeated"]) if prev else "",
            "prev_mean_logprob": prev["mean_logprob"] if prev and prev["mean_logprob"] is not None else "",
            "prev_model_size_b": model_size(prev["model"]) if prev else "",
            "n_invalid_so_far": sum(1 for x in steps[:i] if x["action"] == "invalid"),
            "n_tool_fail_so_far": sum(1 for x in steps[:i] if x["action"] not in ("invalid", "finish")
                                      and not x["obs_ok"]),
            # what this step cost
            "step_llm_s": s["llm_s"], "step_prompt_tokens": s["prompt_tokens"],
            "step_completion_tokens": s["completion_tokens"], "step_action": s["action"],
            "step_mean_logprob": s["mean_logprob"] if s["mean_logprob"] is not None else "",
            # labels (future of the trajectory from this step on, inclusive)
            "remaining_steps": n - i,
            "remaining_llm_s": round(sum(x["llm_s"] for x in after), 4),
            "remaining_completion_tokens": sum(x["completion_tokens"] for x in after),
            "episode_success": int(e["success"]),
            "episode_termination": e["termination"],
        })
    return rows


def model_size(name):
    import re
    m = re.search(r"(\d+(?:\.\d+)?)\s*b", name.lower())
    return float(m.group(1)) if m else 0.0


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def print_table(rows, cols):
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--include_mock", action="store_true", default=INCLUDE_MOCK)
    ap.add_argument("--outdir", default=os.path.join(HERE, "results"))
    args, _unknown = ap.parse_known_args()
    args.paths = [p for p in args.paths if p.endswith(".jsonl")]

    all_traces = sorted(glob.glob(os.path.join(HERE, "traces", f"*_{VERSION}.jsonl")))
    real = [p for p in all_traces if not os.path.basename(p).startswith("mock_")]
    if args.paths:
        paths = args.paths
    elif args.include_mock:
        paths = all_traces
    elif real:
        paths = real
    else:
        paths = all_traces
        if paths:
            print("No real Ollama traces yet -- summarising MOCK traces (test only, not for the paper).")
    if not paths:
        print(f"No '{VERSION}' trace files found in traces/. Run agent_trace.py first.")
        return
    eps = load(paths)
    print(f"Loaded {len(eps)} episodes from {len(paths)} file(s)\n")

    # 1) per task / policy / model
    groups = defaultdict(list)
    for e in eps:
        tag = e["models"][0] if e["policy"] == "fixed" else "random"
        groups[(e["task"], e["policy"], tag)].append(e)
    summary = [{"task": k[0], "policy": k[1], "model": k[2], **row_stats(g)}
               for k, g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], model_size(kv[0][2])))]
    print("== Outcome by task / policy / model")
    print_table(summary, ["task", "policy", "model", "episodes", "success_rate", "mean_steps",
                          "mean_latency_s", "p95_latency_s", "latency_per_success_s"])

    # 2) random policy: does the model at step 1 change the rest of the trajectory?
    first = defaultdict(list)
    for e in eps:
        if e["policy"] == "random" and e["models_used"]:
            first[(e["task"], e["models_used"][0])].append(e)
    fs = []
    for (task, m), g in sorted(first.items(), key=lambda kv: (kv[0][0], model_size(kv[0][1]))):
        fs.append({"task": task, "first_step_model": m, "episodes": len(g),
                   "success_rate": round(sum(e["success"] for e in g) / len(g), 4),
                   "mean_steps": round(st.mean(e["n_steps"] for e in g), 3),
                   "mean_latency_s": round(st.mean(e["llm_s"] for e in g), 3)})
    if fs:
        print("\n== Random policy: outcome by the model used at step 1")
        print_table(fs, ["task", "first_step_model", "episodes", "success_rate", "mean_steps", "mean_latency_s"])

    # 3) flat step dataset
    steps = [r for e in eps for r in step_rows(e)]
    write_csv(os.path.join(args.outdir, "summary_by_model.csv"), summary)
    write_csv(os.path.join(args.outdir, "first_step_effect.csv"), fs)
    write_csv(os.path.join(args.outdir, "steps.csv"), steps)
    print(f"\nWrote {len(summary)} summary rows, {len(steps)} step rows -> {args.outdir}")


if __name__ == "__main__":
    main()
