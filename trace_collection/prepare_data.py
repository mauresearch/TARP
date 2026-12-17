"""
prepare_data.py -- builds the task files used by agent_trace.py

Inputs (already bundled in data/raw/):
    gsm8k_test.jsonl                 GSM8K test split (1319 math word problems, MIT license)
    hotpot_sampled_questions.json    300 HotpotQA dev-distractor questions (CC BY-SA 4.0)
    hotpot_corpus.jsonl              pooled context paragraphs of those 300 questions (2988 docs)
    hotpot_qrels.json                gold supporting titles per question

Optional:
    data/raw/hotpot_dev_distractor_v1.json   the full official HotpotQA dev-distractor file.
    If present and --hotpot_n is given, N questions are sampled from it instead of the
    bundled 300, and the corpus is rebuilt from their contexts.

Outputs (data/):
    tasks_gsm8k.jsonl    {"task","qid","question","answer"}
    tasks_hotpot.jsonl   {"task","qid","question","answer","type","level","gold_titles"}
    hotpot_corpus.jsonl  {"title","text"}

Both task files are shuffled once with a fixed seed, so "--n 50" in agent_trace.py
always selects the same 50 questions.

Usage:
    python prepare_data.py
    python prepare_data.py --hotpot_n 1000        (needs the full official file)

SPYDER: press F5. Settings are below.
"""
# ==========================================================================
#                          SETTINGS  (edit here, then press F5)
# ==========================================================================
HOTPOT_N = 0   # 0 = use the bundled 300 HotpotQA questions (normal case)
SEED = 42
# ==========================================================================

import argparse
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw")
OUT = os.path.join(HERE, "data")


def gsm8k_final_number(solution: str) -> str:
    """GSM8K solutions end with '#### <number>'."""
    tail = solution.split("####")[-1].strip()
    return tail.replace(",", "").replace("$", "").strip()


def build_gsm8k(seed: int) -> int:
    rows = []
    with open(os.path.join(RAW, "gsm8k_test.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            rows.append({
                "task": "gsm8k",
                "qid": f"gsm8k-{i:04d}",
                "question": d["question"].strip(),
                "answer": gsm8k_final_number(d["answer"]),
            })
    random.Random(seed).shuffle(rows)
    write_jsonl(os.path.join(OUT, "tasks_gsm8k.jsonl"), rows)
    return len(rows)


def build_hotpot_bundled(seed: int) -> tuple:
    with open(os.path.join(RAW, "hotpot_sampled_questions.json"), encoding="utf-8") as f:
        qs = json.load(f)
    with open(os.path.join(RAW, "hotpot_qrels.json"), encoding="utf-8") as f:
        qrels = json.load(f)
    rows = [{
        "task": "hotpot",
        "qid": q["_id"],
        "question": q["question"].strip(),
        "answer": q["answer"].strip(),
        "type": q.get("type", ""),
        "level": q.get("level", ""),
        "gold_titles": qrels.get(q["_id"], []),
    } for q in qs]
    docs = []
    with open(os.path.join(RAW, "hotpot_corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs.append({"title": d["title"], "text": d["text"]})
    random.Random(seed).shuffle(rows)
    return rows, docs


def build_hotpot_full(path: str, n: int, seed: int) -> tuple:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rng = random.Random(seed)
    sample = rng.sample(data, min(n, len(data)))
    rows, corpus = [], {}
    for q in sample:
        gold = sorted({t for t, _ in q["supporting_facts"]})
        rows.append({
            "task": "hotpot",
            "qid": q["_id"],
            "question": q["question"].strip(),
            "answer": q["answer"].strip(),
            "type": q.get("type", ""),
            "level": q.get("level", ""),
            "gold_titles": gold,
        })
        for title, sents in q["context"]:
            corpus.setdefault(title, "".join(sents).strip())
    docs = [{"title": t, "text": x} for t, x in corpus.items()]
    return rows, docs


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--hotpot_n", type=int, default=HOTPOT_N,
                    help="sample N questions from the full official file (if present)")
    args, _unknown = ap.parse_known_args()

    n_g = build_gsm8k(args.seed)
    full = os.path.join(RAW, "hotpot_dev_distractor_v1.json")
    if args.hotpot_n > 0:
        if not os.path.exists(full):
            raise SystemExit(f"--hotpot_n needs {full}. Download it from "
                             "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json")
        rows, docs = build_hotpot_full(full, args.hotpot_n, args.seed)
        src = "full official file"
    else:
        rows, docs = build_hotpot_bundled(args.seed)
        src = "bundled 300-question subset"
    write_jsonl(os.path.join(OUT, "tasks_hotpot.jsonl"), rows)
    write_jsonl(os.path.join(OUT, "hotpot_corpus.jsonl"), docs)

    print(f"GSM8K : {n_g} problems  -> data/tasks_gsm8k.jsonl")
    print(f"Hotpot: {len(rows)} questions ({src}) -> data/tasks_hotpot.jsonl")
    print(f"Corpus: {len(docs)} paragraphs -> data/hotpot_corpus.jsonl")


if __name__ == "__main__":
    main()
