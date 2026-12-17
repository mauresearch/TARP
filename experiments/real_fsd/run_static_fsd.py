"""Real-model first-step-matched control for TARP. Open this file in Spyder and press F5.
Original model execution, scoring, data split and resource estimates are reused unchanged.
No mock inference is available in this runner.
"""
# ---------------- SETTINGS (ready for F5) ----------------
OLLAMA_HOST = "http://127.0.0.1:11434"
RERUN_TARP_FSD = False  # True only if you also want a fresh sequential TARP-FSD run
KEEP_ALIVE = "30m"
# -------------------------------------------------------
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_real as VR
from schedulers import StaticRouter
from world_model import MODELS
from sim import Request

OUT = HERE / "results_static_fsd"
FIRST = MODELS[1]
DELTA = 0.10
BOOTSTRAPS = 10000


class StaticFSD(StaticRouter):
    """Exact additional baseline from revision experiment R3.
    First invocation is 3B on fog; if needed, decide once at step two,
    then retain that model and use its home tier's round-robin policy.
    """
    name = "Static-FSD"

    def decide(self, req):
        if req.state["t"] == 1:
            nodes = self.nodes_of("fog", FIRST)
            k = self.rr.get(FIRST, 0)
            self.rr[FIRST] = k + 1
            return FIRST, nodes[k % len(nodes)]
        return super().decide(req)


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    world = VR.WorldModel(str(HERE / "data" / "steps.csv"))
    d = world.data
    train, test = VR.split_questions(d, test_frac=0.3, seed=0)
    pred = VR.Predictor("lr").fit(d[d["qid"].isin(train)])
    order = VR.test_items(world, d, test)
    assert len(order) == len({i["qid"] for i in order}) == 300, "Expected exactly 300 distinct questions."
    assert not set(i["qid"] for i in order) & set(train), "Training/test overlap."
    archived = VR.load_done()
    old = [archived[("TARP-FSD", i["qid"])] for i in order]
    assert all(e["backend"] == "ollama" and e["termination"] != "error"
               and e["models_used"][0] == FIRST and e["tiers_used"][0] == "fog"
               for e in old), "Archived TARP-FSD reference is invalid."
    assert all(e["gold"] == i["answer"] for e, i in zip(old, order))
    assert sum(bool(e["success"]) for e in old) == 194, "Unexpected reference; expected 194/300."
    qvals = {e["q_init"] for e in old}
    assert len(qvals) == 1
    return pred, order, old, qvals.pop()


def build_metadata(backend, order, q_init):
    version, avail = backend.info()
    missing = [m for m in MODELS if m not in avail and m+":latest" not in avail]
    if missing:
        raise RuntimeError("Missing original Ollama models: " + ", ".join(missing))
    r = backend.session.get(backend.host + "/api/tags", timeout=10)
    r.raise_for_status()
    tags = {m["name"]: m for m in r.json()["models"]}
    chosen = {m: tags.get(m, tags.get(m+":latest")) for m in MODELS}
    digest = {m: x.get("digest") for m, x in chosen.items()}
    metadata = dict(ollama_version=version, model_digests=digest,
                    model_details={m: x.get("details", {}) for m, x in chosen.items()},
                    models=MODELS, host=OLLAMA_HOST,
                    delta=DELTA, beta=VR.TARP_BETA, q_init=q_init,
                    num_ctx=VR.NUM_CTX, temperature=VR.TEMPERATURE, max_steps=VR.MAX_STEPS,
                    seed_rule="1000 * original zero-based question index + call",
                    original_qids=[i["qid"] for i in order],
                    inputs_sha256={str(p.relative_to(HERE)):sha(p) for p in
                                   sorted(list((HERE/"data").glob("*"))+[
                                   HERE/"traces"/"validation_v1.jsonl", HERE/"validate_real.py",
                                   HERE/"agent_trace.py", HERE/"schedulers.py",
                                   HERE/"predictor.py", HERE/"sim.py", HERE/"world_model.py",
                                   ])},
                    runner_code_sha256=hashlib.sha256("\n".join(line for line in Path(__file__).read_text(encoding="utf-8").splitlines() if not line.startswith("RERUN_TARP_FSD =")).encode()).hexdigest(),
                    historical_model_digests="not present in supplied historical traces")
    path = OUT / "run_metadata.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != metadata:
            raise RuntimeError("Run metadata changed. Keep existing results; rename results_static_fsd "
                               "before starting a new run. Do not mix environments or model versions.")
    else:
        atomic_json(path, metadata)
    print("Ollama:", version, "| models:", ", ".join(MODELS))
    print("Current model details:", metadata["model_details"])


def restore(sched, rid, item, ep):
    # Round-robin increments once per dispatch; reproduce state on restart.
    # TARP has no policy-conditioned prediction in the original run; only Q must be restored.
    if isinstance(sched, StaticFSD):
        for m in ep["models_used"]:
            sched.rr[m] = sched.rr.get(m, 0) + 1
    fake = Request(rid, item["qid"], 0.0, {"success": ep["success"]})
    sched.observe_done(fake)


def run_policy(name, pred, order, q_init, backend, corpus):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    sched = StaticFSD(pred, delta=DELTA) if name == "Static-FSD" else VR.make_policy(name, pred, q_init)
    ctx = VR.LiveContext()
    sched.attach(ctx)
    eps = []
    new_durations = []
    for rid, item in enumerate(order):
        f = folder / f"{rid:03d}.json"
        if f.exists():
            ep = json.loads(f.read_text(encoding="utf-8"))
            assert ep["qid"] == item["qid"] and ep["policy"] == name and ep["backend"] == "ollama"
            assert ep["termination"] != "error"
            restore(sched, rid, item, ep)
        else:
            t0 = time.perf_counter()
            # Original per-request seed, prompt, tool execution, trimming and scoring.
            ep = VR.run_real_episode(item, sched, ctx, backend, corpus, rid)
            if ep["termination"] == "error":
                raise RuntimeError(f"Ollama failed on question {rid+1}. No invalid checkpoint saved. "
                                   "Restart Ollama if needed, then press F5 to resume.")
            assert ep["models_used"][0] == FIRST and ep["tiers_used"][0] == "fog"
            if name == "Static-FSD":
                assert len(set(ep["models_used"][1:])) <= 1
            ep.update(policy=name, backend="ollama", beta=VR.TARP_BETA if name != "Static-FSD" else None,
                      q_init=q_init if name != "Static-FSD" else None, original_rid=rid,
                      wall_s=time.perf_counter()-t0)
            atomic_json(f, ep)
            # Scheduler's RR has already been updated by decide(); update Q only here.
            sched.observe_done(Request(rid, item["qid"], 0., {"success": ep["success"]}))
            new_durations.append(ep["wall_s"])
        eps.append(ep)
        if new_durations:
            eta = np.mean(new_durations) * (len(order)-len(eps))/60
            print(f"{name:11s} {len(eps):3d}/300 | {ep['task']:6s} | "
                  f"{'OK' if ep['success'] else 'FAIL'} | calls={ep['llm_calls']} | "
                  f"success={sum(bool(e['success']) for e in eps)}/{len(eps)} | ETA {eta:.1f} min",
                  flush=True)
    return eps


def summary_row(name, eps, task="all"):
    e = [x for x in eps if task=="all" or x["task"]==task]
    n = len(e)
    k = sum(bool(x["success"]) for x in e)
    ci = binomtest(k, n).proportion_ci(confidence_level=.95, method="wilson")
    return dict(policy=name, task=task, n=n, success=k/n, correct=k,
                wilson_low=ci.low, wilson_high=ci.high,
                goodput_12s=np.mean([x["success"] and x["latency_model_s"]<=12 for x in e]),
                cost_per_1k_usd=1000*np.mean([x["cost"] for x in e]),
                modeled_mean_latency_s=np.mean([x["latency_model_s"] for x in e]),
                modeled_p95_latency_s=np.percentile([x["latency_model_s"] for x in e],95),
                modeled_energy_j=np.mean([x["energy_J"] for x in e]),
                mean_calls=np.mean([x["llm_calls"] for x in e]),
                real_inference_s_total=sum(x["llm_s_real"] for x in e))


def paired(a, b, task, src):
    data = [(x,y) for x,y in zip(a,b) if task=="all" or x["task"]==task]
    assert all(x["qid"]==y["qid"] for x,y in data)
    success_a = np.array([x["success"] for x,y in data],dtype=float)
    success_b = np.array([y["success"] for x,y in data],dtype=float)
    ca = np.array([x["cost"] for x,y in data])
    cb = np.array([y["cost"] for x,y in data])
    diff = success_a-success_b
    # Paired, stratified bootstrap preserves equal task counts in pooled comparison.
    rng = np.random.default_rng(2026)
    groups = {}
    for k,(x,y) in enumerate(data):
        groups.setdefault(x["task"], []).append(k)
    idx = np.concatenate([rng.choice(g, size=(BOOTSTRAPS,len(g)),replace=True)
                          for g in groups.values()],axis=1)
    db = diff[idx].mean(axis=1)
    ratios = ca[idx].sum(axis=1)/np.maximum(cb[idx].sum(axis=1),1e-30)
    ratio = ca.sum()/max(cb.sum(),1e-30)
    win, lose = int((diff>0).sum()),int((diff<0).sum())
    p = binomtest(win, win+lose, .5).pvalue if win+lose else 1.
    return dict(tarp_reference=src, contrast="TARP-FSD minus Static-FSD",
                task=task, n=len(data), success_tarp=success_a.mean(),success_static=success_b.mean(),
                success_diff=diff.mean(),success_diff_ci_low=np.percentile(db,2.5),
                success_diff_ci_high=np.percentile(db,97.5),
                mcnemar_exact_p=p,tarp_only_correct=win,static_only_correct=lose,
                cost_ratio_tarp_over_static=ratio,cost_ratio_ci_low=np.percentile(ratios,2.5),
                cost_ratio_ci_high=np.percentile(ratios,97.5),cost_saving_pct=100*(1-ratio),
                cost_saving_pct_ci_low=100*(1-np.percentile(ratios,97.5)),
                cost_saving_pct_ci_high=100*(1-np.percentile(ratios,2.5)))


def report(static, reference, source, old):
    assert len(static)==len(reference)==300
    tasks = ["all","gsm8k","hotpot"]
    rows = [summary_row(p,eps,t) for p,eps in [("Static-FSD",static),
            ("TARP-FSD ("+source+")",reference)] for t in tasks]
    frames = pd.DataFrame(rows)
    frames.to_csv(OUT/"summary.csv",index=False)
    contrasts = pd.DataFrame([paired(reference,static,t,source) for t in tasks])
    contrasts.to_csv(OUT/"paired_comparison.csv",index=False)
    # Diagnostics: same first model, tier, seed and prompt; historical records do not include
    # full first response, so matching action / truncated argument is not proof of identity.
    details=[]
    for x,y in zip(static,reference):
        assert x["qid"]==y["qid"]
        a,b=x["steps"][0],y["steps"][0]
        details.append(dict(qid=x["qid"],task=x["task"],static_success=x["success"],
            tarp_success=y["success"],static_cost=x["cost"],tarp_cost=y["cost"],
            static_calls=x["llm_calls"],tarp_calls=y["llm_calls"],
            static_latency_model_s=x["latency_model_s"],tarp_latency_model_s=y["latency_model_s"],
            static_energy_j=x["energy_J"],tarp_energy_j=y["energy_J"],
            same_first_model=a["model"]==b["model"],same_first_tier=a["tier"]==b["tier"],
            same_first_action=a["action"]==b["action"],
            same_first_logged_argument=a["arg"]==b["arg"],
            same_first_output_token_count=a["completion_tokens"]==b["completion_tokens"]))
    pd.DataFrame(details).to_csv(OUT/"per_question.csv",index=False)
    atomic_json(OUT/"historical_tarp_fsd.json",old)
    print("\n",frames.round(4).to_string(index=False))
    print("\n",contrasts.round(4).to_string(index=False))
    archive = HERE/"TARP_Real_FSD_Results.zip"
    tmp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and p.suffix in (".json",".csv"):
                z.write(p,p.relative_to(HERE))
    os.replace(tmp,archive)
    print("\nCOMPLETE. Send this file back:",archive)


def main():
    OUT.mkdir(exist_ok=True)
    pred, order, old, q_init = setup()
    print("Original 300 questions verified. Historical TARP-FSD: 194/300.")
    backend = VR.AT.OllamaBackend(OLLAMA_HOST,VR.NUM_CTX,KEEP_ALIVE,True,300)
    build_metadata(backend,order,q_init)
    corpus = VR.AT.BM25Corpus(VR.AT.load_jsonl(str(HERE/"data"/"hotpot_corpus.jsonl")))
    static = run_policy("Static-FSD",pred,order,q_init,backend,corpus)
    ref = run_policy("TARP-FSD",pred,order,q_init,backend,corpus) if RERUN_TARP_FSD else old
    report(static,ref,"fresh" if RERUN_TARP_FSD else "historical",old)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Completed requests are saved. Press F5 again to resume.")
