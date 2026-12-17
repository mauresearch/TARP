"""
run_experiments.py -- all experiments of the paper.  SPYDER: edit SETTINGS, press F5.

Input : data/steps.csv   (produced by summarize.py from the real Ollama traces)
Output: results/*.csv    (every number reported in the paper)
        figures/*.png    (300 dpi, ready for the manuscript)

Experiments
  E0  world-model validation  : simulated vs real success / steps per task and model
  E1  predictor accuracy      : AUC, Brier, MAE of remaining steps on held-out questions
  E2  main comparison         : 7 schedulers at low / medium / high load
  E3  load sweep              : goodput and P95 latency vs arrival rate
  E4  trade-off frontiers     : success vs cost for every tunable method
  E5  ablation                : contribution of each TARP component
  E6  sensitivity             : target success beta and Lyapunov weight V
"""
# ==========================================================================
#                          SETTINGS  (edit here, then press F5)
# ==========================================================================
EXPERIMENTS = ["E0", "E1", "E2", "E3", "E4", "E5", "E6"]   # which experiments to run
QUICK = False          # True = 2 seeds and fewer points (a few minutes, for testing)
SEEDS = 5              # independent replications per configuration
N_REQUESTS = 1500      # requests per simulation run
DEADLINE = 12.0        # end-to-end SLO per request (s)
LOADS_MAIN = [1.0, 2.5, 4.0]                       # req/s used in the main table (E2)
LOADS_SWEEP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]   # E3
TARP_BETA = 0.65       # target success rate of TARP in E2/E3/E5
TARP_V = 1.0           # Lyapunov weight of TARP
# ==========================================================================

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from world_model import WorldModel, MODELS, load_steps
from predictor import Predictor, split_questions, evaluate, model_ranking_accuracy
from sim import Simulator, SimConfig
from schedulers import (AllEdge, AllCloud, LatencyGreedy, JSQ, StaticRouter, Cascade, TARP)

RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# categorical palette (fixed order; TARP always slot 1) + markers for grayscale printing
COLORS = {"TARP": "#2a78d6", "Cascade": "#eb6834", "Static-Router": "#1baf7a", "All-Cloud": "#eda100",
          "Latency-Greedy": "#e87ba4", "JSQ": "#008300", "All-Edge": "#4a3aa7", "TARP-myopic": "#e34948"}
MARKERS = {"TARP": "o", "Cascade": "s", "Static-Router": "^", "All-Cloud": "D", "Latency-Greedy": "v",
           "JSQ": "P", "All-Edge": "X", "TARP-myopic": "h"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "legend.frameon": False, "lines.linewidth": 2,
                     "savefig.dpi": 300, "figure.dpi": 110})


# --------------------------------------------------------------------------
def setup():
    world = WorldModel(os.path.join(HERE, "data", "steps.csv"))
    d = world.data
    train, test = split_questions(d, test_frac=0.3, seed=0)
    pred = Predictor("lr").fit(d[d["qid"].isin(train)])
    qs = {t: [q for q in sorted(test) if world.qtask[q] == t] for t in ("gsm8k", "hotpot")}
    return world, pred, qs, d, train, test


def factories(pred, beta=None, V=None):
    beta = TARP_BETA if beta is None else beta
    V = TARP_V if V is None else V
    return {
        "TARP": lambda: TARP(pred, V=V, beta=beta),
        "Cascade": lambda: Cascade(),
        "Static-Router": lambda: StaticRouter(pred),
        "All-Cloud": lambda: AllCloud(),
        "Latency-Greedy": lambda: LatencyGreedy(),
        "JSQ": lambda: JSQ(),
        "All-Edge": lambda: AllEdge(),
    }


def run_one(world, qs, make, rate, seed, **cfg):
    sched = make()
    sim = Simulator(world, sched, qs, SimConfig(arrival_rate=rate, n_requests=N_REQUESTS, deadline=DEADLINE,
                                                seed=seed, **cfg))
    r = sim.run()
    r["Q_mean"] = float(np.mean(sched.Q_trace)) if getattr(sched, "Q_trace", None) else np.nan
    return r


def replicate(world, qs, make, rate, seeds, **cfg):
    rows = [run_one(world, qs, make, rate, s, **cfg) for s in seeds]
    return pd.DataFrame(rows)


def mean_ci(df):
    """mean and 95% confidence half-width (Student t) of every numeric column."""
    n = len(df)
    tcrit = {1: np.nan, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365,
             9: 2.306, 10: 2.262}.get(n, 1.96)
    m = df.mean(numeric_only=True)
    h = df.std(numeric_only=True, ddof=1) * tcrit / np.sqrt(n) if n > 1 else m * np.nan
    return m, h


def save(df, name):
    p = os.path.join(RES, name)
    df.to_csv(p, index=False)
    print(f"  -> results/{name}")


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figures/{name}")


# --------------------------------------------------------------------------
def e0_validation(world, d):
    print("\nE0  world-model validation")
    rows = []
    fx = d[d["policy"] == "fixed"]
    for task in ("gsm8k", "hotpot"):
        for m in MODELS:
            g = fx[(fx["task"] == task) & (fx["model"] == m)]
            real_s = g[g["t"] == 1]["episode_success"].mean()
            real_n = g.groupby("key")["t"].max().mean()
            S, N = [], []
            for rep in range(10):
                world.rng = np.random.default_rng(100 + rep)
                for q in world.questions(task):
                    st = world.new_episode(q)
                    while not st["done"]:
                        world.step(st, m)
                    S.append(st["success"])
                    N.append(st["t"] if st["termination"] == "finish" else st["t"] - 1)
            rows.append({"task": task, "policy": "fixed", "model": m, "real_success": real_s,
                         "sim_success": np.mean(S), "real_steps": real_n, "sim_steps": np.mean(N)})
    rnd = d[d["policy"] == "random"]
    for task in ("gsm8k", "hotpot"):
        g = rnd[rnd["task"] == task]
        rng = np.random.default_rng(7)
        S, N = [], []
        for rep in range(10):
            world.rng = np.random.default_rng(200 + rep)
            for q in world.questions(task):
                st = world.new_episode(q)
                while not st["done"]:
                    world.step(st, MODELS[rng.integers(3)])
                S.append(st["success"])
                N.append(st["t"] if st["termination"] == "finish" else st["t"] - 1)
        rows.append({"task": task, "policy": "random", "model": "random",
                     "real_success": g[g["t"] == 1]["episode_success"].mean(), "sim_success": np.mean(S),
                     "real_steps": g.groupby("key")["t"].max().mean(), "sim_steps": np.mean(N)})
    df = pd.DataFrame(rows)
    df["abs_err_success"] = (df["sim_success"] - df["real_success"]).abs()
    print(df.round(3).to_string(index=False))
    save(df, "E0_world_model_validation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, task in zip(axes, ("gsm8k", "hotpot")):
        g = df[df["task"] == task]
        x = np.arange(len(g))
        ax.bar(x - 0.19, g["real_success"], 0.36, color="#2a78d6", label="Real traces", edgecolor="white", linewidth=2)
        ax.bar(x + 0.19, g["sim_success"], 0.36, color="#eb6834", label="World model", edgecolor="white", linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("qwen2.5:", "").upper() if m != "random" else "Random" for m in g["model"]])
        ax.set_title("GSM8K" if task == "gsm8k" else "HotpotQA", fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Task success rate")
    axes[0].legend(loc="upper left")
    savefig(fig, "F1_world_model_validation.png")


def e1_predictor(d, train, test):
    print("\nE1  predictor accuracy (held-out questions)")
    dtr, dte = d[d["qid"].isin(train)], d[d["qid"].isin(test)]
    rows = []
    for kind in ("lr", "gbm"):
        p = Predictor(kind).fit(dtr)
        t0 = time.perf_counter()
        st = {"task": "hotpot", "t": 2, "prev_model_size_b": 1.5, "prev_action": "search", "prev_obs_ok": 1,
              "prev_mean_logprob": -0.2, "n_invalid_so_far": 0, "n_tool_fail_so_far": 0, "ctx_tokens_est": 800}
        for _ in range(200):
            p.predict_state(st)
        ms = (time.perf_counter() - t0) / 200 * 1000
        ev = evaluate(p, dte)
        rows.append({"learner": kind, **ev, "rank_acc": model_ranking_accuracy(p, dte), "ms_per_decision": ms,
                     "train_steps": len(dtr), "test_steps": len(dte)})
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    save(df, "E1_predictor_accuracy.csv")


def e2_main(world, pred, qs, seeds):
    print("\nE2  main comparison")
    rows = []
    for rate in LOADS_MAIN:
        for name, mk in factories(pred).items():
            t0 = time.perf_counter()
            df = replicate(world, qs, mk, rate, seeds)
            m, h = mean_ci(df)
            row = {"load": rate, "scheduler": name}
            for k in ("success_rate", "goodput", "slo_violation", "mean_latency", "p95_latency", "p99_latency",
                      "cost_per_1k_req", "energy_per_req_J", "mean_steps", "share_1.5b", "share_3.0b",
                      "share_7.0b", "share_edge", "share_fog", "share_cloud"):
                row[k], row[k + "_ci"] = m[k], h[k]
            rows.append(row)
            print(f"  load {rate:>3}  {name:15s} success {m['success_rate']:.3f}  goodput {m['goodput']:.3f}  "
                  f"p95 {m['p95_latency']:6.2f}s  cost {m['cost_per_1k_req']:.3f}  ({time.perf_counter() - t0:.1f}s)")
    df = pd.DataFrame(rows)
    save(df, "E2_main_comparison.csv")

    mid = LOADS_MAIN[len(LOADS_MAIN) // 2]
    g = df[df["load"] == mid]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    names = list(g["scheduler"])
    y = np.arange(len(names))
    for ax, cols, labels, title in (
            (axes[0], ["share_1.5b", "share_3.0b", "share_7.0b"], ["1.5B", "3B", "7B"], "Model used per step"),
            (axes[1], ["share_edge", "share_fog", "share_cloud"], ["Edge", "Fog", "Cloud"], "Tier used per step")):
        left = np.zeros(len(names))
        for c, lab, col in zip(cols, labels, ["#2a78d6", "#eb6834", "#1baf7a"]):
            v = g[c].values
            ax.barh(y, v, left=left, color=col, label=lab, edgecolor="white", linewidth=2, height=0.7)
            left += v
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"{title} (load {mid} req/s)", fontsize=9)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    savefig(fig, "F6_model_and_tier_shares.png")


def e3_load_sweep(world, pred, qs, seeds):
    print("\nE3  load sweep")
    rows = []
    for rate in LOADS_SWEEP:
        for name, mk in factories(pred).items():
            m, h = mean_ci(replicate(world, qs, mk, rate, seeds))
            rows.append({"load": rate, "scheduler": name, **{k: m[k] for k in m.index},
                         **{k + "_ci": h[k] for k in h.index}})
        print(f"  load {rate} done")
    df = pd.DataFrame(rows)
    save(df, "E3_load_sweep.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for name in factories(pred):
        g = df[df["scheduler"] == name]
        kw = dict(color=COLORS[name], marker=MARKERS[name], markersize=4, label=name,
                  linewidth=2.6 if name == "TARP" else 1.4, zorder=3 if name == "TARP" else 2)
        axes[0].plot(g["load"], g["goodput"], **kw)
        axes[1].plot(g["load"], g["p95_latency"], **kw)
        axes[2].plot(g["load"], g["cost_per_1k_req"], **kw)
    axes[0].set_ylabel("Goodput (correct and on time)")
    axes[1].set_ylabel("P95 latency (s)")
    axes[1].set_yscale("log")
    axes[1].axhline(DEADLINE, color="#8a8984", linewidth=1, linestyle="--")
    axes[2].set_ylabel("Cost ($ per 1k requests)")
    for ax in axes:
        ax.set_xlabel("Arrival rate (req/s)")
    axes[0].set_ylim(0, 0.8)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.08), fontsize=7.5)
    savefig(fig, "F2_load_sweep.png")


def e4_frontiers(world, pred, qs, seeds):
    print("\nE4  trade-off frontiers (success vs cost)")
    betas = [0.45, 0.5, 0.55, 0.6, 0.65, 0.7] if not QUICK else [0.5, 0.6, 0.7]
    deltas = [0.0, 0.05, 0.1, 0.15, 0.2]
    taus = [-0.3, -0.25, -0.2, -0.17, -0.12, -0.08, -0.05]
    sweeps = {"TARP": [(f"beta={b}", lambda b=b: TARP(pred, beta=b, V=TARP_V)) for b in betas],
              "TARP-myopic": [(f"beta={b}", lambda b=b: TARP(pred, beta=b, V=TARP_V, use_future=False))
                              for b in betas],
              "Static-Router": [(f"delta={x}", lambda x=x: StaticRouter(pred, delta=x)) for x in deltas],
              "Cascade": [(f"tau={x}", lambda x=x: Cascade(x)) for x in taus],
              "All-Cloud": [("", AllCloud)], "All-Edge": [("", AllEdge)],
              "Latency-Greedy": [("", LatencyGreedy)], "JSQ": [("", JSQ)]}
    rows = []
    loads = [LOADS_MAIN[0], LOADS_MAIN[-1]]
    for rate in loads:
        for name, confs in sweeps.items():
            for param, mk in confs:
                m, h = mean_ci(replicate(world, qs, mk, rate, seeds))
                rows.append({"load": rate, "scheduler": name, "param": param, **{k: m[k] for k in m.index},
                             **{k + "_ci": h[k] for k in h.index}})
        print(f"  load {rate} done")
    df = pd.DataFrame(rows)
    save(df, "E4_frontiers.csv")
    plot_frontiers(df)


def plot_frontiers(df):
    """TARP variants: lines in beta order. Baseline sweeps: markers only (their curves are not
    monotone under load, so connecting them would be misleading)."""
    loads = sorted(df["load"].unique())
    fig, axes = plt.subplots(1, len(loads), figsize=(7.2, 3.0), sharey=True)
    order = ["TARP", "TARP-myopic", "Static-Router", "Cascade", "All-Cloud", "All-Edge", "Latency-Greedy", "JSQ"]
    for ax, rate in zip(np.atleast_1d(axes), loads):
        g = df[df["load"] == rate]
        for name in order:
            h = g[g["scheduler"] == name]
            if h.empty:
                continue
            if name.startswith("TARP"):
                ax.plot(h["cost_per_1k_req"], h["goodput"], color=COLORS[name], marker=MARKERS[name],
                        markersize=4.5, linewidth=2.6 if name == "TARP" else 1.4, label=name, zorder=3)
            else:
                ax.plot(h["cost_per_1k_req"], h["goodput"], color=COLORS[name], marker=MARKERS[name],
                        linestyle="none", markersize=6 if len(h) == 1 else 5, label=name,
                        markeredgecolor="white", markeredgewidth=0.8)
        ax.set_title(f"Load {rate} req/s", fontsize=9)
        ax.set_xlabel("Cost ($ per 1k requests)")
    np.atleast_1d(axes)[0].set_ylabel("Goodput (correct and on time)")
    h_, l_ = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    savefig(fig, "F3_tradeoff_frontiers.png")


def e5_ablation(world, pred, qs, seeds):
    print("\nE5  ablation")
    rows = []
    for rate in LOADS_MAIN:
        full = replicate(world, qs, lambda: TARP(pred, V=TARP_V, beta=TARP_BETA), rate, seeds)
        q_bar = float(full["Q_mean"].mean())   # the fixed-weight variant uses the average Q of the full run
        variants = {
            "TARP (full)": None,
            "w/o trajectory term (myopic)": lambda: TARP(pred, V=TARP_V, beta=TARP_BETA, use_future=False),
            "w/o virtual queue (Q fixed at its mean)": lambda: TARP(pred, V=TARP_V, beta=TARP_BETA, use_vq=False,
                                                                   q_fixed=q_bar),
            "w/o escalation": lambda: TARP(pred, V=TARP_V, beta=TARP_BETA, use_escalation=False),
        }
        for name, mk in variants.items():
            if mk is None:
                m, h = mean_ci(full)
                rows.append({"load": rate, "variant": name, **{k: m[k] for k in m.index},
                             **{k + "_ci": h[k] for k in h.index}})
                print(f"  load {rate:>3}  {name:30s} success {m['success_rate']:.3f}  goodput {m['goodput']:.3f}"
                      f"  p95 {m['p95_latency']:6.2f}s  cost {m['cost_per_1k_req']:.3f}  (mean Q {q_bar:.1f})")
                continue
            m, h = mean_ci(replicate(world, qs, mk, rate, seeds))
            rows.append({"load": rate, "variant": name, **{k: m[k] for k in m.index},
                         **{k + "_ci": h[k] for k in h.index}})
            print(f"  load {rate:>3}  {name:30s} success {m['success_rate']:.3f}  goodput {m['goodput']:.3f}"
                  f"  p95 {m['p95_latency']:6.2f}s  cost {m['cost_per_1k_req']:.3f}")
    save(pd.DataFrame(rows), "E5_ablation.csv")


def e6_sensitivity(world, pred, qs, seeds):
    print("\nE6  sensitivity to beta and V")
    rows = []
    betas = [0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    for rate in LOADS_MAIN:
        for b in betas:
            m, h = mean_ci(replicate(world, qs, lambda b=b: TARP(pred, beta=b, V=TARP_V), rate, seeds))
            rows.append({"sweep": "beta", "value": b, "load": rate, **{k: m[k] for k in m.index},
                         **{k + "_ci": h[k] for k in h.index}})
    for V in [0.25, 0.5, 1.0, 2.0, 4.0]:
        m, h = mean_ci(replicate(world, qs, lambda V=V: TARP(pred, beta=TARP_BETA, V=V), LOADS_MAIN[1], seeds))
        rows.append({"sweep": "V", "value": V, "load": LOADS_MAIN[1], **{k: m[k] for k in m.index},
                     **{k + "_ci": h[k] for k in h.index}})
    df = pd.DataFrame(rows)
    save(df, "E6_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axes[0]
    ax.plot([0.4, 0.75], [0.4, 0.75], color="#8a8984", linewidth=1, linestyle="--", label="Target = achieved")
    for rate, col, mk in zip(LOADS_MAIN, ["#2a78d6", "#eb6834", "#1baf7a"], ["o", "s", "^"]):
        g = df[(df["sweep"] == "beta") & (df["load"] == rate)]
        ax.errorbar(g["value"], g["success_rate"], yerr=g["success_rate_ci"], color=col, marker=mk,
                    markersize=4, capsize=2, linewidth=1.6, label=f"{rate} req/s")
    ax.set_xlabel("Target success rate β")
    ax.set_ylabel("Achieved success rate")
    ax.legend(fontsize=7.5)
    g = df[df["sweep"] == "V"]
    ax = axes[1]
    ax.plot(g["value"], g["cost_per_1k_req"], color="#2a78d6", marker="o", markersize=4, label="Cost")
    try:
        ax.set_xscale("log", base=2)
    except TypeError:                      # matplotlib < 3.3
        ax.set_xscale("log", basex=2)
    ax.set_xlabel("Lyapunov weight V")
    ax.set_ylabel("Cost ($ per 1k requests)")
    ax.set_title(f"Load {LOADS_MAIN[1]} req/s, β = {TARP_BETA}", fontsize=9)
    savefig(fig, "F4_sensitivity.png")


# --------------------------------------------------------------------------
def main():
    global SEEDS, LOADS_SWEEP
    if QUICK:
        SEEDS = 2
        LOADS_SWEEP = [0.5, 1.5, 2.5, 3.5, 4.5]
    seeds = list(range(1, SEEDS + 1))
    t0 = time.perf_counter()
    world, pred, qs, d, train, test = setup()
    print(f"World model and predictor ready. Test questions: {sum(len(v) for v in qs.values())}. "
          f"Seeds: {SEEDS}.")
    if "E0" in EXPERIMENTS:
        e0_validation(world, d)
    if "E1" in EXPERIMENTS:
        e1_predictor(d, train, test)
    if "E2" in EXPERIMENTS:
        e2_main(world, pred, qs, seeds)
    if "E3" in EXPERIMENTS:
        e3_load_sweep(world, pred, qs, seeds)
    if "E4" in EXPERIMENTS:
        e4_frontiers(world, pred, qs, seeds)
    if "E5" in EXPERIMENTS:
        e5_ablation(world, pred, qs, seeds)
    if "E6" in EXPERIMENTS:
        e6_sensitivity(world, pred, qs, seeds)
    print(f"\nAll done in {(time.perf_counter() - t0) / 60:.1f} min. Results in results/, figures in figures/.")


if __name__ == "__main__":
    main()
