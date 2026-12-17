"""Single-column (3.5 in) and double-column figures for the IEEE version."""
import json, os, collections
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
R = lambda f: pd.read_csv(os.path.join(HERE, "results", f))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes"],
                     "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3", "grid.linewidth": 0.5, "axes.edgecolor": "#8a8984",
                     "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 4, "savefig.dpi": 300})
COL = {"TARP": "#2a78d6", "TARP-FSD": "#4a3aa7", "Cascade": "#eb6834", "Static-Router": "#1baf7a",
       "All-Cloud": "#eda100", "Latency-Greedy": "#e87ba4", "JSQ": "#008300", "All-Edge": "#6b6b6b",
       "TARP-myopic": "#e34948"}
MK = {"TARP": "o", "TARP-FSD": "P", "Cascade": "s", "Static-Router": "^", "All-Cloud": "D",
      "Latency-Greedy": "v", "JSQ": "X", "All-Edge": "x", "TARP-myopic": "h"}
ORDER = ["TARP", "Static-Router", "Cascade", "All-Cloud", "Latency-Greedy", "JSQ", "All-Edge"]

# ---------------- load sweep (double column)
d = R("E3_load_sweep.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.95))
for ax, col, lab in zip(axes, ["goodput", "p95_latency", "cost_per_1k_req"],
                        ["Goodput", "P95 latency (s)", "Cost (\\$ per 1k requests)"]):
    for s in ORDER:
        g = d[d.scheduler == s].sort_values("load")
        ax.plot(g.load, g[col], color=COL[s], marker=MK[s], lw=2.0 if s == "TARP" else 1.1,
                ms=3.5, label=s, zorder=3 if s == "TARP" else 2)
    ax.set_xlabel("Arrival rate (req/s)")
    ax.set_ylabel(lab)
    if col == "p95_latency":
        ax.set_yscale("log")
        ax.axhline(12, color="#8a8984", ls="--", lw=0.8)
axes[0].set_ylim(-0.02, 0.75)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.06), handlelength=1.6, columnspacing=1.1)
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
fig.savefig(os.path.join(OUT, "fig_load.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- frontiers (single column)
d = R("E4_frontiers.csv")
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.05), sharey=True)
for ax, L in zip(axes, (1.0, 4.0)):
    g = d[d.load == L]
    for s in ["TARP", "TARP-myopic"]:
        h = g[g.scheduler == s].sort_values("success_rate")
        ax.plot(h.cost_per_1k_req, h.goodput, color=COL[s], marker=MK[s], lw=1.8 if s == "TARP" else 1.0,
                ms=3.2, label="TARP (myopic)" if s == "TARP-myopic" else s, zorder=3)
    for s in ["Static-Router", "Cascade", "All-Cloud", "Latency-Greedy", "JSQ", "All-Edge"]:
        h = g[g.scheduler == s]
        ax.plot(h.cost_per_1k_req, h.goodput, color=COL[s], marker=MK[s], ls="none", ms=3.6, label=s)
    ax.set_title(f"{L:.0f} req/s")
    ax.set_xlabel("Cost (\\$/1k req.)")
    ax.set_xticks([0, 0.1, 0.2, 0.3])
axes[0].set_ylabel("Goodput")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.13), handlelength=1.3, columnspacing=0.8)
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.6)
fig.savefig(os.path.join(OUT, "fig_frontier.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- sensitivity (single column)
d = R("E6_sensitivity.csv")
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6))
ax = axes[0]
ax.plot([0.42, 0.72], [0.42, 0.72], color="#8a8984", ls="--", lw=0.8, label="achieved = target")
for L, c, m in ((1.0, "#2a78d6", "o"), (2.5, "#eb6834", "s"), (4.0, "#1baf7a", "^")):
    g = d[(d.sweep == "beta") & (d.load == L)]
    ax.plot(g.value, g.success_rate, color=c, marker=m, ms=3, lw=1.0, label=f"{L} req/s")
ax.set_xlabel(r"Target $\beta$")
ax.set_ylabel("Achieved success")
ax.legend(loc="upper left", handlelength=1.3)
ax = axes[1]
g = d[d.sweep == "V"]
ax.plot(g.value, g.cost_per_1k_req, color="#2a78d6", marker="o", ms=3)
ax.set_xscale("log", base=2)
ax.set_xlabel(r"Lyapunov weight $V$")
ax.set_ylabel("Cost (\\$/1k req.)")
ax2 = ax.twinx()
ax2.plot(g.value, g.Q_mean, color="#eb6834", marker="s", ms=3, lw=1.0)
ax2.set_ylabel(r"Mean $Q$", color="#eb6834")
ax2.tick_params(axis="y", colors="#eb6834")
ax2.spines["right"].set_visible(True)
ax2.grid(False)
fig.tight_layout(w_pad=0.8)
fig.savefig(os.path.join(OUT, "fig_sens.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- real validation (single column, two rows)
done = {}
for line in open(os.path.join(HERE, "traces", "validation_v1.jsonl"), encoding="utf-8"):
    if not line.strip():
        continue
    e = json.loads(line)
    if e.get("termination") == "error" or (e["policy"].startswith("TARP") and "q_init" not in e):
        continue
    done[(e["policy"], e["qid"])] = e
sim = R("V1_real_vs_sim.csv")
sim = sim[sim["source"] == "simulator"].set_index("policy")
POL = ["All-Cloud", "Static-Router", "TARP", "TARP-FSD", "Cascade"]
fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.9), gridspec_kw={"height_ratios": [1.15, 1]})
ax = axes[0]
for p in POL:
    ep = [e for (q, _), e in done.items() if q == p]
    s = np.array([e["success"] for e in ep], float)
    c = 1000 * np.mean([e["cost"] for e in ep])
    ci = 1.96 * s.std(ddof=1) / np.sqrt(len(s))
    sc, ss = sim.loc[p, "cost_per_1k"], sim.loc[p, "success"]
    ax.plot([sc, c], [ss, s.mean()], color=COL[p], lw=0.7, ls=":", zorder=1)
    ax.plot(sc, ss, marker=MK[p], ms=5, mfc="white", mec=COL[p], mew=1.1, ls="none", zorder=2)
    ax.errorbar(c, s.mean(), yerr=ci, marker=MK[p], ms=5, color=COL[p], capsize=1.5, ls="none", lw=1,
                label=p, zorder=3)
ax.plot([], [], marker="o", mfc="white", mec="#52514e", ls="none", label="simulator")
ax.axhline(0.65, color="#8a8984", ls="--", lw=0.7)
ax.set_xlabel("Cost (\\$ per 1k requests)")
ax.set_ylabel("Success rate")
ax.set_xlim(0.09, 0.33)
ax.set_ylim(0.47, 0.81)
ax.legend(loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8)
ax.set_title("(a) Real models (filled) vs. simulator (open)")
ax = axes[1]
M = ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"]
MC = {"qwen2.5:1.5b": "#9fc2ec", "qwen2.5:3b": "#2a78d6", "qwen2.5:7b": "#133c73"}
yt, y = [], 0
for p in ["TARP-FSD", "TARP", "Static-Router", "Cascade"]:
    for task, tn in (("gsm8k", "GSM8K"), ("hotpot", "HotpotQA")):
        cnt = collections.Counter(m for (q, _), e in done.items() if q == p and e["task"] == task
                                  for m in e["models_used"])
        tot = sum(cnt.values())
        left = 0.0
        for m in M:
            v = cnt[m] / tot
            ax.barh(y, v, left=left, color=MC[m], edgecolor="white", lw=0.8, height=0.72,
                    label=m.split(":")[1].upper() if y == 0 else None)
            left += v
        yt.append((y, f"{p} · {tn}"))
        y += 1
    y += 0.4
ax.set_yticks([a for a, _ in yt])
ax.set_yticklabels([b for _, b in yt], fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_axisbelow(True)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of LLM steps")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2)
ax.set_title("(b) Model mix per task", pad=17)
fig.tight_layout(h_pad=0.8)
fig.savefig(os.path.join(OUT, "fig_real.pdf"), bbox_inches="tight")
plt.close(fig)
print("ok")

# ---------------- behaviour-model fidelity (single column)
d = R("E0_world_model_validation.csv")
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.55), sharey=True)
for ax, task, tn in zip(axes, ("gsm8k", "hotpot"), ("GSM8K", "HotpotQA")):
    g = d[d.task == task]
    labs = [m.split(":")[1].upper() if ":" in m else "Random" for m in g.model]
    x = np.arange(len(g))
    ax.bar(x - 0.19, g.real_success, 0.36, color="#2a78d6", label="Real traces")
    ax.bar(x + 0.19, g.sim_success, 0.36, color="#eb6834", label="Behaviour model")
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_title(tn)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Success rate")
axes[0].set_ylim(0, 1.1)
axes[0].legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.8)
fig.tight_layout(w_pad=0.4)
fig.savefig(os.path.join(OUT, "fig_wm.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- model / tier shares at 2.5 req/s (single column)
d = R("E2_main_comparison.csv")
g = d[d.load == 2.5].set_index("scheduler").loc[ORDER]
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
for ax, cols, labels, title in ((axes[0], ["share_1.5b", "share_3.0b", "share_7.0b"], ["1.5B", "3B", "7B"], "Model"),
                                (axes[1], ["share_edge", "share_fog", "share_cloud"], ["Edge", "Fog", "Cloud"], "Tier")):
    left = np.zeros(len(g))
    y = np.arange(len(g))
    for c, lab, col in zip(cols, labels, ["#9fc2ec", "#2a78d6", "#133c73"]):
        ax.barh(y, g[c].values, left=left, color=col, edgecolor="white", lw=0.8, height=0.7, label=lab)
        left += g[c].values
    ax.set_yticks(y)
    ax.set_yticklabels(g.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, handlelength=1.0, columnspacing=0.6)
    ax.set_xlabel(f"{title} share of steps")
fig.tight_layout(w_pad=0.5)
fig.savefig(os.path.join(OUT, "fig_shares.pdf"), bbox_inches="tight")
plt.close(fig)
print("ok2")
