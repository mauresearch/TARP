"""Paper figure for the real-model validation (reads traces/validation_v1.jsonl and results/V1_real_vs_sim.csv)."""
import json, os, collections
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "legend.frameon": False, "savefig.dpi": 300})
POL = ["All-Cloud", "Static-Router", "TARP", "TARP-FSD", "Cascade"]
COL = {"TARP": "#2a78d6", "TARP-FSD": "#4a3aa7", "Cascade": "#eb6834", "Static-Router": "#1baf7a",
       "All-Cloud": "#eda100"}
MK = {"TARP": "o", "TARP-FSD": "P", "Cascade": "s", "Static-Router": "^", "All-Cloud": "D"}

done = {}
for line in open(os.path.join(HERE, "traces", "validation_v1.jsonl"), encoding="utf-8"):
    if not line.strip():
        continue
    e = json.loads(line)
    if e.get("termination") == "error" or (e["policy"].startswith("TARP") and "q_init" not in e):
        continue
    done[(e["policy"], e["qid"])] = e
sim = pd.read_csv(os.path.join(HERE, "results", "V1_real_vs_sim.csv"))
sim = sim[sim["source"] == "simulator"].set_index("policy")

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.05, 1.25]})
ax = axes[0]
for p in POL:
    ep = [e for (q, _), e in done.items() if q == p]
    s = np.array([e["success"] for e in ep], float)
    c = 1000 * np.mean([e["cost"] for e in ep])
    ci = 1.96 * s.std(ddof=1) / np.sqrt(len(s))
    sc, ss = sim.loc[p, "cost_per_1k"], sim.loc[p, "success"]
    ax.plot([sc, c], [ss, s.mean()], color=COL[p], lw=0.8, ls=":", zorder=1)
    ax.plot(sc, ss, marker=MK[p], ms=6.5, mfc="white", mec=COL[p], mew=1.3, ls="none", zorder=2)
    ax.errorbar(c, s.mean(), yerr=ci, marker=MK[p], ms=6.5, color=COL[p], capsize=2, ls="none",
                label=p, zorder=3)
ax.plot([], [], marker="o", mfc="white", mec="#52514e", ls="none", label="simulator")
ax.axhline(0.65, color="#8a8984", ls="--", lw=0.8)
ax.text(0.105, 0.656, r"target $\beta$", fontsize=7.5, color="#52514e")
ax.set_xlabel("Cost ($ per 1k requests)")
ax.set_ylabel("Task success rate")
ax.set_xlim(0.09, 0.33)
ax.set_ylim(0.47, 0.80)
ax.legend(fontsize=7, loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8)
ax.set_title("(a) Real models vs. simulator", fontsize=9)

ax = axes[1]
labels, y = [], 0
M = ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"]
MC = {"qwen2.5:1.5b": "#9fc2ec", "qwen2.5:3b": "#2a78d6", "qwen2.5:7b": "#133c73"}
yt = []
for p in ["TARP-FSD", "TARP", "Static-Router", "Cascade"]:
    for task, tn in (("gsm8k", "GSM8K"), ("hotpot", "HotpotQA")):
        cnt = collections.Counter(m for (q, _), e in done.items() if q == p and e["task"] == task
                                  for m in e["models_used"])
        tot = sum(cnt.values())
        left = 0.0
        for m in M:
            v = cnt[m] / tot
            ax.barh(y, v, left=left, color=MC[m], edgecolor="white", lw=1.2, height=0.72,
                    label=m.split(":")[1].upper() if y == 0 else None)
            left += v
        yt.append((y, f"{p} · {tn}"))
        y += 1
    y += 0.5
ax.set_yticks([a for a, _ in yt])
ax.set_yticklabels([b for _, b in yt], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_axisbelow(True)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of LLM steps")
ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2)
ax.set_title("(b) Model mix per task (real models)", fontsize=9, pad=18)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "F7_real_validation_paper.png"), bbox_inches="tight")
print("ok")
