"""Build the paper's data figures from the raw result files.

Usage:  python analysis/figures.py   (writes PDFs to figures/)
"""
import json
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
D = str(ROOT / "results") + "/"
OUT = str(ROOT / "figures") + "/"
import os; os.makedirs(OUT, exist_ok=True)
REACT, REWOO = "#2F6DB5", "#C8661F"
INK, MUTED, GRID = "#1A1A1A", "#555555", "#DDDDDD"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "pdf.fonttype": 42,
})

H = [json.loads(l) for l in open(D + "results_hotpotqa.jsonl")]
A = [json.loads(l) for l in open(D + "results_alfworld_full.jsonl")]


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2)


# ---------- Fig. 2: ReAct input tokens by number of steps (HotpotQA) ----------
R = [r for r in H if r["method"] == "react"]
W = [r for r in H if r["method"] == "rewoo"]
steps = defaultdict(list)
for r in R:
    steps[r["steps"]].append(r["input_tokens"])
ks = sorted(steps)
means = [st.mean(steps[k]) for k in ks]
ns = [len(steps[k]) for k in ks]
rewoo_mean = st.mean(r["input_tokens"] for r in W)

fig, ax = plt.subplots(figsize=(3.4, 2.05))
x = list(range(len(ks)))
bars = ax.bar(x, means, color=REACT, width=0.68, edgecolor="white", linewidth=1.0, zorder=2, label="ReAct mean, by steps taken")
for xi, m in zip(x, means):
    ax.text(xi, m + 220, f"{m:,.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.axhline(rewoo_mean, color=REWOO, lw=1.2, ls=(0, (4, 2)), zorder=1,
           label=f"ReWOO mean, all 200 questions ({rewoo_mean:,.0f})")
ax.legend(loc="upper left", frameon=False, handlelength=2.2)
labels = [f"{k}\n(n={n})" for k, n in zip(ks, ns)]
labels[-1] = f"{ks[-1]}*\n(n={ns[-1]})"
ax.set_xticks(x, labels)
ax.set_xlabel("Steps taken by ReAct (number of questions)")
ax.set_ylabel("Input tokens")
ax.set_ylim(0, 12500)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
clean(ax)
fig.tight_layout(pad=0.3)
fig.savefig(OUT + "react_cost_by_steps.pdf")
plt.close(fig)

# ---------- Fig. 3: ALFWorld success by task type ----------
order = [("pick_and_place", "Put"), ("pick_clean_then_place", "Clean"), ("pick_heat_then_place", "Heat"),
         ("pick_cool_then_place", "Cool"), ("pick_two_obj", "Put two"), ("look_at_obj", "Look at")]
succ = {m: defaultdict(lambda: [0, 0]) for m in ("react", "rewoo")}
for r in A:
    s = succ[r["method"]][r["task_type"]]
    s[0] += r["success"]
    s[1] += 1
fig, ax = plt.subplots(figsize=(3.4, 2.0))
w = 0.38
for i, (key, lab) in enumerate(order):
    for j, (m, col) in enumerate((("react", REACT), ("rewoo", REWOO))):
        k, n = succ[m][key]
        v = 100 * k / n
        xi = i + (j - 0.5) * w
        ax.bar(xi, max(v, 0.8), width=w, color=col, edgecolor="white", linewidth=1.0)
        ax.text(xi, max(v, 0.8) + 2, f"{int(k)}/{n}", ha="center", va="bottom", fontsize=5.6, color=INK)
ax.set_xticks(range(len(order)), [lab for _, lab in order])
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 112)
ax.set_yticks([0, 25, 50, 75, 100])
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=REACT, label="ReAct (106/134)"), Patch(color=REWOO, label="ReWOO (5/134)")],
          loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.08))
clean(ax)
fig.tight_layout(pad=0.3)
fig.savefig(OUT + "alfworld_by_type.pdf")
plt.close(fig)

# ---------- Fig. 4: cost vs accuracy, both benchmarks ----------
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75))
pts = {
    "HotpotQA": [("ReAct", 5138, 34.0, REACT), ("ReWOO", 1325, 26.0, REWOO)],
    "ALFWorld": [("ReAct", 51915, 79.1, REACT), ("ReWOO", 809, 3.7, REWOO)],
}
ylab = {"HotpotQA": "Exact match (%)", "ALFWorld": "Success (%)"}
for ax, (name, P) in zip(axes, pts.items()):
    for lab, xv, yv, col in P:
        hollow = "†" in lab
        ax.scatter(xv, yv, s=28, color="white" if hollow else col, edgecolor=col, linewidth=1.2, zorder=3)
        ha = "left"
        dx = 1.25
        if name == "ALFWorld" and lab == "ReAct":
            ha, dx = "right", 0.8
        ax.annotate(lab, (xv, yv), xytext=(xv * dx, yv + (3 if name == "HotpotQA" else 6)),
                    fontsize=6, color=col, ha=ha, va="center")
    ax.set_xscale("log")
    ax.set_title(name, color=INK, pad=3)
    ax.set_ylabel(ylab[name])
    ax.set_xlabel("Input tokens (log)")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    clean(ax)
axes[0].set_xlim(700, 20000)
axes[0].set_ylim(15, 42)
axes[1].set_xlim(300, 300000)
axes[1].set_ylim(-8, 100)
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(OUT + "cost_vs_accuracy.pdf")
plt.close(fig)
print("figures written")
