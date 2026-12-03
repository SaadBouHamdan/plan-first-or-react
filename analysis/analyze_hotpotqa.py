"""Analysis of the 200-question HotpotQA run: ReAct vs ReWOO, Qwen3.5-4B.

Usage:  python analysis/analyze_hotpotqa.py [results/results_hotpotqa.jsonl]
"""
import json, re, sys
import numpy as np, pandas as pd
from scipy import stats

path = sys.argv[1] if len(sys.argv) > 1 else "results/results_hotpotqa.jsonl"
df = pd.DataFrame([json.loads(l) for l in open(path)])
rng = np.random.default_rng(0)

def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])

def paired(col):
    p = df.pivot(index="qid", columns="method", values=col)
    return p["react"].to_numpy(float), p["rewoo"].to_numpy(float)

out = {}
print("=" * 70, "\n1. SUMMARY (n=200 questions per method)\n")
rows = []
for m, g in df.groupby("method"):
    r = {"method": m}
    for c in ["em", "f1", "input_tokens", "output_tokens", "llm_calls", "tool_calls", "wall_time", "llm_time", "steps"]:
        lo, hi = boot_ci(g[c])
        r[c] = f"{g[c].mean():.3f} [{lo:.3f}, {hi:.3f}]"
    rows.append(r)
print(pd.DataFrame(rows).set_index("method").T.to_string())

print("\n" + "=" * 70, "\n2. PAIRED TESTS (same 200 questions)\n")
a, b = paired("em")
both, react_only, rewoo_only, neither = [int(((a == x) & (b == y)).sum()) for x, y in [(1, 1), (1, 0), (0, 1), (0, 0)]]
mc = stats.binomtest(react_only, react_only + rewoo_only, 0.5)
print(f"EM 2x2: both={both} react_only={react_only} rewoo_only={rewoo_only} neither={neither}")
print(f"McNemar exact p = {mc.pvalue:.4f}  (EM diff = {a.mean()-b.mean():+.3f})")
d = a - b; lo, hi = boot_ci(d)
print(f"EM difference ReAct-ReWOO, paired bootstrap 95% CI: [{lo:+.3f}, {hi:+.3f}]")
a, b = paired("f1"); d = a - b; lo, hi = boot_ci(d)
w = stats.wilcoxon(a, b)
print(f"F1 diff = {d.mean():+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}], Wilcoxon p = {w.pvalue:.4g}")
out["em"] = dict(both=both, react_only=react_only, rewoo_only=rewoo_only, neither=neither, p=mc.pvalue)

for col, name in [("input_tokens", "Input tokens"), ("wall_time", "Wall time (s)"), ("llm_time", "LLM time (s)")]:
    a, b = paired(col)
    ratio = b / a
    w = stats.wilcoxon(a, b)
    tot = 1 - b.sum() / a.sum()
    print(f"{name}: total saving {100*tot:.1f}% | median per-question saving {100*(1-np.median(ratio)):.1f}% "
          f"| ReWOO cheaper on {int((b < a).sum())}/200 | Wilcoxon p = {w.pvalue:.2g}")
    out[col] = dict(total_saving=tot)

print("\n" + "=" * 70, "\n3. RQ1: HOW REACT'S COST GROWS WITH STEPS\n")
r = df[df.method == "react"]
g = r.groupby("steps").agg(n=("qid", "count"), tokens=("input_tokens", "mean"), em=("em", "mean"), sec=("wall_time", "mean"))
print(g.round(2).to_string())
# fit tokens = a + b*k + c*k^2
k, t = r.steps.to_numpy(float), r.input_tokens.to_numpy(float)
c2, c1, c0 = np.polyfit(k, t, 2)
lin = np.polyfit(k, t, 1)
ss = lambda pred: ((t - pred) ** 2).sum()
r2q = 1 - ss(np.polyval([c2, c1, c0], k)) / ((t - t.mean()) ** 2).sum()
r2l = 1 - ss(np.polyval(lin, k)) / ((t - t.mean()) ** 2).sum()
print(f"Quadratic fit: tokens = {c0:.0f} + {c1:.0f}k + {c2:.1f}k^2  (R^2={r2q:.3f}); linear R^2={r2l:.3f}")
w_ = df[df.method == "rewoo"]
print("ReWOO tokens by plan length:\n", w_.groupby("steps").input_tokens.agg(["count", "mean"]).round(0).to_string())

print("\n" + "=" * 70, "\n4. BY QUESTION TYPE\n")
print(df.pivot_table(index="type", columns="method", values=["em", "f1", "input_tokens"], aggfunc="mean").round(3).to_string())
print(df[df.method == "react"].type.value_counts().to_string())

print("\n" + "=" * 70, "\n5. FAILURES\n")
print(pd.crosstab(df.label, df.method).to_string())
be = r[r.status == "budget_exhausted"]
print(f"\nReAct hit the 8-step budget on {len(be)}/200; those runs use {be.input_tokens.mean():.0f} tokens on average "
      f"= {100*be.input_tokens.sum()/r.input_tokens.sum():.1f}% of all ReAct tokens.")
rr = r[r.status != "budget_exhausted"]
print(f"ReAct EM on runs that finished: {rr.em.mean():.3f} (n={len(rr)})")
pb = df.pivot(index="qid", columns="method", values=["em", "status"])
mask = pb[("status", "react")] == "budget_exhausted"
print(f"On the {mask.sum()} questions where ReAct ran out of steps, ReWOO EM = {pb[mask][('em','rewoo')].astype(float).mean():.3f}")

yn = lambda s: str(s).strip().lower().rstrip(".") in ("yes", "no")
w_ = w_.assign(pred_yn=w_.pred.map(yn), gold_yn=w_.gold.map(yn))
r_ = r.assign(pred_yn=r.pred.map(yn), gold_yn=r.gold.map(yn))
for name, x in [("ReWOO", w_), ("ReAct", r_)]:
    bad = x[x.pred_yn & ~x.gold_yn]
    print(f"{name}: answered yes/no to a non-yes/no question on {len(bad)}/200 "
          f"({int((bad.pred.str.lower().str.strip()=='no').sum())} were 'No')")
# ReWOO plans whose searches failed
print(f"ReWOO runs with >=1 failed search: {int((w_.tool_failures>0).sum())}/200; "
      f"ReAct: {int((r.tool_failures>0).sum())}/200")
noev = w_[w_.trace.str.contains("No evidence found|Tool error", regex=True)]
print(f"ReWOO traces containing 'No evidence found'/'Tool error': {len(noev)}; EM on those = {noev.em.mean():.3f}")

# how often did ReWOO's planner use a placeholder inside a Wikipedia query (entity unknown before observing)?
ph = w_.trace.str.split("---").str[0].str.contains(r"Wikipedia\[[^\]]*#E\d", regex=True)
print(f"ReWOO plans that search with a placeholder (Wikipedia[...#E..]): {int(ph.sum())}/200; EM with = {w_[ph].em.mean():.3f}, without = {w_[~ph].em.mean():.3f}")

print("\n" + "=" * 70, "\n6. COST PER CORRECT ANSWER\n")
for m, g in df.groupby("method"):
    print(f"{m}: {g.input_tokens.sum()/g.em.sum():.0f} input tokens and {g.wall_time.sum()/g.em.sum():.1f} s per correct (EM) answer")

json.dump({k: v for k, v in out.items()}, open("summary_numbers.json", "w"), default=float, indent=1)
