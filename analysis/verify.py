"""Recompute every number the paper reports, straight from the result files.

Usage:  python analysis/verify.py
"""
import json
import statistics as st
from collections import Counter, defaultdict
from scipy.stats import binomtest, wilcoxon
import numpy as np

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
D = str(ROOT / "results") + "/"
H = [json.loads(l) for l in open(D + "results_hotpotqa.jsonl")]
A = [json.loads(l) for l in open(D + "results_alfworld_full.jsonl")]
B = [json.loads(l) for l in open(D + "results_hotpotqa_bridge_ablation.jsonl")]
out = {}


def by(rows, m):
    return {r.get("qid", r.get("game")): r for r in rows if r["method"] == m}


def mcnemar(a, b):
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def boot_diff(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.array(a, float), np.array(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ---------------- HotpotQA ----------------
R, W = by(H, "react"), by(H, "rewoo")
q = sorted(R)
assert len(q) == 200 and set(q) == set(W)
hp = {}
for name, M in (("react", R), ("rewoo", W)):
    rows = [M[k] for k in q]
    hp[name] = dict(
        em=st.mean(r["em"] for r in rows), f1=st.mean(r["f1"] for r in rows),
        tok=st.mean(r["input_tokens"] for r in rows), out=st.mean(r["output_tokens"] for r in rows),
        sec=st.mean(r["wall_time"] for r in rows), llm_sec=st.mean(r["llm_time"] for r in rows),
        calls=st.mean(r["llm_calls"] for r in rows),
        calls_r=st.mean(r["llm_calls_reasoning"] for r in rows),
        calls_w=st.mean(r["llm_calls_worker"] for r in rows),
        tok_per_correct=sum(r["input_tokens"] for r in rows) / max(1, sum(r["em"] for r in rows)),
        labels=Counter(r["label"] for r in rows),
        status=Counter(r["status"] for r in rows),
        invalid=sum(1 for r in rows if r["invalid_calls"] > 0),
        em_ci=wilson(sum(r["em"] for r in rows), 200),
    )
    for t in ("bridge", "comparison"):
        sub = [M[k] for k in q if M[k]["type"] == t]
        hp[name][t] = (len(sub), st.mean(r["em"] for r in sub), st.mean(r["f1"] for r in sub))
em_r = [R[k]["em"] for k in q]
em_w = [W[k]["em"] for k in q]
hp["mcnemar"] = mcnemar(em_r, em_w)
hp["both"] = sum(1 for a, b in zip(em_r, em_w) if a and b)
hp["neither"] = sum(1 for a, b in zip(em_r, em_w) if not a and not b)
hp["em_diff_ci"] = boot_diff(em_r, em_w)
f1_r = [R[k]["f1"] for k in q]
f1_w = [W[k]["f1"] for k in q]
hp["f1_diff_ci"] = boot_diff(f1_r, f1_w)
hp["f1_wilcoxon"] = wilcoxon(f1_r, f1_w).pvalue
tr = [R[k]["input_tokens"] for k in q]
tw = [W[k]["input_tokens"] for k in q]
hp["tok_saving_total"] = 1 - sum(tw) / sum(tr)
hp["tok_saving_median"] = st.median([1 - b / a for a, b in zip(tr, tw)])
hp["tok_cheaper"] = sum(1 for a, b in zip(tr, tw) if b < a)
hp["tok_wilcoxon"] = wilcoxon(tr, tw).pvalue
sr = [R[k]["wall_time"] for k in q]
sw = [W[k]["wall_time"] for k in q]
hp["sec_saving"] = 1 - sum(sw) / sum(sr)
hp["sec_faster"] = sum(1 for a, b in zip(sr, sw) if b < a)
hp["sec_wilcoxon"] = wilcoxon(sr, sw).pvalue
for c in ("bridge", "comparison"):
    sub = [k for k in q if R[k]["type"] == c]
    hp["mcnemar_" + c] = mcnemar([R[k]["em"] for k in sub], [W[k]["em"] for k in sub])
# ReAct cost by steps
steps = defaultdict(list)
for k in q:
    steps[R[k]["steps"]].append(R[k])
hp["react_by_steps"] = {s: (len(v), st.mean(r["input_tokens"] for r in v), st.mean(r["em"] for r in v))
                        for s, v in sorted(steps.items())}
cap = [k for k in q if R[k]["status"] == "budget_exhausted" or R[k]["steps"] >= 8 and R[k]["label"] == "budget_exhausted"]
capk = [k for k in q if R[k]["label"] == "budget_exhausted"]
hp["cap_runs"] = len(capk)
hp["cap_token_share"] = sum(R[k]["input_tokens"] for k in capk) / sum(tr)
hp["cap_rewoo_em"] = st.mean(W[k]["em"] for k in capk)
hp["react_steps8"] = sum(1 for k in q if R[k]["steps"] >= 8)
out["hotpotqa"] = hp

# ---------------- ALFWorld ----------------
RA, WA = by(A, "react"), by(A, "rewoo")
g = sorted(RA)
assert len(g) == 134 and set(g) == set(WA)
al = {}
for name, M in (("react", RA), ("rewoo", WA)):
    rows = [M[k] for k in g]
    k_succ = sum(r["success"] for r in rows)
    al[name] = dict(
        succ=k_succ, rate=k_succ / 134, ci=wilson(k_succ, 134),
        tok=st.mean(r["input_tokens"] for r in rows), tok_med=st.median(r["input_tokens"] for r in rows),
        sec=st.mean(r["wall_time"] for r in rows), calls=st.mean(r["llm_calls"] for r in rows),
        invalid=st.mean(r["invalid_actions"] for r in rows), labels=Counter(r["label"] for r in rows),
        steps=st.mean(r["steps"] for r in rows),
    )
    bytype = defaultdict(lambda: [0, 0])
    for r in rows:
        bytype[r["task_type"]][0] += r["success"]
        bytype[r["task_type"]][1] += 1
    al[name]["bytype"] = dict(bytype)
al["mcnemar"] = mcnemar([RA[k]["success"] for k in g], [WA[k]["success"] for k in g])
al["tok_wilcoxon"] = wilcoxon([RA[k]["input_tokens"] for k in g], [WA[k]["input_tokens"] for k in g]).pvalue
al["sec_wilcoxon"] = wilcoxon([RA[k]["wall_time"] for k in g], [WA[k]["wall_time"] for k in g]).pvalue
al["tok_saving"] = 1 - sum(WA[k]["input_tokens"] for k in g) / sum(RA[k]["input_tokens"] for k in g)
al["sec_saving"] = 1 - sum(WA[k]["wall_time"] for k in g) / sum(RA[k]["wall_time"] for k in g)
out["alfworld"] = al

# ---------------- Bridge ablation ----------------
RB, WB = by(B, "react"), by(B, "rewoo")
bq = sorted(RB)
ab = {"n": len(bq)}
for name, M, M0 in (("react", RB, R), ("rewoo", WB, W)):
    ab[name] = dict(
        em=st.mean(M[k]["em"] for k in bq), f1=st.mean(M[k]["f1"] for k in bq),
        tok=st.mean(M[k]["input_tokens"] for k in bq), sec=st.mean(M[k]["wall_time"] for k in bq),
        em0=st.mean(M0[k]["em"] for k in bq), f10=st.mean(M0[k]["f1"] for k in bq),
        tok0=st.mean(M0[k]["input_tokens"] for k in bq),
        labels=Counter(M[k]["label"] for k in bq), labels0=Counter(M0[k]["label"] for k in bq),
    )
    ab[name]["flip"] = mcnemar([M[k]["em"] for k in bq], [M0[k]["em"] for k in bq])
ab["gap_after"] = mcnemar([RB[k]["em"] for k in bq], [WB[k]["em"] for k in bq])
ab["gap_before"] = mcnemar([R[k]["em"] for k in bq], [W[k]["em"] for k in bq])
ab["tok_saving"] = 1 - sum(WB[k]["input_tokens"] for k in bq) / sum(RB[k]["input_tokens"] for k in bq)
out["bridge"] = ab


def show(o, ind=0):
    for k, v in o.items():
        if isinstance(v, dict) and not isinstance(v, Counter):
            print(" " * ind + str(k) + ":")
            show(v, ind + 2)
        else:
            print(" " * ind + f"{k}: {v}")


show(out)
