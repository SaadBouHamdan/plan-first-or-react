"""Room-scan (oracle) test on ALFWorld: reproduces Section IV-E and Table IV of the paper.

Compares, game by game, ReWOO with the room's contents given to the Planner
(results/results_alfworld_oracle.jsonl, "rewoo_oracle") against ReAct and plain
ReWOO from the main run (results/results_alfworld_full.jsonl), and labels each
failure of the room-scan run by the first broken step of its plan.
(The code and the result files call the room scan a "survey".)

Run from the repository root:  python analysis/analyze_oracle.py
"""
import json, os, re
import numpy as np
from scipy.stats import binomtest, norm

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")


def load(name):
    with open(os.path.join(RES, name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def wilson(k, n, z=norm.ppf(0.975)):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mcnemar(a, b, games):
    a_only = sum(a[g]["success"] == 1 and b[g]["success"] == 0 for g in games)
    b_only = sum(a[g]["success"] == 0 and b[g]["success"] == 1 for g in games)
    return a_only, b_only, binomtest(a_only, a_only + b_only, 0.5).pvalue


def parse(trace):
    plan = re.search(r"PLAN:\n(.*?)\n\n\nEXECUTION:", trace, re.S).group(1)
    acts = [l[2:].strip() for l in plan.splitlines() if l.startswith("> ")]
    ex = trace.split("EXECUTION:\n", 1)[1]
    steps = re.findall(r"> (.*?)\n(.*?)(?=\n> |\Z)", ex, re.S)
    return acts, steps


def classify(r):
    """Label a failed room-scan run by the first broken step of its plan."""
    acts, steps = parse(r["trace"])
    need = {"pick_clean_then_place": "clean", "pick_heat_then_place": "heat",
            "pick_cool_then_place": "cool"}.get(r["task_type"])
    if need and not any(a.startswith(need + " ") for a in acts):
        return "omitted_transform"
    if r["task_type"] == "look_at_obj":
        obj = re.search(r"(?:examine|look at) (?:the )?(\w+)", r["task"]).group(1)
        if not any(a.startswith("take " + obj) for a in acts):
            return "lookat_no_target"
    loc = None
    for a, o in steps:
        bad = "Nothing happens" in o
        if a.startswith("go to "):
            tgt = a[6:]
            if bad and tgt == loc:
                continue                      # repeated "go to": harmless
            loc = tgt
            if bad:
                return "other"
            continue
        if not bad:
            continue
        if a.startswith(("open ", "close ")):
            if a.split(" ", 1)[1] == loc:
                continue                      # opening an already open receptacle: harmless
            return "wrong_location"
        m = re.match(r"(?:take \S+ \d+ from|(?:cool|heat|clean) \S+ \d+ with|put \S+ \d+ in(?:/on)?|use) (.*)", a)
        if m:
            rec = m.group(1)
            if a.startswith("use") or rec != loc:
                return "wrong_location"
            if a.startswith("heat") and "stoveburner" in rec:
                return "wrong_tool"
            if a.startswith(("put", "take")):
                return "holding_error"
        return "other"
    return "wrong_target_or_receptacle"


GROUP = {"omitted_transform": "misread task", "lookat_no_target": "misread task",
         "wrong_target_or_receptacle": "misread task", "wrong_location": "lost track of own state",
         "holding_error": "lost track of own state", "wrong_tool": "wrong appliance", "other": "other"}


def main():
    full = load("results_alfworld_full.jsonl")
    react = {r["game"]: r for r in full if r["method"] == "react"}
    rewoo = {r["game"]: r for r in full if r["method"] == "rewoo"}
    scan = {r["game"]: r for r in load("results_alfworld_oracle.jsonl")}
    games = sorted(scan)
    assert set(games) == set(react) == set(rewoo), "game sets differ"
    n = len(games)

    print(f"{'':22s}{'success':>16s}  95% Wilson CI   tokens/game  calls  wall s")
    for name, d in [("ReAct", react), ("ReWOO", rewoo), ("ReWOO + room scan", scan)]:
        k = int(sum(d[g]["success"] for g in games))
        lo, hi = wilson(k, n)
        tok = np.mean([d[g]["input_tokens"] + d[g]["output_tokens"] for g in games])
        print(f"{name:22s}{k:>4d}/{n} ({100*k/n:4.1f}%)  [{100*lo:4.1f}, {100*hi:4.1f}]  "
              f"{tok:11,.0f}  {np.mean([d[g]['llm_calls'] for g in games]):5.1f}  "
              f"{np.mean([d[g]['wall_time'] for g in games]):6.1f}")
    print(f"input tokens/game: ReAct {np.mean([react[g]['input_tokens'] for g in games]):,.0f}, "
          f"ReWOO {np.mean([rewoo[g]['input_tokens'] for g in games]):,.0f}, "
          f"room scan {np.mean([scan[g]['input_tokens'] for g in games]):,.0f}; "
          f"scan actions/game {np.mean([scan[g]['survey_actions'] for g in games]):.1f}")

    a, b, p = mcnemar(scan, rewoo, games)
    print(f"\nroom scan vs ReWOO: {a} won only with the scan, {b} only without, McNemar p = {p:.2g}")
    a, b, p = mcnemar(react, scan, games)
    print(f"ReAct vs room scan: {a} won only by ReAct, {b} only by room scan, McNemar p = {p:.3f}")
    diff = np.array([react[g]["success"] - scan[g]["success"] for g in games])
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(0, n, n)].mean() for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"ReAct - room scan: {100*diff.mean():.1f} points, paired bootstrap 95% CI [{100*lo:.1f}, {100*hi:.1f}]")

    print("\nsuccess by task type (ReAct / ReWOO / room scan / games):")
    for t in sorted({scan[g]["task_type"] for g in games}):
        gs = [g for g in games if scan[g]["task_type"] == t]
        print(f"  {t:24s}" + "".join(f"{int(sum(d[g]['success'] for g in gs)):4d}" for d in (react, rewoo, scan))
              + f"{len(gs):5d}")

    fails = [scan[g] for g in games if scan[g]["success"] == 0]
    cats = [classify(r) for r in fails]
    print(f"\nroom-scan failures by first broken step ({len(fails)}):")
    for c in sorted(set(cats), key=cats.count, reverse=True):
        print(f"  {c:28s}{cats.count(c):3d}   ({GROUP[c]})")
    groups = [GROUP[c] for c in cats]
    for gname in sorted(set(groups), key=groups.count, reverse=True):
        print(f"  total {gname:22s}{groups.count(gname):3d}")


if __name__ == "__main__":
    main()
