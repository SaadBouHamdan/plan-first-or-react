"""ReAct vs ReWOO on ALFWorld (text household games).

ReAct follows the original ReAct ALFWorld setup (Yao et al., 2023): two
worked examples of the same task type, one action per LLM call, the whole
trajectory re-sent every step, 50-step budget, `think:` actions allowed.

ReWOO has no observation-free tools here: every "tool" is an environment
action. Its plan-first counterpart is therefore one Planner call that writes
the full action sequence before seeing any result; Workers execute those
actions blindly; there is nothing for a Solver to answer, since success is
decided by the game. The Planner's examples are the SAME two ReAct examples
with the thoughts and observations removed, so both agents see the same
demonstrations.
"""
import json, os, random, re, time

from agent_lib import Meter

PREFIXES = {  # game folder prefix -> key used in ReAct's prompt file
    "pick_and_place": "put",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_two_obj": "puttwo",
}

MAX_STEPS = 50
REACT_STEP_TOKENS = 150
PLAN_TOKENS = 700


def task_type(gamefile):
    name = gamefile.replace("\\", "/").split("/")[-3]
    for p, v in PREFIXES.items():
        if name.startswith(p):
            return p, v
    raise ValueError(f"unknown task type in {gamefile}")


def clean_initial_obs(ob):
    # drop the "-= Welcome to TextWorld, ALFRED! =-" banner (as in ReAct's code)
    return "\n".join(ob.split("\n\n")[1:]).strip()


def process_ob(ob):
    if ob.startswith("You arrive at loc "):
        ob = ob[ob.find(". ") + 2:]
    return ob


# ---------------------------------------------------------------------------
# Prompts (built from the original ReAct ALFWorld examples)
# ---------------------------------------------------------------------------

def react_examples(prompts, v):
    return prompts[f"react_{v}_1"] + prompts[f"react_{v}_0"]


def example_to_plan(example):
    """Turn one ReAct trajectory into a plan-first example: keep the task
    description, keep the actions, drop thoughts and observations."""
    lines = example.strip("\n").split("\n")
    first = next(i for i, l in enumerate(lines) if l.startswith(">"))
    header = "\n".join(lines[:first]).strip()
    acts = [l[1:].strip() for l in lines[first:] if l.startswith(">")]
    acts = [a for a in acts if a and not a.lower().startswith("think")]
    return header + "\nPlan:\n" + "\n".join("> " + a for a in acts) + "\n"


def rewoo_examples(prompts, v):
    return (example_to_plan(prompts[f"react_{v}_1"]) + "\n" +
            example_to_plan(prompts[f"react_{v}_0"]) + "\n")


REACT_INTRO = "Interact with a household to solve a task. Here are two examples.\n"
PLANNER_INTRO = (
    "Interact with a household to solve a task. You will NOT see the results of your "
    "actions while you plan, so write the complete sequence of actions now, one per line, "
    "each line starting with '> '. Use exactly the action phrasing from the examples "
    "(e.g. 'go to cabinet 1', 'open cabinet 1', 'take mug 1 from cabinet 1', "
    "'put mug 1 in/on coffeemachine 1'). If you do not know where an object is, plan to "
    "check likely places one after another. At most 50 actions. Here are two examples.\n\n"
)

# ---------------------------------------------------------------------------
# Agents. `env` is a single-game ALFWorld env (batch size 1).
# ---------------------------------------------------------------------------

PUT_RE = re.compile(r"^put (.+?) (?:in/on|in|on) (.+)$", re.I)


def env_action(action):
    """Newer ALFWorld releases renamed 'put X in/on Y' to 'move X to Y'. The
    ReAct prompts (and the models) use the old wording, so translate it.
    Applied identically to both agents."""
    m = PUT_RE.match(action.strip())
    return f"move {m.group(1)} to {m.group(2)}" if m else action


def _step(env, action, meter):
    t0 = time.perf_counter()
    obs, scores, dones, infos = env.step([action])
    ob = process_ob(obs[0])
    if ob.strip() == "Nothing happens." and env_action(action) != action:
        # an old-style put this ALFWorld version rejected: retry in the new wording
        # (a rejected command changes nothing, so the retry is safe)
        obs, scores, dones, infos = env.step([env_action(action)])
        ob = process_ob(obs[0])
    meter.tool_calls += 1
    meter.tool_time += time.perf_counter() - t0
    return ob, bool(infos["won"][0]), bool(dones[0])


def run_react(env, ob, v, prompts, llm, max_steps=MAX_STEPS):
    meter = Meter()
    user = REACT_INTRO + react_examples(prompts, v) + "\nHere is the task.\n" + ob
    messages = [{"role": "user", "content": user}]
    scratch, won, done = "", False, False
    invalid, thinks, first_invalid = 0, 0, None
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        out = llm.generate(messages, prefix=scratch + ">", max_new_tokens=REACT_STEP_TOKENS,
                           stop=["\n"], meter=meter)
        action = out.strip().lstrip(">").strip()
        if action.lower().startswith("think:"):
            thinks += 1
            obs = "OK."
        elif not action:
            obs = "Nothing happens."
            invalid += 1
        else:
            obs, won, done = _step(env, action, meter)
            if obs.strip() == "Nothing happens.":
                invalid += 1
                first_invalid = first_invalid or step
        scratch += f"> {action}\n{obs}\n"
        if done or won:
            break
    status = "success" if won else ("budget_exhausted" if step >= max_steps else "done_without_success")
    return {"method": "react", "success": float(won), "status": status, "steps": step,
            "env_actions": meter.tool_calls, "think_steps": thinks,
            "invalid_actions": invalid, "first_invalid_step": first_invalid,
            "wall_time": round(time.perf_counter() - t0, 3), **meter.summary(),
            "trace": scratch}


def parse_actions(text):
    acts = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            a = line.lstrip(">").strip()
            if a and not a.lower().startswith("think"):
                acts.append(a)
    return acts


def run_rewoo(env, ob, v, prompts, llm, max_steps=MAX_STEPS):
    meter = Meter()
    user = PLANNER_INTRO + rewoo_examples(prompts, v) + "Here is the task.\n" + ob + "\nPlan:"
    t0 = time.perf_counter()
    plan_text = llm.generate([{"role": "user", "content": user}], max_new_tokens=PLAN_TOKENS,
                             stop=["Here is the task", "\n\n\n"], meter=meter, role="planner")
    actions = parse_actions(plan_text)[:max_steps]
    log, won, done = [], False, False
    invalid, first_invalid = 0, None
    for i, a in enumerate(actions, 1):        # Workers: execute blindly
        obs, won, done = _step(env, a, meter)
        if obs.strip() == "Nothing happens.":
            invalid += 1
            first_invalid = first_invalid or i
        log.append(f"> {a}\n{obs}")
        if done or won:
            break
    if not actions:
        status = "invalid_plan"
    elif won:
        status = "success"
    else:
        status = "plan_exhausted"   # ran out of planned actions without solving the task
    return {"method": "rewoo", "success": float(won), "status": status,
            "steps": len(log), "planned_actions": len(actions), "env_actions": meter.tool_calls,
            "think_steps": 0, "invalid_actions": invalid, "first_invalid_step": first_invalid,
            "wall_time": round(time.perf_counter() - t0, 3), **meter.summary(),
            "trace": "PLAN:\n" + plan_text + "\n\nEXECUTION:\n" + "\n".join(log)}


def failure_label(r):
    if r["success"] == 1.0:
        return "success"
    if r["status"] == "invalid_plan":
        return "invalid_plan"
    if r["status"] == "budget_exhausted":
        return "budget_exhausted"
    if r["method"] == "rewoo" and r["first_invalid_step"] is not None:
        return "stale_plan"          # plan broke at an action the world didn't allow
    if r["invalid_actions"] > 0:
        return "invalid_actions"
    return "wrong_actions"

# ---------------------------------------------------------------------------
# Running: one fresh single-game env per (game, method), so both agents start
# from exactly the same state.
# ---------------------------------------------------------------------------

def make_single_game_env(tw_env, gamefile):
    tw_env.game_files = [gamefile]
    return tw_env.init_env(batch_size=1)


def run_game(tw_env, gamefile, method, prompts, llm, model_id):
    env = make_single_game_env(tw_env, gamefile)
    try:
        obs, info = env.reset()
        ob = clean_initial_obs(obs[0])
        ttype, v = task_type(info["extra.gamefile"][0])
        fn = run_react if method == "react" else run_rewoo
        r = fn(env, ob, v, prompts, llm)
    finally:
        try:
            env.close()
        except Exception:
            pass
    r.update({"game": "/".join(gamefile.replace("\\", "/").split("/")[-3:-1]),
              "task_type": ttype, "task": ob.split("Your task is to:")[-1].strip(),
              "model": model_id})
    r["label"] = failure_label(r)
    return r


def run_pilot(tw_env, gamefiles, prompts, llm, out_path, model_id, methods=("react", "rewoo")):
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                d = json.loads(line)
                done.add((d["game"], d["method"]))
    with open(out_path, "a") as f:
        for i, gf in enumerate(gamefiles, 1):
            game = "/".join(gf.replace("\\", "/").split("/")[-3:-1])
            order = list(methods) if i % 2 else list(methods)[::-1]
            for m in order:
                if (game, m) in done:
                    continue
                r = run_game(tw_env, gf, m, prompts, llm, model_id)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[{i}/{len(gamefiles)}] {m:6s} {r['task_type']:22s} success={r['success']:.0f} "
                      f"steps={r['steps']:2d} invalid={r['invalid_actions']:2d} "
                      f"tokens_in={r['input_tokens']:6d} time={r['wall_time']:6.1f}s label={r['label']}")
    return out_path
