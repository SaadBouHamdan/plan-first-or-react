"""Oracle-observation test for ReWOO on ALFWorld.

Question: is ReWOO's ALFWorld collapse caused by control dependencies (the
planner cannot know where objects are before looking), or by the 4B
planner's plan quality?

Method: before planning, a scripted survey (no LLM) visits every receptacle
in a *separate copy* of the same game, opening closed ones, and records what
ALFWorld shows there, with the exact object names and instance numbers. That
text is added to the Planner's prompt. ReWOO then plans once and executes
blindly in a *fresh* copy of the game, exactly as in the main run. Prompts,
examples, model, decoding and the 50-action limit are unchanged, so the only
difference from the main run is that the plan's unknowns are revealed.
"""
import json, os, re, time

import alfworld_lib as A
from agent_lib import Meter

SEE_RE = re.compile(r"you see (.+?)\.\s*(?:Your task is to|$)", re.S)
CLOSED_RE = re.compile(r"\bis closed\b")


def receptacles(initial_ob):
    """Names like 'cabinet 6' from 'Looking quickly around you, you see a cabinet 6, ...'."""
    m = SEE_RE.search(initial_ob.replace("\n", " "))
    if not m:
        return []
    items = re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))
    out = []
    for it in items:
        it = re.sub(r"^(?:a|an)\s+", "", it.strip())
        if re.match(r"^[a-z]+ \d+$", it):
            out.append(it)
    return out


def _env_step(env, action):
    obs, scores, dones, infos = env.step([action])
    return A.process_ob(obs[0]).strip()


def _contents(text):
    m = re.search(r"you see (.+?)\.?$", text)
    return m.group(1).rstrip(".") if m else "nothing"


def survey_room(env, initial_ob):
    """Visit every receptacle once, open closed ones, return (survey_text, n_actions)."""
    lines, n = [], 0
    for rec in receptacles(initial_ob):
        ob = _env_step(env, f"go to {rec}")
        n += 1
        if CLOSED_RE.search(ob):
            ob2 = _env_step(env, f"open {rec}")
            n += 1
            lines.append(f"- {rec} (closed, open it first): {_contents(ob2)}")
        else:
            lines.append(f"- {rec}: {_contents(ob)}")
    return "\n".join(lines), n


SURVEY_HEADER = ("The room has been surveyed for you. At the start of the task, each place "
                 "contains the following (closed places must be opened before you can take "
                 "anything from them):\n")


def run_rewoo_oracle(env, ob, v, prompts, llm, survey, max_steps=A.MAX_STEPS):
    """Same as alfworld_lib.run_rewoo, but the Planner also sees the room survey."""
    meter = Meter()
    user = (A.PLANNER_INTRO + A.rewoo_examples(prompts, v) + "Here is the task.\n" + ob +
            "\n\n" + SURVEY_HEADER + survey + "\n\nPlan:")
    t0 = time.perf_counter()
    plan_text = llm.generate([{"role": "user", "content": user}], max_new_tokens=A.PLAN_TOKENS,
                             stop=["Here is the task", "\n\n\n"], meter=meter, role="planner")
    actions = A.parse_actions(plan_text)[:max_steps]
    log, won, done = [], False, False
    invalid, first_invalid = 0, None
    for i, a in enumerate(actions, 1):
        obs, won, done = A._step(env, a, meter)
        if obs.strip() == "Nothing happens.":
            invalid += 1
            first_invalid = first_invalid or i
        log.append(f"> {a}\n{obs}")
        if done or won:
            break
    status = "invalid_plan" if not actions else ("success" if won else "plan_exhausted")
    return {"method": "rewoo_oracle", "success": float(won), "status": status,
            "steps": len(log), "planned_actions": len(actions), "env_actions": meter.tool_calls,
            "think_steps": 0, "invalid_actions": invalid, "first_invalid_step": first_invalid,
            "wall_time": round(time.perf_counter() - t0, 3), **meter.summary(),
            "trace": "SURVEY:\n" + survey + "\n\nPLAN:\n" + plan_text + "\n\nEXECUTION:\n" + "\n".join(log)}


def run_game_oracle(tw_env, gamefile, prompts, llm, model_id):
    # 1) survey a separate copy of the game (no LLM)
    env = A.make_single_game_env(tw_env, gamefile)
    try:
        obs, info = env.reset()
        ob = A.clean_initial_obs(obs[0])
        survey, n_survey = survey_room(env, ob)
    finally:
        try:
            env.close()
        except Exception:
            pass
    # 2) plan and execute in a fresh copy, from the same starting state
    env = A.make_single_game_env(tw_env, gamefile)
    try:
        obs, info = env.reset()
        ob = A.clean_initial_obs(obs[0])
        ttype, v = A.task_type(info["extra.gamefile"][0])
        r = run_rewoo_oracle(env, ob, v, prompts, llm, survey)
    finally:
        try:
            env.close()
        except Exception:
            pass
    r.update({"game": "/".join(gamefile.replace("\\", "/").split("/")[-3:-1]),
              "task_type": ttype, "task": ob.split("Your task is to:")[-1].strip(),
              "model": model_id, "survey_actions": n_survey})
    r["label"] = A.failure_label(r)
    return r


def run_all(tw_env, gamefiles, prompts, llm, out_path, model_id):
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {json.loads(l)["game"] for l in f}
    with open(out_path, "a") as f:
        for i, gf in enumerate(gamefiles, 1):
            game = "/".join(gf.replace("\\", "/").split("/")[-3:-1])
            if game in done:
                continue
            r = run_game_oracle(tw_env, gf, prompts, llm, model_id)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i}/{len(gamefiles)}] {r['task_type']:22s} success={r['success']:.0f} "
                  f"steps={r['steps']:2d} invalid={r['invalid_actions']:2d} "
                  f"tokens_in={r['input_tokens']:6d} time={r['wall_time']:6.1f}s label={r['label']}")
    return out_path
