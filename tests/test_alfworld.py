"""Offline test of alfworld_lib with a fake ALFWorld game and a scripted LLM."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import alfworld_lib as A

EX = """You are in the middle of a room. Looking quickly around you, you see a cabinet 1, a countertop 1, and a sinkbasin 1.
Your task is to: put a clean mug in cabinet 1.
> think: To solve the task, I need to find a mug, clean it, then put it in cabinet 1.
OK.
> go to countertop 1
On the countertop 1, you see a mug 1.
> take mug 1 from countertop 1
You pick up the mug 1 from the countertop 1.
> go to sinkbasin 1
On the sinkbasin 1, you see nothing.
> clean mug 1 with sinkbasin 1
You clean the mug 1 using the sinkbasin 1.
> go to cabinet 1
The cabinet 1 is closed.
> put mug 1 in/on cabinet 1
You put the mug 1 in/on the cabinet 1.
"""
PROMPTS = {f"react_clean_{i}": EX for i in (0, 1)}


class FakeGame:
    """Mug is on countertop 2 (not 1), so a blind plan copied from the example fails."""
    def __init__(self):
        self.holding, self.loc, self.clean, self.won = False, None, False, False

    def reset(self):
        ob = ("-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room. Looking quickly "
              "around you, you see a countertop 1, a countertop 2, a sinkbasin 1, and a cabinet 1.\n\n"
              "Your task is to: put a clean mug in cabinet 1.")
        return [ob], {"extra.gamefile": ["/data/valid_unseen/pick_clean_then_place_in_recep-Mug-None-Cabinet-1/trial_1/game.tw-pddl"]}

    def step(self, actions):
        a = actions[0]
        ob = "Nothing happens."
        if a.startswith("go to "):
            self.loc = a[6:]
            ob = f"You arrive at loc 3. On the {self.loc}, you see " + ("a mug 1." if self.loc == "countertop 2" else "nothing.")
        elif a == "take mug 1 from countertop 2" and self.loc == "countertop 2":
            self.holding, ob = True, "You pick up the mug 1 from the countertop 2."
        elif a == "clean mug 1 with sinkbasin 1" and self.holding and self.loc == "sinkbasin 1":
            self.clean, ob = True, "You clean the mug 1 using the sinkbasin 1."
        elif a == "put mug 1 in/on cabinet 1" and self.holding and self.loc == "cabinet 1":
            ob, self.won = "You put the mug 1 in/on the cabinet 1.", self.clean
        return [ob], [0], [self.won], {"won": [self.won]}

    def close(self):
        pass


class FakeTW:
    def __init__(self):
        self.game_files = []
    def init_env(self, batch_size):
        return FakeGame()


class ScriptLLM:
    def __init__(self, react_actions, plan):
        self.react_actions, self.plan, self.inputs = list(react_actions), plan, []
    def generate(self, messages, prefix="", max_new_tokens=0, stop=None, meter=None, role="reasoning"):
        n_in = len((messages[0]["content"] + prefix).split())
        self.inputs.append(n_in)
        out = self.react_actions.pop(0) if role == "reasoning" else self.plan
        if stop:
            from agent_lib import cut_at_stop
            out = cut_at_stop(out, stop)
        meter.add_call(role, n_in, len(out.split()), 0.0)
        return out


def main():
    # the plan-first example is built correctly from the ReAct example
    p = A.example_to_plan(EX)
    assert "think" not in p and "OK." not in p and "On the countertop" not in p
    assert p.count("\n> ") == 6 and "Your task is to: put a clean mug in cabinet 1." in p

    react_actions = [" think: I should look for a mug.", " go to countertop 1", " go to countertop 2",
                     " take mug 1 from countertop 2", " go to sinkbasin 1",
                     " clean mug 1 with sinkbasin 1\nNot part of action", " go to cabinet 1",
                     " put mug 1 in/on cabinet 1"]
    blind_plan = (" \n> go to countertop 1\n> take mug 1 from countertop 1\n> go to sinkbasin 1\n"
                  "> clean mug 1 with sinkbasin 1\n> go to cabinet 1\n> put mug 1 in/on cabinet 1\n")
    llm = ScriptLLM(react_actions, blind_plan)
    tw = FakeTW()
    gf = "/data/valid_unseen/pick_clean_then_place_in_recep-Mug-None-Cabinet-1/trial_1/game.tw-pddl"

    r1 = A.run_game(tw, gf, "react", PROMPTS, llm, "fake")
    r2 = A.run_game(tw, gf, "rewoo", PROMPTS, llm, "fake")
    for r in (r1, r2):
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}, indent=1))
    print("---- react trace ----\n" + r1["trace"])
    print("---- rewoo trace ----\n" + r2["trace"])

    assert r1["success"] == 1.0 and r1["steps"] == 8 and r1["think_steps"] == 1
    assert r1["env_actions"] == 7 and r1["llm_calls"] == 8 and r1["label"] == "success"
    assert "Not part of action" not in r1["trace"]
    assert "Welcome" not in r1["task"] and r1["task"] == "put a clean mug in cabinet 1."
    assert llm.inputs[:8] == sorted(llm.inputs[:8]), "ReAct input must grow every step"
    assert r2["success"] == 0.0 and r2["llm_calls"] == 1 and r2["planned_actions"] == 6
    assert r2["first_invalid_step"] == 2 and r2["label"] == "stale_plan", r2
    assert r1["task_type"] == "pick_clean_then_place"

    # empty plan -> invalid_plan; budget exhaustion for ReAct
    r3 = A.run_game(tw, gf, "rewoo", PROMPTS, ScriptLLM([], "I am not sure."), "fake")
    assert r3["label"] == "invalid_plan"
    r4 = A.run_game(tw, gf, "react", PROMPTS, ScriptLLM([" look"] * 50, ""), "fake")
    assert r4["label"] == "budget_exhausted" and r4["steps"] == 50

    # resumable pilot log
    out = os.path.join(tempfile.mkdtemp(), "res.jsonl")
    llm2 = ScriptLLM(react_actions * 2, blind_plan)
    A.run_pilot(tw, [gf], PROMPTS, llm2, out, "fake")
    A.run_pilot(tw, [gf], PROMPTS, llm2, out, "fake")
    assert sum(1 for _ in open(out)) == 2
    print("\nALL ALFWORLD TESTS PASSED")


if __name__ == "__main__":
    main()

# put -> move translation (newer ALFWorld wording)
assert A.env_action("put mug 1 in/on desk 1") == "move mug 1 to desk 1"
assert A.env_action("put spatula 1 in drawer 1") == "move spatula 1 to drawer 1"
assert A.env_action("go to desk 1") == "go to desk 1"
class FakeEnv:
    def __init__(s): s.sent=[]
    def step(s, a):
        s.sent.append(a[0]); ok = a[0].startswith("move")
        return [("You move the mug 1 to the desk 1." if ok else "Nothing happens.")], [0], [ok], {"won": [ok]}
from agent_lib import Meter
e=FakeEnv(); m=Meter(); ob,won,done=A._step(e,"put mug 1 in/on desk 1",m)
assert e.sent==["put mug 1 in/on desk 1","move mug 1 to desk 1"] and won and m.tool_calls==1, (e.sent,won)
e=FakeEnv(); A._step(e,"go to desk 1",m); assert e.sent==["go to desk 1"]
print("PUT/MOVE TESTS PASSED")
