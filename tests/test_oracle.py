"""Offline test of oracle_lib with a fake ALFWorld game (closed cabinet, mug elsewhere)."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import oracle_lib as O
from test_alfworld import PROMPTS

INIT = ("-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room. Looking quickly around you, "
        "you see a cabinet 1, a countertop 1, a countertop 2, and a sinkbasin 1.\n\n"
        "Your task is to: put a clean mug in cabinet 1.")


class Game:
    def __init__(self):
        self.loc, self.opened, self.holding, self.clean, self.won = None, False, False, False, False

    def reset(self):
        return [INIT], {"extra.gamefile": ["/d/valid_unseen/pick_clean_then_place_in_recep-Mug-None-Cabinet-1/trial_1/game.tw-pddl"]}

    def step(self, actions):
        a, ob = actions[0], "Nothing happens."
        if a.startswith("go to "):
            self.loc = a[6:]
            if self.loc == "cabinet 1" and not self.opened:
                ob = "You arrive at loc 2. The cabinet 1 is closed."
            else:
                stuff = {"countertop 2": "a mug 2, and a spoon 1", "cabinet 1": "a plate 1"}.get(self.loc)
                ob = f"You arrive at loc 2. On the {self.loc}, you see " + (stuff + "." if stuff else "nothing.")
        elif a == "open cabinet 1" and self.loc == "cabinet 1":
            self.opened, ob = True, "You open the cabinet 1. The cabinet 1 is open. In it, you see a plate 1."
        elif a == "take mug 2 from countertop 2" and self.loc == "countertop 2":
            self.holding, ob = True, "You pick up the mug 2 from the countertop 2."
        elif a == "clean mug 2 with sinkbasin 1" and self.holding and self.loc == "sinkbasin 1":
            self.clean, ob = True, "You clean the mug 2 using the sinkbasin 1."
        elif a in ("put mug 2 in/on cabinet 1", "move mug 2 to cabinet 1") and self.holding and self.loc == "cabinet 1" and self.opened:
            self.won, ob = self.clean, "You put the mug 2 in/on the cabinet 1."
        return [ob], [0], [self.won], {"won": [self.won]}

    def close(self):
        pass


class TW:
    def __init__(self):
        self.game_files, self.n_envs = [], 0
    def init_env(self, batch_size):
        self.n_envs += 1
        return Game()


class PlannerLLM:
    """Uses the survey: checks that it is in the prompt, then plans with the right ids."""
    def __init__(self):
        self.prompts = []
    def generate(self, messages, max_new_tokens=256, stop=None, meter=None, role="llm", prefix=""):
        p = messages[0]["content"]
        self.prompts.append(p)
        if meter:
            meter.add_call(role, len(p.split()), 20, 0.0)
        return ("> go to countertop 2\n> take mug 2 from countertop 2\n> go to sinkbasin 1\n"
                "> clean mug 2 with sinkbasin 1\n> go to cabinet 1\n> open cabinet 1\n> put mug 2 in/on cabinet 1\n")


# receptacle parsing
assert O.receptacles(INIT) == ["cabinet 1", "countertop 1", "countertop 2", "sinkbasin 1"], O.receptacles(INIT)

# survey text: closed place flagged, contents with instance numbers
g = Game(); g.reset()
survey, n = O.survey_room(g, INIT)
print(survey)
assert "- cabinet 1 (closed, open it first): a plate 1" in survey
assert "- countertop 2: a mug 2, and a spoon 1" in survey
assert "- countertop 1: nothing" in survey
assert n == 5  # 4 visits + 1 open

# full game: survey in one env, plan in a fresh env, success, survey shown to the planner
tw, llm = TW(), PlannerLLM()
r = O.run_game_oracle(tw, "/d/valid_unseen/pick_clean_then_place_in_recep-Mug-None-Cabinet-1/trial_1/game.tw-pddl",
                      PROMPTS, llm, "fake")
assert tw.n_envs == 2, "survey and plan must use separate copies of the game"
assert "The room has been surveyed for you" in llm.prompts[0] and "a mug 2" in llm.prompts[0]
assert r["success"] == 1.0 and r["method"] == "rewoo_oracle" and r["survey_actions"] == 5, r
assert r["llm_calls"] == 1
print("result:", {k: r[k] for k in ("success", "steps", "invalid_actions", "llm_calls", "label", "survey_actions")})

# resume logic
out = os.path.join(tempfile.mkdtemp(), "o.jsonl")
gf = "/d/valid_unseen/pick_clean_then_place_in_recep-Mug-None-Cabinet-1/trial_1/game.tw-pddl"
O.run_all(TW(), [gf], PROMPTS, PlannerLLM(), out, "fake")
O.run_all(TW(), [gf], PROMPTS, PlannerLLM(), out, "fake")
assert sum(1 for _ in open(out)) == 1
print("\nALL ORACLE TESTS PASSED")
