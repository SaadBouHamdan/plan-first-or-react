"""Offline test: fake LLM + fake Wikipedia, checks the agent plumbing."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import agent_lib as L


class FakeLLM:
    """Scripted replies keyed on what the prompt asks for."""
    def __init__(self, react_script, plan, solver_answer, worker_answer="Qatar"):
        self.react_script = list(react_script)
        self.plan, self.solver_answer, self.worker_answer = plan, solver_answer, worker_answer

    def generate(self, messages, prefix="", max_new_tokens=256, stop=None,
                 meter=None, role="reasoning"):
        content = messages[0]["content"]
        n_in = len((content + prefix).split())  # word count as a stand-in for tokens
        if content.startswith(L.REACT_INSTR[:30]):
            reply = self.react_script.pop(0)
        elif content.startswith(L.PLANNER_INSTR[:30]):
            reply = self.plan
        elif content.startswith(L.SOLVER_INSTR[:30]):
            reply = self.solver_answer
        else:
            reply = self.worker_answer
        if stop:
            reply = L.cut_at_stop(reply, stop)
        if meter is not None:
            meter.add_call(role, n_in, len(reply.split()), 0.01)
        return reply


def fake_fetch(q):
    pages = {"2022 fifa world cup final": "The 2022 FIFA World Cup final was played at Lusail Stadium in Qatar.",
             "qatar": "Qatar is a country in West Asia with a population of about 2.9 million."}
    t = pages.get(q.lower())
    return {"title": q, "text": t} if t else None


def main():
    tmp = tempfile.mkdtemp()
    wiki = L.WikiTool(os.path.join(tmp, "cache.json"), fetch=fake_fetch)
    q = {"id": "t1", "question": "What is the population of the country that hosted the 2022 World Cup final?",
         "answer": "about 2.9 million", "type": "bridge", "level": "easy"}

    react_script = [
        " I need the venue first.\nAction 1: Search[2022 FIFA World Cup final]\nObservation 1: (model hallucinated this)",
        " The final was in Qatar.\nAction 2: Search[Qatar]",
        " Qatar has about 2.9 million people.\nAction 3: Finish[about 2.9 million]",
    ]
    plan = ("Plan: Find the venue.\n#E1 = Wikipedia[2022 FIFA World Cup final]\n"
            "Plan: Get the country.\n#E2 = LLM[Which country hosted it? Given: #E1]\n"
            "Plan: Population.\n#E3 = Wikipedia[#E2]\nQuestion: leaked next question")
    llm = FakeLLM(react_script, plan, "Answer: about 2.9 million\nextra line")

    r1 = L.run_one(q, "react", llm, wiki, "fake")
    r2 = L.run_one(q, "rewoo", llm, wiki, "fake")
    for r in (r1, r2):
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}, indent=1))
    print("---- react trace ----\n" + r1["trace"])
    print("---- rewoo trace ----\n" + r2["trace"])

    assert r1["pred"] == "about 2.9 million" and r1["em"] == 1.0 and r1["steps"] == 3
    assert r1["llm_calls"] == 3 and r1["tool_calls"] == 2 and r1["invalid_calls"] == 0
    assert "hallucinated" not in r1["trace"], "text after the action must be dropped"
    assert r2["pred"] == "about 2.9 million" and r2["em"] == 1.0
    assert r2["llm_calls_reasoning"] == 2 and r2["llm_calls_worker"] == 1 and r2["tool_calls"] == 2

    # invalid action path + budget exhaustion
    llm_bad = FakeLLM([" hmm I am not sure"] * 8, "I think the answer is Qatar.", "x")
    r3 = L.run_one(q, "react", llm_bad, wiki, "fake")
    r4 = L.run_one(q, "rewoo", llm_bad, wiki, "fake")
    assert r3["status"] == "budget_exhausted" and r3["invalid_calls"] == 8, r3
    assert r3["label"] == "invalid_call", r3["label"]
    assert r4["status"] == "invalid_plan" and r4["label"] == "invalid_call", r4

    # no-evidence path is cached and reported
    obs, ok = wiki("nonexistent page xyz")
    assert not ok and obs == "No evidence found."
    wiki.save()
    assert "nonexistent page xyz" in json.load(open(os.path.join(tmp, "cache.json")))

    # metrics
    assert L.exact_match("The Arthur's Magazine", "Arthur's Magazine") == 1.0
    assert L.f1("yes", "no") == 0.0 and abs(L.f1("Lusail Stadium Qatar", "Lusail Stadium") - 0.8) < 1e-9

    # resumable logging
    out = os.path.join(tmp, "res.jsonl")
    llm2 = FakeLLM(react_script * 2, plan, "about 2.9 million")
    L.run_pilot([q], llm2, wiki, out, "fake")
    L.run_pilot([q], llm2, wiki, out, "fake")   # second call must skip done runs
    assert sum(1 for _ in open(out)) == 2
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
