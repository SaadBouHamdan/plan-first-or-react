"""ReAct vs ReWOO on HotpotQA with a small local model.

Everything both agents share lives here: the LLM wrapper (token + time
accounting), the cached Wikipedia tool, the two agents, EM/F1 scoring,
and per-run logging. The only thing that differs between the agents is
the workflow.
"""
import json, os, re, string, time
from collections import Counter

# ---------------------------------------------------------------------------
# 1. LLM wrapper: one place that counts tokens and time for every call
# ---------------------------------------------------------------------------

class Meter:
    """Accumulates cost for one task run."""
    def __init__(self):
        self.calls = []          # one dict per LLM call
        self.tool_calls = 0
        self.tool_time = 0.0

    def add_call(self, role, n_in, n_out, seconds):
        self.calls.append({"role": role, "in": n_in, "out": n_out, "sec": seconds})

    def summary(self):
        return {
            "llm_calls": len(self.calls),
            "llm_calls_reasoning": sum(c["role"] != "worker" for c in self.calls),
            "llm_calls_worker": sum(c["role"] == "worker" for c in self.calls),
            "input_tokens": sum(c["in"] for c in self.calls),
            "output_tokens": sum(c["out"] for c in self.calls),
            "llm_time": round(sum(c["sec"] for c in self.calls), 3),
            "tool_calls": self.tool_calls,
            "tool_time": round(self.tool_time, 3),
        }


class HFChatLLM:
    """Wraps a Hugging Face model + tokenizer.

    generate(prompt_messages, prefix, ...) renders the chat template, appends
    `prefix` as the start of the assistant turn (used for ReAct's scratchpad),
    generates greedily and returns the new text. Thinking mode is turned off.
    """
    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer

    def render(self, messages, prefix=""):
        kw = dict(tokenize=False, add_generation_prompt=True)
        try:
            text = self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            text = self.tok.apply_chat_template(messages, **kw)
        return text + prefix

    def generate(self, messages, prefix="", max_new_tokens=256, stop=None,
                 meter=None, role="reasoning"):
        import torch
        text = self.render(messages, prefix)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        n_in = ids["input_ids"].shape[1]
        stopping = None
        if stop:
            from transformers import StoppingCriteria, StoppingCriteriaList
            tok = self.tok
            class StopOnStr(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    tail = tok.decode(input_ids[0][n_in:][-20:], skip_special_tokens=True)
                    return any(s in tail for s in stop)
            stopping = StoppingCriteriaList([StopOnStr()])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens,
                                      do_sample=False, stopping_criteria=stopping,
                                      pad_token_id=self.tok.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        new = out[0][n_in:]
        n_out = int(new.shape[0])
        reply = self.tok.decode(new, skip_special_tokens=True)
        reply = strip_think(reply)
        if stop:
            reply = cut_at_stop(reply, stop)
        if meter is not None:
            meter.add_call(role, n_in, n_out, sec)
        return reply


def strip_think(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.replace("<think>", "").replace("</think>", "")


def cut_at_stop(text, stop):
    idx = [text.find(s) for s in stop if s in text]
    return text[:min(idx)] if idx else text

# ---------------------------------------------------------------------------
# 2. Tools: cached Wikipedia (identical for both agents)
# ---------------------------------------------------------------------------

class WikiTool:
    """Wikipedia search -> first ~N characters of the best-matching page.

    Every response is cached to a JSON file, so reruns see exactly the same
    evidence (reproducibility) and repeat queries cost no network time.
    """
    API = "https://en.wikipedia.org/w/api.php"

    def __init__(self, cache_path, max_chars=1000, fetch=None):
        self.cache_path = cache_path
        self.max_chars = max_chars
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                self.cache = json.load(f)
        self._fetch = fetch or self._fetch_live

    def save(self):
        with open(self.cache_path, "w") as f:
            json.dump(self.cache, f)

    def _get(self, params):
        import requests
        params = {**params, "format": "json"}
        r = requests.get(self.API, params=params, timeout=20,
                         headers={"User-Agent": "COE549-student-project/0.1 (research use)"})
        r.raise_for_status()
        return r.json()

    def _fetch_live(self, query):
        res = self._get({"action": "query", "list": "search", "srsearch": query,
                         "srlimit": 1})
        if "query" not in res:            # API error payload (e.g. bad query)
            return None
        hits = res["query"]["search"]
        if not hits:
            return None
        title = hits[0]["title"]
        pages = self._get({"action": "query", "prop": "extracts", "explaintext": 1,
                           "titles": title, "redirects": 1})["query"]["pages"]
        page = next(iter(pages.values()))
        text = page.get("extract", "") or ""
        return {"title": title, "text": text}

    MAX_QUERY_CHARS = 250   # a ReWOO input like Wikipedia[#E1] can expand to a whole passage

    def __call__(self, query, meter=None):
        query = " ".join(query.split())[: self.MAX_QUERY_CHARS]
        key = query.strip().lower()
        t0 = time.perf_counter()
        if key not in self.cache:
            try:
                self.cache[key] = self._fetch(query.strip())
            except Exception as e:  # network or API error
                if meter is not None:
                    meter.tool_calls += 1
                    meter.tool_time += time.perf_counter() - t0
                return f"Tool error: {type(e).__name__}", False
        hit = self.cache[key]
        if meter is not None:
            meter.tool_calls += 1
            meter.tool_time += time.perf_counter() - t0
        if not hit or not hit.get("text"):
            return "No evidence found.", False
        text = " ".join(hit["text"].split())[: self.max_chars]
        return f"[{hit['title']}] {text}", True

# ---------------------------------------------------------------------------
# 3. Prompts (same two worked examples for both agents)
# ---------------------------------------------------------------------------

EX_Q1 = "Which magazine was started first, Arthur's Magazine or First for Women?"
EX_Q2 = "Were Pavel Urysohn and Leonid Levin known for the same type of work?"
EX_OBS = {
    "Arthur's Magazine": "[Arthur's Magazine] Arthur's Magazine (1844–1846) was an American literary periodical published in Philadelphia in the 19th century.",
    "First for Women": "[First for Women] First for Women is a woman's magazine published by Bauer Media Group in the USA. The magazine was started in 1989.",
    "Pavel Urysohn": "[Pavel Urysohn] Pavel Samuilovich Urysohn (1898–1924) was a Soviet mathematician who is best known for his contributions in dimension theory.",
    "Leonid Levin": "[Leonid Levin] Leonid Anatolievich Levin (born 1948) is a Soviet-American mathematician and computer scientist.",
}

REACT_INSTR = (
    "Answer the question by interleaving Thought, Action and Observation steps. "
    "Thought reasons about the current situation. Action must be exactly one of:\n"
    "(1) Search[query]: searches Wikipedia and returns the start of the best-matching page.\n"
    "(2) Finish[answer]: returns the final answer and ends the task. Keep the answer short "
    "(an entity, a number, a date, or yes/no).\n"
    "Write one Thought and one Action, then stop and wait for the Observation.\n\n"
    "Here are examples.\n\n"
)

REACT_EXAMPLES = f"""Question: {EX_Q1}
Thought 1: I need to find when each magazine was started.
Action 1: Search[Arthur's Magazine]
Observation 1: {EX_OBS["Arthur's Magazine"]}
Thought 2: Arthur's Magazine started in 1844. Now First for Women.
Action 2: Search[First for Women]
Observation 2: {EX_OBS["First for Women"]}
Thought 3: First for Women started in 1989, after 1844. Arthur's Magazine was first.
Action 3: Finish[Arthur's Magazine]

Question: {EX_Q2}
Thought 1: I need to find what each person is known for.
Action 1: Search[Pavel Urysohn]
Observation 1: {EX_OBS["Pavel Urysohn"]}
Thought 2: Urysohn was a mathematician. Now Leonid Levin.
Action 2: Search[Leonid Levin]
Observation 2: {EX_OBS["Leonid Levin"]}
Thought 3: Levin is also a mathematician, so they were known for the same type of work.
Action 3: Finish[yes]

"""

PLANNER_INSTR = (
    "For the following question, make a step-by-step plan that can solve it. For each "
    "plan step, say which tool to call and with what input, and store the result in an "
    "evidence variable #E1, #E2, ... that later steps can use. Tools:\n"
    "(1) Wikipedia[query]: searches Wikipedia and returns the start of the best-matching page.\n"
    "(2) LLM[instruction]: a language model that answers a short instruction; you can put "
    "evidence variables such as #E1 inside the instruction.\n"
    "Write every step as two lines exactly:\n"
    "Plan: <what this step does>\n#E<n> = <Tool>[<input>]\n"
    "Do not answer the question yourself; only write the plan.\n\n"
    "Here are examples.\n\n"
)

PLANNER_EXAMPLES = f"""Question: {EX_Q1}
Plan: Find when Arthur's Magazine was started.
#E1 = Wikipedia[Arthur's Magazine]
Plan: Find when First for Women was started.
#E2 = Wikipedia[First for Women]
Plan: Compare the two start dates.
#E3 = LLM[Which magazine was started first, given: #E1 and #E2]

Question: {EX_Q2}
Plan: Find what Pavel Urysohn is known for.
#E1 = Wikipedia[Pavel Urysohn]
Plan: Find what Leonid Levin is known for.
#E2 = Wikipedia[Leonid Levin]
Plan: Decide whether their work is of the same type.
#E3 = LLM[Were Pavel Urysohn and Leonid Levin known for the same type of work? Given: #E1 and #E2]

"""

SOLVER_INSTR = (
    "Solve the question using the plans and evidence below. The evidence may be "
    "incomplete or wrong; use it carefully. Reply with only the final answer, kept short "
    "(an entity, a number, a date, or yes/no).\n\n"
)

WORKER_INSTR = "Answer the instruction in one short sentence or phrase.\n\n"

# ---------------------------------------------------------------------------
# 4. Agents
# ---------------------------------------------------------------------------

REACT_STEP_TOKENS = 384   # pilot used 160, which cut long thoughts off before the Action

ACTION_RE = re.compile(r"Action\s*\d*\s*:\s*(Search|Finish)\s*\[(.*?)\]", re.S | re.I)


def run_react(question, llm, wiki, max_steps=8):
    meter = Meter()
    messages = [{"role": "user", "content": REACT_INSTR + REACT_EXAMPLES +
                 f"Question: {question}\nContinue from Thought 1."}]
    scratch = ""
    invalid = 0
    tool_fail = 0
    answer, status = None, "budget_exhausted"
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        prefix = scratch + f"Thought {step}:"
        out = llm.generate(messages, prefix=prefix, max_new_tokens=REACT_STEP_TOKENS,
                           stop=["\nObservation", "Observation:"], meter=meter)
        step_text = f"Thought {step}:" + out.rstrip()
        m = ACTION_RE.search(step_text)
        if not m:
            invalid += 1
            obs = "Invalid action. Use Search[query] or Finish[answer]."
        else:
            kind, arg = m.group(1).lower(), m.group(2).strip()
            step_text = step_text[: m.end()]          # drop anything after the action
            if kind == "finish":
                scratch += step_text + "\n"
                answer, status = arg, "finished"
                break
            obs, ok = wiki(arg, meter=meter)
            tool_fail += (not ok)
        scratch += step_text + f"\nObservation {step}: {obs}\n"
    wall = time.perf_counter() - t0
    return {"method": "react", "pred": answer, "status": status, "steps": step,
            "invalid_calls": invalid, "tool_failures": tool_fail,
            "wall_time": round(wall, 3), **meter.summary(), "trace": scratch}


PLAN_RE = re.compile(r"#E(\d+)\s*=\s*(Wikipedia|LLM)\s*\[(.*)\]", re.I)


def parse_plan(text):
    """Return list of (plan_text, var, tool, arg). Lines that look like steps but
    don't parse are counted as invalid."""
    steps, invalid, last_plan = [], 0, ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("plan"):
            last_plan = line.split(":", 1)[-1].strip()
            continue
        m = PLAN_RE.search(line)
        if m:
            steps.append((last_plan, f"#E{m.group(1)}", m.group(2), m.group(3).strip()))
        elif line.startswith("#E"):
            invalid += 1
    return steps, invalid


def substitute(arg, evidence):
    # replace longest variable names first so #E12 isn't hit by #E1
    for var in sorted(evidence, key=len, reverse=True):
        arg = arg.replace(var, evidence[var])
    return arg


def run_rewoo(question, llm, wiki, max_steps=8):
    meter = Meter()
    t0 = time.perf_counter()
    # Planner: 1 LLM call
    plan_msgs = [{"role": "user", "content": PLANNER_INSTR + PLANNER_EXAMPLES +
                  f"Question: {question}"}]
    plan_text = llm.generate(plan_msgs, max_new_tokens=400, meter=meter, role="planner",
                             stop=["\nQuestion:"])
    steps, invalid = parse_plan(plan_text)
    steps = steps[:max_steps]
    # Workers: run tools, fill evidence (no reasoning LLM between tools)
    evidence, tool_fail, worker_log = {}, 0, []
    for plan, var, tool, arg in steps:
        filled = substitute(arg, evidence)
        if tool.lower() == "wikipedia":
            ev, ok = wiki(filled, meter=meter)
        else:
            ev = llm.generate([{"role": "user", "content": WORKER_INSTR + filled}],
                              max_new_tokens=64, meter=meter, role="worker").strip()
            ok = bool(ev)
        tool_fail += (not ok)
        evidence[var] = ev
        worker_log.append(f"Plan: {plan}\n{var} = {tool}[{arg}]\nEvidence: {ev}")
    # Solver: 1 LLM call
    if steps:
        body = "\n\n".join(worker_log)
        solve_msgs = [{"role": "user", "content": SOLVER_INSTR + body +
                       f"\n\nQuestion: {question}\nAnswer:"}]
        ans = llm.generate(solve_msgs, max_new_tokens=48, meter=meter, role="solver")
        answer = ans.strip().splitlines()[0].strip() if ans.strip() else ""
        answer = re.sub(r"^(final\s+)?answer\s*:\s*", "", answer, flags=re.I)
        status = "finished"
    else:
        answer, status = None, "invalid_plan"
        invalid = max(invalid, 1)
    wall = time.perf_counter() - t0
    return {"method": "rewoo", "pred": answer, "status": status, "steps": len(steps),
            "invalid_calls": invalid, "tool_failures": tool_fail,
            "wall_time": round(wall, 3), **meter.summary(),
            "trace": plan_text + "\n\n---\n\n" + "\n\n".join(worker_log)}

# ---------------------------------------------------------------------------
# 5. Scoring (standard HotpotQA / SQuAD normalization)
# ---------------------------------------------------------------------------

def normalize(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize(pred) == normalize(gold))


def f1(pred, gold):
    p, g = normalize(pred), normalize(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        if p != g:
            return 0.0
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def failure_label(r):
    """First-pass automatic label; refine 'wrong_answer' by hand later
    (retrieval miss vs reasoning error vs stale plan)."""
    if r["em"] == 1.0:
        return "correct"
    if r["status"] == "invalid_plan" or (r["invalid_calls"] > 0 and r["pred"] is None):
        return "invalid_call"
    if r["status"] == "budget_exhausted":
        return "budget_exhausted"
    if r["tool_failures"] > 0:
        return "tool_error_or_no_evidence"
    return "wrong_answer"

# ---------------------------------------------------------------------------
# 6. Running and logging
# ---------------------------------------------------------------------------

def run_one(example, method, llm, wiki, model_id):
    fn = run_react if method == "react" else run_rewoo
    r = fn(example["question"], llm, wiki)
    r.update({"qid": example["id"], "question": example["question"],
              "gold": example["answer"], "type": example.get("type"),
              "level": example.get("level"), "model": model_id})
    r["em"] = exact_match(r["pred"], r["gold"])
    r["f1"] = round(f1(r["pred"], r["gold"]), 4)
    r["label"] = failure_label(r)
    return r


def run_pilot(examples, llm, wiki, out_path, model_id, methods=("react", "rewoo")):
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                d = json.loads(line)
                done.add((d["qid"], d["method"]))
    with open(out_path, "a") as f:
        for i, ex in enumerate(examples, 1):
            order = list(methods) if i % 2 else list(methods)[::-1]   # alternate who goes first
            for m in order:
                if (ex["id"], m) in done:
                    continue
                r = run_one(ex, m, llm, wiki, model_id)
                f.write(json.dumps(r) + "\n")
                f.flush()
                wiki.save()
                print(f"[{i}/{len(examples)}] {m:6s} EM={r['em']:.0f} F1={r['f1']:.2f} "
                      f"tokens_in={r['input_tokens']:5d} time={r['wall_time']:6.1f}s "
                      f"label={r['label']}  pred={r['pred']!r}  gold={r['gold']!r}")
    return out_path
