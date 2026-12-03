import json

agent_lib = open("agent_lib.py").read()
alf_lib = open("alfworld_lib.py").read()

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": s})

md("""# Pilot 2: ReAct vs ReWOO on ALFWorld with Qwen3.5-4B

**Goal:** check whether the 4B model can handle tasks where **tool results decide the next action** (control dependencies), and get first numbers on **12 games** (2 per task type).

- **ReAct** follows the original ReAct ALFWorld setup: two worked examples of the same task type, one action per LLM call, up to 50 steps.
- **ReWOO** (plan-first): one Planner call writes the whole action sequence before seeing anything; the actions are then executed blindly. Its examples are the **same** two ReAct examples with thoughts and observations removed.

**Pilot rule (decided in advance):** keep 4B if ReAct succeeds on at least ~10% of games; otherwise move to Qwen3.5-9B.

**Kaggle:** Accelerator **GPU T4 x2**, Internet **On**. Run the cells in order. **Sections 1-2 don't need the GPU**: if ALFWorld fails to install, stop there and send a screenshot.""")

md("## 1. Install ALFWorld and download its game files (no GPU needed)")
code("""!pip -q install alfworld
!pip -q install -U transformers accelerate bitsandbytes requests pandas pyyaml""")
code("""# Python 3.13 fix for TextWorld (PEP 667): `locals().update(...)` no longer reaches
# `eval`, so game text generation fails with "NameError: name 'r' is not defined".
# Patch the installed file on disk, before textworld is imported.
import importlib.util, pathlib, sys
root = pathlib.Path(importlib.util.find_spec("textworld").submodule_search_locations[0])
f = root / "envs" / "pddl" / "textgen" / "__init__.py"
src = f.read_text()
old = "value = eval(self.expression)"
new = "value = eval(self.expression, globals(), {**locals(), **context['variables']})"
if old in src:
    f.write_text(src.replace(old, new)); print("patched", f)
else:
    print("already patched" if new in src else "pattern not found - check the file")
for i, line in enumerate(f.read_text().splitlines(), 1):
    if "eval(" in line:
        print(i, line.strip())
if "textworld.envs.pddl.textgen" in sys.modules:
    print("textworld was already imported: Run > Restart, then Run All")""")
code("""import os, subprocess
os.environ["ALFWORLD_DATA"] = "/tmp/alfworld_data"      # outside /kaggle/working, so it isn't saved as output
os.makedirs(os.environ["ALFWORLD_DATA"], exist_ok=True)
print(subprocess.run(["alfworld-download"], capture_output=True, text=True).stdout[-1500:])
!ls $ALFWORLD_DATA $ALFWORLD_DATA/json_2.1.1 | head -20""")

md("## 2. Settings, config and prompts, and an environment check")
code("""MODEL_ID    = "Qwen/Qwen3.5-4B"
FALLBACK_ID = "Qwen/Qwen3-4B-Instruct-2507"
LOAD_4BIT   = True
GAMES_PER_TYPE = 2       # 6 task types -> 12 games for the pilot
SEED        = 0

import os, json, yaml, random, requests
ON_KAGGLE = os.path.exists("/kaggle/working")
OUT_DIR = "/kaggle/working/coe549_rewoo" if ON_KAGGLE else "/content/coe549_rewoo"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = f"{OUT_DIR}/results_alfworld_pilot2.jsonl"

# ALFWorld's own base config and the original ReAct ALFWorld examples
CFG_URL = "https://raw.githubusercontent.com/alfworld/alfworld/master/configs/base_config.yaml"
PROMPT_URL = "https://raw.githubusercontent.com/ysymyth/ReAct/master/prompts/alfworld_3prompts.json"
config = yaml.safe_load(requests.get(CFG_URL, timeout=30).text)
prompts = requests.get(PROMPT_URL, timeout=30).json()
json.dump(prompts, open(f"{OUT_DIR}/alfworld_react_prompts.json", "w"))
print("prompt keys:", sorted(k for k in prompts if k.startswith("react_"))[:12])

try:
    from alfworld.agents.environment import get_environment
    EnvClass = get_environment(config["env"]["type"])
except ImportError:
    import alfworld.agents.environment as E
    EnvClass = getattr(E, config["env"]["type"])
tw_env = EnvClass(config, train_eval="eval_out_of_distribution")   # the 134 unseen games used by ReAct
all_games = sorted(tw_env.game_files)
print(len(all_games), "games in the unseen split")""")

code("""%%writefile agent_lib.py
""" + agent_lib)
code("""%%writefile alfworld_lib.py
""" + alf_lib)

code("""import importlib, re, alfworld_lib as A
importlib.reload(A)
# 2 games per task type, sampled with a fixed seed
by_type = {}
for g in all_games:
    by_type.setdefault(A.task_type(g)[0], []).append(g)
rng = random.Random(SEED)
games = []
for t in sorted(by_type):
    games += rng.sample(by_type[t], GAMES_PER_TYPE)
print({t: len(v) for t, v in by_type.items()})

# environment check: load one game, do one action
env = A.make_single_game_env(tw_env, games[0])
obs, info = env.reset()
print(A.clean_initial_obs(obs[0]))
print("->", env.step(["look"])[0][0][:200])
env.close()
# which wording does this ALFWorld version use for placing objects? (old: put X in/on Y, new: move X to Y)
grammar = open(os.path.join(os.environ["ALFWORLD_DATA"], "logic", "alfred.twl2")).read()
print("grammar:", sorted(set(l.strip()[:60] for l in grammar.splitlines() if "put" in l or "move" in l))[:8])""")

md("## 3. Load the model (GPU)")
code("""import torch, time
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
DTYPE = torch.float16

def load(model_id):
    kw = dict(device_map={"": 0})   # one GPU only, so timings are clean
    if LOAD_4BIT:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=DTYPE, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPE, **kw)
    except Exception as e1:
        print("AutoModelForCausalLM failed, trying the image-text class:", str(e1)[:200])
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=DTYPE, **kw)
    model.eval()
    return tok, model

t0 = time.time()
try:
    tok, model = load(MODEL_ID); USED_MODEL = MODEL_ID
except Exception as e:
    print("Main model failed:", str(e)[:300]); tok, model = load(FALLBACK_ID); USED_MODEL = FALLBACK_ID
import agent_lib as L
llm = L.HFChatLLM(model, tok)
print(f"Loaded {USED_MODEL} in {time.time()-t0:.0f}s, GPU memory {torch.cuda.memory_allocated()/1e9:.2f} GB")""")

md("## 4. One game with both agents\nRead the traces: does ReAct write valid actions (`go to ...`, `take ... from ...`)? Does ReWOO write a parseable plan?")
code("""for m in ["react", "rewoo"]:
    r = A.run_game(tw_env, games[0], m, prompts, llm, USED_MODEL)
    print(f"===== {m.upper()} | {r['task']} | success={r['success']} steps={r['steps']} "
          f"invalid={r['invalid_actions']} tokens_in={r['input_tokens']} {r['wall_time']}s {r['label']}")
    print(r["trace"][:4000]); print()""")

md("## 5. Run the pilot (12 games, both agents)\nResults are appended after every game; rerun this cell to resume after a disconnect.")
code("""A.run_pilot(tw_env, games, prompts, llm, RESULTS_PATH, USED_MODEL)""")

md("## 6. Summary and the pilot decision")
code("""import pandas as pd
df = pd.DataFrame([json.loads(l) for l in open(RESULTS_PATH)])
summary = df.groupby("method").agg(
    n=("game", "count"), success=("success", "mean"), steps=("steps", "mean"),
    invalid_actions=("invalid_actions", "mean"), input_tokens=("input_tokens", "mean"),
    llm_calls=("llm_calls", "mean"), seconds=("wall_time", "mean"), llm_seconds=("llm_time", "mean"))
display(summary.round(3))
display(df.pivot_table(index="task_type", columns="method", values="success", aggfunc="mean"))
display(pd.crosstab(df["label"], df["method"]))
react_sr = summary.loc["react", "success"]
print(f"Pilot rule: ReAct success = {react_sr:.0%} ->",
      "KEEP 4B" if react_sr >= 0.10 else "MOVE TO Qwen3.5-9B")""")

md("## 7. Download\nKaggle: **Output** tab → `coe549_rewoo/results_alfworld_pilot2.jsonl`. Send it back for analysis.")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("pilot2_alfworld.ipynb", "w"), indent=1)
print("cells:", len(cells))
