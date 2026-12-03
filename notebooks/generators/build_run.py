import json

lib = open("agent_lib.py").read()

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": s})

md("""# HotpotQA run: ReAct vs ReWOO with Qwen3.5-4B

**Goal:** the main HotpotQA comparison (RQ1 and RQ2) on **200 questions** (about 2 hours on a Kaggle T4). Set `N_QUESTIONS = 10` for a quick check first.\n\n**Changes since the pilot:** ReAct gets 384 tokens per step (160 cut long thoughts off), Wikipedia queries are capped at 250 characters, and the agent that runs first alternates between questions so neither always gets the warm cache.

Both agents use the **same model, same Wikipedia tool, same two worked examples**. Only the workflow differs.

**How to run on Kaggle:** verify your phone number on Kaggle, then in the right panel set **Accelerator → GPU T4 x2** and **Internet → On**. Run the cells top to bottom, or use **Save Version → Save & Run All** to run in the background.
**How to run on Colab:** `Runtime → Change runtime type → T4 GPU`, then run the cells top to bottom.

At the end, download `results_hotpotqa.jsonl` and send it back for analysis.""")

md("## 1. Install packages")
code("""!pip -q install -U transformers accelerate datasets bitsandbytes requests pandas
# Optional speed-up for Qwen3.5's linear-attention layers (safe to skip if it fails):
# !pip -q install flash-linear-attention causal-conv1d""")

md("""## 2. Settings
Change `N_QUESTIONS` to run more questions. If the main model fails to load, the notebook falls back automatically and records which model it used.""")
code("""MODEL_ID    = "Qwen/Qwen3.5-4B"                 # main model
FALLBACK_ID = "Qwen/Qwen3-4B-Instruct-2507"     # plain text-only 4B, used only if the main one fails
LOAD_4BIT   = True        # 4-bit NF4 quantization (bitsandbytes), ~3 GB of weights
N_QUESTIONS = 200         # number of HotpotQA questions (pilot used 10)
SEED        = 0           # fixes which questions are sampled
USE_DRIVE   = True        # save cache + results to Google Drive so nothing is lost on disconnect

import os
ON_KAGGLE = os.path.exists("/kaggle/working")
if ON_KAGGLE:
    OUT_DIR = "/kaggle/working/coe549_rewoo"      # saved with each notebook version
    print("Running on Kaggle (check: Accelerator = GPU T4 x2, Internet = On)")
elif USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        OUT_DIR = '/content/drive/MyDrive/coe549_rewoo'
    except Exception as e:
        print("Drive not available, saving locally:", e)
        OUT_DIR = '/content/coe549_rewoo'
else:
    OUT_DIR = '/content/coe549_rewoo'
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_PATH   = f"{OUT_DIR}/wiki_cache.json"
RESULTS_PATH = f"{OUT_DIR}/results_hotpotqa.jsonl"
print("Saving to", OUT_DIR)""")

md("## 3. Shared library (tools, both agents, scoring, logging)\nThis cell writes `agent_lib.py`. You don't need to edit it.")
code("%%writefile agent_lib.py\n" + lib)

md("## 4. Load the model")
code("""import torch, time
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")

DTYPE = torch.float16   # T4 has no native bf16; switch to torch.bfloat16 on A100/L4 if outputs look broken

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
    print("Main model failed to load:", str(e)[:300]); print("Falling back to", FALLBACK_ID)
    tok, model = load(FALLBACK_ID); USED_MODEL = FALLBACK_ID
print(f"Loaded {USED_MODEL} in {time.time()-t0:.0f}s, "
      f"GPU memory used: {torch.cuda.memory_allocated()/1e9:.2f} GB")""")

md("## 5. Smoke tests: one LLM call and one Wikipedia call")
code("""import importlib, agent_lib as L
importlib.reload(L)
llm  = L.HFChatLLM(model, tok)
wiki = L.WikiTool(CACHE_PATH)

m = L.Meter()
print("LLM says:", llm.generate([{"role": "user", "content": "What is the capital of France? Answer in one word."}],
                                max_new_tokens=20, meter=m))
print(m.summary())
print()
print(wiki("Lusail Stadium")[0][:300])""")

md("## 6. Load and sample HotpotQA questions")
code("""from datasets import load_dataset
import random
try:
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
except Exception as e:
    print("Retrying with the old dataset name:", str(e)[:150])
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
print(len(ds), "validation questions")

rng = random.Random(SEED)
idx = rng.sample(range(len(ds)), N_QUESTIONS)
examples = [{"id": ds[i]["id"], "question": ds[i]["question"], "answer": ds[i]["answer"],
             "type": ds[i]["type"], "level": ds[i]["level"]} for i in idx]
for e in examples: print("-", e["question"], "->", e["answer"])""")

md("## 7. Look at one question with both agents\nRead the traces: does ReAct write valid `Search[...]` actions? Does ReWOO write a parseable plan?")
code("""ex = examples[0]
for method in ["react", "rewoo"]:
    r = L.run_one(ex, method, llm, wiki, USED_MODEL)
    print(f"===== {method.upper()} | pred={r['pred']!r} gold={r['gold']!r} | EM={r['em']} "
          f"| input tokens={r['input_tokens']} | LLM calls={r['llm_calls']} | {r['wall_time']}s | {r['label']}")
    print(r["trace"][:3000]); print()
wiki.save()""")

md("## 8. Run the pilot (both agents on all sampled questions)\nResults are appended to the JSONL file after every run, so if Colab disconnects, just rerun this cell and it continues where it stopped.")
code("""L.run_pilot(examples, llm, wiki, RESULTS_PATH, USED_MODEL)""")

md("## 9. Summary")
code("""import pandas as pd, json
df = pd.DataFrame([json.loads(l) for l in open(RESULTS_PATH)])
summary = df.groupby("method").agg(
    n=("qid", "count"), EM=("em", "mean"), F1=("f1", "mean"),
    input_tokens=("input_tokens", "mean"), output_tokens=("output_tokens", "mean"),
    llm_calls=("llm_calls", "mean"), tool_calls=("tool_calls", "mean"),
    seconds=("wall_time", "mean"), llm_seconds=("llm_time", "mean"), tool_seconds=("tool_time", "mean"),
    runs_with_invalid_call=("invalid_calls", lambda s: (s > 0).mean()))
display(summary.round(3))
display(pd.crosstab(df["label"], df["method"]))

r, w = summary.loc["react"], summary.loc["rewoo"]
print(f"ReWOO uses {100*(1 - w.input_tokens/r.input_tokens):.1f}% fewer input tokens, "
      f"{100*(1 - w.seconds/r.seconds):.1f}% less wall time and "
      f"{100*(1 - w.llm_seconds/r.llm_seconds):.1f}% less LLM time than ReAct.")
print("Pilot rule (HotpotQA part): share of runs with an invalid call should be under ~30% ->",
      dict(summary["runs_with_invalid_call"].round(2)))""")

md("## 10. Download the results\nOn Kaggle: open the **Output** tab (right panel, or the saved version's page) and download `coe549_rewoo/results_hotpotqa.jsonl`. On Colab: this cell downloads it (it's also on your Google Drive in `coe549_rewoo/`).")
code("""if ON_KAGGLE:
    print("Download from the Output panel:", RESULTS_PATH)
else:
    try:
        from google.colab import files
        files.download(RESULTS_PATH)
    except Exception:
        print("Results are at", RESULTS_PATH)""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("run_hotpotqa.ipynb", "w"), indent=1)
print("cells:", len(cells))
