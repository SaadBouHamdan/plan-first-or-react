import json

lib = open("agent_lib.py").read()

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": s})

md("""# Bridge-example ablation: ReAct vs ReWOO on the 159 bridge questions (Qwen3.5-4B)

**Why:** in the main run ReWOO lost only on *bridge* questions, and 30 of 31 plans that needed an earlier result wrote a descriptive placeholder instead of `#E2`. Both worked examples were *comparison* questions, so the planner never saw how to chain a result.

**What changes:** the second worked example (Urysohn / Levin, comparison) is replaced by a **bridge** example from the HotpotQA *train* set (Colorado orogeny -> High Plains -> elevation), for **both** agents, each in its own format. Everything else is identical to the main run: model, tools, step limit, scoring. Only the 159 bridge questions from the main run are used, so results compare directly.

**Kaggle:** Accelerator **GPU T4 x2**, Internet **On**, Persistence **Files only**. Results are saved after every run; rerun section 8 to resume.""")

md("## 1. Install packages")
code("""!pip -q install -U transformers accelerate datasets bitsandbytes requests pandas
# Optional speed-up for Qwen3.5's linear-attention layers (safe to skip if it fails):
# !pip -q install flash-linear-attention causal-conv1d""")

md("""## 2. Settings
If the main model fails to load, the notebook falls back automatically and records which model it used.""")
code("""MODEL_ID    = "Qwen/Qwen3.5-4B"                 # main model
FALLBACK_ID = "Qwen/Qwen3-4B-Instruct-2507"     # plain text-only 4B, used only if the main one fails
LOAD_4BIT   = True        # 4-bit NF4 quantization (bitsandbytes), ~3 GB of weights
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
RESULTS_PATH = f"{OUT_DIR}/results_hotpotqa_bridge_ablation.jsonl"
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

md("## 6. Load the 159 bridge questions from the main run")
code("""from datasets import load_dataset
import random
try:
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
except Exception as e:
    print("Retrying with the old dataset name:", str(e)[:150])
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
print(len(ds), "validation questions")

BRIDGE_IDS = ["5a716eeb5542994082a3e82e", "5a7415cf55429979e28828a6", "5a74c1c05542996c70cfadd8", "5a74f63e5542993748c89758", "5a75377c55429929fddd8514", "5a760dcd5542994ccc9186a1", "5a7633ff5542994ccc918712", "5a7663665542992d0ec060d3", "5a7905f555429974737f7947", "5a7982435542994bb945701f", "5a79dae35542994f819ef0d3", "5a7a06485542990198eaf04e", "5a7a33a35542994f819ef14c", "5a7b6e1d5542997c3ec9716e", "5a7c25895542997c3ec972e6", "5a7c49dc55429935c91b514f", "5a7c6b6655429935c91b519a", "5a7c6c9d554299683c1c6302", "5a7c762d55429935c91b51c7", "5a7cb2ed5542990527d55505", "5a7cb9985542990527d55514", "5a7cd28c554299452d57ba80", "5a7d68e25542995f4f402270", "5a7d93945542990b8f5039b8", "5a7dafe15542991319bc93f3", "5a7de14a5542991319bc93fc", "5a7e0ed25542991319bc9424", "5a7ea14655429930675135ab", "5a7f66f155429969796c1a33", "5a7f7ca25542994857a76747", "5a80071f5542992bc0c4a684", "5a802ff25542992bc0c4a6d2", "5a808f96554299485f598655", "5a80ad19554299485f5986a8", "5a81418455429903bc27b95f", "5a8182e255429938b614234d", "5a82678a5542995ce29dccfa", "5a82bc7455429940e5e1a926", "5a8367c1554299334474600e", "5a83c9445542992ef85e2360", "5a84abaf5542997b5ce3ff06", "5a84f8555542997175ce1f3a", "5a8545ba5542997b5ce3ffdd", "5a85ac1e5542997b5ce4001f", "5a85fb5e5542994775f606df", "5a861c0d5542994775f606f7", "5a86296a55429960ec39b631", "5a86ed6155429960ec39b6d9", "5a8796345542994846c1cda3", "5a88644455429938390d3f3f", "5a887bc0554299206df2b2b6", "5a889d18554299206df2b310", "5a88b513554299206df2b338", "5a89019a5542995153361259", "5a8901a2554299515336125a", "5a8a03985542992e4fca84d6", "5a8a2a5555429930ff3c0ccc", "5a8a39b355429930ff3c0d13", "5a8b56d655429949d91db557", "5a8bd9c95542997f31a41de2", "5a8c493e554299653c1aa020", "5a8c7623554299653c1aa07a", "5a8cfa2e554299585d9e378b", "5a8d75f35542994ba4e3dc8b", "5a8da70a5542994ba4e3dcea", "5a8db2105542994ba4e3dd04", "5a8db788554299653c1aa145", "5a8e0dbd554299068b959e3e", "5a8e2147554299068b959e67", "5a8f06075542995b44241f2d", "5a8f0986554299458435d535", "5a8fab8c5542995b4424208a", "5ab21682554299722f9b4ca9", "5ab27587554299449642c8af", "5ab28a87554299449642c8ec", "5ab28b12554299449642c8ee", "5ab28c73554299340b525512", "5ab29956554299194fa9342d", "5ab2da99554299194fa93544", "5ab36c3f55429969a97a8146", "5ab3c05d55429969a97a81aa", "5ab3d69255429969a97a81c9", "5ab4355555429942dd415ee3", "5ab48a7c5542991751b4d7ab", "5ab4bea15542990594ba9cae", "5ab55455554299488d4d993b", "5ab576dc5542997d4ad1f13d", "5ab5ac345542992aa134a37f", "5ab61668554299488d4d9aa6", "5ab6c63755429953192ad38b", "5ab7ba7555429928e1fe38b5", "5ab7d33d5542992aa3b8c859", "5ab865235542992aa3b8c8db", "5ab870ee5542990e739ec8f6", "5ab9560855429970cfb8ea73", "5ab972485542996be20204f6", "5abb2a5f5542996cc5e49fca", "5abbf9b355429931dba145fe", "5abcf70b55429959677d6b7e", "5abda4dd55429965af743d95", "5abdf72055429976d4830a37", "5abe3c7555429965af743ea5", "5abe67ae5542991f6610616b", "5abea7c25542990832d3a068", "5abffd10554299012d1db556", "5ac06191554299294b218fab", "5ac0a18a5542992a796ded41", "5ac0c84a554299012d1db633", "5ac2509755429951e9e68543", "5ac2c22e5542990b17b15485", "5ac2eaab5542990b17b154a4", "5ac4ecea55429919431739fd", "5ac51a055542994611c8b390", "5ac54cef5542993e66e822da", "5ac559bd5542993e66e82328", "5ac55e835542993e66e82375", "5adbd1d25542994650320bf6", "5adc3a7055429947ff173913", "5ade007e5542997545bbbdf4", "5ade66e1554299728e26c713", "5ade99ad554299728e26c75d", "5adebc51554299728e26c799", "5adf8ade5542993344016ce8", "5adfa6c7554299025d62a326", "5adfd0d655429942ec259b4e", "5adff45c55429925eb1afb8c", "5ae038e955429942ec259c4d", "5ae08dad55429945ae9593b9", "5ae0cddc55429945ae959459", "5ae1319c55429920d5234301", "5ae16bce5542997b2ef7d1e8", "5ae1c3cd554299492dc91b87", "5ae1d32a554299492dc91b9c", "5ae1fa2b5542997f29b3c1df", "5ae1faf15542997f29b3c1e3", "5ae2133e554299495565d9e3", "5ae238375542994d89d5b39a", "5ae26197554299495565da51", "5ae28b76554299495565daa8", "5ae320f855429928c4239620", "5ae3294155429928c423963d", "5ae32ce75542992f92d8223d", "5ae356045542990afbd1e10d", "5ae361d15542990afbd1e126", "5ae3dc205542992f92d823a1", "5ae491155542995ad6573da3", "5ae4a2e25542996836b02cee", "5ae4f6c755429960a22e022a", "5ae528ed5542993aec5ec16e", "5ae608f2554299546bf83026", "5ae610e55542995703ce8ae1", "5ae629215542995703ce8b34", "5ae6316d5542996de7b71b87", "5ae650fb55429929b0807b2e", "5ae707a25542991bbc9761a7", "5ae72c7d5542991e8301cb91", "5ae791245542997b22f6a7a3", "5ae7b001554299540e5a5645", "5ae7c5ef5542993210983f44"]
want = set(BRIDGE_IDS)
examples = [{"id": d["id"], "question": d["question"], "answer": d["answer"],
             "type": d["type"], "level": d["level"]} for d in ds if d["id"] in want]
examples.sort(key=lambda e: BRIDGE_IDS.index(e["id"]))
assert len(examples) == 159 and all(e["type"] == "bridge" for e in examples), len(examples)
print(len(examples), "bridge questions loaded")""")

md("""## 7b. The ablation: swap the second worked example for a bridge example
Overrides the prompt examples in the library for both agents. It must run after every `importlib.reload` (it does: it sits right before the runs). The first example (Arthur's Magazine) is unchanged.""")
code(r'''import agent_lib as L
BQ = "What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?"
OBS_CO = "[Colorado orogeny] The Colorado orogeny was an episode of mountain building (an orogeny) in Colorado and surrounding areas. The eastern sector extends into the High Plains and is called the Central Plains orogeny."
OBS_HP = "[High Plains (United States)] The High Plains are a subregion of the Great Plains. From east to west, the High Plains rise in elevation from around 1,800 to 7,000 ft (550 to 2,130 m)."
FIRST_REACT = L.REACT_EXAMPLES.split("Question: " + L.EX_Q2)[0]
FIRST_PLAN  = L.PLANNER_EXAMPLES.split("Question: " + L.EX_Q2)[0]
L.REACT_EXAMPLES = FIRST_REACT + f"""Question: {BQ}
Thought 1: I need to find the area the eastern sector of the Colorado orogeny extends into.
Action 1: Search[Colorado orogeny]
Observation 1: {OBS_CO}
Thought 2: The eastern sector extends into the High Plains. Now I need the elevation range of the High Plains.
Action 2: Search[High Plains (United States)]
Observation 2: {OBS_HP}
Thought 3: The High Plains rise from around 1,800 to 7,000 ft.
Action 3: Finish[1,800 to 7,000 ft]

"""
L.PLANNER_EXAMPLES = FIRST_PLAN + f"""Question: {BQ}
Plan: Find the Colorado orogeny page to see where its eastern sector extends.
#E1 = Wikipedia[Colorado orogeny]
Plan: Extract the name of the area the eastern sector extends into.
#E2 = LLM[Which area does the eastern sector of the Colorado orogeny extend into? Answer with the area name only. Given: #E1]
Plan: Search for that area, using its name from #E2.
#E3 = Wikipedia[#E2]
Plan: Find the elevation range of that area.
#E4 = LLM[What is the elevation range of #E2? Given: #E3]

"""
assert 'Urysohn' not in L.REACT_EXAMPLES + L.PLANNER_EXAMPLES
print(L.PLANNER_EXAMPLES)''')

md("## 7. Look at one question with both agents\nRead the traces: does ReAct write valid `Search[...]` actions? Does ReWOO write a parseable plan?")
code("""ex = examples[0]
for method in ["react", "rewoo"]:
    r = L.run_one(ex, method, llm, wiki, USED_MODEL)
    print(f"===== {method.upper()} | pred={r['pred']!r} gold={r['gold']!r} | EM={r['em']} "
          f"| input tokens={r['input_tokens']} | LLM calls={r['llm_calls']} | {r['wall_time']}s | {r['label']}")
    print(r["trace"][:3000]); print()
wiki.save()""")

md("### 8. Run (both agents on all sampled questions)\nResults are appended to the JSONL file after every run, so if Colab disconnects, just rerun this cell and it continues where it stopped.")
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
print("Runs with an invalid call ->",
      dict(summary["runs_with_invalid_call"].round(2)))""")

md("## 10. Download the results\nOn Kaggle: open the **Output** tab (right panel, or the saved version's page) and download `coe549_rewoo/results_hotpotqa_bridge_ablation.jsonl`. On Colab: this cell downloads it (it's also on your Google Drive in `coe549_rewoo/`).")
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
json.dump(nb, open("bridge_ablation.ipynb", "w"), indent=1)
print("cells:", len(cells))
