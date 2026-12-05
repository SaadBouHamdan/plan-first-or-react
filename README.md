# Plan First or React? Tool-Using Agents on a Compact Quantized Model

Code, data and paper for the COE549 *Advanced Large Language Models* final project (Lebanese American University, Fall 2026), by **Saad Bouhamdan**. Instructor: Dr. Samer Saab Jr.

The project compares two ways a tool-using LLM agent can break a task into steps:

- **ReAct**: think, call a tool, read the result, then decide the next step.
- **ReWOO**: a *Planner* writes every tool call up front with placeholders (`#E1`, `#E2`, …), *Workers* run the tools and fill them in, and a *Solver* answers once.

Both agents run on the **same compact model**, Qwen3.5-4B quantized to 4-bit NF4 on a single free Kaggle T4 GPU. They use the same tools, worked examples, step limits and scoring, so only the workflow differs. The question is whether planning first still pays off on a small model, and how the answer depends on the kind of dependency between steps:

- **Data dependencies** (HotpotQA): a later step needs only a *value* from an earlier one.
- **Control dependencies** (ALFWorld): an observation decides *which* action comes next.

## Main results

| Benchmark | Metric | ReAct | ReWOO | ReWOO input tokens |
|---|---|---|---|---|
| HotpotQA, 200 questions | Exact match | 0.340 | 0.260 (McNemar p = 0.009) | −74% (5,138 → 1,325) |
| HotpotQA, 159 bridge questions, one bridge worked example | Exact match | 0.289 | 0.252 (p = 0.36) | −77% |
| ALFWorld, all 134 unseen games | Success | 79.1% | 3.7% (p ≈ 2×10⁻²⁹) | −98% (51,915 → 809) |
| ALFWorld, same games, room's contents given to the Planner (room scan) | Success | 79.1% | 64.9% (p ≈ 9×10⁻²⁴ vs. 3.7%) | −98% (51,915 → 1,248) |

- **RQ1 (tokens), RQ2 (time) and RQ3 (task structure):** supported.
- **RQ4 (failure attribution):** rejected. The 4B model broke the tool-call format in only 2 of 400 HotpotQA runs; failures come from the workflow itself.
- **Room scan:** when a scripted routine with no LLM first records what every place in the room contains and the Planner sees that list, ReWOO's ALFWorld success rises from 3.7% to 64.9% with still one LLM call. The collapse is therefore caused mainly by the control dependency. The remaining 14-point gap to ReAct comes from plan mistakes (skipped steps, acting in the wrong place) that ReAct fixes by observing.

The full write-up is in [`paper/paper.pdf`](paper/paper.pdf).

## Repository layout

```
plan-first-or-react/
├── src/
│   ├── agent_lib.py         # model wrapper, cached Wikipedia tool, ReAct + ReWOO agents, EM/F1, failure labels, logging
│   ├── alfworld_lib.py      # ReAct + ReWOO for ALFWorld (incl. the put -> move fix)
│   └── oracle_lib.py        # room-scan test: scripted room scan + ReWOO with the scan in its prompt
├── tests/
│   ├── test_lib.py          # tests for agent_lib (no GPU, no internet: uses a fake LLM and fake Wikipedia)
│   ├── test_alfworld.py     # tests for alfworld_lib (no GPU: uses a fake environment)
│   └── test_oracle.py       # tests for oracle_lib (no GPU: uses a fake environment)
├── notebooks/               # the exact Kaggle notebooks that produced the results (self-contained)
│   ├── 01_pilot_hotpotqa.ipynb
│   ├── 02_main_hotpotqa.ipynb
│   ├── 03_pilot_alfworld.ipynb
│   ├── 04_full_alfworld.ipynb
│   ├── 05_bridge_ablation.ipynb
│   ├── 06_oracle_alfworld.ipynb
│   └── generators/          # scripts that wrote the notebooks from the library files
├── results/
│   ├── results_hotpotqa.jsonl                  # main HotpotQA run, 400 rows (200 questions x 2 agents)
│   ├── results_hotpotqa_bridge_ablation.jsonl  # bridge ablation, 318 rows (159 x 2)
│   ├── results_alfworld_full.jsonl             # ALFWorld, 268 rows (134 games x 2)
│   ├── results_alfworld_oracle.jsonl           # ALFWorld room-scan run, 134 rows (ReWOO only)
│   ├── oracle_failure_labels.csv               # first broken step of each of its 47 failures
│   ├── bridge_qids.json                        # the 159 bridge question ids
│   ├── pilots/                                 # pilot runs (HotpotQA 10 questions, ALFWorld 12 games)
│   ├── prompts/alfworld_react_prompts.json     # ALFWorld worked examples (original ReAct prompts)
│   └── wiki_cache/                             # cached Wikipedia pages, so reruns see identical evidence
├── analysis/
│   ├── verify.py            # recomputes every number reported in the paper
│   ├── figures.py           # rebuilds the paper's data figures
│   ├── analyze_hotpotqa.py  # detailed HotpotQA analysis (by type, by steps, failure labels)
│   └── analyze_oracle.py    # room-scan test: paired tests, costs, failure labels (Section IV-E)
├── paper/                   # LaTeX source (main.tex, refs.bib, figures/) and compiled paper.pdf
├── requirements.txt
└── README.md
```

Each result line is one run of one agent on one item, with fields such as `method`, `qid` or `game`, `pred`, `gold`, `em`, `f1` or `success`, `steps`, `input_tokens`, `output_tokens`, `llm_calls`, `wall_time`, `label` and the full `trace`.

## Reproducing the analysis (no GPU needed)

```bash
pip install -r requirements.txt
python analysis/verify.py            # every number in the paper, from results/*.jsonl
python analysis/figures.py           # writes paper/figures/*.pdf
python analysis/analyze_hotpotqa.py  # extra HotpotQA breakdowns
python analysis/analyze_oracle.py    # room-scan test (Table IV)
python tests/test_lib.py             # library tests
python tests/test_alfworld.py
python tests/test_oracle.py
```

To rebuild the paper, upload `paper/` to Overleaf (pdfLaTeX, main file `main.tex`), or run `pdflatex main && bibtex main && pdflatex main && pdflatex main` inside `paper/`.

## Reproducing the experiments (Kaggle, free T4 GPU)

Every notebook is self-contained: it installs packages, writes `agent_lib.py` (and `alfworld_lib.py` for ALFWorld) with `%%writefile`, loads the model, runs both agents and appends one JSON line per run.

1. On Kaggle, **Create → New Notebook → File → Import Notebook**, and choose a notebook from `notebooks/`.
2. In the right panel set **Accelerator: GPU T4 x1** and turn **Internet on**. Phone verification is required for both.
3. Optional but recommended: set **Persistence: Files only**, so results survive a restart.
4. Run the cells in order. Results are written to `/kaggle/working/coe549_rewoo/`. A run that stops can be restarted: completed items are skipped.

| Notebook | What it runs | Agent run time on a T4 |
|---|---|---|
| `01_pilot_hotpotqa` | 10 HotpotQA questions, both agents | a few minutes |
| `02_main_hotpotqa` | 200 HotpotQA questions (set `N_QUESTIONS = 10` for a quick check) | about 2.3 h |
| `03_pilot_alfworld` | 12 ALFWorld games (2 per task type) | about 20 min |
| `04_full_alfworld` | all 134 unseen ALFWorld games | about 3.6 h |
| `05_bridge_ablation` | the 159 bridge questions with one bridge worked example | about 2.4 h |
| `06_oracle_alfworld` | ReWOO on all 134 ALFWorld games with the room scan in the Planner's prompt (ReAct is reused from `04`) | about 0.3 h, about 40 min with setup |

**Settings shared by all runs:**
- **Model:** `Qwen/Qwen3.5-4B`, 4-bit NF4 (bitsandbytes), fp16 compute.
- **Decoding:** greedy, with thinking mode off.
- **ReAct:** 384 new tokens per step; 8 steps on HotpotQA, 50 on ALFWorld.
- **ReWOO:** at most 8 plan steps; 400 new tokens for the Planner, 64 per LLM-as-tool call, 48 for the Solver.
- **Wikipedia tool:** first 1,000 characters of the top page, queries capped at 250 characters, results cached.
- **HotpotQA sample:** 200 questions from the distractor dev set, seed 0.

### Troubleshooting

- **Run All stops after the first few cells.** Select the next cell and use **Run → Run current and after**.
- **ALFWorld on Python 3.13: `NameError: name 'r' is not defined` from TextWorld.** The ALFWorld notebooks include a patch cell that fixes this. Run it before importing `textworld`.
- **ALFWorld placements fail with "Nothing happens."** Current ALFWorld renamed `put X in/on Y` to `move X to Y`. `alfworld_lib.py` resends a rejected `put` in the new wording, identically for both agents.
- **"Survey" in the code and result files** means the room scan described in the paper (fields such as `survey_actions`, method `rewoo_oracle`).
- **Absolute run times** are inflated because Qwen3.5's attention layers use slow fallback kernels on the T4. Compare ratios between agents, not raw seconds.

## Citation

```
S. Bouhamdan, "Plan First or React? Tool-Using Agents on a Compact Quantized Model,"
COE549 Advanced Large Language Models final project, Lebanese American University, 2026.
```

The agents follow ReAct (Yao et al., ICLR 2023) and ReWOO (Xu et al., arXiv:2305.18323). The benchmarks are HotpotQA (Yang et al., EMNLP 2018) and ALFWorld (Shridhar et al., ICLR 2021).
