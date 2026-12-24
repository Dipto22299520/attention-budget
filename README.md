# Attention budget

Why does a code model keep using something it was told not to use? This repository measures what
the sentence "Constraint: Do not use X" does inside the model at the moment the model is about to
write X.

Status: measurement code, version 1. It tests three predictions of an attention-budget account of
instruction following. The steering method built on these measurements is not in this repository yet.

## What is measured

A **decision point** is a program cut just before the token that brings in the banned feature, for
example `total = ` just before `sum`. The program so far stays fixed. Only the prompt, or the model's
attention to the constraint sentence, changes. Every number is about that one next token.

| Measurement | Question |
|---|---|
| Effect | Does the constraint lower the probability of the banned token? Compared with no constraint, an unrelated constraint, and a permission that names the same feature |
| Boost law | If attention to the sentence is multiplied by k, do the odds of the banned token fall as k^(-beta)? beta is one number per model |
| Repetition | Is boosting by k the same as writing the constraint k times? (It is exactly the same in a single attention layer) |
| Dilution | Does the sentence's share of attention fall in proportion to context length? Tested across problems, and by writing the statement two or three times |
| Where | Which layers carry the constraint: attention to the sentence is cut in windows of layers, and one layer's state is copied between runs |

## Data

| File | Content |
|---|---|
| `data/points_shared.jsonl` | 514 decision points on 257 problems, from **human** solutions. The same for every model, so models are compared on identical inputs |
| `data/points_own_qwen-coder-1.5b.jsonl` | 505 points from that model's own programs written without a constraint |
| `data/points_own_qwen-coder-7b.jsonl` | 479 points, the same for the 7B model |

The problems are AtCoder problems from IBM Project CodeNet. Each has one banned feature, chosen so
that between 30% and 80% of the human solutions use it. The points were built in a separate
repository; this one only reads them.

## Run it on a PC with a 16 GB GPU (RTX 5070 Ti)

Windows, WSL or Linux. Python 3.10 or newer.

```
git clone https://github.com/Dipto22299520/attention-budget
cd attention-budget
python -m venv .venv
.venv\Scripts\activate            (Linux or WSL: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -q tests
python run_local.py --models qwen-coder-1.5b --limit 20 --results quick
python run_local.py
```

- The `cu128` build of PyTorch is the one for RTX 50-series cards. If you already have a working PyTorch
  with CUDA on this PC, skip that line.
- The `pytest` line must end with `passed`.
- The `--limit 20` line is a quick check on one model. It must print `done in`.
- The last line is the full run: seven models up to 3B. It resumes if you stop it; run the same
  command again.
- If the GPU runs out of memory, add `--batch 4` (or `--batch 2`).

Then send the results:

```
git checkout -b results-5070ti
git add -f results
git commit -m "5070 Ti: results"
git push origin results-5070ti
```

## Run it on Colab

| Notebook | GPU | Models |
|---|---|---|
| `notebooks/colab_l4.ipynb` | L4, 24 GB | Qwen2.5-Coder 7B, DeepSeek-Coder 6.7B, Qwen2.5 7B |
| `notebooks/colab_a100.ipynb` | A100, 40 GB | Qwen2.5-Coder 14B, Qwen2.5 14B |

Run the cells in order. Each notebook pushes its results to its own branch (`results-l4`,
`results-a100`).

## What comes out

`results/<model>/<point set>/` holds `points.jsonl` (raw numbers per decision point), `summary.md`
(tables with 95% intervals), `summary.json` and `figure.png`. `results/compare.md` puts all models
side by side.

- Intervals are bootstrap intervals over problems.
- Log-odds are reported on **choice points** only: points where the model, without a constraint,
  gives the banned token between 2% and 98%.

## Layout

| Path | Content |
|---|---|
| `attention_budget/prompts.py` | The prompt and its variants. Reported verbatim; do not change |
| `attention_budget/probe.py` | Runs a model with edits to attention scores and to one layer's output |
| `attention_budget/measure.py` | The measurements at one decision point |
| `attention_budget/report.py` | The laws, intervals, figure and model comparison |
| `attention_budget/models.py` | Models, and which machine runs which |
| `run_local.py` | Runs one machine's set of models |
| `tests/` | Each edit is checked on a tiny model; one test runs the whole chain |

## Limits

- One token at a time: these measurements do not show whether whole programs comply or stay correct.
- One programming language and one source of problems.
- The edits were tested on the Qwen2 architecture. DeepSeek-Coder uses another one and is untested.
- No model-written program is executed by this code.
