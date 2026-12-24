"""Write programs under a constraint with each steering method, then score and compare them.

    python run_steer.py                              Qwen2.5-Coder 1.5B, the default methods
    python run_steer.py --limit 6 --n 4 --methods plain gate-16 --results quick     a quick check
    python run_steer.py --model qwen-coder-7b        another model (keys of attention_budget/models.py)
    python run_steer.py --judge                      no sampling: only score what is there and compare

Methods (attention_budget/steer.py explains each): plain, repeat-R, fixed-K, block, always-K, gate-K, adapt.

Everything resumes: run the same command again after a stop. Results go to
results/steer/<model>/<method>/ and the comparison to results/steer/<model>/steer.md.

Writing the programs is safe anywhere. RUNNING them (to see whether they are correct) only happens
on Linux as root, inside the sandbox; elsewhere that column is left out and the rest is still scored.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from attention_budget import judge, steer, steer_report
from attention_budget.models import MODELS

ROOT = Path(__file__).resolve().parent
DEFAULT = ["plain", "adapt", "gate-16", "block", "fixed-16", "always-16", "repeat-4", "fixed-4", "gate-4"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen-coder-1.5b")
    ap.add_argument("--methods", nargs="*", default=DEFAULT, help="in this order; each one resumes")
    ap.add_argument("--n", type=int, default=16, help="programs per problem and method")
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems (a quick check)")
    ap.add_argument("--tau", type=float, default=steer.TAU, help="gate threshold; the default was fixed before the first run")
    ap.add_argument("--kmax", type=float, default=steer.KMAX)
    ap.add_argument("--beta", type=float, default=None, help="adapt: start from the boost the power law predicts for this exponent")
    ap.add_argument("--weights", default=None, help="Hugging Face id or folder, for a model not in models.py")
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--results", default=str(ROOT / "results" / "steer"))
    ap.add_argument("--judge", action="store_true", help="skip sampling")
    a = ap.parse_args()
    if a.model not in MODELS and not a.weights:
        print(f"unknown model {a.model}. Known: {sorted(MODELS)}")
        return 2
    for m in a.methods:
        steer.parse(m)
    out, tasks = Path(a.results) / a.model, ROOT / "data" / "tasks.jsonl"
    if not a.judge:
        steer.run(a.model, a.methods, str(out), str(tasks), a.n, a.limit, a.weights, a.dtype, a.tau, a.kmax, a.beta)
    if not out.is_dir():
        print(f"nothing in {out} yet")
        return 1
    judge.run(str(out), str(tasks), str(ROOT))
    steer_report.analyse(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
