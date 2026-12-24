"""Run the measurements for one machine's set of models, then the reports.

    python run_local.py                    the 16 GB set (RTX 5070 Ti): seven models up to 3B
    python run_local.py --set l4           the 24 GB set: the 7B models
    python run_local.py --set a100         the 40 GB set: the 14B models
    python run_local.py --models qwen-coder-1.5b --limit 20      a quick check on one model

Everything resumes: run the same command again after a stop. Results go to
results/<model>/<point set>/ (points.jsonl, summary.md, summary.json, figure.png) and
results/compare.md. No model-written program is executed anywhere in this code.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

from attention_budget import measure, report
from attention_budget.models import MODELS, SETS

ROOT = Path(__file__).resolve().parent


def point_sets(model: str, shared_only: bool) -> list[tuple[str, Path]]:
    """'shared' = human-written programs, the same for every model. 'own' = the model's own
    programs, where they exist."""
    sets = [("shared", ROOT / "data" / "points_shared.jsonl")]
    own = ROOT / "data" / f"points_own_{model}.jsonl"
    if own.exists() and not shared_only:
        sets.append(("own", own))
    return sets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="5070ti", choices=sorted(SETS))
    ap.add_argument("--models", nargs="*", help="only these models (keys of attention_budget/models.py)")
    ap.add_argument("--limit", type=int, default=None, help="only N decision points per model (a quick check)")
    ap.add_argument("--batch", type=int, default=None, help="rows per forward pass; lower it if the GPU runs out of memory")
    ap.add_argument("--shared-only", action="store_true", help="skip the model's own decision points")
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    models, batch = SETS[a.set]
    models = a.models or models
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        print(f"unknown models: {unknown}. Known: {sorted(MODELS)}")
        return 2
    try:
        import torch
        print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none: this will be very slow", flush=True)
    except ImportError:
        print("PyTorch is not installed. See README.md.")
        return 2
    results, failed = Path(a.results), []
    for m in models:
        for name, pts in point_sets(m, a.shared_only):
            out = results / m / name
            t0 = time.time()
            try:
                measure.run(m, str(pts), str(out), a.batch or batch, a.limit)
                report.analyse(out)
                print(f"== {m} / {name}: done in {round(time.time() - t0)} s -> {out / 'summary.md'}", flush=True)
            except Exception:  # one model must not stop the others; the run resumes later
                traceback.print_exc()
                failed.append(f"{m}/{name}")
                print(f"== {m} / {name}: FAILED (see the error above); continuing", flush=True)
            try:  # free the GPU before the next model
                import gc

                import torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
    report.compare(results)
    if failed:
        print("FAILED:", ", ".join(failed), "- send the error text; then run the same command again")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
