"""Score the programs a method wrote: valid Python, uses the forbidden feature, passes the tests.

  score   parses every program. Nothing is run, so this works on any machine.
  judge   runs every program on the problem's tests. Programs written by a model are untrusted, so
          this only happens inside the sandbox: Linux, as root, where each program runs as the
          unprivileged user "nobody" with CPU, memory and process limits (attention_budget/sandbox.py).
          On Colab that is the default. On a Windows PC use WSL2 ("sudo python run_steer.py --judge").
          Anywhere else the programs are not run and only the first two columns are filled.

Writes <method folder>/judged.jsonl: one row per problem with valid, uses and passes (or null).
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from . import sandbox
from .features import describe, violates
from .io import read_jsonl, write_json
from .prompts import extract_code

EXEC = SimpleNamespace(timeout=6.0, memory_mb=1024, workers=None)
PRIVATE = ("/root", "/content/drive", "/content/drive/MyDrive")


def _nobody_can_list(path: str) -> bool:
    pid = os.fork()
    if pid == 0:
        try:
            os.setgroups([])
            os.setgid(sandbox.NOBODY)
            os.setuid(sandbox.NOBODY)
            os.listdir(path)
            os._exit(0)
        except BaseException:
            os._exit(1)
    return os.waitpid(pid, 0)[1] == 0


def sandbox_problem(repo: Path) -> str | None:
    """None when model-written programs may be run here, else the reason why not."""
    if not sys.platform.startswith("linux"):
        return "this is not Linux"
    if os.geteuid() != 0:
        return "not running as root, so programs cannot be dropped to the user 'nobody'"
    for p in (str(repo), "/root"):   # the code, the tests, the results and root's home are closed to the sandbox user
        if os.path.isdir(p):
            os.chmod(p, 0o700)
    for p in (str(repo), *PRIVATE):
        if os.path.isdir(p) and _nobody_can_list(p):
            return f"the sandbox user can read {p}"
    return None


def score(method_dir: Path, tasks: dict, run_programs: bool) -> dict:
    rows, codes, tests = [], [], []
    for r in read_jsonl(method_dir / "samples.jsonl"):
        t = tasks[r["task_id"]]
        valid, uses = [], []
        for text in r["texts"]:
            code = extract_code(text)
            try:
                ast.parse(code or "")
                ok = bool(code)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                ok = False
            valid.append(ok)
            uses.append(bool(code) and violates(set(describe(code)["approach"]), t["feature"]))
            codes.append(code)
            tests.append(t["tests"])
        rows.append({"task_id": r["task_id"], "valid": valid, "uses": uses, "passes": None})
    if run_programs and codes:
        res, k = sandbox.judge_python(codes, tests, EXEC, desc=f"judge {method_dir.name}"), 0
        for row in rows:
            row["passes"] = [bool(x) for x in res[k:k + len(row["valid"])]]
            k += len(row["valid"])
    tmp = method_dir / "judged.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, method_dir / "judged.jsonl")
    write_json(method_dir / "judged_info.json", {"programs_were_run": bool(run_programs), "problems": len(rows)})
    return {"problems": len(rows), "programs": len(codes)}


def run(model_dir: str, tasks_file: str, repo: str) -> bool:
    """Scores every method folder under model_dir. Returns True when the programs were run."""
    model_dir = Path(model_dir)
    tasks = {t["task_id"]: t for t in read_jsonl(tasks_file)}
    why = sandbox_problem(Path(repo))
    if why:
        print(f"Programs are NOT run here ({why}). Only 'valid' and 'uses the forbidden feature' are scored.\n"
              f"To get the correctness columns, judge on Colab (notebooks/colab_steer.ipynb) or in WSL2 as root.", flush=True)
    for d in sorted(p for p in model_dir.iterdir() if (p / "samples.jsonl").exists()):
        n_s = sum(1 for _ in read_jsonl(d / "samples.jsonl"))
        info = json.loads((d / "judged_info.json").read_text()) if (d / "judged_info.json").exists() else None
        if info and info["problems"] == n_s and (info["programs_were_run"] or why):
            continue                       # already scored as far as this machine can
        s = score(d, tasks, run_programs=not why)
        print(f"{d.name}: {s['programs']} programs of {s['problems']} problems scored", flush=True)
    return not why
