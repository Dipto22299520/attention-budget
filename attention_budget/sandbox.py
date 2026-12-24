"""Run stdin/stdout Python programs against tests.

Programs come from a model, so each run gets a throwaway directory, CPU / memory / file-size
limits, and (when we are root, as on Colab) an unprivileged uid, which keeps it out of the
mounted Drive. As that uid, all running programs together may have at most MAX_PROCS processes
and threads, so a fork bomb fails on its own instead of exhausting the machine's memory.
"""
from __future__ import annotations

import os
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

MAX_OUTPUT = 4 << 20  # bytes of stdout kept per run
NOBODY = 65534
# Processes + threads of the sandbox uid, shared by the programs running at once (one per worker,
# rarely more than a few dozen tasks in all). Only set when root drops programs to NOBODY: for an
# ordinary user the kernel would also count that user's own processes.
MAX_PROCS = 256
cap_waits = 0  # program starts that had to wait because the cap was full (reported by the judge)


def _limits(cpu_s: int, mem_mb: int):
    def apply():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT, MAX_OUTPUT))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if os.geteuid() == 0:
            resource.setrlimit(resource.RLIMIT_NPROC, (MAX_PROCS, MAX_PROCS))
            os.setgroups([])
            os.setgid(NOBODY)
            os.setuid(NOBODY)

    return apply


def _popen(*args, **kwargs):
    """Popen that waits while the process cap is full. The kernel refuses to start a program as
    NOBODY then (EAGAIN); that lasts until the program that filled it exits or is killed."""
    global cap_waits
    for _ in range(240):  # up to 2 minutes; a capped program is killed after its timeout
        try:
            return subprocess.Popen(*args, **kwargs)
        except BlockingIOError:
            cap_waits += 1
            time.sleep(0.5)
    return subprocess.Popen(*args, **kwargs)


def same_output(got: str, expected: str, tol: float = 1e-6) -> bool:
    """Token-wise comparison, whitespace-insensitive, with a tolerance on non-integer numbers."""
    a, b = got.split(), expected.split()
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        if "." not in x and "." not in y and "e" not in (x + y).lower():
            return False
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if not abs(fx - fy) <= tol * max(1.0, abs(fy)):
            return False
    return True


def run_python(code: str, stdin: str, timeout: float = 6.0, mem_mb: int = 1024) -> tuple[str, str]:
    """Return (status, stdout); status is ok | error | timeout."""
    with tempfile.TemporaryDirectory(prefix="ab_") as d:
        os.chmod(d, 0o755)
        src = os.path.join(d, "main.py")
        with open(src, "w", encoding="utf-8", errors="replace") as f:
            f.write(code)
        os.chmod(src, 0o644)
        out_path = os.path.join(d, "stdout")
        with open(out_path, "wb") as out:
            proc = _popen(
                [sys.executable, "-I", src],
                stdin=subprocess.PIPE, stdout=out, stderr=subprocess.DEVNULL,
                cwd=d, env={"PATH": "/usr/bin:/bin", "HOME": d, "OMP_NUM_THREADS": "1"},
                preexec_fn=_limits(int(timeout) + 1, mem_mb),
            )
            try:
                proc.communicate(stdin.encode(), timeout=timeout)
                status = "ok" if proc.returncode == 0 else "error"
            except subprocess.TimeoutExpired:
                status = "timeout"
            finally:
                try:
                    os.killpg(proc.pid, 9)  # also reaps anything the program spawned
                except (ProcessLookupError, PermissionError):
                    pass
                proc.wait()
        with open(out_path, "rb") as f:
            return status, f.read(MAX_OUTPUT).decode("utf-8", "replace")


def passes(code: str | None, tests: list[dict], timeout: float = 6.0, mem_mb: int = 1024) -> bool:
    """True when the program gives the expected output on every test."""
    if not code or not tests:
        return False
    for t in tests:
        status, out = run_python(code, t["input"], timeout, mem_mb)
        if status != "ok" or not same_output(out, t["output"]):
            return False
    return True


def run_many(jobs: list, fn, workers: int | None = None, desc: str = "exec") -> list:
    """Apply fn to each job in a thread pool, computing every distinct job once."""
    uniq = list(dict.fromkeys(jobs))
    with ThreadPoolExecutor(workers or os.cpu_count() or 4) as ex:
        res = dict(zip(uniq, tqdm(ex.map(fn, uniq), total=len(uniq), desc=desc, mininterval=5)))
    return [res[j] for j in jobs]


def judge_python(codes: list[str | None], tests: list[list[dict]], cfg_exec, desc="exec") -> list[bool]:
    """codes[i] is judged against tests[i]. Identical (code, tests) pairs run once."""
    global cap_waits
    keyed = [(c, id(t)) for c, t in zip(codes, tests)]
    by_id = {id(t): t for t in tests}
    cap_waits = 0
    out = run_many(
        keyed,
        lambda j: passes(j[0], by_id[j[1]], cfg_exec.timeout, cfg_exec.memory_mb),
        cfg_exec.workers, desc,
    )
    if cap_waits:
        print(f"NOTE {desc}: a program reached the process cap ({MAX_PROCS}); other programs waited "
              f"{cap_waits} times to start", flush=True)
    return out
