"""The sandbox, on small hand-written programs (no model output is run by the tests)."""
import os
import subprocess
import sys
import time

import pytest

from attention_budget import sandbox as execute
from attention_budget.sandbox import passes, run_python, same_output

TESTS = [{"input": "3\n1 2 3\n", "output": "6\n"}, {"input": "1\n5\n", "output": "5\n"}]
IS_ROOT = sys.platform == "linux" and os.geteuid() == 0


def test_correct_and_wrong():
    assert passes("n=int(input());print(sum(map(int,input().split())))", TESTS)
    assert not passes("n=int(input());print(n)", TESTS)
    assert not passes("syntax error here", TESTS)
    assert not passes(None, TESTS)


def test_timeout_and_memory():
    st, _ = run_python("while True: pass", "", timeout=1.0)
    assert st == "timeout"
    st, _ = run_python("x = bytearray(4 << 30)", "", timeout=5, mem_mb=512)
    assert st == "error"


def test_output_comparison():
    assert same_output("1 2\n3", "1 2 3\n")
    assert same_output("0.3333333", "0.33333333")
    assert not same_output("1", "2")
    assert not same_output("10", "10.5")
    assert not same_output("1 2", "1")


def test_isolated_cwd():
    st, out = run_python("import os;print(len(os.listdir('.')))", "")
    assert st == "ok" and out.strip() in {"1", "2"}  # main.py (+ stdout file)


def test_start_waits_while_cap_is_full(monkeypatch):
    real, calls = subprocess.Popen, []

    def full_twice(*a, **k):
        calls.append(1)
        if len(calls) <= 2:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        return real(*a, **k)

    monkeypatch.setattr(execute.subprocess, "Popen", full_twice)
    monkeypatch.setattr(execute.time, "sleep", lambda s: None)
    assert run_python("print(7)", "") == ("ok", "7\n")
    assert len(calls) == 3


def _nobody_tasks() -> int:
    n = 0
    for p in os.listdir("/proc"):
        try:
            if p.isdigit() and os.stat(f"/proc/{p}").st_uid == execute.NOBODY:
                n += len(os.listdir(f"/proc/{p}/task"))
        except OSError:
            pass
    return n


FORKER = """
import os, time
n = 0
try:
    for _ in range(100):
        if os.fork() == 0:
            time.sleep(60)
            os._exit(0)
        n += 1
except BlockingIOError:
    pass
print(n)
"""


@pytest.mark.skipif(not IS_ROOT, reason="the process cap is set when root drops programs to nobody")
def test_fork_bomb_is_capped(monkeypatch):
    before = _nobody_tasks()
    monkeypatch.setattr(execute, "MAX_PROCS", before + 20)
    st, out = run_python(FORKER, "", timeout=20)
    assert st == "ok" and 10 <= int(out) <= 19      # 100 wanted; the cap left room for 19
    assert run_python("print(7)", "") == ("ok", "7\n")  # starts once the forked children are killed
    for _ in range(50):
        if _nobody_tasks() <= before:
            break
        time.sleep(0.1)
    assert _nobody_tasks() <= before
