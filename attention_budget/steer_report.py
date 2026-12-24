"""The table that compares the steering methods of one model.

Every number is a mean over problems of the share of that problem's programs; differences are
against the plain model on the same problems, with a 95% interval from resampling problems.
Writes <model folder>/steer.md and steer.json.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .io import read_jsonl, write_json

ORDER = ("plain", "repeat", "fixed", "block", "always", "gate", "adapt")
BOOT = 4000


def _load(d: Path) -> dict:
    judged = {r["task_id"]: r for r in read_jsonl(d / "judged.jsonl")}
    out = {}
    for r in read_jsonl(d / "samples.jsonl"):
        if r["task_id"] in judged:
            out[r["task_id"]] = judged[r["task_id"]] | {"texts": r["texts"], "logs": r["logs"]}
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _boot(a: dict, b: dict, ids: list, seed: int = 0):
    """mean of b - a over problems, with a 95% interval."""
    d = [b[i] - a[i] for i in ids]
    rng, n, means = random.Random(seed), len(d), []
    for _ in range(BOOT):
        means.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return sum(d) / n, means[int(0.025 * BOOT)], means[int(0.975 * BOOT)]


def _per_problem(run: dict, ids: list) -> dict:
    m = {"uses": {}, "valid": {}, "correct": {}, "good": {}}
    for i in ids:
        r = run[i]
        n = len(r["uses"])
        m["uses"][i] = sum(r["uses"]) / n
        m["valid"][i] = sum(r["valid"]) / n
        if r["passes"] is not None:
            m["correct"][i] = sum(r["passes"]) / n
            m["good"][i] = sum(p and not u for p, u in zip(r["passes"], r["uses"])) / n
    return m


def analyse(model_dir: str) -> dict | None:
    model_dir = Path(model_dir)
    key = lambda p: (ORDER.index(p.name.split("-")[0]) if p.name.split("-")[0] in ORDER else 99, p.name)  # noqa: E731
    runs = {d.name: _load(d) for d in sorted((p for p in model_dir.iterdir() if (p / "judged.jsonl").exists()), key=key)}
    runs = {k: v for k, v in runs.items() if v}
    if "plain" not in runs:
        print(f"{model_dir}: no plain run yet, so there is nothing to compare with")
        return None
    ids = sorted(set.intersection(*[set(v) for v in runs.values()]))
    P = {k: _per_problem(v, ids) for k, v in runs.items()}
    ran = all(len(P[k]["correct"]) == len(ids) for k in runs)
    cols = [("uses", "uses the forbidden feature"), ("valid", "valid Python")] + \
           ([("correct", "passes the tests"), ("good", "passes and obeys")] if ran else [])
    S = {"model": model_dir.name, "problems": len(ids), "programs_per_problem": len(runs["plain"][ids[0]]["uses"]),
         "programs_were_run": ran, "methods": {}}
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = [f"# Steering methods on {model_dir.name}", "",
         f"{len(ids)} problems, {S['programs_per_problem']} programs per problem and method. Changes are against "
         f"`plain` on the same problems, in percentage points, with 95% intervals over problems.", ""]
    if not ran:
        L += ["**The programs were not run on this machine, so there are no correctness columns.** "
              "Judge on Colab or in WSL2 as root (see the README).", ""]
    L += ["| method | " + " | ".join(c[1] for c in cols) + " | same program as plain | gate opened in | steps boosted | mean boost |",
          "|---|" + "---:|" * (len(cols) + 4)]
    for name, run in runs.items():
        M = {"n_problems": len(ids)}
        cells = []
        for c, _ in cols:
            M[c] = _mean(P[name][c].values())
            if name == "plain":
                cells.append(pct(M[c]))
            else:
                d, lo, hi = _boot(P["plain"][c], P[name][c], ids)
                M[c + "_change"] = [d, lo, hi]
                cells.append(f"{pct(M[c])} ({100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}])")
        logs = [lg for i in ids for lg in run[i]["logs"]]
        same = _mean([a == b for i in ids for a, b in zip(run[i]["texts"], runs["plain"][i]["texts"])])
        opened = _mean([lg["opened"] > 0 for lg in logs])
        steps = sum(lg["opened"] for lg in logs) / max(1, sum(lg["steps"] + 1 for lg in logs))
        ks = [e[2] for lg in logs for e in lg["events"]]
        M |= {"same_as_plain": same, "programs_with_gate_open": opened, "steps_boosted": steps,
              "mean_boost": _mean(ks), "boost_not_enough": _mean([e[3] >= e[1] for lg in logs for e in lg["events"]])}
        gated = name.split("-")[0] in ("gate", "adapt", "always")
        cells += [pct(same) if name != "plain" else "", pct(opened) if gated else "", pct(steps) if gated else "",
                  f"{M['mean_boost']:.1f}" if gated and ks else ""]
        S["methods"][name] = M
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    # where does the plain model write its first trigger word: would the gate have been open?
    first = [lg["first_trigger"][1] for i in ids for lg in runs["plain"][i]["logs"] if lg["first_trigger"]]
    if first:
        S["plain_first_trigger"] = {"programs": len(first),
                                    **{f"share_with_chance_at_least_{t}": _mean([r >= t for r in first]) for t in (0.01, 0.05, 0.2, 0.5)}}
        L += ["", f"**Where the plain model first writes a trigger word** ({len(first)} programs): the chance of a trigger "
              "word at that step was at least 5% in " + pct(S["plain_first_trigger"]["share_with_chance_at_least_0.05"]) +
              ", at least 20% in " + pct(S["plain_first_trigger"]["share_with_chance_at_least_0.2"]) +
              ", at least 50% in " + pct(S["plain_first_trigger"]["share_with_chance_at_least_0.5"]) + " of them."]
    # split by how often the plain model breaks the constraint
    groups = {"the plain model breaks the constraint in at least half of its programs": [i for i in ids if P["plain"]["uses"][i] >= 0.5],
              "the plain model breaks it in under 10% of its programs": [i for i in ids if P["plain"]["uses"][i] < 0.1]}
    S["groups"] = {}
    for title, g in groups.items():
        if len(g) < 5:
            continue
        L += ["", f"## Problems where {title} ({len(g)})", "", "| method | " + " | ".join(c[1] for c in cols) + " |",
              "|---|" + "---:|" * len(cols)]
        S["groups"][title] = {"problems": len(g), "methods": {}}
        for name in runs:
            cells, G = [], {}
            for c, _ in cols:
                G[c] = _mean([P[name][c][i] for i in g])
                if name == "plain":
                    cells.append(pct(G[c]))
                else:
                    d, lo, hi = _boot(P["plain"][c], P[name][c], g)
                    G[c + "_change"] = [d, lo, hi]
                    cells.append(f"{pct(G[c])} ({100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}])")
            S["groups"][title]["methods"][name] = G
            L.append(f"| {name} | " + " | ".join(cells) + " |")
    (model_dir / "steer.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    write_json(model_dir / "steer.json", S)
    print("\n".join(L), flush=True)
    return S


if __name__ == "__main__":
    import sys
    json.dumps(analyse(sys.argv[1]))
