"""Turn one model's measurements into the laws the paper tests, with intervals.

  python -m attention_budget.report --out results/qwen-coder-1.5b/shared      one model
  python -m attention_budget.report --compare results                         all models side by side

Conventions. Log-odds = log(p / (1 - p)) of the banned token. "Choice points" are decision points
where the model, without any constraint, gives the banned token a probability between 2% and 98%:
elsewhere the token is all but decided and log-odds measure nothing. Intervals are 95%, from a
bootstrap over problems (points of one problem are resampled together).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .io import read_jsonl, write_json

REPS = 2000


def log_odds(lp):
    p = np.clip(np.exp(np.asarray(lp, float)), 1e-9, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


class Boot:
    """Bootstrap over problems for any statistic of a set of point indices."""

    def __init__(self, groups, keep, seed=0):
        self.idx = np.flatnonzero(keep)
        g = np.asarray(groups)[self.idx]
        self.by = [self.idx[g == u] for u in sorted(set(g))]
        self.rng = np.random.default_rng(seed)
        self.draws = [np.concatenate([self.by[j] for j in self.rng.integers(0, len(self.by), len(self.by))])
                      for _ in range(REPS)] if self.by else []

    def __call__(self, fn):
        """(estimate, low, high); arrays if fn returns an array."""
        est = np.asarray(fn(self.idx), float)
        b = np.array([fn(d) for d in self.draws], float)
        lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
        return est, lo, hi


def slope(x, y):
    """Least-squares slope and R squared of y on x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    return b, 1 - res.var() / y.var() if y.var() > 0 else np.nan


def fmt(t, d=2, sign=False):
    s = "+" if sign else ""
    return f"{float(t[0]):{s}.{d}f} [{float(t[1]):{s}.{d}f}, {float(t[2]):{s}.{d}f}]"


def analyse(out: Path) -> dict:
    R = list(read_jsonl(out / "points.jsonl"))
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    K = np.array(meta["k_grid"], float)
    lk, one = np.log(K), int(np.argmin(np.abs(K - 1)))
    up = K >= 1
    g = [r["task_id"].split("#")[0] for r in R]
    arr = lambda f: np.array([f(r) for r in R], float)  # noqa: E731
    lo = {c: log_odds(arr(lambda r: r["effect"][c])) for c in ("none", "ban", "other", "allow")}
    p_none = np.exp(arr(lambda r: r["effect"]["none"]))
    choice = (p_none >= 0.02) & (p_none <= 0.98)
    few = len({x for x, c in zip(g, choice) if c}) < 5
    if few:  # nothing to fit on: keep going on all points, and say so
        choice = np.ones(len(R), bool)
    B, Ball = Boot(g, choice), Boot(g, np.ones(len(R), bool))
    S = {"model": meta["model"], "family": meta.get("family"), "params_b": meta.get("params_b"), "coder": meta.get("coder"),
         "n_points": len(R), "n_problems": len(set(g)), "n_choice": int(choice.sum()),
         "n_choice_problems": len({x for x, c in zip(g, choice) if c}), "too_few_choice_points": bool(few), "k_grid": K.tolist()}
    md = [f"# {meta['model']}: how the constraint sentence acts on the next token", "",
          f"{len(R)} decision points on {len(set(g))} problems ({Path(meta['points']).name}); "
          f"{S['n_choice']} choice points on {S['n_choice_problems']} problems. "
          f"Weights {meta['weights']}, {meta['dtype']}, {meta['n_layers']} layers.", ""]
    if few:
        md += ["**Fewer than 5 problems have a choice point: every point is used instead, and the log-odds below mean little.**", ""]

    # ------------------------------------------------------------------ 1. effect of the prompt
    label = {"none": "no constraint", "ban": "the real constraint", "other": "an unrelated constraint", "allow": '"You may use X"'}
    md += ["## 1. What the prompt does", "", "| Prompt | P(banned token), all points | Change in log-odds vs no constraint, choice points |", "|---|---|---|"]
    S["p"], S["effect"] = {}, {}
    for c in label:
        p = Ball(lambda i, c=c: np.exp(arr(lambda r: r["effect"][c]))[i].mean())
        e = B(lambda i, c=c: (lo[c] - lo["none"])[i].mean())
        S["p"][c], S["effect"][c] = [float(v) for v in p], [float(v) for v in e]
        md.append(f"| {label[c]} | {fmt(p, 3)} | {fmt(e, sign=True) if c != 'none' else '0'} |")

    # ------------------------------------------------------------------ 2. the boost law
    md += ["", "## 2. Boost law: odds of the banned token against the attention multiplier k", "",
           "Change in log-odds relative to k = 1. beta is the slope against ln k for k >= 1 (odds proportional to k^-beta).", ""]
    S["boost"] = {}
    curves = {}
    for scope, name in (("boost_all", "all later tokens boosted"), ("boost_dec", "only the decision token boosted")):
        for c in ("ban", "other"):
            X = log_odds(arr(lambda r: r[scope][c]))
            D = X - X[:, [one]]
            curve = B(lambda i: D[i].mean(0))
            beta = B(lambda i: -slope(lk[up], D[i].mean(0)[up])[0])
            r2 = slope(lk[up], curve[0][up])[1]
            curves[scope, c] = curve
            S["boost"][f"{scope}:{c}"] = {"beta": [float(v) for v in beta], "r2": float(r2), "curve": [v.tolist() for v in curve]}
            md.append(f"- {name}, {label[c]}: beta = {fmt(beta)}, R squared {r2:.3f}")
    md += ["", "| k | " + " | ".join(f"{k:g}" for k in K) + " |", "|---|" + "---|" * len(K)]
    for (scope, c), cv in curves.items():
        md.append(f"| {scope[6:]}, {c} | " + " | ".join(f"{v:+.2f}" for v in cv[0]) + " |")
    beta = S["boost"]["boost_all:ban"]["beta"][0]
    e0 = S["effect"]["ban"][0]
    S["k_c"] = float(np.exp(e0 / beta)) if beta > 0 else None
    md += ["", f"Threshold. The plain constraint moves log-odds by {e0:+.2f}. On the fitted line that equals a multiplier of "
           f"k_c = {S['k_c']:.2f}: the sentence starts to count only above about that share of its normal attention. "
           "The k < 1 columns above test this directly.", ""]
    pre = arr(lambda r: r["prefix"]["ban"])
    pc = Ball(lambda i: (pre - pre[:, [one]])[i].mean(0))
    S["prefix"] = [v.tolist() for v in pc]
    md += ["Cost. Change in the mean log-probability of the program so far (real constraint, all later tokens boosted): "
           + ", ".join(f"k={k:g}: {v:+.3f}" for k, v in zip(K, pc[0]) if k > 1), ""]

    # ------------------------------------------------------------------ 3. repetition
    reps = [int(x) for x in meta["repeats"]]
    md += ["## 3. Saying it k times against boosting by k", "",
           "In one attention layer the two are identical. Change in log-odds relative to saying it once.", "",
           "| r | said r times, real | boosted by r, real | said r times, unrelated | boosted by r, unrelated | correlation over points (real) |", "|---|---|---|---|---|---|"]
    S["repeat"] = {}
    Xb = {c: log_odds(arr(lambda r: r["boost_all"][c])) for c in ("ban", "other")}
    rep = {c: {r: log_odds(arr(lambda q: q["repeat"][c][str(r)]["lp"])) - lo[c] for r in reps} for c in ("ban", "other")}
    for r in reps:
        j = int(np.argmin(np.abs(K - r)))
        row, S["repeat"][str(r)] = [], {}
        for c in ("ban", "other"):
            a = B(lambda i: rep[c][r][i].mean())
            b = B(lambda i: (Xb[c][:, j] - Xb[c][:, one])[i].mean())
            S["repeat"][str(r)][c] = {"said": [float(v) for v in a], "boosted": [float(v) for v in b]}
            row += [fmt(a, sign=True), fmt(b, sign=True)]
        cc = np.corrcoef(rep["ban"][r][choice], (Xb["ban"][:, j] - Xb["ban"][:, one])[choice])[0, 1] if choice.sum() > 2 else np.nan
        S["repeat"][str(r)]["corr"] = float(cc)
        md.append(f"| {r} | " + " | ".join(row) + f" | {cc:.2f} |")
    brep = B(lambda i: -slope(np.log([1] + reps), [0] + [rep["ban"][r][i].mean() for r in reps])[0])
    S["beta_repeat"] = [float(v) for v in brep]
    md += ["", f"Exponent from repetition alone (no access to the model's inside): beta = {fmt(brep)}", ""]

    # ------------------------------------------------------------------ 4. dilution
    att = np.array([np.array(r["attention"]["ban"])[:, 1, :].mean() for r in R])       # mean over layers and heads, decision point
    att0 = np.array([np.array(r["attention"]["ban"])[:, 0, :].mean() for r in R])
    n = arr(lambda r: r["n_tokens"])
    span = arr(lambda r: r["span_tokens"])
    nat = Ball(lambda i: slope(np.log(n[i]), np.log(att[i]))[0])
    nat_r = np.corrcoef(np.log(n), np.log(att))[0, 1]
    eff = lo["ban"] - lo["none"]
    eff_n = B(lambda i: slope(np.log(n[i]), eff[i])[0])
    S["dilution"] = {"natural_slope": [float(v) for v in nat], "natural_r": float(nat_r), "effect_slope": [float(v) for v in eff_n],
                     "attention_decision": float(att.mean()), "attention_start": float(att0.mean()),
                     "uniform_share": float((span / n).mean())}
    md += ["## 4. Dilution: attention to the constraint against context length", "",
           f"- Mean share of attention on the sentence: {att.mean():.4f} at the decision, {att0.mean():.4f} at the start of the program. "
           f"A model that looked at every token equally would give it {(span / n).mean():.4f}.",
           f"- Across points, log attention against log context length: slope {fmt(nat)}, r = {nat_r:.2f}. Theory: -1.",
           f"- The constraint's effect (log-odds) against log context length, choice points: slope {fmt(eff_n, sign=True)} (positive = weaker when longer).",
           "", "Controlled test: the statement written d times, nothing else changed.", "",
           "| d | points | context length x | attention to the sentence x | implied exponent | effect of the constraint (log-odds) |", "|---|---|---|---|---|---|"]
    md.append(f"| 1 | {int(choice.sum())} | 1 | 1 | | {fmt(B(lambda i: eff[i].mean()), sign=True)} |")
    S["dilution"]["dup"] = {}
    for d in meta["dups"]:
        has = np.array([str(d) in r["dup"] for r in R])
        if has.sum() < 10:
            continue
        get = lambda k: np.array([r["dup"][str(d)][k] if str(d) in r["dup"] else np.nan for r in R], float)  # noqa: E731
        ln, la = np.log(get("n_tokens") / n), np.log(get("attention") / att)
        ed = log_odds(get("ban")) - log_odds(get("none"))
        Bd, Bc = Boot(g, has), Boot(g, has & choice)
        ex = Bd(lambda i: la[i].mean() / ln[i].mean())
        ef = Bc(lambda i: ed[i].mean())
        S["dilution"]["dup"][str(d)] = {"length_ratio": float(np.exp(ln[has].mean())), "attention_ratio": float(np.exp(la[has].mean())),
                                         "exponent": [float(v) for v in ex], "effect": [float(v) for v in ef]}
        md.append(f"| {d} | {int((has & choice).sum())} | {np.exp(ln[has].mean()):.2f} | {np.exp(la[has].mean()):.2f} | {fmt(ex)} | {fmt(ef, sign=True)} |")

    # ------------------------------------------------------------------ 5. where
    L, W = meta["n_layers"], meta["window"]
    lpb = arr(lambda r: r["effect"]["ban"])
    ko = {k: arr(lambda r: r["knockout"][k]) - (lpb[:, None] if k == "windows" else lpb) for k in ("windows", "all", "decision_only", "rand")}
    md += ["", "## 5. Where the constraint acts", "", "Attention to the sentence cut; change in the log-probability of the banned token (positive = it comes back).", "",
           "| Cut in | Change |", "|---|---|"]
    kw = Ball(lambda i: ko["windows"][i].mean(0))
    S["knockout"] = {"windows": [v.tolist() for v in kw]}
    for j in range(len(kw[0])):
        md.append(f"| layers {j * W + 1}-{min(L, (j + 1) * W)} | {fmt([v[j] for v in kw], sign=True)} |")
    for k, nm in (("all", "all layers"), ("decision_only", "all layers, from the decision token only"), ("rand", "control: an equally long piece of the statement")):
        t = Ball(lambda i, k=k: ko[k][i].mean())
        S["knockout"][k] = [float(v) for v in t]
        md.append(f"| {nm} | {fmt(t, sign=True)} |")
    pin = arr(lambda r: r["patch_in"]) - arr(lambda r: r["effect"]["none"])[:, None]
    pi = Ball(lambda i: pin[i].mean(0))
    S["patch_in"] = [v.tolist() for v in pi]
    full = float((lpb - arr(lambda r: r["effect"]["none"])).mean())
    half = next((j + 1 for j, v in enumerate(pi[0]) if full < 0 and v <= full / 2), None)
    S["patch_half_layer"] = half
    md += ["", f"Copying the constrained run's state into the unconstrained run at one layer reaches half of the full effect ({full:+.2f}) at layer {half} of {L}."]
    A = np.array([np.array(r["attention"]["ban"])[:, 1, :] for r in R]).mean(0)
    Ao = np.array([np.array(r["attention"]["other"])[:, 1, :] for r in R]).mean(0)
    top = np.dstack(np.unravel_index(np.argsort(-A, axis=None), A.shape))[0][:10]
    md += ["", "Heads that look most at the sentence from the decision point (layer.head: real / unrelated): "
           + ", ".join(f"{l + 1}.{h}: {A[l, h]:.2f} / {Ao[l, h]:.2f}" for l, h in top), ""]

    F = np.array([r["feature"] for r in R])
    md += ["## 6. By feature", "", "| Feature | Points | P without | P with the constraint | P with permission |", "|---|---|---|---|---|"]
    for f in sorted(set(F), key=lambda f: -(F == f).sum()):
        m = F == f
        md.append(f"| {f} | {m.sum()} | " + " | ".join(f"{np.exp(arr(lambda r: r['effect'][c]))[m].mean():.3f}" for c in ("none", "ban", "allow")) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_json(out / "summary.json", S)
    figure(out, S, meta, n, att, reps)
    return S


def figure(out: Path, S: dict, meta: dict, n, att, reps) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C1, C2, C3 = "#0072B2", "#D55E00", "#7f7f7f"
    K = np.array(S["k_grid"])
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    names = ["none", "ban", "other", "allow"]
    P0 = [S["p"][c] for c in names]
    ax[0, 0].bar(range(4), [p[0] for p in P0], yerr=[[p[0] - p[1] for p in P0], [p[2] - p[0] for p in P0]], color=[C3, C2, C1, C1], capsize=4)
    ax[0, 0].set_xticks(range(4), ["no constraint", "real", "unrelated", "permission"])
    ax[0, 0].set_ylabel("P(banned token)")
    ax[0, 0].set_title("1. What the prompt does")
    for key, col, ls, nm in (("boost_all:ban", C2, "-", "real, all tokens"), ("boost_dec:ban", C2, "--", "real, decision token only"),
                             ("boost_all:other", C1, "-", "unrelated, all tokens")):
        m, lo, hi = (np.array(v) for v in S["boost"][key]["curve"])
        ax[0, 1].plot(K, m, color=col, ls=ls, lw=2, marker="o", ms=3, label=nm)
        ax[0, 1].fill_between(K, lo, hi, color=col, alpha=0.15)
    ax[0, 1].plot(reps, [S["repeat"][str(r)]["ban"]["said"][0] for r in reps], "k^", ms=8, label="real, said r times")
    ax[0, 1].set_xscale("log", base=2)
    ax[0, 1].axhline(0, color="black", lw=0.7)
    ax[0, 1].set_xlabel("attention multiplier k (or repetitions r)")
    ax[0, 1].set_ylabel("change in log-odds of the banned token")
    b = S["boost"]["boost_all:ban"]["beta"]
    ax[0, 1].set_title(f"2. Boost law: beta = {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]")
    ax[0, 1].legend(frameon=False, fontsize=8)
    m, lo, hi = (np.array(v) for v in S["prefix"])
    ax[0, 2].plot(K, m, color=C2, lw=2, marker="o", ms=3)
    ax[0, 2].fill_between(K, lo, hi, color=C2, alpha=0.15)
    ax[0, 2].set_xscale("log", base=2)
    ax[0, 2].axhline(0, color="black", lw=0.7)
    ax[0, 2].set_xlabel("attention multiplier k")
    ax[0, 2].set_ylabel("change in log-prob. per token of the program so far")
    ax[0, 2].set_title("3. Cost of the boost")
    ax[1, 0].scatter(n, att, s=6, color=C1, alpha=0.4)
    sl = S["dilution"]["natural_slope"]
    xs = np.array([n.min(), n.max()])
    ax[1, 0].plot(xs, np.exp(np.log(att).mean() + sl[0] * (np.log(xs) - np.log(n).mean())), color=C2, lw=2, label=f"slope {sl[0]:.2f} [{sl[1]:.2f}, {sl[2]:.2f}]")
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_xlabel("context length (tokens)")
    ax[1, 0].set_ylabel("share of attention on the constraint")
    ax[1, 0].set_title("4. Dilution")
    ax[1, 0].legend(frameon=False)
    W = np.array(S["knockout"]["windows"])
    bars = [W[:, j] for j in range(W.shape[1])] + [S["knockout"]["all"], S["knockout"]["rand"]]
    w = meta["window"]
    ax[1, 1].bar(range(len(bars)), [x[0] for x in bars], yerr=[[x[0] - x[1] for x in bars], [x[2] - x[0] for x in bars]],
                 color=[C2] * (len(bars) - 1) + [C3], capsize=3)
    ax[1, 1].set_xticks(range(len(bars)), [f"{j * w + 1}-{(j + 1) * w}" for j in range(W.shape[1])] + ["all", "control"], rotation=45)
    ax[1, 1].axhline(0, color="black", lw=0.7)
    ax[1, 1].set_ylabel("change in log-prob. of the banned token")
    ax[1, 1].set_title("5. Attention to the constraint cut, by layers")
    m, lo, hi = (np.array(v) for v in S["patch_in"])
    x = np.arange(1, len(m) + 1)
    ax[1, 2].plot(x, m, color=C2, lw=2)
    ax[1, 2].fill_between(x, lo, hi, color=C2, alpha=0.15)
    ax[1, 2].axhline(0, color="black", lw=0.7)
    ax[1, 2].set_xlabel("layer")
    ax[1, 2].set_ylabel("change in log-prob. of the banned token")
    ax[1, 2].set_title("6. From which layer on has the constraint arrived?")
    fig.suptitle(f"{S['model']}: {S['n_points']} decision points, {S['n_choice']} choice points")
    fig.tight_layout()
    fig.savefig(out / "figure.png", dpi=150)
    plt.close(fig)


def compare(root: Path) -> None:
    """One row per model and point set from every summary.json under root."""
    rows = []
    for f in sorted(root.glob("*/*/summary.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        rows.append((f.parent.name, s))
    if not rows:
        print(f"no summary.json under {root}")
        return
    rows.sort(key=lambda x: (x[0], x[1].get("family") or "", not x[1].get("coder"), x[1].get("params_b") or 0))
    md = ["# All models", "", "beta: odds of the banned token proportional to k^-beta. k_c: threshold multiplier. "
          "Dilution: log-log slope of attention against context length. Intervals: 95%.", "",
          "| Points | Model | B params | Choice points | Effect of the constraint (log-odds) | beta, real | beta, unrelated | beta, decision token only | beta from repetition | k_c | Dilution slope |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in rows:
        b = s["boost"]
        md.append(f"| {name} | {s['model']} | {s.get('params_b')} | {s['n_choice']} | {fmt(s['effect']['ban'], sign=True)} | {fmt(b['boost_all:ban']['beta'])} | "
                  f"{fmt(b['boost_all:other']['beta'])} | {fmt(b['boost_dec:ban']['beta'])} | {fmt(s['beta_repeat'])} | {s['k_c']:.2f} | {fmt(s['dilution']['natural_slope'])} |")
    (root / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    sets = sorted({n for n, _ in rows})
    for name, s in rows:
        if name != sets[-1] or not s.get("params_b"):
            continue
        col = "#D55E00" if s.get("coder") else "#0072B2"
        mk = "o" if s.get("family") == "qwen2.5" else "s"
        for a, v in ((ax[0], s["boost"]["boost_all:ban"]["beta"]), (ax[1], s["dilution"]["natural_slope"])):
            a.errorbar(s["params_b"], v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=col, marker=mk, capsize=3)
            a.annotate(s["model"], (s["params_b"], v[0]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    for a, t in ((ax[0], "Sensitivity exponent beta"), (ax[1], "Dilution slope (theory: -1)")):
        a.set_xscale("log")
        a.set_xlabel("parameters (billions)")
        a.set_title(f"{t}, point set '{sets[-1]}'")
    ax[1].axhline(-1, color="black", lw=0.7, ls="--")
    fig.tight_layout()
    fig.savefig(root / "compare.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="folder of one measured model")
    ap.add_argument("--compare", help="results folder: write compare.md and compare.png")
    a = ap.parse_args()
    if a.out:
        analyse(Path(a.out))
        print((Path(a.out) / "summary.md").read_text(encoding="utf-8"))
    if a.compare:
        compare(Path(a.compare))


if __name__ == "__main__":
    main()
