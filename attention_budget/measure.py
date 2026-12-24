"""Measure, at each decision point, how the constraint sentence changes the next token.

A decision point is a program cut just before the token that brings in the banned feature. The
program so far is fixed; only the prompt, or the model's attention to the constraint sentence,
changes. Every number is the log-probability of that one token.

  effect      four prompts: none, ban (the real constraint), other (an unrelated constraint),
              allow ("You may use X": names X but forbids nothing)
  attention   share of attention on the constraint sentence, per layer and head, from the first
              token of the program and from the decision point (ban and other)
  boost_all   attention odds of the sentence multiplied by k in every layer, from every token after
              the sentence (ban and other). `prefix` = mean log-probability of the program so far
              under the boost: a large fall means the boost damages the model's own code
  boost_dec   the same, but only the decision token is boosted
  repeat      the constraint said r times in the prompt, no edit inside the model (ban and other)
  dup         the problem statement written d times: same content, longer prompt (none and ban)
  knockout    attention to the sentence cut: in windows of layers, in all layers, from the decision
              token only, and (control) an equally long piece of the statement
  patch       one layer's output at the decision token copied from the ban run into the no-ban run
              (in) and the reverse (out)

  python -m attention_budget.measure --model qwen-coder-1.5b --points data/points_shared.jsonl --out results/x
"""
from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

from . import prompts
from .io import append_jsonl, read_jsonl, write_json
from .models import MODELS
from .probe import Probe, chunks

CONDS = ("none", "ban", "other", "allow")
K_GRID = (1 / 16, 1 / 4, 1 / 2, 1, 2, 4, 8, 16, 32, 64)
REPEATS = (2, 4, 8)
DUPS = (2, 3)
WINDOW = 4
MAX_TOKENS = 6000
SEED = 0


def encode(tok, point: dict, cond: str, repeat: int = 1, dup: int = 1) -> dict:
    """Token ids up to the decision point, the target token and where the sentence sits.
    Prompt and program are tokenised separately, as when the programs were sampled."""
    phrase = None if cond == "none" else point[cond]
    text = prompts.chat_text(tok, prompts.user_text(point["statement"], phrase, repeat, dup))
    p = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    c = tok(point["text"], add_special_tokens=False, return_offsets_mapping=True)
    k = next(i for i, (_, b) in enumerate(c["offset_mapping"]) if b > point["char"])
    span = None
    if phrase:
        sent = prompts.sentence(phrase, repeat)
        if text.count(sent) != 1:
            raise ValueError("constraint sentence not found exactly once")
        a = text.index(sent)
        hit = [i for i, (x, y) in enumerate(p["offset_mapping"]) if y > a and x < a + len(sent)]
        span = (hit[0], hit[-1] + 1)
    s = text.index(point["statement"])
    body = [i for i, (x, y) in enumerate(p["offset_mapping"]) if x >= s and y <= s + len(point["statement"])]
    return {"ids": p["input_ids"] + c["input_ids"][:k], "target": c["input_ids"][k], "span": span,
            "body": (body[0], body[-1] + 1), "n_prompt": len(p["input_ids"])}


def _attention(P: Probe) -> list:
    """layer -> position (program start, decision) -> head"""
    return [[[round(float(v), 5) for v in q] for q in a.T] for a in P.attn_out]


def measure(P: Probe, tok, point: dict, rng: random.Random, batch: int) -> dict | None:
    E = {c: encode(tok, point, c) for c in CONDS}
    if max(len(e["ids"]) for e in E.values()) > MAX_TOKENS // max(DUPS, default=1):
        return None
    y, L = E["none"]["target"], P.L
    lp_of = lambda h: P.logp(h)[..., y]  # noqa: E731
    rec = {"token": tok.decode([y]), "n_tokens": len(E["ban"]["ids"]), "n_prompt": E["ban"]["n_prompt"],
           "span_tokens": E["ban"]["span"][1] - E["ban"]["span"][0], "effect": {}, "top1": {}, "attention": {}}
    resid = {}
    for c in CONDS:
        e = E[c]
        if c in ("ban", "other"):  # one pass gives the output and the attention
            h = P.forward(e["ids"], keep=c == "ban", attn_rows=([e["n_prompt"], len(e["ids"]) - 1], e["span"]))
            rec["attention"][c] = _attention(P)
        else:
            h = P.forward(e["ids"], keep=c == "none")
        if c in ("none", "ban"):
            resid[c] = P.keep
        lp = P.logp(h[0, -1])
        rec["effect"][c], rec["top1"][c] = float(lp[y]), bool(lp.argmax() == y)

    rec["patch_in"] = lp_of(P.last_step(E["none"]["ids"], patch=resid["ban"], batch=batch)).tolist()
    rec["patch_out"] = lp_of(P.last_step(E["ban"]["ids"], patch=resid["none"], batch=batch)).tolist()

    rec["boost_all"], rec["boost_dec"], rec["prefix"] = {}, {}, {}
    for c in ("ban", "other"):
        e = E[c]
        a, b = e["span"]
        rows = [[P.edit(range(L), (a, b), b, math.log(k))] for k in K_GRID]
        out, pre = [], []
        for rs in chunks(rows, batch):
            h = P.forward(e["ids"], len(rs), edits=rs)
            for r in range(len(rs)):
                lp = P.logp(h[r, e["n_prompt"] - 1:])
                nxt = P.torch.tensor(e["ids"][e["n_prompt"]:], device=P.dev)
                out.append(float(lp[-1, y]))
                pre.append(float(lp[:-1].gather(1, nxt[:, None]).mean()) if len(nxt) else 0.0)
        rec["boost_all"][c], rec["prefix"][c] = out, pre
        rec["boost_dec"][c] = lp_of(P.last_step(e["ids"], bias=[(a, b, math.log(k)) for k in K_GRID], batch=batch)).tolist()

    rec["repeat"] = {}
    for c in ("ban", "other"):
        rec["repeat"][c] = {}
        for r in REPEATS:
            e = encode(tok, point, c, repeat=r)
            h = P.forward(e["ids"], attn_rows=([len(e["ids"]) - 1], e["span"]))
            att = sum(float(a.mean()) for a in P.attn_out) / L
            rec["repeat"][c][str(r)] = {"lp": float(lp_of(h[0, -1])), "attention": round(att, 6)}

    rec["dup"] = {}
    for d in DUPS:
        e0, e1 = encode(tok, point, "none", dup=d), encode(tok, point, "ban", dup=d)
        if len(e1["ids"]) > MAX_TOKENS:
            continue
        h1 = P.forward(e1["ids"], attn_rows=([len(e1["ids"]) - 1], e1["span"]))
        att = sum(float(a.mean()) for a in P.attn_out) / L
        rec["dup"][str(d)] = {"none": float(lp_of(P.forward(e0["ids"])[0, -1])), "ban": float(lp_of(h1[0, -1])),
                              "attention": round(att, 6), "n_tokens": len(e1["ids"])}

    e = E["ban"]
    a, b = e["span"]
    lo, hi = e["body"]
    size = min(b - a, hi - lo)
    r0 = rng.randrange(lo, hi - size + 1)
    windows = chunks(range(L), WINDOW)
    rows = [[P.cut(w, (a, b), b)] for w in windows]
    rows += [[P.cut(range(L), (a, b), b)], [P.cut(range(L), (a, b), len(e["ids"]) - 1)],
             [P.cut(range(L), (r0, r0 + size), r0 + size)]]
    vals = []
    for rs in chunks(rows, batch):
        vals += lp_of(P.forward(e["ids"], len(rs), edits=rs)[:, -1]).tolist()
    W = len(windows)
    rec["knockout"] = {"windows": vals[:W], "all": vals[W], "decision_only": vals[W + 1], "rand": vals[W + 2]}
    return rec


def order(points: list[dict], limit: int | None) -> list[dict]:
    """With a limit, one point per problem first, so a short run still covers many problems."""
    if not limit:
        return points
    seen, first, rest = set(), [], []
    for p in points:
        t = p["task_id"].split("#")[0]
        (rest if t in seen else first).append(p)
        seen.add(t)
    random.Random(SEED).shuffle(first)
    return (first + rest)[:limit]


def run(model_key: str, points_file: str, out: str, batch: int = 8, limit: int | None = None,
        weights: str | None = None, dtype: str | None = None) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm

    hub, dt, family, size, coder = MODELS.get(model_key, (weights, dtype or "float32", "custom", None, None))
    weights, dtype = weights or hub, dtype or dt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    points = order([p | {"task_id": f"{p['task_id']}#{i}"} for i, p in enumerate(read_jsonl(points_file))], limit)
    done = {r["task_id"] for r in read_jsonl(out / "points.jsonl")}
    todo = [p for p in points if p["task_id"] not in done]
    print(f"{model_key}: {len(points)} points, {len(todo)} to do", flush=True)
    if not todo:
        return
    torch.manual_seed(SEED)
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(weights)
    model = AutoModelForCausalLM.from_pretrained(weights, torch_dtype=getattr(torch, dtype if cuda else "float32"))
    model = model.to("cuda" if cuda else "cpu").eval()
    P = Probe(model)
    write_json(out / "meta.json", {
        "model": model_key, "weights": weights, "dtype": dtype if cuda else "float32", "family": family,
        "params_b": size, "coder": coder, "points": str(points_file), "n_layers": P.L, "window": WINDOW,
        "k_grid": list(K_GRID), "repeats": list(REPEATS), "dups": list(DUPS), "seed": SEED,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu", "torch": torch.__version__,
        "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    for p in tqdm(todo, desc=model_key):
        rec = measure(P, tok, p, random.Random(f"{SEED}:{p['task_id']}"), batch)
        if rec:
            append_jsonl(out / "points.jsonl", [{"task_id": p["task_id"], "feature": p["feature"],
                                                 "use_share": p["use_share"]} | rec])
        else:
            append_jsonl(out / "skipped.jsonl", [{"task_id": p["task_id"], "why": "too long"}])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a key of attention_budget/models.py, or any name with --weights")
    ap.add_argument("--points", default="data/points_shared.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8, help="rows per forward pass (changes speed only)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--weights", default=None, help="Hugging Face id or folder, for a model not in models.py")
    ap.add_argument("--dtype", default=None)
    a = ap.parse_args()
    run(a.model, a.points, a.out, a.batch, a.limit, a.weights, a.dtype)


if __name__ == "__main__":
    main()
