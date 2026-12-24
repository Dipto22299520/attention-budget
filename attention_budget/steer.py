"""Steering while the program is written: look harder at the constraint only when it is needed.

Every method writes programs for the same problems with the same random numbers, so two methods
give the same program until the first step at which they differ.

  plain       the model as released
  repeat-R    the constraint is said R times in the prompt; nothing else changes
  fixed-K     every token after the constraint looks K times harder at it, in all layers, all the
              time (the earlier "boost" runs)
  block       trigger words can never be written (hard blocking)
  always-K    only the token that decides the next word looks K times harder, at every step
  gate-K      the same, but only at steps where the chance of a trigger word is at least TAU
  adapt       gated, with the smallest boost that brings that chance back under TAU (at most KMAX);
              if none does, the boost with the lowest chance, and no boost when boosting raises it

"Looks K times harder" = log K is added to the attention scores towards the constraint sentence
before the softmax, which multiplies the attention odds of the sentence by K.

In always / gate / adapt the program written so far is always read by the unchanged model: the
boost is applied to one extra pass of the deciding token, which is then thrown away. A program
during which the gate never opens is therefore the plain model's program, token for token.

TAU and KMAX were fixed before the first run and are not tuned on the test problems.
"""
from __future__ import annotations

import math
import time
import zlib
from pathlib import Path

from . import prompts
from .io import append_jsonl, read_jsonl, write_json
from .lexicon import FEATURES, Lexicon
from .models import MODELS
from .probe import decoder_blocks

TAU = 0.05          # the gate opens when trigger words have at least this probability
KMAX = 64.0         # adapt never boosts more than this
K_START = 4.0       # adapt's first boost when no exponent is given
MAX_TOKENS = 512
SEED = 0
MAX_EVENTS = 24     # gate openings written out per program
KINDS = ("plain", "repeat", "fixed", "block", "always", "gate", "adapt")


def parse(spec: str) -> dict:
    """'gate-16' -> {'kind': 'gate', 'k': 16.0, 'repeat': 1}"""
    kind, _, arg = spec.partition("-")
    if kind not in KINDS or (arg == "") != (kind in ("plain", "block", "adapt")):
        raise ValueError(f"unknown method {spec!r}; use plain, repeat-R, fixed-K, block, always-K, gate-K or adapt")
    c = {"kind": kind, "k": 1.0, "repeat": 1}
    if kind == "repeat":
        c["repeat"] = int(arg)
        if c["repeat"] < 2:
            raise ValueError(spec)
        c["kind"] = "plain"
    elif arg:
        c["k"] = float(arg)
        if not c["k"] > 0:
            raise ValueError(spec)
    return c


def encode(tok, task: dict, repeat: int = 1) -> tuple[list[int], tuple[int, int]]:
    """Prompt token ids and the token range [a, b) of the constraint sentence(s)."""
    text = prompts.chat_text(tok, prompts.user_text(task["statement"], task["phrase"], repeat))
    sent = prompts.sentence(task["phrase"], repeat)
    if text.count(sent) != 1:
        raise ValueError(f"{task['task_id']}: constraint sentence found {text.count(sent)} times")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    a = text.index(sent)
    hit = [i for i, (x, y) in enumerate(enc["offset_mapping"]) if y > a and x < a + len(sent)]
    return enc["input_ids"], (hit[0], hit[-1] + 1)


class Steerer:
    def __init__(self, model, eos: set[int]):
        import torch

        self.torch, self.model, self.eos = torch, model, sorted(eos)
        self.base, self.head = model.model, model.lm_head
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.low = torch.finfo(self.dtype).min
        self.V = model.lm_head.out_features
        self.mask = None
        for block in decoder_blocks(model):
            block.self_attn.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, _module, args, kwargs):
        if self.mask is not None:
            kwargs["attention_mask"] = self.mask
        return args, kwargs

    def _peek(self, cache, cur, T: int, span: tuple[int, int], k):
        """Next-token logits when the deciding token (the last one read, `cur`, at position T - 1)
        looks k times harder at the constraint; k has one value per row. The token is read a second
        time at the same position, blind to its first copy, and the second copy is removed again, so
        the cache is left exactly as it was."""
        torch = self.torch
        a, b = span
        n = cur.shape[0]
        m = torch.zeros((n, 1, 1, T + 1), dtype=self.dtype, device=self.dev)
        m[:, 0, 0, a:b] = k.log().to(self.dtype)[:, None]
        m[..., T - 1] = self.low
        self.mask = m
        try:
            out = self.base(input_ids=cur[:, None], past_key_values=cache, use_cache=True,
                            position_ids=torch.full((n, 1), T - 1, device=self.dev))
        finally:
            self.mask = None
        out.past_key_values.crop(-1)     # negative = remove that many tokens (all library versions)
        return self.head(out.last_hidden_state[:, -1]).float()

    def generate(self, ids: list[int], span: tuple[int, int], lex: Lexicon, cfg: dict, n: int,
                 temperature: float = 1.0, max_tokens: int = MAX_TOKENS, seed: int = 0, tau: float = TAU,
                 kmax: float = KMAX, beta: float | None = None) -> tuple[list[list[int]], list[dict]]:
        """n continuations of `ids` (without the end token) and one log per continuation.
        temperature 0 = greedy."""
        torch = self.torch
        kind, k, (a, b) = cfg["kind"], cfg["k"], span
        T, V, dev = len(ids), self.V, self.dev
        temp = temperature if temperature > 0 else 1.0
        gen = torch.Generator(device=dev).manual_seed(seed)
        flag = lambda xs: torch.zeros(V, dtype=torch.bool, device=dev).index_fill_(  # noqa: E731
            0, torch.tensor(xs, dtype=torch.long, device=dev), True)
        rules = [(flag(ids_), mode, flag(prev)) for ids_, mode, prev in lex.rules]
        eos = torch.tensor(self.eos, device=dev)
        row = None
        try:
            with torch.no_grad():
                if kind == "fixed":
                    m = torch.triu(torch.full((T, T), self.low, dtype=self.dtype, device=dev), 1)
                    m[b:, a:b] += math.log(k)
                    self.mask = m[None, None]
                    row = torch.zeros((1, 1, 1, T), dtype=self.dtype, device=dev)
                    row[..., a:b] = math.log(k)
                out = self.base(input_ids=torch.tensor([ids], device=dev), use_cache=True)
                self.mask = None
                cache, h = out.past_key_values, out.last_hidden_state[:, -1]
                if n > 1:
                    cache.batch_repeat_interleave(n)
                    h = h.expand(n, -1)
                cur = torch.full((n,), ids[-1], dtype=torch.long, device=dev)
                done = torch.zeros(n, dtype=torch.bool, device=dev)
                fired = torch.zeros(n, dtype=torch.long, device=dev)
                rmax = torch.zeros(n, device=dev)
                toks, hit, events = [], [None] * n, [[] for _ in range(n)]
                for step in range(max_tokens):
                    logits = self.head(h).float()
                    forb = torch.zeros((n, V), dtype=torch.bool, device=dev)
                    for ids_, mode, prev in rules:     # trigger words, given the token before
                        forb |= ids_[None] if mode == "any" else ids_[None] & (prev[cur] == (mode == "only"))[:, None]
                    r = ((logits / temp).softmax(-1) * forb).sum(-1)     # chance of a trigger word next
                    live = ~done
                    rmax = torch.maximum(rmax, r * live)
                    use = logits
                    if kind in ("always", "gate", "adapt"):
                        fire = live if kind == "always" else live & (r >= tau)
                        if bool(fire.any()):
                            kk = torch.full((n,), k if kind != "adapt" else K_START, device=dev)
                            if kind == "adapt" and beta:  # the boost the power law says is enough
                                odds = (r / (1 - r).clamp_min(1e-9)).clamp_min(1e-9)
                                kk = ((odds * (1 - tau) / tau) ** (1 / beta)).clamp(2.0, kmax)
                            q = self._peek(cache, cur, T, span, kk)
                            r1 = ((q / temp).softmax(-1) * forb).sum(-1)
                            if kind == "adapt":
                                # Try stronger boosts while the chance stays at or above tau, and keep
                                # the one with the lowest chance. A boost that makes a trigger word
                                # MORE likely (the sentence names the word) is never used: k stays 1.
                                best_q, best_r, best_k = logits, r, torch.ones(n, device=dev)
                                while True:
                                    better = fire & (r1 < best_r)
                                    best_q = torch.where(better[:, None], q, best_q)
                                    best_r, best_k = torch.where(better, r1, best_r), torch.where(better, kk, best_k)
                                    more = fire & (best_r >= tau) & (kk < kmax)
                                    if not bool(more.any()):
                                        break
                                    kk = torch.where(more, (kk * (2.0 if beta else 4.0)).clamp(max=kmax), kk)
                                    q = self._peek(cache, cur, T, span, kk)
                                    r1 = ((q / temp).softmax(-1) * forb).sum(-1)
                                q, r1, kk = best_q, best_r, best_k
                            use = torch.where(fire[:, None], q, logits)
                            fired += fire
                            for i in fire.nonzero()[:, 0].tolist():
                                if len(events[i]) < MAX_EVENTS:
                                    events[i].append([step, round(float(r[i]), 4), round(float(kk[i]), 2),
                                                      round(float(r1[i]), 4)])
                    elif kind == "block":
                        use = logits.masked_fill(forb, float("-inf"))
                    if temperature > 0:   # Gumbel-max: the noise does not depend on the method
                        u = torch.rand((n, V), generator=gen, device=dev).clamp_min(1e-20)
                        nxt = (use / temperature - (-u.log()).log()).argmax(-1)
                    else:
                        nxt = use.argmax(-1)
                    wrote = forb.gather(1, nxt[:, None])[:, 0] & live
                    for i in wrote.nonzero()[:, 0].tolist():
                        if hit[i] is None:
                            hit[i] = [step, round(float(r[i]), 4)]
                    toks.append(nxt)
                    done |= torch.isin(nxt, eos)
                    if bool(done.all()):
                        break
                    if row is not None:
                        row = torch.nn.functional.pad(row, (0, 1))
                        self.mask = row
                    out = self.base(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                    self.mask = None
                    cache, h = out.past_key_values, out.last_hidden_state[:, -1]
                    cur, T = nxt, T + 1
        finally:
            self.mask = None
        res, logs = [], []
        for i, r_ in enumerate(torch.stack(toks, 1).tolist()):
            cut = next((j for j, t in enumerate(r_) if t in self.eos), len(r_))
            res.append(r_[:cut])
            logs.append({"steps": cut, "opened": int(fired[i]), "rmax": round(float(rmax[i]), 4),
                         "first_trigger": hit[i], "events": events[i]})
        return res, logs


def load(model_key: str, weights: str | None = None, dtype: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hub, dt, *_ = MODELS.get(model_key, (weights, dtype or "float32", None, None, None))
    weights, dtype = weights or hub, dtype or dt
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(weights)
    model = AutoModelForCausalLM.from_pretrained(weights, torch_dtype=getattr(torch, dtype if cuda else "float32"))
    model = model.to("cuda" if cuda else "cpu").eval()
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) | {tok.eos_token_id}
    info = {"model": model_key, "weights": weights, "dtype": dtype if cuda else "float32",
            "device": torch.cuda.get_device_name(0) if cuda else "cpu", "torch": torch.__version__}
    return tok, Steerer(model, {x for x in eos if x is not None}), info


def run(model_key: str, specs: list[str], out: str, tasks_file: str, n: int = 16, limit: int | None = None,
        weights: str | None = None, dtype: str | None = None, tau: float = TAU, kmax: float = KMAX,
        beta: float | None = None, max_tokens: int = MAX_TOKENS, temperature: float = 1.0) -> None:
    """Writes <out>/<method>/samples.jsonl (one row per problem: texts, logs) and info.json. Resumes."""
    from tqdm import tqdm

    cfgs = {s: parse(s) for s in specs}
    tasks = [t for t in read_jsonl(tasks_file) if t["feature"] in FEATURES]
    skipped = sum(1 for t in read_jsonl(tasks_file)) - len(tasks)
    tasks = tasks[:limit] if limit else tasks
    todo = {s: [t for t in tasks if t["task_id"] not in {r["task_id"] for r in read_jsonl(Path(out) / s / "samples.jsonl")}]
            for s in specs}
    print(f"{model_key}: {len(tasks)} problems ({skipped} left out: their constraint has no trigger word), "
          f"{n} programs each; to do: " + ", ".join(f"{s} {len(v)}" for s, v in todo.items()), flush=True)
    if not any(todo.values()):
        return
    tok, S, info = load(model_key, weights, dtype)
    lex = {}
    for spec in specs:
        cfg, d = cfgs[spec], Path(out) / spec
        d.mkdir(parents=True, exist_ok=True)
        t0, n_tok = time.time(), 0
        for t in tqdm(todo[spec], desc=f"{model_key} {spec}"):
            f = t["feature"]
            lex[f] = lex.get(f) or Lexicon(tok, f)
            ids, span = encode(tok, t, cfg["repeat"])
            seed = zlib.crc32(f"{SEED}:{t['task_id']}".encode())
            rows, logs = S.generate(ids, span, lex[f], cfg, n, temperature, max_tokens, seed, tau, kmax, beta)
            n_tok += sum(len(r) for r in rows)
            append_jsonl(d / "samples.jsonl", [{
                "task_id": t["task_id"], "texts": [tok.decode(r, skip_special_tokens=True) for r in rows], "logs": logs}])
        write_json(d / "info.json", info | {
            "method": spec, "n": n, "temperature": temperature, "max_tokens": max_tokens, "seed": SEED,
            "tau": tau if cfg["kind"] in ("gate", "adapt") else None, "kmax": kmax if cfg["kind"] == "adapt" else None,
            "beta": beta if cfg["kind"] == "adapt" else None, "problems": len(tasks), "tasks": str(tasks_file),
            "seconds_this_session": round(time.time() - t0), "tokens_this_session": n_tok,
            "trigger_words": {f: L.words(tok) for f, L in sorted(lex.items())}})
