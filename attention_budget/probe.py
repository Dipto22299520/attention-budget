"""One model, run with small edits: to attention scores and to the residual stream.

All edits are additive changes to attention scores before the softmax (adding log k to the scores
of a span multiplies the attention odds of that span by k; a very negative number cuts it), or the
replacement of one layer's output at the last position by a saved vector.
"""
from __future__ import annotations

import copy


def decoder_blocks(model) -> list:
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return list(obj)
        except AttributeError:
            continue
    raise ValueError(f"cannot find the decoder blocks of {type(model).__name__}")


def chunks(xs, n):
    xs = list(xs)
    return [xs[i:i + n] for i in range(0, len(xs), n)]


class Probe:
    def __init__(self, model):
        import torch

        self.torch, self.model = torch, model
        self.blocks = decoder_blocks(model)
        self.L = len(self.blocks)
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.head = model.lm_head.weight.detach().float()
        self.low = torch.finfo(self.dtype).min
        self.attn_rows = self.patch = self.edits = self.keep = self.mask = None
        self.attn_out = [None] * self.L
        for i, b in enumerate(self.blocks):
            b.self_attn.register_forward_pre_hook(self._mask_hook(i), with_kwargs=True)
            b.self_attn.register_forward_hook(self._attn_hook(i))
            b.register_forward_hook(self._block_hook(i))

    # ---------------------------------------------------------------- hooks
    def _mask_hook(self, i):
        def f(_m, args, kwargs):
            m = self.mask
            mine = [(r, e) for r, es in enumerate(self.edits or []) for e in es if i in e["layers"]]
            if mine:
                m = m.expand(len(self.edits), -1, -1, -1).clone()
                for r, e in mine:
                    a, b = e["cols"]
                    m[r, 0, e["from"]:, a:b] += e["add"]
            kwargs["attention_mask"] = m
            return args, kwargs
        return f

    def _attn_hook(self, i):
        def f(_m, _a, out):
            if self.attn_rows is not None:
                q, (a, b) = self.attn_rows
                self.attn_out[i] = out[1][0, :, q, a:b].sum(-1).float().cpu()  # heads x positions
        return f

    def _block_hook(self, i):
        def f(_m, _a, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.patch and i in self.patch["layers"]:
                r = self.patch["layers"].index(i)
                h = h.clone()
                h[r, -1] = self.patch["vec"][i].to(h.dtype)
            if self.keep is not None:
                self.keep.append(h[0, -1].detach())
            if self.patch:
                return (h, *out[1:]) if isinstance(out, tuple) else h
        return f

    def _reset(self, eager=False):
        self.edits = self.patch = self.keep = self.attn_rows = None
        self.attn_out = [None] * self.L
        self.model.config._attn_implementation = "eager" if eager else "sdpa"

    def _causal(self, T):
        return self.torch.triu(self.torch.full((T, T), self.low, dtype=self.dtype, device=self.dev), 1)[None, None]

    # ---------------------------------------------------------------- runs
    def forward(self, ids: list[int], batch: int = 1, *, edits=None, keep=False, attn_rows=None):
        """Final hidden states [batch, T, d], after the last norm. edits: one list per row.
        keep: save each layer's output at the last position (row 0) in self.keep.
        attn_rows: (query positions, (a, b)) -> self.attn_out[layer] = attention of each head from
        those positions to tokens a..b (row 0)."""
        torch = self.torch
        self._reset(eager=attn_rows is not None)
        self.mask = self._causal(len(ids))
        self.edits, self.keep, self.attn_rows = edits, [] if keep else None, attn_rows
        x = torch.tensor([ids] * batch, device=self.dev)
        with torch.no_grad():
            h = self.model.model(input_ids=x, use_cache=False).last_hidden_state
        self.edits = self.attn_rows = None
        return h

    def last_step(self, ids: list[int], *, bias=None, patch=None, batch: int = 8):
        """Final hidden state of the LAST token, [rows, d], for variants in which only the last
        token is treated differently. The tokens before it are computed once and shared.
          bias   one (a, b, add) per row: `add` on the last token's attention scores to a..b, all layers
          patch  one vector per layer: row i = the last token's output of layer i replaced by patch[i]"""
        torch = self.torch
        T = len(ids)
        rows = list(range(self.L)) if patch is not None else list(range(len(bias)))
        self._reset()
        out = []
        with torch.no_grad():
            x = torch.tensor([ids], device=self.dev)
            self.mask = self._causal(T - 1)
            cache = self.model.model(input_ids=x[:, :-1], use_cache=True).past_key_values
            for rs in chunks(rows, batch):
                m = torch.zeros((len(rs), 1, 1, T), dtype=self.dtype, device=self.dev)
                if patch is not None:
                    self.patch = {"layers": rs, "vec": patch}
                else:
                    for j, r in enumerate(rs):
                        a, b, add = bias[r]
                        m[j, 0, 0, a:b] = add
                self.mask = m
                c = copy.deepcopy(cache)
                c.batch_repeat_interleave(len(rs))
                h = self.model.model(input_ids=x[:, -1:].expand(len(rs), 1), past_key_values=c, use_cache=True)
                out.append(h.last_hidden_state[:, -1])
        self.patch = None
        return torch.cat(out)

    def logp(self, h):
        """Log-probabilities over the vocabulary (float32); h is already normed."""
        return (h.float() @ self.head.T).log_softmax(-1)

    def edit(self, layers, cols, start, add):
        """`add` on the attention scores from every position >= start to tokens cols = (a, b)."""
        return {"layers": set(layers), "cols": cols, "from": start, "add": add}

    def cut(self, layers, cols, start):
        return self.edit(layers, cols, start, self.low / 4)
