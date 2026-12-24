"""Trigger words: the tokens with which a program starts to use a forbidden feature.

The words come from the constraint itself ("Do not use the built-in sum()" -> sum). They are written
down here once, by hand, for every constraint, before any run; nothing is fitted to the test
problems. Three kinds:

  names    an identifier wherever it stands: sum, sorted, math, Counter
  methods  an identifier right after a dot: .join, .count
  braces   an opening curly bracket that starts a dict

A token is a trigger when its text ENDS in such a word (optionally followed by an opening
parenthesis) and the word is not the tail of a longer identifier: " sum", "(sum" and "sum(" are
triggers for sum; "_sum" is not, and the token "sum" is not when the token before it ends in a
letter, digit or underscore (as in check|sum). When the tokenizer splits a word (",c|ollections",
"=p|ow", "default|dict"), the piece that completes it is a trigger right after the piece before it.
A method name that is its own token ("join") is a trigger only after a token that ends in a dot. A
brace is not a trigger right after a quote or a closing brace (text inside a string).

Each rule is (token ids, mode, ids of the token before): mode "any" = always a trigger, "only" =
only after one of those tokens, "unless" = except after one of those tokens.

The same rules drive the gate (how likely is a trigger as the next token?) and the hard-blocking
baseline (triggers can never be written), so the two are compared on equal terms.
"""
from __future__ import annotations

import re

NAMES = {
    "c:sort": ["sorted"], "c:maxmin": ["max", "min"], "c:set": ["set", "frozenset"],
    "c:dict": ["dict", "Counter", "defaultdict", "OrderedDict"],
    "b:sum": ["sum"], "b:enumerate": ["enumerate"], "b:zip": ["zip"], "b:abs": ["abs"], "b:pow": ["pow"],
    "b:any": ["any", "all"], "b:all": ["any", "all"],
    "c:while": ["while"], "c:for": ["for"], "c:lambda": ["lambda"],
    "m:numpy": ["numpy"], "m:re": ["re"],
    **{f"m:{m}": [m] for m in ("itertools", "collections", "math", "heapq", "bisect", "functools", "fractions",
                               "decimal", "datetime", "string")},
}
METHODS = {"c:sort": ["sort"], **{f"a:{m}": [m] for m in ("count", "join", "replace", "index", "find")}}
BRACES = {"c:dict"}
FEATURES = sorted(set(NAMES) | set(METHODS))   # constraints with trigger words; the others cannot be gated
BEFORE = ("", " ", "\n", "\t", ",", "=", "(", "[", ":", "+", "-", "*", "/", "%", "<", ">", ".")  # what may stand before a word

_strings: dict = {}


def vocab_strings(tok) -> list[str]:
    """The text of every token, special tokens as ''. Computed once per tokenizer."""
    key = id(tok)
    if key not in _strings:
        special = set(tok.all_special_ids)
        texts = tok.batch_decode([[i] for i in range(len(tok))], skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False)
        _strings[key] = ["" if i in special else s for i, s in enumerate(texts)]
    return _strings[key]


class Lexicon:
    def __init__(self, tok, feature: str):
        if feature not in NAMES and feature not in METHODS:
            raise KeyError(f"no trigger words for {feature}")
        self.feature = feature
        V = vocab_strings(tok)
        names, methods = NAMES.get(feature, []), METHODS.get(feature, [])
        ident = [i for i, s in enumerate(V) if re.search(r"[A-Za-z0-9_]$", s)]
        always, bare, pairs = set(), set(), {}
        if names:
            alt = "|".join(map(re.escape, names))
            inner, whole = re.compile(r"[^A-Za-z0-9_](?:%s)\(?$" % alt), re.compile(r"^(?:%s)\(?$" % alt)
            always |= {i for i, s in enumerate(V) if inner.search(s)}
            bare |= {i for i, s in enumerate(V) if whole.match(s)}
            for w in names:                      # split words: the last piece, right after the piece before it
                for pre in BEFORE:
                    ids = tok(pre + w, add_special_tokens=False)["input_ids"]
                    if len(ids) < 2 or ids[-1] in always:
                        continue
                    if ids[-1] in bare and not re.search(r"[A-Za-z0-9_]$", V[ids[-2]]):
                        continue                 # already a trigger in this place
                    pairs.setdefault(ids[-2], set()).add(ids[-1])
        dots = [i for i, s in enumerate(V) if s.endswith(".")]
        after_dot = set()
        if methods:
            alt = "|".join(map(re.escape, methods))
            dotted, whole = re.compile(r"\.(?:%s)\(?$" % alt), re.compile(r"^(?:%s)\(?$" % alt)
            always |= {i for i, s in enumerate(V) if dotted.search(s)}
            after_dot = {i for i, s in enumerate(V) if whole.match(s)} - always
        self.rules: list[tuple[list[int], str, list[int]]] = []
        if always:
            self.rules.append((sorted(always), "any", []))
        if bare - always:
            self.rules.append((sorted(bare - always), "unless", ident))
        if after_dot:
            self.rules.append((sorted(after_dot), "only", dots))
        for prev, last in sorted(pairs.items()):
            self.rules.append((sorted(last), "only", [prev]))
        if feature in BRACES:
            brace = [i for i, s in enumerate(V) if re.match(r"[\s=(\[,:]*\{", s)]
            self.rules.append((brace, "unless", [i for i, s in enumerate(V) if re.search(r"[\"'}]$", s)]))
        if not self.rules:
            raise KeyError(f"{feature}: no token of this tokenizer matches the trigger words")

    def words(self, tok) -> list:
        """The rules as text, for the record (long token lists are cut)."""
        V = vocab_strings(tok)
        cut = lambda xs: [V[i] for i in xs[:40]] + ([f"... {len(xs)} in all"] if len(xs) > 40 else [])  # noqa: E731
        return [{"tokens": cut(ids), "mode": mode, "before": cut(prev) if len(prev) <= 40 else f"{len(prev)} tokens"}
                for ids, mode, prev in self.rules]

    def hits(self, ids: list[int]) -> list[int]:
        """Positions in a token sequence that are triggers (the same rule the sampler applies)."""
        R = [(set(a), mode, set(p)) for a, mode, p in self.rules]
        out = []
        for j, t in enumerate(ids):
            prev = ids[j - 1] if j else None
            if any(t in a and (mode == "any" or (mode == "only") == (prev in p)) for a, mode, p in R):
                out.append(j)
        return out
