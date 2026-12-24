"""The steering sampler on tiny random models (CPU), for both architectures used in the paper."""
import copy
import math
import os

import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")

from attention_budget import steer  # noqa: E402
from attention_budget.lexicon import Lexicon  # noqa: E402
from attention_budget.probe import Probe  # noqa: E402
from attention_budget.steer import Steerer, parse  # noqa: E402

IDS = [1, 7, 12, 30, 31, 32, 9, 44, 21, 13, 50, 17]
SPAN = (3, 6)
EOS = {0}


class Lex:
    hits = Lexicon.hits

    def __init__(self, rules):
        self.rules = rules


LEX = Lex([([5, 6, 7, 20, 21, 22, 23], "any", []), ([8, 40, 41], "only", [9, 10, 11, 12, 13]),
           ([14, 42, 43], "unless", list(range(30, 64)))])
NEVER = Lex([([63], "only", [63])])


def tiny(kind):
    torch.manual_seed(0)
    kw = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=512, initializer_range=0.4, tie_word_embeddings=True)
    m = tf.Qwen2ForCausalLM(tf.Qwen2Config(**kw)) if kind == "qwen" else tf.LlamaForCausalLM(tf.LlamaConfig(**kw))
    return m.eval()


def gen(S, spec, lex=LEX, n=6, temperature=1.0, max_tokens=40, **kw):
    return S.generate(IDS, SPAN, lex, parse(spec), n, temperature, max_tokens, seed=3, **kw)


@pytest.fixture(params=["qwen", "llama"])
def S(request):
    return Steerer(tiny(request.param), EOS)


@pytest.mark.parametrize("kind", ["qwen", "llama"])
def test_peek_is_the_boost_of_the_deciding_token_and_leaves_the_cache_alone(kind):
    m = tiny(kind)
    S, P = Steerer(copy.deepcopy(m), EOS), Probe(copy.deepcopy(m))
    with torch.no_grad():
        out = S.base(input_ids=torch.tensor([IDS]), use_cache=True)
        cache = out.past_key_values
        plain = S.head(out.last_hidden_state[:, -1]).float().log_softmax(-1)
        cache.batch_repeat_interleave(3)
        ks = [1.0, 4.0, 16.0]
        q = S._peek(cache, torch.tensor([IDS[-1]] * 3), len(IDS), SPAN, torch.tensor(ks)).log_softmax(-1)
        ref = P.logp(P.last_step(IDS, bias=[(*SPAN, math.log(k)) for k in ks]))
    assert torch.allclose(q, ref, atol=1e-4)
    assert torch.allclose(q[0], plain[0], atol=1e-4) and not torch.allclose(q[2], plain[0], atol=1e-2)
    assert cache.get_seq_length() == len(IDS)


def test_methods_that_change_nothing_give_the_plain_program(S):
    plain, logs = gen(S, "plain")
    assert any(len(r) > 3 for r in plain)
    assert gen(S, "plain")[0] == plain                       # same seed, same programs
    assert gen(S, "fixed-1")[0] == plain
    assert gen(S, "always-1")[0] == plain                    # every step peeks; the cache must survive it
    assert gen(S, "gate-16", tau=1.5)[0] == plain            # a gate that never opens
    assert gen(S, "gate-16", lex=NEVER)[0] == plain and gen(S, "block", lex=NEVER)[0] == plain
    assert all(lg["opened"] == 0 and lg["events"] == [] for lg in logs)


@pytest.mark.parametrize("kind", ["qwen", "llama"])
def test_first_token_matches_the_probe(kind):
    m = tiny(kind)
    S, P = Steerer(copy.deepcopy(m), EOS), Probe(copy.deepcopy(m))
    for k in (4.0, 64.0):
        dec = P.logp(P.last_step(IDS, bias=[(*SPAN, math.log(k))]))[0].argmax().item()
        every = P.logp(P.forward(IDS, edits=[[P.edit(range(P.L), SPAN, SPAN[1], math.log(k))]])[0, -1]).argmax().item()
        assert S.generate(IDS, SPAN, NEVER, parse(f"always-{k:g}"), 1, 0.0, 1)[0][0][:1] in ([dec], [])
        assert S.generate(IDS, SPAN, NEVER, parse(f"fixed-{k:g}"), 1, 0.0, 1)[0][0][:1] in ([every], [])


def test_gate_with_threshold_zero_is_always(S):
    a, la = gen(S, "always-16")
    g, lg = gen(S, "gate-16", tau=0.0)
    assert a == g and a != gen(S, "plain")[0]
    for row, log in zip(g, lg):
        assert log["steps"] == len(row) and log["opened"] in (len(row), len(row) + 1)
        assert log["events"][0][0] == 0 and log["events"][0][2] == 16.0


def test_block_never_writes_a_trigger_and_plain_does(S):
    plain, logs = gen(S, "plain", n=8)
    blocked, _ = gen(S, "block", n=8)
    hits = lambda row: [j - 1 for j in LEX.hits([IDS[-1]] + row)]  # noqa: E731
    assert sum(bool(hits(r)) for r in plain) >= 3
    assert not any(hits(r) for r in blocked)
    for p, b, log in zip(plain, blocked, logs):       # the same program up to plain's first trigger word
        first = hits(p)[0] if hits(p) else len(p)
        assert p[:first] == b[:first]
        assert (log["first_trigger"] or [None])[0] == (hits(p)[0] if hits(p) else None)


def test_gated_programs_equal_plain_until_the_gate_opens(S):
    plain, _ = gen(S, "plain", n=8)
    for spec in ("gate-16", "adapt"):
        rows, logs = gen(S, spec, n=8, tau=0.2)
        assert any(lg["opened"] for lg in logs)
        for p, r, lg in zip(plain, rows, logs):
            first = lg["events"][0][0] if lg["events"] else max(len(p), len(r))
            assert p[:first] == r[:first]
            assert all(e[1] >= 0.2 for e in lg["events"])
            assert lg["rmax"] >= max([e[1] for e in lg["events"]], default=0) - 1e-4


@pytest.mark.parametrize("beta", [None, 1.0])
def test_adapt_stops_at_the_smallest_boost_that_is_enough(S, beta):
    rows, logs = gen(S, "adapt", n=8, tau=0.1, kmax=64.0, beta=beta)
    ev = [e for lg in logs for e in lg["events"]]
    assert ev
    for _step, r0, k, r1 in ev:
        assert r0 >= 0.1 and 1.0 <= k <= 64.0 and r1 <= r0 + 1e-4 and (k > 1.0 or abs(r1 - r0) < 1e-4)
    assert any(e[2] > 1.0 for e in ev)
    if beta is None:                       # the boosts tried are 4, 16, 64; a larger one only if a smaller was not enough
        assert {e[2] for e in ev} <= {1.0, 4.0, 16.0, 64.0}


def test_parse():
    assert parse("gate-16") == {"kind": "gate", "k": 16.0, "repeat": 1}
    assert parse("repeat-4") == {"kind": "plain", "k": 1.0, "repeat": 4}
    for bad in ("gate", "plain-2", "boost-4", "repeat-1", "fixed-0", "adapt-3"):
        with pytest.raises(ValueError):
            parse(bad)


def test_trigger_words_with_the_real_tokenizer():
    try:
        tok = tf.AutoTokenizer.from_pretrained(os.environ.get("AB_TOKENIZER", "Qwen/Qwen2.5-Coder-0.5B-Instruct"))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    hit = lambda f, s: bool(Lexicon(tok, f).hits(ids(s)))  # noqa: E731
    assert hit("b:sum", "x = sum(a)") and hit("b:sum", "print(sum(a))") and hit("b:sum", "t=sum(a)")
    assert not hit("b:sum", "total_sum = checksum + mysum")
    assert hit("c:maxmin", "m=max(a)") and hit("c:maxmin", "print(min(a, b))") and not hit("c:maxmin", "maximum = 3")
    assert hit("m:collections", "import heapq,collections") and hit("m:collections", "from collections import deque")
    assert hit("m:bisect", "import sys,bisect") and hit("b:pow", "mod=pow(a,b)")
    assert hit("a:join", "print(''.join(x))") and hit("a:join", 'print(" ".join(x))') and not hit("a:join", "join = 3")
    assert hit("c:sort", "a.sort()") and hit("c:sort", "b = sorted(a)") and not hit("c:sort", "sort = 1")
    assert hit("c:dict", "d = {}\nfor i in a:") and hit("c:dict", "d = defaultdict(int)") and hit("c:dict", "d=dict()")
    assert not hit("c:dict", "print(f\"{a}\")") and not hit("c:dict", "print('{}'.format(a))")
    with pytest.raises(KeyError):
        Lexicon(tok, "c:recursion")
    t = {"task_id": "x", "statement": "Add two numbers.", "phrase": "Do not use the built-in sum()."}
    for rep in (1, 3):
        p, (a, b) = steer.encode(tok, t, rep)
        assert tok.decode(p[a:b]).strip() == " ".join(["Constraint: Do not use the built-in sum()."] * rep)


def test_sample_score_report(tmp_path):
    import json
    from pathlib import Path

    from attention_budget import judge, steer_report

    try:
        tok = tf.AutoTokenizer.from_pretrained(os.environ.get("AB_TOKENIZER", "Qwen/Qwen2.5-Coder-0.5B-Instruct"))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    torch.manual_seed(0)
    cfg = tf.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=8192, tie_word_embeddings=True, initializer_range=0.3)
    w = tmp_path / "tiny"
    m = tf.Qwen2ForCausalLM(cfg)
    m.generation_config.eos_token_id = tok.eos_token_id
    m.save_pretrained(w)
    tok.save_pretrained(w)
    root = Path(__file__).resolve().parents[1]
    out, methods = tmp_path / "steer" / "tiny", ["plain", "gate-16", "block", "repeat-2"]
    kw = dict(n=3, limit=6, weights=str(w), max_tokens=12)
    steer.run("tiny", methods, str(out), str(root / "data/tasks.jsonl"), **kw)
    rows = [json.loads(l) for l in open(out / "gate-16" / "samples.jsonl", encoding="utf-8")]
    assert len(rows) == 6 and all(len(r["texts"]) == 3 and len(r["logs"]) == 3 for r in rows)
    info = json.loads((out / "gate-16" / "info.json").read_text())
    assert info["tau"] == steer.TAU and info["trigger_words"] and json.loads((out / "plain" / "info.json").read_text())["tau"] is None
    steer.run("tiny", methods, str(out), str(root / "data/tasks.jsonl"), **kw)        # resumes: nothing to do
    assert sum(1 for _ in open(out / "plain" / "samples.jsonl", encoding="utf-8")) == 6
    ran = judge.run(str(out), str(root / "data/tasks.jsonl"), str(tmp_path))
    j = [json.loads(l) for l in open(out / "block" / "judged.jsonl", encoding="utf-8")]
    assert len(j) == 6 and (j[0]["passes"] is not None) == ran
    S = steer_report.analyse(str(out))
    assert S["problems"] == 6 and set(S["methods"]) == set(methods) and S["programs_were_run"] == ran
    for d in methods:                       # with correctness filled in, the report gains its columns
        rs = [json.loads(l) for l in open(out / d / "judged.jsonl", encoding="utf-8")]
        with open(out / d / "judged.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r | {"passes": [i % 2 == 0 for i in range(len(r["valid"]))]}) + "\n")
    S = steer_report.analyse(str(out))
    assert S["programs_were_run"] and "passes and obeys" in (out / "steer.md").read_text()
    assert len(S["methods"]["block"]["good_change"]) == 3
