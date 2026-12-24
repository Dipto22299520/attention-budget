"""Every edit does what it says, checked on a tiny random model (CPU, a few seconds)."""
import math
import random

import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")

from attention_budget import prompts  # noqa: E402
from attention_budget.probe import Probe  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    cfg = tf.Qwen2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, tie_word_embeddings=True, initializer_range=0.3)
    model = tf.Qwen2ForCausalLM(cfg).eval()
    a = [random.Random(0).randrange(50) for _ in range(12)]
    with torch.no_grad():
        plain = model(torch.tensor([a])).logits[0].log_softmax(-1)
    return Probe(model), a, plain


def same(x, y):
    return torch.allclose(x, y, atol=1e-4)


def test_hooks_change_nothing_by_themselves(setup):
    P, a, plain = setup
    assert same(P.logp(P.forward(a)[0]), plain)
    assert same(P.logp(P.forward(a, attn_rows=([3, 11], (0, 12)))[0]), plain)
    assert all(torch.allclose(x.sum(), torch.tensor(8.0), atol=1e-3) for x in P.attn_out)  # attention sums to 1
    assert same(P.logp(P.last_step(a, bias=[(2, 5, 0.0)]))[0], plain[-1])


def test_cut_removes_all_influence(setup):
    P, a, _ = setup
    c = a[:2] + [(x + 1) % 50 for x in a[2:5]] + a[5:]
    cut = [[P.cut(range(3), (2, 5), 5)]]
    assert same(P.forward(a, 1, edits=cut)[0, 5:], P.forward(c, 1, edits=cut)[0, 5:])
    assert not same(P.forward(a)[0, 5:], P.forward(c)[0, 5:])
    pc = P.logp(P.forward(c)[0])
    two = P.logp(P.forward(c, 2, edits=[cut[0], []]))
    assert same(two[1], pc) and (two[0, 5:] - pc[5:]).abs().max() > 0.05  # an edit stays in its own row


def test_last_step_matches_the_full_run(setup):
    P, a, plain = setup
    b = [random.Random(1).randrange(50) for _ in range(9)]
    P.forward(a, keep=True)
    ra = P.keep
    patched = P.logp(P.last_step(b, patch=ra, batch=2))
    assert same(patched[2], plain[-1]) and not same(patched[0], plain[-1])  # last layer swapped = the other run
    for k in (0.25, 8.0):  # boosting only the decision token: cached shortcut = full pass with the edit
        full = P.forward(a, 1, edits=[[P.edit(range(3), (2, 5), len(a) - 1, math.log(k))]])[0, -1]
        assert same(P.last_step(a, bias=[(2, 5, math.log(k))])[0], full)
    # this random model gives a's tokens 2:5 almost no attention, so show the effect on another input
    c = a[:2] + [(x + 1) % 50 for x in a[2:5]] + a[5:]
    assert not same(P.last_step(c, bias=[(2, 5, math.log(8.0))])[0], P.last_step(c, bias=[(2, 5, 0.0)])[0])


def test_boost_is_repetition_in_one_layer():
    """The identity the theory rests on: with keys that do not depend on position, k copies of a
    token get exactly the attention of one copy boosted by log k."""
    torch.manual_seed(0)
    s = torch.randn(6)                       # attention scores of 6 tokens; token 2 is "the sentence"
    v = torch.randn(6, 4)                    # their value vectors
    for k in (2, 5):
        boosted = s.clone()
        boosted[2] += math.log(k)
        out_boost = boosted.softmax(0) @ v
        rep = torch.cat([s, s[2:3].repeat(k - 1)])
        out_rep = rep.softmax(0) @ torch.cat([v, v[2:3].repeat(k - 1, 1)])
        assert torch.allclose(out_boost, out_rep, atol=1e-6)


def test_prompt_variants():
    base = prompts.user_text("S", "Do not sort.")
    assert base.endswith("nothing else. Constraint: Do not sort.\n\nS")
    assert prompts.user_text("S") == base.replace(" Constraint: Do not sort.", "")
    assert prompts.user_text("S", "Do not sort.", repeat=3).count("Constraint: Do not sort.") == 3
    assert prompts.user_text("S", None, dup=2).endswith("\n\nS\n\nS")
