"""measure -> report -> compare on a tiny random model with the real tokenizer (CPU).

Skipped when the tokenizer cannot be loaded. AB_TOKENIZER may point to a local copy."""
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")

from attention_budget import measure, report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_measure_report_compare(tmp_path):
    try:
        tok = tf.AutoTokenizer.from_pretrained(os.environ.get("AB_TOKENIZER", "Qwen/Qwen2.5-Coder-0.5B-Instruct"))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    torch.manual_seed(0)
    cfg = tf.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=8192, tie_word_embeddings=True, initializer_range=0.3)
    d = tmp_path / "tiny"
    tf.Qwen2ForCausalLM(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    out = tmp_path / "results" / "tiny" / "shared"
    measure.run("tiny", str(ROOT / "data/points_shared.jsonl"), str(out), batch=4, limit=14, weights=str(d))
    rows = [json.loads(l) for l in open(out / "points.jsonl", encoding="utf-8")]
    assert len(rows) == 14 and len({r["task_id"].split("#")[0] for r in rows}) == 14
    r = rows[0]
    one = measure.K_GRID.index(1)
    for c in ("ban", "other"):  # k = 1 is the unedited run, in both scopes
        assert abs(r["boost_all"][c][one] - r["effect"][c]) < 1e-3 and abs(r["boost_dec"][c][one] - r["effect"][c]) < 1e-3
    assert abs(r["patch_in"][-1] - r["effect"]["ban"]) < 1e-3 and abs(r["patch_out"][-1] - r["effect"]["none"]) < 1e-3
    assert len(r["attention"]["ban"]) == 4 and len(r["attention"]["ban"][0]) == 2 and len(r["attention"]["ban"][0][0]) == 4
    assert set(r["repeat"]["ban"]) == {"2", "4", "8"} and r["dup"]["2"]["n_tokens"] > r["n_tokens"]
    measure.run("tiny", str(ROOT / "data/points_shared.jsonl"), str(out), batch=4, limit=14, weights=str(d))  # resumes: nothing to do
    assert sum(1 for _ in open(out / "points.jsonl", encoding="utf-8")) == 14
    S = report.analyse(out)
    assert S["n_points"] == 14 and (out / "summary.md").exists() and (out / "figure.png").exists()
    report.compare(tmp_path / "results")
    assert (tmp_path / "results" / "compare.md").exists()
