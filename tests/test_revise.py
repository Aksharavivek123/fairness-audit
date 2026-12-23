import os, sys
sys.path.insert(0, "src")
import pytest
TINY = os.environ.get("TINY_DIR")


def test_baselines():
    from fairaudit.revise.baselines import delete_flagged, lexicon_replace
    assert delete_flagged("the disgraceful plan failed", ["disgraceful"]) == "the plan failed"
    assert "controversial" not in lexicon_replace("the controversial plan")


@pytest.mark.skipif(not TINY, reason="needs TINY_DIR")
def test_lora_sft_then_dpo_smoke(tmp_path):
    from fairaudit.revise.llm import load_lm, make_prompt, sft, dpo, generate, build_preference_pairs
    model, tok = load_lm(TINY + "/lm", lora={"r": 4, "alpha": 8, "targets": ["c_attn"]})
    ex = [(make_prompt("the disgraceful plan failed"), "the plan failed")] * 16
    h = sft(model, tok, ex, tmp_path / "sft", epochs=1, bs=4, grad_accum=2, log=lambda *a: None)
    assert len(h) > 0
    out = generate(model, tok, [make_prompt("the disgraceful plan failed")], max_new_tokens=8)
    assert isinstance(out[0][0], str)
    trip = [(make_prompt("a b c"), "a b", "a b c d")] * 8
    r = dpo(model, tok, trip, tmp_path / "dpo", bs=4, grad_accum=1, lr=1e-3, log=lambda *a: None)
    assert len(r["pref_acc"]) > 0
    items = [{"prompt": make_prompt("the disgraceful plan"), "orig": "the disgraceful plan", "domain": "news"}] * 4
    t, st = build_preference_pairs(model, tok, items, lambda o, c, d: float(len(c)), n_samples=4, min_gap=0.0, bs=2, log=lambda *a: None)
    assert isinstance(t, list)
