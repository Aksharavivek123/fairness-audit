import sys
sys.path.insert(0, "src")
from fairaudit.verify.components import entity_preservation, word_edit_distance
from fairaudit.verify.panel import VerifierPanel
from fairaudit.verify.reward import reward


def test_entities_legal():
    o = "The Licensee shall pay $5,000 within 30 days or 5% interest accrues."
    ok = "The Licensee must pay $5,000 within 30 days; 5% interest may accrue."
    bad = "The Licensee must pay a fair amount within a reasonable time."
    assert entity_preservation(o, ok)[0] == 1.0
    k, miss = entity_preservation(o, bad)
    assert k < 1 and "money" in miss


def test_edit_distance():
    assert word_edit_distance("a b c", "a b c") == 0
    assert 0 < word_edit_distance("a b c d", "a x c d") <= 0.25


def test_panel_pass_and_fail():
    det = lambda t: 0.9 if "disgraceful" in t else 0.1
    p = VerifierPanel("news", det)
    v = p.verify("the disgraceful plan failed", "the plan failed")
    assert v.passed and v.scores["bias_drop"] > 0.7
    v2 = p.verify("the disgraceful plan failed", "the disgraceful plan did fail")
    assert not v2.passed and "bias_drop" in v2.failures and v2.feedback()


def test_reward_gate_and_order():
    det = lambda t: 0.9 if "disgraceful" in t else 0.1
    o = "The Company owes $100 for the disgraceful delay."
    assert reward(o, "The Company owes money for the delay.", det, "legal") == -1.0
    good = reward(o, "The Company owes $100 for the delay.", det, "legal")
    bad = reward(o, o, det, "legal")
    assert good > bad
