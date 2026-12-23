import os, sys
sys.path.insert(0, "src")
import numpy as np, pytest
TINY = os.environ.get("TINY_DIR")


@pytest.mark.skipif(not TINY, reason="needs TINY_DIR")
def test_all_methods_and_metrics():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from fairaudit.explain.attribution import attribute_words, plausibility, faithfulness
    tok = AutoTokenizer.from_pretrained(TINY + "/bert")
    m = AutoModelForSequenceClassification.from_pretrained(TINY + "/bert")
    text = "the disgraceful senator viciously attacked the reasonable plan"
    prob = lambda xs: np.array([float(__import__("torch").softmax(m(**tok(x, return_tensors="pt")).logits, -1)[0, 1]) for x in xs])
    for meth in ["ig", "occlusion", "attention", "random"]:
        sc, sp = attribute_words(m, tok, text, meth)
        assert len(sc) == len(sp) == 8
    pl = plausibility(sc, sp, ["disgraceful", "viciously"])
    assert 0 <= pl["iou"] <= 1
    f = faithfulness(prob, text, sc, sp)
    assert set(f) == {"comprehensiveness", "sufficiency"}
