"""Checks for the prior-work metrics and LexGLUE re-scoring (synthetic data; never reported)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from lexglue_metrics import lexglue_f1
from fairaudit.pipeline.stages_v4 import _pryzant_metrics


def test_pryzant_copy_rows():
    ref = ["the ex ##ecu ##tive was criticized", "a fine day"]
    m, _, acc = _pryzant_metrics(ref, ref)
    assert m["accuracy"] == 100.0 and abs(m["bleu_corpus"] - 100.0) < 1e-6
    m, _, _ = _pryzant_metrics(["the ex ##ecu ##tive was wrongly criticized", "a fine day"], ref)
    assert m["accuracy"] == 50.0 and m["bleu_corpus"] < 100


def test_lexglue_none_column():
    y = np.vstack([np.eye(8, dtype=int), np.zeros((2, 8), dtype=int)])
    perfect = lexglue_f1(y, y.astype(float))
    assert perfect["micro_f1"] == 1.0 and perfect["macro_f1"] == 1.0
    # predicting nothing gets the 'no unfair label' rows right, so micro-F1 is not zero (LexGLUE behaviour)
    none = lexglue_f1(y, np.zeros_like(y, dtype=float))
    assert 0 < none["micro_f1"] < 1
