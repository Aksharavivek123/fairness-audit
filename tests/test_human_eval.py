"""Checks for the agreement statistic used on human ratings (synthetic data; never reported)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from human_eval import krippendorff_alpha


def test_perfect_agreement_is_one():
    x = np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5], [2, 2, 2]], dtype=float)
    assert abs(krippendorff_alpha(x, "interval") - 1.0) < 1e-9
    assert abs(krippendorff_alpha(x, "ordinal") - 1.0) < 1e-9


def test_random_ratings_near_zero():
    rng = np.random.default_rng(0)
    x = rng.integers(1, 6, size=(300, 3)).astype(float)
    assert abs(krippendorff_alpha(x, "interval")) < 0.1


def test_missing_values_and_disagreement():
    x = np.array([[1, 2, np.nan], [3, 3, 4], [5, 4, 5], [np.nan, np.nan, 2]], dtype=float)
    a = krippendorff_alpha(x, "interval")
    assert 0 < a < 1
