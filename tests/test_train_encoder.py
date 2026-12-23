import os, sys, tempfile
import pandas as pd
sys.path.insert(0, "src")
TINY = os.environ.get("TINY_DIR")
import pytest


@pytest.mark.skipif(not TINY or not os.environ.get("BABE_DIR"), reason="needs TINY_DIR (offline tiny model) and BABE_DIR")
def test_binary_training_runs_and_calibrates():
    from fairaudit.detect.train_encoder import train_encoder, Detector
    from fairaudit.data.babe import load_babe
    from fairaudit.data.splits import grouped_split, assert_no_group_overlap
    df = load_babe(os.environ["BABE_DIR"]).head(400)
    d = grouped_split(df, "group_id", "label")
    assert_no_group_overlap(d)
    with tempfile.TemporaryDirectory() as t:
        r = train_encoder(d[d.split == "train"], d[d.split == "val"], d[d.split == "test"], TINY + "/bert", t, epochs=1, bs=16, max_len=48, log=lambda *a: None)
        assert 0 <= r["accuracy"] <= 1 and r["temperature"] > 0
        det = Detector(t + "/best")
        p = det.proba(["this is a terrible disgraceful policy", "the committee met on tuesday"])
        assert len(p) == 2
