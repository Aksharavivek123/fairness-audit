import os, sys, json
sys.path.insert(0, "src")
import pytest
RAW = os.environ.get("FIX_RAW")
pytestmark = pytest.mark.skipif(not RAW, reason="needs FIX_RAW (raw data + synthetic fixtures)")


def test_build_v2_all_sources(tmp_path):
    import pandas as pd
    from fairaudit.data.build_v2 import build
    from fairaudit.data.splits import assert_no_group_overlap
    r = build(wnc_n=300, router_per_source=300, raw_dir=RAW, out_dir=tmp_path)
    assert set(r["sizes"]) >= {"BABE", "CUAD_clauses", "WNC_pairs", "CLAUDETTE"}, r
    for f, g in [("news_babe.csv", "group_id"), ("legal_cuad_clauses.csv", "group_id"), ("news_wnc_pairs.csv", "group_id"), ("router.csv", "group_id")]:
        d = pd.read_csv(tmp_path / f)
        assert_no_group_overlap(d, g)
    w = pd.read_csv(tmp_path / "news_wnc_pairs.csv")
    assert all(len(json.loads(x)) >= 1 for x in w.rationale_words)  # gold rationale present
    det = pd.read_csv(tmp_path / "news_wnc_det.csv")
    assert set(det.label) == {0, 1} and det.groupby("pair_id").split.nunique().max() == 1
    cl = pd.read_csv(tmp_path / "legal_claudette.csv")
    assert {"y_0", "y_7", "split"} <= set(cl.columns)
    assert (tmp_path / "DATASHEET.md").exists()


def test_segmentation_offsets():
    from fairaudit.data.common import segment_clauses
    txt = "ARTICLE 1 Definitions. " + "The Company shall pay the fee within thirty days of invoice. " * 5 + "\n\nARTICLE 2 Term. This Agreement lasts one year and renews automatically each year unless cancelled."
    segs = segment_clauses(txt, max_words=30)
    assert len(segs) >= 3
    for s, e, t in segs:
        assert " ".join(txt[s:e].split()) == t
