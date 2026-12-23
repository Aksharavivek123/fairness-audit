import os, sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, "src")
TINY = os.environ.get("TINY_DIR")


def test_bootstrap_stat_ci_and_paired():
    from fairaudit.eval.metrics import bootstrap_stat_ci, paired_bootstrap_stat, mean_stat, ratio_stat, macro_f1_stat
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 1, 400), rng.normal(0.0, 1, 400)
    ci = bootstrap_stat_ci(mean_stat(a), 400, n=300)
    assert ci["ci_low"] < ci["value"] < ci["ci_high"] and abs(ci["value"] - a.mean()) < 1e-12
    p = paired_bootstrap_stat(mean_stat(a), mean_stat(b), 400, n=300)
    assert p["diff"] > 0 and p["ci_low"] > 0 and p["p_not_better"] == 0.0
    same = paired_bootstrap_stat(mean_stat(a), mean_stat(a), 400, n=100)
    assert same["diff"] == 0 and same["p_not_better"] == 1.0
    assert ratio_stat([1, 0, 1, 0], [1, 1, 1, 0])(np.arange(4)) == pytest.approx(2 / 3)
    y, pr = np.array([0, 1] * 50), np.array([0, 1] * 50)
    g = np.repeat(np.arange(25), 4)  # cluster bootstrap over groups
    assert bootstrap_stat_ci(macro_f1_stat(y, pr), 100, n=50, groups=g)["ci_low"] == 1.0


def test_evaluate_revisions_items():
    from fairaudit.revise.evaluate import evaluate_revisions, item_frame
    det = lambda xs: np.array([0.9 if "disgraceful" in x else 0.2 for x in xs])
    o = ["the disgraceful plan failed", "the plan failed", "a disgraceful act"]
    r = ["the plan failed", "the plan failed", "a disgraceful act"]
    it = {}
    m = evaluate_revisions(o, r, None, det, det, items=it)
    assert m["bias_drop_verifier_detector"] == pytest.approx(np.mean(np.array(it["p_orig_verifier_detector"]) - np.array(it["p_rev_verifier_detector"])))
    assert it["unchanged"] == [False, True, True] and len(it["edit_distance"]) == 3
    f = item_frame({"x": it, "y": it})
    assert len(f) == 6 and set(f.system) == {"x", "y"}


def test_revision_cis_script(tmp_path):
    import subprocess, json
    outs = pd.DataFrame({"orig": ["the disgraceful plan failed today"] * 20, "gold": ["the plan failed today"] * 20, "spans_pred": ["[]"] * 20,
                         "good": ["the plan failed today"] * 20, "bad": ["the disgraceful plan failed today"] * 20})
    items = pd.concat([pd.DataFrame({"system": s, "item": range(20), "p_orig_verifier_detector": 0.9, "p_rev_verifier_detector": p})
                       for s, p in [("good", 0.1), ("bad", 0.9), ("gold_reference", 0.1)]])
    outs.to_csv(tmp_path / "o.csv", index=False); items.to_csv(tmp_path / "i.csv", index=False)
    subprocess.run([sys.executable, "scripts/revision_cis.py", "--outputs", str(tmp_path / "o.csv"), "--item-scores", str(tmp_path / "i.csv"),
                    "--out", str(tmp_path / "r.json"), "--n-boot", "50"], check=True)
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["systems"]["good"]["bias_drop_verifier_detector"]["value"] == pytest.approx(0.8)
    assert r["systems"]["good"]["bleu_vs_gold"]["value"] == pytest.approx(100)
    assert r["systems"]["bad"]["flipped_verifier_detector"]["value"] == 0


@pytest.mark.skipif(not TINY, reason="needs TINY_DIR")
def test_detectors_grouped_stage(tmp_path, monkeypatch):
    from fairaudit.pipeline import stages
    rng = np.random.default_rng(0)
    pos, neg = ["disgraceful", "radical", "shameful"], ["met", "said", "reported"]
    rows = []
    for i in range(160):
        y = int(rng.integers(0, 2))
        rows.append({"id": f"babe_{i}", "text": f"the senator {rng.choice(pos if y else neg)} on the bill number {i}", "label": y,
                     "outlet": ["a", "b", "c", "d"][i % 4], "group_id": f"g{i // 4}", "biased_words": "[]"})
    v2 = tmp_path / "v2"; v2.mkdir()
    pd.DataFrame(rows).to_csv(v2 / "news_babe.csv", index=False)
    for k, v in {"DATA_ROOT": tmp_path / "raw", "V2_DIR": v2, "RESULTS_DIR": tmp_path / "res", "MODEL_ROOT": tmp_path / "models"}.items():
        monkeypatch.setattr(stages, k, v)
    cfg = {"models": {"news_reward_detector": TINY + "/bert"}, "revise": {},
           "detect": {"seeds": [0], "epochs": 1, "bs": 16, "lr": 1e-4, "max_len": 24},
           "grouped": {"zero_shot": False, "n_boot": 20, "min_outlet_rows": 20}}
    res = stages.stage_detectors_grouped(cfg)
    s = res["summary"]
    assert set(s) == {"random_split", "grouped_by_article", "leave_one_outlet_out"}
    assert s["leave_one_outlet_out"]["n_folds"] == 4 and s["leave_one_outlet_out"]["pooled_macro_f1"]["n"] == 160
    p = pd.read_csv(tmp_path / "res" / "detectors_grouped_preds.csv")
    assert {"roberta_score", "tfidf_lr_pred"} <= set(p.columns)
    assert not (tmp_path / "models" / "grouped" / "random_split" / "seed0" / "best").exists()  # models removed to save disk


def test_revision_cis_combines_output_files(tmp_path):
    import subprocess, json
    base = {"orig": ["the disgraceful plan failed badly today"] * 10, "gold": ["the plan failed badly today"] * 10}
    pd.DataFrame({**base, "spans_pred": ["[]"] * 10, "a": ["the plan failed badly today"] * 10}).to_csv(tmp_path / "o1.csv", index=False)
    pd.DataFrame({**base, "spans_occ": ["[]"] * 10, "b": base["orig"]}).to_csv(tmp_path / "o2.csv", index=False)
    subprocess.run([sys.executable, "scripts/revision_cis.py", "--outputs", str(tmp_path / "o1.csv"), str(tmp_path / "o2.csv"),
                    "--compare", "a:b", "--out", str(tmp_path / "r.json"), "--n-boot", "20"], check=True)
    r = json.loads((tmp_path / "r.json").read_text())
    assert set(r["systems"]) == {"a", "b", "gold_reference"}
    bleu = [p for p in r["paired"] if p["metric"] == "bleu_vs_gold"][0]
    assert bleu["A"] == "a" and bleu["advantage_A"] > 0
