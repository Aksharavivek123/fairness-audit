"""Baseline ladder for news bias detection on BABE under three validation regimes:
random split (what the first review did), grouped-by-article split, and leave-one-outlet-out.
Shows how much of a headline number is leakage/source artifact. CPU only."""
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline

from ..paths import DATA_ROOT, RESULTS_DIR, ensure
from ..data.babe import load_babe
from ..data.splits import grouped_split, assert_no_group_overlap
from ..eval.metrics import binary_metrics, bootstrap_ci


def length_features(texts):
    s = pd.Series(texts)
    return np.c_[s.str.len(), s.str.split().str.len(), s.str.count(r"[,;:]"), s.str.count(r"[A-Z]")]


def models():
    tf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
    return {
        "majority": make_pipeline(tf(), DummyClassifier(strategy="most_frequent")),
        "tfidf_lr": make_pipeline(tf(), LogisticRegression(C=1.0, max_iter=2000)),
        "tfidf_svm": make_pipeline(tf(), LinearSVC(C=0.5)),
        "tfidf_cnb": make_pipeline(tf(), ComplementNB()),
    }


def run_regime(train, test, seed):
    out = {}
    for name, m in models().items():
        m.fit(train.text, train.label)
        pred = m.predict(test.text)
        score = m.decision_function(test.text) if hasattr(m, "decision_function") else None
        if score is not None:
            score = 1 / (1 + np.exp(-score))
        res = binary_metrics(test.label, pred, score)
        res["macro_f1_ci"] = bootstrap_ci(test.label, pred, "macro_f1", n=500, seed=seed, groups=test.group_id.values)
        out[name] = res
    lr = LogisticRegression(max_iter=1000).fit(length_features(train.text), train.label)
    pred = lr.predict(length_features(test.text))
    out["length_only_lr"] = binary_metrics(test.label, pred)
    return out


def regime_splits(df, seeds=(0, 1, 2), min_outlet_rows=50):
    """Yield (regime, fold, non_test, test) for the three validation regimes. For grouped_by_article,
    non_test keeps grouped_split's 'split' column (train/val). Shared with the fine-tuned detector stage
    (pipeline.stages.stage_detectors_grouped) so TF-IDF and RoBERTa see identical test sets."""
    for seed in seeds:
        tr, te = train_test_split(df, test_size=0.15, random_state=seed, stratify=df.label)
        yield "random_split", f"seed{seed}", tr, te
    for seed in seeds:
        d = grouped_split(df, "group_id", "label", seed=seed)
        assert_no_group_overlap(d)
        yield "grouped_by_article", f"seed{seed}", d[d.split != "test"], d[d.split == "test"]
    for outlet in sorted(df.outlet.unique()):  # deterministic
        te = df[df.outlet == outlet]
        if te.label.nunique() < 2 or len(te) < min_outlet_rows:
            continue
        yield "leave_one_outlet_out", outlet, df[df.outlet != outlet], te


def main(seeds=(0, 1, 2)):
    df = load_babe(DATA_ROOT)
    print("BABE rows", len(df), "groups", df.group_id.nunique(), "outlets", df.outlet.nunique())
    results = {"n_rows": len(df), "regimes": {}}
    reg = {"random_split": [], "grouped_by_article": [], "leave_one_outlet_out": []}
    loo = {}  # leave-one-outlet-out: averaged over outlets
    for regime, fold, tr, te in regime_splits(df, seeds):
        if regime == "leave_one_outlet_out":
            loo[fold] = run_regime(tr, te, 0)
        elif regime == "grouped_by_article":
            reg[regime].append(run_regime(tr[tr.split == "train"], te, int(fold[4:])))
        else:
            reg[regime].append(run_regime(tr, te, int(fold[4:])))
    reg["leave_one_outlet_out"] = [loo]
    # aggregate
    def agg(runs, model, metric):
        v = []
        for r in runs:
            if model in r and metric in r[model]:
                v.append(r[model][metric])
            else:
                v += [x[model][metric] for x in r.values() if isinstance(x, dict) and model in x]
        return float(np.mean(v)), float(np.std(v))
    summary = {}
    for rname, runs in reg.items():
        summary[rname] = {}
        for model in ["majority", "length_only_lr", "tfidf_lr", "tfidf_svm", "tfidf_cnb"]:
            for metric in ["accuracy", "macro_f1"]:
                m, s = agg(runs, model, metric)
                summary[rname].setdefault(model, {})[metric] = {"mean": round(m, 4), "std": round(s, 4)}
    results["summary"] = summary
    results["raw"] = reg
    ensure(RESULTS_DIR)
    (RESULTS_DIR / "news_detection_baselines.json").write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
