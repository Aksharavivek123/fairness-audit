"""CLAUDETTE baselines (multi-label, 8 unfairness categories) on the official splits."""
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score
from ..data.claudette import CATEGORIES


def run(v2_dir):
    d = pd.read_csv(f"{v2_dir}/legal_claudette.csv")
    cols = [f"y_{j}" for j in range(len(CATEGORIES))]
    tr, te = d[d.split == "train"], d[d.split == "test"]
    out = {"n_train": len(tr), "n_test": len(te), "majority_micro_f1": 0.0}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
    Xtr, Xte = vec.fit_transform(tr.text), vec.transform(te.text)
    clf = OneVsRestClassifier(LogisticRegression(C=4, max_iter=2000, class_weight="balanced")).fit(Xtr, tr[cols].values)
    P = clf.predict(Xte)
    Y = te[cols].values
    out["tfidf_lr"] = {"micro_f1": float(f1_score(Y, P, average="micro", zero_division=0)), "macro_f1": float(f1_score(Y, P, average="macro", zero_division=0)),
                       "per_label_f1": dict(zip(CATEGORIES, map(float, f1_score(Y, P, average=None, zero_division=0))))}
    unf_true, unf_pred = Y.any(1).astype(int), P.any(1).astype(int)
    out["tfidf_lr"]["unfair_vs_fair_f1"] = float(f1_score(unf_true, unf_pred, zero_division=0))
    out["unfair_rate_test"] = float(unf_true.mean())
    out["all_unfair_baseline_f1"] = float(f1_score(unf_true, np.ones_like(unf_true), zero_division=0))
    return out
