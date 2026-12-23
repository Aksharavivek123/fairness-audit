"""Shortcut audit for the News-vs-Legal router (Phase 0).

Quantifies how much of a high router accuracy comes from artifacts: text length, source identity,
or document leakage. Uses whichever sources are available (BABE, CUAD always; WNC, CLAUDETTE when
present) and reports:
  A. as-ingested CUAD (whole contracts) vs BABE: length-only accuracy
  B. clause-segmented CUAD vs BABE: TF-IDF vs length-only vs shuffled-label control
  C. random split vs grouped split (contract/article) for B
  D. leave-one-source-out accuracy
"""
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from ..paths import DATA_ROOT, RESULTS_DIR, ensure
from ..data.babe import load_babe
from ..data.cuad import load_cuad_clauses, load_cuad_contracts
from ..data.splits import grouped_split, assert_no_group_overlap


def _len_feats(s):
    s = pd.Series(list(s))
    return np.c_[np.log1p(s.str.len()), np.log1p(s.str.split().str.len())]


def _tfidf_lr():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000),
                         LogisticRegression(C=0.5, max_iter=2000))


def acc_len(tr, te):
    m = LogisticRegression(max_iter=1000).fit(_len_feats(tr.text), tr.y)
    return float((m.predict(_len_feats(te.text)) == te.y).mean())


def acc_tfidf(tr, te, shuffle=False, seed=0):
    y = tr.y.values.copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(y)
    m = _tfidf_lr().fit(tr.text, y)
    return float((m.predict(te.text) == te.y).mean())


def balanced_frame(news, legal, n, seed=0):
    n = min(n, len(news), len(legal))
    a = news.sample(n, random_state=seed).assign(y=0)
    b = legal.sample(n, random_state=seed).assign(y=1)
    return pd.concat([a, b], ignore_index=True)[["text", "y", "group_id", "source"]]


def main(extra_news=None, extra_legal=None, n=3000):
    babe = load_babe(DATA_ROOT)
    news_srcs = {"BABE": babe}
    legal_srcs = {}
    contracts = load_cuad_contracts(DATA_ROOT)
    clauses = load_cuad_clauses(DATA_ROOT)
    legal_srcs["CUAD_clauses"] = clauses
    for k, v in (extra_news or {}).items():
        news_srcs[k] = v
    for k, v in (extra_legal or {}).items():
        legal_srcs[k] = v
    out = {"sources": {"news": list(news_srcs), "legal": list(legal_srcs)}}

    # A. as-ingested: whole contracts vs BABE sentences
    whole = pd.DataFrame({"text": contracts.context.map(lambda t: " ".join(t.split())), "group_id": "cuad_" + contracts.contract_id, "source": "CUAD_whole"})
    A = balanced_frame(babe, whole, n=len(whole))
    tr, te = train_test_split(A, test_size=0.3, random_state=0, stratify=A.y)
    out["A_as_ingested"] = {
        "n_per_class": int(len(A) // 2),
        "median_words_news": int(A[A.y == 0].text.str.split().str.len().median()),
        "median_words_legal": int(A[A.y == 1].text.str.split().str.len().median()),
        "length_only_acc": acc_len(tr, te), "tfidf_acc": acc_tfidf(tr, te),
    }

    # B/C. clause-segmented
    news_all = pd.concat([v[["text", "group_id", "source"]] for v in news_srcs.values()], ignore_index=True)
    legal_all = pd.concat([v[["text", "group_id", "source"]] for v in legal_srcs.values()], ignore_index=True)
    B = balanced_frame(news_all, legal_all, n=n)
    res = {"n_per_class": int(len(B) // 2), "median_words_news": int(B[B.y == 0].text.str.split().str.len().median()),
           "median_words_legal": int(B[B.y == 1].text.str.split().str.len().median())}
    rs, gs, ln, sh = [], [], [], []
    for seed in range(3):
        trr, ter = train_test_split(B, test_size=0.3, random_state=seed, stratify=B.y)
        rs.append(acc_tfidf(trr, ter)); ln.append(acc_len(trr, ter)); sh.append(acc_tfidf(trr, ter, shuffle=True, seed=seed))
        d = grouped_split(B.rename(columns={}), "group_id", "y", fracs=(0.7, 0.15, 0.15), seed=seed)
        assert_no_group_overlap(d)
        gs.append(acc_tfidf(d[d.split == "train"], d[d.split == "test"]))
    res.update({"tfidf_random_split": [float(np.mean(rs)), float(np.std(rs))], "tfidf_grouped_split": [float(np.mean(gs)), float(np.std(gs))],
                "length_only": [float(np.mean(ln)), float(np.std(ln))], "shuffled_label_control": [float(np.mean(sh)), float(np.std(sh))]})
    out["B_clause_segmented"] = res

    # length-matched variant: restrict both classes to the same word-length band
    lo, hi = 20, 60
    Bl = B[(B.text.str.split().str.len().between(lo, hi))]
    Bl = balanced_frame(Bl[Bl.y == 0].assign(domain=0), Bl[Bl.y == 1], n=len(Bl)) if min((Bl.y == 0).sum(), (Bl.y == 1).sum()) > 50 else Bl
    if len(Bl) > 100:
        trr, ter = train_test_split(Bl, test_size=0.3, random_state=0, stratify=Bl.y)
        out["B_length_matched_20_60_words"] = {"n": int(len(Bl)), "length_only_acc": acc_len(trr, ter), "tfidf_acc": acc_tfidf(trr, ter)}

    # D. leave-one-source-out over available sources
    srcs = {**{k: v.assign(y=0) for k, v in news_srcs.items()}, **{k: v.assign(y=1) for k, v in legal_srcs.items()}}
    loso = {}
    if len(srcs) >= 3:
        for held in srcs:
            te = srcs[held].sample(min(1500, len(srcs[held])), random_state=0)
            tr = pd.concat([v.sample(min(1500, len(v)), random_state=0) for k, v in srcs.items() if k != held])
            if tr.y.nunique() < 2:
                loso[held] = None
                continue
            loso[held] = acc_tfidf(tr, te)
    out["D_leave_one_source_out_acc"] = loso
    ensure(RESULTS_DIR)
    (RESULTS_DIR / "router_shortcut_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
