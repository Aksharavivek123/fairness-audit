"""Round 5: fixes for results that were weaker or less informative than they looked.

  router_v2      (CPU) : News-vs-Legal router trained on 10 sources instead of 4, all text lower-cased and cut to
                         8-60-word sentences so that neither case nor length separates the domains. Reported:
                         grouped random split, leave-one-SOURCE-out (the realistic number: a source never seen in
                         training), the same leave-one-out for the old 4-source setup under identical code, and the
                         hard cases of router_hard. Nothing is tuned on any test split.
  ocr_v2         (CPU) : OCR robustness on 500 BABE test sentences (was 60); an OCR failure is reported as a
                         failure routed to human review, not as label agreement.
  pipeline_more  (GPU) : the end-to-end pipeline on 300 MORE fresh WNC pairs (600 inputs), disjoint from data v2 and
                         from the first held-out slice, so the verifier's error rates rest on more accepted items.
"""
import json
import re

import numpy as np
import pandas as pd

from ..paths import V2_DIR, RESULTS_DIR, MODEL_ROOT, DATA_ROOT
from .stages import timed, _csv
from .stages_v3 import LEGAL_TOPIC, LEGALESE

SENT = re.compile(r"(?<=[.!?;])\s+")


def _units(texts, source, domain, n, seed=0, min_w=8, max_w=60):
    """Sentence-like units of 8-60 words from documents, lower-cased; group = document index."""
    rows = []
    for i, t in enumerate(texts):
        if not isinstance(t, str):
            continue
        for s in SENT.split(t.replace("\n", " ")):
            s = " ".join(s.split()).lower()
            if min_w <= len(s.split()) <= max_w:
                rows.append({"text": s, "source": source, "domain": domain, "group": f"{source}_{i}"})
    d = pd.DataFrame(rows).drop_duplicates("text")
    return d.sample(min(n, len(d)), random_state=seed) if len(d) else d


def _hf(name, config, split, field, limit, join=False):
    from datasets import load_dataset
    ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    out = []
    for ex in ds.select(range(min(limit, len(ds)))):
        v = ex[field]
        out.append(" ".join(v) if join else v)
    return out


def _sources(n):
    """10 sources, 5 per domain. Local ones come from data v2; the rest from Hugging Face (needs internet)."""
    r = _csv("router.csv")
    loaded, failed = [], {}
    local = sorted(r.source.unique())
    for src in sorted(r.source.unique()):
        g = r[r.source == src]
        dom = "legal" if int(g.y.iloc[0]) == 1 else "news"
        loaded.append(_units(g.text.tolist(), src, dom, n))
    hf = [("AG_News", "news", ("fancyzhx/ag_news", None, "test", "text", 7600, False)),
          ("CNN_DailyMail", "news", ("abisee/cnn_dailymail", "3.0.0", "validation", "article", 1500, False)),
          ("BBC_News", "news", ("SetFit/bbc-news", None, "train", "text", 1225, False)),
          ("LEDGAR", "legal", ("coastalcph/lex_glue", "ledgar", "test", "text", 10000, False)),
          ("EUR-Lex", "legal", ("coastalcph/lex_glue", "eurlex", "test", "text", 1500, False)),
          ("ECtHR", "legal", ("coastalcph/lex_glue", "ecthr_a", "test", "text", 1000, True))]
    for src, dom, args in hf:
        try:
            loaded.append(_units(_hf(*args), src, dom, n))
        except Exception as e:  # a source that cannot be downloaded is reported, not silently dropped
            failed[src] = repr(e)[:300]
    d = pd.concat([x for x in loaded if len(x)], ignore_index=True)
    d["y"] = (d.domain == "legal").astype(int)
    return d, failed, local


@timed("router_v2")
def stage_router_v2(cfg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from ..verify.components import Embedder
    C = cfg.get("router_v2", {})
    n, min_conf = C.get("n_per_source", 1500), C.get("min_conf", 0.7)
    d, failed, local = _sources(n)
    emb = Embedder(cfg["models"]["embedder"])
    E = np.asarray(emb.encode(d.text.tolist()))
    old4 = set(local)  # the 4 sources of the original router set (names as stored in router.csv)

    def fit_eval(tr, te):
        if d.y[tr].nunique() < 2:
            return {"n": int(te.sum()), "skipped": "training set would contain one domain only"}
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(d.text[tr])
        a = LogisticRegression(max_iter=2000).fit(tf.transform(d.text[tr]), d.y[tr]).predict(tf.transform(d.text[te]))
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(E[tr], d.y[tr])
        p = lr.predict_proba(E[te])[:, 1]
        y = d.y[te].values
        dec = np.maximum(p, 1 - p) >= min_conf
        pe = (p >= .5).astype(int)
        return {"n": int(te.sum()), "tfidf_accuracy": float((a == y).mean()), "embedding_accuracy": float((pe == y).mean()),
                "embedding_unsure_rate": float((~dec).mean()),
                "embedding_accuracy_on_decided": float((pe[dec] == y[dec]).mean()) if dec.any() else None,
                "embedding_confidently_wrong_rate": float((dec & (pe != y)).mean())}

    res = {"old_4_sources": local, "sources": d.groupby(["domain", "source"]).size().unstack(0).fillna(0).astype(int).to_dict(), "failed_sources": failed,
           "preprocessing": "lower-cased; split into sentences of 8-60 words; up to %d units per source" % n,
           "unsure_threshold": min_conf}
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    tr_i, te_i = next(gss.split(d, d.y, d.group))
    tr = np.zeros(len(d), bool); tr[tr_i] = True
    res["grouped_random_split_10_sources"] = fit_eval(tr, ~tr)
    loso = {}
    for src in sorted(d.source.unique()):
        te = (d.source == src).values
        loso[src] = fit_eval(~te, te)
    res["leave_one_source_out_10_sources"] = loso
    for k in ("tfidf_accuracy", "embedding_accuracy"):
        res[f"loso_mean_{k}"] = float(np.mean([v[k] for v in loso.values() if k in v]))
    # identical code, old 4-source setup, for a like-for-like comparison
    old = {}
    in4 = d.source.isin(old4).values
    for src in sorted(old4 & set(d.source)):
        te = (d.source == src).values
        old[src] = fit_eval(in4 & ~te, te)
    res["leave_one_source_out_old_4_sources"] = old
    for k in ("tfidf_accuracy", "embedding_accuracy"):
        res[f"loso_old4_mean_{k}"] = float(np.mean([v[k] for v in old.values() if k in v])) if old else None
    # hard cases: rules of router_hard, applied to held-out-source style data drawn from all 10 sources' units
    low = d.text
    news_legal = (d.domain == "news") & low.apply(lambda s: any(k in s for k in LEGAL_TOPIC))
    plain_legal = (d.domain == "legal") & ~low.apply(lambda s: any(k in s for k in LEGALESE)) & (d.text.str.split().str.len() <= 40)
    res["hard_cases_leave_one_source_out"] = {}
    for name, mask in [("news_about_legal_topics", news_legal.values), ("plain_language_legal", plain_legal.values)]:
        # each hard item is scored by a router that never saw its source
        hits_t, hits_e, uns, n_items = 0, 0, 0, 0
        for src in sorted(d.source.unique()):
            te = mask & (d.source == src).values
            if not te.any():
                continue
            r = fit_eval(~(d.source == src).values, te)
            if "skipped" in r:
                continue
            hits_t += r["tfidf_accuracy"] * r["n"]; hits_e += r["embedding_accuracy"] * r["n"]; uns += r["embedding_unsure_rate"] * r["n"]; n_items += r["n"]
        res["hard_cases_leave_one_source_out"][name] = {"n": int(n_items), "tfidf_accuracy": hits_t / max(1, n_items),
                                                        "embedding_accuracy": hits_e / max(1, n_items), "embedding_unsure_rate": uns / max(1, n_items)}
    d.to_csv(V2_DIR / "router_v2.csv", index=False)
    return res


@timed("ocr_v2")
def stage_ocr_v2(cfg):
    from ..ocr.robustness import run_v2
    return run_v2(cfg, V2_DIR, MODEL_ROOT, n=cfg.get("ocr_v2", {}).get("n", 500))


@timed("pipeline_more")
def stage_pipeline_more(cfg):
    """300 more fresh WNC pairs through the same pipeline variants as final_heldout (no design change)."""
    from ..data.wnc import load_wnc
    from ..agents.factory import load_all, build_components
    from ..agents.orchestrator import Orchestrator, Policy
    from ..verify.panel import Thresholds
    n = cfg.get("pipeline_more", {}).get("n_pairs", 300)
    used = _csv("news_wnc_pairs.csv")
    h1 = _csv("news_wnc_heldout.csv")
    h1_txt = set(h1.biased_text) | set(h1.neutral_text)
    try:
        full = load_wnc(DATA_ROOT, n=None, name=cfg["data"]["wnc_file"])
        rev = set(used.revision_id.astype(str)) | set(h1.revision_id.astype(str))
        txt = set(used.biased_text) | set(used.neutral_text) | h1_txt
        pool = full[~full.revision_id.astype(str).isin(rev) & ~full.biased_text.isin(txt) & ~full.neutral_text.isin(txt)]
        source = "biased.word.train pairs absent from data v2 and from held-out slice 1"
    except FileNotFoundError:
        # Stanford's download server unreachable: use data-v2 WNC TEST-split pairs that no rewriting, DPO or pipeline
        # stage ever read (the 500 development pairs are excluded; thresholds were set on validation).
        from .stages import _wnc_split
        dev = _wnc_split("test", cfg["revise"]["test_n"])
        t = used[used.split == "test"]
        pool = t[~t.pair_id.isin(set(dev.pair_id)) & ~t.biased_text.isin(h1_txt) & ~t.neutral_text.isin(h1_txt)]
        source = "data-v2 WNC test-split pairs never used by any rewriting/DPO/pipeline stage (raw WNC download unavailable)"
    hp = pool.sample(min(n, len(pool)), random_state=2027).reset_index(drop=True)
    n = len(hp)
    hp.assign(rationale_words=hp.rationale_words.map(json.dumps)).to_csv(V2_DIR / "news_wnc_heldout2.csv", index=False)
    thr = RESULTS_DIR / "verifier_thresholds.json"
    cal = {k: Thresholds.from_dict(v) for k, v in json.loads(thr.read_text()).items()} if thr.exists() else None
    A = load_all(cfg, V2_DIR, MODEL_ROOT, adapter=MODEL_ROOT / "lora_sft")
    texts = hp.biased_text.tolist() + hp.neutral_text.tolist()
    variants = {"final(default thresholds, occlusion spans)": {"span_method": "occlusion"},
                "no_verifier(accept_first), occlusion spans": {"accept_all": True, "span_method": "occlusion"}}
    if cal:
        variants["calibrated thresholds, occlusion spans"] = {"thresholds": cal, "span_method": "occlusion"}
    ev_default = build_components(cfg, A, V2_DIR)[0].verifiers
    rows = []
    for name, kw in variants.items():
        comp, sf, vf = build_components(cfg, A, V2_DIR, **kw)
        for i, t in enumerate(texts):
            r = Orchestrator(comp, Policy()).audit_segment(i, t)
            if i % 50 == 0:
                print(f"[pipeline_more] {name}: {i}/{len(texts)}", flush=True)
            acc = r.status == "revised_verified" or (name.startswith("no_verifier") and bool(r.revision))
            row = {"variant": name, "item": i, "is_biased_input": i < len(hp), "domain": r.domain, "status": r.status,
                   "flagged": bool(r.detection and r.detection.score >= 0.4), "attempts": r.attempts, "accepted": acc}
            if acc and r.domain == "news":
                p0, p1 = float(vf["news"]([r.text])[0]), float(vf["news"]([r.revision])[0])
                q1 = float(sf["news"]([r.revision])[0])
                v = ev_default["news"].verify(r.text, r.revision)
                row.update(verifier_drop=p0 - p1, reward_rev=q1, default_panel_pass=v.passed,
                           contradiction=v.scores.get("contradiction"), similarity=v.scores.get("similarity"))
            rows.append(row)
    p = pd.DataFrame(rows)
    p.to_csv(RESULTS_DIR / "pipeline_more_items.csv", index=False)
    res = {"n_pairs": n, "seed": 2027, "source": source, "pool_size": int(len(pool)), "variants": {}}
    for name, g in p.groupby("variant"):
        a = g[g.accepted & (g.domain == "news")]
        bad = (a.reward_rev >= .5) | (a.contradiction > .5)
        res["variants"][name] = {"n_inputs": len(g), "auto_accepted": int(g.accepted.sum()),
                                 "accepted_neutral_inputs": int((g.accepted & ~g.is_biased_input).sum()),
                                 "bad_among_accepted": float(bad.mean()) if len(a) else None, "n_accepted_news": int(len(a))}
    return res


STAGES_V5 = {"router_v2": stage_router_v2, "ocr_v2": stage_ocr_v2, "pipeline_more": stage_pipeline_more}
