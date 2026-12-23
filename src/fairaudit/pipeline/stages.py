"""Experiment stages. Each stage reads data v2, writes RESULTS_DIR/<stage>.json and is skipped on re-run
unless force=True, so a Kaggle session can be resumed. Compute is logged to results/compute_log.csv."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ..paths import DATA_ROOT, V2_DIR, RESULTS_DIR, MODEL_ROOT, FIGURES_DIR, ensure
from ..data.claudette import CATEGORIES


def load_cfg(path):
    return yaml.safe_load(os.path.expandvars(Path(path).read_text()))


def _save(name, obj):
    ensure(RESULTS_DIR)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def _done(name):
    return (RESULTS_DIR / f"{name}.json").exists()


def timed(name):
    def deco(fn):
        def wrap(cfg, force=False, **kw):
            if _done(name) and not force:
                print(f"[skip] {name} (results exist)")
                return json.loads((RESULTS_DIR / f"{name}.json").read_text())
            t = time.time()
            print(f"[run] {name}")
            res = fn(cfg, **kw)
            mins = (time.time() - t) / 60
            ensure(RESULTS_DIR)
            with open(RESULTS_DIR / "compute_log.csv", "a") as f:
                f.write(f"{name},{mins:.2f},{'gpu' if torch.cuda.is_available() else 'cpu'}\n")
            if isinstance(res, dict):
                res["_minutes"] = mins
                _save(name, res)
            return res
        wrap.__name__ = fn.__name__
        return wrap
    return deco


def _csv(name, **kw):
    return pd.read_csv(V2_DIR / name, **kw)


def _agg(vals):
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "runs": [float(v) for v in vals]}


# ---------------------------------------------------------------- data
@timed("data")
def stage_data(cfg):
    from ..data.build_v2 import build
    d = cfg["data"]
    return build(wnc_n=d["wnc_n"], router_per_source=d["router_per_source"], wnc_file=d["wnc_file"])


# ---------------------------------------------------------------- audit
@timed("router_audit")
def stage_audit(cfg):
    from ..audit import shortcut
    extra_n, extra_l = {}, {}
    if (V2_DIR / "news_wnc_pairs.csv").exists():
        w = _csv("news_wnc_pairs.csv")
        extra_n["WNC"] = w.assign(text=w.biased_text)[["text", "group_id", "source"]]
    if (V2_DIR / "legal_claudette.csv").exists():
        extra_l["CLAUDETTE"] = _csv("legal_claudette.csv")[["text", "group_id", "source"]]
    out = shortcut.main(extra_news=extra_n, extra_legal=extra_l)
    return out


# ---------------------------------------------------------------- baselines
@timed("baselines")
def stage_baselines(cfg):
    from ..baselines import news_detection, legal_detection
    res = {}
    news_detection.main()
    res["news"] = json.loads((RESULTS_DIR / "news_detection_baselines.json").read_text())["summary"]
    if (V2_DIR / "legal_claudette.csv").exists():
        res["legal"] = legal_detection.run(V2_DIR)
    try:  # zero-shot LLM baseline
        from ..revise.llm import load_lm
        from ..baselines.zeroshot import zeroshot_scores
        from ..eval.metrics import binary_metrics
        lm, tok = load_lm(cfg["models"]["lm"], load_4bit=cfg["revise"].get("load_4bit", False))
        b = _csv("news_babe.csv")
        te = b[b.split == "test"]
        s = zeroshot_scores(lm, tok, te.text.tolist(), "news")
        res["zero_shot_llm_news"] = binary_metrics(te.label.values, (s >= np.median(s)).astype(int), s)
        res["zero_shot_llm_news"]["note"] = "threshold = median score (no tuning labels used)"
        if (V2_DIR / "legal_claudette.csv").exists():
            c = _csv("legal_claudette.csv")
            ct = c[c.split == "test"].head(500)
            s2 = zeroshot_scores(lm, tok, ct.text.tolist(), "legal")
            y = (ct[[f"y_{j}" for j in range(8)]].sum(1) > 0).astype(int).values
            res["zero_shot_llm_legal_unfair_vs_fair"] = binary_metrics(y, (s2 >= np.median(s2)).astype(int), s2)
        del lm
        torch.cuda.empty_cache()
    except Exception as e:
        res["zero_shot_llm_error"] = str(e)
    return res


# ---------------------------------------------------------------- detectors
def _train_news(cfg, name, model_name, seeds, df_tr_src, epochs=None, tag=None):
    from ..detect.train_encoder import train_encoder
    d = cfg["detect"]
    runs = []
    for s in seeds:
        out = MODEL_ROOT / name / f"seed{s if tag is None else tag}"
        if (out / "metrics.json").exists():
            runs.append(json.loads((out / "metrics.json").read_text()))
            continue
        tr, va, te = (df_tr_src[df_tr_src.split == k] for k in ("train", "val", "test"))
        runs.append(train_encoder(tr, va, te, model_name, out, "binary", "label", 2, seed=s, epochs=epochs or d["epochs"], lr=d["lr"], bs=d["bs"], max_len=d["max_len"]))
    return runs


def _eval_dir(model_dir, df, task, max_len):
    from ..detect.train_encoder import Detector
    from ..eval.metrics import binary_metrics
    p = Detector(model_dir, max_len=max_len).proba(df.text.tolist())
    return binary_metrics(df.label.values, (p >= .5).astype(int), p)


@timed("detectors")
def stage_detectors(cfg):
    from ..detect.train_encoder import train_encoder
    d, M = cfg["detect"], cfg["models"]
    res = {}
    babe = _csv("news_babe.csv")
    runs = _train_news(cfg, "news_reward", M["news_reward_detector"], d["seeds"], babe)
    res["news_babe_reward_detector"] = {m: _agg([r[m] for r in runs]) for m in ("accuracy", "macro_f1", "mcc", "auroc", "ece")}
    res["news_babe_reward_detector"]["ece_uncalibrated"] = _agg([r["ece_uncalibrated"] for r in runs])
    v = _train_news(cfg, "news_verifier", M["news_verifier_detector"], [1], babe, tag=0)
    res["news_babe_verifier_detector"] = {m: _agg([r[m] for r in v]) for m in ("accuracy", "macro_f1", "auroc")}
    # cross-dataset: BABE -> WNC and WNC -> BABE
    if (V2_DIR / "news_wnc_det.csv").exists():
        w = _csv("news_wnc_det.csv")
        w = pd.concat([w[w.split == "train"].sample(min(d["wnc_train_n"], (w.split == "train").sum()), random_state=0), w[w.split != "train"]])
        res["cross_babe_to_wnc"] = _eval_dir(MODEL_ROOT / "news_reward" / "seed0" / "best", w[w.split == "test"], "binary", d["max_len"])
        wr = _train_news(cfg, "news_on_wnc", M["news_reward_detector"], [0], w)
        res["wnc_in_domain"] = {m: wr[0][m] for m in ("accuracy", "macro_f1", "auroc")}
        res["cross_wnc_to_babe"] = _eval_dir(MODEL_ROOT / "news_on_wnc" / "seed0" / "best", babe[babe.split == "test"], "binary", d["max_len"])
    # legal: CLAUDETTE multilabel
    if (V2_DIR / "legal_claudette.csv").exists():
        c = _csv("legal_claudette.csv")
        c["y"] = list(c[[f"y_{j}" for j in range(8)]].values)
        lr = []
        for s in d["seeds"]:
            out = MODEL_ROOT / "legal_reward" / f"seed{s}"
            if (out / "metrics.json").exists():
                lr.append(json.loads((out / "metrics.json").read_text())); continue
            lr.append(train_encoder(c[c.split == "train"], c[c.split == "val"], c[c.split == "test"], M["legal_reward_detector"], out, "multilabel", "y", 8,
                                    seed=s, epochs=d["legal_epochs"], lr=d["lr"], bs=d["bs"], max_len=d["max_len"], label_names=CATEGORIES))
        res["legal_claudette_reward_detector"] = {m: _agg([r[m] for r in lr]) for m in ("micro_f1", "macro_f1")}
        res["legal_claudette_reward_detector"]["per_label_f1_seed0"] = lr[0]["per_label_f1"]
        out = MODEL_ROOT / "legal_verifier" / "seed0"
        if not (out / "metrics.json").exists():
            train_encoder(c[c.split == "train"], c[c.split == "val"], c[c.split == "test"], M["legal_verifier_detector"], out, "multilabel", "y", 8,
                          seed=1, epochs=d["legal_epochs"], lr=d["lr"], bs=d["bs"], max_len=d["max_len"], label_names=CATEGORIES)
        res["legal_claudette_verifier_detector"] = {k: json.loads((out / "metrics.json").read_text())[k] for k in ("micro_f1", "macro_f1")}
    return res


# ---------------------------------------------------------------- detectors under grouped / outlet-held-out splits
@timed("detectors_grouped")
def stage_detectors_grouped(cfg):
    """Fine-tuned RoBERTa vs TF-IDF LR (and zero-shot LLM) on BABE under the three regimes of
    baselines/news_detection.py (random split, grouped by article, leave one outlet out), on identical test
    sets. Writes per-item predictions, cluster-bootstrap CIs (resampling articles) and paired bootstrap tests."""
    import shutil
    from sklearn.model_selection import train_test_split, GroupShuffleSplit
    from ..baselines.news_detection import regime_splits, models as tfidf_models
    from ..detect.train_encoder import train_encoder
    from ..eval.metrics import binary_metrics, bootstrap_stat_ci, paired_bootstrap_stat, macro_f1_stat
    d, M, G = cfg["detect"], cfg["models"], cfg.get("grouped", {})
    seeds, nb = G.get("seeds", d["seeds"]), G.get("n_boot", 1000)
    try:  # same loader as the TF-IDF baselines => identical row order => identical splits
        from ..data.babe import load_babe
        df = load_babe(DATA_ROOT)
    except FileNotFoundError:
        df = _csv("news_babe.csv")
    zs = None
    if G.get("zero_shot", True):
        try:
            from ..revise.llm import load_lm
            from ..baselines.zeroshot import zeroshot_scores
            lm, tok = load_lm(M["lm"], load_4bit=cfg["revise"].get("load_4bit", False))
            zs = pd.Series(np.asarray(zeroshot_scores(lm, tok, df.text.tolist(), "news"), dtype=float), index=df.id.values)
            del lm
            torch.cuda.empty_cache()
        except Exception as e:
            print("zero-shot skipped:", e)
    rows, folds = [], {}
    for regime, fold, non_test, te in regime_splits(df, seeds, G.get("min_outlet_rows", 50)):
        seed = int(fold[4:]) if fold.startswith("seed") else 0
        # validation (early stopping + temperature) is carved from non-test rows in the regime's own way
        if regime == "grouped_by_article":
            tr, va = non_test[non_test.split == "train"], non_test[non_test.split == "val"]
        elif regime == "random_split":
            tr, va = train_test_split(non_test, test_size=0.15, random_state=seed, stratify=non_test.label)
        else:
            i_tr, i_va = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(non_test, groups=non_test.group_id))
            tr, va = non_test.iloc[i_tr], non_test.iloc[i_va]
        out = MODEL_ROOT / "grouped" / regime / fold.replace(" ", "_")
        if not (out / "metrics.json").exists():
            train_encoder(tr, va, te, M["news_reward_detector"], out, "binary", "label", 2, seed=seed, epochs=d["epochs"], lr=d["lr"], bs=d["bs"], max_len=d["max_len"])
            if not G.get("keep_models", False):
                shutil.rmtree(out / "best", ignore_errors=True)  # disk: ~0.5 GB per fold
        pr = pd.read_pickle(out / "test_preds.pkl").set_index("id").loc[te.id.values, "prob"].astype(float).values
        tf = tfidf_models()["tfidf_lr"].fit(non_test.text, non_test.label)  # no tuning: sees all non-test rows
        tp = tf.predict_proba(te.text)[:, 1]
        y, g = te.label.values, te.group_id.values
        preds = {"roberta": (pr >= .5).astype(int), "tfidf_lr": (tp >= .5).astype(int)}
        scores = {"roberta": pr, "tfidf_lr": tp}
        if zs is not None:
            z = zs.loc[te.id.values].values
            preds["zero_shot_llm"], scores["zero_shot_llm"] = (z >= np.median(z)).astype(int), z  # as in group 1: median threshold
        f = {"n_test": len(te), "n_train": len(tr), "n_val": len(va), "n_test_groups": int(pd.Series(g).nunique())}
        for k in preds:
            f[k] = binary_metrics(y, preds[k], scores[k])
            f[k]["macro_f1_ci"] = bootstrap_stat_ci(macro_f1_stat(y, preds[k]), len(y), nb, seed, groups=g)
        for k in [x for x in preds if x != "roberta"]:
            f[f"roberta_vs_{k}"] = paired_bootstrap_stat(macro_f1_stat(y, preds["roberta"]), macro_f1_stat(y, preds[k]), len(y), 2 * nb, seed, groups=g)
        folds.setdefault(regime, {})[fold] = f
        rows.append(pd.DataFrame({"regime": regime, "fold": fold, "id": te.id.values, "group_id": g, "outlet": te.outlet.values, "label": y,
                                  **{f"{k}_score": scores[k] for k in scores}, **{f"{k}_pred": preds[k] for k in preds}}))
        print(regime, fold, {k: round(f[k]["macro_f1"], 3) for k in preds})
    items = pd.concat(rows, ignore_index=True)
    ensure(RESULTS_DIR)
    items.to_csv(RESULTS_DIR / "detectors_grouped_preds.csv", index=False)
    systems = [c[:-5] for c in items.columns if c.endswith("_pred")]
    summary = {}
    for regime, fs in folds.items():
        summary[regime] = {"n_folds": len(fs)}
        for k in systems:
            v = [x[k]["macro_f1"] for x in fs.values()]
            summary[regime][k] = {"macro_f1_mean": float(np.mean(v)), "macro_f1_std": float(np.std(v)),
                                  "auroc_mean": float(np.mean([x[k].get("auroc", np.nan) for x in fs.values()]))}
        for k in [x for x in systems if x != "roberta"]:
            ps = [x[f"roberta_vs_{k}"] for x in fs.values()]
            summary[regime][f"roberta_vs_{k}"] = {"mean_diff": float(np.mean([p["diff"] for p in ps])),
                                                  "folds_roberta_better_p_below_0.05": int(sum(p["p_not_better"] < .05 for p in ps))}
    # leave-one-outlet-out pooled over outlets (every item of an eligible outlet is tested exactly once)
    lo = items[items.regime == "leave_one_outlet_out"]
    if len(lo):
        y, g = lo.label.values, lo.group_id.values
        pooled = {"n": len(lo)}
        for k in systems:
            pooled[k] = bootstrap_stat_ci(macro_f1_stat(y, lo[f"{k}_pred"].values), len(lo), nb, 0, groups=g)
        for k in [x for x in systems if x != "roberta"]:
            pooled[f"roberta_vs_{k}"] = paired_bootstrap_stat(macro_f1_stat(y, lo["roberta_pred"].values), macro_f1_stat(y, lo[f"{k}_pred"].values), len(lo), 2 * nb, 0, groups=g)
        summary["leave_one_outlet_out"]["pooled_macro_f1"] = pooled
    return {"model": M["news_reward_detector"], "seeds": seeds, "n_boot": nb,
            "notes": ["Splits come from baselines.news_detection.regime_splits (same as the group-1 TF-IDF baselines).",
                      "RoBERTa: early stopping + temperature on a validation part of the non-test rows; TF-IDF LR is fit on all non-test rows.",
                      "CIs resample articles (group_id); paired bootstrap p_not_better = share of resamples with RoBERTa - other <= 0 (macro-F1).",
                      "Zero-shot LLM threshold = median score within each test set (no labels), as in group 1."],
            "summary": summary, "folds": folds}


# ---------------------------------------------------------------- per-item re-scoring of saved revision outputs
def _rescore_outputs(cfg, outputs_csv, items_csv, reference_json=None):
    """Score saved rewrites (orig, gold, spans_*, one column per system) item by item with the same
    detectors and verifiers, so bootstrap CIs can be computed (scripts/revision_cis.py). Nothing is regenerated."""
    from ..revise.evaluate import evaluate_revisions, item_frame
    from ..agents.factory import score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    M = cfg["models"]
    o = pd.read_csv(RESULTS_DIR / outputs_csv, keep_default_na=False)
    systems = [c for c in o.columns if c not in ("orig", "gold") and not c.startswith("spans")]
    nd, nv = (Detector(MODEL_ROOT / f"news_{k}" / "seed0" / "best") for k in ("reward", "verifier"))
    rd, vd = score_fn(nd, "binary"), score_fn(nv, "binary")
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    origs, golds = o.orig.tolist(), o.gold.tolist()
    items = {k: {} for k in systems + ["gold_reference"]}
    res = {"n_test": len(o), "source": outputs_csv, "systems": {}}
    for k in systems:
        res["systems"][k] = evaluate_revisions(origs, o[k].tolist(), golds, rd, vd, emb, nli, flu, domain="news", items=items[k])
    res["gold_reference"] = evaluate_revisions(origs, golds, golds, rd, vd, emb, nli, flu, domain="news", items=items["gold_reference"])
    item_frame(items).to_csv(RESULTS_DIR / items_csv, index=False)
    if reference_json and (RESULTS_DIR / reference_json).exists():  # consistency with the aggregates of the run that made the rewrites
        old = json.loads((RESULTS_DIR / reference_json).read_text())
        both = [(old["systems"][k], v) for k, v in res["systems"].items() if k in old["systems"]] + ([(old["gold_reference"], res["gold_reference"])] if "gold_reference" in old else [])
        res[f"max_abs_diff_vs_{reference_json}"] = {m: float(max((abs(a[m] - b[m]) for a, b in both if m in a and m in b), default=float("nan"))) for m in res["gold_reference"] if m != "n"}
    return res


@timed("revision_rescore")
def stage_revision_rescore(cfg):
    """Per-item scores for the group-3 rewrites (results/revision_outputs.csv)."""
    return _rescore_outputs(cfg, "revision_outputs.csv", "revision_item_scores.csv", "revision.json")


@timed("revision_rescore_occlusion")
def stage_revision_rescore_occlusion(cfg):
    """Per-item scores for the occlusion-span rewrites (results/revision_occlusion_outputs.csv, group 8)."""
    return _rescore_outputs(cfg, "revision_occlusion_outputs.csv", "revision_occlusion_item_scores.csv", "revision_occlusion.json")


# ---------------------------------------------------------------- explain
@timed("explanation")
def stage_explain(cfg):
    from ..detect.train_encoder import Detector
    from ..explain.attribution import evaluate_methods
    n = cfg["explain"]["n"]
    det = Detector(MODEL_ROOT / "news_reward" / "seed0" / "best")
    prob = lambda xs: det.proba(list(xs))
    res = {}
    babe = _csv("news_babe.csv")
    te = babe[(babe.split == "test") & (babe.label == 1)].copy()
    te["gold"] = te.biased_words.map(json.loads)
    res["BABE_test_gold=annotated_biased_words"] = evaluate_methods(det.model, det.tok, prob, te, "text", "gold", n=n)
    if (V2_DIR / "news_wnc_pairs.csv").exists():
        w = _csv("news_wnc_pairs.csv")
        w = w[w.split == "test"].copy()
        w["gold"] = w.rationale_words.map(json.loads)
        res["WNC_test_gold=edited_words"] = evaluate_methods(det.model, det.tok, prob, w, "biased_text", "gold", n=n)
    return res


# ---------------------------------------------------------------- revision (SFT, T5, baselines)
def _wnc_split(split, n, seed=0):
    w = _csv("news_wnc_pairs.csv")
    w = w[w.split == split]
    w = w.sample(min(n, len(w)), random_state=seed).copy()
    w["gold"] = w.rationale_words.map(json.loads)
    return w


@timed("revision")
def stage_revision(cfg):
    from ..revise.llm import load_lm, make_prompt, sft, generate
    from ..revise.t5 import train_t5, t5_input, t5_generate
    from ..revise.baselines import delete_flagged, lexicon_replace
    from ..revise.evaluate import evaluate_revisions, item_frame
    from ..agents.factory import explain_spans, score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    import random
    M, R = cfg["models"], cfg["revise"]
    random.seed(0)
    nd = Detector(MODEL_ROOT / "news_reward" / "seed0" / "best")
    nv = Detector(MODEL_ROOT / "news_verifier" / "seed0" / "best")
    rd, vd = score_fn(nd, "binary"), score_fn(nv, "binary")
    tr = _wnc_split("train", R["sft_n"])
    te = _wnc_split("test", R["test_n"])
    # predicted spans (what the runtime pipeline would pass), plus random spans for the causal test
    te["spans_pred"] = [explain_spans(nd.model, nd.tok, t, R["span_k"]) for t in te.biased_text]
    rng = random.Random(1)
    te["spans_rand"] = [rng.sample([x for x in t.split() if x.isalpha()] or t.split(), min(R["span_k"], len(t.split()))) for t in te.biased_text]
    # ---- LoRA SFT (spans: gold with p=.7 else none, so it works with and without spans)
    adir = MODEL_ROOT / "lora_sft"
    lm, tok = load_lm(M["lm"], lora={"r": R["lora_r"], "alpha": 2 * R["lora_r"], "targets": R.get("lora_targets", "all-linear")}, load_4bit=R.get("load_4bit", False))
    if not (adir / "adapter_config.json").exists():
        ex = [(make_prompt(r.biased_text, r.gold[:3] if random.random() < .7 else None, "news"), r.neutral_text) for r in tr.itertuples()]
        sft(lm, tok, ex, adir, epochs=R["sft_epochs"], bs=R["sft_bs"], grad_accum=R.get("sft_grad_accum", 2))
    outs = {}
    outs["delete_pred_spans"] = [delete_flagged(t, s) for t, s in zip(te.biased_text, te.spans_pred)]
    outs["lexicon"] = [lexicon_replace(t) for t in te.biased_text]
    # prompted base LM (adapter disabled)
    with lm.disable_adapter():
        outs["llm_prompted_spans"] = [o[0] for o in generate(lm, tok, [make_prompt(t, s, "news") for t, s in zip(te.biased_text, te.spans_pred)])]
        outs["llm_prompted_nospans"] = [o[0] for o in generate(lm, tok, [make_prompt(t, None, "news") for t in te.biased_text])]
    outs["lora_sft_spans"] = [o[0] for o in generate(lm, tok, [make_prompt(t, s, "news") for t, s in zip(te.biased_text, te.spans_pred)])]
    outs["lora_sft_nospans"] = [o[0] for o in generate(lm, tok, [make_prompt(t, None, "news") for t in te.biased_text])]
    outs["lora_sft_randspans"] = [o[0] for o in generate(lm, tok, [make_prompt(t, s, "news") for t, s in zip(te.biased_text, te.spans_rand)])]
    del lm; torch.cuda.empty_cache()
    # ---- T5
    t5dir = MODEL_ROOT / "t5"
    tr5 = tr.head(R["t5_n"])
    if (t5dir / "config.json").exists():
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        t5m, t5t = AutoModelForSeq2SeqLM.from_pretrained(t5dir).to("cuda" if torch.cuda.is_available() else "cpu"), AutoTokenizer.from_pretrained(t5dir)
    else:
        t5m, t5t = train_t5(M["seq2seq"], [(t5_input(r.biased_text, r.gold[:3]), r.neutral_text) for r in tr5.itertuples()], t5dir, epochs=R["t5_epochs"])
    outs["flan_t5_spans"] = t5_generate(t5m, t5t, [t5_input(t, s) for t, s in zip(te.biased_text, te.spans_pred)])
    del t5m; torch.cuda.empty_cache()
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    res = {"n_test": len(te), "systems": {}}
    items = {k: {} for k in list(outs) + ["gold_reference"]}
    for k, v in outs.items():
        res["systems"][k] = evaluate_revisions(te.biased_text.tolist(), v, te.neutral_text.tolist(), rd, vd, emb, nli, flu, domain="news", items=items[k])
    res["gold_reference"] = evaluate_revisions(te.biased_text.tolist(), te.neutral_text.tolist(), te.neutral_text.tolist(), rd, vd, emb, nli, flu, domain="news", items=items["gold_reference"])
    item_frame(items).to_csv(RESULTS_DIR / "revision_item_scores.csv", index=False)
    pd.DataFrame({"orig": te.biased_text.values, "gold": te.neutral_text.values, "spans_pred": te.spans_pred.map(json.dumps).values, **outs}).to_csv(RESULTS_DIR / "revision_outputs.csv", index=False)
    return res


# ---------------------------------------------------------------- DPO
@timed("dpo")
def stage_dpo(cfg):
    from ..revise.llm import load_lm, make_prompt, dpo, generate, build_preference_pairs
    from ..revise.evaluate import evaluate_revisions, item_frame
    from ..agents.factory import explain_spans, score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    from ..verify.reward import reward
    M, R, D = cfg["models"], cfg["revise"], cfg["dpo"]
    nd, nv = (Detector(MODEL_ROOT / f"news_{k}" / "seed0" / "best") for k in ("reward", "verifier"))
    rd, vd = score_fn(nd, "binary"), score_fn(nv, "binary")
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    adir, ddir = MODEL_ROOT / "lora_sft", MODEL_ROOT / "lora_dpo"
    lm, tok = load_lm(M["lm"], adapter_dir=adir, trainable=True, load_4bit=R.get("load_4bit", False))
    tr = _wnc_split("train", R["sft_n"] + D["n_items"]).tail(D["n_items"])
    te = _wnc_split("test", R["test_n"])
    te["spans"] = [explain_spans(nd.model, nd.tok, t, R["span_k"]) for t in te.biased_text]
    base = [o[0] for o in generate(lm, tok, [make_prompt(t, s) for t, s in zip(te.biased_text, te.spans)])]
    rf = lambda o, c, d: reward(o, c, lambda x: float(rd([x])[0]), d, nli, flu)
    items = [{"prompt": make_prompt(r.biased_text, r.gold[:3]), "orig": r.biased_text, "domain": "news"} for r in tr.itertuples()]
    triples, gaps = build_preference_pairs(lm, tok, items, rf, n_samples=D["n_samples"], min_gap=D["min_gap"])
    log = {"n_pairs": len(triples), "mean_reward_gap": float(np.mean(gaps)) if gaps else 0.0}
    if triples:
        dpo(lm, tok, triples, ddir, beta=D["beta"], epochs=D["epochs"], lr=D["lr"], bs=D.get("bs", 4), grad_accum=D.get("grad_accum", 4))
    after = [o[0] for o in generate(lm, tok, [make_prompt(t, s) for t, s in zip(te.biased_text, te.spans)])]
    items = {"sft": {}, "sft_then_dpo": {}}
    ev = lambda outs, k: evaluate_revisions(te.biased_text.tolist(), outs, te.neutral_text.tolist(), rd, vd, emb, nli, flu, domain="news", items=items[k])
    res = {"pairs": log, "sft": ev(base, "sft"), "sft_then_dpo": ev(after, "sft_then_dpo")}
    pd.DataFrame({"orig": te.biased_text.values, "gold": te.neutral_text.values, "spans": te.spans.map(json.dumps).values, "sft": base, "sft_then_dpo": after}).to_csv(RESULTS_DIR / "dpo_outputs.csv", index=False)
    item_frame(items).to_csv(RESULTS_DIR / "dpo_item_scores.csv", index=False)
    a, b = res["sft"], res["sft_then_dpo"]
    # reward-hacking check: gain on the optimised (reward) detector vs the held-out verifier detector
    res["reward_hacking_check"] = {
        "reward_detector_gain": b["bias_drop_reward_detector"] - a["bias_drop_reward_detector"],
        "heldout_verifier_gain": b["bias_drop_verifier_detector"] - a["bias_drop_verifier_detector"],
        "interpretation": "A large reward-detector gain with a small held-out gain indicates reward hacking."}
    return res


# ---------------------------------------------------------------- legal revision
@timed("legal_revision")
def stage_legal(cfg):
    from ..revise.llm import load_lm, make_prompt, generate
    from ..revise.evaluate import evaluate_revisions, item_frame
    from ..agents.factory import explain_spans, score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    from ..verify.panel import VerifierPanel
    M, R = cfg["models"], cfg["revise"]
    if not (V2_DIR / "legal_claudette.csv").exists():
        return {"skipped": "CLAUDETTE unavailable"}
    c = _csv("legal_claudette.csv")
    te = c[(c.split == "test") & (c[[f"y_{j}" for j in range(8)]].sum(1) > 0)].head(cfg["legal"]["n"]).copy()
    ld, lv = Detector(MODEL_ROOT / "legal_reward" / "seed0" / "best"), Detector(MODEL_ROOT / "legal_verifier" / "seed0" / "best")
    rd, vd = score_fn(ld, "multilabel"), score_fn(lv, "multilabel")
    te["spans"] = [explain_spans(ld.model, ld.tok, t, 3) for t in te.text]
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    panel = VerifierPanel("legal", lambda t: float(vd([t])[0]), nli, emb, flu)
    res = {"n": len(te), "note": "No gold fair rewrites exist for legal clauses; evaluation uses verifiers. Use results/legal_rating_sheet.csv for human rating."}
    outs = {}
    lm, tok = load_lm(M["lm"], adapter_dir=(MODEL_ROOT / "lora_dpo") if (MODEL_ROOT / "lora_dpo" / "adapter_config.json").exists() else ((MODEL_ROOT / "lora_sft") if (MODEL_ROOT / "lora_sft" / "adapter_config.json").exists() else None), load_4bit=R.get("load_4bit", False))
    outs["news_adapter_legal_prompt"] = [o[0] for o in generate(lm, tok, [make_prompt(t, s, "legal") for t, s in zip(te.text, te.spans)])]
    try:
        with lm.disable_adapter():
            outs["base_llm_legal_prompt"] = [o[0] for o in generate(lm, tok, [make_prompt(t, s, "legal") for t, s in zip(te.text, te.spans)])]
    except Exception:
        pass
    items = {k: {} for k in outs}
    for k, v in outs.items():
        res[k] = evaluate_revisions(te.text.tolist(), v, None, rd, vd, emb, nli, flu, panel, "legal", items=items[k])
    item_frame(items).to_csv(RESULTS_DIR / "legal_item_scores.csv", index=False)
    sheet = pd.DataFrame({"original": te.text.values, **{k: v for k, v in outs.items()}})
    for col in ("fairer (1-5)", "intent_preserved (1-5)", "fluent (1-5)"):
        sheet[col] = ""
    sheet.to_csv(RESULTS_DIR / "legal_rating_sheet.csv", index=False)
    return res


# ---------------------------------------------------------------- ablation / system
@timed("ablation")
def stage_ablation(cfg):
    from ..agents.factory import load_all, build_components, score_fn
    from ..agents.orchestrator import Orchestrator, Policy
    from ..revise.evaluate import evaluate_revisions
    R, A_ = cfg["revise"], cfg["ablation"]
    adapter = MODEL_ROOT / ("lora_dpo" if (MODEL_ROOT / "lora_dpo" / "adapter_config.json").exists() else "lora_sft")
    A = load_all(cfg, V2_DIR, MODEL_ROOT, adapter=adapter)
    b = _csv("news_babe.csv")
    bt = b[b.split == "test"]
    texts = bt[bt.label == 1].head(A_["n_news"] // 2).text.tolist() + bt[bt.label == 0].head(A_["n_news"] // 2).text.tolist()
    labels = [1] * (A_["n_news"] // 2) + [0] * (A_["n_news"] // 2)
    if (V2_DIR / "legal_claudette.csv").exists():
        c = _csv("legal_claudette.csv")
        ct = c[c.split == "test"]
        texts += ct.head(A_["n_legal"]).text.tolist()
    variants = {
        "full": dict(policy=Policy(), comp={}),
        "no_retry_loop": dict(policy=Policy(max_retries=0), comp={}),
        "no_verifier(accept_first)": dict(policy=Policy(), comp={"accept_all": True}),
        "no_span_guidance": dict(policy=Policy(), comp={"policy_spans": False}),
        "random_span_guidance": dict(policy=Policy(), comp={"span_mode": "random"}),
        "no_abstention": dict(policy=Policy(clean_threshold=0.5, flag_threshold=0.5, min_router_conf=0.0, min_ocr_conf=-1), comp={}),
    }
    res = {"n_inputs": len(texts)}
    ev_panel = build_components(cfg, A, V2_DIR)[0].verifiers   # common evaluation panel
    for name, v in variants.items():
        comp, sf, vf = build_components(cfg, A, V2_DIR, **v["comp"])
        o = Orchestrator(comp, v["policy"])
        reps = [o.audit_segment(i, t) for i, t in enumerate(texts)]
        flagged = [r for r in reps if r.detection and r.detection.score >= 0.4]
        acc = [r for r in reps if r.status == "revised_verified" or (name.startswith("no_verifier") and r.revision)]
        eva = {"n_flagged": len(flagged), "auto_accepted": len(acc), "sent_to_human": sum(r.status == "needs_human" for r in reps),
               "mean_attempts": float(np.mean([r.attempts for r in flagged])) if flagged else 0.0}
        if acc:
            m = evaluate_revisions([r.text for r in acc], [r.revision for r in acc], None, None, lambda x: vf[acc and ("news" if acc[0].domain == "news" else "legal")](x), A["emb"], A["nli"], A["flu"], None, "news")
            eva.update({k: m[k] for k in m if k in ("bias_drop_verifier_detector", "similarity", "contradiction_rate", "ppl_ratio", "edit_distance")})
            # common independent panel pass-rate (same panel for all variants)
            eva["independent_panel_pass_rate"] = float(np.mean([ev_panel[r.domain].verify(r.text, r.revision).passed for r in acc if r.domain in ev_panel]))
        res[name] = eva
    # risk-coverage curve for abstention on BABE test (detector confidence)
    from ..eval.metrics import binary_metrics
    p = score_fn(A["det"]["news_reward"], "binary")(bt.text.tolist())
    conf = np.abs(p - .5) * 2
    rc = []
    for thr in np.linspace(0, .9, 10):
        m = conf >= thr
        if m.sum() > 20:
            rc.append({"min_confidence": float(thr), "coverage": float(m.mean()), "accuracy": float(((p[m] >= .5).astype(int) == bt.label.values[m]).mean())})
    res["risk_coverage"] = rc
    return res


# ---------------------------------------------------------------- OCR
@timed("ocr_robustness")
def stage_ocr(cfg):
    from ..ocr.robustness import run
    return run(cfg, V2_DIR, MODEL_ROOT)


STAGES = {"data": stage_data, "audit": stage_audit, "baselines": stage_baselines, "detectors": stage_detectors, "explain": stage_explain,
          "revision": stage_revision, "dpo": stage_dpo, "legal": stage_legal, "ablation": stage_ablation, "ocr": stage_ocr,
          "detectors_grouped": stage_detectors_grouped, "revision_rescore": stage_revision_rescore,
          "revision_rescore_occlusion": stage_revision_rescore_occlusion}
