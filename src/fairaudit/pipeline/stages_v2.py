"""Improvement stages (round 2). Each change is fixed BEFORE looking at test results, tuned only on validation
data, evaluated once on the same test items as round 1, and reported next to the round-1 numbers.

  revision_occlusion  : rewriter conditioned on occlusion spans (round 1 used Integrated Gradients spans)
  legal_v2            : legal prompt with per-category consumer-protection remedies + occlusion spans, longer outputs
  calib_verifier      : verifier thresholds calibrated on WNC VALIDATION gold rewrites
  ablation_v2         : end-to-end pipeline with the calibrated thresholds and occlusion spans
  detectors_large     : RoBERTa-large / DeBERTa-v3-large detectors (3 seeds) + seed/model ensembles
  dpo_v2              : DPO with more pairs, no-span prompts, beta/lr chosen on validation
"""
import json

import numpy as np
import pandas as pd
import torch

from ..paths import V2_DIR, RESULTS_DIR, MODEL_ROOT
from ..data.claudette import CATEGORIES
from .stages import timed, _csv, _wnc_split, _agg


def _gen(lm, tok, prompts, max_new_tokens=96):
    from ..revise.llm import generate
    return [o[0] for o in generate(lm, tok, prompts, max_new_tokens=max_new_tokens)]


# ---------------------------------------------------------------- 1. occlusion spans for revision
@timed("revision_occlusion")
def stage_revision_occlusion(cfg):
    from ..revise.llm import load_lm, make_prompt
    from ..revise.baselines import delete_flagged
    from ..revise.evaluate import evaluate_revisions
    from ..agents.factory import explain_spans, score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    M, R = cfg["models"], cfg["revise"]
    nd = Detector(MODEL_ROOT / "news_reward" / "seed0" / "best")
    nv = Detector(MODEL_ROOT / "news_verifier" / "seed0" / "best")
    rd, vd = score_fn(nd, "binary"), score_fn(nv, "binary")
    te = _wnc_split("test", R["test_n"])          # same seed and n as round 1 -> same 500 items
    te["spans_occ"] = [explain_spans(nd.model, nd.tok, t, R["span_k"], method="occlusion") for t in te.biased_text]
    lm, tok = load_lm(M["lm"], adapter_dir=MODEL_ROOT / "lora_sft", load_4bit=R.get("load_4bit", False))
    outs = {"delete_occ_spans": [delete_flagged(t, s) for t, s in zip(te.biased_text, te.spans_occ)],
            "lora_sft_occ_spans": _gen(lm, tok, [make_prompt(t, s, "news") for t, s in zip(te.biased_text, te.spans_occ)])}
    with lm.disable_adapter():
        outs["llm_prompted_occ_spans"] = _gen(lm, tok, [make_prompt(t, s, "news") for t, s in zip(te.biased_text, te.spans_occ)])
    del lm; torch.cuda.empty_cache()
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    res = {"n_test": len(te), "span_method": "occlusion", "span_k": R["span_k"], "systems": {}}
    for k, v in outs.items():
        res["systems"][k] = evaluate_revisions(te.biased_text.tolist(), v, te.neutral_text.tolist(), rd, vd, emb, nli, flu, domain="news")
    pd.DataFrame({"orig": te.biased_text.values, "gold": te.neutral_text.values,
                  "spans_occ": te.spans_occ.map(json.dumps).values, **outs}).to_csv(RESULTS_DIR / "revision_occlusion_outputs.csv", index=False)
    return res


# ---------------------------------------------------------------- 2. legal prompt with category remedies
@timed("legal_revision_v2")
def stage_legal_v2(cfg):
    from ..revise.llm import load_lm, make_prompt
    from ..revise.evaluate import evaluate_revisions
    from ..agents.factory import explain_spans, score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    from ..verify.panel import VerifierPanel
    M, R, L = cfg["models"], cfg["revise"], cfg.get("legal_v2", {})
    c = _csv("legal_claudette.csv")
    te = c[(c.split == "test") & (c[[f"y_{j}" for j in range(8)]].sum(1) > 0)].head(cfg["legal"]["n"]).copy()  # same items as round 1
    ld, lv = Detector(MODEL_ROOT / "legal_reward" / "seed0" / "best"), Detector(MODEL_ROOT / "legal_verifier" / "seed0" / "best")
    rd, vd = score_fn(ld, "multilabel"), score_fn(lv, "multilabel")
    # categories come from the REWARD detector's prediction (what the pipeline would know at run time), never from gold labels
    P = np.asarray(ld.proba(te.text.tolist()))
    te["cats"] = [[CATEGORIES[j] for j in range(8) if p[j] > 0.5] or [CATEGORIES[int(np.argmax(p))]] for p in P]
    te["spans"] = [explain_spans(ld.model, ld.tok, t, 3, method="occlusion") for t in te.text]
    mnt = L.get("max_new_tokens", 192)
    prompts = [make_prompt(t, s, "legal", categories=k) for t, s, k in zip(te.text, te.spans, te.cats)]
    lm, tok = load_lm(M["lm"], adapter_dir=MODEL_ROOT / "lora_sft", load_4bit=R.get("load_4bit", False))
    outs = {"sft_adapter_legal_v2": _gen(lm, tok, prompts, mnt)}
    with lm.disable_adapter():
        outs["base_llm_legal_v2"] = _gen(lm, tok, prompts, mnt)
    del lm; torch.cuda.empty_cache()
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    panel = VerifierPanel("legal", lambda t: float(vd([t])[0]), nli, emb, flu)   # default thresholds, as in round 1
    res = {"n": len(te), "note": "Same 172 clauses and default verifier panel as round 1. Categories predicted by the legal reward detector."}
    for k, v in outs.items():
        res[k] = evaluate_revisions(te.text.tolist(), v, None, rd, vd, emb, nli, flu, panel, "legal")
    pd.DataFrame({"original": te.text.values, "predicted_categories": te.cats.map(json.dumps).values, **outs}).to_csv(
        RESULTS_DIR / "legal_v2_outputs.csv", index=False)
    return res


# ---------------------------------------------------------------- 3. verifier calibration on validation
@timed("verifier_calibration")
def stage_calib_verifier(cfg):
    """Calibrate the news verifier on WNC VALIDATION gold rewrites (never test). Round 1 used hand-set thresholds
    (e.g. a 0.15 drop in the verifier's bias score). Here quality thresholds follow human editors (never stricter than
    round 1) and the bias-drop threshold is the median human drop on verifier-flagged sentences. Gold pass rates under
    both settings are reported so the effect of calibration is visible."""
    from ..detect.train_encoder import Detector
    from ..agents.factory import score_fn
    from ..verify.components import Embedder, NLI, LMFluency, word_edit_distance
    from ..verify.panel import Thresholds, VerifierPanel
    M, C = cfg["models"], cfg.get("calibration", {})
    n, q = C.get("n", 400), C.get("q", 0.9)
    vf = score_fn(Detector(MODEL_ROOT / "news_verifier" / "seed0" / "best"), "binary")
    w = _wnc_split("val", n)
    o, g = w.biased_text.tolist(), w.neutral_text.tolist()
    p0, p1 = vf(o), vf(g)
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    sim = np.array([emb.cosine(a, b) for a, b in zip(o, g)])
    con = np.array([nli.bidirectional(a, b)["contradiction"] for a, b in zip(o, g)])
    edit = np.array([word_edit_distance(a, b) for a, b in zip(o, g)])
    ppl = np.array([flu.perplexity(b) / max(flu.perplexity(a), 1e-6) for a, b in zip(o, g)])
    drop = p0 - p1
    flagged = p0 >= 0.5                       # sentences the verifier itself flags: the ones the pipeline would revise
    good = flagged & (p1 < 0.5)               # ... that the human rewrite neutralises
    d = Thresholds()
    # Quality checks follow what human editors do (q-quantile over human rewrites of flagged sentences) but are never
    # made stricter than the round-1 defaults. Bias check: drop at least as much as the MEDIAN human edit on flagged
    # sentences, and the revision must still score below 0.5 (unchanged).
    cal = Thresholds(max_contradiction=float(max(d.max_contradiction, np.quantile(con[flagged], q))),
                     min_similarity=float(min(d.min_similarity, np.quantile(sim[flagged], 1 - q))),
                     min_bias_drop=float(max(0.0, np.median(drop[flagged]))),
                     max_final_score=d.max_final_score,
                     max_edit=float(max(d.max_edit, np.quantile(edit[flagged], q))),
                     max_ppl_ratio=float(max(d.max_ppl_ratio, np.quantile(ppl[flagged], q))),
                     min_entity_keep=d.min_entity_keep)

    def pass_rate(t, mask):
        ok = (drop >= t.min_bias_drop) & (p1 < t.max_final_score) & (edit <= t.max_edit) & (sim >= t.min_similarity) & \
             (con <= t.max_contradiction) & (ppl <= t.max_ppl_ratio)
        return float(ok[mask].mean()) if mask.any() else 0.0

    res = {"n_val_pairs": len(w), "n_good_gold": int(good.sum()), "q": q,
           "gold_mean_drop": float(drop.mean()), "thresholds_default": d.__dict__, "thresholds_calibrated": cal.__dict__,
           "gold_pass_rate_default_all": pass_rate(d, np.ones(len(w), bool)), "gold_pass_rate_calibrated_all": pass_rate(cal, np.ones(len(w), bool)),
           "gold_pass_rate_default_good": pass_rate(d, good), "gold_pass_rate_calibrated_good": pass_rate(cal, good),
           "n_flagged_gold": int(flagged.sum()), "gold_neutralised_share_of_flagged": float(good.sum() / max(flagged.sum(), 1)),
           "gold_pass_rate_default_flagged": pass_rate(d, flagged), "gold_pass_rate_calibrated_flagged": pass_rate(cal, flagged)}
    (RESULTS_DIR / "verifier_thresholds.json").write_text(json.dumps({"news": cal.__dict__}, indent=1))
    return res


# ---------------------------------------------------------------- 4. end-to-end with calibrated verifier
@timed("ablation_v2")
def stage_ablation_v2(cfg):
    from ..agents.factory import load_all, build_components, score_fn
    from ..agents.orchestrator import Orchestrator, Policy
    from ..revise.evaluate import evaluate_revisions
    from ..verify.panel import Thresholds
    A_ = cfg["ablation"]
    thr_file = RESULTS_DIR / "verifier_thresholds.json"
    if not thr_file.exists():
        raise FileNotFoundError("run calib_verifier first")
    cal = {k: Thresholds.from_dict(v) for k, v in json.loads(thr_file.read_text()).items()}
    A = load_all(cfg, V2_DIR, MODEL_ROOT, adapter=MODEL_ROOT / "lora_sft")   # round 2 uses the SFT adapter (DPO gave no gain)
    b = _csv("news_babe.csv")
    bt = b[b.split == "test"]
    texts = bt[bt.label == 1].head(A_["n_news"] // 2).text.tolist() + bt[bt.label == 0].head(A_["n_news"] // 2).text.tolist()
    if (V2_DIR / "legal_claudette.csv").exists():
        ct = _csv("legal_claudette.csv")
        texts += ct[ct.split == "test"].head(A_["n_legal"]).text.tolist()      # same 300 inputs as round 1
    variants = {
        "full_v2(calibrated, occlusion spans)": dict(comp={"thresholds": cal, "span_method": "occlusion"}),
        "calibrated, ig spans": dict(comp={"thresholds": cal, "span_method": "ig"}),
        "calibrated, no spans": dict(comp={"thresholds": cal, "policy_spans": False}),
        "default thresholds, occlusion spans": dict(comp={"span_method": "occlusion"}),
        "no_verifier(accept_first), occlusion spans": dict(comp={"accept_all": True, "span_method": "occlusion"}),
    }
    ev_default = build_components(cfg, A, V2_DIR)[0].verifiers           # round-1 (strict) panel as a common yardstick
    res = {"n_inputs": len(texts), "thresholds": {k: v.__dict__ for k, v in cal.items()}}
    for name, v in variants.items():
        comp, sf, vf = build_components(cfg, A, V2_DIR, **v["comp"])
        reps = [Orchestrator(comp, Policy()).audit_segment(i, t) for i, t in enumerate(texts)]
        flagged = [r for r in reps if r.detection and r.detection.score >= 0.4]
        acc = [r for r in reps if r.status == "revised_verified" or (name.startswith("no_verifier") and r.revision)]
        eva = {"n_flagged": len(flagged), "auto_accepted": len(acc), "sent_to_human": sum(r.status == "needs_human" for r in reps),
               "mean_attempts": float(np.mean([r.attempts for r in flagged])) if flagged else 0.0}
        if acc:
            for dom in ("news", "legal"):
                a = [r for r in acc if r.domain == dom]
                if not a:
                    continue
                m = evaluate_revisions([r.text for r in a], [r.revision for r in a], None, sf[dom], vf[dom], A["emb"], A["nli"], A["flu"], None, dom)
                eva[dom] = {"n": len(a), **{k: m[k] for k in m if k in ("bias_drop_reward_detector", "bias_drop_verifier_detector", "similarity",
                                                                          "contradiction_rate", "ppl_ratio", "edit_distance", "entity_keep")},
                            "default_panel_pass_rate": float(np.mean([ev_default[dom].verify(r.text, r.revision).passed for r in a]))}
        res[name] = eva
    return res


# ---------------------------------------------------------------- 5. larger detectors + ensembles
def _ml_metrics(Y, P):
    from sklearn.metrics import f1_score
    pred = (P >= 0.5).astype(int)
    return {"micro_f1": float(f1_score(Y, pred, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0))}


def _test_probs(model_dir, df):
    """Probabilities on the test split saved by train_encoder (test_preds.pkl), aligned to df ids."""
    t = pd.read_pickle(model_dir / "test_preds.pkl").set_index("id")
    return np.stack([np.asarray(x) for x in t.loc[df["id"].values, "prob"].values])


def _drop_weights(out, keep):
    """Kaggle /kaggle/working holds ~20 GB; large-model weights are ~1.4 GB each and the ensembles only need
    test_preds.pkl + metrics.json, so delete the saved weights unless asked to keep them."""
    import shutil
    if not keep:
        shutil.rmtree(out / "best", ignore_errors=True)


@timed("detectors_large")
def stage_detectors_large(cfg):
    from ..detect.train_encoder import train_encoder
    from ..eval.metrics import binary_metrics
    d, L = cfg["detect"], cfg["large"]
    res = {}
    babe = _csv("news_babe.csv")
    tr, va, te = (babe[babe.split == k] for k in ("train", "val", "test"))
    news_dirs = []
    for tag, name in L["news_models"].items():
        runs = []
        for s in L["seeds"]:
            out = MODEL_ROOT / f"news_{tag}" / f"seed{s}"
            if (out / "metrics.json").exists():
                runs.append(json.loads((out / "metrics.json").read_text()))
            else:
                runs.append(train_encoder(tr, va, te, name, out, "binary", "label", 2, seed=s, epochs=L["epochs"], lr=L["lr"], bs=L["bs"], max_len=d["max_len"]))
                _drop_weights(out, L.get("keep_models", False))
                torch.cuda.empty_cache()
            news_dirs.append(out)
        res[f"news_babe_{tag}"] = {m: _agg([r[m] for r in runs]) for m in ("accuracy", "macro_f1", "mcc", "auroc", "ece")}
    # ensembles: mean probability over seeds (and over models); threshold fixed at 0.5, nothing tuned on test
    y = te.label.values
    for tag in L["news_models"]:
        P = np.mean([_test_probs(p, te).reshape(-1) for p in news_dirs if p.parent.name == f"news_{tag}"], axis=0)
        res[f"news_babe_{tag}_seed_ensemble"] = binary_metrics(y, (P >= .5).astype(int), P)
    base = [MODEL_ROOT / "news_reward" / f"seed{s}" for s in cfg["detect"]["seeds"] if (MODEL_ROOT / "news_reward" / f"seed{s}" / "test_preds.pkl").exists()]
    P = np.mean([_test_probs(p, te).reshape(-1) for p in news_dirs + base], axis=0)
    res["news_babe_all_models_ensemble"] = binary_metrics(y, (P >= .5).astype(int), P)
    res["news_babe_all_models_ensemble"]["members"] = [str(p.relative_to(MODEL_ROOT)) for p in news_dirs + base]
    # legal
    if (V2_DIR / "legal_claudette.csv").exists() and L.get("legal_model"):
        c = _csv("legal_claudette.csv")
        c["y"] = list(c[[f"y_{j}" for j in range(8)]].values)
        ctr, cva, cte = (c[c.split == k] for k in ("train", "val", "test"))
        runs, ldirs = [], []
        for s in L["seeds"]:
            out = MODEL_ROOT / "legal_large" / f"seed{s}"
            if (out / "metrics.json").exists():
                runs.append(json.loads((out / "metrics.json").read_text()))
            else:
                runs.append(train_encoder(ctr, cva, cte, L["legal_model"], out, "multilabel", "y", 8, seed=s, epochs=L["legal_epochs"],
                                          lr=L["lr"], bs=L["bs"], max_len=d["max_len"], label_names=CATEGORIES))
                _drop_weights(out, L.get("keep_models", False))
                torch.cuda.empty_cache()
            ldirs.append(out)
        res["legal_claudette_large"] = {m: _agg([r[m] for r in runs]) for m in ("micro_f1", "macro_f1")}
        Y = np.stack(cte.y.values)
        res["legal_claudette_large_seed_ensemble"] = _ml_metrics(Y, np.mean([_test_probs(p, cte) for p in ldirs], axis=0))
        lbase = [MODEL_ROOT / "legal_reward" / f"seed{s}" for s in cfg["detect"]["seeds"] if (MODEL_ROOT / "legal_reward" / f"seed{s}" / "test_preds.pkl").exists()]
        if lbase:
            res["legal_claudette_all_models_ensemble"] = _ml_metrics(Y, np.mean([_test_probs(p, cte) for p in ldirs + lbase], axis=0))
    return res


# ---------------------------------------------------------------- 6. stronger DPO
@timed("dpo_v2")
def stage_dpo_v2(cfg):
    from ..revise.llm import load_lm, make_prompt, dpo, build_preference_pairs
    from ..revise.evaluate import evaluate_revisions
    from ..agents.factory import score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    from ..verify.reward import reward
    M, R, D = cfg["models"], cfg["revise"], cfg["dpo_v2"]
    nd, nv = (Detector(MODEL_ROOT / f"news_{k}" / "seed0" / "best") for k in ("reward", "verifier"))
    rd, vd = score_fn(nd, "binary"), score_fn(nv, "binary")
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    rf = lambda o, c, dom: reward(o, c, lambda x: float(rd([x])[0]), dom, nli, flu)
    sft_dir = MODEL_ROOT / "lora_sft"
    # training items: WNC train rows not used for SFT; prompts WITHOUT spans (the better round-1 setting)
    tr = _wnc_split("train", R["sft_n"] + D["n_items"]).tail(D["n_items"])
    items = [{"prompt": make_prompt(r.biased_text, None), "orig": r.biased_text, "domain": "news"} for r in tr.itertuples()]
    lm, tok = load_lm(M["lm"], adapter_dir=sft_dir, load_4bit=R.get("load_4bit", False))
    triples, gaps = build_preference_pairs(lm, tok, items, rf, n_samples=D["n_samples"], min_gap=D["min_gap"])
    del lm; torch.cuda.empty_cache()
    va = _wnc_split("val", D["val_n"])
    te = _wnc_split("test", R["test_n"])

    def mean_reward(outs, origs):
        return float(np.mean([rf(o, c, "news") for o, c in zip(origs, outs)]))

    res = {"pairs": {"n_items": len(items), "n_pairs": len(triples), "mean_reward_gap": float(np.mean(gaps)) if gaps else 0.0}, "val": {}}
    lm, tok = load_lm(M["lm"], adapter_dir=sft_dir, load_4bit=R.get("load_4bit", False))
    res["val"]["sft"] = mean_reward(_gen(lm, tok, [make_prompt(t, None) for t in va.biased_text]), va.biased_text.tolist())
    sft_test = _gen(lm, tok, [make_prompt(t, None) for t in te.biased_text])
    del lm; torch.cuda.empty_cache()
    best = ("sft", res["val"]["sft"])
    for beta, lr, ep in D["grid"]:
        tag = f"beta{beta}_lr{lr}_ep{ep}"
        out_dir = MODEL_ROOT / f"lora_dpo_v2_{tag}"
        lm, tok = load_lm(M["lm"], adapter_dir=sft_dir, trainable=True, load_4bit=R.get("load_4bit", False))
        if triples:
            dpo(lm, tok, triples, out_dir, beta=beta, epochs=int(ep), lr=lr, bs=D.get("bs", 2), grad_accum=D.get("grad_accum", 8))
        res["val"][tag] = mean_reward(_gen(lm, tok, [make_prompt(t, None) for t in va.biased_text]), va.biased_text.tolist())
        if res["val"][tag] > best[1]:
            best = (tag, res["val"][tag])
            best_test = _gen(lm, tok, [make_prompt(t, None) for t in te.biased_text])   # only the current best touches test
        del lm; torch.cuda.empty_cache()
    res["selected_on_validation"] = best[0]
    ev = lambda outs: evaluate_revisions(te.biased_text.tolist(), outs, te.neutral_text.tolist(), rd, vd, emb, nli, flu, domain="news")
    res["test_sft_nospans"] = ev(sft_test)
    if best[0] != "sft":
        res["test_dpo_v2_nospans"] = ev(best_test)
        a, b = res["test_sft_nospans"], res["test_dpo_v2_nospans"]
        res["reward_hacking_check"] = {"reward_detector_gain": b["bias_drop_reward_detector"] - a["bias_drop_reward_detector"],
                                       "heldout_verifier_gain": b["bias_drop_verifier_detector"] - a["bias_drop_verifier_detector"]}
    else:
        res["note"] = "No DPO configuration beat SFT on validation mean reward; SFT is kept and DPO is not evaluated on test."
    return res


STAGES_V2 = {"revision_occlusion": stage_revision_occlusion, "legal_v2": stage_legal_v2, "calib_verifier": stage_calib_verifier,
             "ablation_v2": stage_ablation_v2, "detectors_large": stage_detectors_large, "dpo_v2": stage_dpo_v2}
