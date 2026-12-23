"""Final hardening stages (round 3). The rounds-1/2 test items (500 WNC test pairs, 172 CLAUDETTE test clauses,
300 BABE/CLAUDETTE pipeline inputs) informed design choices, so they are DEVELOPMENT results from now on.
The headline numbers come from a fresh held-out slice that no earlier stage has read, evaluated exactly once:

  heldout_build  : WNC pairs whose revision id and text appear nowhere in data v2 (new seed); legal held-out =
                   CLAUDETTE validation clauses (never used for rewriting; only for detector early stopping)
  sft_seeds      : LoRA-SFT seeds 1 and 2, identical data and settings to seed 0
  dpo_final      : DPO pairs from SFT seed 0, config chosen on WNC VALIDATION, then 3 seeds of the chosen config
                   (no test data is read)
  final_heldout  : every final news rewriter / span setting / DPO seed / pipeline verifier configuration on the
                   held-out slice, with per-item scores for bootstrap CIs, and verifier risk-coverage + AURC
  legal_final    : final legal prompt vs alternatives on the legal held-out clauses, with per-item scores
  router_hard    : router on hard cases (news about legal topics, plain-language legal text) + 'unsure' band
"""
import json
import random

import numpy as np
import pandas as pd
import torch

from ..paths import V2_DIR, RESULTS_DIR, MODEL_ROOT, DATA_ROOT
from ..data.claudette import CATEGORIES
from .stages import timed, _csv, _wnc_split

HELDOUT_SEED = 2026
LEGALESE = ("shall", "hereby", "herein", "hereunder", "thereof", "pursuant", "agreement", "liable", "liability",
            "indemnif", "notwithstanding", "warrant", "arbitrat", "jurisdiction", "governing law")
LEGAL_TOPIC = ("court", "judge", "lawsuit", "sued", "attorney", "lawyer", "ruling", "supreme court", "legal", "law ",
               "contract", "verdict", "prosecut", "indict", "litigation", "settlement")


def _gen(lm, tok, prompts, max_new_tokens=96):
    from ..revise.llm import generate
    return [o[0] for o in generate(lm, tok, prompts, max_new_tokens=max_new_tokens)]


def _lora_kw(R):
    return {"r": R["lora_r"], "alpha": 2 * R["lora_r"], "targets": R.get("lora_targets", "all-linear")}


# ---------------------------------------------------------------- held-out slice
@timed("heldout_build")
def stage_heldout_build(cfg):
    from ..data.wnc import load_wnc
    H = cfg["heldout"]
    used = _csv("news_wnc_pairs.csv")
    full = load_wnc(DATA_ROOT, n=None, name=cfg["data"]["wnc_file"])
    used_rev = set(used.revision_id.astype(str))
    used_txt = set(used.biased_text) | set(used.neutral_text)
    pool = full[~full.revision_id.astype(str).isin(used_rev) & ~full.biased_text.isin(used_txt) & ~full.neutral_text.isin(used_txt)]
    n = H["n_rewrite"] + H["n_pipeline"]
    s = pool.sample(n, random_state=HELDOUT_SEED).reset_index(drop=True)
    s["heldout_part"] = ["rewrite"] * H["n_rewrite"] + ["pipeline"] * H["n_pipeline"]
    s.assign(rationale_words=s.rationale_words.map(json.dumps)).to_csv(V2_DIR / "news_wnc_heldout.csv", index=False)
    return {"wnc_file": cfg["data"]["wnc_file"], "full_pairs": len(full), "used_in_data_v2": len(used), "unused_pool": len(pool),
            "sampled": n, "seed": HELDOUT_SEED, "overlap_revision_ids": int(s.revision_id.astype(str).isin(used_rev).sum()),
            "overlap_texts": int((s.biased_text.isin(used_txt) | s.neutral_text.isin(used_txt)).sum()),
            "legal_heldout": "CLAUDETTE official validation split, unfair clauses (never used for rewriting or prompt design)"}


# ---------------------------------------------------------------- rewriter seeds
@timed("sft_seeds")
def stage_sft_seeds(cfg):
    from ..revise.llm import load_lm, make_prompt, sft
    M, R = cfg["models"], cfg["revise"]
    tr = _wnc_split("train", R["sft_n"])            # same 12k training pairs as seed 0
    res = {}
    for s in cfg["final"]["seeds"]:
        if s == 0:
            continue                                  # seed 0 = models/lora_sft from group 3
        adir = MODEL_ROOT / f"lora_sft_seed{s}"
        if (adir / "adapter_config.json").exists():
            continue
        random.seed(s); torch.manual_seed(s)
        lm, tok = load_lm(M["lm"], lora=_lora_kw(R), load_4bit=R.get("load_4bit", False))
        ex = [(make_prompt(r.biased_text, r.gold[:3] if random.random() < .7 else None, "news"), r.neutral_text) for r in tr.itertuples()]
        hist = sft(lm, tok, ex, adir, epochs=R["sft_epochs"], bs=R["sft_bs"], grad_accum=R.get("sft_grad_accum", 2), seed=s)
        res[f"seed{s}"] = {"steps": len(hist), "loss_last20": float(np.mean(hist[-20:])) if hist else None}
        del lm; torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------- DPO, tuned on validation, 3 seeds, no test
@timed("dpo_final")
def stage_dpo_final(cfg):
    from ..revise.llm import load_lm, make_prompt, dpo, build_preference_pairs
    from ..agents.factory import score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import NLI, LMFluency
    from ..verify.reward import reward
    M, R, D = cfg["models"], cfg["revise"], cfg["dpo_v2"]
    rd = score_fn(Detector(MODEL_ROOT / "news_reward" / "seed0" / "best"), "binary")
    nli, flu = NLI(M["nli"]), LMFluency(M["fluency"])
    rf = lambda o, c, dom: reward(o, c, lambda x: float(rd([x])[0]), dom, nli, flu)
    sft_dir = MODEL_ROOT / "lora_sft"
    tr = _wnc_split("train", R["sft_n"] + D["n_items"]).tail(D["n_items"])          # rows not used for SFT
    items = [{"prompt": make_prompt(r.biased_text, None), "orig": r.biased_text, "domain": "news"} for r in tr.itertuples()]
    lm, tok = load_lm(M["lm"], adapter_dir=sft_dir, load_4bit=R.get("load_4bit", False))
    random.seed(0); torch.manual_seed(0)
    triples, gaps = build_preference_pairs(lm, tok, items, rf, n_samples=D["n_samples"], min_gap=D["min_gap"])
    va = _wnc_split("val", D["val_n"])
    vprompts = [make_prompt(t, None) for t in va.biased_text]
    mean_r = lambda outs: float(np.mean([rf(o, c, "news") for o, c in zip(va.biased_text, outs)]))
    res = {"pairs": {"n_items": len(items), "n_pairs": len(triples), "mean_reward_gap": float(np.mean(gaps)) if gaps else 0.0},
           "val_mean_reward": {"sft": mean_r(_gen(lm, tok, vprompts))}, "selection": "highest validation mean verifier reward"}
    del lm; torch.cuda.empty_cache()

    def train(beta, lr, ep, seed, out_dir):
        random.seed(seed); torch.manual_seed(seed)
        lm, tok = load_lm(M["lm"], adapter_dir=sft_dir, trainable=True, load_4bit=R.get("load_4bit", False))
        dpo(lm, tok, triples, out_dir, beta=beta, epochs=int(ep), lr=lr, bs=D.get("bs", 2), grad_accum=D.get("grad_accum", 8), seed=seed)
        return lm, tok

    best = None
    for beta, lr, ep in D["grid"]:
        tag = f"beta{beta}_lr{lr}_ep{ep}"
        lm, tok = train(beta, lr, ep, 0, MODEL_ROOT / f"lora_dpo_final_{tag}_seed0")
        res["val_mean_reward"][tag] = mean_r(_gen(lm, tok, vprompts))
        del lm; torch.cuda.empty_cache()
        if best is None or res["val_mean_reward"][tag] > res["val_mean_reward"][best[0]]:
            best = (tag, beta, lr, ep)
    tag, beta, lr, ep = best
    res["selected"] = tag
    res["selected_beats_sft_on_val"] = res["val_mean_reward"][tag] > res["val_mean_reward"]["sft"]
    dirs = {0: str((MODEL_ROOT / f"lora_dpo_final_{tag}_seed0").relative_to(MODEL_ROOT))}
    for s in cfg["final"]["seeds"]:
        if s == 0:
            continue
        out = MODEL_ROOT / f"lora_dpo_final_{tag}_seed{s}"
        lm, tok = train(beta, lr, ep, s, out)
        res["val_mean_reward"][f"{tag}_seed{s}"] = mean_r(_gen(lm, tok, vprompts))
        del lm; torch.cuda.empty_cache()
        dirs[s] = str(out.relative_to(MODEL_ROOT))
    res["adapters"] = dirs
    (RESULTS_DIR / "dpo_final_adapters.json").write_text(json.dumps(dirs))
    return res


# ---------------------------------------------------------------- final evaluation on the held-out slice (once)
@timed("final_heldout")
def stage_final_heldout(cfg):
    from ..revise.llm import load_lm, make_prompt
    from ..revise.baselines import delete_flagged, lexicon_replace
    from ..revise.evaluate import evaluate_revisions, item_frame
    from ..agents.factory import explain_spans, score_fn, load_all, build_components
    from ..agents.orchestrator import Orchestrator, Policy
    from ..detect.train_encoder import Detector
    from ..verify.panel import Thresholds
    M, R, F = cfg["models"], cfg["revise"], cfg["final"]
    H = _csv("news_wnc_heldout.csv")
    hr, hp = H[H.heldout_part == "rewrite"].copy(), H[H.heldout_part == "pipeline"].copy()
    nd, nv = Detector(MODEL_ROOT / "news_reward" / "seed0" / "best"), Detector(MODEL_ROOT / "news_verifier" / "seed0" / "best")
    rd, vd = score_fn(nd, "binary"), score_fn(nv, "binary")
    o = hr.biased_text.tolist()
    sp_ig = [explain_spans(nd.model, nd.tok, t, R["span_k"], method="ig") for t in o]
    sp_occ = [explain_spans(nd.model, nd.tok, t, R["span_k"], method="occlusion") for t in o]
    P = {"nospans": [make_prompt(t, None) for t in o], "ig": [make_prompt(t, s) for t, s in zip(o, sp_ig)],
         "occ": [make_prompt(t, s) for t, s in zip(o, sp_occ)]}
    outs = {"delete_occ_spans": [delete_flagged(t, s) for t, s in zip(o, sp_occ)], "lexicon": [lexicon_replace(t) for t in o]}
    for s in F["seeds"]:
        adir = MODEL_ROOT / ("lora_sft" if s == 0 else f"lora_sft_seed{s}")
        lm, tok = load_lm(M["lm"], adapter_dir=adir, load_4bit=R.get("load_4bit", False))
        for k in ("nospans", "ig", "occ"):
            outs[f"lora_sft_{k}_seed{s}"] = _gen(lm, tok, P[k])
        if s == 0:
            with lm.disable_adapter():
                outs["llm_prompted_nospans"] = _gen(lm, tok, P["nospans"])
                outs["llm_prompted_occ"] = _gen(lm, tok, P["occ"])
        del lm; torch.cuda.empty_cache()
    dpo_dirs = json.loads((RESULTS_DIR / "dpo_final_adapters.json").read_text()) if (RESULTS_DIR / "dpo_final_adapters.json").exists() else {}
    for s, d in dpo_dirs.items():
        lm, tok = load_lm(M["lm"], adapter_dir=MODEL_ROOT / d, load_4bit=R.get("load_4bit", False))
        for k in ("nospans", "occ"):
            outs[f"dpo_{k}_seed{s}"] = _gen(lm, tok, P[k])
        del lm; torch.cuda.empty_cache()
    from ..verify.components import Embedder, NLI, LMFluency
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    g = hr.neutral_text.tolist()
    res = {"n_rewrite": len(hr), "n_pipeline_pairs": len(hp), "systems": {}}
    items = {k: {} for k in list(outs) + ["gold_reference"]}
    for k, v in outs.items():
        res["systems"][k] = evaluate_revisions(o, v, g, rd, vd, emb, nli, flu, domain="news", items=items[k])
    res["gold_reference"] = evaluate_revisions(o, g, g, rd, vd, emb, nli, flu, domain="news", items=items["gold_reference"])
    pd.DataFrame({"orig": o, "gold": g, "spans_ig": list(map(json.dumps, sp_ig)), "spans_occ": list(map(json.dumps, sp_occ)), **outs}).to_csv(
        RESULTS_DIR / "final_heldout_outputs.csv", index=False)
    item_frame(items).to_csv(RESULTS_DIR / "final_heldout_item_scores.csv", index=False)

    # ---- end-to-end pipeline on held-out inputs (biased + their neutral rewrites), final configuration chosen in dev
    thr = RESULTS_DIR / "verifier_thresholds.json"
    cal = {k: Thresholds.from_dict(v) for k, v in json.loads(thr.read_text()).items()} if thr.exists() else None
    A = load_all(cfg, V2_DIR, MODEL_ROOT, adapter=MODEL_ROOT / "lora_sft")
    texts = hp.biased_text.tolist() + hp.neutral_text.tolist()
    variants = {"final(default thresholds, occlusion spans)": {"span_method": "occlusion"},
                "default thresholds, ig spans": {"span_method": "ig"},
                "default thresholds, no spans": {"policy_spans": False},
                "no_verifier(accept_first), occlusion spans": {"accept_all": True, "span_method": "occlusion"}}
    if cal:
        variants["calibrated thresholds, occlusion spans"] = {"thresholds": cal, "span_method": "occlusion"}
    ev_default = build_components(cfg, A, V2_DIR)[0].verifiers
    rows, pres = [], {}
    for name, comp_kw in variants.items():
        comp, sf, vf = build_components(cfg, A, V2_DIR, **comp_kw)
        reps = [Orchestrator(comp, Policy()).audit_segment(i, t) for i, t in enumerate(texts)]
        for i, r in enumerate(reps):
            acc = r.status == "revised_verified" or (name.startswith("no_verifier") and bool(r.revision))
            row = {"variant": name, "item": i, "is_biased_input": i < len(hp), "domain": r.domain, "status": r.status,
                   "flagged": bool(r.detection and r.detection.score >= 0.4), "attempts": r.attempts, "accepted": acc}
            if acc and r.domain == "news":
                p0, p1 = float(vf["news"]([r.text])[0]), float(vf["news"]([r.revision])[0])
                q0, q1 = float(sf["news"]([r.text])[0]), float(sf["news"]([r.revision])[0])
                v = ev_default["news"].verify(r.text, r.revision)
                row.update(verifier_drop=p0 - p1, reward_rev=q1, reward_drop=q0 - q1, default_panel_pass=v.passed,
                           contradiction=v.scores.get("contradiction"), similarity=v.scores.get("similarity"))
            rows.append(row)
        d = pd.DataFrame([x for x in rows if x["variant"] == name])
        a = d[d.accepted & (d.domain == "news")]
        pres[name] = {"n_inputs": len(d), "n_flagged": int(d.flagged.sum()), "auto_accepted": int(d.accepted.sum()),
                      "sent_to_human": int((d.status == "needs_human").sum()),
                      "accepted_biased_inputs": int((d.accepted & d.is_biased_input).sum()),
                      "accepted_neutral_inputs": int((d.accepted & ~d.is_biased_input).sum()),
                      **({"verifier_drop": float(a.verifier_drop.mean()), "contradiction_rate": float((a.contradiction > .5).mean()),
                          "default_panel_pass_rate": float(a.default_panel_pass.mean()), "similarity": float(a.similarity.mean())} if len(a) else {})}
    pdf = pd.DataFrame(rows)
    pdf.to_csv(RESULTS_DIR / "final_pipeline_items.csv", index=False)
    res["pipeline"] = pres

    # ---- verifier risk-coverage: revisions without a verifier, accepted in order of verifier confidence (bias drop).
    # 'bad' is judged by signals the verifier does NOT use: the reward detector still says biased, or NLI contradiction.
    nv_rows = pdf[(pdf.variant.str.startswith("no_verifier")) & pdf.accepted & (pdf.domain == "news")].copy()
    if len(nv_rows):
        nv_rows["bad"] = (nv_rows.reward_rev >= 0.5) | (nv_rows.contradiction > 0.5)
        srt = nv_rows.sort_values("verifier_drop", ascending=False).bad.values
        cov = np.arange(1, len(srt) + 1) / len(srt)
        risk = np.cumsum(srt) / np.arange(1, len(srt) + 1)
        res["verifier_risk_coverage"] = {"n": int(len(srt)), "risk_at_full_coverage": float(srt.mean()),
                                         "aurc": float(np.sum(np.diff(cov) * (risk[1:] + risk[:-1]) / 2)), "curve": [{"coverage": float(c), "risk": float(r)} for c, r in zip(cov[::max(1, len(cov) // 20)], risk[::max(1, len(cov) // 20)])],
                                         "bad_definition": "reward-detector score of revision >= 0.5 or NLI contradiction > 0.5"}
    return res


# ---------------------------------------------------------------- legal on held-out clauses (once)
@timed("legal_final")
def stage_legal_final(cfg):
    from ..revise.llm import load_lm, make_prompt
    from ..revise.evaluate import evaluate_revisions, item_frame
    from ..agents.factory import explain_spans, score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    from ..verify.panel import VerifierPanel
    M, R = cfg["models"], cfg["revise"]
    c = _csv("legal_claudette.csv")
    te = c[(c.split == "val") & (c[[f"y_{j}" for j in range(8)]].sum(1) > 0)].head(cfg["final"].get("legal_n", 250)).copy()
    ld, lv = Detector(MODEL_ROOT / "legal_reward" / "seed0" / "best"), Detector(MODEL_ROOT / "legal_verifier" / "seed0" / "best")
    rd, vd = score_fn(ld, "multilabel"), score_fn(lv, "multilabel")
    Pr = np.asarray(ld.proba(te.text.tolist()))
    cats = [[CATEGORIES[j] for j in range(8) if p[j] > 0.5] or [CATEGORIES[int(np.argmax(p))]] for p in Pr]
    sp = [explain_spans(ld.model, ld.tok, t, 3, method="occlusion") for t in te.text]
    mnt = cfg.get("legal_v2", {}).get("max_new_tokens", 192)
    p_v2 = [make_prompt(t, s, "legal", categories=k) for t, s, k in zip(te.text, sp, cats)]
    p_v1 = [make_prompt(t, s, "legal") for t, s in zip(te.text, sp)]
    lm, tok = load_lm(M["lm"], adapter_dir=MODEL_ROOT / "lora_sft", load_4bit=R.get("load_4bit", False))
    outs = {"final_sft_adapter_category_prompt": _gen(lm, tok, p_v2, mnt), "sft_adapter_plain_prompt": _gen(lm, tok, p_v1, mnt)}
    with lm.disable_adapter():
        outs["base_llm_category_prompt"] = _gen(lm, tok, p_v2, mnt)
    del lm; torch.cuda.empty_cache()
    emb, nli, flu = Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])
    panel = VerifierPanel("legal", lambda t: float(vd([t])[0]), nli, emb, flu)
    res = {"n": len(te), "split": "CLAUDETTE validation (held out from all rewriting work)"}
    items = {k: {} for k in outs}
    for k, v in outs.items():
        res[k] = evaluate_revisions(te.text.tolist(), v, None, rd, vd, emb, nli, flu, panel, "legal", items=items[k])
    pd.DataFrame({"original": te.text.values, "predicted_categories": list(map(json.dumps, cats)), **outs}).to_csv(RESULTS_DIR / "legal_final_outputs.csv", index=False)
    item_frame(items).to_csv(RESULTS_DIR / "legal_final_item_scores.csv", index=False)
    return res


# ---------------------------------------------------------------- router hard cases (CPU)
@timed("router_hard")
def stage_router_hard(cfg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from ..agents.factory import EmbeddingRouter
    from ..verify.components import Embedder
    r = _csv("router.csv")
    tr, te = r[r.split == "train"], r[r.split == "test"]
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tr.text)
    clf = LogisticRegression(max_iter=2000).fit(tf.transform(tr.text), tr.y)
    emb = Embedder(cfg["models"]["embedder"])
    er = EmbeddingRouter(emb, V2_DIR / "router.csv", min_conf=0.7)
    # hard cases, selected by fixed keyword rules from TEST splits only (no hand-picking)
    babe, wnc = _csv("news_babe.csv"), _csv("news_wnc_pairs.csv")
    news_pool = pd.concat([babe[babe.split == "test"].text, wnc[wnc.split == "test"].biased_text], ignore_index=True)
    low = news_pool.str.lower()
    news_legal = news_pool[low.apply(lambda s: any(k in s for k in LEGAL_TOPIC))].drop_duplicates()
    cl = _csv("legal_claudette.csv")
    lp = cl[cl.split == "test"].text
    lpl = lp.str.lower()
    plain_legal = lp[~lpl.apply(lambda s: any(k in s for k in LEGALESE)) & (lp.str.split().str.len() <= 40)].drop_duplicates()
    n = cfg.get("router_hard", {}).get("n_per_set", 300)
    sets = {"router_test (standard)": (te.text.tolist(), te.y.tolist()),
            "news_about_legal_topics": (news_legal.sample(min(n, len(news_legal)), random_state=0).tolist(), None),
            "plain_language_legal": (plain_legal.sample(min(n, len(plain_legal)), random_state=0).tolist(), None)}
    sets["news_about_legal_topics"] = (sets["news_about_legal_topics"][0], [0] * len(sets["news_about_legal_topics"][0]))
    sets["plain_language_legal"] = (sets["plain_language_legal"][0], [1] * len(sets["plain_language_legal"][0]))
    res = {"selection_rules": {"news_about_legal_topics": list(LEGAL_TOPIC), "plain_language_legal_excludes": list(LEGALESE), "max_words": 40},
           "pool_sizes": {"news_about_legal_topics": int(len(news_legal)), "plain_language_legal": int(len(plain_legal))}}
    for name, (X, y) in sets.items():
        y = np.asarray(y)
        pt = clf.predict(tf.transform(X))
        out = [er(t) for t in X]
        dom = np.array([1 if d == "legal" else (0 if d == "news" else -1) for d, _ in out])
        decided = dom >= 0
        res[name] = {"n": int(len(X)), "tfidf_accuracy": float((pt == y).mean()),
                     "embedding_router_unsure_rate": float((~decided).mean()),
                     "embedding_router_accuracy_on_decided": float((dom[decided] == y[decided]).mean()) if decided.any() else None,
                     "embedding_router_wrong_and_confident_rate": float((decided & (dom != y)).mean())}
    return res


STAGES_V3 = {"heldout_build": stage_heldout_build, "sft_seeds": stage_sft_seeds, "dpo_final": stage_dpo_final,
             "final_heldout": stage_final_heldout, "legal_final": stage_legal_final, "router_hard": stage_router_hard}
