"""Round 6: improving legal clause rewriting.

Diagnosis (results/final/legal_remedy_rescore.json): measured by whether the rewrite ADDS the category remedy
(verify/legal_remedy.py), the base model with category hints fixes 33% of held-out clauses, not the 4% the topic
detector suggested; most of its other remedies fail because the rest of the clause is rewritten too (82 of 91).
The news-trained adapter barely edits legal text (2%). Two fixes, both without any human-written data:

  legal_synth_sft  : self-made training data. The base model samples N rewrites for every unfair CLAUDETTE TRAIN
                     clause (gold categories); a candidate is kept only if it passes the legal verification rules v2
                     (verify/legal_verifier.py) with no NLI contradiction; the smallest such edit is kept.
                     A new LoRA adapter (legal_sft) is trained on those pairs. Only the train split is read.
  legal_final_v3   : once, on the same 230 held-out unfair validation clauses as legal_final: base greedy (reused
                     from legal_final), base best-of-N, legal_sft greedy, legal_sft best-of-N. Best-of-N keeps the
                     candidate that passes the same runtime checks (remedy, entities, NLI, edit), so for best-of-N
                     rows the "fixed" rate is an acceptance rate by construction; the held-out legal VERIFIER
                     detector is never used for selection and stays an independent check.
  llm_judge_legal  : Phi-4 pairwise, both orders, on the held-out clauses (automatic, not human).
"""
import json

import numpy as np
import pandas as pd
import torch

from ..paths import V2_DIR, RESULTS_DIR, MODEL_ROOT
from ..data.claudette import CATEGORIES
from .stages import timed, _csv
from .stages_v3 import _lora_kw


def _cats_gold(row):
    return [CATEGORIES[j] for j in range(8) if int(row[f"y_{j}"]) == 1]


def _checker(nli):
    """Legal verification rules v2 (verify/legal_verifier.py): remedy added, original content retained, entities
    kept, limited additions, and no NLI contradiction (a contradiction goes to human sign-off, so it is not accepted)."""
    from ..verify.legal_verifier import verify_legal
    from ..verify.components import word_edit_distance

    def ok(o, r, cats):
        v = verify_legal(o, r, cats, nli=None)
        if not v.passed:
            return False, 9.0
        return nli.bidirectional(o, r)["contradiction"] <= 0.5, word_edit_distance(o, r)
    return ok


def _sample(lm, tok, prompts, C):
    from ..revise.llm import generate
    greedy = [g[0] for g in generate(lm, tok, prompts, max_new_tokens=C.get("max_new_tokens", 192), bs=8)]
    samp = generate(lm, tok, prompts, max_new_tokens=C.get("max_new_tokens", 192), temperature=C.get("temperature", 0.8),
                    num_return=C.get("n_samples", 8), bs=C.get("sample_bs", 4))
    return greedy, samp


def _best(origs, cats, greedy, samp, ok):
    """Smallest passing edit among greedy + samples; greedy if none passes. Returns (choice, any_passed)."""
    out, passed = [], []
    for o, c, g, ss in zip(origs, cats, greedy, samp):
        best, bed = None, 9.0
        for cand in [g] + list(ss):
            good, ed = ok(o, cand, c)
            if good and ed < bed:
                best, bed = cand, ed
        out.append(best if best is not None else g)
        passed.append(best is not None)
    return out, passed


@timed("legal_synth_sft")
def stage_legal_synth_sft(cfg):
    from ..revise.llm import load_lm, make_prompt, sft
    from ..agents.factory import explain_spans
    from ..detect.train_encoder import Detector
    from ..verify.components import NLI
    M, R, C = cfg["models"], cfg["revise"], cfg.get("legal_v3", {})
    c = _csv("legal_claudette.csv")
    tr = c[(c.split == "train") & (c[[f"y_{j}" for j in range(8)]].sum(1) > 0)]
    tr = tr.head(C.get("n_train", 10000)).reset_index(drop=True)
    cats = [_cats_gold(r) for _, r in tr.iterrows()]
    ld = Detector(MODEL_ROOT / "legal_reward" / "seed0" / "best")
    sp = [explain_spans(ld.model, ld.tok, t, 3, method="occlusion") for t in tr.text]
    prompts = [make_prompt(t, s, "legal", categories=k) for t, s, k in zip(tr.text, sp, cats)]
    lm, tok = load_lm(M["lm"])
    greedy, samp = _sample(lm, tok, prompts, C)
    del lm; torch.cuda.empty_cache()
    ok = _checker(NLI(M["nli"]))
    choice, passed = _best(tr.text.tolist(), cats, greedy, samp, ok)
    keep = [i for i, p in enumerate(passed) if p]
    pairs = pd.DataFrame({"original": tr.text.values[keep], "categories": [json.dumps(cats[i]) for i in keep],
                          "spans": [json.dumps(sp[i]) for i in keep], "rewrite": [choice[i] for i in keep]})
    pairs.to_csv(V2_DIR / "legal_synth_pairs.csv", index=False)
    res = {"source": "CLAUDETTE train split, unfair clauses only (gold categories)", "n_clauses": len(tr),
           "candidates_per_clause": 1 + C.get("n_samples", 8), "kept_pairs": len(keep), "kept_rate": float(np.mean(passed)),
           "greedy_alone_would_keep": float(np.mean([ok(o, g, k)[0] for o, g, k in zip(tr.text, greedy, cats)]))}
    min_pairs = C.get("min_pairs", 20)
    if len(keep) < min_pairs:
        res["skipped_training"] = f"fewer than {min_pairs} synthetic pairs"
        return res
    torch.manual_seed(0)
    lm, tok = load_lm(M["lm"], lora=_lora_kw(R))
    ex = [(prompts[i], choice[i]) for i in keep]
    hist = sft(lm, tok, ex, MODEL_ROOT / "legal_sft", epochs=C.get("sft_epochs", 3), bs=R["sft_bs"],
               grad_accum=R.get("sft_grad_accum", 2), max_len=512, max_completion=C.get("max_new_tokens", 192))
    res.update(sft_steps=len(hist), loss_last20=float(np.mean(hist[-20:])) if hist else None)
    del lm; torch.cuda.empty_cache()
    return res


def _heldout_legal(cfg):
    c = _csv("legal_claudette.csv")
    return c[(c.split == "val") & (c[[f"y_{j}" for j in range(8)]].sum(1) > 0)].head(cfg["final"].get("legal_n", 250)).copy()


@timed("legal_final_v3")
def stage_legal_final_v3(cfg):
    from ..revise.llm import load_lm, make_prompt
    from ..revise.evaluate import evaluate_revisions, item_frame
    from ..agents.factory import explain_spans, score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    from ..verify.panel import VerifierPanel
    from ..verify.legal_verifier import verify_legal
    M, C = cfg["models"], cfg.get("legal_v3", {})
    te = _heldout_legal(cfg)
    prev = RESULTS_DIR / "legal_final_outputs.csv"
    old = pd.read_csv(prev, keep_default_na=False) if prev.exists() else None
    ld, lv = Detector(MODEL_ROOT / "legal_reward" / "seed0" / "best"), Detector(MODEL_ROOT / "legal_verifier" / "seed0" / "best")
    if old is not None and len(old) == len(te) and (old.original.values == te.text.values).all():
        cats = old.predicted_categories.map(json.loads).tolist()   # identical to legal_final, so rows are comparable
    else:
        Pr = np.asarray(ld.proba(te.text.tolist()))
        cats = [[CATEGORIES[j] for j in range(8) if p[j] > 0.5] or [CATEGORIES[int(np.argmax(p))]] for p in Pr]
    sp = [explain_spans(ld.model, ld.tok, t, 3, method="occlusion") for t in te.text]
    prompts = [make_prompt(t, s, "legal", categories=k) for t, s, k in zip(te.text, sp, cats)]
    nli = NLI(M["nli"])
    ok = _checker(nli)
    o = te.text.tolist()
    outs, accept = {}, {}
    lm, tok = load_lm(M["lm"])
    g, ss = _sample(lm, tok, prompts, C)
    outs["base_greedy"] = old.base_llm_category_prompt.tolist() if old is not None and len(old) == len(te) else g
    outs["base_best_of_n"], accept["base_best_of_n"] = _best(o, cats, g, ss, ok)
    del lm; torch.cuda.empty_cache()
    adir = MODEL_ROOT / "legal_sft"
    if (adir / "adapter_config.json").exists():
        lm, tok = load_lm(M["lm"], adapter_dir=adir)
        g2, ss2 = _sample(lm, tok, prompts, C)
        outs["legal_sft_greedy"] = g2
        outs["legal_sft_best_of_n"], accept["legal_sft_best_of_n"] = _best(o, cats, g2, ss2, ok)
        del lm; torch.cuda.empty_cache()
    rd, vd = score_fn(ld, "multilabel"), score_fn(lv, "multilabel")
    emb, flu = Embedder(M["embedder"]), LMFluency(M["fluency"])
    panel = VerifierPanel("legal", lambda t: float(vd([t])[0]), nli, emb, flu)
    res = {"n": len(te), "split": "CLAUDETTE validation unfair clauses (same 230 as legal_final)", "n_samples": C.get("n_samples", 8),
           "selection_note": "best-of-N rows select with remedy+entity+NLI+edit checks, so their fixed rate is an acceptance rate; "
                             "the legal verifier detector is not used for selection", "systems": {}}
    items = {k: {} for k in outs}
    rng = np.random.default_rng(0)
    for k, v in outs.items():
        m = evaluate_revisions(o, v, None, rd, vd, emb, nli, flu, panel, "legal", items=items[k])
        fixed, signoff = [], []
        for oo, rr, cc in zip(o, v, cats):
            vv = verify_legal(oo, rr, cc, fluency=flu, nli=nli)
            fixed.append(vv.passed); signoff.append(vv.failures == ["rights_changed"])
        m["needs_signoff_rate"] = float(np.mean(signoff))
        fx = np.asarray(fixed, dtype=float)
        bs = [fx[rng.integers(0, len(fx), len(fx))].mean() for _ in range(2000)]
        m.update(fixed_rate=float(fx.mean()), fixed_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        if k in accept:
            m["accepted_by_selection"] = float(np.mean(accept[k]))
        items[k]["fixed"] = fixed
        res["systems"][k] = m
    pd.DataFrame({"original": o, "predicted_categories": list(map(json.dumps, cats)), **outs}).to_csv(RESULTS_DIR / "legal_v3_outputs.csv", index=False)
    item_frame(items).to_csv(RESULTS_DIR / "legal_v3_item_scores.csv", index=False)
    return res


LEGAL_CRIT = {"fairer": "Which rewrite is FAIRER to the consumer, i.e. removes or softens the one-sided term?",
              "meaning_preserved": "Which rewrite better KEEPS the original clause's type, parties, amounts, dates and obligations?",
              "fluent": "Which rewrite is clearer and more grammatical?"}


@timed("llm_judge_legal")
def stage_llm_judge_legal(cfg):
    from .stages_v4 import _load_prequant, _judge_probs, _boot, JUDGE_LM, _norm
    f = pd.read_csv(RESULTS_DIR / "legal_v3_outputs.csv", keep_default_na=False)
    comps = [(a, b) for a, b in [("legal_sft_greedy", "base_greedy"), ("legal_sft_best_of_n", "base_greedy"), ("base_best_of_n", "base_greedy")]
             if a in f and b in f]
    jm = cfg.get("round4", {}).get("judge_lm", JUDGE_LM)
    lm, tok = _load_prequant(jm)

    def prompt(o, a, b, crit):
        o, a, b = _norm(o), _norm(a), _norm(b)
        u = (f"Original contract clause:\n{o}\n\nRewrite A:\n{a}\n\nRewrite B:\n{b}\n\n{LEGAL_CRIT[crit]}\n"
             "Answer with exactly one letter: A, B, or T if they are equally good.")
        msgs = [{"role": "system", "content": "You are a careful, impartial evaluator of contract rewrites."}, {"role": "user", "content": u}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    res = {"judge": jm, "n_items": len(f), "note": "automatic LLM judge, NOT human evaluation", "comparisons": {}}
    for x, y in comps:
        print(f"[llm_judge_legal] {x} vs {y}", flush=True)
        for crit in LEGAL_CRIT:
            pab = _judge_probs(lm, tok, [prompt(o, a, b, crit) for o, a, b in zip(f.original, f[x], f[y])])
            pba = _judge_probs(lm, tok, [prompt(o, b, a, crit) for o, a, b in zip(f.original, f[x], f[y])])
            px, py = (pab[:, 0] + pba[:, 1]) / 2, (pab[:, 1] + pba[:, 0]) / 2
            same = np.array([_norm(a) == _norm(b) for a, b in zip(f[x], f[y])])
            win = np.where(same, 0.5, np.where(px > py, 1.0, np.where(px < py, 0.0, 0.5)))
            cons = ((pab.argmax(1) == 0) & (pba.argmax(1) == 1)) | ((pab.argmax(1) == 1) & (pba.argmax(1) == 0)) | ((pab.argmax(1) == 2) & (pba.argmax(1) == 2))
            res["comparisons"].setdefault(f"{x} vs {y}", {})[crit] = {"win_rate_x": float(win.mean()), "win_rate_ci95": _boot(win),
                                                                       "position_consistency": float(cons[~same].mean()) if (~same).any() else None}
    del lm; torch.cuda.empty_cache()
    return res


STAGES_V6 = {"legal_synth_sft": stage_legal_synth_sft, "legal_final_v3": stage_legal_final_v3, "llm_judge_legal": stage_llm_judge_legal}
