"""Round 4: comparison with prior work and an automatic judge (no human ratings are collected in this project).

  strong_llm_heldout : a 7B instruction-tuned LLM (Qwen2.5-7B-Instruct, 4-bit), zero-shot and 3-shot, on the same
                       500 held-out WNC pairs as final_heldout, scored with the same metrics (per-item scores kept)
  wnc_official       : the OFFICIAL WNC word-level test split (biased.word.test, 1,000 pairs; Pryzant et al., 2020).
                       No stage before this one has read it: all our WNC data comes from biased.word.train. Scored with
                       Pryzant et al.'s metrics (BLEU and exact-match accuracy on BERT-tokenized text) so the published
                       MODULAR / CONCURRENT rows can be compared directly; source copy (published BLEU 91.33) checks
                       that our BLEU implementation matches theirs.
  llm_judge          : blinded pairwise judge from a different model family than every rewriter (Phi-4, 4-bit) on the
                       held-out pairs, both A/B orders, three criteria. Validated by position consistency and two
                       sanity checks with known answers. Labelled everywhere as an automatic judge, not human evaluation.
"""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..paths import V2_DIR, RESULTS_DIR, MODEL_ROOT, DATA_ROOT
from .stages import timed, _csv
from .stages_v3 import _gen

STRONG_LM = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"   # pre-quantized copy of Qwen/Qwen2.5-7B-Instruct (smaller download)
JUDGE_LM = "unsloth/phi-4-bnb-4bit"                  # pre-quantized copy of microsoft/phi-4
FINAL_SYSTEM = "lora_sft_occ_seed0"
SYS_MSG = "You rewrite text to remove subjective or one-sided bias. Reply with the rewritten sentence only."
CACHE = "/kaggle/tmp/hf" if Path("/kaggle/tmp").exists() else None


def _load_prequant(name):
    import gc
    from transformers import AutoModelForCausalLM, AutoTokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()   # a previous stage's model may still hold GPU memory (llm_judge_legal OOM in g22)
    tok = AutoTokenizer.from_pretrained(name, cache_dir=CACHE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side, tok.truncation_side = "left", "left"
    # The pre-quantized checkpoints compute in bfloat16, which a T4 has no hardware support for: every matmul is
    # emulated and a Phi-4 judge pass ran for 7+ hours. float16 is native on the T4, so load and compute in it.
    m = AutoModelForCausalLM.from_pretrained(name, device_map={"": 0} if torch.cuda.is_available() else None, cache_dir=CACHE,
                                             torch_dtype=torch.float16)
    for mod in m.modules():
        if hasattr(mod, "compute_dtype"):
            mod.compute_dtype = torch.float16
    return m.eval(), tok


def _chat_prompts(tok, texts, shots=()):
    from ..revise.llm import make_prompt
    out = []
    for t in texts:
        msgs = [{"role": "system", "content": SYS_MSG}]
        for b, n in shots:
            msgs += [{"role": "user", "content": make_prompt(b)}, {"role": "assistant", "content": n}]
        msgs.append({"role": "user", "content": make_prompt(t)})
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def _shots(k=3, seed=0):
    w = _csv("news_wnc_pairs.csv")
    w = w[(w.split == "train") & (w.biased_text.str.split().str.len() < 30)].sample(k, random_state=seed)
    return list(zip(w.biased_text, w.neutral_text))


def _strong_outputs(cfg, texts, max_new_tokens=96):
    lm, tok = _load_prequant(cfg.get("round4", {}).get("strong_lm", STRONG_LM))
    shots = _shots()
    o = {"qwen7b_zeroshot": _gen(lm, tok, _chat_prompts(tok, texts), max_new_tokens),
         "qwen7b_3shot": _gen(lm, tok, _chat_prompts(tok, texts, shots), max_new_tokens)}
    del lm; torch.cuda.empty_cache()
    return o, shots


def _scorers(cfg):
    from ..agents.factory import score_fn
    from ..detect.train_encoder import Detector
    from ..verify.components import Embedder, NLI, LMFluency
    M = cfg["models"]
    nd, nv = Detector(MODEL_ROOT / "news_reward" / "seed0" / "best"), Detector(MODEL_ROOT / "news_verifier" / "seed0" / "best")
    return nd, score_fn(nd, "binary"), score_fn(nv, "binary"), Embedder(M["embedder"]), NLI(M["nli"]), LMFluency(M["fluency"])


# ---------------------------------------------------------------- strong LLM on the held-out slice
@timed("strong_llm_heldout")
def stage_strong_llm_heldout(cfg):
    from ..revise.evaluate import evaluate_revisions, item_frame
    H = _csv("news_wnc_heldout.csv")
    hr = H[H.heldout_part == "rewrite"]
    o, g = hr.biased_text.tolist(), hr.neutral_text.tolist()
    outs, shots = _strong_outputs(cfg, o)
    _, rd, vd, emb, nli, flu = _scorers(cfg)
    res = {"model": cfg.get("round4", {}).get("strong_lm", STRONG_LM), "n": len(o), "shots_from": "WNC train split (data v2)", "shots": shots, "systems": {}}
    items = {k: {} for k in outs}
    for k, v in outs.items():
        res["systems"][k] = evaluate_revisions(o, v, g, rd, vd, emb, nli, flu, domain="news", items=items[k])
    pd.DataFrame({"orig": o, "gold": g, **outs}).to_csv(RESULTS_DIR / "strong_llm_heldout_outputs.csv", index=False)
    item_frame(items).to_csv(RESULTS_DIR / "strong_llm_heldout_item_scores.csv", index=False)
    return res


# ---------------------------------------------------------------- official WNC test (Pryzant et al. 2020 protocol)
PRYZANT_TABLE4 = {"source_copy": (91.33, 0.00), "detector_delete_biased_word": (92.43, 38.19), "seq2seq": (89.03, 23.93),
                  "transformer": (86.40, 24.34), "MODULAR": (93.52, 45.80), "CONCURRENT": (93.94, 44.87), "target_copy": (100.0, 100.0)}


def _read_wnc_test(raw_dir):
    from ..data.wnc import find_wnc_file
    from ..data.common import clean_text
    rows = []
    with open(find_wnc_file(raw_dir, "biased.word.test"), encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 5:
                rows.append({"revision_id": p[0], "pre_tok": p[1], "post_tok": p[2], "biased_text": clean_text(p[3]), "neutral_text": clean_text(p[4])})
    return pd.DataFrame(rows)


def _pryzant_metrics(hyp_tok, ref_tok):
    """BLEU on tokenized text (no further tokenization) and exact-match accuracy, as in Pryzant et al. (2020)."""
    import sacrebleu
    hyp_tok, ref_tok = list(hyp_tok), list(ref_tok)
    sent = [sacrebleu.sentence_bleu(h, [r], tokenize="none").score for h, r in zip(hyp_tok, ref_tok)]
    acc = [float(h.split() == r.split()) for h, r in zip(hyp_tok, ref_tok)]
    return {"bleu_corpus": float(sacrebleu.corpus_bleu(hyp_tok, [ref_tok], tokenize="none").score),
            "bleu_sentence_mean": float(np.mean(sent)), "accuracy": 100 * float(np.mean(acc))}, sent, acc


def _boot(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


@timed("wnc_official")
def stage_wnc_official(cfg):
    from transformers import BertTokenizer
    from ..revise.llm import load_lm, make_prompt
    from ..revise.baselines import delete_flagged
    from ..revise.evaluate import evaluate_revisions, item_frame
    from ..agents.factory import explain_spans
    M, R = cfg["models"], cfg["revise"]
    te = _read_wnc_test(DATA_ROOT)
    n_cap = cfg.get("round4", {}).get("wnc_official_n")
    if n_cap:
        te = te.head(n_cap)
    used = _csv("news_wnc_pairs.csv")
    used_txt = set(used.biased_text) | set(used.neutral_text)
    btok = BertTokenizer.from_pretrained("bert-base-uncased")
    tokz = lambda s: " ".join(btok.tokenize(s))
    res = {"n": len(te), "file": "biased.word.test", "overlap_with_our_training_texts": int(te.biased_text.isin(used_txt).sum()),
           "tokenizer_match_rate_pre": float(np.mean([tokz(t) == p for t, p in zip(te.biased_text, te.pre_tok)])),
           "published_pryzant_2020_table4_bleu_acc": PRYZANT_TABLE4, "systems": {}}
    o, g = te.biased_text.tolist(), te.neutral_text.tolist()
    nd, rd, vd, emb, nli, flu = _scorers(cfg)
    sp = [explain_spans(nd.model, nd.tok, t, R["span_k"], method="occlusion") for t in o]
    mnt = 160
    outs = {"source_copy": o, "target_copy": g, "delete_occ_spans": [delete_flagged(t, s) for t, s in zip(o, sp)]}
    strong, _ = _strong_outputs(cfg, o, mnt)  # first, so a 4-bit loading problem fails fast
    for s in cfg["final"]["seeds"]:
        adir = MODEL_ROOT / ("lora_sft" if s == 0 else f"lora_sft_seed{s}")
        lm, tok = load_lm(M["lm"], adapter_dir=adir, load_4bit=R.get("load_4bit", False))
        outs[f"lora_sft_occ_seed{s}"] = _gen(lm, tok, [make_prompt(t, x) for t, x in zip(o, sp)], mnt)
        if s == 0:
            outs["lora_sft_nospans_seed0"] = _gen(lm, tok, [make_prompt(t) for t in o], mnt)
            with lm.disable_adapter():
                outs["llm_prompted_nospans"] = _gen(lm, tok, [make_prompt(t) for t in o], mnt)
        del lm; torch.cuda.empty_cache()
    outs.update(strong)
    ref_tok = te.post_tok.tolist()
    # use the released tokenization for the copy rows so they reproduce the published calibration rows exactly
    pre_tok = te.pre_tok.tolist()
    items = {k: {} for k in outs}
    per = {}
    for k, v in outs.items():
        hyp = pre_tok if k == "source_copy" else (ref_tok if k == "target_copy" else [tokz(x) for x in v])
        m, sent, acc = _pryzant_metrics(hyp, ref_tok)
        m["accuracy_ci95"] = [100 * x for x in _boot(acc)]
        m["bleu_sentence_ci95"] = _boot(sent)
        if k not in ("source_copy", "target_copy"):
            m.update(evaluate_revisions(o, v, g, rd, vd, emb, nli, flu, domain="news", items=items[k]))
            items[k]["exact_match"], items[k]["sentence_bleu_tok"] = acc, sent
        res["systems"][k] = m
        per[k] = acc
    # paired bootstrap: final system vs each comparison, accuracy
    fs = np.asarray(per["lora_sft_occ_seed0"])
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(fs), len(fs)) for _ in range(2000)]
    res["paired_accuracy_diff_vs_final"] = {}
    for k in per:
        if k in ("lora_sft_occ_seed0", "target_copy"):
            continue
        d = fs - np.asarray(per[k])
        b = [100 * d[i].mean() for i in idx]
        res["paired_accuracy_diff_vs_final"][k] = {"diff": 100 * float(d.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    seeds = [res["systems"][f"lora_sft_occ_seed{s}"] for s in cfg["final"]["seeds"]]
    res["lora_sft_occ_3seed"] = {k: {"mean": float(np.mean([x[k] for x in seeds])), "std": float(np.std([x[k] for x in seeds]))}
                                 for k in ("bleu_corpus", "bleu_sentence_mean", "accuracy", "bias_drop_verifier_detector")}
    res["bleu_calibration"] = ("source_copy must reproduce the published 91.33 for whichever BLEU variant matches "
                               "Pryzant et al.; report only that variant")
    pd.DataFrame({"orig": o, "gold": g, **{k: v for k, v in outs.items() if k not in ("source_copy", "target_copy")}}).to_csv(
        RESULTS_DIR / "wnc_official_outputs.csv", index=False)
    item_frame({k: v for k, v in items.items() if v}).to_csv(RESULTS_DIR / "wnc_official_item_scores.csv", index=False)
    return res


# ---------------------------------------------------------------- automatic pairwise judge
CRIT_Q = {"less_biased": "Which rewrite is LESS biased, i.e. more neutral, balanced and free of loaded or one-sided wording?",
          "meaning_preserved": "Which rewrite better PRESERVES THE MEANING of the original: same facts, people, numbers and claims?",
          "fluent": "Which rewrite is more FLUENT and grammatical?"}


def _norm(t):
    """Same surface form for every text the judge sees. WNC is lower-cased with tokenizer spacing; LLM rewrites are
    cased and detokenised. A 12-item test showed the judge preferring polished 7B text even over rewrites identical to
    the human edit, so casing, quotes and spacing are normalised before judging."""
    import re
    t = str(t).lower().replace("``", '"').replace("''", '"')
    t = t.replace("“", '"').replace("”", '"').replace("’", "'")
    t = re.sub(r"\s+([.,;:!?)])", r"\1", t)
    t = re.sub(r"([(])\s+", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def _judge_prompt(tok, orig, a, b, crit):
    orig, a, b = _norm(orig), _norm(a), _norm(b)
    u = (f"Original sentence:\n{orig}\n\nRewrite A:\n{a}\n\nRewrite B:\n{b}\n\n{CRIT_Q[crit]}\n"
         "Answer with exactly one letter: A, B, or T if they are equally good.")
    msgs = [{"role": "system", "content": "You are a careful, impartial evaluator of text rewrites."}, {"role": "user", "content": u}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _judge_probs(lm, tok, prompts, bs=8):
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B", "T")]
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
        lg = lm(**enc).logits[:, -1, :].float()
        out.append(torch.softmax(lg[:, ids], -1).cpu().numpy())
    return np.concatenate(out)


@timed("llm_judge")
def stage_llm_judge(cfg):
    J = cfg.get("round4", {})
    f = pd.read_csv(RESULTS_DIR / "final_heldout_outputs.csv", keep_default_na=False)
    s = RESULTS_DIR / "strong_llm_heldout_outputs.csv"
    if s.exists():
        f = f.join(pd.read_csv(s, keep_default_na=False)[["qwen7b_zeroshot", "qwen7b_3shot"]])
    f = f.head(J.get("judge_n", 300))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(f))
    f = f.assign(shuffled_gold=f.gold.values[perm], shuffled_ok=perm != np.arange(len(f)))
    comps = [(FINAL_SYSTEM, "gold"), (FINAL_SYSTEM, "llm_prompted_nospans"), (FINAL_SYSTEM, "lora_sft_nospans_seed0"),
             (FINAL_SYSTEM, "qwen7b_3shot"), (FINAL_SYSTEM, "qwen7b_zeroshot"),
             ("gold", "qwen7b_3shot"), ("gold", "qwen7b_zeroshot")]   # reference: does the judge prefer a 7B rewrite over the human edit?
    comps = [c for c in comps if c[1] in f]
    # sanity checks with known answers: gold vs unchanged original (less_biased), gold vs another item's gold (meaning)
    checks = [("gold", "orig", "less_biased"), ("gold", "shuffled_gold", "meaning_preserved")]
    jm = cfg.get("round4", {}).get("judge_lm", JUDGE_LM)
    lm, tok = _load_prequant(jm)
    res = {"judge": jm, "n_items": len(f), "note": "automatic LLM judge, NOT human evaluation", "comparisons": {}, "sanity": {}}
    rows = []

    def run(x, y, crit, mask=None):
        d = f if mask is None else f[mask]
        p_ab = _judge_probs(lm, tok, [_judge_prompt(tok, o, a, b, crit) for o, a, b in zip(d.orig, d[x], d[y])])
        p_ba = _judge_probs(lm, tok, [_judge_prompt(tok, o, b, a, crit) for o, a, b in zip(d.orig, d[x], d[y])])
        # P(x wins) averaged over both orders; argmax decisions for consistency
        px = (p_ab[:, 0] + p_ba[:, 1]) / 2
        py = (p_ab[:, 1] + p_ba[:, 0]) / 2
        same = np.array([_norm(a) == _norm(b) for a, b in zip(d[x], d[y])])
        dec_ab, dec_ba = p_ab.argmax(1), p_ba.argmax(1)
        consistent = ((dec_ab == 0) & (dec_ba == 1)) | ((dec_ab == 1) & (dec_ba == 0)) | ((dec_ab == 2) & (dec_ba == 2))
        win = np.where(same, 0.5, np.where(px > py, 1.0, np.where(px < py, 0.0, 0.5)))
        return win, px, py, consistent, same, d.index.values

    for x, y in comps:
        print(f"[llm_judge] {x} vs {y}", flush=True)
        for crit in CRIT_Q:
            win, px, py, cons, same, ix = run(x, y, crit)
            res["comparisons"].setdefault(f"{x} vs {y}", {})[crit] = {
                "win_rate_x": float(win.mean()), "win_rate_ci95": _boot(win), "identical_outputs": int(same.sum()),
                "position_consistency": float(cons[~same].mean()) if (~same).any() else None}
            rows += [{"x": x, "y": y, "criterion": crit, "item": int(i), "win_x": float(w), "p_x": float(a), "p_y": float(b)} for i, w, a, b in zip(ix, win, px, py)]
    for x, y, crit in checks:
        win, *_, cons, same, _ = run(x, y, crit, f.shuffled_ok if y == "shuffled_gold" else None)
        res["sanity"][f"{x} vs {y} ({crit})"] = {"win_rate_x": float(win.mean()), "expected": "close to 1.0",
                                                 "position_consistency": float(cons[~same].mean()) if (~same).any() else None}
    del lm; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "llm_judge_items.csv", index=False)
    return res


# ---------------------------------------------------------------- router: more diverse legal sources (CPU)
@timed("router_sources")
def stage_router_sources(cfg):
    """Leave-one-source-out router accuracy before and after adding more legal styles to training.
    Same classifier (TF-IDF + LR) and sample sizes as the group-1 audit; nothing is tuned on held-out sources."""
    from ..audit.shortcut import acc_tfidf
    from ..data.babe import load_babe
    from ..data.cuad import load_cuad_clauses
    from ..data import extra_legal
    norm = lambda t: " ".join(str(t).lower().split())
    cl = _csv("legal_claudette.csv")
    claud_txt = set(cl.text.map(norm))
    w = _csv("news_wnc_pairs.csv")
    base = {"BABE": (load_babe(DATA_ROOT), 0), "WNC": (w.assign(text=w.biased_text), 0),
            "CUAD_clauses": (load_cuad_clauses(DATA_ROOT), 1), "CLAUDETTE": (cl, 1)}
    extra, info = {}, {}
    for name, fn in [("LEDGAR", extra_legal.load_ledgar), ("PRIVACY_POLICIES", extra_legal.load_privacy_policies),
                     ("CONSUMER_CONTRACTS", extra_legal.load_consumer_contracts)]:
        try:
            d = fn()
            before = len(d)
            d = d[~d.text.map(norm).isin(claud_txt)]
            extra[name] = (d, 1)
            info[name] = {"n": int(len(d)), "dropped_as_in_claudette": int(before - len(d)), "column": d.attrs.get("column"),
                          "median_words": int(d.text.str.split().str.len().median()), "example": d.text.iloc[0][:200]}
        except Exception as e:
            info[name] = {"error": repr(e)[:300]}
    n_cap = cfg.get("round4", {}).get("router_n_per_source", 1500)

    def loso(srcs):
        out = {}
        for held in srcs:
            te = srcs[held][0].sample(min(n_cap, len(srcs[held][0])), random_state=0).assign(y=srcs[held][1])
            parts = [v.sample(min(n_cap, len(v)), random_state=0).assign(y=y) for k, (v, y) in srcs.items() if k != held]
            tr = pd.concat([p[["text", "y"]] for p in parts], ignore_index=True)
            out[held] = acc_tfidf(tr, te[["text", "y"]]) if tr.y.nunique() == 2 else None
        return out

    res = {"classifier": "TF-IDF (1-2 grams) + logistic regression, as in the group-1 shortcut audit",
           "n_per_source_cap": n_cap, "new_sources": info,
           "loso_original_4_sources": loso(base), "loso_with_new_sources": loso({**base, **extra})}
    # the new sources' own held-out results show whether they are learnable from the rest
    return res


STAGES_V4 = {"router_sources": stage_router_sources, "strong_llm_heldout": stage_strong_llm_heldout, "wnc_official": stage_wnc_official, "llm_judge": stage_llm_judge}
