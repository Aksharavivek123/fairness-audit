"""Word-level attributions for a bias/unfairness detector, plus plausibility & faithfulness evaluation.

Methods: ig (Integrated Gradients, Captum), occlusion, attention (last-layer CLS attention), random.
Plausibility: agreement with gold rationale words (WNC edited words, BABE annotated biased words).
Faithfulness: comprehensiveness and sufficiency (DeYoung et al., 2020), word-level deletion.
"""
import re
import numpy as np
import torch


def words_with_spans(text):
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def norm(w):
    return re.sub(r"[^\w]", "", w.lower())


def _word_scores_from_tokens(offsets, tok_scores, spans):
    ws = np.zeros(len(spans))
    for (s, e), sc in zip(offsets, tok_scores):
        if e <= s:
            continue
        for i, (_, a, b) in enumerate(spans):
            if s < b and e > a:
                ws[i] += sc
                break
    return ws


def attribute_words(model, tok, text, method="ig", target=1, max_len=128, n_steps=24, seed=0):
    spans = words_with_spans(text)
    if method == "random":
        return np.random.default_rng(seed).random(len(spans)), spans
    device = next(model.parameters()).device
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    model.eval()
    if method == "ig":
        from captum.attr import LayerIntegratedGradients
        emb = model.get_input_embeddings()

        def fwd(ids, mask):
            lg = model(input_ids=ids, attention_mask=mask).logits
            return torch.softmax(lg, -1)[:, target] if lg.shape[-1] > 1 else torch.sigmoid(lg[:, 0])
        ids, mask = enc["input_ids"], enc["attention_mask"]
        base = torch.full_like(ids, tok.pad_token_id)
        base[:, 0], base[:, -1] = ids[:, 0], ids[:, -1]  # keep special tokens
        lig = LayerIntegratedGradients(fwd, emb)
        a = lig.attribute(ids, baselines=base, additional_forward_args=(mask,), n_steps=n_steps)
        tok_scores = a.sum(-1)[0].detach().cpu().numpy()
        tok_scores = np.abs(tok_scores) if False else tok_scores  # signed: positive pushes toward target
    elif method == "attention":
        prev = getattr(model.config, "_attn_implementation", None)
        try:
            model.set_attn_implementation("eager")
        except Exception:
            model.config._attn_implementation = "eager"
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        try:
            if prev:
                model.set_attn_implementation(prev)
        except Exception:
            pass
        att = out.attentions[-1][0].mean(0)[0].cpu().numpy()  # CLS row
        tok_scores = att
    elif method == "occlusion":
        ids = enc["input_ids"][0]
        with torch.no_grad():
            p0 = torch.softmax(model(**enc).logits, -1)[0, target].item()
            tok_scores = np.zeros(len(ids))
            for i in range(1, len(ids) - 1):
                e2 = {k: v.clone() for k, v in enc.items()}
                e2["input_ids"][0, i] = tok.pad_token_id
                tok_scores[i] = p0 - torch.softmax(model(**e2).logits, -1)[0, target].item()
    else:
        raise ValueError(method)
    return _word_scores_from_tokens(offs, tok_scores, spans), spans


# ---------------- evaluation ----------------
def plausibility(scores, spans, gold_words):
    """Top-|G| precision, IoU and AUPRC of word ranking vs gold rationale words."""
    from sklearn.metrics import average_precision_score
    gold = {norm(w) for w in gold_words if norm(w)}
    toks = [norm(w) for w, _, _ in spans]
    y = np.array([t in gold for t in toks], dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    k = int(y.sum())
    top = set(np.argsort(-scores)[:k])
    hit = len(top & set(np.where(y == 1)[0]))
    return {"top_k_precision": hit / k, "iou": hit / (2 * k - hit), "auprc": float(average_precision_score(y, scores))}


def _delete(spans, text, drop_idx):
    keep = [w for i, (w, _, _) in enumerate(spans) if i not in drop_idx]
    return " ".join(keep)


def faithfulness(prob_fn, text, scores, spans, fracs=(0.1, 0.2, 0.5)):
    """Comprehensiveness: p(x) - p(x without top-k words). Sufficiency: p(x) - p(only top-k words)."""
    p0 = float(prob_fn([text])[0])
    n = len(spans)
    order = np.argsort(-scores)
    comp, suff = [], []
    for f in fracs:
        k = max(1, int(round(f * n)))
        top = set(order[:k].tolist())
        pc = float(prob_fn([_delete(spans, text, top)])[0])
        ps = float(prob_fn([_delete(spans, text, set(range(n)) - top)])[0])
        comp.append(p0 - pc)
        suff.append(p0 - ps)
    return {"comprehensiveness": float(np.mean(comp)), "sufficiency": float(np.mean(suff))}


def evaluate_methods(model, tok, prob_fn, df, text_col="text", gold_col="biased_words", methods=("ig", "occlusion", "attention", "random"), n=200, seed=0):
    """Average plausibility + faithfulness per method on up to n examples with gold words."""
    d = df[df[gold_col].map(len) > 0].sample(min(n, int((df[gold_col].map(len) > 0).sum())), random_state=seed)
    agg = {m: {"top_k_precision": [], "iou": [], "auprc": [], "comprehensiveness": [], "sufficiency": []} for m in methods}
    for _, r in d.iterrows():
        for m in methods:
            sc, sp = attribute_words(model, tok, r[text_col], method=m, seed=seed)
            if len(sp) < 3:
                continue
            pl = plausibility(sc, sp, r[gold_col])
            if pl is None:
                continue
            fa = faithfulness(prob_fn, r[text_col], sc, sp)
            for k, v in {**pl, **fa}.items():
                agg[m][k].append(v)
    return {m: {k: (float(np.mean(v)) if v else None) for k, v in a.items()} | {"n": len(a["iou"])} for m, a in agg.items()}
