"""Fine-tune an encoder (RoBERTa / DeBERTa-v3 / LegalBERT) for bias or unfairness detection.

Plain PyTorch loop (no Trainer) so behaviour is identical across transformers versions.
binary     : BABE / WNC sentence bias (label 0/1)
multilabel : CLAUDETTE 8 unfairness categories
Early stopping on validation macro-F1; temperature scaling on validation; checkpoint+resume.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..eval.metrics import binary_metrics


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _batches(texts, labels, tok, bs, max_len, shuffle, seed=0):
    idx = np.arange(len(texts))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        enc = tok([texts[j] for j in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        if labels is not None:
            lab = np.asarray(labels)[b]
            enc["labels"] = torch.tensor(lab.astype(np.float32) if lab.ndim == 2 else lab)
        yield enc


@torch.no_grad()
def predict_logits(model, tok, texts, bs=64, max_len=128, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for enc in _batches(list(texts), None, tok, bs, max_len, False):
        out.append(model(**{k: v.to(device) for k, v in enc.items()}).logits.float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, model.config.num_labels))


def fit_temperature(logits, y, task):
    """Single scalar temperature minimising NLL on validation logits."""
    z = torch.tensor(logits)
    t = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)
    if task == "binary":
        yy = torch.tensor(y).long()
        loss_fn = lambda: torch.nn.functional.cross_entropy(z / t.clamp(min=0.05), yy)
    else:
        yy = torch.tensor(y).float()
        loss_fn = lambda: torch.nn.functional.binary_cross_entropy_with_logits(z / t.clamp(min=0.05), yy)

    def closure():
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        return l
    opt.step(closure)
    return float(t.clamp(min=0.05).item())


def to_probs(logits, task, T=1.0):
    z = torch.tensor(logits) / T
    return (torch.softmax(z, -1)[:, 1] if task == "binary" else torch.sigmoid(z)).numpy()


def train_encoder(train_df, val_df, test_df, model_name, out_dir, task="binary", label_col="label", num_labels=2,
                  seed=0, epochs=3, lr=2e-5, bs=16, max_len=128, patience=2, label_names=None, device=None, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    kw = {"num_labels": num_labels, "ignore_mismatched_sizes": True}
    if task == "multilabel":
        kw["problem_type"] = "multi_label_classification"
    # .float(): recent transformers load checkpoints in their stored dtype (some are fp16), which breaks GradScaler
    model = AutoModelForSequenceClassification.from_pretrained(model_name, **kw).float().to(device)
    ytr, yva, yte = (np.stack(d[label_col].values) if task == "multilabel" else d[label_col].values for d in (train_df, val_df, test_df))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(train_df) / bs))
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, bad, hist = -1, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for enc in _batches(train_df.text.tolist(), ytr, tok, bs, max_len, True, seed + ep):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**enc).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        lv = predict_logits(model, tok, val_df.text.tolist(), bs=64, max_len=max_len)
        pv = to_probs(lv, task)
        pred = (pv.argmax(-1) if False else (pv >= 0.5).astype(int))
        f1 = f1_score(yva, pred, average="macro", zero_division=0)
        hist.append({"epoch": ep, "val_macro_f1": float(f1), "minutes": (time.time() - t0) / 60})
        log(f"epoch {ep} val macro-F1 {f1:.4f}")
        if f1 > best:
            best, bad = f1, 0
            model.save_pretrained(out_dir / "best")
            tok.save_pretrained(out_dir / "best")
        else:
            bad += 1
            if bad >= patience:
                break
    model = AutoModelForSequenceClassification.from_pretrained(out_dir / "best").to(device)
    lv = predict_logits(model, tok, val_df.text.tolist(), max_len=max_len)
    T = fit_temperature(lv, yva, task)
    lt = predict_logits(model, tok, test_df.text.tolist(), max_len=max_len)  # test touched ONCE, after selection
    pt_raw, pt = to_probs(lt, task), to_probs(lt, task, T)
    pred = (pt >= 0.5).astype(int)
    if task == "binary":
        res = binary_metrics(yte, pred, pt)
        res["ece_uncalibrated"] = binary_metrics(yte, (pt_raw >= .5).astype(int), pt_raw)["ece"]
    else:
        res = {"micro_f1": float(f1_score(yte, pred, average="micro", zero_division=0)),
               "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
               "per_label_f1": dict(zip(label_names or range(num_labels), map(float, f1_score(yte, pred, average=None, zero_division=0))))}
    res.update({"seed": seed, "model": model_name, "temperature": T, "history": hist, "n_train": len(train_df), "n_test": len(test_df)})
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1))
    (out_dir / "temperature.json").write_text(json.dumps({"T": T, "task": task}))
    pd.DataFrame({"id": test_df["id"].values, "prob": list(pt) if task == "multilabel" else pt}).to_pickle(out_dir / "test_preds.pkl")
    return res


class Detector:
    """Runtime wrapper: detect(text) -> calibrated probability (binary) or per-label probabilities."""

    def __init__(self, model_dir, device=None, max_len=128):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        meta = Path(model_dir).parent / "temperature.json"
        m = json.loads(meta.read_text()) if meta.exists() else {"T": 1.0, "task": "binary"}
        self.T, self.task, self.max_len = m["T"], m["task"], max_len

    def proba(self, texts):
        return to_probs(predict_logits(self.model, self.tok, list(texts), max_len=self.max_len), self.task, self.T)
