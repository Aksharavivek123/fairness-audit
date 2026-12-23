import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef, cohen_kappa_score, brier_score_loss)


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def binary_metrics(y, pred, score=None):
    y, pred = np.asarray(y), np.asarray(pred)
    r = {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
         "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
         "f1": f1_score(y, pred, zero_division=0), "mcc": matthews_corrcoef(y, pred), "kappa": cohen_kappa_score(y, pred)}
    if score is not None and len(set(y)) == 2:
        r.update({"auroc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
                  "brier": brier_score_loss(y, np.clip(score, 0, 1)), "ece": ece(y, np.clip(score, 0, 1))})
    return {k: float(v) for k, v in r.items()}


def bootstrap_ci(y, pred, metric="macro_f1", n=1000, seed=0, groups=None):
    """95% bootstrap CI. If groups is given, resamples groups (cluster bootstrap) to respect dependence."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    fn = {"macro_f1": lambda a, b: f1_score(a, b, average="macro"), "accuracy": accuracy_score}[metric]
    vals = []
    if groups is None:
        idx_all = np.arange(len(y))
        for _ in range(n):
            i = rng.choice(idx_all, len(idx_all))
            vals.append(fn(y[i], pred[i]))
    else:
        groups = np.asarray(groups)
        ug = np.unique(groups)
        members = {g: np.where(groups == g)[0] for g in ug}
        for _ in range(n):
            gs = rng.choice(ug, len(ug))
            i = np.concatenate([members[g] for g in gs])
            vals.append(fn(y[i], pred[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_pvalue(y, pred_a, pred_b, n=2000, seed=0):
    """P(model A is NOT better than B) via paired bootstrap on accuracy difference."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    ca, cb = (a == y).astype(float), (b == y).astype(float)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(ca[i].mean() - cb[i].mean())
    d = np.array(d)
    return float((d <= 0).mean()), float(d.mean())


# ---- generic bootstrap over items (any statistic, incl. corpus-level BLEU and macro-F1)

def bootstrap_indices(n_items, n=1000, seed=0, groups=None):
    """Yield n resampled index arrays; resamples whole groups (cluster bootstrap) if groups is given."""
    rng = np.random.default_rng(seed)
    if groups is None:
        for _ in range(n):
            yield rng.integers(0, n_items, n_items)
    else:
        groups = np.asarray(groups)
        ug = np.unique(groups)
        members = [np.where(groups == g)[0] for g in ug]
        for _ in range(n):
            yield np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))])


def bootstrap_stat_ci(stat, n_items, n=1000, seed=0, groups=None, alpha=0.05):
    """Point estimate and percentile CI of stat(idx), where stat maps an index array to a number."""
    vals = np.array([stat(i) for i in bootstrap_indices(n_items, n, seed, groups)], dtype=float)
    vals = vals[~np.isnan(vals)]
    return {"value": float(stat(np.arange(n_items))), "ci_low": float(np.percentile(vals, 100 * alpha / 2)),
            "ci_high": float(np.percentile(vals, 100 * (1 - alpha / 2))), "n_boot": len(vals)}


def paired_bootstrap_stat(stat_a, stat_b, n_items, n=2000, seed=0, groups=None, alpha=0.05):
    """Paired bootstrap for "A beats B" (higher is better): the same resampled items score both systems.
    p_not_better = share of resamples where A - B <= 0 (one-sided)."""
    d = []
    for i in bootstrap_indices(n_items, n, seed, groups):
        d.append(stat_a(i) - stat_b(i))
    d = np.array(d, dtype=float)
    d = d[~np.isnan(d)]
    full = np.arange(n_items)
    return {"diff": float(stat_a(full) - stat_b(full)), "ci_low": float(np.percentile(d, 100 * alpha / 2)),
            "ci_high": float(np.percentile(d, 100 * (1 - alpha / 2))), "p_not_better": float((d <= 0).mean()), "n_boot": len(d)}


def mean_stat(values):
    """stat(idx) for a per-item metric that is averaged (NaN-safe)."""
    v = np.asarray(values, dtype=float)
    return lambda i: float(np.nanmean(v[i])) if np.isfinite(v[i]).any() else np.nan


def ratio_stat(num, den):
    """stat(idx) = sum(num)/sum(den), e.g. flipped among items that started biased."""
    a, b = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return lambda i: float(a[i].sum() / b[i].sum()) if b[i].sum() > 0 else np.nan


def macro_f1_stat(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return lambda i: float(f1_score(y[i], pred[i], average="macro", zero_division=0))
