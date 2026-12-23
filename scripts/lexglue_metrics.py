"""Re-score saved CLAUDETTE test predictions with the LexGLUE UNFAIR-ToS protocol so numbers are comparable to the
LexGLUE leaderboard (Chalkidis et al., 2022). No model is retrained and no new test predictions are made: this reads
the test_preds.pkl files written when each detector was evaluated once on the official test split.

LexGLUE protocol (experiments/unfair_tos.py, compute_metrics): sigmoid > 0.5 per label, then an extra 9th 'no unfair
label' column is appended to both gold and predictions, and micro/macro-F1 are computed over the 9 columns.
Temperature scaling does not change any decision (sigmoid(z/T) > 0.5 iff z > 0), so calibrated probabilities are fine.

  python scripts/lexglue_metrics.py --root <dir with data_v2/ and models/> --out results/g9_detectors_large/lexglue_protocol.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def add_none(y):
    y = np.asarray(y, dtype=int)
    return np.hstack([y, (y.sum(1) == 0).astype(int)[:, None]])


def lexglue_f1(y_true, prob, thr=0.5):
    yt, yp = add_none(y_true), add_none(np.asarray(prob) > thr)
    return {"micro_f1": float(f1_score(yt, yp, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0))}


def boot_ci(y_true, prob, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    ms = {"micro_f1": [], "macro_f1": []}
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        for k, v in lexglue_f1(y_true[i], prob[i]).items():
            ms[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in ms.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    c = pd.read_csv(root / "data_v2" / "legal_claudette.csv")
    gold = c[c.split == "test"].set_index("id")[[f"y_{j}" for j in range(8)]]
    res, probs = {"protocol": "LexGLUE UNFAIR-ToS (9 columns incl. 'no unfair label', threshold 0.5)", "n_test": len(gold), "models": {}}, {}
    for d in sorted((root / "models").glob("legal_*")):
        runs = []
        for sd in sorted(d.glob("seed*")):
            f = sd / "test_preds.pkl"
            if not f.exists():
                continue
            p = pd.read_pickle(f).set_index("id").loc[gold.index]
            P = np.stack(p.prob.values)
            name = json.loads((sd / "metrics.json").read_text()).get("model", d.name)
            runs.append(lexglue_f1(gold.values, P))
            probs.setdefault(d.name, []).append(P)
        if runs:
            res["models"][d.name] = {"model": name, "n_seeds": len(runs),
                                     **{k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs])),
                                            "per_seed": [r[k] for r in runs]} for k in ("micro_f1", "macro_f1")}}
    # seed-averaged probability ensembles, same construction as detectors_large
    ens = {"legalbert_3seed": ["legal_reward"], "all_models": [k for k in probs]}
    res["ensembles"] = {}
    for k, members in ens.items():
        Ps = [P for m in members for P in probs.get(m, [])]
        if Ps:
            P = np.mean(Ps, 0)
            res["ensembles"][k] = {"members": members, **lexglue_f1(gold.values, P), "ci95": boot_ci(gold.values, P)}
    res["published_reference"] = {"source": "Chalkidis et al. 2022 (LexGLUE), Table 2, UNFAIR-ToS test, mean of 5 seeds",
                                  "note": "copy the exact values from the paper before submission; do not quote from memory"}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "published_reference"}, indent=1))


if __name__ == "__main__":
    main()
