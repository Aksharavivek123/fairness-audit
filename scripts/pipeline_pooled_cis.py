"""Pool the two held-out pipeline slices (final_heldout: 200 inputs; pipeline_more: 600 inputs) and report bootstrap
CIs for the variants run on both. CPU only; reads the saved per-item files.

  python scripts/pipeline_pooled_cis.py --out results/final/pipeline_pooled_cis.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = ["no_verifier(accept_first), occlusion spans", "final(default thresholds, occlusion spans)",
            "calibrated thresholds, occlusion spans"]


def load(path, slice_name):
    d = pd.read_csv(path)
    d = d[d.variant.isin(VARIANTS)].copy()
    d["slice"] = slice_name
    d["uid"] = slice_name + "_" + d["item"].astype(str)
    d["bad"] = d.accepted & (d.domain == "news") & ((d.reward_rev >= 0.5) | (d.contradiction > 0.5))
    return d


def aurc(bad, score):
    srt = np.asarray(bad, float)[np.argsort(-np.asarray(score, float), kind="stable")]
    n = len(srt)
    cov, risk = np.arange(1, n + 1) / n, np.cumsum(srt) / np.arange(1, n + 1)
    return float(np.sum(np.diff(cov) * (risk[1:] + risk[:-1]) / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/final")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    p = pd.concat([load(d / "final_pipeline_items.csv", "heldout1"), load(d / "pipeline_more_items.csv", "heldout2")], ignore_index=True)
    rng = np.random.default_rng(0)
    uids = p.uid.unique()
    idx = [rng.choice(uids, len(uids)) for _ in range(2000)]
    res = {"n_inputs": int(len(uids)), "bad_definition": "accepted news rewrite with reward-detector score >= 0.5 or NLI contradiction > 0.5",
           "variants": {}}
    for v in VARIANTS:
        g = p[p.variant == v].set_index("uid")
        acc = g[g.accepted & (g.domain == "news")]
        st = {"auto_accepted": int(g.accepted.sum()), "acceptance_rate": float(g.accepted.mean()),
              "accepted_neutral_inputs": int((g.accepted & ~g.is_biased_input).sum()),
              "bad_among_accepted": float(acc.bad.mean()), "n_accepted_news": int(len(acc))}
        b_bad, b_acc = [], []
        for ix in idx:
            s = g.loc[ix]
            sa = s[s.accepted & (s.domain == "news")]
            b_bad.append(sa.bad.mean() if len(sa) else np.nan)
            b_acc.append(s.accepted.mean())
        st["bad_among_accepted_ci95"] = [float(np.nanpercentile(b_bad, 2.5)), float(np.nanpercentile(b_bad, 97.5))]
        st["acceptance_rate_ci95"] = [float(np.percentile(b_acc, 2.5)), float(np.percentile(b_acc, 97.5))]
        st["per_slice_bad"] = {s: float(x[x.accepted & (x.domain == "news")].bad.mean()) for s, x in g.groupby("slice")}
        res["variants"][v] = st
    nv = p[(p.variant == VARIANTS[0]) & p.accepted & (p.domain == "news")].reset_index(drop=True)
    bs = []
    for _ in range(2000):
        j = rng.integers(0, len(nv), len(nv))
        bs.append(aurc(nv.bad.values[j], nv.verifier_drop.values[j]))
    res["risk_coverage"] = {"n": int(len(nv)), "aurc_verifier_order": aurc(nv.bad, nv.verifier_drop),
                            "aurc_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                            "risk_full_coverage": float(nv.bad.mean())}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
