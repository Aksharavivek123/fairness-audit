"""CIs for the final held-out run that revision_cis.py does not cover (CPU, no models):
seed mean +/- std of the rewriters, pipeline variants (acceptance and quality of accepted rewrites), verifier
risk-coverage / AURC, and legal rewriting. Bootstrap resamples inputs (pipeline) or clauses (legal), 2,000 times.

  python scripts/final_cis.py --dir results/final --out results/final/final_extra_cis.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

B = 2000


def ci(vals):
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None


def aurc(bad, score):
    srt = np.asarray(bad, dtype=float)[np.argsort(-np.asarray(score, dtype=float), kind="stable")]
    n = len(srt)
    if n < 2:
        return float("nan")
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(srt) / np.arange(1, n + 1)
    return float(np.sum(np.diff(cov) * (risk[1:] + risk[:-1]) / 2))


def seeds(d):
    r = json.loads((d / "final_heldout.json").read_text())["systems"]
    out = {}
    for k in ("nospans", "ig", "occ"):
        runs = [r[f"lora_sft_{k}_seed{s}"] for s in range(3) if f"lora_sft_{k}_seed{s}" in r]
        out[f"lora_sft_{k}"] = {m: {"mean": float(np.mean([x[m] for x in runs])), "std": float(np.std([x[m] for x in runs])), "n_seeds": len(runs)}
                                for m in ("bias_drop_verifier_detector", "flipped_verifier_detector", "bleu_vs_gold", "similarity",
                                          "contradiction_rate", "ppl_ratio")}
    return out


def pipeline(d, rng):
    p = pd.read_csv(d / "final_pipeline_items.csv")
    p["bad"] = (p.reward_rev >= 0.5) | (p.contradiction > 0.5)
    items = np.sort(p.item.unique())
    idx = [rng.choice(items, len(items)) for _ in range(B)]
    res = {"bad_definition": "accepted news rewrite whose reward-detector score is still >= 0.5 or NLI contradiction > 0.5 "
                             "(signals the verifier panel does not use for its own decision)", "variants": {}}
    for v, g in p.groupby("variant"):
        g = g.set_index("item")
        acc = g.accepted.astype(float)
        an = g[g.accepted & (g.domain == "news")]
        stats = {"auto_accepted": int(g.accepted.sum()), "n_inputs": len(g),
                 "accepted_neutral_inputs": int((g.accepted & ~g.is_biased_input).sum()),
                 "bad_among_accepted": float(an.bad.mean()) if len(an) else None,
                 "panel_pass_among_accepted": float(an.default_panel_pass.mean()) if len(an) else None}
        bs_acc, bs_bad, bs_neu = [], [], []
        for ix in idx:
            s = g.loc[ix]
            bs_acc.append(s.accepted.mean())
            a = s[s.accepted & (s.domain == "news")]
            bs_bad.append(a.bad.mean() if len(a) else np.nan)
            bs_neu.append((s.accepted & ~s.is_biased_input).mean())
        stats.update(acceptance_rate=float(acc.mean()), acceptance_rate_ci95=ci(bs_acc), bad_among_accepted_ci95=ci(bs_bad),
                     accepted_neutral_rate=float((g.accepted & ~g.is_biased_input).mean()), accepted_neutral_rate_ci95=ci(bs_neu))
        res["variants"][v] = stats
    nv = p[p.variant.str.startswith("no_verifier") & p.accepted & (p.domain == "news")].reset_index(drop=True)
    if len(nv):
        a0 = aurc(nv.bad, nv.verifier_drop)
        rnd = float(nv.bad.mean())  # AURC of a random ordering equals the base risk in expectation
        bs = []
        for _ in range(B):
            j = rng.integers(0, len(nv), len(nv))
            bs.append(aurc(nv.bad.values[j], nv.verifier_drop.values[j]))
        # what the verifier panel itself does to these 49 candidate rewrites
        panel = nv.default_panel_pass.astype(bool)
        res["risk_coverage"] = {"n": int(len(nv)), "aurc_verifier_order": a0, "aurc_ci95": ci(bs), "risk_full_coverage": rnd,
                                "risk_if_panel_accepts_only": float(nv[panel].bad.mean()) if panel.any() else None,
                                "coverage_if_panel_accepts_only": float(panel.mean()),
                                "note": "AURC below the full-coverage risk means verifier confidence ranks bad rewrites last"}
    return res


def legal(d, rng):
    it = pd.read_csv(d / "legal_final_item_scores.csv")
    res = {}
    for s, g in it.groupby("system"):
        g = g.sort_values("item")
        cols = {}
        for det in ("verifier_detector", "reward_detector"):
            if f"p_orig_{det}" in g:
                cols[f"bias_drop_{det}"] = (g[f"p_orig_{det}"] - g[f"p_rev_{det}"]).values
        for c in ("verifier_pass", "panel_pass", "passed", "contradiction", "similarity"):
            if c in g:
                cols[c if c != "contradiction" else "contradiction_rate"] = (g[c].values > .5).astype(float) if c == "contradiction" else g[c].values.astype(float)
        out = {}
        n = len(g)
        for k, v in cols.items():
            bs = [v[rng.integers(0, n, n)].mean() for _ in range(B)]
            out[k] = {"mean": float(np.mean(v)), "ci95": ci(bs)}
        res[s] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/final")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, rng = Path(a.dir), np.random.default_rng(0)
    res = {"n_boot": B, "seeds": seeds(d), "pipeline": pipeline(d, rng), "legal": legal(d, rng)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
