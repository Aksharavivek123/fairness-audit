"""Score filled human rating sheets: per-system means with 95% bootstrap CIs, Krippendorff's alpha (interval and
ordinal) per criterion, and Spearman correlations between human ratings and automatic metrics.

Each rater returns a copy of the sheet made by make_human_eval_sheets.py with their rater_id filled in.

  python scripts/human_eval.py --sheets results/human_eval/filled/news_*.csv --key results/human_eval/news_KEY_do_not_share.csv \
      --item-scores results/final/final_heldout_item_scores.csv --outputs results/final/final_heldout_outputs.csv \
      --out results/human_eval/news_human_eval.json
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

CRITERIA = ("less_biased", "meaning_preserved", "fluent")


def krippendorff_alpha(data, metric="interval"):
    """data: units x raters matrix with NaN for missing. Returns alpha (Krippendorff 2011)."""
    data = np.asarray(data, dtype=float)
    units = [u[~np.isnan(u)] for u in data]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    vals = np.concatenate(units)
    cats = np.unique(vals)
    if metric == "ordinal":
        n_c = np.array([(vals == c).sum() for c in cats], dtype=float)

        def delta(a, b):
            i, j = np.searchsorted(cats, a), np.searchsorted(cats, b)
            lo, hi = min(i, j), max(i, j)
            return (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    else:
        def delta(a, b):
            return (a - b) ** 2
    n = len(vals)
    do = sum(sum(delta(x, y) for x in u for y in u) / (len(u) - 1) for u in units) / n
    de = sum(delta(x, y) for x in vals for y in vals) / (n * (n - 1))
    return float(1 - do / de) if de > 0 else float("nan")


def boot_mean_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    bs = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(x))}


def long_ratings(sheet_files, key):
    rows = []
    for f in sheet_files:
        s = pd.read_csv(f, keep_default_na=False)
        for _, r in s.iterrows():
            for L in sorted({c.split("_")[0] for c in s.columns if c.endswith("_fluent")}):
                for crit in CRITERIA:
                    v = r.get(f"{L}_{crit}", "")
                    rows.append({"item_id": r["item_id"], "letter": L, "rater": str(r["rater_id"] or Path(f).stem),
                                 "criterion": crit, "rating": float(v) if str(v).strip() not in ("", "nan") else np.nan})
    d = pd.DataFrame(rows).merge(key, on=["item_id", "letter"], how="left")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="+", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--item-scores", default=None, help="per-item automatic scores (long format: system,item,...)")
    ap.add_argument("--outputs", default=None, help="outputs CSV used to build the sheet, to map item text -> item index")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted({f for p in a.sheets for f in glob.glob(p)})
    d = long_ratings(files, pd.read_csv(a.key))
    res = {"n_sheets": len(files), "raters": sorted(d.rater.unique().tolist()), "per_system": {}, "alpha": {}}
    for crit in CRITERIA:
        dc = d[d.criterion == crit]
        for sysname, g in dc.groupby("system"):
            per_item = g.groupby("item_id").rating.mean()
            res["per_system"].setdefault(sysname, {})[crit] = boot_mean_ci(per_item.values)
        m = dc.pivot_table(index=["item_id", "letter"], columns="rater", values="rating")
        res["alpha"][crit] = {"interval": krippendorff_alpha(m.values, "interval"), "ordinal": krippendorff_alpha(m.values, "ordinal"),
                              "n_units": int(len(m))}
    if a.item_scores and a.outputs:
        from scipy.stats import spearmanr
        sc = pd.read_csv(a.item_scores)
        outs = pd.read_csv(a.outputs, keep_default_na=False)
        sheet = pd.read_csv(files[0], keep_default_na=False)[["item_id", "original"]]
        idx = {t: i for i, t in enumerate(outs.orig)}
        sheet["item"] = sheet.original.map(idx)
        hm = d.groupby(["item_id", "system", "criterion"]).rating.mean().unstack("criterion").reset_index().merge(sheet[["item_id", "item"]], on="item_id")
        sc = sc.rename(columns={"system": "system"})
        if "p_orig_verifier_detector" in sc and "p_rev_verifier_detector" in sc:
            sc["bias_drop_verifier"] = sc.p_orig_verifier_detector - sc.p_rev_verifier_detector
        j = hm.merge(sc.assign(system=sc.system.replace({"gold_reference": "gold"})), on=["system", "item"], how="inner")
        res["correlations_spearman"] = {}
        for hcol, acol in [("less_biased", "bias_drop_verifier"), ("meaning_preserved", "similarity"), ("meaning_preserved", "contradiction"),
                           ("fluent", "ppl_ratio")]:
            if hcol in j and acol in j:
                ok = j[[hcol, acol]].dropna()
                if len(ok) > 5:
                    rho, p = spearmanr(ok[hcol], ok[acol])
                    res["correlations_spearman"][f"{hcol}~{acol}"] = {"rho": float(rho), "p": float(p), "n": int(len(ok))}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:2000])


if __name__ == "__main__":
    main()
