"""Re-score saved legal rewrites with the category remedy check (CPU; no new rewrites, no model calls).

A clause counts as **fixed** when the rewrite (1) adds the remedy for every predicted unfairness category
(`verify/legal_remedy.py`), (2) does not contradict the original (bidirectional NLI contradiction <= 0.5, from the
saved item scores), (3) keeps every number, date and party (entity_keep = 1) and (4) is not an over-edit (word edit
distance <= 0.6). Bootstrap CIs over clauses.

  python scripts/legal_remedy_rescore.py --outputs results/final/legal_final_outputs.csv \
      --items results/final/legal_final_item_scores.csv --out results/final/legal_remedy_rescore.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fairaudit.verify.legal_remedy import remedy_check


def ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def score(outs, items, systems, cats_col="predicted_categories"):
    res, rows = {}, []
    cats = outs[cats_col].map(json.loads)
    for s in systems:
        it = items[items.system == s].sort_values("item").reset_index(drop=True) if items is not None else None
        rem, fixed = [], []
        for i, (o, r, c) in enumerate(zip(outs.original, outs[s], cats)):
            ok, found = remedy_check(o, r, c)
            safe = True
            if it is not None and len(it) == len(outs):
                safe = (float(it.contradiction[i]) <= 0.5 and float(it.entity_keep[i]) >= 1.0 and float(it.edit_distance[i]) <= 0.6
                        and not bool(it.unchanged[i]))
            rem.append(ok); fixed.append(ok and safe)
            rows.append({"system": s, "item": i, "categories": json.dumps(c), "remedy_added": ok, "fixed": ok and safe,
                         "found": json.dumps(found)})
        res[s] = {"remedy_added_rate": float(np.mean(rem)), "remedy_added_ci95": ci(rem),
                  "fixed_rate": float(np.mean(fixed)), "fixed_ci95": ci(fixed), "n": len(outs)}
    # sanity: the original clause itself must never pass (remedies count only when newly added)
    res["_sanity_original_passes"] = float(np.mean([remedy_check(o, o, c)[0] for o, c in zip(outs.original, cats)]))
    return res, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--items", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    outs = pd.read_csv(a.outputs, keep_default_na=False)
    items = pd.read_csv(a.items) if a.items else None
    systems = [c for c in outs.columns if c not in ("original", "predicted_categories")]
    res, rows = score(outs, items, systems)
    res["definition"] = ("fixed = remedy added for every predicted category AND NLI contradiction <= 0.5 AND all entities kept "
                         "AND edit distance <= 0.6 AND not unchanged")
    Path(a.out).write_text(json.dumps(res, indent=1))
    rows.to_csv(Path(a.out).with_name(Path(a.out).stem + "_items.csv"), index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
