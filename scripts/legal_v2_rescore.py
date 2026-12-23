"""Re-score saved legal rewrites with the legal verification rules v2 (verify/legal_verifier.py). CPU only: fluency
and NLI contradiction are read from the saved per-item scores, so no model is loaded and nothing is regenerated.

  python scripts/legal_v2_rescore.py --outputs results/final/legal_final_outputs.csv \
      --items results/final/legal_final_item_scores.csv --out results/final/legal_verifier_v2_rescore.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fairaudit.verify.legal_verifier import verify_legal, LegalThresholds


def ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    outs = pd.read_csv(a.outputs, keep_default_na=False)
    items = pd.read_csv(a.items)
    cats = outs.predicted_categories.map(json.loads)
    t = LegalThresholds()
    res = {"rules": "verify/legal_verifier.py v2", "thresholds": vars(t), "n": len(outs), "systems": {}}
    rows = []
    for s in [c for c in outs.columns if c not in ("original", "predicted_categories")]:
        it = items[items.system == s].sort_values("item").reset_index(drop=True)
        passed, old, rights, fails = [], [], [], Counter()
        for i, (o, r, c) in enumerate(zip(outs.original, outs[s], cats)):
            v = verify_legal(o, r, c, t=t, contradiction=float(it.contradiction[i]))
            f = list(v.failures)
            if float(it.ppl_ratio[i]) > t.max_ppl_ratio:
                f.append("fluency")
            ok = not f
            passed.append(ok); old.append(bool(it.verifier_pass[i])); fails.update(f)
            rc = float(it.contradiction[i]) > 0.5
            rights.append(f == ["rights_changed"])   # passed every other rule; needs sign-off
            rows.append({"system": s, "item": i, "passed_v2": ok, "passed_old_panel": bool(it.verifier_pass[i]), "failures": ";".join(f),
                         "rights_changed": rc, "retention": v.scores["retention"], "added_words": v.scores["added_words"],
                         "added_text": " | ".join(v.scores["added_text"])[:400], "removed_text": " | ".join(v.scores["removed_text"])[:400]})
        res["systems"][s] = {"pass_rate_v2": float(np.mean(passed)), "pass_rate_v2_ci95": ci(passed),
                             "pass_rate_old_panel": float(np.mean(old)),
                             "needs_signoff_rights_changed": int(np.sum(rights)), "accepted_or_signoff_rate": float(np.mean(np.array(passed) | np.array(rights))), "failure_counts": dict(fails)}
    res["_sanity_copy_passes"] = float(np.mean([verify_legal(o, o, c, t=t).passed for o, c in zip(outs.original, cats)]))
    Path(a.out).write_text(json.dumps(res, indent=1))
    pd.DataFrame(rows).to_csv(Path(a.out).with_name(Path(a.out).stem + "_items.csv"), index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
