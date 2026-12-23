"""Verifiable facts about the raw datasets that explain why the first-review 97% was misleading."""
import json
import numpy as np
import pandas as pd
from ..paths import DATA_ROOT, RESULTS_DIR, ensure
from ..data.cuad import load_cuad_contracts
from ..data.babe import load_babe, _read


def main():
    out = {}
    c = load_cuad_contracts(DATA_ROOT)
    words = c.context.str.split().str.len()
    out["cuad"] = {"contracts": int(len(c)), "unique_contexts": int(c.context.nunique()),
                   "median_chars": int(c.context.str.len().median()), "median_words": int(words.median()),
                   "p10_words": int(words.quantile(.1)), "p90_words": int(words.quantile(.9)),
                   "note": "each context is a whole contract; the three JSON files hold the same contracts"}
    base = next(p for p in [DATA_ROOT / "BABE", DATA_ROOT / "BABE" / "data", DATA_ROOT] if (p / "final_labels_SG2.csv").exists())
    sg2, sg1, mbic = (_read(base / f"final_labels_{n}.csv") for n in ("SG2", "SG1", "MBIC"))
    out["babe"] = {"SG2_rows": len(sg2), "SG1_rows": len(sg1), "MBIC_rows": len(mbic),
                   "MBIC_in_SG2": int(len(set(mbic.text) & set(sg2.text))),
                   "first_review_used": "final_labels_MBIC.csv only",
                   "SG2_outlets": int(sg2.outlet.str.lower().nunique()), "SG2_label_counts": sg2.label_bias.value_counts().to_dict(),
                   "median_words_per_sentence": int(sg2.text.str.split().str.len().median())}
    d = load_babe(DATA_ROOT)
    g = d.groupby("outlet").label.agg(["mean", "count"]).round(3)
    out["babe_outlet_bias_rate"] = {k: {"biased_rate": float(v["mean"]), "n": int(v["count"])} for k, v in g.iterrows() if v["count"] >= 100}
    ensure(RESULTS_DIR)
    (RESULTS_DIR / "data_facts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
