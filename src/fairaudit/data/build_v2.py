"""Build data v2: real labels, rationale spans, group-aware splits, datasheet.

Outputs (OUTPUT_ROOT/data_v2):
  news_babe.csv      BABE sentences, binary bias label, article-grouped split
  news_wnc_pairs.csv WNC biased->neutral pairs with gold rationale words, revision-grouped split
  news_wnc_det.csv   the pairs flattened to binary detection rows (pair kept in one split)
  legal_claudette.csv sentences with 8 unfairness categories (multi-hot) + official split
  legal_cuad_clauses.csv contract clauses, weak risky flag, contract-grouped split
  router.csv         multi-source News-vs-Legal set with source, group, and split
  DATASHEET.md       sizes, balance, sources, known issues
Sources that are not available (e.g. WNC or CLAUDETTE offline) are skipped and reported."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from ..paths import DATA_ROOT, V2_DIR, ensure
from .babe import load_babe
from .cuad import load_cuad_clauses
from .splits import grouped_split, assert_no_group_overlap
from .claudette import CATEGORIES, load_claudette


def build(wnc_n=30000, router_per_source=4000, seed=42, wnc_file="biased.word.train", raw_dir=None, out_dir=None):
    raw, out = Path(raw_dir or DATA_ROOT), Path(out_dir or V2_DIR)
    ensure(out)
    notes, sizes = [], {}
    # ---- BABE
    babe = load_babe(raw)
    babe = grouped_split(babe, "group_id", "label", seed=seed)
    assert_no_group_overlap(babe)
    babe.assign(biased_words=babe.biased_words.map(json.dumps)).to_csv(out / "news_babe.csv", index=False)
    sizes["BABE"] = len(babe)
    # ---- CUAD
    cuad = load_cuad_clauses(raw)
    cuad = grouped_split(cuad, "group_id", "weak_risky", seed=seed)
    assert_no_group_overlap(cuad)
    cuad.assign(cuad_categories=cuad.cuad_categories.map(json.dumps)).to_csv(out / "legal_cuad_clauses.csv", index=False)
    sizes["CUAD_clauses"] = len(cuad)
    # ---- WNC (optional: Stanford host)
    wnc = None
    try:
        from .wnc import load_wnc
        wnc = load_wnc(raw, n=wnc_n, seed=seed, name=wnc_file)
        wnc = grouped_split(wnc, "group_id", None, seed=seed)
        assert_no_group_overlap(wnc)
        wnc.assign(rationale_words=wnc.rationale_words.map(json.dumps)).to_csv(out / "news_wnc_pairs.csv", index=False)
        det = pd.concat([
            wnc.assign(text=wnc.biased_text, label=1)[["pair_id", "text", "label", "group_id", "split", "source", "domain"]],
            wnc.assign(text=wnc.neutral_text, label=0)[["pair_id", "text", "label", "group_id", "split", "source", "domain"]]], ignore_index=True)
        det["id"] = det.pair_id + "_" + det.label.map({1: "b", 0: "n"})
        det.to_csv(out / "news_wnc_det.csv", index=False)
        sizes["WNC_pairs"] = len(wnc)
    except FileNotFoundError as e:
        notes.append(f"WNC skipped: {e}")
    # ---- CLAUDETTE (optional: needs HF or cache)
    cl = None
    try:
        cl = load_claudette(raw)
        Y = np.zeros((len(cl), len(CATEGORIES)), dtype=int)
        for i, labs in enumerate(cl["labels"]):
            for l in labs:
                Y[i, CATEGORIES.index(l)] = 1
        cl2 = cl.copy()
        for j, c in enumerate(CATEGORIES):
            cl2[f"y_{j}"] = Y[:, j]
        cl2["split"] = cl2["official_split"].map({"train": "train", "validation": "val", "test": "test"})
        cl2.assign(labels=cl2.labels.map(json.dumps)).to_csv(out / "legal_claudette.csv", index=False)
        sizes["CLAUDETTE"] = len(cl2)
        notes.append("CLAUDETTE uses the official LexGLUE train/val/test splits (no document id available for regrouping).")
    except Exception as e:
        notes.append(f"CLAUDETTE skipped: {e}")
    # ---- Router (multi-source, hard)
    parts = []
    for name, df, dom in [("BABE", babe, 0), ("WNC", None if wnc is None else wnc.assign(text=wnc.biased_text), 0),
                          ("CUAD", cuad, 1), ("CLAUDETTE", cl, 1)]:
        if df is None:
            continue
        s = df.sample(min(router_per_source, len(df)), random_state=seed)
        parts.append(pd.DataFrame({"text": s.text.values, "y": dom, "source": name, "group_id": s.group_id.values}))
    router = pd.concat(parts, ignore_index=True)
    router["n_words"] = router.text.str.split().str.len()
    router = grouped_split(router, "group_id", "y", seed=seed)
    router.to_csv(out / "router.csv", index=False)
    # ---- datasheet
    ds = ["# Data v2 datasheet", "", "| table | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sizes.items()]
    ds += ["", "## Router source mix", "", router.groupby(["source", "y"]).size().to_frame("rows").to_markdown(), ""]
    ds += ["## Split sizes", ""]
    for nm, d in [("BABE", babe), ("CUAD clauses", cuad)] + ([("WNC pairs", wnc)] if wnc is not None else []):
        ds.append(f"- {nm}: " + ", ".join(f"{k}={v}" for k, v in d.split.value_counts().items()))
    ds += ["", "## Known issues", "- WNC is Wikipedia text, not news; used for edit-pair training/rationales, not as news-domain evidence.",
           "- CUAD has no gold fairness labels; `weak_risky` is a proxy from clause categories.",
           "- Splits are grouped (article / contract / revision) so no group spans two splits."] + [f"- {n}" for n in notes]
    (out / "DATASHEET.md").write_text("\n".join(ds))
    return {"sizes": sizes, "notes": notes}


if __name__ == "__main__":
    print(build())
