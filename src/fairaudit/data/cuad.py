"""CUAD (Hendrycks et al., 2021): 510 contracts, 41 clause categories as QA spans.

NOTE: each 'context' is an ENTIRE contract (median ~33k characters). The three JSON files in
data.zip (CUADv1, train_separate_questions, test) contain the same 509 unique contracts, so they
must be grouped by contract and segmented into clauses before being used for anything.
"""
import json
import zipfile
from pathlib import Path
import pandas as pd
from .common import clean_text, segment_clauses

# Clause types that tend to be one-sided / risk-relevant. WEAK proxy, NOT a fairness ground truth.
RISKY_CATEGORIES = {
    "Uncapped Liability", "Non-Compete", "Exclusivity", "Termination For Convenience",
    "Liquidated Damages", "Anti-Assignment", "Change Of Control", "Covenant Not To Sue",
    "No-Solicit Of Customers", "No-Solicit Of Employees", "Irrevocable Or Perpetual License",
    "Most Favored Nation", "Non-Disparagement",
}


def _find_json(raw_dir):
    raw = Path(raw_dir)
    for cand in [raw / "CUAD" / "extracted" / "CUADv1.json", raw / "CUADv1.json", raw / "CUAD" / "CUADv1.json", raw / "cuad_x" / "CUADv1.json"]:
        if cand.exists():
            return cand.read_bytes()
    for z in [raw / "CUAD" / "data.zip", raw / "data.zip", raw / "cuad" / "data.zip"]:
        if z.exists():
            with zipfile.ZipFile(z) as zf:
                return zf.read("CUADv1.json")
    raise FileNotFoundError(f"CUADv1.json / data.zip not found under {raw}")


def load_cuad_contracts(raw_dir) -> pd.DataFrame:
    d = json.loads(_find_json(raw_dir))["data"]
    rows = []
    for e in d:
        for p in e["paragraphs"]:
            ann = []
            for qa in p["qas"]:
                cat = qa["id"].split("__")[-1]
                for a in qa.get("answers", []):
                    ann.append((cat, a["answer_start"], a["answer_start"] + len(a["text"])))
            rows.append({"contract_id": e["title"], "context": p["context"], "annotations": ann})
    return pd.DataFrame(rows)


def load_cuad_clauses(raw_dir, max_words=90) -> pd.DataFrame:
    """Clause-level records with weak labels and contract-level group ids."""
    contracts = load_cuad_contracts(raw_dir)
    rows = []
    for _, r in contracts.iterrows():
        for k, (s, e, t) in enumerate(segment_clauses(r.context, max_words=max_words)):
            cats = sorted({c for c, a, b in r.annotations if a < e and b > s})
            rows.append({
                "id": f"cuad_{r.contract_id[:40]}_{k}", "text": t, "contract_id": r.contract_id,
                "cuad_categories": cats, "weak_risky": int(any(c in RISKY_CATEGORIES for c in cats)),
                "group_id": f"cuad_{r.contract_id}", "source": "CUAD", "domain": "legal",
            })
    return pd.DataFrame(rows)
