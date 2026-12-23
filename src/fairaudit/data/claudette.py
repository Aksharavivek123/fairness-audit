"""CLAUDETTE / Unfair-ToS (Lippi et al., 2019). 50 online Terms of Service, sentence-level labels
for 8 unfairness categories. Primary loader: LexGLUE `unfair_tos` via Hugging Face datasets
(needs internet). Fallback: parse the Zenodo tarball (best-effort, structure must be verified)."""
from pathlib import Path
import tarfile
import pandas as pd
from .common import clean_text

CATEGORIES = ["Limitation of liability", "Unilateral termination", "Unilateral change", "Content removal",
              "Contract by using", "Choice of law", "Jurisdiction", "Arbitration"]


def load_claudette_lexglue() -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset("coastalcph/lex_glue", "unfair_tos")
    rows = []
    for split in ["train", "validation", "test"]:
        for i, ex in enumerate(ds[split]):
            labs = [CATEGORIES[j] for j in ex["labels"]]
            rows.append({"id": f"claudette_{split}_{i}", "text": clean_text(ex["text"]), "labels": labs,
                         "unfair": int(len(labs) > 0), "official_split": split,
                         "group_id": f"claudette_{split}", "source": "CLAUDETTE", "domain": "legal"})
    return pd.DataFrame(rows)


def inspect_zenodo(raw_dir):
    """Print the tarball structure so the parser can be adapted if the layout differs."""
    tgz = next(Path(raw_dir).rglob("unfair_tos.tar.gz"))
    with tarfile.open(tgz) as t:
        return [m.name for m in t.getmembers()][:60]


def load_claudette(raw_dir=None) -> pd.DataFrame:
    """Cached loader: DATA_ROOT/CLAUDETTE/claudette_lexglue.csv is used if present, otherwise the
    LexGLUE copy is downloaded once (needs internet) and cached there."""
    import json
    cache = Path(raw_dir) / "CLAUDETTE" / "claudette_lexglue.csv" if raw_dir else None
    if cache is not None and cache.exists():
        d = pd.read_csv(cache)
        d["labels"] = d["labels"].map(json.loads)
        return d
    try:
        d = load_claudette_lexglue()
    except Exception as e:  # no internet / HF blocked
        raise RuntimeError(
            "LexGLUE unfair_tos could not be loaded (needs internet access to Hugging Face). "
            f"Original error: {e}. Run on Kaggle/Colab with internet, or place claudette_lexglue.csv in DATA_ROOT/CLAUDETTE/."
        )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        d.assign(labels=d["labels"].map(json.dumps)).to_csv(cache, index=False)
    return d
