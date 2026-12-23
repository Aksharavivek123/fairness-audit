"""BABE (Spinde et al., 2021). SG2 is the main BABE set (3.7k sentences, with article group ids);
SG1 and MBIC are earlier subsets that overlap SG2 almost completely. The first-review notebook
used MBIC only (1.7k rows)."""
import ast
from pathlib import Path
import pandas as pd
from .common import clean_text


def _read(p):
    return pd.read_csv(p, sep=";", encoding="utf-8-sig", engine="python", quotechar='"')


def load_babe(raw_dir) -> pd.DataFrame:
    raw = Path(raw_dir)
    base = next((p for p in [raw / "BABE", raw / "BABE" / "data", raw / "babe" / "data", raw] if (p / "final_labels_SG2.csv").exists()), None)
    if base is None:
        raise FileNotFoundError(f"final_labels_SG2.csv not found under {raw}")
    frames = []
    for name in ["SG2", "SG1", "MBIC"]:  # SG2 first => preferred on duplicates
        f = base / f"final_labels_{name}.csv"
        if f.exists():
            d = _read(f)
            d["file"] = name
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].map(clean_text)
    df = df[df.text.str.len() > 0]
    df = df.drop_duplicates(subset="text", keep="first")
    df = df[df.label_bias.isin(["Biased", "Non-biased"])].copy()  # drops 'No agreement'
    df["label"] = (df.label_bias == "Biased").astype(int)

    def words(v):
        try:
            return [w for w in ast.literal_eval(v) if isinstance(w, str)] if isinstance(v, str) else []
        except Exception:
            return []

    df["biased_words"] = df["biased_words"].map(words)
    gid = df["group_id"] if "group_id" in df.columns else None
    df["group_id"] = [f"babe_{g}" if pd.notna(g) else f"babe_{l}" for g, l in zip(gid if gid is not None else [None] * len(df), df["news_link"])]
    df["outlet"] = df["outlet"].astype(str).str.strip().str.lower()
    df["source"], df["domain"] = "BABE", "news"
    df = df.reset_index(drop=True)
    df["id"] = [f"babe_{i}" for i in range(len(df))]
    return df[["id", "text", "label", "biased_words", "outlet", "topic", "type", "group_id", "source", "domain"]]
