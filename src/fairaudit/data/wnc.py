"""Wiki Neutrality Corpus (Pryzant et al., 2020): biased->neutral Wikipedia edit pairs.

IMPORTANT: WNC is Wikipedia, not news. Edited words (biased - neutral) are free gold rationales.
Line format of biased.full: id \\t pre_tok \\t post_tok \\t pre_text \\t post_text \\t pos \\t dep.
"""
import difflib
from pathlib import Path
import pandas as pd
from .common import clean_text


def find_wnc_file(raw_dir, name="biased.full"):
    for p in Path(raw_dir).rglob(name):
        return p
    raise FileNotFoundError(f"{name} not found under {raw_dir}")


def edit_words(pre: str, post: str):
    a, b = pre.split(), post.split()
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    removed = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "delete"):
            removed.extend(a[i1:i2])
    return removed


def load_wnc(raw_dir, n=None, seed=42, name="biased.word.train", max_words=80) -> pd.DataFrame:
    """Load pairs. `biased.word.*` files are the word-level (single-edit) subsets, cleanest for
    rationale evaluation; `biased.full` is the entire set."""
    f = find_wnc_file(raw_dir, name)
    rows = []
    with open(f, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            pre, post = clean_text(p[3]), clean_text(p[4])
            if not pre or not post or pre == post or len(pre.split()) > max_words:
                continue
            rows.append({"revision_id": p[0], "biased_text": pre, "neutral_text": post})
    df = pd.DataFrame(rows).drop_duplicates(subset=["biased_text", "neutral_text"])
    if n and len(df) > n:
        df = df.sample(n=n, random_state=seed)
    df = df.reset_index(drop=True)
    df["rationale_words"] = [edit_words(a, b) for a, b in zip(df.biased_text, df.neutral_text)]
    df["group_id"] = "wnc_" + df.revision_id.astype(str)
    df["pair_id"] = [f"wnc_{i}" for i in range(len(df))]
    df["source"], df["domain"] = "WNC", "news"
    return df
