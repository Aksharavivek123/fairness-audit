"""Leakage-safe splits: every group (article, contract, ToS doc, revision) lives in exactly one split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit


def grouped_split(df, group_col="group_id", label_col=None, fracs=(0.7, 0.15, 0.15), seed=42):
    """Return df with a 'split' column in {train,val,test}. Stratifies on label_col when given."""
    assert abs(sum(fracs) - 1) < 1e-6
    df = df.reset_index(drop=True).copy()
    groups = df[group_col].values
    y = df[label_col].values if label_col else np.zeros(len(df), dtype=int)
    k = int(round(1 / fracs[2]))  # e.g. 15% -> ~7 folds
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = list(sgk.split(df, y, groups))
    test_idx = folds[0][1]
    rest = np.setdiff1d(np.arange(len(df)), test_idx)
    val_frac = fracs[1] / (fracs[0] + fracs[1])
    kv = max(2, int(round(1 / val_frac)))
    sgk2 = StratifiedGroupKFold(n_splits=kv, shuffle=True, random_state=seed + 1)
    sub = df.iloc[rest]
    f2 = list(sgk2.split(sub, y[rest], groups[rest]))
    val_idx = rest[f2[0][1]]
    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    return df


def assert_no_group_overlap(df, group_col="group_id", split_col="split"):
    g = df.groupby(group_col)[split_col].nunique()
    bad = g[g > 1]
    assert len(bad) == 0, f"{len(bad)} groups appear in more than one split"
    return True


def kfold_groups(df, group_col="group_id", label_col=None, n_splits=5, seed=42):
    y = df[label_col].values if label_col else np.zeros(len(df), dtype=int)
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(df, y, df[group_col].values))
