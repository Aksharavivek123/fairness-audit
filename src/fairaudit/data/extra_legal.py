"""Extra legal text sources used ONLY to diversify the router's legal class (never for fairness labels).

  LEDGAR            : contract provisions from SEC filings (LexGLUE `ledgar`, Tuggener et al., 2020)
  PRIVACY_POLICIES  : privacy-policy segments (LegalBench `privacy_policy_qa`, from PrivacyQA, Ravichander et al., 2019)
  CONSUMER_CONTRACTS: consumer terms excerpts (LegalBench `consumer_contracts_qa`)

Plain-language consumer legal text (privacy policies, consumer terms) is the style a router trained only on
formal contracts (CUAD) misses. Texts that also occur in CLAUDETTE are dropped by the caller.
"""
import io
import urllib.request

import pandas as pd

from .common import clean_text

LB = "https://huggingface.co/datasets/nguha/legalbench/resolve/main/data/{task}/{split}.tsv"


def _frame(texts, source, prefix):
    t = [clean_text(x) for x in texts]
    d = pd.DataFrame({"text": t}).drop_duplicates("text")
    d = d[d.text.str.split().str.len().between(5, 200)].reset_index(drop=True)
    d["group_id"] = [f"{prefix}_{i}" for i in range(len(d))]
    d["source"] = source
    return d


def load_ledgar(n=4000, seed=0):
    from datasets import load_dataset
    ds = load_dataset("coastalcph/lex_glue", "ledgar", split="train")
    d = _frame(ds["text"], "LEDGAR", "ledgar")
    return d.sample(min(n, len(d)), random_state=seed).reset_index(drop=True)


def _legalbench(task):
    frames = []
    for split in ("train", "test"):
        try:
            raw = urllib.request.urlopen(LB.format(task=task, split=split), timeout=60).read().decode("utf-8")
            frames.append(pd.read_csv(io.StringIO(raw), sep="\t", dtype=str, keep_default_na=False))
        except Exception as e:  # a split may not exist
            print(f"legalbench {task}/{split}: {e}")
    if not frames:
        raise RuntimeError(f"legalbench {task} could not be downloaded")
    d = pd.concat(frames, ignore_index=True)
    # the passage column = the text column with the longest mean length (questions and answers are short)
    cols = [c for c in d.columns if c not in ("index", "answer", "label")]
    col = max(cols, key=lambda c: d[c].str.len().mean())
    return d[col].tolist(), col


def load_privacy_policies(n=4000, seed=0):
    texts, col = _legalbench("privacy_policy_qa")
    d = _frame(texts, "PRIVACY_POLICIES", "pp")
    d.attrs["column"] = col
    return d.sample(min(n, len(d)), random_state=seed).reset_index(drop=True)


def load_consumer_contracts(seed=0):
    texts, col = _legalbench("consumer_contracts_qa")
    d = _frame(texts, "CONSUMER_CONTRACTS", "cc")
    d.attrs["column"] = col
    return d
