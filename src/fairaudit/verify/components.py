"""Verifier components. Heavy models are lazy-loaded; every component is a plain callable so the
orchestrator and tests can swap in stubs."""
import math
import re
import numpy as np
import torch


class NLI:
    """Bidirectional NLI (e.g. cross-encoder/nli-deberta-v3-base, roberta-large-mnli)."""

    def __init__(self, model_name="cross-encoder/nli-deberta-v3-base", device=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.id2 = {int(k): v.lower() for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def probs(self, premise, hypothesis):
        enc = self.tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        p = torch.softmax(self.model(**enc).logits, -1)[0].cpu().numpy()
        return {self.id2[i]: float(p[i]) for i in range(len(p))}

    def bidirectional(self, a, b):
        ab, ba = self.probs(a, b), self.probs(b, a)
        g = lambda d, k: next((v for kk, v in d.items() if kk.startswith(k)), 0.0)
        return {"contradiction": max(g(ab, "contra"), g(ba, "contra")), "entailment": min(g(ab, "entail"), g(ba, "entail"))}


class Embedder:
    """Mean-pooled sentence embeddings (e.g. sentence-transformers/all-MiniLM-L6-v2) without the ST dependency."""

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", device=None):
        from transformers import AutoModel, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts, bs=64):
        # batched: the router fits on ~4,000 texts while the LLM and detectors already occupy the GPU
        texts, out = list(texts), []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
        return torch.cat(out).numpy()

    def cosine(self, a, b):
        e = self.encode([a, b])
        return float(e[0] @ e[1])


class LMFluency:
    """Per-token perplexity under a small causal LM (distilgpt2 by default). Lower = more fluent."""

    def __init__(self, model_name="distilgpt2", device=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()
    def perplexity(self, text):
        bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.cls_token_id
        ids = self.tok(text, return_tensors="pt", truncation=True, max_length=256).input_ids.to(self.device)
        if bos is not None:
            ids = torch.cat([torch.tensor([[bos]], device=self.device), ids], 1)
        out = self.model(ids, labels=ids)
        return float(math.exp(min(out.loss.item(), 20)))


def word_edit_distance(a: str, b: str) -> float:
    """Normalised word-level Levenshtein distance in [0,1]."""
    x, y = a.split(), b.split()
    if not x and not y:
        return 0.0
    dp = list(range(len(y) + 1))
    for i in range(1, len(x) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(y) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (x[i - 1] != y[j - 1]))
            prev = cur
    return dp[-1] / max(len(x), len(y))


# ------------ legal entity preservation ------------
_PATTERNS = {
    "money": r"(?:[$€£₹]|USD|EUR|INR|Rs\.?)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand|crore|lakh))?",
    "percent": r"\d+(?:\.\d+)?\s?%",
    "duration": r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|thirty|sixty|ninety)\s*(?:\(\d+\)\s*)?(?:day|week|month|year)s?\b",
    "date": r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})\b",
    "number": r"\b\d[\d,]*(?:\.\d+)?\b",
    "party": r"\b(?:Company|Licensor|Licensee|Customer|Supplier|Distributor|Franchisee|Franchisor|Buyer|Seller|Provider|Client|Vendor|Lessor|Lessee|User|Users|You|We|Us)\b",
}


def extract_entities(text):
    found = {}
    for k, pat in _PATTERNS.items():
        found[k] = sorted({re.sub(r"\s+", " ", m.group()).strip().lower() for m in re.finditer(pat, text, flags=re.I if k in ("money", "duration", "date") else 0)})
    return found


def entity_preservation(orig: str, rev: str):
    """Fraction of numeric/party entities of the ORIGINAL still present in the revision (1.0 = all kept)."""
    eo, er = extract_entities(orig), extract_entities(rev)
    total = kept = 0
    missing = {}
    for k in ("money", "percent", "duration", "date", "number", "party"):
        for e in eo[k]:
            total += 1
            if e in er[k] or e in " ".join(sum(er.values(), [])):
                kept += 1
            else:
                missing.setdefault(k, []).append(e)
    return (kept / total if total else 1.0), missing
