"""Verification panel (Agent 4). Components are injected so the panel is testable and so the
verification detector is a DIFFERENT model from the reward detector used during DPO."""
from dataclasses import dataclass, field
from typing import Callable, Optional
from .components import word_edit_distance, entity_preservation


@dataclass
class Thresholds:
    max_contradiction: float = 0.5       # news: bidirectional NLI contradiction
    min_similarity: float = 0.80         # SBERT cosine
    min_bias_drop: float = 0.15          # verifier-detector probability drop
    max_final_score: float = 0.5         # revised text must score below this
    max_edit: float = 0.6                # over-editing guard
    max_ppl_ratio: float = 3.0           # fluency: ppl(rev)/ppl(orig)
    min_entity_keep: float = 1.0         # legal: all numbers/parties preserved

    @classmethod
    def from_dict(cls, d):
        """Build from a calibration file; unknown keys are ignored, missing keys keep their defaults."""
        return cls(**{k: float(v) for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


@dataclass
class Verdict:
    passed: bool
    scores: dict
    failures: list = field(default_factory=list)

    def feedback(self):
        msgs = {"contradiction": "Revision contradicts the original; keep every factual claim.",
                "similarity": "Revision drifted semantically; make smaller, local edits.",
                "bias_drop": "Bias was not reduced enough; neutralise the flagged words/phrases.",
                "still_biased": "Verifier still scores the text as biased/unfair.",
                "over_edit": "Too much was rewritten; change only the flagged spans.",
                "fluency": "Revision is less fluent than the original; fix grammar.",
                "entities": "Numbers/dates/parties changed; restore them exactly."}
        return " ".join(msgs[f] for f in self.failures)


class VerifierPanel:
    def __init__(self, domain: str, detector: Callable[[str], float], nli=None, embedder=None, fluency=None, thresholds: Optional[Thresholds] = None, legal_rules: str = "v2"):
        self.domain, self.detector, self.nli, self.emb, self.flu = domain, detector, nli, embedder, fluency
        self.t = thresholds or Thresholds()
        self.legal_rules = legal_rules

    def verify(self, orig: str, rev: str, categories=None) -> Verdict:
        """News: factual-preservation rules. Legal with `categories`: controlled, disclosed changes
        (verify/legal_verifier.py), because a fair clause is meant to change rights or obligations."""
        if self.domain == "legal" and categories is not None and self.legal_rules == "v2":
            from .legal_verifier import verify_legal
            return verify_legal(orig, rev, categories, fluency=self.flu, nli=self.nli)
        t, s, fails = self.t, {}, []
        p0, p1 = float(self.detector(orig)), float(self.detector(rev))
        s.update(score_orig=p0, score_rev=p1, bias_drop=p0 - p1)
        if p0 - p1 < t.min_bias_drop:
            fails.append("bias_drop")
        if p1 >= t.max_final_score:
            fails.append("still_biased")
        s["edit"] = word_edit_distance(orig, rev)
        if s["edit"] > t.max_edit:
            fails.append("over_edit")
        if self.emb is not None:
            s["similarity"] = self.emb.cosine(orig, rev)
            if s["similarity"] < t.min_similarity:
                fails.append("similarity")
        if self.nli is not None:
            nl = self.nli.bidirectional(orig, rev)
            s.update(contradiction=nl["contradiction"], entailment=nl["entailment"])
            # legal rewriting intentionally changes meaning slightly: only flag contradiction in NEWS
            if self.domain == "news" and nl["contradiction"] > t.max_contradiction:
                fails.append("contradiction")
        if self.flu is not None:
            r = self.flu.perplexity(rev) / max(self.flu.perplexity(orig), 1e-6)
            s["ppl_ratio"] = r
            if r > t.max_ppl_ratio:
                fails.append("fluency")
        if self.domain == "legal":
            keep, missing = entity_preservation(orig, rev)
            s["entity_keep"] = keep
            s["entity_missing"] = missing
            if keep < t.min_entity_keep:
                fails.append("entities")
        return Verdict(passed=not fails, scores=s, failures=fails)
