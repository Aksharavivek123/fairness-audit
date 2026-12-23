"""Orchestrator: segment -> route -> Detection -> Explanation -> Revision -> Verification (retry loop)
with abstention to human review. Components are injected callables (real models or stubs).

Statuses
  clean             : below the bias threshold
  revised_verified  : revision passed the verifier panel
  needs_human       : router unsure, detector in the uncertain band, OCR low confidence, or
                      verification failed after the allowed retries (never auto-accept)
"""
from dataclasses import dataclass
from typing import Callable, Dict, Optional
import numpy as np

from .messages import Detection, Explanation, SegmentResult, AuditReport
from ..data.common import split_sentences, segment_clauses


@dataclass
class Policy:
    flag_threshold: float = 0.6        # >= : flagged for revision
    clean_threshold: float = 0.4       # <  : clean; in between: uncertain -> human
    min_router_conf: float = 0.7
    max_retries: int = 2
    min_ocr_conf: float = 60.0


@dataclass
class Components:
    router: Callable[[str], tuple]                       # text -> (domain in {'news','legal','unsure'}, confidence)
    detectors: Dict[str, Callable[[str], Detection]]     # domain -> detector
    explainer: Callable[[str, str], Explanation]         # (domain, text) -> Explanation
    reviser: Callable[[str, str, list, Optional[str]], str]   # (domain, text, spans, feedback) -> revised text
    verifiers: Dict[str, object]                         # domain -> VerifierPanel


def segment(text: str, domain_hint: Optional[str] = None):
    """Sentences for news, clause-sized spans for contracts; defaults to sentences."""
    if domain_hint == "legal":
        return [t for _, _, t in segment_clauses(text)] or split_sentences(text)
    return split_sentences(text)


class Orchestrator:
    def __init__(self, comp: Components, policy: Optional[Policy] = None, on_event: Optional[Callable] = None):
        self.c, self.p = comp, policy or Policy()
        self.on_event = on_event or (lambda *a, **k: None)

    def audit_segment(self, idx, text, ocr_low=False) -> SegmentResult:
        p, c = self.p, self.c
        domain, conf = c.router(text)
        r = SegmentResult(idx=idx, text=text, domain=domain, domain_conf=float(conf))
        r.trace.append({"agent": "router", "domain": domain, "conf": float(conf)})
        if domain not in c.detectors or conf < p.min_router_conf:
            r.status, r.reason = "needs_human", "router unsure about domain"
            return r
        det = c.detectors[domain](text)
        r.detection = det
        r.trace.append({"agent": "detection", "score": det.score, "labels": det.labels})
        if det.score < p.clean_threshold:
            r.status = "clean"
            return r
        if det.score < p.flag_threshold:
            r.status, r.reason = "needs_human", "detector in uncertain band"
            return r
        if ocr_low:
            r.status, r.reason = "needs_human", "low OCR confidence"
            return r
        r.explanation = c.explainer(domain, text)
        r.trace.append({"agent": "explanation", "spans": r.explanation.spans})
        feedback = None
        for attempt in range(p.max_retries + 1):
            r.attempts = attempt + 1
            rev = c.reviser(domain, text, r.explanation.spans, feedback)
            v = c.verifiers[domain].verify(text, rev, categories=det.labels if domain == "legal" else None)
            r.trace.append({"agent": "revision", "attempt": attempt, "text": rev})
            r.trace.append({"agent": "verification", "attempt": attempt, "passed": v.passed, "failures": v.failures, "scores": v.scores})
            self.on_event(idx, attempt, v)
            if v.passed:
                r.revision, r.verdict, r.status = rev, {"passed": True, **v.scores}, "revised_verified"
                return r
            feedback = v.feedback()
            r.revision, r.verdict = rev, {"passed": False, "failures": v.failures, **v.scores}
        r.status, r.reason = "needs_human", f"verification failed after {p.max_retries + 1} attempts: {r.verdict['failures']}"
        return r

    def audit(self, text: str, doc_id="doc", ocr_conf: Optional[float] = None, domain_hint=None) -> AuditReport:
        warns = []
        ocr_low = ocr_conf is not None and ocr_conf < self.p.min_ocr_conf
        if ocr_low:
            warns.append(f"OCR confidence {ocr_conf:.0f} < {self.p.min_ocr_conf:.0f}: flagged segments sent to human review")
        if domain_hint is None:
            probe, _ = self.c.router(text[:2000])
            domain_hint = probe if probe in ("news", "legal") else None
        segs = segment(text, domain_hint)
        res = [self.audit_segment(i, s, ocr_low) for i, s in enumerate(segs)]
        scores = [r.detection.score for r in res if r.detection]
        flagged = [r for r in res if r.detection and r.detection.score >= self.p.clean_threshold]
        return AuditReport(
            doc_id=doc_id, segments=res,
            doc_score=float(np.mean(sorted(scores)[-3:])) if scores else 0.0,
            flag_rate=len(flagged) / max(1, len(res)),
            n_verified=sum(r.status == "revised_verified" for r in res),
            n_human=sum(r.status == "needs_human" for r in res), warnings=warns)
