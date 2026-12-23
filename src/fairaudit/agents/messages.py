from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Segment:
    idx: int
    text: str


@dataclass
class Detection:
    score: float                    # calibrated P(biased / unfair)
    labels: list = field(default_factory=list)   # e.g. CLAUDETTE categories


@dataclass
class Explanation:
    spans: list                     # flagged words / phrases (edit targets for Agent 3)
    rationale: str = ""


@dataclass
class SegmentResult:
    idx: int
    text: str
    domain: str
    domain_conf: float
    detection: Optional[Detection] = None
    explanation: Optional[Explanation] = None
    revision: Optional[str] = None
    verdict: Optional[dict] = None
    status: str = "clean"           # clean | revised_verified | needs_human
    reason: str = ""
    attempts: int = 0
    trace: list = field(default_factory=list)


@dataclass
class AuditReport:
    doc_id: str
    segments: list
    doc_score: float
    flag_rate: float
    n_verified: int
    n_human: int
    warnings: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)
