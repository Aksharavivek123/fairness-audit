"""Build real components for the orchestrator from trained artefacts (used by stages, app and notebooks)."""
import json
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from ..detect.train_encoder import Detector
from ..explain.attribution import attribute_words, norm
from ..verify.panel import VerifierPanel, Thresholds
from ..verify.components import NLI, Embedder, LMFluency
from ..revise.llm import load_lm, generate, make_prompt
from .messages import Detection, Explanation
from .orchestrator import Components
from ..data.claudette import CATEGORIES

STOP = set("the a an of to in on for and or but with by at from as is are was were be been it its this that these those he she they his her their".split())


def score_fn(det: Detector, task):
    if task == "binary":
        return lambda texts: np.asarray(det.proba(list(texts)))
    return lambda texts: 1 - np.prod(1 - np.asarray(det.proba(list(texts))), axis=1)


def explain_spans(model, tok, text, k=2, method="ig"):
    sc, sp = attribute_words(model, tok, text, method=method)
    order = [i for i in np.argsort(-sc) if norm(sp[i][0]) and norm(sp[i][0]) not in STOP and sc[i] > 0]
    return [re.sub(r"^\W+|\W+$", "", sp[i][0]) for i in order[:k]]


class EmbeddingRouter:
    """Contextual router: logistic regression on frozen sentence embeddings; 'unsure' below min_conf."""

    def __init__(self, embedder, router_csv, min_conf=0.7):
        from sklearn.linear_model import LogisticRegression
        d = pd.read_csv(router_csv)
        d = d[d.split == "train"].sample(min(4000, (d.split == "train").sum()), random_state=0)
        self.emb, self.min_conf = embedder, min_conf
        self.clf = LogisticRegression(max_iter=1000).fit(embedder.encode(d.text.tolist()), d.y)

    def __call__(self, text):
        p = self.clf.predict_proba(self.emb.encode([text]))[0]
        dom = "legal" if p[1] >= 0.5 else "news"
        return (dom if max(p) >= self.min_conf else "unsure"), float(max(p))


def load_all(cfg, v2_dir, model_root, adapter=None, with_nli=True):
    M = cfg["models"]
    mr = Path(model_root)
    det = {
        "news_reward": Detector(mr / "news_reward" / "seed0" / "best"),
        "news_verifier": Detector(mr / "news_verifier" / "seed0" / "best"),
        "legal_reward": Detector(mr / "legal_reward" / "seed0" / "best"),
        "legal_verifier": Detector(mr / "legal_verifier" / "seed0" / "best"),
    }
    emb = Embedder(M["embedder"])
    nli = NLI(M["nli"]) if with_nli else None
    flu = LMFluency(M["fluency"])
    lm, tok = (None, None)
    if adapter is not False:
        lm, tok = load_lm(M["lm"], adapter_dir=adapter, load_4bit=cfg["revise"].get("load_4bit", False))
    return {"det": det, "emb": emb, "nli": nli, "flu": flu, "lm": lm, "tok": tok}


def build_components(cfg, A, v2_dir, policy_spans=True, span_mode="ig", span_k=2, accept_all=False, span_method="ig", thresholds=None):
    """span_method: attribution used for spans ('ig' or 'occlusion'); thresholds: {domain: Thresholds} or None for defaults."""
    det = A["det"]
    sf = {"news": score_fn(det["news_reward"], "binary"), "legal": score_fn(det["legal_reward"], "multilabel")}
    vf = {"news": score_fn(det["news_verifier"], "binary"), "legal": score_fn(det["legal_verifier"], "multilabel")}

    def detector(domain):
        def f(text):
            s = float(sf[domain]([text])[0])
            labels = []
            if domain == "legal":
                p = det["legal_reward"].proba([text])[0]
                labels = [CATEGORIES[i] for i in range(len(CATEGORIES)) if p[i] > 0.5]
            return Detection(score=s, labels=labels)
        return f

    def explainer(domain, text):
        d = det["news_reward" if domain == "news" else "legal_reward"]
        if not policy_spans:
            sp = []
        elif span_mode == "random":
            w = [x for x in text.split() if norm(x) and norm(x) not in STOP]
            sp = list(np.random.default_rng(abs(hash(text)) % 2**32).choice(w, min(span_k, len(w)), replace=False)) if w else []
        else:
            sp = explain_spans(d.model, d.tok, text, k=span_k, method=span_method)
        return Explanation(spans=sp, rationale=("These words most increase the detector's bias/unfairness score: " + ", ".join(sp)) if sp else "")

    def reviser(domain, text, spans, feedback):
        return generate(A["lm"], A["tok"], [make_prompt(text, spans, domain, feedback)], max_new_tokens=96)[0][0] or text

    class Always:
        def verify(self, o, r, categories=None):
            from ..verify.panel import Verdict
            return Verdict(True, {"bias_drop": float(vf["news"]([o])[0] - vf["news"]([r])[0])})
    panels = {d: (Always() if accept_all else VerifierPanel(d, (lambda dd: (lambda t: float(vf[dd]([t])[0])))(d), A["nli"], A["emb"], A["flu"], (thresholds or {}).get(d))) for d in ("news", "legal")}
    router = EmbeddingRouter(A["emb"], Path(v2_dir) / "router.csv")
    return Components(router=router, detectors={"news": detector("news"), "legal": detector("legal")}, explainer=explainer, reviser=reviser, verifiers=panels), sf, vf
