"""Shared app core: builds the orchestrator (real trained models, or a clearly-labelled DEMO mode)."""
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fairaudit.agents.messages import Detection, Explanation
from fairaudit.agents.orchestrator import Components, Orchestrator, Policy
from fairaudit.verify.panel import VerifierPanel

FEEDBACK_FILE = Path(os.environ.get("FEEDBACK_FILE", "feedback.jsonl"))

# ---- DEMO mode: transparent heuristics so the UI works without trained models -------------
LOADED = {"disgraceful", "notorious", "infamous", "radical", "shocking", "brutal", "so-called", "outrageous", "slammed", "blasted",
          "regime", "bizarre", "ludicrous", "extremist", "disgraced", "propaganda", "vicious", "viciously"}
SWAP = {"slammed": "criticised", "blasted": "criticised", "regime": "government", "viciously": "strongly", "vicious": "strong"}
UNFAIR = [r"at any time without (?:prior )?notice", r"sole discretion", r"may (?:change|modify) (?:these|the) terms", r"binding arbitration",
          r"not (?:be )?liable for any", r"waive[s]? (?:any|all)", r"unilateral"]


def _w(t):
    return re.sub(r"\W", "", t.lower())


def demo_components():
    def det_news(t):
        n = sum(_w(w) in LOADED for w in t.split())
        return Detection(score=min(0.97, 0.05 + 0.45 * n))

    def det_legal(t):
        n = sum(bool(re.search(p, t, re.I)) for p in UNFAIR)
        return Detection(score=min(0.97, 0.05 + 0.45 * n), labels=["demo-rule"] if n else [])

    def router(t):
        legal = len(re.findall(r"\b(shall|hereby|agreement|licensee|licensor|terminate|liable|you agree|terms)\b", t, re.I))
        return ("legal", 0.9) if legal >= 2 else ("news", 0.85)

    def explainer(d, t):
        sp = [w.strip(".,;:") for w in t.split() if _w(w) in LOADED] if d == "news" else [m.group(0) for p in UNFAIR for m in [re.search(p, t, re.I)] if m]
        return Explanation(sp, "DEMO rules matched: " + ", ".join(sp))

    def reviser(d, t, spans, fb):
        if d == "news":
            out = " ".join(SWAP.get(_w(w), "") if _w(w) in LOADED else w for w in t.split())
            return re.sub(r"\s+", " ", out).strip()
        return re.sub(r"at any time without (?:prior )?notice", "with reasonable prior notice", t, flags=re.I).replace("sole discretion", "reasonable discretion")
    panels = {"news": VerifierPanel("news", lambda t: det_news(t).score), "legal": VerifierPanel("legal", lambda t: det_legal(t).score)}
    return Components(router, {"news": det_news, "legal": det_legal}, explainer, reviser, panels)


_ORCH = None


def get_orchestrator():
    global _ORCH
    if _ORCH is not None:
        return _ORCH
    cfgp = os.environ.get("FAIRAUDIT_CONFIG")
    if cfgp and os.environ.get("DEMO_MODE", "0") != "1":
        from fairaudit.pipeline.stages import load_cfg
        from fairaudit.agents.factory import load_all, build_components
        from fairaudit.paths import MODEL_ROOT, V2_DIR
        cfg = load_cfg(cfgp)
        ad = MODEL_ROOT / "lora_sft"   # the final news rewriter; DPO gave no gain in development (paper Section 6.4)
        A = load_all(cfg, V2_DIR, MODEL_ROOT, adapter=ad)
        comp, _, _ = build_components(cfg, A, V2_DIR)
        _ORCH, mode = Orchestrator(comp, Policy()), "trained models"
    else:
        _ORCH, mode = Orchestrator(demo_components(), Policy()), "DEMO (heuristic rules, not the trained models)"
    _ORCH.mode = mode
    return _ORCH


def log_feedback(doc_id, idx, decision, original, revision, edited=None):
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_FILE, "a") as f:
        f.write(json.dumps({"t": time.time(), "doc": doc_id, "segment": idx, "decision": decision, "original": original, "revision": revision, "edited": edited}) + "\n")
