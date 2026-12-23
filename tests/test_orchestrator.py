import sys
sys.path.insert(0, "src")
from fairaudit.agents.orchestrator import Orchestrator, Components, Policy
from fairaudit.agents.messages import Detection, Explanation
from fairaudit.agents.report import to_html
from fairaudit.verify.panel import VerifierPanel

BAD = {"disgraceful", "viciously", "unilaterally"}


def det_news(t):
    return Detection(score=0.95 if any(b in t for b in BAD) else (0.5 if "maybe" in t.lower() else 0.05))


def mk(reviser):
    panel = {"news": VerifierPanel("news", lambda t: det_news(t).score), "legal": VerifierPanel("legal", lambda t: det_news(t).score)}
    comp = Components(router=lambda t: ("legal", 0.9) if "Licensee" in t else (("news", 0.95) if "xyzzy" not in t else ("unsure", 0.4)),
                      detectors={"news": det_news, "legal": det_news},
                      explainer=lambda d, t: Explanation([w for w in BAD if w in t], "bias words"),
                      reviser=reviser, verifiers=panel)
    return Orchestrator(comp, Policy(max_retries=2))


def good(d, t, spans, fb):
    return " ".join(w for w in t.split() if w not in spans)


def test_clean_revised_and_uncertain():
    o = mk(good)
    r = o.audit("The mayor met voters. The disgraceful senator attacked the plan. Maybe it will pass.")
    st = {s.text: s.status for s in r.segments}
    assert st["The mayor met voters."] == "clean"
    assert st["The disgraceful senator attacked the plan."] == "revised_verified"
    assert st["Maybe it will pass."] == "needs_human"
    assert r.n_verified == 1 and r.n_human == 1 and "<mark>" in to_html(r)


def test_retry_loop_uses_feedback_then_succeeds():
    calls = []

    def rev(d, t, spans, fb):
        calls.append(fb)
        return t if len(calls) == 1 else good(d, t, spans, fb)
    r = mk(rev).audit("The disgraceful senator attacked the plan.")
    assert r.segments[0].status == "revised_verified" and r.segments[0].attempts == 2 and calls[1]


def test_abstains_after_failed_retries_and_on_low_ocr_and_router():
    r = mk(lambda d, t, s, f: t).audit("The disgraceful senator attacked the plan.")
    assert r.segments[0].status == "needs_human" and r.segments[0].attempts == 3
    r2 = mk(good).audit("The disgraceful senator attacked the plan.", ocr_conf=30)
    assert r2.segments[0].status == "needs_human" and r2.warnings
    r3 = mk(good).audit("xyzzy thing.")
    assert r3.segments[0].status == "needs_human"
