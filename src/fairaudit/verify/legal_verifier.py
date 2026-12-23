"""Legal verification rules (v2): controlled, disclosed changes instead of "same meaning".

A fair rewrite of an unfair clause is SUPPOSED to change rights or obligations (add a notice period, an opt-out, an
exception for gross negligence). The news rules (no NLI contradiction, high semantic similarity, small symmetric edit,
lower bias-detector score) reject exactly those changes: on the 230 held-out clauses, 156 of the 163 base-model
rewrites that added the right remedy and kept every entity were rejected, mostly by the topic detector (a fairer
termination clause is still a termination clause) and by the similarity / edit checks. Inspection also showed the
meaning checks catching real damage (a rewrite that dropped the termination conditions), so the replacement is
asymmetric: additions are allowed, losing the original's content is not.

A rewrite passes when:
  remedy     it adds the remedy for EVERY predicted category (verify/legal_remedy.py)
  retention  at least `min_retention` of the original's content words are still there (nothing silently dropped)
  entities   every number, amount, date and party is kept
  additions  it adds at most `max_added_words` words (no unrelated clauses bolted on)
  fluency    perplexity ratio <= `max_ppl_ratio`
NLI contradiction is no longer an automatic rejection for being "different". A rewrite that passes every rule
above but that NLI says contradicts the original is marked `rights_changed` and routed to a person for sign-off,
with the change shown. Inspection found both legitimate fixes there (governing law -> the consumer's country)
and real errors ("in appropriate circumstances" -> "inappropriate"; an invented new term), so neither silent
acceptance nor silent rejection is right. The audit report lists the added and removed text for every rewrite.
"""
import difflib
import re
from dataclasses import dataclass

from .components import entity_preservation
from .legal_remedy import remedy_check
from .panel import Verdict

STOP = set("""a an the and or of to in on for by with at from as is are be been was were this that these those it its
we us our you your they their he she his her them any all such shall will may can must not no nor if then than so
which who whom whose what when where how under upon into out over also other each per via between without within""".split())


@dataclass
class LegalThresholds:
    min_retention: float = 0.85
    max_added_words: int = 45
    max_ppl_ratio: float = 3.0


def _content(text):
    toks = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    return {t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks if t not in STOP}


def retention(orig, rev):
    o = _content(orig)
    return len(o & _content(rev)) / len(o) if o else 1.0


def changes(orig, rev):
    """Word-level diff: (added spans, removed spans) as strings, for disclosure in the audit report."""
    a, b = orig.split(), rev.split()
    al, bl = [w.lower().strip(".,;:()\"'`") for w in a], [w.lower().strip(".,;:()\"'`") for w in b]
    add, rem = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=al, b=bl, autojunk=False).get_opcodes():
        if tag in ("replace", "delete") and i2 > i1:
            rem.append(" ".join(a[i1:i2]))
        if tag in ("replace", "insert") and j2 > j1:
            add.append(" ".join(b[j1:j2]))
    return add, rem


def verify_legal(orig, rev, categories, fluency=None, nli=None, t=None, contradiction=None):
    t = t or LegalThresholds()
    fails, s = [], {}
    if not rev or rev.strip() == orig.strip():
        fails.append("unchanged")
    ok, found = remedy_check(orig, rev, categories or [])
    s["remedies_added"] = found
    if not categories:
        fails.append("no_category")
    elif not ok:
        fails.append("no_remedy")
    s["retention"] = retention(orig, rev)
    if s["retention"] < t.min_retention:
        fails.append("lost_content")
    keep, missing = entity_preservation(orig, rev)
    s["entity_keep"], s["entity_missing"] = keep, missing
    if keep < 1.0:
        fails.append("entities")
    add, rem = changes(orig, rev)
    s["added_text"], s["removed_text"] = add, rem
    s["added_words"] = sum(len(x.split()) for x in add)
    if s["added_words"] > t.max_added_words:
        fails.append("too_much_added")
    if fluency is not None:
        s["ppl_ratio"] = fluency.perplexity(rev) / max(fluency.perplexity(orig), 1e-6)
        if s["ppl_ratio"] > t.max_ppl_ratio:
            fails.append("fluency")
    if contradiction is None and nli is not None:
        contradiction = nli.bidirectional(orig, rev)["contradiction"]
    if contradiction is not None:
        s["contradiction"] = float(contradiction)
        s["rights_changed"] = s["contradiction"] > 0.5
        if s["rights_changed"] and not fails:
            fails.append("rights_changed")             # a person signs off, with the change shown
    return LegalVerdict(passed=not fails, scores=s, failures=fails)


class LegalVerdict(Verdict):
    def feedback(self):
        msgs = {"unchanged": "Nothing was changed; add the fairness fix.",
                "no_category": "The unfairness type is unknown; send to a human.",
                "no_remedy": "Add the fix for each unfair term (e.g. notice period, reason, refund, opt-out, consumer's courts).",
                "lost_content": "Keep the original clause; only ADD the fair wording, do not delete conditions.",
                "entities": "Numbers/dates/parties changed; restore them exactly.",
                "too_much_added": "Add only the fix itself; do not write new unrelated terms.",
                "fluency": "The rewrite is not fluent; fix grammar.",
                "rights_changed": "The rewrite contradicts the original beyond the fix; keep every other term exactly as it was."}
        return " ".join(msgs.get(f, f) for f in self.failures)
