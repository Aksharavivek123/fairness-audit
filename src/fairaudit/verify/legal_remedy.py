"""Category-specific fairness check for rewritten contract clauses.

Why: CLAUDETTE labels a clause by the TOPIC of its unfairness (a termination clause is "Unilateral termination").
A fairer termination clause is still about termination, so a topic detector keeps flagging it, and "bias drop on the
legal detector" understates real fixes. This checker asks instead whether the rewrite ADDS the remedy that makes
that clause type fair. The remedies are the ones in `revise.llm.LEGAL_REMEDIES`, written before any legal rewrite was
generated; the patterns below only spell those remedies out as text. A pattern counts only if it appears in the
rewrite and NOT in the original, so copying the original never passes.

This is a rule-based proxy: it can miss a remedy phrased in an unusual way, and it cannot tell whether the added
wording is legally adequate. Report it next to the detector-based numbers, never instead of them.
"""
import re

REMEDY_PATTERNS = {
    "Limitation of liability": [r"gross(ly)? negligen", r"wil+ful (misconduct|default)", r"fraud",
                                r"(cannot|can ?not|may not) (lawfully )?be (excluded|limited)", r"mandatory (law|provision|rule)s?"],
    "Unilateral termination": [r"(prior|advance|reasonable|written) notice", r"\b\d+\s*(days?|weeks?|months?)'?\s*(prior |advance |written )?notice",
                               r"notice of (at least )?\d+", r"refund", r"(stated|valid|legitimate|specific|good) (reason|cause)", r"for cause",
                               r"(explain|state|tell you) (the |our )?reason"],
    "Unilateral change": [r"(prior|advance|reasonable|written) notice", r"notify you", r"notice of (any |the )?(change|modification|amendment)",
                          r"(reject|decline|refuse|object to).{0,40}(change|modification|amendment)",
                          r"(close|terminate|cancel|end).{0,40}(account|agreement|contract|service|subscription).{0,40}(without|no) (any )?(penalty|charge|fee|cost)"],
    "Content removal": [r"(notify|notice to|inform) (you|the user)", r"(with|give|provide|stating|state) (a |the )?reason",
                        r"\bappeal", r"(contest|challenge|dispute) (the |our |this )?(removal|decision)", r"request (a )?review"],
    "Contract by using": [r"(explicit|express)(ly)? (accept|agree|consent)", r"(explicit|express) (acceptance|agreement|consent)",
                          r"(click|tick|check)\w*.{0,30}(accept|agree)", r"affirmative(ly)? (accept|agree|consent)",
                          r"only (after|once|when) you (have )?(accept|agree)"],
    "Choice of law": [r"mandatory (law|provision|rule|consumer)", r"(country|place|state) of (your )?(habitual )?residence",
                      r"consumer protection (law|right|rule)s?", r"does not deprive", r"(retain|keep|remain entitled to).{0,40}protection"],
    "Jurisdiction": [r"(court|tribunal)s?.{0,60}(place|country|state|city) of (your )?(habitual )?(residence|domicile)",
                     r"where you (live|reside)", r"your (local|home) court", r"courts? (of|in) your", r"(place|country) of residence"],
    "Arbitration": [r"\boptional", r"opt[- ]?out", r"(you )?may (choose|elect|decide)", r"at your (option|election|choice|discretion)",
                    r"small[- ]claims", r"(right|entitled) to (go to|bring|file|take).{0,30}court", r"instead of (going to )?court is not required"],
}
_C = {k: [re.compile(p, re.I) for p in v] for k, v in REMEDY_PATTERNS.items()}


def added_remedies(original: str, rewrite: str, category: str):
    """Patterns of `category` present in the rewrite but absent from the original."""
    return [p.pattern for p in _C.get(category, []) if p.search(rewrite) and not p.search(original)]


def remedy_check(original: str, rewrite: str, categories):
    """True if the rewrite adds a remedy for EVERY predicted category. Returns (passed, {category: [patterns]})."""
    found = {c: added_remedies(original, rewrite, c) for c in categories if c in _C}
    return bool(found) and all(found.values()), found
