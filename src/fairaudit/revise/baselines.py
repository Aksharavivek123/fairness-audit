"""Non-neural rewriting baselines for news."""
import re

HEDGES = {"controversial": "", "infamous": "", "disgraced": "", "notorious": "", "so-called": "", "radical": "",
          "extremist": "", "claimed": "said", "claims": "says", "admitted": "said", "admits": "says",
          "regime": "government", "slammed": "criticised", "blasted": "criticised", "shocking": "", "outrageous": "",
          "brutal": "", "bizarre": "", "ludicrous": "", "terrorist": "militant", "propaganda": "information"}


def delete_flagged(text: str, spans):
    """Baseline 1: delete flagged words (what a naive neutraliser would do)."""
    bad = {re.sub(r"\W", "", s.lower()) for s in spans}
    out = [w for w in text.split() if re.sub(r"\W", "", w.lower()) not in bad]
    return " ".join(out) if out else text


def lexicon_replace(text: str):
    """Baseline 2: lexicon substitution without any model."""
    def sub(m):
        w = m.group(0)
        r = HEDGES.get(w.lower())
        return w if r is None else r
    t = re.sub(r"[A-Za-z\-]+", sub, text)
    return re.sub(r"\s+", " ", t).strip()
