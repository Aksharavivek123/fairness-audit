import re
import pandas as pd

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\"'0-9])")
_HEADING = re.compile(r"\n\s*(?=(?:ARTICLE|Article|SECTION|Section)\s+[\dIVXivx]+|\d+(?:\.\d+)*[.)]\s+[A-Z])")


def clean_text(x) -> str:
    """Whitespace/HTML normalisation only (no lowercasing, stemming or stop-word removal)."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    x = re.sub(r"<[^>]+>", " ", str(x))
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def split_sentences(text: str):
    text = clean_text(text)
    return [s for s in _SENT_SPLIT.split(text) if s.strip()]


def segment_clauses(text: str, max_words: int = 90, min_words: int = 6):
    """Segment a long contract into clause-sized spans.

    Returns a list of (start, end, clause_text) with char offsets into the ORIGINAL text so
    that annotation spans can be aligned. Splits on headings/numbering first, then sentences,
    then packs sentences up to max_words.
    """
    out = []
    pos = 0
    # coarse split at headings, keeping offsets
    cuts = [0] + [m.start() for m in _HEADING.finditer(text)] + [len(text)]
    blocks = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    for bs, be in blocks:
        block = text[bs:be]
        # sentence split with offsets
        sent_spans, last = [], 0
        for m in re.finditer(r"(?<=[.!?;])\s+(?=[A-Z(\"'0-9])", block):
            sent_spans.append((last, m.start()))
            last = m.end()
        sent_spans.append((last, len(block)))
        cur_s, cur_e, cur_w = None, None, 0
        for s, e in sent_spans:
            seg = block[s:e]
            w = len(seg.split())
            if w == 0:
                continue
            if cur_s is None:
                cur_s, cur_e, cur_w = s, e, w
            elif cur_w + w <= max_words:
                cur_e, cur_w = e, cur_w + w
            else:
                out.append((bs + cur_s, bs + cur_e))
                cur_s, cur_e, cur_w = s, e, w
        if cur_s is not None:
            out.append((bs + cur_s, bs + cur_e))
    res = []
    for s, e in out:
        t = clean_text(text[s:e])
        if len(t.split()) >= min_words:
            res.append((s, e, t))
    return res
