import html
from .messages import AuditReport

CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#1b1f23}
.seg{border:1px solid #d0d7de;border-radius:8px;padding:.8rem 1rem;margin:.7rem 0}
.clean{border-left:5px solid #2da44e}.revised_verified{border-left:5px solid #0969da}.needs_human{border-left:5px solid #d29922}
mark{background:#ffd8d3}ins{background:#d1f5d3;text-decoration:none}small{color:#57606a}.pill{padding:1px 8px;border-radius:10px;background:#eaeef2;font-size:12px}"""


def _hl(text, spans):
    t = html.escape(text)
    for s in sorted(set(spans or []), key=len, reverse=True):
        t = t.replace(html.escape(s), f"<mark>{html.escape(s)}</mark>")
    return t


def to_html(rep: AuditReport, title="Fairness Audit Report") -> str:
    h = [f"<html><head><meta charset='utf-8'><style>{CSS}</style><title>{title}</title></head><body><h1>{title}</h1>",
         f"<p><b>Document score</b> {rep.doc_score:.2f} · flagged {rep.flag_rate:.0%} of segments · "
         f"{rep.n_verified} verified revisions · {rep.n_human} need human review</p>"]
    for w in rep.warnings:
        h.append(f"<p><b>Warning:</b> {html.escape(w)}</p>")
    for r in rep.segments:
        spans = r.explanation.spans if r.explanation else []
        h.append(f"<div class='seg {r.status}'><span class='pill'>{r.domain}</span> <span class='pill'>{r.status}</span> "
                 + (f"<span class='pill'>score {r.detection.score:.2f}</span>" if r.detection else "") + f"<p>{_hl(r.text, spans)}</p>")
        if r.detection and r.detection.labels:
            h.append(f"<small>Categories: {html.escape(', '.join(r.detection.labels))}</small><br>")
        if r.explanation and r.explanation.rationale:
            h.append(f"<small>Why: {html.escape(r.explanation.rationale)}</small>")
        if r.status == "revised_verified":
            h.append(f"<p><ins>{html.escape(r.revision)}</ins></p><small>Verified: bias drop {r.verdict.get('bias_drop', 0):.2f}"
                     + (f", similarity {r.verdict['similarity']:.2f}" if 'similarity' in r.verdict else "") + f", attempts {r.attempts}</small>")
        elif r.status == "needs_human":
            h.append(f"<p><small>Needs human review: {html.escape(r.reason)}</small></p>")
        h.append("</div>")
    h.append("<p><small>Automated suggestions, not legal advice. Review before use.</small></p></body></html>")
    return "".join(h)
