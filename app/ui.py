"""Streamlit UI. Run: streamlit run app/ui.py   (DEMO_MODE=1 for heuristic demo)"""
import streamlit as st
import streamlit.components.v1 as components
from app.core import get_orchestrator, log_feedback
from fairaudit.agents.report import to_html

st.set_page_config(page_title="Fairness Audit", layout="wide")
orch = get_orchestrator()
st.title("Explainable Fairness Auditing: news and legal text")
st.caption(f"Mode: {orch.mode}. Automated suggestions, not legal advice.")
up = st.file_uploader("Upload text, PDF or image (OCR)", type=["txt", "pdf", "png", "jpg", "jpeg"])
txt = st.text_area("...or paste text", height=160)
if st.button("Audit", type="primary"):
    text, conf, name = txt, None, "pasted"
    if up is not None:
        from fairaudit.ocr.ocr import read_any
        text, conf = read_any(up.read(), up.name)
        name = up.name
    st.session_state["rep"] = orch.audit(text, doc_id=name, ocr_conf=conf)
rep = st.session_state.get("rep")
if rep:
    c1, c2, c3 = st.columns(3)
    c1.metric("Document score", f"{rep.doc_score:.2f}")
    c2.metric("Verified revisions", rep.n_verified)
    c3.metric("Needs human review", rep.n_human)
    for w in rep.warnings:
        st.warning(w)
    components.html(to_html(rep), height=520, scrolling=True)
    st.subheader("Review suggested revisions")
    for r in rep.segments:
        if r.status == "revised_verified":
            st.write(f"**Segment {r.idx}:** {r.text}")
            st.write(f"→ {r.revision}")
            a, b, _ = st.columns([1, 1, 6])
            if a.button("Accept", key=f"a{r.idx}"):
                log_feedback(rep.doc_id, r.idx, "accept", r.text, r.revision); st.toast("logged")
            if b.button("Reject", key=f"r{r.idx}"):
                log_feedback(rep.doc_id, r.idx, "reject", r.text, r.revision); st.toast("logged")
