"""Hybrid demo UI for the fairness audit (runs on a laptop CPU).

  Live analysis  : the REAL trained router, detectors and occlusion explainer run on your text.
  Real examples  : rewrites and verifier decisions are real held-out outputs of the final system
                   (app/demo_examples.json, built by scripts/build_demo_examples.py); the 1.5B rewriter needs a GPU,
                   so nothing is rewritten live.
  Results        : headline numbers and figures from results/final/.

Run from the fairness-audit folder:   streamlit run app/ui_hybrid.py
Models are read from models_local/ (downloaded from the Kaggle run outputs).
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
MODELS = ROOT / "models_local" / "out" / "models"
ROUTER_CSV = ROOT / "models_local" / "out" / "data_v2" / "router_v2.csv"
ROUTER_CACHE = ROOT / "models_local" / "router_cache.joblib"
CATEGORIES = ["Limitation of liability", "Unilateral termination", "Unilateral change", "Content removal",
              "Contract by using", "Choice of law", "Jurisdiction", "Arbitration"]
FLAG, CLEAN, MIN_ROUTER = 0.6, 0.4, 0.7          # the pipeline's own policy thresholds (agents/orchestrator.py)

st.set_page_config(page_title="Fairness Audit", page_icon="⚖️", layout="wide")


# ---------------------------------------------------------------- models (cached)
@st.cache_resource(show_spinner="Loading the trained detectors…")
def load_detectors():
    from fairaudit.detect.train_encoder import Detector
    out = {}
    for dom, name in (("news", "news_reward"), ("legal", "legal_reward")):
        d = MODELS / name / "seed0" / "best"
        if (d / "model.safetensors").exists() and (d / "model.safetensors").stat().st_size > 1_000_000:
            out[dom] = Detector(d, device="cpu")
    return out


@st.cache_resource(show_spinner="Preparing the domain router (first run takes about a minute)…")
def load_router():
    """10-source router from round 5. Embedding router if the sentence model can be downloaded, else TF-IDF."""
    import joblib
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    if ROUTER_CACHE.exists():
        return joblib.load(ROUTER_CACHE)
    d = pd.read_csv(ROUTER_CSV)
    d = d.groupby("source").sample(n=min(400, int(d.source.value_counts().min())), random_state=0)
    try:
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        clf = LogisticRegression(max_iter=2000).fit(emb.encode(d.text.tolist(), batch_size=64, normalize_embeddings=True), d.y)
        r = {"kind": "embedding (MiniLM + logistic regression)", "clf": clf, "emb_name": "sentence-transformers/all-MiniLM-L6-v2"}
    except Exception as e:  # no internet for the sentence model: TF-IDF router, also from the paper
        from sklearn.feature_extraction.text import TfidfVectorizer
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(d.text)
        r = {"kind": f"TF-IDF + logistic regression (sentence model unavailable: {type(e).__name__})",
             "clf": LogisticRegression(max_iter=2000).fit(tf.transform(d.text), d.y), "tfidf": tf}
    joblib.dump(r, ROUTER_CACHE)
    return r


@st.cache_resource
def sentence_model(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


def route(r, text):
    t = text.lower()
    if "tfidf" in r:
        p = r["clf"].predict_proba(r["tfidf"].transform([t]))[0]
    else:
        p = r["clf"].predict_proba(sentence_model(r["emb_name"]).encode([t], normalize_embeddings=True))[0]
    dom = "legal" if p[1] >= 0.5 else "news"
    return (dom if max(p) >= MIN_ROUTER else "unsure"), float(max(p))


def word_scores(det, text, target):
    from fairaudit.explain.attribution import attribute_words
    sc, spans = attribute_words(det.model, det.tok, text, method="occlusion", target=target)
    return np.asarray(sc, dtype=float), spans


def highlight(text, scores, spans, k=3):
    """HTML with the words that raise the unfairness score shaded; the top k are bold."""
    pos = np.clip(scores, 0, None)
    top = set(np.argsort(-pos)[:k]) if pos.max() > 0 else set()
    mx = pos.max() if pos.max() > 0 else 1.0
    out, last = [], 0
    for i, (w, s, e) in enumerate(spans):
        out.append(html.escape(text[last:s]))
        a = 0.55 * pos[i] / mx
        style = f"background: rgba(220,60,40,{a:.2f}); border-radius:3px; padding:0 2px;" if pos[i] > 0 else ""
        word = html.escape(text[s:e])
        out.append(f"<span style='{style}'>{'<b>' + word + '</b>' if i in top else word}</span>")
        last = e
    out.append(html.escape(text[last:]))
    return "<div style='line-height:2; font-size:1.05rem'>" + "".join(out) + "</div>"


# ---------------------------------------------------------------- page
st.title("⚖️ Fairness Audit for News and Contracts")
st.caption("Team C18 · Flags biased news wording and one-sided contract terms, shows why, and checks every suggested fix. "
           "Automated suggestions, not legal advice.")

tab_live, tab_ex, tab_res = st.tabs(["🔍 Live analysis", "✍️ Real examples: rewrite + verification", "📊 Results"])

SAMPLES = {
    "News: loaded wording": "The controversial senator launched yet another reckless attack on the hardworking teachers who keep our schools running.",
    "News: neutral": "The senator proposed a bill on Tuesday that would change how school funding is allocated.",
    "Contract: unfair termination": "We may terminate your account at any time, for any reason, without notice.",
    "Contract: arbitration": "Any dispute arising out of these terms shall be resolved exclusively by binding arbitration, and you waive your right to a jury trial.",
}

MAX_SEGMENTS, MAX_EXPLAINED = 60, 12      # keep a laptop CPU responsive on long documents


def ocr_available():
    try:
        import pytesseract  # noqa: F401
        from fairaudit.ocr.ocr import available
        return available()
    except Exception:
        return False


def extract_text(name, data):
    """Text (and OCR confidence, if OCR was used) from an uploaded file. Raises ValueError with a readable message."""
    import io
    n = name.lower()
    if n.endswith(".txt"):
        return data.decode("utf-8", "ignore"), None
    if n.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            parts += [c.text for row in t.rows for c in row.cells if c.text.strip()]
        return "\n".join(parts), None
    if n.endswith(".pdf"):
        import pymupdf as fitz
        doc = fitz.open(stream=data, filetype="pdf")
        txt = "\n".join(pg.get_text() for pg in doc)
        if len(txt.strip()) > 50:
            return txt, None
        if not ocr_available():
            raise ValueError("This PDF is a scan (no text layer). Reading it needs the Tesseract OCR program, "
                             "which is not installed on this computer (see README).")
        from fairaudit.ocr.ocr import ocr_image
        texts, confs = [], []
        for pg in doc:
            pix = pg.get_pixmap(dpi=200)
            im = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
            t, c = ocr_image(im)
            texts.append(t)
            confs.append(c)
        return "\n".join(texts), float(np.mean(confs)) if confs else 0.0
    if n.endswith((".png", ".jpg", ".jpeg")):
        if not ocr_available():
            raise ValueError("Reading text from images needs the Tesseract OCR program, which is not installed on this "
                             "computer (see README). Text files, Word documents and normal PDFs work without it.")
        import cv2
        from fairaudit.ocr.ocr import ocr_image
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not open this image.")
        return ocr_image(img)
    raise ValueError("Unsupported file type. Use .txt, .docx, .pdf, .png or .jpg.")


def score_segment(dets, r, s):
    dom, conf = route(r, s)
    out = {"text": s, "domain": dom, "router_conf": conf, "score": None, "labels": [], "target": 1}
    if dom == "unsure":
        out["status"] = "human"
        return out
    p = np.asarray(dets[dom].proba([s])[0], dtype=float).reshape(-1)
    if dom == "news":
        out["score"] = float(p[-1] if p.size > 1 else p[0])
    else:
        out["score"], out["target"] = float(p.max()), int(p.argmax())
        out["labels"] = [CATEGORIES[j] for j in range(len(p)) if p[j] > 0.5]
    out["status"] = "flagged" if out["score"] >= FLAG else ("clean" if out["score"] < CLEAN else "uncertain")
    return out


STATUS_TXT = {"flagged": "🔴 Flagged", "clean": "🟢 Clean", "uncertain": "🟡 Uncertain → human",
              "human": "🟡 Sent to a human (router unsure)"}


def show_segment(dets, i, seg, explain=True):
    head = st.columns([3, 2, 2])
    head[0].markdown(f"**Segment {i}**")
    head[1].markdown(f"Domain: **{seg['domain']}** ({seg['router_conf']:.0%})")
    head[2].markdown(STATUS_TXT[seg["status"]] + (f" · score {seg['score']:.2f}" if seg["score"] is not None else ""))
    if seg["labels"]:
        st.markdown("Unfair-term type: " + ", ".join(f"`{lab}`" for lab in seg["labels"]))
    if explain and seg["status"] in ("flagged", "uncertain"):
        with st.spinner("Explaining…"):
            sc, spans = word_scores(dets[seg["domain"]], seg["text"], seg["target"])
        st.markdown(highlight(seg["text"], sc, spans), unsafe_allow_html=True)
        st.caption("Shaded words raise the unfairness score; bold = the top 3 the rewriter is told to fix.")
    else:
        st.write(seg["text"])


with tab_live:
    st.markdown("Paste text or upload a document. The **real trained models** decide the domain, score each sentence or "
                "clause, and highlight the words that push the score up (occlusion). Rewriting needs a GPU, so it is shown "
                "in the next tab.")
    dets = load_detectors()
    missing = [d for d in ("news", "legal") if d not in dets]
    if missing:
        st.error(f"Model files missing for: {', '.join(missing)}. Download them into models_local/ (see README).")
    mode = st.radio("Input", ["Paste text", "Upload a document"], horizontal=True, label_visibility="collapsed")
    text, ocr_conf, source = "", None, "pasted text"
    if mode == "Paste text":
        pick = st.selectbox("Try a sample (or type your own below)", ["—"] + list(SAMPLES))
        if pick != "—" and st.session_state.get("_last_pick") != pick:
            st.session_state["live_text"], st.session_state["_last_pick"] = SAMPLES[pick], pick
        text = st.text_area("Text to audit", key="live_text", height=140,
                            placeholder="e.g. We may terminate your account at any time without notice.")
    else:
        st.caption("Accepted: .txt, .docx (Word), .pdf, and images .png / .jpg"
                   + ("" if ocr_available() else " (images and scanned PDFs need Tesseract OCR, not installed here)") + ".")
        st.caption("No document at hand? Download a sample: [Word, news + terms of service](app/static/sample_mixed.docx) · "
                   "[PDF, terms of service](app/static/sample_terms.pdf) (fictional text).")
        up = st.file_uploader("Document", type=["txt", "docx", "pdf", "png", "jpg", "jpeg"], label_visibility="collapsed")
        if up is not None:
            try:
                text, ocr_conf = extract_text(up.name, up.getvalue())
                source = up.name
                info = f"Read **{len(text.split()):,} words** from `{up.name}`"
                if ocr_conf is not None:
                    info += f" with OCR (confidence {ocr_conf:.0f}/100)"
                st.success(info)
                with st.expander("Show the extracted text"):
                    st.text(text[:5000] + ("…" if len(text) > 5000 else ""))
            except ValueError as e:
                st.error(str(e))
    if st.button("Analyse", type="primary", disabled=not text.strip() or bool(missing)):
        from fairaudit.agents.orchestrator import segment
        r = load_router()
        # documents mix kinds of text (a news excerpt and a terms-of-service section), so each paragraph is routed on
        # its own and split the way its domain needs: sentences for news, clauses for contracts
        segs = []
        for para in [p.strip() for p in text.replace("\r", "").split("\n") if p.strip()]:
            probe, _ = route(r, para[:2000])
            segs += [s.strip() for s in segment(para, probe if probe in ("news", "legal") else None) if len(s.split()) >= 4]
        cut = len(segs) > MAX_SEGMENTS
        segs = segs[:MAX_SEGMENTS]
        with st.spinner(f"Scoring {len(segs)} segment(s)…"):
            res = [score_segment(dets, r, s) for s in segs]
        if ocr_conf is not None and ocr_conf < 60:
            st.warning(f"OCR confidence {ocr_conf:.0f} is below 60: in the real pipeline every flagged segment of this "
                       "document goes to a human.")
        m = st.columns(4)
        m[0].metric("Segments", len(res))
        m[1].metric("Flagged", sum(x["status"] == "flagged" for x in res))
        m[2].metric("To a human", sum(x["status"] in ("uncertain", "human") for x in res))
        m[3].metric("Clean", sum(x["status"] == "clean" for x in res))
        st.caption(f"Source: {source} · router: {r['kind']}"
                   + (f" · only the first {MAX_SEGMENTS} segments analysed" if cut else ""))
        if len(res) <= 8:
            for i, seg in enumerate(res, 1):
                with st.container(border=True):
                    show_segment(dets, i, seg)
        else:
            order = sorted(range(len(res)), key=lambda k: -(res[k]["score"] or 0))
            flagged = [k for k in order if res[k]["status"] in ("flagged", "uncertain")]
            st.markdown(f"**Most unfair segments first** (word-level explanations for the top "
                        f"{min(MAX_EXPLAINED, len(flagged))}):")
            for rank, k in enumerate(flagged):
                lab = f"{STATUS_TXT[res[k]['status']]} · {res[k]['score']:.2f} · {res[k]['domain']} · {res[k]['text'][:90]}…"
                with st.expander(lab, expanded=rank < 3):
                    show_segment(dets, k + 1, res[k], explain=rank < MAX_EXPLAINED)
            with st.expander("All segments (table)"):
                import pandas as pd
                st.dataframe(pd.DataFrame([{"#": k + 1, "status": STATUS_TXT[x["status"]], "domain": x["domain"],
                                            "score": None if x["score"] is None else round(x["score"], 2),
                                            "type": ", ".join(x["labels"]), "text": x["text"]} for k, x in enumerate(res)]),
                             use_container_width=True, hide_index=True)

with tab_ex:
    ex = json.loads((ROOT / "app" / "demo_examples.json").read_text(encoding="utf-8"))
    st.markdown("These are **real outputs of the final system on held-out data it never saw in training**, with the verifier's "
                "actual decision on each. They were picked by a fixed random seed, accepted and rejected alike, not hand-picked.")
    kind = st.radio("Domain", ["News", "Contracts"], horizontal=True)
    items = ex["news"] if kind == "News" else ex["legal"]

    def label(i, r):
        mark = "✅ accepted" if r["accepted"] else ("🟡 sign-off" if r.get("signoff") else "❌ rejected → human")
        return f"{i + 1}. {mark} · {r['original'][:70]}…"
    i = st.selectbox("Example", range(len(items)), format_func=lambda k: label(k, items[k]))
    r = items[i]
    a, b = st.columns(2)
    with a:
        st.markdown("**Original**")
        st.info(r["original"])
        if kind == "News":
            st.markdown("Words the explainer flagged: " + ", ".join(f"`{w}`" for w in r["highlighted"]))
        else:
            st.markdown("Unfair-term type: " + ", ".join(f"`{c}`" for c in r["categories"]))
    with b:
        st.markdown("**Suggested rewrite**")
        (st.success if r["accepted"] else st.warning)(r["rewrite"])
        if kind == "News":
            st.caption(f"Human editor's version: {r['human_edit']}")
    if kind == "Contracts":
        c1, c2 = st.columns(2)
        c1.markdown("**Added** " + (" · ".join(f"`{x}`" for x in r["added"][:6]) or "—"))
        c2.markdown("**Removed** " + (" · ".join(f"`{x}`" for x in r["removed"][:6]) or "—"))
    st.markdown("**Verifier checks**" + (" (news: facts must be preserved)" if kind == "News" else " (contracts: controlled, disclosed changes)"))
    for chk in r["checks"]:
        st.markdown(f"{'✅' if chk['passed'] else '❌'} **{chk['name']}** · {chk['detail']}")
    st.markdown("**Decision:** " + ("✅ auto-accepted, shown to the user" if r["accepted"] else
                                     "🟡 passes, but changes rights → a person signs off" if r.get("signoff") else
                                     "❌ rejected → retried, then sent to a human reviewer"))

with tab_res:
    h = json.loads((ROOT / "app" / "demo_examples.json").read_text(encoding="utf-8"))["headline"]
    st.markdown("Final results, measured once on held-out data (`results/final/`).")
    m = st.columns(4)
    m[0].metric("Bad rewrites, no verifier", f"{h['verifier_bad_without']:.0%}")
    m[1].metric("Bad rewrites, with verifier", f"{h['verifier_bad_with']:.0%}", delta=f"{h['verifier_bad_with'] - h['verifier_bad_without']:+.0%}", delta_color="inverse")
    m[2].metric("Contract clauses fixed", f"{h['legal_fixed_sft_greedy']:.0%}", delta=f"{h['legal_fixed_sft_greedy'] - h['legal_fixed_base_greedy']:+.0%} vs base")
    m[3].metric("Router, unseen sources", f"{h['router_unseen_source']:.0%}")
    st.caption(f"Verifier numbers pooled over {h['verifier_n_inputs']} held-out inputs. An independent AI judge rates news rewrites "
               "slightly below human editors and does not confirm the contract rewrites are fairer, only that they keep the meaning better.")
    figs = [("fig_pipeline_heldout.png", "Verifier: auto-accepted and bad rewrites"), ("fig_verifier_risk_coverage.png", "Risk–coverage"),
            ("fig_rewriters_heldout.png", "Rewriters vs human editors"), ("fig_explainers.png", "Explanation methods"),
            ("fig_lexglue.png", "Contract detector vs published results"), ("fig_ocr_robustness.png", "OCR robustness")]
    cols = st.columns(2)
    for k, (f, cap) in enumerate(figs):
        p = ROOT / "figures" / f
        if p.exists():
            cols[k % 2].image(str(p), caption=cap, use_container_width=True)
