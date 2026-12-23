"""FastAPI service. Run: uvicorn app.api:app --port 8000   (DEMO_MODE=1 for heuristic demo; FAIRAUDIT_CONFIG=configs/kaggle.yaml for trained models)"""
from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional
from .core import get_orchestrator, log_feedback
from fairaudit.agents.report import to_html

app = FastAPI(title="Fairness Audit API")


class AuditIn(BaseModel):
    text: str
    doc_id: str = "doc"


class FeedbackIn(BaseModel):
    doc_id: str
    segment: int
    decision: str   # accept | reject | edit
    original: str
    revision: str
    edited: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "mode": get_orchestrator().mode}


@app.post("/audit")
def audit(body: AuditIn, html: bool = False):
    rep = get_orchestrator().audit(body.text, doc_id=body.doc_id)
    return {"html": to_html(rep)} if html else rep.to_dict()


@app.post("/audit/file")
async def audit_file(file: UploadFile = File(...)):
    from fairaudit.ocr.ocr import read_any
    text, conf = read_any(await file.read(), file.filename)
    rep = get_orchestrator().audit(text, doc_id=file.filename, ocr_conf=conf)
    return rep.to_dict()


@app.post("/feedback")
def feedback(b: FeedbackIn):
    log_feedback(b.doc_id, b.segment, b.decision, b.original, b.revision, b.edited)
    return {"logged": True}
