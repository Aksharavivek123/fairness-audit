import os, sys
os.environ["DEMO_MODE"] = "1"
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from fastapi.testclient import TestClient


def test_api_demo(tmp_path, monkeypatch):
    import app.core as core
    monkeypatch.setattr(core, "FEEDBACK_FILE", tmp_path / "fb.jsonl")
    from app.api import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/audit", json={"text": "The mayor met voters. The disgraceful senator viciously attacked the plan."}).json()
    st = {s["text"]: s["status"] for s in r["segments"]}
    assert st["The mayor met voters."] == "clean" and "revised_verified" in st.values()
    h = c.post("/audit?html=true", json={"text": "You agree we may terminate your account at any time without notice. We shall not be liable for any loss."}).json()
    assert "<html" in h["html"]
    f = c.post("/audit/file", files={"file": ("a.txt", b"The notorious regime slammed the vote.", "text/plain")}).json()
    assert f["n_verified"] == 1
    assert c.post("/feedback", json={"doc_id": "d", "segment": 0, "decision": "accept", "original": "a", "revision": "b"}).json()["logged"]
    assert (tmp_path / "fb.jsonl").exists()
