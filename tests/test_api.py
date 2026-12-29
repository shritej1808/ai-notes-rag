from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from notesrag.api import create_app
from notesrag.config import Settings

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture()
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, llm_api_key=""))
    with TestClient(app) as c:
        files = [("files", (p.name, p.read_bytes(), "text/markdown")) for p in sorted(SAMPLES.glob("*.md"))]
        r = c.post("/api/documents", files=files)
        assert r.status_code == 201 and all(d["created"] for d in r.json())
        yield c


def test_ask_returns_cited_extractive_answer(client):
    r = client.post("/api/ask", json={"question": "How do I debug CrashLoopBackOff?"}).json()
    assert r["mode"] == "extractive"
    assert "kubectl logs" in r["answer"] and "[1]" in r["answer"]
    assert r["citations"][0]["title"] == "kubernetes"
    assert r["citations"][0]["heading"] == "Kubernetes notes > Debugging CrashLoopBackOff"


def test_answer_follows_the_best_sentence(client):
    a = client.post("/api/ask", json={"question": "Which tax applies between states?"}).json()["answer"]
    assert "IGST" in a and "CrashLoopBackOff" not in a


def test_search_modes_and_ranks(client):
    hits = client.get("/api/search", params={"q": "IGST inter-state supply", "k": 3}).json()
    assert hits[0]["title"] == "gst-basics" and hits[0]["bm25_rank"] == 1
    assert client.get("/api/search", params={"q": "x", "mode": "nope"}).status_code == 422


def test_unknown_topic_says_so(client):
    r = client.post("/api/ask", json={"question": "zebra quantum basketball"}).json()
    assert r["answer"] == "I don't know based on your notes."


def test_dedupe_text_docs_delete_and_validation(client):
    again = client.post("/api/documents", files=[("files", ("kubernetes.md", (SAMPLES / "kubernetes.md").read_bytes(), "text/markdown"))])
    assert again.json()[0]["created"] is False
    t = client.post("/api/documents/text", json={"title": "Pasted", "text": "Remember: the wifi password rotates every Monday."}).json()
    assert client.post("/api/ask", json={"question": "when does the wifi password rotate?"}).json()["citations"][0]["title"] == "Pasted"
    assert client.delete(f"/api/documents/{t['id']}").status_code == 204
    assert client.delete(f"/api/documents/{t['id']}").status_code == 404
    assert client.post("/api/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).status_code == 415
    assert len(client.get("/api/documents").json()) == 4
    assert client.get("/").status_code == 200


def test_pdf_ingest_keeps_page_numbers(tmp_path):
    from pypdf import PdfWriter

    from notesrag.ingest import chunk, extract

    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    path = tmp_path / "blank.pdf"
    with open(path, "wb") as f:
        w.write(f)
    blocks = extract("blank.pdf", path.read_bytes())
    assert blocks == [("", 1)]
    assert chunk(blocks) == []


def test_retrieval_quality_floor():
    from eval.run_eval import run

    r = run()
    assert r["hybrid"]["hit@3"] >= 0.8
