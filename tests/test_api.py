import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import DOCS  # noqa: E402


def test_api_end_to_end():
    from agentic_rag.api import app

    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"

    files = [("files", (p.name, p.read_bytes(), "text/markdown")) for p in DOCS.glob("*.md")]
    r = client.post("/ingest", files=files)
    assert r.status_code == 200 and r.json()["chunks"] > 0

    r = client.post("/ask", json={"question": "What is hybrid search?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] and body["citations"] and "trace" not in body
