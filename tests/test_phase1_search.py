from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def _ids(payload: dict) -> set[str]:
    return {item["id"] for item in payload["results"]}


def test_phase1_search_readme_checks() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/v1/search", params={"q": "OOM"})
        assert resp.status_code == 200
        assert "sop-001" in _ids(resp.json())

        resp = client.get("/v1/search", params={"q": "故障"})
        assert resp.status_code == 200
        assert len(resp.json()["results"]) >= 2

        resp = client.get("/v1/search", params={"q": "replication"})
        assert resp.status_code == 200
        assert resp.json()["results"] == []

        resp = client.get("/v1/search", params={"q": "CDN"})
        assert resp.status_code == 200
        ids = _ids(resp.json())
        assert {"sop-003", "sop-010"}.issubset(ids)

        resp = client.get("/v1/search", params={"q": "&"})
        assert resp.status_code == 200
        amp_ids = _ids(resp.json())
        assert {"sop-003", "sop-008", "sop-010"} & amp_ids


def test_special_query_q_raw_ampersand() -> None:
    app = create_app()
    with TestClient(app) as client:
        raw = client.get("/v1/search?q=&")
        encoded = client.get("/v1/search?q=%26")
        assert raw.status_code == 200
        assert encoded.status_code == 200
        assert raw.json()["query"] == "&"
        assert encoded.json()["query"] == "&"
        assert raw.json()["results"] == encoded.json()["results"]


def test_empty_query_is_empty_result() -> None:
    app = create_app()
    with TestClient(app) as client:
        no_q = client.get("/v1/search")
        empty_q = client.get("/v1/search?q=")
        assert no_q.status_code == 200
        assert empty_q.status_code == 200
        assert no_q.json()["results"] == []
        assert empty_q.json()["results"] == []


def test_post_document_and_search() -> None:
    app = create_app()
    with TestClient(app) as client:
        payload = {
            "id": "sop-new",
            "html": """
                <html><body><main>
                <h1>Custom On-Call SOP</h1>
                <h2>Section</h2>
                <p>PHASE1_UNIQUE_TOKEN_ABC123</p>
                </main></body></html>
            """,
        }
        resp = client.post("/v1/documents", json=payload)
        assert resp.status_code == 201
        assert resp.json()["id"] == "sop-new"
        assert "On-Call" in resp.json()["title"]

        search_resp = client.get("/v1/search", params={"q": "PHASE1_UNIQUE_TOKEN_ABC123"})
        assert search_resp.status_code == 200
        assert "sop-new" in _ids(search_resp.json())

