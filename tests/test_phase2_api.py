from __future__ import annotations

import os

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_model_client import FakeModelClient


def _configured_settings() -> Settings:
    return Settings(
        model_api_key="fake-key",
        model_api_base="https://fake.example/v1",
        chat_model="fake-chat",
        embedding_model="fake-embedding",
        model_timeout_seconds=60,
        llm_rerank_enabled=False,
        semantic_debug=False,
        embedding_cache_path=".cache/test_phase2_embeddings.json",
    )


def _unconfigured_settings() -> Settings:
    return Settings(
        model_api_key=None,
        model_api_base=None,
        chat_model=None,
        embedding_model=None,
        model_timeout_seconds=60,
        llm_rerank_enabled=False,
        semantic_debug=False,
        embedding_cache_path=".cache/test_phase2_embeddings.json",
    )


def test_v2_search_semantic_queries_with_fake_model(tmp_path) -> None:
    settings = _configured_settings()
    settings = Settings(
        model_api_key=settings.model_api_key,
        model_api_base=settings.model_api_base,
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        model_timeout_seconds=settings.model_timeout_seconds,
        llm_rerank_enabled=settings.llm_rerank_enabled,
        semantic_debug=settings.semantic_debug,
        embedding_cache_path=str(tmp_path / "emb_cache.json"),
    )
    app = create_app(settings_override=settings, model_client_override=FakeModelClient())
    with TestClient(app) as client:
        r1 = client.get("/v2/search", params={"q": "服务器挂了"})
        assert r1.status_code == 200
        ids1 = [x["id"] for x in r1.json()["results"][:4]]
        assert "sop-001" in ids1
        assert "sop-004" in ids1

        r2 = client.get("/v2/search", params={"q": "黑客攻击"})
        assert r2.status_code == 200
        assert r2.json()["results"][0]["id"] == "sop-005"

        r3 = client.get("/v2/search", params={"q": "机器学习模型出问题"})
        assert r3.status_code == 200
        assert r3.json()["results"][0]["id"] == "sop-008"

        dbg = client.get("/v2/search", params={"q": "服务器挂了", "debug": "true"})
        assert dbg.status_code == 200
        body = dbg.json()
        assert "debug" in body
        assert "expanded_queries" in body["debug"]
        assert "hyde_text" in body["debug"]
        assert len(body["debug"]["expanded_queries"]) <= 3
        assert len(body["debug"]["hyde_text"]) <= 8192


def test_v2_model_not_configured_returns_503_and_v1_still_works() -> None:
    settings = _unconfigured_settings()
    app = create_app(settings_override=settings)
    with TestClient(app) as client:
        v2 = client.get("/v2/search", params={"q": "服务器挂了"})
        assert v2.status_code == 503
        assert v2.json()["detail"] == "Semantic search model API is not configured"

        v1 = client.get("/v1/search", params={"q": "OOM"})
        assert v1.status_code == 200
        ids = {item["id"] for item in v1.json()["results"]}
        assert "sop-001" in ids


def test_v2_empty_query() -> None:
    settings = _configured_settings()
    app = create_app(settings_override=settings, model_client_override=FakeModelClient())
    with TestClient(app) as client:
        resp = client.get("/v2/search")
        assert resp.status_code == 200
        assert resp.json() == {"query": "", "results": [], "debug": None}
