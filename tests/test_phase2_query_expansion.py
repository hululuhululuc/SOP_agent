from __future__ import annotations

from app.search.hyde import generate_hyde_text
from app.search.query_expansion import expand_query
from tests.fake_model_client import FakeModelClient


def test_query_expansion_json_success() -> None:
    client = FakeModelClient()
    result = expand_query(client, "服务器挂了")
    assert result.intent == "troubleshooting"
    assert len(result.expanded_queries) >= 3
    assert any("Kubernetes" in q for q in result.expanded_queries)


def test_query_expansion_invalid_json_fallback() -> None:
    client = FakeModelClient(invalid_expansion_json=True)
    result = expand_query(client, "服务器挂了")
    assert result.intent == "unknown"
    assert result.expanded_queries == ["服务器挂了"]
    assert result.keywords == []


def test_hyde_generation_and_fallback() -> None:
    client_ok = FakeModelClient()
    text = generate_hyde_text(client_ok, "黑客攻击")
    assert len(text) > 10
    assert "安全" in text or "攻击" in text

    client_fail = FakeModelClient(hyde_should_fail=True)
    assert generate_hyde_text(client_fail, "黑客攻击") == ""

