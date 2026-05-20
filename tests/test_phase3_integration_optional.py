from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.mark.skipif(os.getenv("RUN_MODEL_API_TESTS") != "1", reason="set RUN_MODEL_API_TESTS=1 to run")
def test_phase3_real_model_api_optional() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/v3/chat", json={"message": "服务 OOM 了怎么办？", "debug": True})
        assert resp.status_code == 200
        body = resp.json()
        assert "answer" in body
        assert isinstance(body.get("tool_calls", []), list)

