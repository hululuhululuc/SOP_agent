from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.mark.skipif(os.getenv("RUN_MODEL_API_TESTS") != "1", reason="set RUN_MODEL_API_TESTS=1 to run")
def test_phase2_real_model_api_optional() -> None:
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/v2/search", params={"q": "服务器挂了"})
        assert response.status_code == 200
        body = response.json()
        assert "results" in body

