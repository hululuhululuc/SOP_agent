from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_model_client import FakeModelClient


class FakePhase3ModelClient(FakeModelClient):
    def __init__(self, *, invalid_plan_json: bool = False) -> None:
        super().__init__()
        self.invalid_plan_json = invalid_plan_json

    def chat_completion(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2, max_tokens: int = 400) -> str:
        _ = (temperature, max_tokens)
        if "PHASE3_TOOL_PLAN" in system_prompt:
            if self.invalid_plan_json:
                return "not-json"
            q = user_prompt
            marker = "User message:\n"
            if marker in user_prompt:
                q = user_prompt.split(marker, maxsplit=1)[1].split("\n\ncandidate_files:", maxsplit=1)[0].strip()
            if "主从延迟" in q or "数据库" in q:
                return '{"need_read": true, "files_to_read": ["sop-002.html"], "reason": "DBA delay issue"}'
            if "OOM" in q:
                return '{"need_read": true, "files_to_read": ["sop-001.html"], "reason": "backend OOM"}'
            if "P0" in q:
                return '{"need_read": true, "files_to_read": ["sop-001.html","sop-004.html","sop-002.html"], "reason": "cross-team P0"}'
            if "入侵" in q or "黑客" in q:
                return '{"need_read": true, "files_to_read": ["sop-005.html"], "reason": "security incident"}'
            if "推荐" in q or "模型" in q:
                return '{"need_read": true, "files_to_read": ["sop-008.html"], "reason": "AI model quality"}'
            return '{"need_read": true, "files_to_read": ["sop-001.html"], "reason": "default"}'
        if "PHASE3_FINAL_ANSWER" in system_prompt:
            if "sop-002.html" in user_prompt:
                return "结论：这是数据库主从复制延迟问题。处理步骤：检查复制状态、延迟线程、慢查询与锁等待。升级条件：核心库不可用或数据不一致。参考文件：sop-002.html。"
            if "sop-001.html" in user_prompt and "sop-004.html" in user_prompt and "sop-002.html" in user_prompt:
                return "结论：这是P0故障响应场景。处理步骤：先止血与影响评估，再拉起War Room并升级。升级条件：核心链路受损或持续不可恢复。参考文件：sop-001.html,sop-004.html,sop-002.html。"
            if "sop-001.html" in user_prompt:
                return "结论：服务OOM需按后端SOP处理。处理步骤：检查OutOfMemoryError堆栈、JVM参数与流量突增。升级条件：频繁OOM且影响核心链路。参考文件：sop-001.html。"
            if "sop-005.html" in user_prompt:
                return "结论：疑似入侵需按安全事件流程响应。处理步骤：隔离主机、保全证据、检查WAF/IDS告警。升级条件：确认入侵或数据泄露。参考文件：sop-005.html。"
            if "sop-008.html" in user_prompt:
                return "结论：推荐结果质量下降需按AI算法SOP排查。处理步骤：检查模型效果、特征服务与GPU推理状态。升级条件：效果持续下降。参考文件：sop-008.html。"
            return "结论：请参考已读取SOP。参考文件：sop-001.html。"
        return super().chat_completion(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature, max_tokens=max_tokens)


def _settings(tmp_path: Path, configured: bool = True) -> Settings:
    return Settings(
        model_api_key="fake" if configured else None,
        model_api_base="https://fake.local/v1" if configured else None,
        chat_model="fake-chat" if configured else None,
        embedding_model="fake-embedding" if configured else None,
        model_timeout_seconds=30,
        llm_rerank_enabled=False,
        semantic_debug=False,
        embedding_cache_path=str(tmp_path / "emb.json"),
        semantic_index_dir=str(tmp_path / "index"),
        embedding_max_input_chars=6000,
        embedding_overlap_chars=400,
        agent_max_steps=4,
        agent_max_read_files=5,
        agent_model_timeout_seconds=60,
        agent_debug=False,
    )


def test_phase3_chat_scenarios_and_tool_boundary(tmp_path: Path) -> None:
    app = create_app(settings_override=_settings(tmp_path), model_client_override=FakePhase3ModelClient())
    with TestClient(app) as client:
        cases = [
            ("数据库主从延迟超过30秒怎么处理？", "sop-002.html", ["主从", "复制", "DBA"]),
            ("服务 OOM 了怎么办？", "sop-001.html", ["OOM", "OutOfMemoryError"]),
            ("怀疑有人入侵了系统", "sop-005.html", ["安全事件", "入侵", "证据"]),
            ("推荐结果质量下降了", "sop-008.html", ["推荐", "模型"]),
        ]
        for msg, expected_file, expected_words in cases:
            resp = client.post("/v3/chat", json={"message": msg, "debug": True})
            assert resp.status_code == 200
            data = resp.json()
            assert any(tc["tool"] == "readFile" and tc["args"]["fname"] == expected_file for tc in data["tool_calls"])
            assert all(tc["tool"] == "readFile" for tc in data["tool_calls"])
            assert all(tc["tool"] not in {"search", "listDir", "glob"} for tc in data["tool_calls"])
            assert any(w in data["answer"] for w in expected_words)

        p0 = client.post("/v3/chat", json={"message": "P0 故障的响应流程是什么？", "debug": True})
        assert p0.status_code == 200
        p0_data = p0.json()
        success_calls = [t for t in p0_data["tool_calls"] if t["status"] == "success"]
        assert len(success_calls) >= 2
        assert ("升级" in p0_data["answer"]) or ("War Room" in p0_data["answer"]) or ("响应流程" in p0_data["answer"])


def test_phase3_planning_invalid_json_fallback(tmp_path: Path) -> None:
    app = create_app(settings_override=_settings(tmp_path), model_client_override=FakePhase3ModelClient(invalid_plan_json=True))
    with TestClient(app) as client:
        resp = client.post("/v3/chat", json={"message": "服务 OOM 了怎么办？", "debug": True})
        assert resp.status_code == 200
        data = resp.json()
        assert any(tc["tool"] == "readFile" for tc in data["tool_calls"])


def test_phase3_model_not_configured_returns_503(tmp_path: Path) -> None:
    app = create_app(settings_override=_settings(tmp_path, configured=False))
    with TestClient(app) as client:
        resp = client.post("/v3/chat", json={"message": "服务 OOM 了怎么办？"})
        assert resp.status_code == 503
        assert resp.json()["detail"] == "Agent model API is not configured"

        v1 = client.get("/v1/search", params={"q": "OOM"})
        assert v1.status_code == 200


def test_phase3_empty_message_400(tmp_path: Path) -> None:
    app = create_app(settings_override=_settings(tmp_path), model_client_override=FakePhase3ModelClient())
    with TestClient(app) as client:
        resp = client.post("/v3/chat", json={"message": "   "})
        assert resp.status_code == 400
