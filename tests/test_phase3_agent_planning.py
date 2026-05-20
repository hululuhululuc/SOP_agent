from __future__ import annotations

from pathlib import Path

from app.agent.oncall_agent import OnCallAgentService
from app.agent.schemas import CandidateFile
from app.config import Settings
from app.ingestion.document_store import DocumentStore
from app.search.semantic_search import SemanticSearchService
from tests.fake_model_client import FakeModelClient


class FakePhase3ModelClient(FakeModelClient):
    def __init__(self, *, invalid_plan_json: bool = False) -> None:
        super().__init__()
        self.invalid_plan_json = invalid_plan_json

    def chat_completion(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2, max_tokens: int = 400) -> str:
        _ = (temperature, max_tokens, user_prompt)
        if "PHASE3_TOOL_PLAN" in system_prompt:
            if self.invalid_plan_json:
                return "<<<broken-json>>>"
            return '{"need_read": true, "files_to_read": ["sop-002.html"], "reason": "DB issue"}'
        if "PHASE3_FINAL_ANSWER" in system_prompt:
            return "结论：请按DBA SOP处理主从延迟。处理步骤：检查复制状态与延迟线程。升级条件：核心库不可用。参考文件：sop-002.html。"
        return super().chat_completion(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature, max_tokens=max_tokens)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        model_api_key="fake",
        model_api_base="https://fake.local/v1",
        chat_model="fake-chat",
        embedding_model="fake-embedding",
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
        agent_debug=True,
    )


def _store() -> DocumentStore:
    ds = DocumentStore()
    ds.load_from_data_dir(Path("data"))
    return ds


def test_agent_planning_json_fallback(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    model = FakePhase3ModelClient(invalid_plan_json=True)
    store = _store()
    semantic = SemanticSearchService(model_client=model, settings=settings)
    semantic.ensure_ready(store.list_documents())
    agent = OnCallAgentService(
        settings=settings,
        model_client=model,
        store=store,
        semantic_service=semantic,
        data_dir=Path("data"),
    )
    candidates = [
        CandidateFile(
            fname="sop-001.html",
            doc_id="sop-001",
            title="后端服务 On-Call SOP",
            score=0.9,
            reason="x",
            snippet="y",
            matched_chunks=[],
        )
    ]
    plan = agent.plan_reads("服务 OOM 了怎么办？", candidates)
    assert plan["files_to_read"] == ["sop-001.html"]

