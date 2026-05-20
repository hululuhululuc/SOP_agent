from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class Settings:
    model_api_key: str | None
    model_api_base: str | None
    chat_model: str | None
    embedding_model: str | None
    model_timeout_seconds: float
    llm_rerank_enabled: bool
    semantic_debug: bool
    embedding_cache_path: str
    semantic_index_dir: str = ".cache/semantic_index"
    embedding_max_input_chars: int = 6000
    embedding_overlap_chars: int = 400
    agent_max_steps: int = 4
    agent_max_read_files: int = 5
    agent_model_timeout_seconds: float = 60.0
    agent_debug: bool = True

    @property
    def semantic_api_configured(self) -> bool:
        return bool(self.model_api_key and self.model_api_base and self.chat_model and self.embedding_model)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        model_api_key=os.getenv("MODEL_API_KEY"),
        model_api_base=os.getenv("MODEL_API_BASE"),
        chat_model=os.getenv("CHAT_MODEL"),
        embedding_model=os.getenv("EMBEDDING_MODEL"),
        model_timeout_seconds=float(os.getenv("MODEL_TIMEOUT_SECONDS", "60")),
        llm_rerank_enabled=_to_bool(os.getenv("LLM_RERANK_ENABLED"), default=False),
        semantic_debug=_to_bool(os.getenv("SEMANTIC_DEBUG"), default=False),
        embedding_cache_path=os.getenv("EMBEDDING_CACHE_PATH", ".cache/semantic_embeddings.json"),
        semantic_index_dir=os.getenv("SEMANTIC_INDEX_DIR", ".cache/semantic_index"),
        embedding_max_input_chars=int(os.getenv("EMBEDDING_MAX_INPUT_CHARS", "6000")),
        embedding_overlap_chars=int(os.getenv("EMBEDDING_OVERLAP_CHARS", "400")),
        agent_max_steps=int(os.getenv("AGENT_MAX_STEPS", "4")),
        agent_max_read_files=int(os.getenv("AGENT_MAX_READ_FILES", "5")),
        agent_model_timeout_seconds=float(os.getenv("AGENT_MODEL_TIMEOUT_SECONDS", "60")),
        agent_debug=_to_bool(os.getenv("AGENT_DEBUG"), default=True),
    )
