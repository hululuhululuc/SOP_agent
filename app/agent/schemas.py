from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


class AgentChatRequest(BaseModel):
    session_id: str | None = None
    message: str
    debug: bool = False


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any]
    status: str
    preview: str


class UsedFile(BaseModel):
    fname: str
    title: str


class AgentChatResponse(BaseModel):
    session_id: str
    message: str
    answer: str
    tool_calls: list[ToolCall]
    used_files: list[UsedFile]
    retrieval_candidates: list[dict[str, Any]] | None = None
    planning: dict[str, Any] | None = None
    selected_chunks: list[dict[str, Any]] | None = None


@dataclass(slots=True)
class CandidateFile:
    fname: str
    doc_id: str
    title: str
    score: float
    reason: str
    snippet: str
    matched_chunks: list[str]

