from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    fname: str | None
    title: str
    h2: str | None
    h3: str | None
    text: str
    chunk_type: str
    order: int


@dataclass(slots=True)
class Document:
    id: str
    fname: str | None
    title: str
    raw_html: str
    clean_text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunks: list[DocumentChunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class AddDocumentRequest(BaseModel):
    id: str
    html: str


class AddDocumentResponse(BaseModel):
    id: str
    title: str


class SearchResultItem(BaseModel):
    id: str
    title: str
    snippet: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]


class SemanticSearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]
    debug: dict[str, Any] | None = None


@dataclass(slots=True)
class SemanticPreselectChunk:
    chunk_id: str
    snippet: str
    score: float


@dataclass(slots=True)
class SemanticPreselectDocument:
    doc_id: str
    fname: str | None
    title: str
    score: float
    snippet: str
    matched_chunks: list[SemanticPreselectChunk] = field(default_factory=list)
