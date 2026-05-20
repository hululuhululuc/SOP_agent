from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.html_parser import normalize_text
from app.models import Document, DocumentChunk


@dataclass(slots=True)
class SearchHit:
    id: str
    title: str
    snippet: str
    score: float


def _count_occurrences(text: str, query: str) -> int:
    if not text or not query:
        return 0
    haystack = text.casefold()
    needle = query.casefold()
    count = 0
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        count += 1
        start = idx + max(1, len(needle))
    return count


def _build_snippet(text: str, query: str, min_len: int = 120, max_len: int = 180) -> str:
    text = normalize_text(text)
    if not text:
        return ""

    query_fold = query.casefold()
    text_fold = text.casefold()
    idx = text_fold.find(query_fold) if query else -1

    if idx >= 0:
        center = idx + (len(query) // 2)
        half = max_len // 2
        start = max(0, center - half)
        end = min(len(text), start + max_len)
        if end - start < min_len:
            end = min(len(text), start + min_len)
        snippet = text[start:end]
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
        return snippet

    snippet = text[:max_len]
    if len(snippet) < min_len:
        snippet = text[:min(len(text), min_len)]
    if len(snippet) < len(text):
        snippet = snippet + "..."
    return snippet


class KeywordSearchEngine:
    def __init__(self, documents: list[Document] | None = None) -> None:
        self._documents: list[Document] = documents or []

    def rebuild(self, documents: list[Document]) -> None:
        self._documents = list(documents)

    def search(self, query: str) -> list[SearchHit]:
        query = normalize_text(query)
        if not query:
            return []

        results: list[SearchHit] = []
        for doc in self._documents:
            title_score = 5.0 if _count_occurrences(doc.title, query) > 0 else 0.0
            clean_score = 0.5 if _count_occurrences(doc.clean_text, query) > 0 else 0.0

            best_chunk: DocumentChunk | None = None
            best_chunk_score = -1.0
            chunk_total_score = 0.0

            for chunk in doc.chunks:
                score = 0.0
                if chunk.h2 and _count_occurrences(chunk.h2, query) > 0:
                    score += 3.0
                if chunk.h3 and _count_occurrences(chunk.h3, query) > 0:
                    score += 4.0
                body_hits = _count_occurrences(chunk.text, query)
                score += float(body_hits)

                if score > 0:
                    chunk_total_score += score
                    if best_chunk is None or score > best_chunk_score:
                        best_chunk = chunk
                        best_chunk_score = score

            total_score = title_score + clean_score + chunk_total_score
            if total_score <= 0:
                continue

            snippet_source = best_chunk.text if best_chunk else doc.clean_text
            snippet = _build_snippet(snippet_source, query)
            results.append(
                SearchHit(
                    id=doc.id,
                    title=doc.title,
                    snippet=snippet,
                    score=round(total_score, 3),
                )
            )

        results.sort(key=lambda r: (-r.score, r.id))
        return results

