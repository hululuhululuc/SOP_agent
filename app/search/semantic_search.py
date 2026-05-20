from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from app.config import Settings
from app.llm.model_client import ModelClient, ModelClientError
from app.models import Document, SemanticPreselectChunk, SemanticPreselectDocument
from app.search.bm25_search import RankedChunk, SparseSearchIndex
from app.search.fusion import FusedChunk, RouteRankItem, reciprocal_rank_fusion
from app.search.hyde import generate_hyde_text
from app.search.query_expansion import QueryExpansionResult, expand_query
from app.search.vector_store import DenseRankedChunk, VectorStore


@dataclass(slots=True)
class SemanticChunkEntry:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    search_text: str
    h2: str | None
    h3: str | None
    chunk_type: str


def _short_snippet(text: str, query: str) -> str:
    text = " ".join((text or "").split())
    if not text:
        return ""
    q = query.casefold()
    t = text.casefold()
    idx = t.find(q) if q else -1
    if idx >= 0:
        start = max(0, idx - 60)
        end = min(len(text), idx + 120)
        snippet = text[start:end]
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
        return snippet
    return text[:180] + ("..." if len(text) > 180 else "")


def _infer_department(doc: Document) -> str:
    metadata_department = doc.metadata.get("department")
    if isinstance(metadata_department, str) and metadata_department.strip():
        return metadata_department.strip()
    title = doc.title or ""
    if "On-Call" in title:
        return title.split("On-Call", maxsplit=1)[0].strip()
    return ""


def _build_search_text(entry: SemanticChunkEntry) -> str:
    return "\n".join(
        [
            f"[文档] {entry.title}",
            f"[章节] {entry.h2 or ''}",
            f"[场景] {entry.h3 or ''}",
            f"[正文] {entry.text}",
        ]
    ).strip()


def _build_doc_summary_entry(doc: Document) -> SemanticChunkEntry:
    department = _infer_department(doc)
    scope = doc.metadata.get("scope") if isinstance(doc.metadata.get("scope"), str) else ""
    h2_list = [c.h2 for c in doc.chunks if c.h2]
    h3_list = [c.h3 for c in doc.chunks if c.h3]
    text = "\n".join(
        [
            f"[文档] {doc.title}",
            f"[部门] {department}",
            f"[范围] {scope}",
            f"[章节] {' | '.join(dict.fromkeys(h2_list))}",
            f"[场景] {' | '.join(dict.fromkeys(h3_list))}",
        ]
    )
    return SemanticChunkEntry(
        chunk_id=f"{doc.id}::doc-summary",
        doc_id=doc.id,
        title=doc.title,
        text=text,
        search_text=text,
        h2=None,
        h3=None,
        chunk_type="doc_summary",
    )


class SemanticSearchService:
    def __init__(
        self,
        *,
        model_client: ModelClient,
        settings: Settings,
        top_k_per_route: int = 10,
    ) -> None:
        self.model_client = model_client
        self.settings = settings
        self.top_k_per_route = top_k_per_route
        self.sparse_index = SparseSearchIndex()
        self.vector_store = VectorStore(
            model_client=model_client,
            embedding_model=settings.embedding_model or "",
            cache_path=settings.embedding_cache_path,
            snapshot_dir=settings.semantic_index_dir,
            max_input_chars=settings.embedding_max_input_chars,
            overlap_chars=settings.embedding_overlap_chars,
        )
        self._chunk_map: dict[str, SemanticChunkEntry] = {}
        self._ready = False
        self.last_build_error: str | None = None
        self._dirty = True
        self.last_build_stats: dict = {}

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def configured(self) -> bool:
        return self.model_client.configured

    def mark_dirty(self) -> None:
        self._dirty = True
        self._ready = False

    def build_from_documents(self, documents: list[Document]) -> None:
        t0 = time.perf_counter()
        if not self.configured:
            raise ModelClientError("Semantic search model API is not configured")
        timings_ms: dict[str, float] = {}
        t_entries = time.perf_counter()
        entries: list[SemanticChunkEntry] = []
        for doc in documents:
            department = _infer_department(doc)
            for chunk in doc.chunks:
                entry = SemanticChunkEntry(
                    chunk_id=chunk.chunk_id,
                    doc_id=doc.id,
                    title=doc.title,
                    text=chunk.text,
                    search_text="\n".join(
                        [
                            f"[文档] {doc.title}",
                            f"[部门] {department}",
                            f"[章节] {chunk.h2 or ''}",
                            f"[场景] {chunk.h3 or ''}",
                            f"[正文] {chunk.text}",
                        ]
                    ),
                    h2=chunk.h2,
                    h3=chunk.h3,
                    chunk_type=chunk.chunk_type,
                )
                entries.append(entry)
            entries.append(_build_doc_summary_entry(doc))
        timings_ms["build_entries"] = round((time.perf_counter() - t_entries) * 1000, 3)

        t_sparse = time.perf_counter()
        self._chunk_map = {e.chunk_id: e for e in entries}
        chunk_ids = [e.chunk_id for e in entries]
        search_texts = [e.search_text for e in entries]
        self.sparse_index.build(chunk_ids=chunk_ids, search_texts=search_texts)
        timings_ms["build_sparse"] = round((time.perf_counter() - t_sparse) * 1000, 3)
        t_vector = time.perf_counter()
        vector_stats = self.vector_store.build([(e.chunk_id, e.search_text) for e in entries])
        timings_ms["build_vector_store"] = round((time.perf_counter() - t_vector) * 1000, 3)
        self._ready = True
        self.last_build_error = None
        self._dirty = False
        timings_ms["total"] = round((time.perf_counter() - t0) * 1000, 3)
        self.last_build_stats = {
            "doc_count": len(documents),
            "entry_count": len(entries),
            "timings_ms": timings_ms,
            "vector_store": vector_stats,
        }

    def ensure_ready(self, documents: list[Document]) -> None:
        if self._ready and not self._dirty:
            return
        try:
            self.build_from_documents(documents)
        except Exception as exc:  # noqa: BLE001
            self._ready = False
            self.last_build_error = f"{type(exc).__name__}: {exc}"
            raise

    def _to_route_items_sparse(self, items: list[RankedChunk]) -> list[RouteRankItem]:
        return [RouteRankItem(chunk_id=i.chunk_id, rank=i.rank, score=i.score) for i in items]

    def _to_route_items_dense(self, items: list[DenseRankedChunk]) -> list[RouteRankItem]:
        return [RouteRankItem(chunk_id=i.chunk_id, rank=i.rank, score=i.score) for i in items]

    def _aggregate_documents(self, fused_chunks: list[FusedChunk], query: str) -> list[dict]:
        grouped: dict[str, list[FusedChunk]] = {}
        for hit in fused_chunks:
            entry = self._chunk_map.get(hit.chunk_id)
            if not entry:
                continue
            grouped.setdefault(entry.doc_id, []).append(hit)

        raw_scores: dict[str, float] = {}
        top_chunk_by_doc: dict[str, FusedChunk] = {}
        for doc_id, hits in grouped.items():
            hits.sort(key=lambda x: (-x.rrf_score, x.chunk_id))
            top_chunk_by_doc[doc_id] = hits[0]
            raw_scores[doc_id] = hits[0].rrf_score + 0.05 * math.log(1 + len(hits))

        if not raw_scores:
            return []

        vals = list(raw_scores.values())
        min_v, max_v = min(vals), max(vals)

        def norm(v: float) -> float:
            if max_v == min_v:
                return 1.0
            return (v - min_v) / (max_v - min_v)

        results: list[dict] = []
        for doc_id, raw in raw_scores.items():
            top_chunk = top_chunk_by_doc[doc_id]
            entry = self._chunk_map[top_chunk.chunk_id]
            snippet = _short_snippet(entry.text, query)
            results.append(
                {
                    "id": doc_id,
                    "title": entry.title,
                    "snippet": snippet,
                    "score": round(float(norm(raw)), 3),
                }
            )
        results.sort(key=lambda x: (-x["score"], x["id"]))
        return results

    def search(self, query: str, debug: bool = False) -> dict:
        t0 = time.perf_counter()
        timings_ms: dict[str, float] = {}
        q = query.strip()
        if not q:
            return {"query": q, "results": []}
        if not self.configured:
            raise ModelClientError("Semantic search model API is not configured")
        if not self._ready:
            raise ModelClientError("Semantic index is not ready")

        def _timed_expand() -> tuple[QueryExpansionResult, float]:
            t = time.perf_counter()
            result = expand_query(self.model_client, q)
            return result, (time.perf_counter() - t) * 1000

        def _timed_hyde() -> tuple[str, float]:
            t = time.perf_counter()
            result = generate_hyde_text(self.model_client, q)
            return result, (time.perf_counter() - t) * 1000

        t_llm_parallel = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as executor:
            f_expand = executor.submit(_timed_expand)
            f_hyde = executor.submit(_timed_hyde)
            expansion, expansion_ms = f_expand.result()
            hyde_text, hyde_ms = f_hyde.result()
        timings_ms["llm_parallel_total"] = round((time.perf_counter() - t_llm_parallel) * 1000, 3)
        timings_ms["query_expansion"] = round(float(expansion_ms), 3)
        timings_ms["hyde"] = round(float(hyde_ms), 3)
        expanded_queries = (expansion.expanded_queries or [q])[:3]
        if q not in expanded_queries:
            expanded_queries = [q, *expanded_queries[:2]]

        t_sparse = time.perf_counter()
        routes: dict[str, list[RouteRankItem]] = {}
        routes["sparse_original"] = self._to_route_items_sparse(
            self.sparse_index.search(q, top_k=self.top_k_per_route)
        )

        for idx, eq in enumerate(expanded_queries):
            route = f"sparse_expanded_{idx}"
            routes[route] = self._to_route_items_sparse(
                self.sparse_index.search(eq, top_k=self.top_k_per_route)
            )
        timings_ms["sparse_routes"] = round((time.perf_counter() - t_sparse) * 1000, 3)

        t_dense = time.perf_counter()
        dense_inputs: list[tuple[str, str]] = [("dense_original", q)]
        for idx, eq in enumerate(expanded_queries):
            dense_inputs.append((f"dense_expanded_{idx}", eq))
        if hyde_text:
            dense_inputs.append(("dense_hyde", hyde_text))

        dense_results_by_route: dict[str, list[RouteRankItem]] = {}
        if len(dense_inputs) == 1:
            route_name, text = dense_inputs[0]
            dense_results_by_route[route_name] = self._to_route_items_dense(
                self.vector_store.search(text, top_k=self.top_k_per_route)
            )
        else:
            max_workers = min(4, len(dense_inputs))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(self.vector_store.search, text, self.top_k_per_route): route_name
                    for route_name, text in dense_inputs
                }
                for future, route_name in future_map.items():
                    dense_results_by_route[route_name] = self._to_route_items_dense(future.result())
            timings_ms["dense_parallel_workers"] = float(max_workers)
        for route_name, _ in dense_inputs:
            routes[route_name] = dense_results_by_route.get(route_name, [])
        timings_ms["dense_route_count"] = float(len(dense_inputs))
        timings_ms["dense_routes"] = round((time.perf_counter() - t_dense) * 1000, 3)

        t_fuse = time.perf_counter()
        fused = reciprocal_rank_fusion(routes, k=60)
        timings_ms["rrf_fusion"] = round((time.perf_counter() - t_fuse) * 1000, 3)
        t_agg = time.perf_counter()
        results = self._aggregate_documents(fused, q)
        timings_ms["doc_aggregation"] = round((time.perf_counter() - t_agg) * 1000, 3)
        timings_ms["total"] = round((time.perf_counter() - t0) * 1000, 3)

        payload = {"query": q, "results": results}
        if debug:
            payload["debug"] = {
                "intent": expansion.intent,
                "expanded_queries": expanded_queries,
                "keywords": expansion.keywords,
                "hyde_text": hyde_text,
                "routes": {
                    route: [
                        {"chunk_id": r.chunk_id, "rank": r.rank, "score": round(float(r.score), 6)}
                        for r in ranked[: self.top_k_per_route]
                    ]
                    for route, ranked in routes.items()
                },
                "top_chunks": [
                    {
                        "chunk_id": item.chunk_id,
                        "rrf_score": round(item.rrf_score, 6),
                        "doc_id": self._chunk_map[item.chunk_id].doc_id if item.chunk_id in self._chunk_map else "",
                        "evidence": item.evidence,
                    }
                    for item in fused[:20]
                ],
                "timings_ms": timings_ms,
                "build_stats": self.last_build_stats,
            }
        return payload

    def preselect_documents(self, query: str, top_k: int = 5) -> list[SemanticPreselectDocument]:
        q = query.strip()
        if not q:
            return []
        if not self.configured or not self._ready:
            raise ModelClientError("Semantic index is not ready")

        expansion: QueryExpansionResult = expand_query(self.model_client, q)
        hyde_text = generate_hyde_text(self.model_client, q)
        expanded_queries = (expansion.expanded_queries or [q])[:3]
        if q not in expanded_queries:
            expanded_queries = [q, *expanded_queries[:2]]

        routes: dict[str, list[RouteRankItem]] = {}
        routes["sparse_original"] = self._to_route_items_sparse(
            self.sparse_index.search(q, top_k=self.top_k_per_route)
        )
        for idx, eq in enumerate(expanded_queries):
            routes[f"sparse_expanded_{idx}"] = self._to_route_items_sparse(
                self.sparse_index.search(eq, top_k=self.top_k_per_route)
            )

        dense_inputs: list[tuple[str, str]] = [("dense_original", q)]
        dense_inputs.extend((f"dense_expanded_{idx}", eq) for idx, eq in enumerate(expanded_queries))
        if hyde_text:
            dense_inputs.append(("dense_hyde", hyde_text))

        dense_results_by_route: dict[str, list[RouteRankItem]] = {}
        if len(dense_inputs) == 1:
            route_name, text = dense_inputs[0]
            dense_results_by_route[route_name] = self._to_route_items_dense(
                self.vector_store.search(text, top_k=self.top_k_per_route)
            )
        else:
            max_workers = min(4, len(dense_inputs))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(self.vector_store.search, text, self.top_k_per_route): route_name
                    for route_name, text in dense_inputs
                }
                for future, route_name in future_map.items():
                    dense_results_by_route[route_name] = self._to_route_items_dense(future.result())
        for route_name, _ in dense_inputs:
            routes[route_name] = dense_results_by_route.get(route_name, [])

        fused = reciprocal_rank_fusion(routes, k=60)
        by_doc: dict[str, list[FusedChunk]] = {}
        for hit in fused:
            entry = self._chunk_map.get(hit.chunk_id)
            if not entry:
                continue
            by_doc.setdefault(entry.doc_id, []).append(hit)

        docs: list[SemanticPreselectDocument] = []
        for doc_id, hits in by_doc.items():
            hits.sort(key=lambda x: (-x.rrf_score, x.chunk_id))
            top_hit = hits[0]
            entry = self._chunk_map[top_hit.chunk_id]
            matched_chunks = []
            for h in hits[:5]:
                ce = self._chunk_map.get(h.chunk_id)
                if not ce:
                    continue
                matched_chunks.append(
                    SemanticPreselectChunk(
                        chunk_id=h.chunk_id,
                        snippet=_short_snippet(ce.text, q),
                        score=round(float(h.rrf_score), 6),
                    )
                )
            docs.append(
                SemanticPreselectDocument(
                    doc_id=doc_id,
                    fname=f"{doc_id}.html",
                    title=entry.title,
                    score=round(float(top_hit.rrf_score), 6),
                    snippet=_short_snippet(entry.text, q),
                    matched_chunks=matched_chunks,
                )
            )

        docs.sort(key=lambda d: (-d.score, d.doc_id))
        return docs[:top_k]
