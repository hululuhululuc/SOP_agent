from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class RouteRankItem:
    chunk_id: str
    rank: int
    score: float


@dataclass(slots=True)
class FusedChunk:
    chunk_id: str
    rrf_score: float
    evidence: dict[str, dict[str, float | int]] = field(default_factory=dict)


def reciprocal_rank_fusion(route_results: dict[str, list[RouteRankItem]], k: int = 60) -> list[FusedChunk]:
    scores: dict[str, float] = {}
    evidence: dict[str, dict[str, dict[str, float | int]]] = {}

    for route_name, items in route_results.items():
        for item in items:
            increment = 1.0 / (k + item.rank)
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + increment
            evidence.setdefault(item.chunk_id, {})[route_name] = {"rank": item.rank, "score": item.score}

    fused = [
        FusedChunk(chunk_id=chunk_id, rrf_score=score, evidence=evidence.get(chunk_id, {}))
        for chunk_id, score in scores.items()
    ]
    fused.sort(key=lambda x: (-x.rrf_score, x.chunk_id))
    return fused

