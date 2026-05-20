from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(slots=True)
class RankedChunk:
    chunk_id: str
    score: float
    rank: int


class SparseSearchIndex:
    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            lowercase=True,
        )
        self._matrix = None
        self._chunk_ids: list[str] = []
        self._fitted = False

    def build(self, chunk_ids: list[str], search_texts: list[str]) -> None:
        self._chunk_ids = list(chunk_ids)
        if not chunk_ids:
            self._matrix = None
            self._fitted = False
            return
        self._matrix = self._vectorizer.fit_transform(search_texts)
        self._fitted = True

    def search(self, query: str, top_k: int = 10) -> list[RankedChunk]:
        if not self._fitted or not query.strip():
            return []
        q = self._vectorizer.transform([query])
        scores = (self._matrix @ q.T).toarray().ravel()
        if scores.size == 0:
            return []

        top_idx = np.argsort(-scores)[:top_k]
        results: list[RankedChunk] = []
        rank = 1
        for idx in top_idx:
            score = float(scores[idx])
            if score <= 0:
                continue
            results.append(
                RankedChunk(
                    chunk_id=self._chunk_ids[int(idx)],
                    score=score,
                    rank=rank,
                )
            )
            rank += 1
        return results

