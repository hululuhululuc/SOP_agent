from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.llm.model_client import ModelClient, ModelClientError


@dataclass(slots=True)
class DenseRankedChunk:
    chunk_id: str
    score: float
    rank: int


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class VectorStore:
    def __init__(
        self,
        *,
        model_client: ModelClient,
        embedding_model: str,
        cache_path: str,
        batch_size: int = 16,
        snapshot_dir: str | None = None,
        max_input_chars: int = 6000,
        overlap_chars: int = 400,
    ) -> None:
        self._model_client = model_client
        self._embedding_model = embedding_model
        self._cache_path = Path(cache_path)
        self._batch_size = batch_size
        self._snapshot_dir = Path(snapshot_dir) if snapshot_dir else self._cache_path.parent / "semantic_index"
        self._manifest_path = self._snapshot_dir / "manifest.json"
        self._meta_path = self._snapshot_dir / "chunk_meta.json"
        self._vectors_path = self._snapshot_dir / "vectors.npy"
        self._max_input_chars = max(50, int(max_input_chars))
        self._overlap_chars = max(0, int(overlap_chars))
        self._cache: dict[str, dict] = {}

        self._chunk_ids: list[str] = []
        self._search_texts: dict[str, str] = {}
        self._matrix: np.ndarray | None = None
        self._ready = False
        self.last_build_stats: dict = {}

    def _prepare_text(self, text: str) -> str:
        return " ".join((text or "").split())

    @property
    def ready(self) -> bool:
        return self._ready

    def _cache_key(self, chunk_id: str, text: str) -> str:
        payload = f"{self._embedding_model}\n{chunk_id}\n{text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_cache(self) -> None:
        if not self._cache_path.exists():
            self._cache = {}
            return
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            entries = raw.get("entries", {}) if isinstance(raw, dict) else {}
            self._cache = entries if isinstance(entries, dict) else {}
        except Exception:
            self._cache = {}

    def _save_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"entries": self._cache}
        self._atomic_write_text(self._cache_path, json.dumps(payload, ensure_ascii=False))

    def _atomic_write_text(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(content, encoding="utf-8")
        tmp_path.replace(path)

    def _atomic_write_npy(self, path: Path, matrix: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("wb") as f:
            np.save(f, matrix)
        tmp_path.replace(path)

    def _compute_index_fingerprint(self, fingerprints: dict[str, str]) -> str:
        parts = [f"{cid}:{fingerprints[cid]}" for cid in sorted(fingerprints.keys())]
        payload = "\n".join(parts)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_snapshot(self) -> tuple[dict, list[dict], np.ndarray] | None:
        if not (self._manifest_path.exists() and self._meta_path.exists() and self._vectors_path.exists()):
            return None
        try:
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            vectors = np.load(self._vectors_path)
            if not isinstance(manifest, dict) or not isinstance(meta, list):
                return None
            if vectors.ndim != 2:
                return None
            if len(meta) != vectors.shape[0]:
                return None
            if manifest.get("embedding_model") != self._embedding_model:
                return None
            return manifest, meta, vectors
        except Exception:
            return None

    def _save_snapshot(
        self,
        *,
        ordered_chunk_ids: list[str],
        chunk_fingerprints: dict[str, str],
        vectors: np.ndarray,
    ) -> None:
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        meta = [{"chunk_id": cid, "hash": chunk_fingerprints[cid]} for cid in ordered_chunk_ids]
        manifest = {
            "schema_version": 1,
            "embedding_model": self._embedding_model,
            "vector_dim": int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[0] > 0 else 0,
            "built_at": dt.datetime.now(dt.UTC).isoformat(),
            "chunk_count": len(ordered_chunk_ids),
            "index_fingerprint": self._compute_index_fingerprint(chunk_fingerprints),
            "chunk_fingerprints": chunk_fingerprints,
        }
        self._atomic_write_text(self._manifest_path, json.dumps(manifest, ensure_ascii=False))
        self._atomic_write_text(self._meta_path, json.dumps(meta, ensure_ascii=False))
        self._atomic_write_npy(self._vectors_path, vectors)

    def _try_load_snapshot_fast(self, records: list[tuple[str, str, str]]) -> bool:
        snapshot = self._read_snapshot()
        if not snapshot:
            return False
        manifest, meta, vectors = snapshot
        expected_fingerprints = {cid: h for cid, _, h in records}
        if manifest.get("chunk_fingerprints") != expected_fingerprints:
            return False
        if len(meta) != len(records):
            return False
        meta_ids = [row.get("chunk_id") for row in meta]
        record_ids = [cid for cid, _, _ in records]
        if meta_ids != record_ids:
            return False
        self._chunk_ids = record_ids
        self._search_texts = {cid: text for cid, text, _ in records}
        self._matrix = _normalize_rows(np.asarray(vectors, dtype=float))
        self._ready = True
        return True

    def _load_snapshot_vector_map(self) -> dict[str, tuple[str, list[float]]]:
        snapshot = self._read_snapshot()
        if not snapshot:
            return {}
        manifest, meta, vectors = snapshot
        if manifest.get("embedding_model") != self._embedding_model:
            return {}
        out: dict[str, tuple[str, list[float]]] = {}
        for idx, row in enumerate(meta):
            cid = row.get("chunk_id")
            h = row.get("hash")
            if not isinstance(cid, str) or not isinstance(h, str):
                continue
            out[cid] = (h, [float(v) for v in vectors[idx].tolist()])
        return out

    def _split_text_for_embedding(self, text: str) -> list[str]:
        clean = self._prepare_text(text)
        if not clean:
            return [""]
        if len(clean) <= self._max_input_chars:
            return [clean]
        overlap = min(self._overlap_chars, max(0, self._max_input_chars // 3))
        step = max(1, self._max_input_chars - overlap)
        chunks: list[str] = []
        start = 0
        while start < len(clean):
            end = min(len(clean), start + self._max_input_chars)
            chunks.append(clean[start:end])
            if end >= len(clean):
                break
            start += step
        return chunks

    def _embed_text_robust(self, text: str) -> list[float]:
        segments = self._split_text_for_embedding(text)
        if len(segments) == 1:
            rows = self._model_client.embed_texts([segments[0]])
            if not rows:
                raise ModelClientError("embedding failed")
            return rows[0]

        try:
            rows = self._model_client.embed_texts(segments)
        except ModelClientError:
            rows = []
            for part in segments:
                part_rows = self._model_client.embed_texts([part])
                if not part_rows:
                    raise ModelClientError("embedding segment failed")
                rows.append(part_rows[0])

        if len(rows) != len(segments):
            raise ModelClientError("embedding segment size mismatch")
        dim = len(rows[0])
        if dim == 0:
            raise ModelClientError("empty embedding vector")
        weighted = np.zeros(dim, dtype=float)
        total_weight = 0.0
        for segment, vec in zip(segments, rows):
            if len(vec) != dim:
                raise ModelClientError("embedding dimension mismatch across segments")
            w = float(max(1, len(segment)))
            weighted += np.asarray(vec, dtype=float) * w
            total_weight += w
        if total_weight == 0:
            raise ModelClientError("invalid embedding weight")
        return (weighted / total_weight).tolist()

    def build(self, items: list[tuple[str, str]]) -> dict:
        t0 = time.perf_counter()
        self._chunk_ids = [chunk_id for chunk_id, _ in items]
        prepared_items = [(chunk_id, self._prepare_text(text)) for chunk_id, text in items]
        records = [(chunk_id, text, self._cache_key(chunk_id, text)) for chunk_id, text in prepared_items]
        self._search_texts = {chunk_id: text for chunk_id, text, _ in records}
        stats = {
            "chunk_count": len(items),
            "snapshot_hit": False,
            "snapshot_reuse_count": 0,
            "cache_hit_count": 0,
            "embedded_count": 0,
            "timings_ms": {},
        }

        if not items:
            self._matrix = None
            self._ready = True
            stats["timings_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 3)
            self.last_build_stats = stats
            return stats

        t_snapshot = time.perf_counter()
        if self._try_load_snapshot_fast(records):
            stats["snapshot_hit"] = True
            stats["timings_ms"]["snapshot_load"] = round((time.perf_counter() - t_snapshot) * 1000, 3)
            stats["timings_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 3)
            self.last_build_stats = stats
            return stats
        stats["timings_ms"]["snapshot_load"] = round((time.perf_counter() - t_snapshot) * 1000, 3)

        t_cache = time.perf_counter()
        self._load_cache()
        snapshot_map = self._load_snapshot_vector_map()
        stats["timings_ms"]["cache_load"] = round((time.perf_counter() - t_cache) * 1000, 3)
        embeddings_by_chunk: dict[str, list[float]] = {}
        to_embed: list[tuple[str, str, str]] = []

        t_scan = time.perf_counter()
        for chunk_id, text, key in records:
            if chunk_id in snapshot_map and snapshot_map[chunk_id][0] == key:
                embeddings_by_chunk[chunk_id] = snapshot_map[chunk_id][1]
                stats["snapshot_reuse_count"] += 1
                continue
            row = self._cache.get(key)
            if row and isinstance(row.get("embedding"), list):
                embeddings_by_chunk[chunk_id] = [float(v) for v in row["embedding"]]
                stats["cache_hit_count"] += 1
            else:
                to_embed.append((chunk_id, text, key))
        stats["timings_ms"]["fingerprint_scan"] = round((time.perf_counter() - t_scan) * 1000, 3)

        t_embed = time.perf_counter()
        for i in range(0, len(to_embed), self._batch_size):
            batch = to_embed[i : i + self._batch_size]
            texts = [text for _, text, _ in batch]
            try:
                vectors = [self._embed_text_robust(text) for text in texts]
                if len(vectors) != len(batch):
                    raise ModelClientError("embedding batch size mismatch")
                for (chunk_id, text, key), emb in zip(batch, vectors):
                    embeddings_by_chunk[chunk_id] = emb
                    self._cache[key] = {
                        "embedding_model": self._embedding_model,
                        "chunk_id": chunk_id,
                        "hash": key,
                        "embedding": emb,
                    }
                    stats["embedded_count"] += 1
            except ModelClientError:
                for chunk_id, text, key in batch:
                    emb = self._embed_with_fallback(text)
                    embeddings_by_chunk[chunk_id] = emb
                    self._cache[key] = {
                        "embedding_model": self._embedding_model,
                        "chunk_id": chunk_id,
                        "hash": key,
                        "embedding": emb,
                    }
                    stats["embedded_count"] += 1
        stats["timings_ms"]["embed_missing"] = round((time.perf_counter() - t_embed) * 1000, 3)

        t_save_cache = time.perf_counter()
        self._save_cache()
        stats["timings_ms"]["cache_save"] = round((time.perf_counter() - t_save_cache) * 1000, 3)
        t_matrix = time.perf_counter()
        ordered = [embeddings_by_chunk[chunk_id] for chunk_id in self._chunk_ids]
        matrix = np.asarray(ordered, dtype=float)
        normalized_matrix = _normalize_rows(matrix)
        self._matrix = normalized_matrix
        stats["timings_ms"]["matrix_build"] = round((time.perf_counter() - t_matrix) * 1000, 3)
        t_save_snapshot = time.perf_counter()
        self._save_snapshot(
            ordered_chunk_ids=self._chunk_ids,
            chunk_fingerprints={chunk_id: key for chunk_id, _, key in records},
            vectors=normalized_matrix,
        )
        stats["timings_ms"]["snapshot_save"] = round((time.perf_counter() - t_save_snapshot) * 1000, 3)
        self._ready = True
        stats["timings_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 3)
        self.last_build_stats = stats
        return stats

    def embed_query(self, text: str) -> np.ndarray:
        v = np.asarray(self._embed_text_robust(text), dtype=float)
        norm = np.linalg.norm(v)
        if norm == 0:
            return v
        return v / norm

    def search_by_embedding(self, query_embedding: np.ndarray, top_k: int = 10) -> list[DenseRankedChunk]:
        if not self._ready or self._matrix is None:
            return []
        if query_embedding.ndim != 1:
            raise ModelClientError("query embedding shape invalid")
        if self._matrix.shape[1] != query_embedding.shape[0]:
            raise ModelClientError("embedding dimension mismatch")

        scores = self._matrix @ query_embedding
        top_idx = np.argsort(-scores)[:top_k]
        out: list[DenseRankedChunk] = []
        rank = 1
        for idx in top_idx:
            score = float(scores[idx])
            if score <= 0:
                continue
            out.append(DenseRankedChunk(chunk_id=self._chunk_ids[int(idx)], score=score, rank=rank))
            rank += 1
        return out

    def search(self, text: str, top_k: int = 10) -> list[DenseRankedChunk]:
        q = self.embed_query(text)
        return self.search_by_embedding(q, top_k=top_k)

    def _embed_with_fallback(self, text: str) -> list[float]:
        try:
            return self._embed_text_robust(text)
        except ModelClientError:
            pass
        shorter_len = max(50, min(300, self._max_input_chars // 2))
        shorter = self._prepare_text(text)[:shorter_len]
        rows = self._model_client.embed_texts([shorter])
        if not rows or not rows[0]:
            raise ModelClientError("embedding fallback failed")
        return rows[0]
