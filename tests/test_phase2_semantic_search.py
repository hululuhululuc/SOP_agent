from __future__ import annotations

import json
from pathlib import Path

from app.llm.model_client import ModelClientError
from app.search.fusion import RouteRankItem, reciprocal_rank_fusion
from app.search.vector_store import VectorStore
from tests.fake_model_client import FakeModelClient


class CountingFakeModelClient(FakeModelClient):
    def __init__(self) -> None:
        super().__init__()
        self.embed_calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        return super().embed_texts(texts)


class LengthLimitedFakeModelClient(FakeModelClient):
    def __init__(self, max_chars_per_text: int) -> None:
        super().__init__()
        self.max_chars_per_text = max_chars_per_text

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        for text in texts:
            if len(text) > self.max_chars_per_text:
                raise ModelClientError("input too long")
        return super().embed_texts(texts)


def test_vector_store_build_search_and_cache_rehash(tmp_path: Path) -> None:
    cache_path = tmp_path / "embeddings.json"
    client = FakeModelClient()
    store = VectorStore(
        model_client=client,
        embedding_model="fake-embedding",
        cache_path=str(cache_path),
        batch_size=2,
    )
    items = [
        ("c1", "后端服务 OOM 故障排查"),
        ("c2", "信息安全 黑客攻击 应急响应"),
        ("c3", "AI 模型 GPU 推理故障"),
    ]
    store.build(items)
    top = store.search("黑客攻击", top_k=2)
    assert top
    assert top[0].chunk_id == "c2"

    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    first_count = len(raw["entries"])
    assert first_count >= 3

    items_changed = [
        ("c1", "后端服务 OOM 故障排查 v2"),
        ("c2", "信息安全 黑客攻击 应急响应"),
        ("c3", "AI 模型 GPU 推理故障"),
    ]
    store.build(items_changed)
    raw2 = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(raw2["entries"]) > first_count


def test_vector_store_local_snapshot_reuse_without_reembedding(tmp_path: Path) -> None:
    cache_path = tmp_path / "embeddings.json"
    snapshot_dir = tmp_path / "semantic_index"
    items = [
        ("c1", "后端服务 OOM 故障排查"),
        ("c2", "信息安全 黑客攻击 应急响应"),
    ]

    client1 = CountingFakeModelClient()
    store1 = VectorStore(
        model_client=client1,
        embedding_model="fake-embedding",
        cache_path=str(cache_path),
        snapshot_dir=str(snapshot_dir),
    )
    store1.build(items)
    assert client1.embed_calls > 0
    assert (snapshot_dir / "manifest.json").exists()
    assert (snapshot_dir / "chunk_meta.json").exists()
    assert (snapshot_dir / "vectors.npy").exists()

    client2 = CountingFakeModelClient()
    store2 = VectorStore(
        model_client=client2,
        embedding_model="fake-embedding",
        cache_path=str(cache_path),
        snapshot_dir=str(snapshot_dir),
    )
    store2.build(items)
    assert client2.embed_calls == 0
    res = store2.search("黑客攻击", top_k=1)
    assert res and res[0].chunk_id == "c2"


def test_vector_store_long_text_is_chunked_before_embedding(tmp_path: Path) -> None:
    cache_path = tmp_path / "embeddings.json"
    long_text = "机器学习模型故障排查 " * 1000
    client = LengthLimitedFakeModelClient(max_chars_per_text=120)
    store = VectorStore(
        model_client=client,
        embedding_model="fake-embedding",
        cache_path=str(cache_path),
        max_input_chars=100,
        overlap_chars=20,
    )
    store.build([("long-1", long_text)])
    results = store.search("机器学习模型出问题", top_k=1)
    assert results and results[0].chunk_id == "long-1"


def test_rrf_fusion_prefers_multi_route_hits() -> None:
    routes = {
        "r1": [
            RouteRankItem(chunk_id="chunk-a", rank=1, score=0.9),
            RouteRankItem(chunk_id="chunk-b", rank=2, score=0.7),
        ],
        "r2": [
            RouteRankItem(chunk_id="chunk-c", rank=1, score=0.95),
            RouteRankItem(chunk_id="chunk-a", rank=2, score=0.8),
        ],
    }
    fused = reciprocal_rank_fusion(routes, k=60)
    assert fused
    assert fused[0].chunk_id == "chunk-a"
    assert "r1" in fused[0].evidence and "r2" in fused[0].evidence

