from __future__ import annotations

import asyncio
from pathlib import Path

from main import run_pipeline
from retrieval.evidence import EvidenceChunk, EvidenceSource
from retrieval.vector import (
    BM25SparseRetriever,
    HybridRetriever,
    LegacyHashingEmbedder,
    LexicalReranker,
    NoOpReranker,
    QdrantVectorStore,
    RetrievalHit,
    VectorRetrievalConfig,
    reciprocal_rank_fusion,
)


class KeywordEmbedder:
    model_name = "test-keyword"

    def __init__(self) -> None:
        self.vocabulary = ["agent", "workflow", "risk", "finance", "medical"]

    @property
    def dimension(self) -> int:
        return len(self.vocabulary)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        vector = [1.0 if term in lowered else 0.0 for term in self.vocabulary]
        if not any(vector):
            vector[0] = 0.1
        return vector


def _config(tmp_path: Path) -> VectorRetrievalConfig:
    return VectorRetrievalConfig(
        vector_store="qdrant",
        qdrant_mode="local",
        qdrant_path=str(tmp_path / "qdrant"),
        qdrant_collection="test_research_evidence",
        embedding_model="legacy-hashing",
        retrieval_mode="hybrid",
        enable_reranker=True,
        reranker_model="lexical",
        dense_top_n=4,
        sparse_top_n=4,
        final_top_k=3,
    )


def _source(source_id: str, url: str = "https://example.com/a") -> EvidenceSource:
    return EvidenceSource(
        source_id=source_id,
        title=f"Source {source_id}",
        url=url,
        domain=url.split("/")[2],
        provider="mock",
        published_at=None,
        retrieved_at="2026-01-01T00:00:00+00:00",
        author=None,
        fetch_status="success",
        content_hash=f"source-{source_id}",
    )


def _chunk(source_id: str, chunk_id: str, text: str, url: str = "https://example.com/a") -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=chunk_id,
        source_id=source_id,
        text=text,
        position=1,
        title=f"Chunk {chunk_id}",
        url=url,
        published_at=None,
        retrieved_at="2026-01-01T00:00:00+00:00",
    )


def _store(tmp_path: Path) -> QdrantVectorStore:
    return QdrantVectorStore(_config(tmp_path), KeywordEmbedder())


def test_qdrant_local_mode_creates_collection(tmp_path: Path):
    store = _store(tmp_path)
    try:
        assert store.collection_exists() is True
    finally:
        store.close()


def test_evidence_chunk_upsert_and_metadata_filter(tmp_path: Path):
    store = _store(tmp_path)
    try:
        chunks = [
            _chunk("S1", "S1-C1", "AI agent workflow evidence"),
            _chunk("S2", "S2-C1", "Finance report evidence", "https://finance.example.com/a"),
        ]
        result = store.upsert_chunks(
            chunks,
            run_id="run_a",
            task_id="task_1",
            sources={"S1": _source("S1"), "S2": _source("S2", "https://finance.example.com/a")},
        )

        assert result.upserted == 2
        hits = store.search("agent workflow", top_k=5, filters={"run_id": "run_a", "task_id": "task_1"})
        assert hits
        assert all("run_a" in hit.payload["run_id"] for hit in hits)
        assert all("task_1" in hit.payload["task_id"] for hit in hits)

        no_hits = store.search("agent workflow", top_k=5, filters={"run_id": "missing"})
        assert no_hits == []
    finally:
        store.close()


def test_dense_search_returns_relevant_chunk(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.upsert_chunks(
            [
                _chunk("S1", "S1-C1", "AI agent workflow orchestration"),
                _chunk("S2", "S2-C1", "Medical diagnosis benchmark"),
            ],
            run_id="run_dense",
            task_id="task_1",
            sources={"S1": _source("S1"), "S2": _source("S2")},
        )
        hits = store.search("agent workflow", top_k=2, filters={"run_id": "run_dense"})
        assert hits[0].chunk.chunk_id == "S1-C1"
    finally:
        store.close()


def test_bm25_returns_expected_result(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.upsert_chunks(
            [
                _chunk("S1", "S1-C1", "enterprise agent workflow citations"),
                _chunk("S2", "S2-C1", "financial market earnings data"),
            ],
            run_id="run_bm25",
            task_id="task_1",
            sources={"S1": _source("S1"), "S2": _source("S2")},
        )
        bm25 = BM25SparseRetriever(store)
        hits = bm25.search("workflow citations", top_k=2, filters={"run_id": "run_bm25"})
        assert hits[0].chunk.chunk_id == "S1-C1"
        assert hits[0].sparse_rank == 1
        assert hits[0].to_dict()["bm25_rank"] == 1
    finally:
        store.close()


def test_rrf_ranking_prefers_items_seen_by_both_lists():
    chunk_a = _chunk("S1", "S1-C1", "agent workflow")
    chunk_b = _chunk("S2", "S2-C1", "agent risk")
    dense = [
        RetrievalHit(chunk=chunk_a, payload={"chunk_id": "S1-C1"}, point_id="a", dense_score=0.8),
        RetrievalHit(chunk=chunk_b, payload={"chunk_id": "S2-C1"}, point_id="b", dense_score=0.7),
    ]
    sparse = [
        RetrievalHit(chunk=chunk_b, payload={"chunk_id": "S2-C1"}, point_id="b", sparse_score=3.0),
    ]

    fused = reciprocal_rank_fusion(dense, sparse, k=60)

    assert fused[0].point_id == "b"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    assert fused[0].rrf_score is not None


def test_reranker_interface_sets_scores_and_final_rank():
    hits = [
        RetrievalHit(chunk=_chunk("S1", "S1-C1", "unrelated text"), payload={}, point_id="a"),
        RetrievalHit(chunk=_chunk("S2", "S2-C1", "agent workflow evidence"), payload={}, point_id="b"),
    ]
    reranked = LexicalReranker().rerank("agent workflow", hits, top_k=2)

    assert reranked[0].point_id == "b"
    assert reranked[0].rerank_score is not None
    assert reranked[0].final_rank == 1


def test_delete_by_run_id_does_not_affect_other_runs(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.upsert_chunks(
            [_chunk("S1", "S1-C1", "agent workflow run one")],
            run_id="run_delete",
            task_id="task_1",
            sources={"S1": _source("S1")},
        )
        store.upsert_chunks(
            [_chunk("S2", "S2-C1", "agent workflow run two")],
            run_id="run_keep",
            task_id="task_1",
            sources={"S2": _source("S2")},
        )

        store.delete_by_run_id("run_delete")

        assert store.search("agent workflow", top_k=5, filters={"run_id": "run_delete"}) == []
        assert store.search("agent workflow", top_k=5, filters={"run_id": "run_keep"})
    finally:
        store.close()


def test_duplicate_content_hash_is_not_written_twice(tmp_path: Path):
    store = _store(tmp_path)
    try:
        result = store.upsert_chunks(
            [
                _chunk("S1", "S1-C1", "duplicate agent evidence"),
                _chunk("S1", "S1-C2", "duplicate agent evidence"),
            ],
            run_id="run_dupe",
            task_id="task_1",
            sources={"S1": _source("S1")},
        )

        assert result.upserted == 1
        assert result.skipped_duplicates == 1
        assert len(store.scroll(filters={"run_id": "run_dupe"})) == 1
    finally:
        store.close()


def test_hybrid_retriever_returns_stage_scores(tmp_path: Path):
    store = _store(tmp_path)
    try:
        retriever = HybridRetriever(
            store,
            BM25SparseRetriever(store),
            LexicalReranker(),
            retrieval_mode="hybrid",
        )
        retriever.upsert_chunks(
            [
                _chunk("S1", "S1-C1", "AI agent workflow citations"),
                _chunk("S2", "S2-C1", "finance report risk"),
            ],
            run_id="run_hybrid",
            task_id="task_1",
            sources={"S1": _source("S1"), "S2": _source("S2")},
        )
        hits = retriever.hybrid_search(
            "agent workflow citations",
            dense_top_n=3,
            sparse_top_n=3,
            final_top_k=2,
            filters={"run_id": "run_hybrid", "task_id": "task_1", "memory_type": "raw_evidence"},
        )

        assert hits[0].chunk.chunk_id == "S1-C1"
        assert hits[0].dense_rank is not None
        assert hits[0].sparse_rank is not None
        assert hits[0].rrf_score is not None
        assert hits[0].rerank_score is not None
    finally:
        store.close()


def test_legacy_mock_pipeline_runs_with_qdrant_disabled():
    result = asyncio.run(
        run_pipeline(
            question="Analyze agent workflows",
            provider="mock",
            concurrency=2,
            enable_red_blue=False,
            enable_memory=False,
            enable_web_search=False,
            vector_store="none",
            save_outputs=False,
        )
    )

    assert result["final_report"]
    assert result["logs"]["vector_store"] == "none"
    assert result["used_sources"] == []


def test_legacy_hashing_embedder_is_explicit_fallback():
    embedder = LegacyHashingEmbedder(n_features=16)
    assert embedder.dimension == 16
    assert embedder.model_name == "legacy-hashing"
    assert len(embedder.embed_query("agent")) == 16


def test_repeated_content_hash_across_runs_reuses_point_and_filters_metadata(tmp_path: Path):
    store = _store(tmp_path)
    try:
        text = "shared agent workflow evidence"
        first = store.upsert_chunks(
            [_chunk("S1", "S1-C1", text, "https://one.example.com/a")],
            run_id="run_a",
            task_id="task_1",
            sources={"S1": _source("S1", "https://one.example.com/a")},
        )
        count_after_first = store.collection_info()["points_count"]
        second = store.upsert_chunks(
            [_chunk("S9", "S9-C3", text, "https://two.example.com/a")],
            run_id="run_b",
            task_id="task_2",
            sources={"S9": _source("S9", "https://two.example.com/a")},
        )
        count_after_second = store.collection_info()["points_count"]

        assert first.upserted == 1
        assert second.upserted == 0
        assert count_after_first == count_after_second == 1
        run_b_hits = store.search("agent workflow", top_k=5, filters={"run_id": "run_b", "task_id": "task_2"})
        assert run_b_hits[0].chunk.source_id == "S9"
        assert run_b_hits[0].chunk.chunk_id == "S9-C3"
        assert store.search("agent workflow", top_k=5, filters={"run_id": "run_a", "task_id": "task_2"}) == []
    finally:
        store.close()


def test_bm25_cache_invalidates_when_evidence_changes(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.upsert_chunks(
            [_chunk("S1", "S1-C1", "agent workflow evidence")],
            run_id="run_cache",
            task_id="task_1",
            sources={"S1": _source("S1")},
        )
        bm25 = BM25SparseRetriever(store)
        assert bm25.search("workflow", top_k=2, filters={"run_id": "run_cache"})

        store.upsert_chunks(
            [_chunk("S2", "S2-C1", "medical retrieval evidence")],
            run_id="run_cache",
            task_id="task_1",
            sources={"S2": _source("S2")},
        )
        hits = bm25.search("medical", top_k=2, filters={"run_id": "run_cache"})
        assert hits[0].chunk.chunk_id == "S2-C1"
    finally:
        store.close()


def test_noop_reranker_marks_skipped(tmp_path: Path):
    store = _store(tmp_path)
    try:
        retriever = HybridRetriever(
            store,
            BM25SparseRetriever(store),
            NoOpReranker(),
            retrieval_mode="hybrid",
        )
        retriever.upsert_chunks(
            [_chunk("S1", "S1-C1", "agent workflow evidence")],
            run_id="run_no_rerank",
            task_id="task_1",
            sources={"S1": _source("S1")},
        )
        hits, trace = retriever.hybrid_search_with_trace(
            "agent workflow",
            dense_top_n=2,
            sparse_top_n=2,
            final_top_k=1,
            filters={"run_id": "run_no_rerank", "task_id": "task_1"},
        )

        assert trace["reranker_skipped"] is True
        assert trace["reranker_kind"] == "disabled"
        assert "reranker_skipped" in hits[0].stages
    finally:
        store.close()


