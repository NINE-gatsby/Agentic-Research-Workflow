from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from retrieval.evidence import EvidenceChunk, EvidenceSource

from .bm25 import BM25SparseRetriever
from .models import RetrievalHit, UpsertResult
from .qdrant_store import VectorStore
from .reranker import Reranker
from .rrf import reciprocal_rank_fusion


class Retriever(Protocol):
    def upsert_chunks(
        self,
        chunks: list[EvidenceChunk],
        *,
        run_id: str,
        task_id: str,
        sources: Mapping[str, EvidenceSource] | None = None,
        memory_type: str = "raw_evidence",
        source_type: str = "web",
    ) -> UpsertResult:
        ...

    def dense_search(
        self,
        query: str,
        *,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        ...

    def sparse_search(
        self,
        query: str,
        *,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        ...

    def hybrid_search(
        self,
        query: str,
        *,
        dense_top_n: int,
        sparse_top_n: int,
        final_top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        ...

    def close(self) -> None:
        ...


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        sparse_retriever: BM25SparseRetriever,
        reranker: Reranker,
        *,
        retrieval_mode: str = "hybrid",
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.sparse_retriever = sparse_retriever
        self.reranker = reranker
        self.retrieval_mode = retrieval_mode
        self.rrf_k = rrf_k

    def upsert_chunks(
        self,
        chunks: list[EvidenceChunk],
        *,
        run_id: str,
        task_id: str,
        sources: Mapping[str, EvidenceSource] | None = None,
        memory_type: str = "raw_evidence",
        source_type: str = "web",
    ) -> UpsertResult:
        return self.vector_store.upsert_chunks(
            chunks,
            run_id=run_id,
            task_id=task_id,
            sources=sources,
            memory_type=memory_type,
            source_type=source_type,
        )

    def dense_search(
        self,
        query: str,
        *,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        hits = self.vector_store.search(query, top_k=top_k, filters=filters)
        for rank, hit in enumerate(hits, start=1):
            hit.dense_rank = rank
            if "dense" not in hit.stages:
                hit.stages.append("dense")
        return hits

    def sparse_search(
        self,
        query: str,
        *,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        return self.sparse_retriever.search(query, top_k=top_k, filters=filters)

    def hybrid_search(
        self,
        query: str,
        *,
        dense_top_n: int,
        sparse_top_n: int,
        final_top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        hits, _ = self.hybrid_search_with_trace(
            query,
            dense_top_n=dense_top_n,
            sparse_top_n=sparse_top_n,
            final_top_k=final_top_k,
            filters=filters,
        )
        return hits

    def hybrid_search_with_trace(
        self,
        query: str,
        *,
        dense_top_n: int,
        sparse_top_n: int,
        final_top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[RetrievalHit], dict[str, Any]]:
        mode = self.retrieval_mode.lower()
        dense_hits: list[RetrievalHit] = []
        sparse_hits: list[RetrievalHit] = []

        if mode in {"dense", "hybrid"}:
            dense_hits = self.dense_search(query, top_k=dense_top_n, filters=filters)
        if mode in {"sparse", "bm25", "hybrid"}:
            sparse_hits = self.sparse_search(query, top_k=sparse_top_n, filters=filters)

        if mode == "dense":
            fused = dense_hits
            rrf_applied = False
        elif mode in {"sparse", "bm25"}:
            fused = sparse_hits
            rrf_applied = False
        else:
            fused = reciprocal_rank_fusion(dense_hits, sparse_hits, k=self.rrf_k)
            rrf_applied = True

        final_hits = self.rerank(query, fused, top_k=final_top_k)
        trace = {
            "retrieval_mode": mode,
            "filters": filters or {},
            "dense_rankings": [hit.to_dict() for hit in dense_hits],
            "bm25_rankings": [hit.to_dict() for hit in sparse_hits],
            "rrf_applied": rrf_applied,
            "rrf_k": self.rrf_k,
            "rrf_rankings": [hit.to_dict() for hit in fused] if rrf_applied else [],
            "final_rankings": [hit.to_dict() for hit in final_hits],
            **self.reranker_info(),
        }
        return final_hits, trace

    def rerank(self, query: str, hits: list[RetrievalHit], *, top_k: int) -> list[RetrievalHit]:
        return self.reranker.rerank(query, hits, top_k)

    def reranker_info(self) -> dict[str, Any]:
        return {
            "reranker_model": getattr(self.reranker, "model_name", "unknown"),
            "reranker_kind": getattr(self.reranker, "kind", "unknown"),
            "reranker_fallback": bool(getattr(self.reranker, "fallback", False)),
            "reranker_skipped": getattr(self.reranker, "model_name", "") == "disabled",
        }

    def close(self) -> None:
        self.vector_store.close()

    def collection_info(self) -> dict[str, Any]:
        info = getattr(self.vector_store, "collection_info", None)
        if not info:
            return {}
        return dict(info())
