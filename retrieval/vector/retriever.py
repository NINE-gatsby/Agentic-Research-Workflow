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
        sparse_retriever: BM25SparseRetriever | None,
        reranker: Reranker,
        *,
        retrieval_mode: str = "hybrid",
        rrf_k: int = 60,
        sparse_backend: str = "local_bm25",
        bm25_model: str = "qdrant/bm25",
        bm25_tokenizer: str = "multilingual",
        hybrid_fusion: str = "rrf",
    ) -> None:
        self.vector_store = vector_store
        self.sparse_retriever = sparse_retriever
        self.reranker = reranker
        self.retrieval_mode = retrieval_mode
        self.rrf_k = rrf_k
        self.sparse_backend = sparse_backend
        self.bm25_model = bm25_model
        self.bm25_tokenizer = bm25_tokenizer
        self.hybrid_fusion = hybrid_fusion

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
        if self.sparse_backend == "qdrant_bm25":
            search = getattr(self.vector_store, "sparse_search", None)
            if search is None:
                raise RuntimeError("VectorStore does not support Qdrant native sparse search.")
            return search(query, top_k=top_k, filters=filters)
        if self.sparse_retriever is None:
            raise RuntimeError("Local BM25 sparse retriever is not configured.")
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
            fusion_backend = "none"
        elif mode in {"sparse", "bm25"}:
            fused = sparse_hits
            rrf_applied = False
            fusion_backend = "none"
        elif self.sparse_backend == "qdrant_bm25":
            native_hybrid = getattr(self.vector_store, "hybrid_search", None)
            if native_hybrid is None:
                raise RuntimeError("VectorStore does not support Qdrant native hybrid search.")
            fused = native_hybrid(
                query,
                dense_top_n=dense_top_n,
                sparse_top_n=sparse_top_n,
                final_top_k=final_top_k,
                filters=filters,
            )
            rrf_applied = True
            fusion_backend = f"qdrant_fusion_query_{self.hybrid_fusion}"
        else:
            fused = reciprocal_rank_fusion(dense_hits, sparse_hits, k=self.rrf_k)
            rrf_applied = True
            fusion_backend = "python_rrf"

        final_hits = self.rerank(query, fused, top_k=final_top_k)
        trace = {
            "retrieval_mode": mode,
            "filters": filters or {},
            "dense_rankings": [hit.to_dict() for hit in dense_hits],
            "bm25_rankings": [hit.to_dict() for hit in sparse_hits],
            "rrf_applied": rrf_applied,
            "rrf_k": self.rrf_k,
            "fusion_backend": fusion_backend,
            "sparse_backend": self.sparse_backend,
            "bm25_model": self.bm25_model,
            "bm25_tokenizer": self.bm25_tokenizer,
            "rrf_rankings": [hit.to_dict() for hit in fused] if rrf_applied else [],
            "final_rankings": [hit.to_dict() for hit in final_hits],
            **self.reranker_info(),
        }
        return final_hits, trace

    def rerank(self, query: str, hits: list[RetrievalHit], *, top_k: int) -> list[RetrievalHit]:
        return self.reranker.rerank(query, hits, top_k)

    def reranker_info(self) -> dict[str, Any]:
        fusion_backend = "qdrant_fusion_query_rrf" if self.sparse_backend == "qdrant_bm25" else "python_rrf"
        return {
            "reranker_model": getattr(self.reranker, "model_name", "unknown"),
            "reranker_kind": getattr(self.reranker, "kind", "unknown"),
            "reranker_fallback": bool(getattr(self.reranker, "fallback", False)),
            "reranker_skipped": getattr(self.reranker, "model_name", "") == "disabled",
            "sparse_backend": self.sparse_backend,
            "bm25_model": self.bm25_model,
            "bm25_tokenizer": self.bm25_tokenizer,
            "fusion_backend": fusion_backend,
            "fallback_used": self.sparse_backend == "local_bm25",
        }

    def close(self) -> None:
        self.vector_store.close()

    def collection_info(self) -> dict[str, Any]:
        info = getattr(self.vector_store, "collection_info", None)
        if not info:
            return {}
        return dict(info())