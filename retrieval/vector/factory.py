from __future__ import annotations

from .bm25 import BM25SparseRetriever
from .config import VectorRetrievalConfig
from .embeddings import Embedder, create_embedder
from .qdrant_store import QdrantVectorStore
from .reranker import create_reranker
from .retriever import HybridRetriever


def create_retriever(
    config: VectorRetrievalConfig,
    *,
    embedder: Embedder | None = None,
) -> HybridRetriever | None:
    if not config.enabled():
        return None
    if config.vector_store != "qdrant":
        raise ValueError(f"Unsupported VECTOR_STORE={config.vector_store!r}. Use 'none' or 'qdrant'.")

    actual_embedder = embedder or create_embedder(config.embedding_model)
    vector_store = QdrantVectorStore(config, actual_embedder)
    sparse_retriever = BM25SparseRetriever(vector_store) if config.sparse_backend == "local_bm25" else None
    reranker = create_reranker(config.enable_reranker, config.reranker_model)
    return HybridRetriever(
        vector_store,
        sparse_retriever,
        reranker,
        retrieval_mode=config.retrieval_mode,
        rrf_k=config.rrf_k,
        sparse_backend=config.sparse_backend,
        bm25_model=config.bm25_model,
        bm25_tokenizer=config.bm25_tokenizer,
        hybrid_fusion=config.hybrid_fusion,
    )