from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(slots=True)
class VectorRetrievalConfig:
    vector_store: str = "none"
    qdrant_mode: str = "local"
    qdrant_path: str = "data/qdrant"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_grpc_port: int = 6334
    qdrant_collection: str = "research_evidence"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    retrieval_mode: str = "hybrid"
    sparse_backend: str = "local_bm25"
    bm25_model: str = "qdrant/bm25"
    bm25_tokenizer: str = "multilingual"
    hybrid_fusion: str = "rrf"
    dense_top_n: int = 8
    sparse_top_n: int = 8
    final_top_k: int = 6
    enable_reranker: bool = False
    reranker_model: str = "lexical"
    rrf_k: int = 60

    @classmethod
    def from_env(cls, **overrides: object) -> "VectorRetrievalConfig":
        data: dict[str, object] = {
            "vector_store": os.getenv("VECTOR_STORE", "none"),
            "qdrant_mode": os.getenv("QDRANT_MODE", "local"),
            "qdrant_path": os.getenv("QDRANT_PATH", "data/qdrant"),
            "qdrant_url": os.getenv("QDRANT_URL") or None,
            "qdrant_api_key": os.getenv("QDRANT_API_KEY") or None,
            "qdrant_grpc_port": _env_int("QDRANT_GRPC_PORT", 6334),
            "qdrant_collection": os.getenv("QDRANT_COLLECTION", "research_evidence"),
            "embedding_model": os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            "retrieval_mode": os.getenv("RETRIEVAL_MODE", "hybrid"),
            "sparse_backend": os.getenv("SPARSE_BACKEND", "local_bm25"),
            "bm25_model": os.getenv("BM25_MODEL", "qdrant/bm25"),
            "bm25_tokenizer": os.getenv("BM25_TOKENIZER", "multilingual"),
            "hybrid_fusion": os.getenv("HYBRID_FUSION", "rrf"),
            "dense_top_n": _env_int("DENSE_TOP_N", 8),
            "sparse_top_n": _env_int("SPARSE_TOP_N", 8),
            "final_top_k": _env_int("FINAL_TOP_K", 6),
            "enable_reranker": _env_bool("ENABLE_RERANKER", False),
            "reranker_model": os.getenv("RERANKER_MODEL", "lexical"),
            "rrf_k": _env_int("RRF_K", 60),
        }
        data.update({key: value for key, value in overrides.items() if value is not None})
        config = cls(**data)
        config.vector_store = config.vector_store.lower()
        config.qdrant_mode = config.qdrant_mode.lower()
        config.retrieval_mode = config.retrieval_mode.lower()
        config.sparse_backend = config.sparse_backend.lower()
        config.hybrid_fusion = config.hybrid_fusion.lower()
        config.qdrant_path = str(Path(config.qdrant_path))
        config.validate()
        return config

    def validate(self) -> None:
        if self.vector_store not in {"none", "qdrant"}:
            raise ValueError(f"Unsupported VECTOR_STORE={self.vector_store!r}. Use 'none' or 'qdrant'.")
        if self.vector_store == "none":
            return
        if self.qdrant_mode not in {"local", "server"}:
            raise ValueError(f"Unsupported QDRANT_MODE={self.qdrant_mode!r}. Use 'local' or 'server'.")
        if self.sparse_backend not in {"local_bm25", "qdrant_bm25"}:
            raise ValueError("SPARSE_BACKEND must be 'local_bm25' or 'qdrant_bm25'.")
        if self.hybrid_fusion != "rrf":
            raise ValueError("Only HYBRID_FUSION=rrf is supported in this stage.")
        if self.sparse_backend == "qdrant_bm25" and self.qdrant_mode != "server":
            raise ValueError("SPARSE_BACKEND=qdrant_bm25 requires QDRANT_MODE=server. Use local_bm25 for Local Mode.")

    def enabled(self) -> bool:
        return self.vector_store != "none"

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "vector_store": self.vector_store,
            "qdrant_mode": self.qdrant_mode,
            "qdrant_path": self.qdrant_path,
            "qdrant_url": self.qdrant_url,
            "qdrant_api_key_configured": bool(self.qdrant_api_key),
            "qdrant_grpc_port": self.qdrant_grpc_port,
            "qdrant_collection": self.qdrant_collection,
            "embedding_model": self.embedding_model,
            "retrieval_mode": self.retrieval_mode,
            "sparse_backend": self.sparse_backend,
            "bm25_model": self.bm25_model,
            "bm25_tokenizer": self.bm25_tokenizer,
            "hybrid_fusion": self.hybrid_fusion,
            "dense_top_n": self.dense_top_n,
            "sparse_top_n": self.sparse_top_n,
            "final_top_k": self.final_top_k,
            "enable_reranker": self.enable_reranker,
            "reranker_model": self.reranker_model,
            "rrf_k": self.rrf_k,
        }


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}