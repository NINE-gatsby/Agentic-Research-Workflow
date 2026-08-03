from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping

from dotenv import load_dotenv

from context import ContextConfig
from retrieval.vector import VectorRetrievalConfig


DEFAULT_RUNTIME_PROFILE = "mock"
RUNTIME_PROFILES: dict[str, dict[str, Any]] = {
    "mock": {
        "vector_store": "none",
        "qdrant_mode": "local",
        "sparse_backend": "local_bm25",
        "retrieval_mode": "hybrid",
        "hybrid_fusion": "rrf",
        "search_provider": "mock",
        "context_compression_enabled": True,
    },
    "local-hybrid": {
        "vector_store": "qdrant",
        "qdrant_mode": "local",
        "sparse_backend": "local_bm25",
        "retrieval_mode": "hybrid",
        "hybrid_fusion": "rrf",
        "search_provider": "mock",
        "context_compression_enabled": True,
    },
    "server-native": {
        "vector_store": "qdrant",
        "qdrant_mode": "server",
        "qdrant_url": "http://127.0.0.1:6333",
        "sparse_backend": "qdrant_bm25",
        "retrieval_mode": "hybrid",
        "hybrid_fusion": "rrf",
        "search_provider": "mock",
        "context_compression_enabled": True,
    },
}
RUNTIME_PROFILE_NAMES = tuple(RUNTIME_PROFILES)


@dataclass(slots=True)
class RuntimeResolution:
    runtime_profile: str
    search_provider: str
    vector_config: VectorRetrievalConfig
    context_config: ContextConfig

    def to_safe_dict(self, *, enable_web_search: bool) -> dict[str, Any]:
        return {
            "runtime_profile": self.runtime_profile,
            "vector_store": self.vector_config.vector_store,
            "qdrant_mode": self.vector_config.qdrant_mode,
            "qdrant_url": self.vector_config.qdrant_url,
            "qdrant_collection": self.vector_config.qdrant_collection,
            "sparse_backend": self.vector_config.sparse_backend,
            "retrieval_mode": self.vector_config.retrieval_mode,
            "hybrid_fusion": self.vector_config.hybrid_fusion,
            "search_provider": self.search_provider if enable_web_search else "disabled",
            "context_compression_enabled": self.context_config.enabled,
        }


def default_runtime_profile() -> str:
    load_dotenv()
    configured = (os.getenv("RUNTIME_PROFILE") or DEFAULT_RUNTIME_PROFILE).strip().lower()
    return configured if configured in RUNTIME_PROFILES else DEFAULT_RUNTIME_PROFILE


def normalize_runtime_profile(profile: str | None) -> str:
    normalized = (profile or default_runtime_profile()).strip().lower()
    if normalized not in RUNTIME_PROFILES:
        raise ValueError(f"Unsupported runtime profile: {profile!r}")
    return normalized


def runtime_profile_defaults(profile: str | None) -> dict[str, Any]:
    return dict(RUNTIME_PROFILES[normalize_runtime_profile(profile)])


def profile_value(explicit: Any, profile_values: Mapping[str, Any], key: str) -> Any:
    return explicit if explicit is not None else profile_values.get(key)


def resolve_runtime_profile(
    *,
    runtime_profile: str | None,
    search_provider: str | None = None,
    vector_store: str | None = None,
    qdrant_mode: str | None = None,
    qdrant_url: str | None = None,
    qdrant_collection: str | None = None,
    embedding_model: str | None = None,
    retrieval_mode: str | None = None,
    sparse_backend: str | None = None,
    bm25_model: str | None = None,
    bm25_tokenizer: str | None = None,
    hybrid_fusion: str | None = None,
    dense_top_n: int | None = None,
    sparse_top_n: int | None = None,
    final_top_k: int | None = None,
    enable_reranker: bool | None = None,
    enable_context_compression: bool | None = None,
    researcher_context_budget: int | None = None,
    synthesizer_context_budget: int | None = None,
    context_candidate_top_k: int | None = None,
    max_chunks_per_source: int | None = None,
    max_sources_per_domain: int | None = None,
    near_duplicate_threshold: float | None = None,
    keep_neighbor_sentences: bool | None = None,
) -> RuntimeResolution:
    load_dotenv()
    profile_name = normalize_runtime_profile(runtime_profile)
    profile_values = runtime_profile_defaults(profile_name)
    resolved_search_provider = str(
        profile_value(search_provider, profile_values, "search_provider")
        or os.getenv("SEARCH_PROVIDER")
        or "mock"
    ).lower()
    vector_config = VectorRetrievalConfig.from_env(
        vector_store=profile_value(vector_store, profile_values, "vector_store"),
        qdrant_mode=profile_value(qdrant_mode, profile_values, "qdrant_mode"),
        qdrant_url=profile_value(qdrant_url, profile_values, "qdrant_url"),
        qdrant_collection=qdrant_collection,
        embedding_model=embedding_model,
        retrieval_mode=profile_value(retrieval_mode, profile_values, "retrieval_mode"),
        sparse_backend=profile_value(sparse_backend, profile_values, "sparse_backend"),
        bm25_model=bm25_model,
        bm25_tokenizer=bm25_tokenizer,
        hybrid_fusion=profile_value(hybrid_fusion, profile_values, "hybrid_fusion"),
        dense_top_n=dense_top_n,
        sparse_top_n=sparse_top_n,
        final_top_k=final_top_k,
        enable_reranker=enable_reranker,
    )
    context_config = ContextConfig.from_env(
        enabled=profile_value(
            enable_context_compression,
            profile_values,
            "context_compression_enabled",
        ),
        researcher_context_budget=researcher_context_budget,
        synthesizer_context_budget=synthesizer_context_budget,
        candidate_top_k=context_candidate_top_k,
        max_chunks_per_source=max_chunks_per_source,
        max_sources_per_domain=max_sources_per_domain,
        near_duplicate_threshold=near_duplicate_threshold,
        keep_neighbor_sentences=keep_neighbor_sentences,
        model_name=embedding_model,
    )
    return RuntimeResolution(
        runtime_profile=profile_name,
        search_provider=resolved_search_provider,
        vector_config=vector_config,
        context_config=context_config,
    )


def tavily_key_configured() -> bool:
    load_dotenv()
    return bool(os.getenv("TAVILY_API_KEY"))

def check_qdrant_health(qdrant_url: str | None, timeout: float = 2.0) -> dict[str, Any]:
    base_url = (qdrant_url or "").strip().rstrip("/")
    health_url = f"{base_url}/healthz" if base_url else ""
    if not health_url:
        return {
            "healthy": False,
            "url": "",
            "status_code": None,
            "elapsed_seconds": 0.0,
            "error_type": "missing_url",
        }
    started = time.perf_counter()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(health_url, headers={"User-Agent": "AgenticResearchWorkflow/0.1"})
    try:
        with opener.open(request, timeout=max(0.1, timeout)) as response:
            status = int(response.status)
        return {
            "healthy": status == 200,
            "url": health_url,
            "status_code": status,
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "error_type": None if status == 200 else "healthcheck_failed",
        }
    except urllib.error.HTTPError as exc:
        return {
            "healthy": False,
            "url": health_url,
            "status_code": int(exc.code),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "error_type": "proxy_502" if exc.code == 502 else "healthcheck_failed",
        }
    except urllib.error.URLError as exc:
        reason = str(getattr(exc, "reason", "")).lower()
        return {
            "healthy": False,
            "url": health_url,
            "status_code": None,
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "error_type": "connection_refused" if "refused" in reason else "container_not_running",
        }
    except (OSError, ValueError):
        return {
            "healthy": False,
            "url": health_url,
            "status_code": None,
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "error_type": "healthcheck_failed",
        }
