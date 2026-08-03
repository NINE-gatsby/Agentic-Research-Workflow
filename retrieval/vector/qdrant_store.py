from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from qdrant_client import QdrantClient, models

from retrieval.evidence import EvidenceChunk, EvidenceSource
from retrieval.source_policy import domain_from_url

from .config import VectorRetrievalConfig
from .embeddings import Embedder
from .models import RetrievalHit, UpsertResult


logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
COLLECTION_SCHEMA_VERSION = 2
LOCAL_QDRANT_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


class VectorStore(Protocol):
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

    def search(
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

    def scroll(self, *, filters: dict[str, Any] | None = None, limit: int = 256) -> list[RetrievalHit]:
        ...

    def delete_by_run_id(self, run_id: str) -> None:
        ...

    def collection_exists(self) -> bool:
        ...

    def close(self) -> None:
        ...


class QdrantVectorStore:
    def __init__(
        self,
        config: VectorRetrievalConfig,
        embedder: Embedder,
        client: QdrantClient | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.collection_name = config.qdrant_collection
        self._dimension = embedder.dimension
        self.client = client or self._create_client(config)
        self._embedding_cache: dict[str, list[float]] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._revision = 0
        self._ensure_collection()

    @staticmethod
    def _create_client(config: VectorRetrievalConfig) -> QdrantClient:
        if config.qdrant_mode == "local":
            Path(config.qdrant_path).mkdir(parents=True, exist_ok=True)
            return QdrantClient(path=config.qdrant_path)
        if not config.qdrant_url:
            raise ValueError("QDRANT_URL is required when QDRANT_MODE=server.")
        _ensure_qdrant_no_proxy(config.qdrant_url)
        _qdrant_preflight(config.qdrant_url)
        return QdrantClient(
            url=config.qdrant_url,
            api_key=config.qdrant_api_key or None,
            grpc_port=config.qdrant_grpc_port,
            cloud_inference=config.sparse_backend == "qdrant_bm25",
            timeout=30,
        )

    def _ensure_collection(self) -> None:
        with self._lock:
            if not self.collection_exists():
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        DENSE_VECTOR_NAME: models.VectorParams(
                            size=self._dimension,
                            distance=models.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
                    },
                    metadata={"schema_version": COLLECTION_SCHEMA_VERSION},
                )
                return
            info = self.client.get_collection(self.collection_name)
            self._validate_collection_schema(info)

    def _validate_collection_schema(self, info: Any) -> None:
        metadata = getattr(getattr(info, "config", None), "metadata", None) or {}
        schema_version = metadata.get("schema_version")
        vectors = getattr(info.config.params, "vectors", None)
        sparse_vectors = getattr(info.config.params, "sparse_vectors", None) or {}
        dense = vectors.get(DENSE_VECTOR_NAME) if isinstance(vectors, dict) else None
        sparse = sparse_vectors.get(SPARSE_VECTOR_NAME) if isinstance(sparse_vectors, dict) else None
        sparse_modifier = getattr(sparse, "modifier", None) if sparse is not None else None

        compatible = (
            schema_version == COLLECTION_SCHEMA_VERSION
            and dense is not None
            and sparse is not None
            and int(getattr(dense, "size", -1)) == self._dimension
            and str(getattr(dense, "distance", "")) in {"Cosine", "Distance.COSINE"}
            and sparse_modifier == models.Modifier.IDF
        )
        if compatible:
            return
        raise ValueError(
            f"Qdrant collection {self.collection_name!r} has incompatible schema. "
            f"Expected schema_version={COLLECTION_SCHEMA_VERSION}, named dense vector "
            f"{DENSE_VECTOR_NAME!r}, sparse vector {SPARSE_VECTOR_NAME!r} with Modifier.IDF, "
            f"and dense dimension {self._dimension}. Use a new QDRANT_COLLECTION or run an explicit migration."
        )

    @property
    def revision(self) -> int:
        return self._revision

    def collection_exists(self) -> bool:
        with self._lock:
            return bool(self.client.collection_exists(self.collection_name))

    def collection_info(self) -> dict[str, Any]:
        with self._lock:
            if not self.collection_exists():
                return {
                    "collection": self.collection_name,
                    "exists": False,
                    "points_count": 0,
                    "revision": self._revision,
                }
            info = self.client.get_collection(self.collection_name)
            vectors = getattr(info.config.params, "vectors", None)
            sparse_vectors = getattr(info.config.params, "sparse_vectors", None) or {}
            dense = vectors.get(DENSE_VECTOR_NAME) if isinstance(vectors, dict) else vectors
            sparse = sparse_vectors.get(SPARSE_VECTOR_NAME) if isinstance(sparse_vectors, dict) else None
            count = self.client.count(self.collection_name, exact=True).count
            metadata = getattr(info.config, "metadata", None) or {}
            return {
                "collection": self.collection_name,
                "exists": True,
                "points_count": int(count),
                "schema_version": metadata.get("schema_version"),
                "dense_vector_name": DENSE_VECTOR_NAME,
                "dense_vector_size": getattr(dense, "size", None),
                "embedding_model": self.embedder.model_name,
                "embedding_loader": self.embedder.__class__.__name__,
                "distance": str(getattr(dense, "distance", "")),
                "sparse_vector_name": SPARSE_VECTOR_NAME,
                "sparse_modifier": str(getattr(sparse, "modifier", "")) if sparse is not None else None,
                "qdrant_mode": self.config.qdrant_mode,
                "path": self.config.qdrant_path if self.config.qdrant_mode == "local" else None,
                "url_configured": bool(self.config.qdrant_url),
                "sparse_backend": self.config.sparse_backend,
                "bm25_model": self.config.bm25_model,
                "bm25_tokenizer": self.config.bm25_tokenizer,
                "fusion_backend": self._fusion_backend(),
                "fallback_used": self.config.sparse_backend == "local_bm25",
                "revision": self._revision,
            }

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
        points: list[models.PointStruct] = []
        new_items: list[tuple[str, str, str, dict[str, Any]]] = []
        seen_point_ids: set[str] = set()
        sources = sources or {}

        with self._lock:
            for chunk in chunks:
                content_hash = _hash_text(chunk.text)
                point_id = _point_id(content_hash, run_id, task_id)
                if point_id in seen_point_ids:
                    continue
                seen_point_ids.add(point_id)
                chunk_payload = self._payload_for_chunk(
                    chunk,
                    run_id=run_id,
                    task_id=task_id,
                    source=sources.get(chunk.source_id),
                    memory_type=memory_type,
                    source_type=source_type,
                    content_hash=content_hash,
                    point_id=point_id,
                )
                _validate_payload_schema(chunk_payload, point_id=point_id, collection=self.collection_name)
                existing = self._get_existing_payload(point_id)
                if existing is None:
                    new_items.append((point_id, chunk.text, content_hash, chunk_payload))

            vectors_by_hash = self._embed_texts([(content_hash, text) for _, text, content_hash, _ in new_items])
            for point_id, text, content_hash, payload in new_items:
                vector: dict[str, Any] = {DENSE_VECTOR_NAME: vectors_by_hash[content_hash]}
                if self.uses_native_sparse:
                    vector[SPARSE_VECTOR_NAME] = self._bm25_document(text)
                points.append(models.PointStruct(id=point_id, vector=vector, payload=payload))

            if points:
                self.client.upsert(self.collection_name, points=points, wait=True)
                self._revision += 1

        return UpsertResult(
            total=len(chunks),
            upserted=len(points),
            skipped_duplicates=max(0, len(chunks) - len(points)),
            collection=self.collection_name,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        query_vector = self.embedder.embed_query(query)
        search_filter = _normalize_filters(filters)
        with self._lock:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                query_filter=_build_filter(search_filter),
                limit=max(1, top_k),
                with_payload=True,
            )
        hits: list[RetrievalHit] = []
        for rank, point in enumerate(response.points, start=1):
            payload = dict(point.payload or {})
            hit = _hit_from_payload(str(point.id), payload, search_filter, collection=self.collection_name)
            hit.dense_score = float(point.score)
            hit.dense_rank = rank
            hits.append(hit)
        return hits

    def sparse_search(
        self,
        query: str,
        *,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        if not self.uses_native_sparse:
            raise RuntimeError("Qdrant native sparse search requires SPARSE_BACKEND=qdrant_bm25.")
        search_filter = _normalize_filters(filters)
        with self._lock:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=self._bm25_document(query),
                using=SPARSE_VECTOR_NAME,
                query_filter=_build_filter(search_filter),
                limit=max(1, top_k),
                with_payload=True,
            )
        hits: list[RetrievalHit] = []
        for rank, point in enumerate(response.points, start=1):
            payload = dict(point.payload or {})
            hit = _hit_from_payload(str(point.id), payload, search_filter, collection=self.collection_name)
            hit.sparse_score = float(point.score)
            hit.sparse_rank = rank
            hit.stages.append("sparse:qdrant_bm25")
            hits.append(hit)
        return hits

    def hybrid_search(
        self,
        query: str,
        *,
        dense_top_n: int,
        sparse_top_n: int,
        final_top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        if not self.uses_native_sparse:
            raise RuntimeError("Qdrant native hybrid search requires SPARSE_BACKEND=qdrant_bm25.")
        if self.config.hybrid_fusion != "rrf":
            raise RuntimeError("Only HYBRID_FUSION=rrf is supported.")
        search_filter = _normalize_filters(filters)
        qdrant_filter = _build_filter(search_filter)
        prefetch = [
            models.Prefetch(
                query=self.embedder.embed_query(query),
                using=DENSE_VECTOR_NAME,
                filter=qdrant_filter,
                limit=max(1, dense_top_n),
            ),
            models.Prefetch(
                query=self._bm25_document(query),
                using=SPARSE_VECTOR_NAME,
                filter=qdrant_filter,
                limit=max(1, sparse_top_n),
            ),
        ]
        with self._lock:
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=qdrant_filter,
                limit=max(1, final_top_k),
                with_payload=True,
            )
        hits: list[RetrievalHit] = []
        for rank, point in enumerate(response.points, start=1):
            payload = dict(point.payload or {})
            hit = _hit_from_payload(str(point.id), payload, search_filter, collection=self.collection_name)
            hit.rrf_score = float(point.score)
            hit.final_rank = rank
            hit.stages.append("qdrant:fusion_rrf")
            hits.append(hit)
        return hits

    def scroll(self, *, filters: dict[str, Any] | None = None, limit: int = 256) -> list[RetrievalHit]:
        hits: list[RetrievalHit] = []
        offset: int | str | uuid.UUID | None = None
        search_filter = _normalize_filters(filters)
        with self._lock:
            while True:
                records, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=_build_filter(search_filter),
                    limit=max(1, limit),
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    payload = dict(record.payload or {})
                    hits.append(_hit_from_payload(str(record.id), payload, search_filter, collection=self.collection_name))
                if offset is None:
                    break
        return hits

    def delete_by_run_id(self, run_id: str) -> None:
        with self._lock:
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=_build_filter({"run_id": run_id}),
                limit=10_000,
                with_payload=True,
                with_vectors=False,
            )
            delete_ids = [str(record.id) for record in records]
            if delete_ids:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=delete_ids),
                    wait=True,
                )
                self._revision += 1

    @property
    def uses_native_sparse(self) -> bool:
        return self.config.sparse_backend == "qdrant_bm25"

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            close = getattr(self.client, "close", None)
            if close:
                close()
            self._closed = True

    def _get_existing_payload(self, point_id: str) -> dict[str, Any] | None:
        records = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[point_id],
            with_payload=True,
            with_vectors=False,
        )
        if not records:
            return None
        return dict(records[0].payload or {})

    def _embed_texts(self, items: list[tuple[str, str]]) -> dict[str, list[float]]:
        result: dict[str, list[float]] = {}
        missing: list[tuple[str, str]] = []
        for content_hash, text in items:
            cached = self._embedding_cache.get(content_hash)
            if cached is None:
                missing.append((content_hash, text))
            else:
                result[content_hash] = cached
        if missing:
            vectors = self.embedder.embed_documents([text for _, text in missing])
            for (content_hash, _), vector in zip(missing, vectors):
                self._embedding_cache[content_hash] = vector
                result[content_hash] = vector
        return result

    def _bm25_document(self, text: str) -> models.Document:
        return models.Document(
            text=text,
            model=self.config.bm25_model,
            options={"tokenizer": self.config.bm25_tokenizer},
        )

    def _fusion_backend(self) -> str:
        if self.config.sparse_backend == "qdrant_bm25":
            return f"qdrant_fusion_query_{self.config.hybrid_fusion}"
        return "python_rrf"

    @staticmethod
    def _payload_for_chunk(
        chunk: EvidenceChunk,
        *,
        run_id: str,
        task_id: str,
        source: EvidenceSource | None,
        memory_type: str,
        source_type: str,
        content_hash: str,
        point_id: str,
    ) -> dict[str, Any]:
        if not run_id or not task_id:
            raise ValueError("run_id and task_id are required for task-isolated evidence points.")
        if not chunk.source_id or not chunk.chunk_id or not chunk.text.strip():
            raise ValueError("EvidenceChunk must have non-empty source_id, chunk_id, and text.")
        url = chunk.url
        domain = source.domain if source else domain_from_url(url)
        run_task_key = _run_task_key(run_id, task_id)
        return {
            "point_id": point_id,
            "run_id": run_id,
            "task_id": task_id,
            "run_task_key": run_task_key,
            "run_task_keys": [run_task_key],
            "source_id": chunk.source_id,
            "chunk_id": chunk.chunk_id,
            "memory_type": memory_type,
            "source_type": source_type,
            "source_url": url,
            "source_title": chunk.title,
            "domain": domain,
            "published_at": chunk.published_at,
            "retrieved_at": chunk.retrieved_at,
            "language": _detect_language(chunk.text),
            "content_hash": content_hash,
            "confidence": 0.82 if (source is None or source.fetch_status == "success") else 0.55,
            "verification_status": "unverified",
            "text": chunk.text,
            "position": chunk.position,
            "provider": source.provider if source else "",
        }


def _normalize_filters(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return filters
    normalized = dict(filters)
    run_id = normalized.get("run_id")
    task_id = normalized.get("task_id")
    if isinstance(run_id, str) and isinstance(task_id, str):
        normalized.setdefault("run_task_key", _run_task_key(run_id, task_id))
    return normalized


def _build_filter(filters: dict[str, Any] | None) -> models.Filter | None:
    if not filters:
        return None
    conditions: list[models.FieldCondition] = []
    for key, value in filters.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            conditions.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(value))))
        else:
            conditions.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    if not conditions:
        return None
    return models.Filter(must=conditions)


def _hit_from_payload(
    point_id: str,
    payload: dict[str, Any],
    filters: dict[str, Any] | None = None,
    *,
    collection: str = "",
) -> RetrievalHit:
    _validate_payload_schema(payload, point_id=point_id, collection=collection, filters=filters)
    chunk = EvidenceChunk(
        chunk_id=str(payload["chunk_id"]),
        source_id=str(payload["source_id"]),
        text=str(payload["text"]),
        position=int(payload.get("position") or 0),
        title=str(payload["source_title"]),
        url=str(payload["source_url"]),
        published_at=payload.get("published_at"),
        retrieved_at=str(payload["retrieved_at"]),
    )
    return RetrievalHit(chunk=chunk, payload=dict(payload), point_id=point_id)


def _validate_payload_schema(
    payload: dict[str, Any],
    *,
    point_id: str,
    collection: str,
    filters: dict[str, Any] | None = None,
) -> None:
    required = [
        "source_id",
        "chunk_id",
        "source_url",
        "source_title",
        "content_hash",
        "memory_type",
        "run_id",
        "task_id",
        "run_task_key",
        "text",
        "retrieved_at",
    ]
    missing = [field for field in required if not payload.get(field)]
    expected_run_id = filters.get("run_id") if filters else None
    expected_task_id = filters.get("task_id") if filters else None
    expected_run_task_key = filters.get("run_task_key") if filters else None
    if expected_run_id and payload.get("run_id") != expected_run_id:
        missing.append(f"run_id_mismatch:{payload.get('run_id')}!={expected_run_id}")
    if expected_task_id and payload.get("task_id") != expected_task_id:
        missing.append(f"task_id_mismatch:{payload.get('task_id')}!={expected_task_id}")
    if expected_run_task_key and payload.get("run_task_key") != expected_run_task_key:
        missing.append(f"run_task_key_mismatch:{payload.get('run_task_key')}!={expected_run_task_key}")
    if missing:
        raise ValueError(
            "Invalid Qdrant payload "
            f"missing_fields={missing} point_id={point_id!r} collection={collection!r} "
            f"payload_keys={sorted(payload.keys())} task_id={payload.get('task_id')!r} "
            f"run_id={payload.get('run_id')!r}"
        )


def _ensure_qdrant_no_proxy(qdrant_url: str) -> None:
    if not _is_local_qdrant_url(qdrant_url):
        return
    for env_name in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(env_name, "")
        values = [item.strip() for item in current.split(",") if item.strip()]
        lowered = {item.lower() for item in values}
        for host in sorted(LOCAL_QDRANT_HOSTS):
            if host.lower() not in lowered:
                values.append(host)
        os.environ[env_name] = ",".join(values)


def _qdrant_preflight(qdrant_url: str) -> dict[str, Any]:
    url = qdrant_url.rstrip("/") + "/healthz"
    started = time.perf_counter()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, headers={"User-Agent": "AgenticResearchWorkflow/0.1"})
    try:
        with opener.open(request, timeout=5) as response:
            status = int(response.status)
            elapsed = round(time.perf_counter() - started, 4)
            if status != 200:
                raise RuntimeError(
                    f"Qdrant healthcheck_failed url={url!r} status={status} elapsed_seconds={elapsed}"
                )
            logger.info("Qdrant preflight ok url=%s status=%s elapsed_seconds=%.4f", url, status, elapsed)
            return {"status": status, "elapsed_seconds": elapsed, "error_type": None}
    except urllib.error.HTTPError as exc:
        elapsed = round(time.perf_counter() - started, 4)
        error_type = "proxy_502" if exc.code == 502 else "healthcheck_failed"
        raise RuntimeError(
            f"Qdrant {error_type} url={url!r} status={exc.code} elapsed_seconds={elapsed} exception_repr={exc!r}"
        ) from exc
    except urllib.error.URLError as exc:
        elapsed = round(time.perf_counter() - started, 4)
        reason = getattr(exc, "reason", None)
        reason_text = repr(reason)
        if "ConnectionRefused" in reason_text or "refused" in reason_text.lower():
            error_type = "connection_refused"
        else:
            error_type = "container_not_running"
        raise RuntimeError(
            f"Qdrant {error_type} url={url!r} elapsed_seconds={elapsed} exception_repr={exc!r}"
        ) from exc


def _is_local_qdrant_url(qdrant_url: str) -> bool:
    lowered = qdrant_url.lower()
    return any(host in lowered for host in LOCAL_QDRANT_HOSTS)


def _run_task_key(run_id: str, task_id: str) -> str:
    return f"{run_id}::{task_id}"


def _detect_language(text: str) -> str:
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return "zh"
    return "en"


def _hash_text(text: str) -> str:
    cleaned = " ".join((text or "").split())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _point_id(content_hash: str, run_id: str, task_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{run_id}::{task_id}::{content_hash}"))
