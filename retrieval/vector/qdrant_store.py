from __future__ import annotations

import hashlib
import logging
import threading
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
        self._revision = 0
        self._ensure_collection()

    @staticmethod
    def _create_client(config: VectorRetrievalConfig) -> QdrantClient:
        if config.qdrant_mode == "local":
            Path(config.qdrant_path).mkdir(parents=True, exist_ok=True)
            return QdrantClient(path=config.qdrant_path)
        if not config.qdrant_url:
            raise ValueError("QDRANT_URL is required when QDRANT_MODE=server.")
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
        payload_updates: list[tuple[str, dict[str, Any]]] = []
        new_items: list[tuple[str, str, str, dict[str, Any]]] = []
        seen_hashes: set[str] = set()
        sources = sources or {}
        run_task_key = _run_task_key(run_id, task_id)

        with self._lock:
            for chunk in chunks:
                content_hash = _hash_text(chunk.text)
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)
                point_id = _point_id(content_hash)
                chunk_payload = self._payload_for_chunk(
                    chunk,
                    run_id=run_id,
                    task_id=task_id,
                    source=sources.get(chunk.source_id),
                    memory_type=memory_type,
                    source_type=source_type,
                    content_hash=content_hash,
                )
                existing = self._get_existing_payload(point_id)
                if existing is None:
                    new_items.append((point_id, chunk.text, content_hash, chunk_payload))
                else:
                    merged = _merge_payload(existing, chunk_payload, run_task_key)
                    if merged != existing:
                        payload_updates.append((point_id, merged))

            vectors_by_hash = self._embed_texts([(content_hash, text) for _, text, content_hash, _ in new_items])
            for point_id, text, content_hash, payload in new_items:
                vector: dict[str, Any] = {DENSE_VECTOR_NAME: vectors_by_hash[content_hash]}
                if self.uses_native_sparse:
                    vector[SPARSE_VECTOR_NAME] = self._bm25_document(text)
                points.append(models.PointStruct(id=point_id, vector=vector, payload=payload))

            if points:
                self.client.upsert(self.collection_name, points=points, wait=True)
            for point_id, payload in payload_updates:
                self.client.set_payload(
                    collection_name=self.collection_name,
                    payload=payload,
                    points=[point_id],
                    wait=True,
                )
            if points or payload_updates:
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
        for point in response.points:
            payload = dict(point.payload or {})
            hit = _hit_from_payload(str(point.id), payload, search_filter)
            hit.dense_score = float(point.score)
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
            hit = _hit_from_payload(str(point.id), payload, search_filter)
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
            hit = _hit_from_payload(str(point.id), payload, search_filter)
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
                    hits.append(_hit_from_payload(str(record.id), payload, search_filter))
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
            delete_ids: list[str] = []
            payload_updates: list[tuple[str, dict[str, Any]]] = []
            for record in records:
                payload = dict(record.payload or {})
                updated = _remove_run_from_payload(payload, run_id)
                if updated is None:
                    delete_ids.append(str(record.id))
                else:
                    payload_updates.append((str(record.id), updated))
            if delete_ids:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=delete_ids),
                    wait=True,
                )
            for point_id, payload in payload_updates:
                self.client.set_payload(
                    collection_name=self.collection_name,
                    payload=payload,
                    points=[point_id],
                    wait=True,
                )
            if delete_ids or payload_updates:
                self._revision += 1

    @property
    def uses_native_sparse(self) -> bool:
        return self.config.sparse_backend == "qdrant_bm25"

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close:
            with self._lock:
                close()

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
    ) -> dict[str, Any]:
        url = chunk.url
        domain = source.domain if source else domain_from_url(url)
        run_task_key = _run_task_key(run_id, task_id)
        run_meta = {
            "source_id": chunk.source_id,
            "chunk_id": chunk.chunk_id,
            "source_url": url,
            "source_title": chunk.title,
            "published_at": chunk.published_at,
            "retrieved_at": chunk.retrieved_at,
            "position": chunk.position,
            "domain": domain,
        }
        return {
            "run_id": [run_id],
            "task_id": [task_id],
            "run_task_key": [run_task_key],
            "run_task_payloads": {run_task_key: run_meta},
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
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchAny(any=list(value)))
            )
        else:
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=value))
            )
    if not conditions:
        return None
    return models.Filter(must=conditions)


def _hit_from_payload(point_id: str, payload: dict[str, Any], filters: dict[str, Any] | None = None) -> RetrievalHit:
    meta = _metadata_for_filters(payload, filters)
    chunk = EvidenceChunk(
        chunk_id=str(meta.get("chunk_id") or payload.get("chunk_id") or point_id),
        source_id=str(meta.get("source_id") or payload.get("source_id") or ""),
        text=str(payload.get("text") or ""),
        position=int(meta.get("position") or payload.get("position") or 0),
        title=str(meta.get("source_title") or payload.get("source_title") or ""),
        url=str(meta.get("source_url") or payload.get("source_url") or ""),
        published_at=meta.get("published_at", payload.get("published_at")),
        retrieved_at=str(meta.get("retrieved_at") or payload.get("retrieved_at") or ""),
    )
    hit_payload = dict(payload)
    hit_payload.update({key: value for key, value in meta.items() if value is not None})
    return RetrievalHit(chunk=chunk, payload=hit_payload, point_id=point_id)


def _metadata_for_filters(payload: dict[str, Any], filters: dict[str, Any] | None) -> dict[str, Any]:
    run_task_payloads = payload.get("run_task_payloads")
    if not isinstance(run_task_payloads, dict):
        return {}
    key = None
    if filters:
        requested = filters.get("run_task_key")
        if isinstance(requested, str):
            key = requested
    if key and isinstance(run_task_payloads.get(key), dict):
        return dict(run_task_payloads[key])
    for value in run_task_payloads.values():
        if isinstance(value, dict):
            return dict(value)
    return {}


def _merge_payload(existing: dict[str, Any], incoming: dict[str, Any], run_task_key: str) -> dict[str, Any]:
    merged = dict(existing)
    merged["run_id"] = _unique_list([*_as_list(existing.get("run_id")), *_as_list(incoming.get("run_id"))])
    merged["task_id"] = _unique_list([*_as_list(existing.get("task_id")), *_as_list(incoming.get("task_id"))])
    merged["run_task_key"] = _unique_list(
        [*_as_list(existing.get("run_task_key")), *_as_list(incoming.get("run_task_key"))]
    )
    payloads = dict(existing.get("run_task_payloads") or {})
    payloads.update(incoming.get("run_task_payloads") or {})
    merged["run_task_payloads"] = payloads
    if run_task_key in payloads:
        meta = payloads[run_task_key]
        merged.update({key: value for key, value in meta.items() if value is not None})
    return merged


def _remove_run_from_payload(payload: dict[str, Any], run_id: str) -> dict[str, Any] | None:
    payloads = dict(payload.get("run_task_payloads") or {})
    for key in list(payloads):
        if key.startswith(f"{run_id}::"):
            payloads.pop(key, None)
    if not payloads:
        return None
    remaining_keys = sorted(payloads)
    updated = dict(payload)
    updated["run_task_payloads"] = payloads
    updated["run_task_key"] = remaining_keys
    updated["run_id"] = _unique_list(key.split("::", 1)[0] for key in remaining_keys)
    updated["task_id"] = _unique_list(key.split("::", 1)[1] for key in remaining_keys if "::" in key)
    first_meta = payloads[remaining_keys[0]]
    if isinstance(first_meta, dict):
        updated.update({key: value for key, value in first_meta.items() if value is not None})
    return updated


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    return [value]


def _unique_list(values: Any) -> list[Any]:
    unique: list[Any] = []
    for value in values:
        if value is None or value in unique:
            continue
        unique.append(value)
    return unique


def _run_task_key(run_id: str, task_id: str) -> str:
    return f"{run_id}::{task_id}"


def _detect_language(text: str) -> str:
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return "zh"
    return "en"


def _hash_text(text: str) -> str:
    cleaned = " ".join((text or "").split())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _point_id(content_hash: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, content_hash))