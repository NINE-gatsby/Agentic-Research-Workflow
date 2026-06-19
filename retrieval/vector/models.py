from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from retrieval.evidence import EvidenceChunk


@dataclass(slots=True)
class UpsertResult:
    total: int
    upserted: int
    skipped_duplicates: int
    collection: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "upserted": self.upserted,
            "skipped_duplicates": self.skipped_duplicates,
            "collection": self.collection,
        }


@dataclass(slots=True)
class RetrievalHit:
    chunk: EvidenceChunk
    payload: dict[str, Any]
    point_id: str
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    final_rank: int | None = None
    stages: list[str] = field(default_factory=list)

    def copy(self) -> "RetrievalHit":
        return RetrievalHit(
            chunk=self.chunk,
            payload=dict(self.payload),
            point_id=self.point_id,
            dense_score=self.dense_score,
            sparse_score=self.sparse_score,
            rrf_score=self.rrf_score,
            rerank_score=self.rerank_score,
            dense_rank=self.dense_rank,
            sparse_rank=self.sparse_rank,
            final_rank=self.final_rank,
            stages=list(self.stages),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "chunk_id": self.chunk.chunk_id,
            "source_id": self.chunk.source_id,
            "title": self.chunk.title,
            "url": self.chunk.url,
            "text": self.chunk.text,
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "rrf_score": self.rrf_score,
            "rerank_score": self.rerank_score,
            "dense_rank": self.dense_rank,
            "sparse_rank": self.sparse_rank,
            "bm25_rank": self.sparse_rank,
            "final_rank": self.final_rank,
            "payload": self.payload,
            "stages": self.stages,
        }


