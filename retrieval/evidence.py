from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class EvidenceSource:
    source_id: str
    title: str
    url: str
    domain: str
    provider: str
    published_at: str | None
    retrieved_at: str
    author: str | None
    fetch_status: str
    content_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvidenceSource":
        return cls(
            source_id=str(payload["source_id"]),
            title=str(payload.get("title") or ""),
            url=str(payload.get("url") or ""),
            domain=str(payload.get("domain") or ""),
            provider=str(payload.get("provider") or ""),
            published_at=payload.get("published_at"),
            retrieved_at=str(payload.get("retrieved_at") or ""),
            author=payload.get("author"),
            fetch_status=str(payload.get("fetch_status") or ""),
            content_hash=str(payload.get("content_hash") or ""),
        )


@dataclass(slots=True)
class EvidenceChunk:
    chunk_id: str
    source_id: str
    text: str
    position: int
    title: str
    url: str
    published_at: str | None
    retrieved_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvidenceChunk":
        return cls(
            chunk_id=str(payload["chunk_id"]),
            source_id=str(payload["source_id"]),
            text=str(payload.get("text") or ""),
            position=int(payload.get("position") or 0),
            title=str(payload.get("title") or ""),
            url=str(payload.get("url") or ""),
            published_at=payload.get("published_at"),
            retrieved_at=str(payload.get("retrieved_at") or ""),
        )
