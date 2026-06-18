from __future__ import annotations

import hashlib
import logging
from typing import Iterable

from .evidence import EvidenceChunk, EvidenceSource
from .search.base import SearchResult
from .source_policy import domain_from_url, normalize_url
from .web_fetcher import FetchResult


logger = logging.getLogger(__name__)


class EvidenceStore:
    def __init__(self) -> None:
        self._sources_by_id: dict[str, EvidenceSource] = {}
        self._source_id_by_url: dict[str, str] = {}
        self._chunks_by_id: dict[str, EvidenceChunk] = {}
        self._next_source_index = 1

    def add_source(
        self,
        search_result: SearchResult,
        fetch_result: FetchResult,
        content_text: str = "",
        title: str | None = None,
    ) -> EvidenceSource:
        url = normalize_url(fetch_result.final_url or search_result.url)
        existing_id = self._source_id_by_url.get(url)
        content_hash = self._hash_content(content_text)
        if existing_id:
            source = self._sources_by_id[existing_id]
            if source.fetch_status != "success" and fetch_result.fetch_status == "success":
                source.fetch_status = "success"
                source.content_hash = content_hash
            return source

        source_id = f"S{self._next_source_index}"
        self._next_source_index += 1
        source = EvidenceSource(
            source_id=source_id,
            title=title or search_result.title or url,
            url=url,
            domain=domain_from_url(url),
            provider=search_result.provider,
            published_at=search_result.published_at,
            retrieved_at=fetch_result.retrieved_at or search_result.retrieved_at,
            author=None,
            fetch_status=fetch_result.fetch_status,
            content_hash=content_hash,
        )
        self._source_id_by_url[url] = source_id
        self._sources_by_id[source_id] = source
        return source

    def add_chunks(self, source: EvidenceSource, chunks: Iterable[str]) -> list[EvidenceChunk]:
        added: list[EvidenceChunk] = []
        existing_positions = [
            chunk.position for chunk in self._chunks_by_id.values() if chunk.source_id == source.source_id
        ]
        next_position = (max(existing_positions) + 1) if existing_positions else 1
        for text in chunks:
            cleaned = " ".join(str(text).split())
            if not cleaned:
                continue
            chunk_id = f"{source.source_id}-C{next_position}"
            chunk = EvidenceChunk(
                chunk_id=chunk_id,
                source_id=source.source_id,
                text=cleaned,
                position=next_position,
                title=source.title,
                url=source.url,
                published_at=source.published_at,
                retrieved_at=source.retrieved_at,
            )
            self._chunks_by_id[chunk_id] = chunk
            added.append(chunk)
            next_position += 1
        return added

    def sources(self) -> list[EvidenceSource]:
        return sorted(self._sources_by_id.values(), key=lambda source: self._sort_key(source.source_id))

    def chunks(self) -> list[EvidenceChunk]:
        return sorted(
            self._chunks_by_id.values(),
            key=lambda chunk: (self._sort_key(chunk.source_id), chunk.position),
        )

    def used_sources(self, source_ids: Iterable[str]) -> list[EvidenceSource]:
        unique = []
        seen: set[str] = set()
        for source_id in source_ids:
            if source_id in seen:
                continue
            source = self._sources_by_id.get(source_id)
            if source:
                unique.append(source)
                seen.add(source_id)
        return unique

    def source_dicts(self) -> list[dict[str, object]]:
        return [source.to_dict() for source in self.sources()]

    @staticmethod
    def _hash_content(text: str) -> str:
        if not text:
            return ""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _sort_key(source_id: str) -> int:
        try:
            return int(source_id.lstrip("S"))
        except ValueError:
            logger.debug("Unexpected source id format: %s", source_id)
            return 10_000
