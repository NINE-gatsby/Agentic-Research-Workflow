from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from retrieval.evidence import EvidenceChunk

from .models import DiscardRecord
from .sentence_selector import protected_markers


TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "fbclid",
    "gclid",
    "yclid",
    "mc_cid",
    "mc_eid",
}


@dataclass(slots=True)
class EvidenceCandidate:
    chunk: EvidenceChunk
    payload: dict[str, Any]
    source_id: str
    chunk_id: str
    text: str
    title: str
    url: str
    domain: str
    content_hash: str
    content_origin: str
    fetch_status: str
    run_id: str | None
    task_id: str | None
    final_rank: int | None
    dense_rank: int | None
    bm25_rank: int | None
    rrf_score: float | None
    rerank_score: float | None
    retrieval_score: float | None
    published_at: str | None
    retrieved_at: str
    position: int
    normalized_url: str = ""
    normalized_text: str = ""
    chunk_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.normalized_url:
            self.normalized_url = normalize_url_for_context(self.url)
        if not self.normalized_text:
            self.normalized_text = normalize_text(self.text)
        if not self.chunk_ids:
            self.chunk_ids = [self.chunk_id]
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.normalized_text.encode("utf-8")).hexdigest()


class EvidenceDeduplicator:
    def __init__(self, near_duplicate_threshold: float = 0.92) -> None:
        self.near_duplicate_threshold = near_duplicate_threshold

    def deduplicate(
        self,
        candidates: list[EvidenceCandidate],
    ) -> tuple[list[EvidenceCandidate], list[DiscardRecord], dict[str, int]]:
        kept, url_discards = self._dedupe_same_url_chunk(candidates)
        kept, hash_discards = self._dedupe_by_key(kept, "content_hash", "duplicate_hash")
        kept, text_discards = self._dedupe_by_key(kept, "normalized_text", "duplicate_hash")
        kept, near_discards = self._dedupe_near(kept)
        discards = [*url_discards, *hash_discards, *text_discards, *near_discards]
        stats = {
            "duplicate_url": len(url_discards),
            "duplicate_hash": len(hash_discards) + len(text_discards),
            "near_duplicate": len(near_discards),
        }
        return kept, discards, stats

    @staticmethod
    def _dedupe_same_url_chunk(
        candidates: list[EvidenceCandidate],
    ) -> tuple[list[EvidenceCandidate], list[DiscardRecord]]:
        """A URL identifies a source page, not a unique chunk."""
        best_by_key: dict[tuple[str, str], EvidenceCandidate] = {}
        kept_without_key: list[EvidenceCandidate] = []
        discards: list[DiscardRecord] = []
        for candidate in sorted(candidates, key=_candidate_sort_key):
            if not candidate.normalized_url or not candidate.chunk_id:
                kept_without_key.append(candidate)
                continue
            key = (candidate.normalized_url, candidate.chunk_id)
            current = best_by_key.get(key)
            if current is None:
                best_by_key[key] = candidate
                continue
            winner, loser = _choose_better(current, candidate)
            best_by_key[key] = winner
            discards.append(
                DiscardRecord(
                    source_id=loser.source_id,
                    chunk_id=loser.chunk_id,
                    reason="duplicate_url",
                    detail=f"Duplicate URL and chunk_id retained {winner.chunk_id}.",
                    original_rank=loser.final_rank,
                )
            )
        kept = [*best_by_key.values(), *kept_without_key]
        return sorted(_unique_candidates(kept), key=_candidate_sort_key), discards

    @staticmethod
    def _dedupe_by_key(
        candidates: list[EvidenceCandidate],
        attr: str,
        reason: str,
    ) -> tuple[list[EvidenceCandidate], list[DiscardRecord]]:
        best_by_key: dict[str, EvidenceCandidate] = {}
        discards: list[DiscardRecord] = []
        for candidate in sorted(candidates, key=_candidate_sort_key):
            key = str(getattr(candidate, attr) or "")
            if not key:
                continue
            current = best_by_key.get(key)
            if current is None:
                best_by_key[key] = candidate
                continue
            winner, loser = _choose_better(current, candidate)
            best_by_key[key] = winner
            discards.append(
                DiscardRecord(
                    source_id=loser.source_id,
                    chunk_id=loser.chunk_id,
                    reason=reason,
                    detail=f"Duplicate {attr} retained {winner.chunk_id}.",
                    original_rank=loser.final_rank,
                )
            )
        kept_ids = {id(candidate) for candidate in best_by_key.values()}
        empty_key_candidates = [candidate for candidate in candidates if not str(getattr(candidate, attr) or "")]
        kept = [candidate for candidate in candidates if id(candidate) in kept_ids]
        kept.extend(empty_key_candidates)
        return sorted(_unique_candidates(kept), key=_candidate_sort_key), discards

    def _dedupe_near(
        self,
        candidates: list[EvidenceCandidate],
    ) -> tuple[list[EvidenceCandidate], list[DiscardRecord]]:
        kept: list[EvidenceCandidate] = []
        discards: list[DiscardRecord] = []
        for candidate in sorted(candidates, key=_candidate_sort_key):
            duplicate_of: EvidenceCandidate | None = None
            for current in kept:
                if _are_adjacent_chunks(candidate, current):
                    continue
                if _protected_facts_conflict(candidate.text, current.text):
                    continue
                similarity = jaccard_similarity(candidate.normalized_text, current.normalized_text)
                if similarity >= self.near_duplicate_threshold:
                    duplicate_of = current
                    break
            if duplicate_of is None:
                kept.append(candidate)
            else:
                discards.append(
                    DiscardRecord(
                        source_id=candidate.source_id,
                        chunk_id=candidate.chunk_id,
                        reason="near_duplicate",
                        detail=(
                            f"Near duplicate of {duplicate_of.chunk_id}; "
                            f"threshold={self.near_duplicate_threshold:.2f}."
                        ),
                        original_rank=candidate.final_rank,
                    )
                )
        return kept, discards


def normalize_url_for_context(url: str) -> str:
    if not url:
        return ""
    try:
        parts = urlsplit(url.strip())
        scheme = parts.scheme.lower() or "https"
        netloc = parts.netloc.lower()
        path = re.sub(r"/+$", "", parts.path or "/")
        if path == "":
            path = "/"
        query_items = [
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if key.lower() not in TRACKING_PARAMS and not key.lower().startswith("utm_")
        ]
        query = urlencode(query_items, doseq=True)
        return urlunsplit((scheme, netloc, path, query, ""))
    except Exception:
        return url.strip().split("#", 1)[0].rstrip("/")


def normalize_text(text: str) -> str:
    normalized = (text or "").strip().lower()
    normalized = normalized.replace("，", ",").replace("。", ".").replace("；", ";")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def jaccard_similarity(text_a: str, text_b: str, n: int = 5) -> float:
    grams_a = _char_ngrams(text_a, n)
    grams_b = _char_ngrams(text_b, n)
    if not grams_a or not grams_b:
        return 0.0
    return len(grams_a & grams_b) / len(grams_a | grams_b)


def _char_ngrams(text: str, n: int) -> set[str]:
    compact = re.sub(r"\s+", "", text or "")
    if len(compact) <= n:
        return {compact} if compact else set()
    return {compact[index : index + n] for index in range(0, len(compact) - n + 1)}


def _protected_facts_conflict(text_a: str, text_b: str) -> bool:
    markers_a = protected_markers(text_a)
    markers_b = protected_markers(text_b)
    if markers_a == markers_b:
        return False
    neg_a = {marker for marker in markers_a if marker in {"not", "不", "未", "无", "非", "不能", "不支持", "不适用", "禁止", "缺少", "无法"}}
    neg_b = {marker for marker in markers_b if marker in {"not", "不", "未", "无", "非", "不能", "不支持", "不适用", "禁止", "缺少", "无法"}}
    if bool(neg_a) != bool(neg_b):
        return True
    numeric_a = {marker for marker in markers_a if any(ch.isdigit() for ch in marker)}
    numeric_b = {marker for marker in markers_b if any(ch.isdigit() for ch in marker)}
    return bool(numeric_a or numeric_b) and numeric_a != numeric_b


def _are_adjacent_chunks(left: EvidenceCandidate, right: EvidenceCandidate) -> bool:
    return left.source_id == right.source_id and abs(left.position - right.position) == 1

def _choose_better(
    current: EvidenceCandidate,
    candidate: EvidenceCandidate,
) -> tuple[EvidenceCandidate, EvidenceCandidate]:
    return (
        (candidate, current)
        if _candidate_sort_key(candidate) < _candidate_sort_key(current)
        else (current, candidate)
    )


def _candidate_sort_key(candidate: EvidenceCandidate) -> tuple[int, int, int, str]:
    rank = candidate.final_rank if candidate.final_rank is not None else 10_000
    metadata_score = int(bool(candidate.title)) + int(bool(candidate.url)) + int(bool(candidate.retrieved_at))
    return (rank, -len(candidate.text), -metadata_score, candidate.chunk_id)


def _unique_candidates(candidates: list[EvidenceCandidate]) -> list[EvidenceCandidate]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[EvidenceCandidate] = []
    for candidate in candidates:
        key = (candidate.source_id, candidate.chunk_id, candidate.normalized_url)
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique
