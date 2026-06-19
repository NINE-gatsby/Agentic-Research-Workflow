from __future__ import annotations

import json
import logging
import re
from typing import Any

from rank_bm25 import BM25Okapi

from .models import RetrievalHit
from .qdrant_store import VectorStore


logger = logging.getLogger(__name__)


class BM25SparseRetriever:
    def __init__(self, vector_store: VectorStore) -> None:
        self.vector_store = vector_store
        self._cache: dict[str, tuple[BM25Okapi, list[RetrievalHit]]] = {}

    def search(
        self,
        query: str,
        *,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        candidates = self._candidates_for_filters(filters)
        if not candidates:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        bm25 = self._index_for_filters(filters, candidates)
        scores = bm25.get_scores(query_tokens)
        query_token_set = set(query_tokens)
        scored: list[tuple[float, int, RetrievalHit]] = []
        for score, hit in zip(scores, candidates):
            item = hit.copy()
            item.sparse_score = float(score)
            overlap = len(query_token_set & set(_tokenize(hit.chunk.text)))
            scored.append((float(score), overlap, item))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

        results = [hit for _, _, hit in scored[: max(1, top_k)]]
        for rank, hit in enumerate(results, start=1):
            hit.sparse_rank = rank
            if "sparse:bm25" not in hit.stages:
                hit.stages.append("sparse:bm25")
        return results

    def _candidates_for_filters(self, filters: dict[str, Any] | None) -> list[RetrievalHit]:
        key = self._cache_key(filters)
        cached = self._cache.get(key)
        if cached is not None:
            return [hit.copy() for hit in cached[1]]
        return self.vector_store.scroll(filters=filters)

    def _index_for_filters(self, filters: dict[str, Any] | None, candidates: list[RetrievalHit]) -> BM25Okapi:
        key = self._cache_key(filters)
        cached = self._cache.get(key)
        if cached is not None:
            return cached[0]
        tokenized_docs = [_tokenize(hit.chunk.text) for hit in candidates]
        bm25 = BM25Okapi(tokenized_docs)
        self._cache[key] = (bm25, [hit.copy() for hit in candidates])
        return bm25

    def _cache_key(self, filters: dict[str, Any] | None) -> str:
        collection_info = getattr(self.vector_store, "collection_info", lambda: {})()
        payload = {
            "collection": collection_info.get("collection"),
            "points_count": collection_info.get("points_count"),
            "revision": collection_info.get("revision"),
            "filters": filters or {},
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _tokenize(text: str) -> list[str]:
    cleaned = (text or "").lower()
    tokens = re.findall(r"[a-z0-9_]+", cleaned)
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", cleaned)
    if cjk_chars:
        try:
            import jieba

            jieba.setLogLevel(logging.WARNING)
            tokens.extend(token.strip() for token in jieba.cut(cleaned) if token.strip())
        except Exception as exc:  # noqa: BLE001 - char fallback keeps BM25 usable.
            logger.warning("jieba unavailable; using CJK char fallback: %r", exc)
        tokens.extend(cjk_chars)
    return tokens
