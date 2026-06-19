from __future__ import annotations

import logging
import re
from typing import Protocol

from .models import RetrievalHit


logger = logging.getLogger(__name__)


class Reranker(Protocol):
    model_name: str
    fallback: bool
    kind: str

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        ...


class NoOpReranker:
    model_name = "disabled"
    fallback = False
    kind = "disabled"

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        for rank, hit in enumerate(hits[:top_k], start=1):
            hit.final_rank = rank
            if "reranker_skipped" not in hit.stages:
                hit.stages.append("reranker_skipped")
        return hits[:top_k]


class LexicalReranker:
    model_name = "lexical"
    fallback = True
    kind = "lightweight_lexical_fallback"

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        query_terms = set(_tokens(query))
        for hit in hits:
            passage_terms = set(_tokens(hit.chunk.text))
            overlap = len(query_terms & passage_terms)
            denom = max(1, len(query_terms))
            hit.rerank_score = overlap / denom
            if "rerank:lexical_lightweight_fallback" not in hit.stages:
                hit.stages.append("rerank:lexical_lightweight_fallback")
        ranked = sorted(
            hits,
            key=lambda item: (item.rerank_score or 0.0, item.rrf_score or 0.0),
            reverse=True,
        )
        for rank, hit in enumerate(ranked[:top_k], start=1):
            hit.final_rank = rank
        return ranked[:top_k]


class CrossEncoderReranker:
    fallback = False
    kind = "cross_encoder"

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        try:
            from sentence_transformers import CrossEncoder
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("sentence-transformers is required for CrossEncoder reranking.") from exc
        try:
            self._model = CrossEncoder(model_name)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Reranker model {model_name!r} could not be loaded.") from exc

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.text) for hit in hits]
        scores = self._model.predict(pairs)
        for hit, score in zip(hits, scores):
            hit.rerank_score = float(score)
            if "rerank:cross_encoder" not in hit.stages:
                hit.stages.append("rerank:cross_encoder")
        ranked = sorted(hits, key=lambda item: item.rerank_score or 0.0, reverse=True)
        for rank, hit in enumerate(ranked[:top_k], start=1):
            hit.final_rank = rank
        return ranked[:top_k]


def create_reranker(enabled: bool, model_name: str | None = None) -> Reranker:
    if not enabled:
        return NoOpReranker()
    name = (model_name or "lexical").strip()
    if name in {"lexical", "mock", "none"}:
        return LexicalReranker()
    try:
        return CrossEncoderReranker(name)
    except Exception as exc:  # noqa: BLE001 - fallback must be explicit and logged.
        logger.warning(
            "Reranker model unavailable; falling back to lexical reranker model=%s "
            "exception_class=%s exception_repr=%r",
            name,
            exc.__class__.__name__,
            exc,
        )
        return LexicalReranker()


def _tokens(text: str) -> list[str]:
    tokens = re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    return tokens + cjk_chars
