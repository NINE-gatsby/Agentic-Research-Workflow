from __future__ import annotations

import logging
from typing import Protocol

from memory.embedding import LightweightEmbedder

from .config import DEFAULT_EMBEDDING_MODEL


logger = logging.getLogger(__name__)


class Embedder(Protocol):
    model_name: str

    @property
    def dimension(self) -> int:
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class LegacyHashingEmbedder:
    """Explicit legacy fallback for tests and offline demos."""

    def __init__(self, n_features: int = 256) -> None:
        self._embedder = LightweightEmbedder(n_features=n_features)
        self.model_name = "legacy-hashing"
        logger.warning("Using legacy HashingVectorizer embedder; this is not semantic embedding.")

    @property
    def dimension(self) -> int:
        return self._embedder.n_features

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embedder.embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.embed(text)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 16) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._dimension: int | None = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except Exception as exc:  # noqa: BLE001 - make dependency failures explicit.
                raise RuntimeError(
                    "sentence-transformers is required for semantic embeddings. "
                    "Install requirements.txt or set EMBEDDING_MODEL=legacy-hashing for tests."
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # noqa: BLE001 - model download/load errors need context.
                raise RuntimeError(
                    f"Embedding model {self.model_name!r} could not be loaded. "
                    "Check network/model cache, or use EMBEDDING_MODEL=legacy-hashing only for tests."
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            try:
                if hasattr(self.model, "get_embedding_dimension"):
                    self._dimension = int(self.model.get_embedding_dimension())
                else:
                    self._dimension = int(self.model.get_sentence_embedding_dimension())
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Unable to determine embedding dimension for {self.model_name!r}.") from exc
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, vector)) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def create_embedder(model_name: str | None = None) -> Embedder:
    name = (model_name or DEFAULT_EMBEDDING_MODEL).strip()
    if name in {"legacy", "legacy-hashing", "hashing"}:
        return LegacyHashingEmbedder()
    return SentenceTransformerEmbedder(name)
