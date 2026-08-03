from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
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
                load_dotenv()
                model_name_or_path = _resolve_local_model_path(self.model_name)
                cache_folder = _model_cache_folder()
                kwargs = {"cache_folder": cache_folder} if cache_folder and model_name_or_path == self.model_name else {}
                self._model = SentenceTransformer(model_name_or_path, **kwargs)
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


def _model_cache_folder() -> str | None:
    cache_value = os.getenv("SENTENCE_TRANSFORMERS_HOME") or os.getenv("HF_HOME")
    if not cache_value:
        return None
    path = Path(cache_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return str(path)


def create_embedder(model_name: str | None = None) -> Embedder:
    name = (model_name or DEFAULT_EMBEDDING_MODEL).strip()
    if name in {"legacy", "legacy-hashing", "hashing"}:
        return LegacyHashingEmbedder()
    return SentenceTransformerEmbedder(name)

def _resolve_local_model_path(model_name: str) -> str:
    cache_folder = _model_cache_folder()
    if not cache_folder or "/" not in model_name:
        return model_name
    namespace, name = model_name.split("/", 1)
    model_dir = Path(cache_folder) / "hub" / f"models--{namespace}--{name}"
    refs_main = model_dir / "refs" / "main"
    if refs_main.exists():
        revision = refs_main.read_text(encoding="utf-8").strip()
        snapshot = model_dir / "snapshots" / revision
        if snapshot.exists():
            return str(snapshot)
    snapshots_dir = model_dir / "snapshots"
    if snapshots_dir.exists():
        snapshots = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
        if snapshots:
            return str(snapshots[-1])
    return model_name