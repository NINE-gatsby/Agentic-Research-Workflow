from __future__ import annotations

import hashlib
import math
from typing import Iterable

import numpy as np


class LightweightEmbedder:
    """Lightweight local embedding based on sklearn HashingVectorizer.

    The fallback keeps mock demos runnable even if sklearn is not available in a
    raw Python environment, while requirements.txt still declares sklearn as the
    intended dependency.
    """

    def __init__(self, n_features: int = 256) -> None:
        self.n_features = n_features
        self._vectorizer = None
        try:
            from sklearn.feature_extraction.text import HashingVectorizer

            self._vectorizer = HashingVectorizer(
                n_features=n_features,
                alternate_sign=False,
                norm="l2",
                analyzer="char",
                ngram_range=(2, 4),
            )
        except Exception:
            self._vectorizer = None

    def embed(self, text: str) -> list[float]:
        text = text or ""
        if self._vectorizer is not None:
            vector = self._vectorizer.transform([text]).toarray()[0]
            return vector.astype(float).tolist()
        return self._fallback_embed(text)

    def _fallback_embed(self, text: str) -> list[float]:
        vector = np.zeros(self.n_features, dtype=float)
        grams = self._char_ngrams(text)
        for gram in grams:
            digest = hashlib.md5(gram.encode("utf-8")).hexdigest()
            index = int(digest, 16) % self.n_features
            vector[index] += 1.0
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.tolist()

    @staticmethod
    def _char_ngrams(text: str) -> Iterable[str]:
        cleaned = " ".join(text.split())
        if len(cleaned) < 2:
            yield cleaned
            return
        for n in (2, 3, 4):
            for idx in range(0, max(1, len(cleaned) - n + 1)):
                yield cleaned[idx : idx + n]

    @staticmethod
    def cosine_similarity(left: list[float], right: list[float]) -> float:
        if not left or not right:
            return 0.0
        left_arr = np.asarray(left, dtype=float)
        right_arr = np.asarray(right, dtype=float)
        denom = float(np.linalg.norm(left_arr) * np.linalg.norm(right_arr))
        if denom == 0 or math.isnan(denom):
            return 0.0
        return float(np.dot(left_arr, right_arr) / denom)

    def rank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        query_vector = self.embed(query)
        scored = [
            (idx, self.cosine_similarity(query_vector, self.embed(document)))
            for idx, document in enumerate(documents)
        ]
        return sorted(scored, key=lambda item: item[1], reverse=True)

