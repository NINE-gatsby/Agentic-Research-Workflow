from __future__ import annotations

import re
from typing import Any


class ContextCompressor:
    def __init__(self, max_chars: int = 1800) -> None:
        self.max_chars = max_chars

    def compress(
        self,
        query: str,
        memories: list[dict[str, Any]],
        top_k: int = 5,
        max_sentences: int = 8,
    ) -> str:
        if not memories:
            return ""

        selected = sorted(memories, key=lambda item: item.get("similarity", 0), reverse=True)[:top_k]
        sentences: list[str] = []
        for item in selected:
            content = str(item.get("content", ""))
            sentences.extend(self._extract_sentences(content))

        ranked = self._rank_sentences(query, sentences)
        protected = [sentence for sentence in sentences if self._is_protected_sentence(sentence)]

        merged: list[str] = []
        for sentence in protected + ranked:
            normalized = sentence.strip()
            if normalized and normalized not in merged:
                merged.append(normalized)
            if len(merged) >= max_sentences:
                break

        compressed = "\n".join(f"- {sentence}" for sentence in merged)
        return compressed[: self.max_chars]

    def _extract_sentences(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text)
        chunks = re.split(r"(?<=[。！？.!?])\s+|\\n+", text)
        return [chunk.strip() for chunk in chunks if len(chunk.strip()) >= 12]

    def _rank_sentences(self, query: str, sentences: list[str]) -> list[str]:
        query_terms = set(re.findall(r"[\w\u4e00-\u9fff]+", query.lower()))

        def score(sentence: str) -> tuple[int, int]:
            terms = set(re.findall(r"[\w\u4e00-\u9fff]+", sentence.lower()))
            overlap = len(query_terms & terms)
            length_score = min(len(sentence), 160)
            return (overlap, length_score)

        return sorted(sentences, key=score, reverse=True)

    def _is_protected_sentence(self, sentence: str) -> bool:
        has_number = bool(re.search(r"\d", sentence))
        has_citation = any(marker in sentence for marker in ("source", "引用", "依据", "confidence", "[", "]"))
        has_definition = any(marker in sentence for marker in ("是指", "定义", "means", "refers to"))
        return has_number or has_citation or has_definition

