from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


NEGATION_TERMS = [
    "不支持",
    "不适用",
    "不能",
    "禁止",
    "缺少",
    "无法",
    "未",
    "无",
    "非",
    "不",
]

LIMITATION_TERMS = [
    "risk",
    "limitation",
    "limited",
    "cannot",
    "not",
    "unless",
    "except",
    "风险",
    "限制",
    "不足",
    "除非",
    "条件",
]

DEFINITION_TERMS = ["is defined as", "refers to", "means", "定义", "是指", "指的是", "称为"]
CAUSE_TERMS = ["because", "therefore", "due to", "导致", "因为", "因此", "所以"]
COMPARE_TERMS = ["more than", "less than", "compared", "versus", "高于", "低于", "相比", "优于", "劣于"]

NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:%|[A-Za-z\u4e00-\u9fff]{0,8})")
DATE_RE = re.compile(
    r"\b\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2}日?)?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
)
VERSION_RE = re.compile(r"\b(?:v|V)?\d+\.\d+(?:\.\d+)?(?:[-_A-Za-z0-9]+)?\b")
ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:[-_ ][A-Z0-9][A-Za-z0-9]*)+\b")
TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+")


@dataclass(slots=True)
class SentenceSelection:
    selected_sentences: list[str]
    selection_reasons: list[str]
    protected_facts: list[str]
    fallback_used: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def selected_text(self) -> str:
        return "\n".join(sentence.strip() for sentence in self.selected_sentences if sentence.strip())


@dataclass(slots=True)
class SentenceCandidate:
    text: str
    index: int
    score: float
    reasons: set[str] = field(default_factory=set)
    protected_facts: set[str] = field(default_factory=set)


class SentenceSelector:
    def __init__(self, keep_neighbors: bool = True) -> None:
        self.keep_neighbors = keep_neighbors

    def select(
        self,
        *,
        query: str,
        task_objective: str,
        expected_output: str,
        text: str,
        final_rank: int | None,
        dense_rank: int | None,
        bm25_rank: int | None,
        rrf_score: float | None,
        max_sentences: int = 4,
    ) -> SentenceSelection:
        sentences = split_sentences(text)
        if not sentences:
            return SentenceSelection([], [], [], fallback_used=True, warnings=["empty_content"])

        query_tokens = query_terms(" ".join([query, task_objective, expected_output]))
        candidates = [
            self._score_sentence(
                sentence=sentence,
                index=index,
                query_tokens=query_tokens,
                final_rank=final_rank,
                dense_rank=dense_rank,
                bm25_rank=bm25_rank,
                rrf_score=rrf_score,
            )
            for index, sentence in enumerate(sentences)
        ]
        ranked = sorted(candidates, key=lambda item: (-item.score, item.index))
        selected_indexes: set[int] = set()
        reasons: set[str] = set()
        facts: set[str] = set()

        for candidate in ranked[: max(1, max_sentences)]:
            selected_indexes.add(candidate.index)
            reasons.update(candidate.reasons)
            facts.update(candidate.protected_facts)
            if self.keep_neighbors and (
                candidate.protected_facts
                or "contains_limitation" in candidate.reasons
                or "contains_negation" in candidate.reasons
            ):
                if candidate.index > 0:
                    selected_indexes.add(candidate.index - 1)
                    reasons.add("evidence_continuity")
                if candidate.index + 1 < len(sentences):
                    selected_indexes.add(candidate.index + 1)
                    reasons.add("evidence_continuity")
            if len(selected_indexes) >= max_sentences + (2 if self.keep_neighbors else 0):
                break

        if not selected_indexes:
            selected_indexes.add(0)
            reasons.add("safety_fallback")

        selected_sentences = [sentences[index] for index in sorted(selected_indexes)]
        if final_rank == 1:
            reasons.add("high_retrieval_rank")
        return SentenceSelection(
            selected_sentences=selected_sentences,
            selection_reasons=sorted(reasons),
            protected_facts=sorted(facts),
        )

    @staticmethod
    def _score_sentence(
        *,
        sentence: str,
        index: int,
        query_tokens: set[str],
        final_rank: int | None,
        dense_rank: int | None,
        bm25_rank: int | None,
        rrf_score: float | None,
    ) -> SentenceCandidate:
        normalized = sentence.lower()
        sentence_tokens = query_terms(sentence)
        overlap = query_tokens & sentence_tokens
        score = float(len(overlap) * 3)
        reasons: set[str] = set()
        facts: set[str] = set()

        if overlap:
            reasons.add("keyword_overlap")
        if final_rank is not None:
            score += max(0.0, 8.0 - float(final_rank))
            if final_rank <= 2:
                reasons.add("high_retrieval_rank")
        if dense_rank is not None and dense_rank <= 3:
            score += 1.5
        if bm25_rank is not None and bm25_rank <= 3:
            score += 1.5
        if rrf_score is not None:
            score += min(float(rrf_score) * 100.0, 3.0)

        numbers = NUMBER_RE.findall(sentence)
        dates = DATE_RE.findall(sentence)
        versions = VERSION_RE.findall(sentence)
        entities = ENTITY_RE.findall(sentence)
        if numbers:
            score += 2.0
            reasons.add("contains_number")
            facts.update(numbers[:8])
        if dates:
            score += 2.0
            reasons.add("contains_date")
            facts.update(str(item) for item in dates[:8])
        if versions:
            score += 1.5
            reasons.add("contains_version")
            facts.update(versions[:8])
        if entities:
            score += 1.0
            reasons.add("contains_entity")
            facts.update(entities[:8])
        if any(term.lower() in normalized for term in DEFINITION_TERMS):
            score += 2.0
            reasons.add("contains_definition")
        if any(term.lower() in normalized for term in LIMITATION_TERMS):
            score += 2.5
            reasons.add("contains_limitation")
        if any(term in sentence for term in NEGATION_TERMS) or " not " in f" {normalized} ":
            score += 3.0
            reasons.add("contains_negation")
        if any(term.lower() in normalized for term in CAUSE_TERMS):
            score += 1.5
            reasons.add("contains_cause")
        if any(term.lower() in normalized for term in COMPARE_TERMS):
            score += 1.5
            reasons.add("contains_comparison")

        # Prefer complete fact-bearing sentences over boilerplate at the beginning.
        score -= index * 0.05
        return SentenceCandidate(
            text=sentence,
            index=index,
            score=score,
            reasons=reasons,
            protected_facts=facts,
        )


def split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\r\n?", "\n", text or "")
    parts: list[str] = []
    buffer: list[str] = []
    for char in normalized:
        buffer.append(char)
        if char in {"。", "！", "？", "；", "!", "?", ";"}:
            _flush(buffer, parts)
        elif char == "\n":
            _flush(buffer, parts)
    _flush(buffer, parts)
    compact: list[str] = []
    for part in parts:
        for item in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|^\s*[-*]\s+", part):
            cleaned = " ".join(item.split())
            if cleaned:
                compact.append(cleaned)
    return compact


def query_terms(text: str) -> set[str]:
    tokens = TOKEN_RE.findall((text or "").lower())
    terms: set[str] = set()
    for token in tokens:
        if len(token) <= 1 and not _CJK_TOKEN(token):
            continue
        terms.add(token)
    return terms


def protected_markers(text: str) -> set[str]:
    markers = set(NUMBER_RE.findall(text or ""))
    markers.update(DATE_RE.findall(text or ""))
    markers.update(VERSION_RE.findall(text or ""))
    markers.update(term for term in NEGATION_TERMS if term in (text or ""))
    if " not " in f" {(text or '').lower()} ":
        markers.add("not")
    return {str(item) for item in markers if str(item)}


def _flush(buffer: list[str], parts: list[str]) -> None:
    text = "".join(buffer).strip()
    if text:
        parts.append(text)
    buffer.clear()


def _CJK_TOKEN(token: str) -> bool:
    return bool(re.match(r"^[\u4e00-\u9fff]$", token))
