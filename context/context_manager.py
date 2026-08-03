from __future__ import annotations

import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from retrieval.evidence import EvidenceChunk

from .budget_allocator import BudgetAllocator
from .deduplicator import EvidenceCandidate, EvidenceDeduplicator, normalize_text
from .models import ContextPackage, DiscardRecord, EvidenceBlock
from .sentence_selector import SentenceSelector
from .token_counter import TokenCounter


logger = logging.getLogger(__name__)

SUCCESS_FETCH_STATUSES = {"", "success", "fallback_success", "parsed", "unknown"}
CONTEXT_MANAGER_VERSION = "context-manager-v1"


@dataclass(slots=True)
class ContextConfig:
    enabled: bool = True
    candidate_top_k: int = 12
    researcher_context_budget: int = 3500
    synthesizer_context_budget: int = 8000
    critic_context_budget: int = 5000
    refiner_context_budget: int = 5000
    reserved_prompt_tokens: int = 1000
    reserved_output_tokens: int = 1500
    max_chunks_per_source: int = 2
    max_sources_per_domain: int = 2
    min_distinct_sources: int = 2
    max_total_sources: int = 8
    near_duplicate_threshold: float = 0.92
    keep_neighbor_sentences: bool = True
    token_counter: str = "auto"
    model_name: str | None = None

    @classmethod
    def from_env(cls, **overrides: object) -> "ContextConfig":
        data: dict[str, object] = {
            "enabled": _env_bool("CONTEXT_COMPRESSION_ENABLED", True),
            "candidate_top_k": _env_int("CONTEXT_CANDIDATE_TOP_K", 12),
            "researcher_context_budget": _env_int("RESEARCHER_CONTEXT_BUDGET", 3500),
            "synthesizer_context_budget": _env_int("SYNTHESIZER_CONTEXT_BUDGET", 8000),
            "critic_context_budget": _env_int("CRITIC_CONTEXT_BUDGET", 5000),
            "refiner_context_budget": _env_int("REFINER_CONTEXT_BUDGET", 5000),
            "reserved_prompt_tokens": _env_int("CONTEXT_RESERVED_PROMPT_TOKENS", 1000),
            "reserved_output_tokens": _env_int("CONTEXT_RESERVED_OUTPUT_TOKENS", 1500),
            "max_chunks_per_source": _env_int("CONTEXT_MAX_CHUNKS_PER_SOURCE", 2),
            "max_sources_per_domain": _env_int("CONTEXT_MAX_SOURCES_PER_DOMAIN", 2),
            "min_distinct_sources": _env_int("CONTEXT_MIN_DISTINCT_SOURCES", 2),
            "max_total_sources": _env_int("CONTEXT_MAX_TOTAL_SOURCES", 8),
            "near_duplicate_threshold": _env_float("CONTEXT_NEAR_DUP_THRESHOLD", 0.92),
            "keep_neighbor_sentences": _env_bool("CONTEXT_KEEP_NEIGHBOR_SENTENCES", True),
            "token_counter": os.getenv("CONTEXT_TOKEN_COUNTER", "auto"),
            "model_name": os.getenv("CONTEXT_TOKENIZER_MODEL") or os.getenv("EMBEDDING_MODEL"),
        }
        data.update({key: value for key, value in overrides.items() if value is not None})
        config = cls(**data)
        config.enabled = bool(config.enabled)
        config.candidate_top_k = max(1, int(config.candidate_top_k))
        config.researcher_context_budget = max(0, int(config.researcher_context_budget))
        config.synthesizer_context_budget = max(0, int(config.synthesizer_context_budget))
        config.critic_context_budget = max(0, int(config.critic_context_budget))
        config.refiner_context_budget = max(0, int(config.refiner_context_budget))
        config.reserved_prompt_tokens = max(0, int(config.reserved_prompt_tokens))
        config.reserved_output_tokens = max(0, int(config.reserved_output_tokens))
        config.max_chunks_per_source = max(1, int(config.max_chunks_per_source))
        config.max_sources_per_domain = max(1, int(config.max_sources_per_domain))
        config.min_distinct_sources = max(0, int(config.min_distinct_sources))
        config.max_total_sources = max(1, int(config.max_total_sources))
        config.near_duplicate_threshold = min(1.0, max(0.0, float(config.near_duplicate_threshold)))
        config.token_counter = (config.token_counter or "auto").lower()
        return config

    def budget_for_mode(self, mode: str) -> int:
        mode = (mode or "researcher").lower()
        if mode == "synthesizer":
            return self.synthesizer_context_budget
        if mode == "critic":
            return self.critic_context_budget
        if mode == "refiner":
            return self.refiner_context_budget
        return self.researcher_context_budget

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "candidate_top_k": self.candidate_top_k,
            "researcher_context_budget": self.researcher_context_budget,
            "synthesizer_context_budget": self.synthesizer_context_budget,
            "critic_context_budget": self.critic_context_budget,
            "refiner_context_budget": self.refiner_context_budget,
            "reserved_prompt_tokens": self.reserved_prompt_tokens,
            "reserved_output_tokens": self.reserved_output_tokens,
            "max_chunks_per_source": self.max_chunks_per_source,
            "max_sources_per_domain": self.max_sources_per_domain,
            "min_distinct_sources": self.min_distinct_sources,
            "max_total_sources": self.max_total_sources,
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "keep_neighbor_sentences": self.keep_neighbor_sentences,
            "token_counter": self.token_counter,
            "model_name": self.model_name,
        }


class ContextManager:
    def __init__(
        self,
        config: ContextConfig | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.config = config or ContextConfig.from_env()
        self.token_counter = token_counter or TokenCounter(
            tokenizer_mode=self.config.token_counter,
            model_name=self.config.model_name,
        )
        self.selector = SentenceSelector(keep_neighbors=self.config.keep_neighbor_sentences)
        self.deduplicator = EvidenceDeduplicator(self.config.near_duplicate_threshold)
        self.allocator = BudgetAllocator(
            max_chunks_per_source=self.config.max_chunks_per_source,
            max_sources_per_domain=self.config.max_sources_per_domain,
            min_distinct_sources=self.config.min_distinct_sources,
            max_total_sources=self.config.max_total_sources,
        )

    def build_context(
        self,
        *,
        query: str,
        task: Any | None,
        candidates: list[Any],
        token_budget: int | None = None,
        mode: str,
        max_sources: int | None = None,
        run_id: str | None = None,
    ) -> ContextPackage:
        mode = (mode or "researcher").lower()
        task_id = str(getattr(task, "id", "") or "") if task is not None else None
        task_objective = str(getattr(task, "objective", "") or "")
        expected_output = str(getattr(task, "expected_output", "") or "")
        budget = int(token_budget if token_budget is not None else self.config.budget_for_mode(mode))
        reserved_prompt = self.config.reserved_prompt_tokens
        reserved_output = self.config.reserved_output_tokens
        available_tokens = max(0, budget - reserved_prompt - reserved_output)
        if budget and available_tokens == 0:
            available_tokens = budget

        raw_candidates = list(candidates or [])[: self.config.candidate_top_k]
        warnings: list[str] = []
        discarded: list[DiscardRecord] = []
        token_estimated = False

        valid: list[EvidenceCandidate] = []
        original_token_count = 0
        for index, item in enumerate(raw_candidates, start=1):
            candidate, error = self._candidate_from_item(
                item,
                expected_run_id=run_id,
                expected_task_id=task_id,
            )
            if error:
                source_id, chunk_id = _candidate_identity(item, candidate)
                discarded.append(
                    DiscardRecord(
                        source_id=source_id,
                        chunk_id=chunk_id,
                        reason="invalid_metadata",
                        detail=error,
                        original_rank=index,
                    )
                )
                continue
            if candidate is None:
                continue
            count = self.token_counter.count_text(candidate.text)
            token_estimated = token_estimated or count.estimated
            original_token_count += count.token_count
            valid.append(candidate)

        if not valid:
            warnings.append("evidence_insufficient: no valid evidence candidates")
            return self._empty_package(
                run_id=run_id or "",
                task_id=task_id,
                query=query,
                task_objective=task_objective,
                mode=mode,
                token_budget=budget,
                reserved_prompt_tokens=reserved_prompt,
                reserved_output_tokens=reserved_output,
                available_evidence_tokens=available_tokens,
                original_candidate_count=len(raw_candidates),
                original_token_count=original_token_count,
                discarded=discarded,
                warnings=warnings,
                token_estimated=token_estimated,
            )

        deduped, dedupe_discards, dedupe_stats = self.deduplicator.deduplicate(valid)
        discarded.extend(dedupe_discards)
        merged, merge_discards = self._merge_adjacent(deduped, available_tokens)
        discarded.extend(merge_discards)

        if max_sources is not None:
            self.allocator.max_total_sources = max(1, int(max_sources))

        blocks: list[EvidenceBlock] = []
        for candidate in merged:
            block, block_warning, estimated = self._block_from_candidate(
                candidate=candidate,
                query=query,
                task_objective=task_objective,
                expected_output=expected_output,
                available_tokens=available_tokens,
                run_id=run_id,
                task_id=task_id,
            )
            token_estimated = token_estimated or estimated
            warnings.extend(block_warning)
            if block is not None:
                blocks.append(block)

        allocation = self.allocator.allocate(blocks, available_tokens)
        selected = allocation.selected_blocks
        discarded.extend(allocation.discarded_items)
        warnings.extend(allocation.warnings)

        selected_token_count = sum(block.estimated_tokens for block in selected)
        used_source_ids = _unique(block.source_id for block in selected)
        used_chunk_ids = _unique(chunk_id for block in selected for chunk_id in block.chunk_ids)
        domains = {block.domain for block in selected if block.domain}
        discarded_reasons = Counter(item.reason for item in discarded)
        evidence_insufficient = not selected
        if evidence_insufficient:
            warnings.append("evidence_insufficient: no evidence blocks selected after compression")
        compression_ratio = (
            float(selected_token_count) / float(original_token_count)
            if original_token_count > 0
            else 0.0
        )
        token_probe = self.token_counter.count_text("probe")
        return ContextPackage(
            run_id=run_id or "",
            task_id=task_id,
            query=query,
            task_objective=task_objective,
            mode=mode,
            token_budget=budget,
            reserved_prompt_tokens=reserved_prompt,
            reserved_output_tokens=reserved_output,
            available_evidence_tokens=available_tokens,
            original_candidate_count=len(raw_candidates),
            selected_block_count=len(selected),
            original_token_count=original_token_count,
            selected_token_count=selected_token_count,
            compression_ratio=round(compression_ratio, 4),
            used_source_ids=used_source_ids,
            used_chunk_ids=used_chunk_ids,
            evidence_blocks=selected,
            discarded_items=discarded,
            warnings=warnings,
            token_count_estimated=token_estimated or token_probe.estimated,
            fallback_used=evidence_insufficient or bool([w for w in warnings if "fallback" in w]),
            evidence_insufficient=evidence_insufficient,
            context_manager_version=CONTEXT_MANAGER_VERSION,
            valid_candidate_count=len(valid),
            retrieved_candidate_count=len(raw_candidates),
            deduplicated_candidate_count=len(merged),
            discarded_count=len(discarded),
            exact_duplicate_count=dedupe_stats.get("duplicate_url", 0) + dedupe_stats.get("duplicate_hash", 0),
            near_duplicate_count=dedupe_stats.get("near_duplicate", 0),
            selected_source_count=len(used_source_ids),
            distinct_domain_count=len(domains),
            discarded_reasons=dict(discarded_reasons),
            tokenizer_name=token_probe.tokenizer_name,
            token_counter=token_probe.to_dict(),
        )

    def _candidate_from_item(
        self,
        item: Any,
        *,
        expected_run_id: str | None,
        expected_task_id: str | None,
    ) -> tuple[EvidenceCandidate | None, str | None]:
        try:
            if isinstance(item, EvidenceBlock):
                chunk = EvidenceChunk(
                    chunk_id=item.chunk_id,
                    source_id=item.source_id,
                    text=item.original_text or item.selected_text,
                    position=_first_position(item.chunk_id),
                    title=item.title,
                    url=item.url,
                    published_at=item.published_at,
                    retrieved_at=item.retrieved_at,
                )
                payload = item.to_dict()
            elif isinstance(item, EvidenceChunk):
                chunk = item
                payload = {}
            elif hasattr(item, "chunk"):
                chunk = item.chunk
                payload = dict(getattr(item, "payload", {}) or {})
            elif isinstance(item, dict):
                payload = dict(item.get("payload", {}) or {})
                text = str(item.get("text") or payload.get("text") or item.get("selected_text") or "")
                chunk = EvidenceChunk(
                    chunk_id=str(item.get("chunk_id") or payload.get("chunk_id") or ""),
                    source_id=str(item.get("source_id") or payload.get("source_id") or ""),
                    text=text,
                    position=int(item.get("position") or payload.get("position") or 0),
                    title=str(item.get("title") or payload.get("source_title") or payload.get("title") or ""),
                    url=str(item.get("url") or payload.get("source_url") or payload.get("url") or ""),
                    published_at=item.get("published_at", payload.get("published_at")),
                    retrieved_at=str(item.get("retrieved_at") or payload.get("retrieved_at") or ""),
                )
                payload.update({key: value for key, value in item.items() if key not in {"payload"}})
            else:
                return None, f"Unsupported candidate type: {type(item).__name__}"

            if not chunk.source_id or not chunk.chunk_id:
                return None, "Missing source_id or chunk_id."
            if not (chunk.text or "").strip():
                return None, "Empty evidence text."

            fetch_status = str(payload.get("fetch_status") or "success")
            if fetch_status not in SUCCESS_FETCH_STATUSES:
                return None, f"Unsupported fetch_status={fetch_status}."

            candidate_run_id = _first_scalar(payload.get("run_id"))
            candidate_task_id = _first_scalar(payload.get("task_id"))
            run_task_key = str(payload.get("run_task_key") or "")
            if isinstance(payload.get("run_task_key"), list):
                run_task_key = str(payload["run_task_key"][0]) if payload["run_task_key"] else ""
            if expected_run_id and candidate_run_id and candidate_run_id != expected_run_id:
                return None, f"run_id mismatch expected={expected_run_id} actual={candidate_run_id}."
            if expected_task_id and candidate_task_id and candidate_task_id != expected_task_id:
                # Merged Qdrant payloads may include task_id lists; membership was handled by _first_scalar
                # for simple cases, so check the raw collection before rejecting.
                if expected_task_id not in [str(value) for value in _as_list(payload.get("task_id"))]:
                    return None, f"task_id mismatch expected={expected_task_id} actual={candidate_task_id}."
            if expected_run_id and expected_task_id and run_task_key:
                keys = [str(value) for value in _as_list(payload.get("run_task_key"))]
                expected_key = f"{expected_run_id}::{expected_task_id}"
                if keys and expected_key not in keys:
                    return None, f"run_task_key mismatch expected={expected_key}."

            domain = str(payload.get("domain") or _domain_from_url(chunk.url))
            return (
                EvidenceCandidate(
                    chunk=chunk,
                    payload=payload,
                    source_id=chunk.source_id,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    title=chunk.title or str(payload.get("source_title") or ""),
                    url=chunk.url or str(payload.get("source_url") or ""),
                    domain=domain,
                    content_hash=str(payload.get("content_hash") or ""),
                    content_origin=str(payload.get("content_origin") or "direct_fetch"),
                    fetch_status=fetch_status,
                    run_id=candidate_run_id,
                    task_id=candidate_task_id,
                    final_rank=_optional_int(getattr(item, "final_rank", None) if not isinstance(item, dict) else item.get("final_rank")),
                    dense_rank=_optional_int(getattr(item, "dense_rank", None) if not isinstance(item, dict) else item.get("dense_rank")),
                    bm25_rank=_optional_int(
                        getattr(item, "sparse_rank", None) if not isinstance(item, dict) else item.get("bm25_rank", item.get("sparse_rank"))
                    ),
                    rrf_score=_optional_float(getattr(item, "rrf_score", None) if not isinstance(item, dict) else item.get("rrf_score")),
                    rerank_score=_optional_float(getattr(item, "rerank_score", None) if not isinstance(item, dict) else item.get("rerank_score")),
                    retrieval_score=_optional_float(
                        getattr(item, "rerank_score", None)
                        if not isinstance(item, dict)
                        else item.get("rerank_score", item.get("rrf_score"))
                    ),
                    published_at=chunk.published_at,
                    retrieved_at=chunk.retrieved_at,
                    position=chunk.position,
                ),
                None,
            )
        except Exception as exc:  # noqa: BLE001 - single malformed candidate should be discarded.
            logger.warning(
                "Context candidate normalization failed exception_class=%s exception_repr=%r",
                exc.__class__.__name__,
                exc,
            )
            return None, f"Candidate normalization failed: {exc.__class__.__name__}"

    def _merge_adjacent(
        self,
        candidates: list[EvidenceCandidate],
        available_tokens: int,
    ) -> tuple[list[EvidenceCandidate], list[DiscardRecord]]:
        grouped: dict[str, list[EvidenceCandidate]] = defaultdict(list)
        for candidate in candidates:
            grouped[candidate.source_id].append(candidate)

        merged: list[EvidenceCandidate] = []
        discards: list[DiscardRecord] = []
        for group in grouped.values():
            group_sorted = sorted(group, key=lambda item: (item.position, item.chunk_id))
            current: EvidenceCandidate | None = None
            for candidate in group_sorted:
                if current is None:
                    current = candidate
                    continue
                can_merge = (
                    candidate.position == current.position + len(current.chunk_ids)
                    and current.source_id == candidate.source_id
                    and available_tokens > 0
                )
                combined_text = f"{current.text}\n{candidate.text}"
                combined_tokens = self.token_counter.count_text(combined_text).token_count
                max_merge_tokens = max(128, available_tokens // 2) if available_tokens else 0
                if can_merge and combined_tokens <= max_merge_tokens:
                    current = self._merged_candidate(current, candidate, combined_text)
                    discards.append(
                        DiscardRecord(
                            source_id=candidate.source_id,
                            chunk_id=candidate.chunk_id,
                            reason="adjacent_chunk_merged",
                            detail=f"Merged into {current.chunk_id}.",
                            original_rank=candidate.final_rank,
                            estimated_tokens=combined_tokens,
                        )
                    )
                else:
                    merged.append(current)
                    current = candidate
            if current is not None:
                merged.append(current)
        return sorted(merged, key=lambda item: (item.final_rank if item.final_rank is not None else 10_000, item.chunk_id)), discards

    @staticmethod
    def _merged_candidate(
        left: EvidenceCandidate,
        right: EvidenceCandidate,
        combined_text: str,
    ) -> EvidenceCandidate:
        chunk_ids = [*left.chunk_ids, *right.chunk_ids]
        chunk_id = "+".join(chunk_ids)
        chunk = EvidenceChunk(
            chunk_id=chunk_id,
            source_id=left.source_id,
            text=combined_text,
            position=left.position,
            title=left.title,
            url=left.url,
            published_at=left.published_at,
            retrieved_at=left.retrieved_at,
        )
        return EvidenceCandidate(
            chunk=chunk,
            payload=dict(left.payload),
            source_id=left.source_id,
            chunk_id=chunk_id,
            text=combined_text,
            title=left.title,
            url=left.url,
            domain=left.domain,
            content_hash=left.content_hash,
            content_origin=left.content_origin,
            fetch_status=left.fetch_status,
            run_id=left.run_id,
            task_id=left.task_id,
            final_rank=min(_rank_or_large(left.final_rank), _rank_or_large(right.final_rank)),
            dense_rank=left.dense_rank,
            bm25_rank=left.bm25_rank,
            rrf_score=left.rrf_score,
            rerank_score=left.rerank_score,
            retrieval_score=left.retrieval_score,
            published_at=left.published_at,
            retrieved_at=left.retrieved_at,
            position=left.position,
            normalized_url=left.normalized_url,
            normalized_text=normalize_text(combined_text),
            chunk_ids=chunk_ids,
        )

    def _block_from_candidate(
        self,
        *,
        candidate: EvidenceCandidate,
        query: str,
        task_objective: str,
        expected_output: str,
        available_tokens: int,
        run_id: str | None,
        task_id: str | None,
    ) -> tuple[EvidenceBlock | None, list[str], bool]:
        warnings: list[str] = []
        selection = self.selector.select(
            query=query,
            task_objective=task_objective,
            expected_output=expected_output,
            text=candidate.text,
            final_rank=candidate.final_rank,
            dense_rank=candidate.dense_rank,
            bm25_rank=candidate.bm25_rank,
            rrf_score=candidate.rrf_score,
            max_sentences=4 if self.config.keep_neighbor_sentences else 1,        )
        selected_sentences = self._fit_sentences_to_soft_budget(
            selection.selected_sentences,
            max(1, available_tokens // max(1, min(self.config.candidate_top_k, self.config.max_total_sources))),
        )
        if not selected_sentences:
            return None, ["empty_content_after_selection"], True
        selected_text = "\n".join(selected_sentences)
        token_result = self.token_counter.count_text(selected_text)
        if len(selected_sentences) < len(selection.selected_sentences):
            warnings.append("sentence_budget_trim_applied")
        for sentence in selected_sentences:
            if sentence not in candidate.text:
                warnings.append(f"selected_sentence_not_found chunk_id={candidate.chunk_id}")

        return (
            EvidenceBlock(
                source_id=candidate.source_id,
                chunk_id=candidate.chunk_id,
                title=candidate.title,
                url=candidate.url,
                domain=candidate.domain,
                published_at=candidate.published_at,
                retrieved_at=candidate.retrieved_at,
                content_origin=candidate.content_origin,
                original_text=candidate.text,
                selected_text=selected_text,
                selected_sentences=selected_sentences,
                retrieval_score=candidate.retrieval_score,
                dense_rank=candidate.dense_rank,
                bm25_rank=candidate.bm25_rank,
                rrf_score=candidate.rrf_score,
                rerank_score=candidate.rerank_score,
                final_rank=candidate.final_rank,
                estimated_tokens=token_result.token_count,
                selection_reasons=selection.selection_reasons,
                protected_facts=selection.protected_facts,
                context_order=0,
                chunk_ids=list(candidate.chunk_ids),
                run_id=run_id,
                task_id=task_id,
            ),
            warnings,
            token_result.estimated or selection.fallback_used,
        )

    def _fit_sentences_to_soft_budget(self, sentences: list[str], budget: int) -> list[str]:
        if not sentences:
            return []
        selected = list(sentences)
        while len(selected) > 1 and self.token_counter.count_text("\n".join(selected)).token_count > budget:
            selected.pop()
        if self.token_counter.count_text("\n".join(selected)).token_count <= max(1, budget):
            return selected
        # A single long sentence is kept intact only when it can still fit the global allocator.
        return selected

    @staticmethod
    def _empty_package(
        *,
        run_id: str,
        task_id: str | None,
        query: str,
        task_objective: str,
        mode: str,
        token_budget: int,
        reserved_prompt_tokens: int,
        reserved_output_tokens: int,
        available_evidence_tokens: int,
        original_candidate_count: int,
        original_token_count: int,
        discarded: list[DiscardRecord],
        warnings: list[str],
        token_estimated: bool,
    ) -> ContextPackage:
        discarded_reasons = Counter(item.reason for item in discarded)
        return ContextPackage(
            run_id=run_id,
            task_id=task_id,
            query=query,
            task_objective=task_objective,
            mode=mode,
            token_budget=token_budget,
            reserved_prompt_tokens=reserved_prompt_tokens,
            reserved_output_tokens=reserved_output_tokens,
            available_evidence_tokens=available_evidence_tokens,
            original_candidate_count=original_candidate_count,
            selected_block_count=0,
            original_token_count=original_token_count,
            selected_token_count=0,
            compression_ratio=0.0,
            used_source_ids=[],
            used_chunk_ids=[],
            evidence_blocks=[],
            discarded_items=discarded,
            warnings=warnings,
            token_count_estimated=token_estimated,
            fallback_used=True,
            evidence_insufficient=True,
            context_manager_version=CONTEXT_MANAGER_VERSION,
            valid_candidate_count=0,
            retrieved_candidate_count=original_candidate_count,
            deduplicated_candidate_count=0,
            discarded_count=len(discarded),
            exact_duplicate_count=0,
            near_duplicate_count=0,
            selected_source_count=0,
            distinct_domain_count=0,
            discarded_reasons=dict(discarded_reasons),
            tokenizer_name="unknown",
            token_counter={},
        )



def _candidate_identity(item: Any, candidate: EvidenceCandidate | None = None) -> tuple[str, str]:
    if candidate is not None:
        return candidate.source_id or "unknown_source", candidate.chunk_id or "unknown_chunk"
    payload: dict[str, Any] = {}
    chunk = getattr(item, "chunk", None)
    if chunk is not None:
        return (
            str(getattr(chunk, "source_id", "") or "unknown_source"),
            str(getattr(chunk, "chunk_id", "") or "unknown_chunk"),
        )
    if isinstance(item, dict):
        payload = dict(item.get("payload", {}) or {})
        source_id = item.get("source_id") or payload.get("source_id")
        chunk_id = item.get("chunk_id") or payload.get("chunk_id")
        return str(source_id or "unknown_source"), str(chunk_id or "unknown_chunk")
    return "unknown_source", "unknown_chunk"

def _domain_from_url(url: str) -> str:
    try:
        from urllib.parse import urlparse

        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    return [value]


def _first_scalar(value: Any) -> str | None:
    values = _as_list(value)
    if not values:
        return None
    first = values[0]
    return str(first) if first is not None else None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _rank_or_large(value: int | None) -> int:
    return value if value is not None else 10_000


def _unique(values: Any) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            unique.append(text)
    return unique


def _first_position(chunk_id: str) -> int:
    try:
        return int(str(chunk_id).rsplit("C", 1)[-1].split("+", 1)[0])
    except Exception:
        return 0


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default
