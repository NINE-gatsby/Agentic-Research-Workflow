from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from .models import DiscardRecord, EvidenceBlock


@dataclass(slots=True)
class BudgetAllocation:
    selected_blocks: list[EvidenceBlock]
    discarded_items: list[DiscardRecord]
    warnings: list[str]


class BudgetAllocator:
    def __init__(
        self,
        *,
        max_chunks_per_source: int = 2,
        max_sources_per_domain: int = 2,
        min_distinct_sources: int = 2,
        max_total_sources: int = 8,
    ) -> None:
        self.max_chunks_per_source = max(1, max_chunks_per_source)
        self.max_sources_per_domain = max(1, max_sources_per_domain)
        self.min_distinct_sources = max(0, min_distinct_sources)
        self.max_total_sources = max(1, max_total_sources)

    def allocate(self, blocks: list[EvidenceBlock], available_tokens: int) -> BudgetAllocation:
        warnings: list[str] = []
        discarded: list[DiscardRecord] = []
        selected: list[EvidenceBlock] = []
        source_counts: Counter[str] = Counter()
        domain_sources: dict[str, set[str]] = defaultdict(set)
        used_sources: set[str] = set()
        token_total = 0

        for block in self._diversified_order(blocks):
            if source_counts[block.source_id] >= self.max_chunks_per_source:
                discarded.append(_discard(block, "source_limit_exceeded", "Source chunk limit exceeded."))
                continue
            if (
                block.source_id not in domain_sources[block.domain]
                and len(domain_sources[block.domain]) >= self.max_sources_per_domain
            ):
                discarded.append(_discard(block, "domain_limit_exceeded", "Domain source limit exceeded."))
                continue
            if block.source_id not in used_sources and len(used_sources) >= self.max_total_sources:
                discarded.append(_discard(block, "source_limit_exceeded", "Total source limit exceeded."))
                continue
            if available_tokens > 0 and token_total + block.estimated_tokens > available_tokens:
                discarded.append(_discard(block, "token_budget_exceeded", "Evidence token budget exceeded."))
                continue

            block.context_order = len(selected) + 1
            selected.append(block)
            source_counts[block.source_id] += 1
            domain_sources[block.domain].add(block.source_id)
            used_sources.add(block.source_id)
            token_total += block.estimated_tokens

        if len(used_sources) < self.min_distinct_sources and blocks:
            warnings.append(
                f"min_distinct_sources_not_met: requested={self.min_distinct_sources}, selected={len(used_sources)}"
            )
        return BudgetAllocation(selected, discarded, warnings)

    @staticmethod
    def _diversified_order(blocks: list[EvidenceBlock]) -> list[EvidenceBlock]:
        remaining = sorted(blocks, key=_block_sort_key)
        ordered: list[EvidenceBlock] = []
        last_domain = ""
        while remaining:
            index = 0
            for candidate_index, block in enumerate(remaining):
                if block.domain != last_domain:
                    index = candidate_index
                    break
            block = remaining.pop(index)
            ordered.append(block)
            last_domain = block.domain
        return ordered


def _block_sort_key(block: EvidenceBlock) -> tuple[int, float, str, str]:
    rank = block.final_rank if block.final_rank is not None else 10_000
    score = block.retrieval_score if block.retrieval_score is not None else 0.0
    return (rank, -score, block.domain, block.chunk_id)


def _discard(block: EvidenceBlock, reason: str, detail: str) -> DiscardRecord:
    return DiscardRecord(
        source_id=block.source_id,
        chunk_id=block.chunk_id,
        reason=reason,
        detail=detail,
        original_rank=block.final_rank,
        estimated_tokens=block.estimated_tokens,
    )
