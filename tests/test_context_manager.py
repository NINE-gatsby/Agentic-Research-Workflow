from __future__ import annotations

import asyncio
import hashlib
from types import SimpleNamespace

import pytest

from agents.synthesizer import SynthesizerAgent
from context import ContextConfig, ContextManager, ContextPackage
from context.deduplicator import normalize_text
from context.models import DiscardRecord, EvidenceBlock
from llm import LLMClient
from retrieval.evidence import EvidenceChunk


def _task(objective: str = "analyze risks") -> SimpleNamespace:
    return SimpleNamespace(
        id="task_1",
        title="Task",
        objective=objective,
        expected_output="Evidence summary",
    )


def _chunk(
    source_id: str,
    chunk_id: str,
    text: str,
    *,
    url: str | None = None,
    title: str = "Source",
    position: int = 1,
    domain: str = "example.com",
    content_hash: str = "",
    final_rank: int | None = 1,
    dense_rank: int | None = None,
    bm25_rank: int | None = None,
    rrf_score: float | None = 0.03,
    rerank_score: float | None = None,
    run_id: str | None = "run_1",
    task_id: str | None = "task_1",
    content_origin: str | None = "direct_fetch",
) -> dict[str, object]:
    url = url or f"https://{domain}/{source_id}/{chunk_id}"
    payload: dict[str, object] = {
        "domain": domain,
        "content_hash": content_hash,
        "memory_type": "raw_evidence",
        "source_type": "web",
        "verification_status": "unverified",
    }
    if run_id is not None:
        payload["run_id"] = run_id
    if task_id is not None:
        payload["task_id"] = task_id
    if run_id is not None and task_id is not None:
        payload["run_task_key"] = f"{run_id}::{task_id}"
    if content_origin is not None:
        payload["content_origin"] = content_origin
    return {
        "source_id": source_id,
        "chunk_id": chunk_id,
        "title": title,
        "url": url,
        "text": text,
        "position": position,
        "final_rank": final_rank,
        "dense_rank": dense_rank,
        "bm25_rank": bm25_rank,
        "rrf_score": rrf_score,
        "rerank_score": rerank_score,
        "payload": payload,
        "published_at": "2026-01-01",
        "retrieved_at": "2026-01-02T00:00:00+00:00",
    }


def _manager(**overrides: object) -> ContextManager:
    config = ContextConfig(
        enabled=True,
        reserved_prompt_tokens=0,
        reserved_output_tokens=0,
        researcher_context_budget=overrides.pop("researcher_context_budget", 120),
        synthesizer_context_budget=overrides.pop("synthesizer_context_budget", 180),
        candidate_top_k=overrides.pop("candidate_top_k", 12),
        max_chunks_per_source=overrides.pop("max_chunks_per_source", 2),
        max_sources_per_domain=overrides.pop("max_sources_per_domain", 2),
        min_distinct_sources=overrides.pop("min_distinct_sources", 1),
        max_total_sources=overrides.pop("max_total_sources", 8),
        near_duplicate_threshold=overrides.pop("near_duplicate_threshold", 0.88),
        keep_neighbor_sentences=overrides.pop("keep_neighbor_sentences", True),
        token_counter="heuristic",
        model_name=None,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return ContextManager(config)


def test_context_package_serializes_round_trip() -> None:
    package = _manager().build_context(
        query="agent workflow risk",
        task=_task(),
        candidates=[_chunk("S1", "S1-C1", "Agent workflows have orchestration risk.")],
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    restored = ContextPackage.from_dict(package.to_dict())

    assert restored.used_source_ids == ["S1"]
    assert restored.evidence_blocks[0].chunk_id == "S1-C1"


def test_discard_record_rejects_unknown_reason() -> None:
    try:
        DiscardRecord(source_id="S1", chunk_id="S1-C1", reason="bad_reason", detail="")
    except ValueError as exc:
        assert "Unsupported discard reason" in str(exc)
    else:  # pragma: no cover - defensive.
        raise AssertionError("DiscardRecord accepted an invalid reason")


def test_empty_candidates_return_evidence_insufficient() -> None:
    package = _manager().build_context(
        query="missing",
        task=_task(),
        candidates=[],
        token_budget=100,
        mode="researcher",
        run_id="run_1",
    )

    assert package.evidence_insufficient is True
    assert package.used_source_ids == []


def test_duplicate_url_and_content_hash_are_discarded() -> None:
    candidates = [
        _chunk("S1", "S1-C1", "Agent workflow evidence one.", url="https://example.com/a?utm_source=x", content_hash="h1"),
        _chunk("S1", "S1-C1", "Agent workflow evidence one.", url="https://example.com/a#section", content_hash="h1", final_rank=2),
        _chunk("S3", "S3-C1", "Repeated content.", url="https://example.org/b", content_hash="same", final_rank=3),
        _chunk("S4", "S4-C1", "Repeated content.", url="https://example.net/c", content_hash="same", final_rank=4),
    ]

    package = _manager().build_context(
        query="agent workflow",
        task=_task(),
        candidates=candidates,
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    reasons = package.discarded_reasons
    assert reasons.get("duplicate_url", 0) >= 1
    assert reasons.get("duplicate_hash", 0) >= 1


def test_near_duplicate_does_not_remove_opposite_negation() -> None:
    candidates = [
        _chunk("S1", "S1-C1", "该方法适用于高并发场景。", domain="a.example"),
        _chunk("S2", "S2-C1", "该方法不适用于高并发场景。", domain="b.example", final_rank=2),
    ]

    package = _manager(near_duplicate_threshold=0.70).build_context(
        query="高并发 适用 风险",
        task=_task("analyze applicability"),
        candidates=candidates,
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    assert set(package.used_source_ids) == {"S1", "S2"}
    selected = "\n".join(block.selected_text for block in package.evidence_blocks)
    assert "不适用于高并发场景" in selected


def test_adjacent_chunks_merge_without_losing_chunk_ids() -> None:
    candidates = [
        _chunk(
            "S1",
            "S1-C1",
            "First sentence about agent workflow.",
            position=1,
            url="https://example.com/report",
        ),
        _chunk(
            "S1",
            "S1-C2",
            "Second sentence about risk controls.",
            position=2,
            final_rank=2,
            url="https://example.com/report",
        ),
    ]

    package = _manager().build_context(
        query="agent workflow risk controls",
        task=_task(),
        candidates=candidates,
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    assert package.evidence_blocks[0].chunk_ids == ["S1-C1", "S1-C2"]
    assert "S1-C2" in package.used_chunk_ids


def test_query_aware_selector_keeps_important_tail_sentence() -> None:
    text = (
        "This page starts with generic market background. "
        "It lists unrelated implementation notes. "
        "The important SLA risk is that audit logs must be retained for 180 days."
    )

    package = _manager(keep_neighbor_sentences=False).build_context(
        query="audit logs retained 180 days",
        task=_task("find retention requirement"),
        candidates=[_chunk("S1", "S1-C1", text)],
        token_budget=80,
        mode="researcher",
        run_id="run_1",
    )

    assert "180 days" in package.evidence_blocks[0].selected_text


def test_different_task_objectives_select_different_sentences() -> None:
    text = "The workflow improves report drafting speed. The workflow also introduces compliance risk."
    manager = _manager(keep_neighbor_sentences=False)

    speed = manager.build_context(
        query="agent workflow",
        task=_task("analyze speed improvement"),
        candidates=[_chunk("S1", "S1-C1", text)],
        token_budget=80,
        mode="researcher",
        run_id="run_1",
    )
    risk = manager.build_context(
        query="agent workflow",
        task=_task("analyze compliance risk"),
        candidates=[_chunk("S1", "S1-C1", text)],
        token_budget=80,
        mode="researcher",
        run_id="run_1",
    )

    assert speed.evidence_blocks[0].selected_text != risk.evidence_blocks[0].selected_text


def test_selected_sentences_are_from_original_text() -> None:
    text = "Agent orchestration needs task state. Citations must keep source ids."
    package = _manager().build_context(
        query="citations source ids",
        task=_task(),
        candidates=[_chunk("S1", "S1-C1", text)],
        token_budget=80,
        mode="researcher",
        run_id="run_1",
    )

    for sentence in package.evidence_blocks[0].selected_sentences:
        assert sentence in text


def test_negation_number_date_and_version_are_preserved() -> None:
    text = "在 2026-06-20，模型 v1.2.3 的准确率未提升 20%，因此不适用于高并发场景。"
    package = _manager().build_context(
        query="准确率 20% 高并发",
        task=_task("check limitations"),
        candidates=[_chunk("S1", "S1-C1", text)],
        token_budget=100,
        mode="researcher",
        run_id="run_1",
    )
    selected = package.evidence_blocks[0].selected_text

    assert "未提升 20%" in selected
    assert "不适用于高并发场景" in selected
    assert "2026-06-20" in selected
    assert "v1.2.3" in selected


def test_token_budget_discards_low_ranked_evidence() -> None:
    candidates = [
        _chunk("S1", "S1-C1", "Critical risk evidence.", final_rank=1, domain="a.example"),
        _chunk("S2", "S2-C1", "Low ranked background evidence.", final_rank=9, domain="b.example"),
    ]

    package = _manager(researcher_context_budget=8).build_context(
        query="critical risk",
        task=_task(),
        candidates=candidates,
        token_budget=8,
        mode="researcher",
        run_id="run_1",
    )

    assert package.selected_token_count <= package.available_evidence_tokens
    assert "S1" in package.used_source_ids
    assert package.discarded_reasons.get("token_budget_exceeded", 0) >= 1


def test_source_and_domain_limits_are_enforced() -> None:
    candidates = [
        _chunk("S1", "S1-C1", "Evidence one.", domain="same.example", final_rank=1),
        _chunk("S2", "S2-C1", "Evidence two.", domain="same.example", final_rank=2),
        _chunk("S3", "S3-C1", "Evidence three.", domain="same.example", final_rank=3),
    ]

    package = _manager(max_sources_per_domain=1, max_total_sources=3).build_context(
        query="evidence",
        task=_task(),
        candidates=candidates,
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    assert package.selected_source_count == 1
    assert package.discarded_reasons.get("domain_limit_exceeded", 0) >= 1


def test_synthesizer_filters_sources_not_in_final_context() -> None:
    block = EvidenceBlock(
        source_id="S1",
        chunk_id="S1-C1",
        title="Used",
        url="https://example.com/used",
        domain="example.com",
        published_at=None,
        retrieved_at="2026-01-01T00:00:00+00:00",
        content_origin="direct_fetch",
        original_text="Used evidence sentence.",
        selected_text="Used evidence sentence.",
        selected_sentences=["Used evidence sentence."],
        retrieval_score=1.0,
        dense_rank=1,
        bm25_rank=1,
        rrf_score=0.03,
        rerank_score=None,
        final_rank=1,
        estimated_tokens=4,
        selection_reasons=["high_retrieval_rank"],
        protected_facts=[],
        context_order=1,
        run_id="run_1",
        task_id="task_1",
    )
    package = _manager().build_context(
        query="used evidence",
        task=_task(),
        candidates=[block],
        token_budget=80,
        mode="researcher",
        run_id="run_1",
    )
    task_results = [
        {
            "task": {"id": "task_1", "title": "Task"},
            "result": {
                "summary": "Summary",
                "key_points": ["Point"],
                "used_source_ids": ["S1", "S2"],
                "used_chunk_ids": ["S1-C1", "S2-C1"],
                "evidence_quotes": [
                    {"source_id": "S1", "chunk_id": "S1-C1", "quote": "Used evidence sentence."},
                    {"source_id": "S2", "chunk_id": "S2-C1", "quote": "Discarded evidence."},
                ],
                "web_sources": [
                    {"source_id": "S1", "title": "Used", "url": "https://example.com/used"},
                    {"source_id": "S2", "title": "Discarded", "url": "https://example.com/discarded"},
                ],
                "context_package": package.to_dict(),
            },
        }
    ]

    report = asyncio.run(SynthesizerAgent(LLMClient(provider="mock"), context_config=_manager().config).run("Question", task_results, []))

    assert "[S1]" in report
    assert "[S2]" not in report
    assert "https://example.com/discarded" not in report

def test_same_url_same_text_is_deduplicated() -> None:
    package = _manager().build_context(
        query="agent evidence",
        task=_task(),
        candidates=[
            _chunk("S1", "S1-C1", "Identical evidence.", url="https://example.com/report"),
            _chunk("S1", "S1-C2", "Identical evidence.", url="https://example.com/report", position=2),
        ],
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    assert package.selected_block_count == 1
    assert package.discarded_reasons.get("duplicate_hash", 0) >= 1


def test_same_url_complementary_adjacent_chunks_are_preserved_and_merged() -> None:
    package = _manager().build_context(
        query="architecture risk",
        task=_task(),
        candidates=[
            _chunk("S1", "S1-C1", "Architecture evidence.", url="https://example.com/report", position=1),
            _chunk("S1", "S1-C2", "Risk control evidence.", url="https://example.com/report", position=2),
        ],
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    assert package.selected_block_count == 1
    assert package.evidence_blocks[0].chunk_ids == ["S1-C1", "S1-C2"]
    assert package.discarded_reasons.get("adjacent_chunk_merged", 0) == 1


def test_adjacent_overlapping_chunks_bypass_near_duplicate_until_merge() -> None:
    package = _manager(near_duplicate_threshold=0.60).build_context(
        query="agent workflow audit controls",
        task=_task(),
        candidates=[
            _chunk(
                "S1",
                "S1-C1",
                "Agent workflow audit controls require retained logs and access review.",
                url="https://example.com/report",
                position=1,
            ),
            _chunk(
                "S1",
                "S1-C2",
                "Agent workflow audit controls require retained logs and quarterly access review.",
                url="https://example.com/report",
                position=2,
            ),
        ],
        token_budget=160,
        mode="researcher",
        run_id="run_1",
    )

    assert package.discarded_reasons.get("near_duplicate", 0) == 0
    assert package.evidence_blocks[0].chunk_ids == ["S1-C1", "S1-C2"]


def test_cross_url_identical_text_is_still_deduplicated() -> None:
    package = _manager().build_context(
        query="mirrored evidence",
        task=_task(),
        candidates=[
            _chunk("S1", "S1-C1", "Mirrored evidence.", url="https://one.example/report"),
            _chunk("S2", "S2-C1", "Mirrored evidence.", url="https://two.example/report", final_rank=2),
        ],
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    assert package.selected_block_count == 1
    assert package.discarded_reasons.get("duplicate_hash", 0) >= 1


@pytest.mark.parametrize(
    ("right_overrides", "case_name"),
    [
        ({"run_id": "run_2"}, "run_id"),
        ({"task_id": "task_2"}, "task_id"),
        ({"url": "https://other.example/report"}, "url"),
        ({"content_origin": "tavily_extract"}, "content_origin"),
        ({"run_id": None}, "one_sided_run_id"),
        ({"content_origin": ""}, "one_sided_content_origin"),
    ],
)
def test_incompatible_adjacent_metadata_does_not_merge(
    right_overrides: dict[str, object],
    case_name: str,
) -> None:
    base = {
        "url": "https://example.com/report",
        "run_id": "run_1",
        "task_id": "task_1",
        "content_origin": "direct_fetch",
    }
    right = dict(base)
    right.update(right_overrides)
    package = _manager().build_context(
        query=f"compatibility {case_name}",
        task=None,
        candidates=[
            _chunk("S1", "S1-C1", "First compatible sentence.", position=1, **base),
            _chunk("S1", "S1-C2", "Second candidate sentence.", position=2, **right),
        ],
        token_budget=160,
        mode="synthesizer",
        run_id=None,
    )

    assert package.selected_block_count == 2
    assert package.discarded_reasons.get("adjacent_chunk_merged", 0) == 0


def test_empty_run_task_evidence_chunk_fallback_can_merge() -> None:
    chunks = [
        EvidenceChunk(
            chunk_id="S1-C1",
            source_id="S1",
            text="Fallback first sentence.",
            position=1,
            title="Fallback",
            url="https://example.com/fallback",
            published_at=None,
            retrieved_at="2026-01-02T00:00:00+00:00",
        ),
        EvidenceChunk(
            chunk_id="S1-C2",
            source_id="S1",
            text="Fallback second sentence.",
            position=2,
            title="Fallback",
            url="https://example.com/fallback",
            published_at=None,
            retrieved_at="2026-01-02T00:00:00+00:00",
        ),
    ]

    package = _manager().build_context(
        query="fallback evidence",
        task=None,
        candidates=chunks,
        token_budget=120,
        mode="synthesizer",
        run_id=None,
    )

    assert package.selected_block_count == 1
    assert package.used_chunk_ids == ["S1-C1", "S1-C2"]


def test_second_context_build_preserves_original_merged_chunk_ids() -> None:
    manager = _manager()
    first = manager.build_context(
        query="agent workflow risk",
        task=_task(),
        candidates=[
            _chunk("S1", "S1-C1", "Agent workflow evidence.", url="https://example.com/report", position=1),
            _chunk("S1", "S1-C2", "Risk control evidence.", url="https://example.com/report", position=2),
        ],
        token_budget=120,
        mode="researcher",
        run_id="run_1",
    )

    second = manager.build_context(
        query="synthesize agent workflow",
        task=None,
        candidates=first.evidence_blocks,
        token_budget=180,
        mode="synthesizer",
        run_id="run_1",
    )

    assert second.used_chunk_ids == ["S1-C1", "S1-C2"]
    assert "S1-C1+S1-C2" not in second.used_chunk_ids
    assert second.evidence_blocks[0].chunk_ids == ["S1-C1", "S1-C2"]


def test_merge_uses_rank_score_contract_and_keeps_document_order() -> None:
    package = _manager().build_context(
        query="ranked evidence",
        task=_task(),
        candidates=[
            _chunk(
                "S1",
                "S1-C1",
                "Left position text.",
                url="https://example.com/report",
                title="Left title",
                position=1,
                final_rank=4,
                dense_rank=6,
                bm25_rank=5,
                rrf_score=0.02,
                rerank_score=0.20,
            ),
            _chunk(
                "S1",
                "S1-C2",
                "Right position text.",
                url="https://example.com/report",
                title="Right anchor",
                position=2,
                final_rank=1,
                dense_rank=2,
                bm25_rank=3,
                rrf_score=0.05,
                rerank_score=0.90,
            ),
        ],
        token_budget=160,
        mode="researcher",
        run_id="run_1",
    )
    block = package.evidence_blocks[0]

    assert block.original_text == "Left position text.\nRight position text."
    assert block.title == "Right anchor"
    assert block.final_rank == 1
    assert block.dense_rank == 2
    assert block.bm25_rank == 3
    assert block.rrf_score == 0.05
    assert block.rerank_score == 0.90
    assert block.retrieval_score == 0.90


def test_merge_candidate_chunk_and_payload_are_consistent() -> None:
    manager = _manager()
    left_item = _chunk(
        "S1",
        "S1-C1",
        "Left evidence.",
        url="https://example.com/report",
        position=1,
        content_hash="left-hash",
    )
    right_item = _chunk(
        "S1",
        "S1-C2",
        "Right evidence.",
        url="https://example.com/report",
        position=2,
        content_hash="right-hash",
        final_rank=2,
    )
    left, left_error = manager._candidate_from_item(left_item, expected_run_id="run_1", expected_task_id="task_1")
    right, right_error = manager._candidate_from_item(right_item, expected_run_id="run_1", expected_task_id="task_1")
    assert left_error is None and right_error is None
    assert left is not None and right is not None

    merged = manager._merged_candidate(left, right, f"{left.text}\n{right.text}")
    expected_hash = hashlib.sha256(normalize_text(merged.text).encode("utf-8")).hexdigest()

    assert merged.source_id == merged.chunk.source_id == merged.payload["source_id"]
    assert merged.chunk_id == merged.chunk.chunk_id == merged.payload["chunk_id"]
    assert merged.text == merged.chunk.text == merged.payload["text"]
    assert merged.content_hash == merged.payload["content_hash"] == expected_hash
    assert merged.run_id == merged.payload["run_id"] == "run_1"
    assert merged.task_id == merged.payload["task_id"] == "task_1"
    assert merged.payload["merged_from_chunk_ids"] == ["S1-C1", "S1-C2"]
    assert merged.payload["merged_from_content_hashes"] == ["left-hash", "right-hash"]


@pytest.mark.parametrize(
    ("field", "top_value", "payload_value"),
    [
        ("source_id", "S1", "S9"),
        ("chunk_id", "S1-C1", "S1-C9"),
        ("text", "Valid evidence.", "Conflicting evidence."),
        ("run_id", "run_1", "run_2"),
        ("task_id", "task_1", "task_2"),
    ],
)
def test_conflicting_candidate_fields_are_discarded_as_invalid_metadata(
    field: str,
    top_value: str,
    payload_value: str,
) -> None:
    item = _chunk("S1", "S1-C1", "Valid evidence.")
    item[field] = top_value
    payload = item["payload"]
    assert isinstance(payload, dict)
    payload[field] = payload_value

    package = _manager().build_context(
        query="conflict",
        task=None,
        candidates=[item],
        token_budget=80,
        mode="synthesizer",
        run_id=None,
    )

    assert package.evidence_insufficient is True
    assert package.discarded_items[0].reason == "invalid_metadata"
    assert f"Conflicting {field}" in package.discarded_items[0].detail


def test_empty_payload_evidence_chunk_fallback_remains_valid() -> None:
    chunk = EvidenceChunk(
        chunk_id="S1-C1",
        source_id="S1",
        text="Fallback evidence remains valid.",
        position=1,
        title="Fallback",
        url="https://example.com/fallback",
        published_at=None,
        retrieved_at="2026-01-02T00:00:00+00:00",
    )

    package = _manager().build_context(
        query="fallback",
        task=None,
        candidates=[chunk],
        token_budget=80,
        mode="synthesizer",
        run_id=None,
    )

    assert package.evidence_insufficient is False
    assert package.used_chunk_ids == ["S1-C1"]
