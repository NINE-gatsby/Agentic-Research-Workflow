from __future__ import annotations

import json
from pathlib import Path

from context import ContextConfig, ContextManager
from main import _runtime_profile_defaults, validate_report_citations_text
from scripts.cleanup_validation_artifacts import is_allowed_artifact_path, is_deletable_collection, ROOT
from scripts.validate_report_citations import validate_run


def test_runtime_profile_defaults_are_explicit() -> None:
    mock = _runtime_profile_defaults("mock")
    server = _runtime_profile_defaults("server-native")

    assert mock["vector_store"] == "none"
    assert server["vector_store"] == "qdrant"
    assert server["qdrant_mode"] == "server"
    assert server["qdrant_url"] == "http://127.0.0.1:6333"
    assert server["sparse_backend"] == "qdrant_bm25"


def test_validation_ignores_reference_section_citations() -> None:
    report = "Body has no citation.\n\n## 参考来源\n\n- [S1] Source - https://example.com"
    result = validate_report_citations_text(report, [])

    assert result["report_citations"] == []
    assert result["citation_validation_passed"] is True


def test_validate_report_citations_script_uses_explicit_run_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    (run_dir / "report.md").write_text("Finding [S1].\n\n## 参考来源\n\n- [S1] Source", encoding="utf-8")
    (run_dir / "run_summary.json").write_text(
        json.dumps({"synthesizer_used_source_ids": ["S1"]}, ensure_ascii=False),
        encoding="utf-8",
    )

    result = validate_run(run_dir)

    assert result["citation_validation_passed"] is True
    assert (run_dir / "citation_validation.json").exists()


def test_cleanup_script_whitelists_only_validation_artifacts() -> None:
    assert is_allowed_artifact_path(ROOT / "outputs" / "logs") is True
    assert is_allowed_artifact_path(ROOT / ".pytest_tmp123") is True
    assert is_allowed_artifact_path(ROOT / "agents") is False
    assert is_allowed_artifact_path(ROOT / "data" / "qdrant") is False
    assert is_deletable_collection("stage3_validation_20260622") is True
    assert is_deletable_collection("research_evidence") is False


def test_context_manager_invalid_metadata_keeps_candidate_identity() -> None:
    manager = ContextManager(
        ContextConfig(
            enabled=True,
            reserved_prompt_tokens=0,
            reserved_output_tokens=0,
            researcher_context_budget=100,
            token_counter="heuristic",
        )
    )
    package = manager.build_context(
        query="agent workflow",
        task=type("Task", (), {"id": "task_1", "objective": "agent workflow", "expected_output": "summary"})(),
        candidates=[
            {
                "source_id": "S1",
                "chunk_id": "S1-C1",
                "text": "Agent workflow evidence.",
                "title": "Source",
                "url": "https://example.com/a",
                "payload": {"run_id": "old_run", "task_id": "task_1", "run_task_key": "old_run::task_1"},
            }
        ],
        token_budget=100,
        mode="researcher",
        run_id="new_run",
    )

    assert package.evidence_insufficient is True
    assert package.discarded_items[0].source_id == "S1"
    assert package.discarded_items[0].chunk_id == "S1-C1"
    assert "run_id mismatch" in package.discarded_items[0].detail
