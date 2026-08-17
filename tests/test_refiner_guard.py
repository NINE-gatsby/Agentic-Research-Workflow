from __future__ import annotations

import asyncio
from typing import Any

import main as main_module
from agents.blue_agent import BlueAgent
from agents.red_agent import RedAgent
from eval.claim_verifier import ClaimScope, ClaimVerifier, classify_claim_scope
from eval.refiner_guard import evaluate_refiner_candidate, high_risk_delta
from retrieval.citation_formatter import CitationFormatter


class FakeVerifierLLM:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls = 0

    def generate_json(self, prompt: str, default: Any, system_prompt: str | None = None) -> Any:
        self.calls += 1
        return self.response


def _block(source_id: str = "S1", text: str = "57% 的企业已经部署 Agent。") -> dict[str, Any]:
    return {
        "source_id": source_id,
        "chunk_ids": [f"{source_id}-C1"],
        "selected_text": text,
    }


def _guard(pre: str, post: str, *, allowed: list[str] | None = None, blocks=None):
    return evaluate_refiner_candidate(
        pre,
        post,
        allowed or [],
        blocks or [],
        round_index=1,
    )


def test_guard_rejects_new_uncited_eu_ai_act_article() -> None:
    result = _guard("企业应建立风险管理机制。", "企业应建立风险管理机制。\nEU AI Act 第 9 条要求年度审计。")

    assert result.accepted is False
    assert result.blocking_reasons == ["ADDED_UNCITED_HIGH_RISK"]


def test_guard_rejects_new_uncited_percentage() -> None:
    result = _guard("原始报告。", "原始报告。\n57% 的企业已经部署 AI Agent。")

    assert result.accepted is False
    assert result.added_uncited_high_risk_claims


def test_guard_rejects_new_uncited_named_company_incident() -> None:
    result = _guard("原始报告。", "原始报告。\nMicrosoft 部署 Agent 后发生数据泄露事故。")

    assert result.accepted is False


def test_guard_accepts_mapped_legal_citation_but_verifier_still_decides_support() -> None:
    report = "原始报告。\n某报告显示 57% 的企业已经部署 Agent。[S1]"
    guard = _guard("原始报告。", report, allowed=["S1"], blocks=[_block()])
    verifier_llm = FakeVerifierLLM(
        {
            "claims": [
                {
                    "claim_id": "C1",
                    "support_status": "UNSUPPORTED",
                    "reason": "Evidence does not entail the claim.",
                }
            ]
        }
    )
    validation = ClaimVerifier(verifier_llm).audit(report, ["S1"], [_block()])

    assert guard.accepted is True
    assert validation["claim_validation_passed"] is False
    assert verifier_llm.calls == 1


def test_guard_rejects_new_invalid_citation() -> None:
    result = _guard(
        "原始报告。",
        "原始报告。\n某报告显示 57% 的企业已经部署 Agent。[S999]",
        allowed=["S1"],
        blocks=[_block()],
    )

    assert result.accepted is False
    assert "INVALID_CITATION_ID" in result.blocking_reasons


def test_evidence_limitation_with_duration_is_non_blocking() -> None:
    statement = "现有证据不足以确认日志必须保留 180 天。"
    result = _guard("原始报告。", f"原始报告。\n{statement}")
    validation = ClaimVerifier(FakeVerifierLLM({})).audit(statement, [], [])

    assert classify_claim_scope(statement) is ClaimScope.EVIDENCE_LIMITATION
    assert result.accepted is True
    assert result.added_high_risk_claims
    assert validation["status_counts"]["NOT_APPLICABLE"] == 1


def test_weak_qualifier_does_not_create_disclaimer_exemption() -> None:
    statement = "企业通常需要保留日志 180 天。"
    result = _guard("原始报告。", f"原始报告。\n{statement}")

    assert classify_claim_scope(statement) is ClaimScope.CONTENT
    assert result.accepted is False


class AlwaysHighRed:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    async def review(self, report: str, question: str = "") -> dict[str, Any]:
        self.inputs.append(report)
        return {"issues": [{"severity": "high", "problem": "fixture"}]}


class SequenceBlue:
    def __init__(self, candidates: list[str]) -> None:
        self.candidates = candidates
        self.inputs: list[str] = []

    async def repair(self, report: str, issues: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        self.inputs.append(report)
        index = len(self.inputs) - 1
        return {
            "actions": [{"action": "MODIFY", "round": index + 1}],
            "revised_report": self.candidates[index],
        }


def test_round_one_accept_round_two_reject_keeps_round_one_report() -> None:
    original = "原始报告。"
    round_one = f"{original}\n某报告显示 57% 的企业已经部署 Agent。[S1]"
    round_two = f"{round_one}\nEU AI Act 第 9 条要求年度审计。"
    red = AlwaysHighRed()
    blue = SequenceBlue([round_one, round_two])

    final_report, _, actions, guard = asyncio.run(
        main_module._run_refiner_rounds(
            report=original,
            question="Q",
            red_agent=red,
            blue_agent=blue,
            allowed_source_ids=["S1"],
            evidence_blocks=[_block()],
        )
    )

    assert final_report == round_one
    assert len(actions) == 1
    assert [item["decision"] for item in guard["rounds"]] == [
        "ACCEPT",
        "REJECTED_UNSAFE_REWRITE",
    ]


def test_rejected_round_is_not_used_as_next_round_input() -> None:
    original = "原始报告。"
    unsafe = f"{original}\nEU AI Act 第 9 条要求年度审计。"
    safe = f"{original}\n企业应建立最小权限机制。"
    blue = SequenceBlue([unsafe, safe])

    final_report, _, actions, _ = asyncio.run(
        main_module._run_refiner_rounds(
            report=original,
            question="Q",
            red_agent=AlwaysHighRed(),
            blue_agent=blue,
            allowed_source_ids=[],
            evidence_blocks=[],
        )
    )

    assert blue.inputs == [original, original]
    assert final_report == safe
    assert actions == [{"action": "MODIFY", "round": 2}]


def test_citation_formatter_rebuilds_authoritative_reference_metadata() -> None:
    candidate = "报告正文。\n\n## 参考来源\n\n- [S1] Fake - https://fake.example (retrieved_at=1900-01-01)"
    sources = [
        {
            "source_id": "S1",
            "title": "Authoritative title",
            "url": "https://source.example/a",
            "published_at": "2026-01-02",
            "retrieved_at": "2026-08-17T00:00:00+00:00",
        }
    ]

    report = CitationFormatter.ensure_reference_section(candidate, sources)

    assert "1900-01-01" not in report
    assert "https://fake.example" not in report
    assert "Authoritative title" in report
    assert "2026-08-17T00:00:00+00:00" in report


def test_source_metadata_claim_does_not_use_body_entailment_verifier() -> None:
    statement = "S7 是商业博客，文章报告显示 88% 的企业已经部署 Agent。[S7]"
    llm = FakeVerifierLLM({})
    result = ClaimVerifier(llm).audit(statement, ["S7"], [_block("S7", "unrelated body")])

    assert result["claim_audits"][0]["claim_scope"] == "SOURCE_METADATA"
    assert result["claim_audits"][0]["support_status"] == "NOT_APPLICABLE"
    assert llm.calls == 0


def test_corpus_limitation_is_non_blocking() -> None:
    statement = "当前证据库未包含能够证明 2026 年 57% 企业部署 Agent 的材料。"
    result = _guard("原始报告。", f"原始报告。\n{statement}")
    validation = ClaimVerifier(FakeVerifierLLM({})).audit(statement, [], [])

    assert classify_claim_scope(statement) is ClaimScope.CORPUS_AVAILABILITY
    assert result.accepted is True
    assert validation["status_counts"]["NOT_APPLICABLE"] == 1


def test_plain_recommendation_is_non_blocking() -> None:
    result = _guard("原始报告。", "原始报告。\n企业应建立最小权限和审计机制。")

    assert result.accepted is True
    assert result.added_high_risk_claims == []


def test_markdown_and_citation_placement_do_not_create_new_claim() -> None:
    pre = "某报告显示 57% 的企业已经部署 Agent。[S1]"
    post = "[S1] **某报告显示 57% 的企业已经部署 Agent。**"
    delta = high_risk_delta(pre, post)

    assert delta.added == []
    assert delta.removed == []
    assert len(delta.retained) == 1


def test_rejected_candidate_still_reaches_final_claim_verifier(monkeypatch) -> None:
    audit_reports: list[str] = []

    async def always_high(self, report: str, question: str = "") -> dict[str, Any]:
        return {"issues": [{"severity": "high", "problem": "fixture"}]}

    async def unsafe_repair(self, report: str, issues, **kwargs: Any) -> dict[str, Any]:
        body, references = main_module._split_reference_section(report)
        return {
            "actions": [{"action": "ADD"}],
            "revised_report": f"{body}\nEU AI Act 第 9 条要求年度审计。\n\n{references}",
        }

    def audit(self, report: str, allowed_source_ids, evidence_blocks) -> dict[str, Any]:
        audit_reports.append(report)
        return {
            "claim_audits": [],
            "high_risk_claim_count": 0,
            "verifier_call_count": 0,
            "status_counts": {},
            "claim_validation_passed": True,
        }

    monkeypatch.setattr(RedAgent, "review", always_high)
    monkeypatch.setattr(BlueAgent, "repair", unsafe_repair)
    monkeypatch.setattr(ClaimVerifier, "audit", audit)

    result = asyncio.run(
        main_module.run_pipeline(
            question="Analyze a mock workflow",
            provider="mock",
            enable_web_search=False,
            enable_memory=False,
            save_outputs=False,
        )
    )

    assert len(audit_reports) == 1
    assert "EU AI Act 第 9 条" not in audit_reports[0]
    assert result["refiner_guard"]["rounds"][0]["decision"] == "REJECTED_UNSAFE_REWRITE"
    assert result["faithfulness_validation"]["faithfulness_validation_passed"] is True
