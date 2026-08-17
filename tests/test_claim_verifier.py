from __future__ import annotations

from pathlib import Path
from typing import Any

from eval.claim_verifier import ClaimVerifier, classify_high_risk_claim, extract_report_claims
from main import strip_illegal_citations, validate_report_citations_text


class FakeVerifierLLM:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls = 0
        self.prompts: list[str] = []

    def generate_json(self, prompt: str, default: Any, system_prompt: str | None = None) -> Any:
        self.calls += 1
        self.prompts.append(prompt)
        return self.response


def _block(source_id: str, text: str, chunk_id: str | None = None) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "chunk_id": chunk_id or f"{source_id}-C1",
        "chunk_ids": [chunk_id or f"{source_id}-C1"],
        "selected_text": text,
    }


def _response(status: str, reason: str = "fixture verdict") -> dict[str, Any]:
    return {"claims": [{"claim_id": "C1", "support_status": status, "reason": reason}]}


def test_supported_cited_claim_uses_mapped_evidence() -> None:
    llm = FakeVerifierLLM(_response("SUPPORTED"))
    result = ClaimVerifier(llm).audit(
        "某报告显示 57% 的企业已经部署 Agent。[S1]",
        ["S1"],
        [_block("S1", "调查显示，57% 的企业已经部署多步工作流 Agent。")],
    )

    assert result["claim_audits"][0]["support_status"] == "SUPPORTED"
    assert result["claim_audits"][0]["evidence_source_ids"] == ["S1"]
    assert result["claim_validation_passed"] is True
    assert llm.calls == 1


def test_legal_citation_with_unrelated_evidence_is_unsupported() -> None:
    llm = FakeVerifierLLM(_response("UNSUPPORTED", "Evidence does not mention the legal obligation."))
    report = "EU AI Act 第 9-15 条要求部署者完成年度审计。[S1]"

    assert validate_report_citations_text(report, ["S1"])["citation_validation_passed"] is True
    result = ClaimVerifier(llm).audit(report, ["S1"], [_block("S1", "企业应建立一般风险管理流程。")])

    assert result["claim_audits"][0]["support_status"] == "UNSUPPORTED"
    assert result["claim_validation_passed"] is False


def test_uncited_eu_ai_act_articles_are_high_risk() -> None:
    llm = FakeVerifierLLM({})
    result = ClaimVerifier(llm).audit("EU AI Act 第 9-15 条要求企业完成模型登记。", ["S1"], [])

    assert result["claim_audits"][0]["support_status"] == "UNCITED_HIGH_RISK"
    assert result["claim_audits"][0]["claim_type"] == "regulation"
    assert llm.calls == 0


def test_uncited_report_percentage_is_high_risk() -> None:
    llm = FakeVerifierLLM({})
    result = ClaimVerifier(llm).audit("某报告显示 57% 企业已经部署 AI Agent。", [], [])

    assert result["claim_audits"][0]["support_status"] == "UNCITED_HIGH_RISK"
    assert result["claim_validation_passed"] is False


def test_uncited_year_prediction_is_high_risk() -> None:
    result = ClaimVerifier(FakeVerifierLLM({})).audit("预计 2026 年企业将大规模部署 AI Agent。", [], [])

    assert result["claim_audits"][0]["support_status"] == "UNCITED_HIGH_RISK"
    assert result["claim_audits"][0]["claim_type"] == "numeric_or_temporal_statistic"


def test_plain_recommendation_is_not_high_risk() -> None:
    high_risk, claim_type = classify_high_risk_claim("企业应建立权限治理机制。")
    result = ClaimVerifier(FakeVerifierLLM({})).audit("企业应建立权限治理机制。", [], [])

    assert high_risk is False
    assert claim_type == "not_applicable"
    assert result["high_risk_claim_count"] == 0
    assert result["claim_validation_passed"] is True


def test_deployment_recommendation_is_not_misclassified_as_company_case() -> None:
    high_risk, _ = classify_high_risk_claim("企业应部署权限隔离和审计机制。")

    assert high_risk is False


def test_named_company_deployment_statement_is_high_risk() -> None:
    high_risk, claim_type = classify_high_risk_claim("Microsoft 已部署智能体并发生数据泄露事故。")

    assert high_risk is True
    assert claim_type == "organization_case"


def test_numeric_claim_with_supporting_evidence_is_supported() -> None:
    result = ClaimVerifier(FakeVerifierLLM(_response("SUPPORTED"))).audit(
        "IBM 报告显示 AI 支出占比从 12% 增长到 20%。[S2]",
        ["S2"],
        [_block("S2", "IBM 的研究显示，AI 投资占 IT 支出比例将从 12% 增长到 20%。")],
    )

    assert result["claim_audits"][0]["support_status"] == "SUPPORTED"


def test_original_citation_validator_still_rejects_illegal_grouped_id() -> None:
    result = validate_report_citations_text("发现由证据支持。[S1,S9]", ["S1"])

    assert result["report_citations"] == ["S1", "S9"]
    assert result["illegal_citations"] == ["S9"]
    assert result["citation_validation_passed"] is False


def test_illegal_grouped_citation_is_removed_without_dropping_legal_id() -> None:
    report = strip_illegal_citations("发现由证据支持。[S1,S9]", ["S9"], [])

    assert "[S1]" in report
    assert "[S9]" not in report


def test_refiner_prompt_contains_no_evidence_guard() -> None:
    prompt = (Path(__file__).resolve().parents[1] / "prompts" / "blue_agent_prompt.txt").read_text(
        encoding="utf-8"
    )

    assert "NO EVIDENCE -> REMOVE / WEAKEN / QUALIFY" in prompt
    assert "禁止使用模型自身记忆补充证据" in prompt
    assert "禁止新增 EvidenceBlocks 中不存在的法规条款" in prompt


def test_post_refine_audit_flags_new_unsupported_legal_claim() -> None:
    revised_report = "建议建立权限治理。\n\n香港 PCPD 文件规定企业必须每年开展模型审计。"
    result = ClaimVerifier(FakeVerifierLLM({})).audit(revised_report, [], [])

    assert result["claim_validation_passed"] is False
    assert result["claim_audits"][0]["support_status"] == "UNCITED_HIGH_RISK"


def test_multiple_citation_formats_map_multiple_evidence_blocks() -> None:
    llm = FakeVerifierLLM(_response("SUPPORTED"))
    result = ClaimVerifier(llm).audit(
        "研究显示部署率达到 57%。[S1,S3]",
        ["S1", "S3"],
        [_block("S1", "研究显示部署率达到 57%。"), _block("S3", "补充样本也记录了 57%。")],
    )

    assert result["claim_audits"][0]["citation_ids"] == ["S1", "S3"]
    assert result["claim_audits"][0]["evidence_source_ids"] == ["S1", "S3"]
    assert "S1" in llm.prompts[0] and "S3" in llm.prompts[0]


def test_invalid_verifier_response_falls_back_to_unsupported() -> None:
    result = ClaimVerifier(FakeVerifierLLM({"unexpected": []})).audit(
        "某报告显示 57% 企业已经部署 Agent。[S1]",
        ["S1"],
        [_block("S1", "57% 的企业已经部署 Agent。")],
    )

    assert result["claim_audits"][0]["support_status"] == "UNSUPPORTED"
    assert result["claim_validation_passed"] is False


def test_separate_adjacent_citations_are_associated_with_one_claim() -> None:
    claims = extract_report_claims("2026 年部署率预计达到 40%。[S1][S3]")

    assert claims[0].citation_ids == ["S1", "S3"]
