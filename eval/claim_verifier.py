from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from llm import LLMClient
from llm.prompt_utils import render_prompt


logger = logging.getLogger(__name__)


REFERENCE_HEADING_RE = re.compile(r"\n##\s+(参考来源|Sources|References)\n", re.IGNORECASE)
CITATION_GROUP_RE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]", re.IGNORECASE)
SENTENCE_RE = re.compile(
    r".+?(?:(?:[。！？!?；;]|(?<!\d)\.(?!\d))(?:\s*\[(?:S\d+(?:\s*,\s*S\d+)*)\])*\s*|$)"
)

PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s*[%％]")
YEAR_RE = re.compile(r"(?:19|20)\d{2}\s*年?")
TEMPORAL_ASSERTION_RE = re.compile(r"(?:预计|预测|将会|将有|将达到|届时|大规模|部署率|发生率|多数)")
ARTICLE_RE = re.compile(
    r"(?:第\s*\d+(?:\s*[-—–至到]\s*\d+)?\s*条|Articles?\s+\d+(?:\s*[-—–]\s*\d+)?)",
    re.IGNORECASE,
)
REGULATION_RE = re.compile(
    r"(?:\bAct\b|\bRegulation\b|法规|条例|办法|规定|法律|法案|监管框架|政策|指引|框架|文件)",
    re.IGNORECASE,
)
ATTRIBUTION_RE = re.compile(
    r"(?:Gartner|IBM|McKinsey|Google|微软|谷歌|研究机构|监管机构|报告|研究|调查|数据显示|资料显示)"
    r".{0,24}(?:指出|显示|发现|预测|称|表明|认为|要求)",
    re.IGNORECASE,
)
STATISTICAL_RE = re.compile(
    r"(?:比例|占比|统计|平均|增长|下降|超过|不足|高达|低于|研究结论|调查结果|数据显示|研究显示|报告显示)"
)
CASE_RE = re.compile(
    r"(?:公司|企业|集团|机构|银行|医院|平台|政府|监管机构).{0,36}"
    r"(?:部署|采用|上线|发生|导致|泄露|事故|失败|成功|处罚|罚款|召回)",
    re.IGNORECASE,
)
NAMED_ORGANIZATION_CASE_RE = re.compile(
    r"(?:\b[A-Z][A-Za-z0-9&.-]{1,}(?:\s+[A-Z][A-Za-z0-9&.-]+){0,3}\b).{0,36}"
    r"(?:部署|采用|上线|发生|导致|泄露|事故|失败|成功|处罚|罚款|召回)",
    re.IGNORECASE,
)
LEGAL_OBLIGATION_RE = re.compile(
    r"(?:要求|规定|必须|应当|禁止|义务|合规).{0,32}(?:企业|组织|提供者|部署者|系统|模型|数据)"
)


class SupportStatus(StrEnum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNCITED_HIGH_RISK = "UNCITED_HIGH_RISK"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ClaimScope(StrEnum):
    CONTENT = "CONTENT"
    EVIDENCE_LIMITATION = "EVIDENCE_LIMITATION"
    SOURCE_METADATA = "SOURCE_METADATA"
    CORPUS_AVAILABILITY = "CORPUS_AVAILABILITY"


@dataclass(slots=True)
class ParsedClaim:
    claim_id: str
    text: str
    citation_ids: list[str]
    claim_type: str
    claim_scope: ClaimScope
    is_factual: bool
    is_high_risk: bool


@dataclass(slots=True)
class ClaimAuditResult:
    claim_text: str
    citation_ids: list[str]
    claim_type: str
    claim_scope: ClaimScope
    is_factual: bool
    is_high_risk: bool
    support_status: SupportStatus
    reason: str
    evidence_source_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_text": self.claim_text,
            "citation_ids": self.citation_ids,
            "claim_type": self.claim_type,
            "claim_scope": self.claim_scope.value,
            "is_factual": self.is_factual,
            "is_high_risk": self.is_high_risk,
            "support_status": self.support_status.value,
            "reason": self.reason,
            "evidence_source_ids": self.evidence_source_ids,
        }


def split_reference_section(report: str) -> tuple[str, str]:
    match = REFERENCE_HEADING_RE.search(report or "")
    if not match:
        return (report or "").strip(), ""
    return (report[: match.start()].strip(), report[match.start() :].strip())


def extract_citation_ids(text: str) -> list[str]:
    found: list[str] = []
    for match in CITATION_GROUP_RE.finditer(text or ""):
        for source_id in re.findall(r"S\d+", match.group(1), re.IGNORECASE):
            canonical = source_id.upper()
            if canonical not in found:
                found.append(canonical)
    return found


def remove_citation_ids(text: str, source_ids: list[str]) -> str:
    blocked = {source_id.upper() for source_id in source_ids}

    def replace(match: re.Match[str]) -> str:
        remaining = [source_id for source_id in extract_citation_ids(match.group(0)) if source_id not in blocked]
        return " ".join(f"[{source_id}]" for source_id in remaining)

    return CITATION_GROUP_RE.sub(replace, text)


EVIDENCE_LIMITATION_RE = re.compile(
    r"(?:现有证据不足以确认|当前\s*Evidence\s*无法支持|当前材料未能验证|未获得足够证据证明|"
    r"现有来源未提供依据|无法从当前来源确认|本报告不据此作事实结论)",
    re.IGNORECASE,
)
CORPUS_AVAILABILITY_RE = re.compile(
    r"(?:当前|现有|本轮|本报告).{0,16}(?:证据库|证据集|证据|语料库|语料|材料|来源)"
    r".{0,24}(?:未包含|不包含|未提供|未覆盖|缺少|未检索到|未获得|不可用|无法取得)",
    re.IGNORECASE,
)
SOURCE_METADATA_RE = re.compile(
    r"(?:\bS\d+\b|该来源|这一来源|来源页面|网页|文章).{0,28}"
    r"(?:商业博客|技术博客|官方文档|企业官网|研究机构|媒体|社区|营销页面|作者|发布者|来源类型)",
    re.IGNORECASE,
)
RETENTION_DURATION_RE = re.compile(
    r"(?:日志|记录|数据|材料).{0,20}(?:保留|保存|留存|存储).{0,12}\d+(?:\.\d+)?\s*(?:小时|天|日|周|个月|月|年)"
    r"|(?:保留|保存|留存|存储).{0,12}(?:日志|记录|数据|材料).{0,12}\d+(?:\.\d+)?\s*(?:小时|天|日|周|个月|月|年)"
)


def classify_claim_scope(text: str) -> ClaimScope:
    clean = CITATION_GROUP_RE.sub("", text or "").strip()
    if EVIDENCE_LIMITATION_RE.search(clean):
        return ClaimScope.EVIDENCE_LIMITATION
    if CORPUS_AVAILABILITY_RE.search(clean):
        return ClaimScope.CORPUS_AVAILABILITY
    if SOURCE_METADATA_RE.search(clean):
        return ClaimScope.SOURCE_METADATA
    return ClaimScope.CONTENT


def classify_high_risk_claim(text: str) -> tuple[bool, str]:
    clean = CITATION_GROUP_RE.sub("", text or "").strip()
    if not clean:
        return False, "not_applicable"
    if REGULATION_RE.search(clean) and (
        ARTICLE_RE.search(clean)
        or LEGAL_OBLIGATION_RE.search(clean)
        or re.search(r"要求|规定|必须|应当|禁止|义务", clean)
    ):
        return True, "regulation"
    if ATTRIBUTION_RE.search(clean):
        return True, "institution_attribution"
    if PERCENT_RE.search(clean) or (
        YEAR_RE.search(clean) and (STATISTICAL_RE.search(clean) or TEMPORAL_ASSERTION_RE.search(clean))
    ):
        return True, "numeric_or_temporal_statistic"
    if RETENTION_DURATION_RE.search(clean):
        return True, "numeric_or_temporal_statistic"
    case_text = re.sub(r"\bAI\s+Agents?\b", "", clean, flags=re.IGNORECASE)
    recommendation = re.search(r"(?:应|建议|可考虑|可以|宜|需要|推荐)", clean)
    if not recommendation and (CASE_RE.search(case_text) or NAMED_ORGANIZATION_CASE_RE.search(case_text)):
        return True, "organization_case"
    if STATISTICAL_RE.search(clean) and re.search(r"\d", clean):
        return True, "statistical_claim"
    return False, "not_applicable"


def extract_report_claims(report: str) -> list[ParsedClaim]:
    body, _ = split_reference_section(report)
    claims: list[ParsedClaim] = []
    for raw_line in body.splitlines():
        line = re.sub(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)、]\s+|>\s*)", "", raw_line).strip()
        if not line:
            continue
        segments = [match.group(0).strip() for match in SENTENCE_RE.finditer(line)] or [line]
        for segment in segments:
            plain = CITATION_GROUP_RE.sub("", segment).strip()
            if len(plain) < 4:
                continue
            is_high_risk, claim_type = classify_high_risk_claim(segment)
            claim_scope = classify_claim_scope(segment)
            claims.append(
                ParsedClaim(
                    claim_id=f"C{len(claims) + 1}",
                    text=plain,
                    citation_ids=extract_citation_ids(segment),
                    claim_type=claim_type,
                    claim_scope=claim_scope,
                    is_factual=is_high_risk,
                    is_high_risk=is_high_risk,
                )
            )
    return claims


class ClaimVerifier:
    def __init__(self, llm_client: LLMClient, *, max_claims: int = 20) -> None:
        self.llm_client = llm_client
        self.max_claims = max(1, max_claims)
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "claim_verifier_prompt.txt"

    def audit(
        self,
        report: str,
        allowed_source_ids: list[str],
        evidence_blocks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        allowed = {str(source_id).upper() for source_id in allowed_source_ids if source_id}
        evidence_by_source = self._evidence_by_source(evidence_blocks, allowed)
        high_risk_claims = [claim for claim in extract_report_claims(report) if claim.is_high_risk]
        results: dict[str, ClaimAuditResult] = {}
        pending: list[tuple[ParsedClaim, list[dict[str, Any]]]] = []

        for claim in high_risk_claims:
            if claim.claim_scope is not ClaimScope.CONTENT:
                results[claim.claim_id] = self._result(
                    claim,
                    SupportStatus.NOT_APPLICABLE,
                    self._non_content_reason(claim.claim_scope),
                    [],
                )
                continue
            legal_citations = [source_id for source_id in claim.citation_ids if source_id in allowed]
            mapped_evidence = [
                block
                for source_id in legal_citations
                for block in evidence_by_source.get(source_id, [])[:3]
            ][:6]
            if not claim.citation_ids:
                results[claim.claim_id] = self._result(
                    claim,
                    SupportStatus.UNCITED_HIGH_RISK,
                    "High-risk factual claim has no adjacent citation.",
                    [],
                )
            elif not mapped_evidence:
                results[claim.claim_id] = self._result(
                    claim,
                    SupportStatus.UNSUPPORTED,
                    "No selected EvidenceBlock maps to the claim's allowed citations.",
                    [],
                )
            elif len(pending) >= self.max_claims:
                results[claim.claim_id] = self._result(
                    claim,
                    SupportStatus.UNSUPPORTED,
                    "Claim was not verified because the per-report verification limit was reached.",
                    legal_citations,
                )
            else:
                pending.append((claim, mapped_evidence))

        verifier_calls = 0
        if pending:
            verifier_calls = 1
            llm_results = self._verify_batch(pending)
            for claim, mapped_evidence in pending:
                payload = llm_results.get(claim.claim_id, {})
                try:
                    status = SupportStatus(str(payload.get("support_status")))
                except ValueError:
                    status = SupportStatus.UNSUPPORTED
                if status not in {
                    SupportStatus.SUPPORTED,
                    SupportStatus.PARTIALLY_SUPPORTED,
                    SupportStatus.UNSUPPORTED,
                }:
                    status = SupportStatus.UNSUPPORTED
                reason = str(payload.get("reason") or "Verifier returned no valid reason; treated as unsupported.")
                evidence_ids = sorted({str(block["source_id"]) for block in mapped_evidence})
                results[claim.claim_id] = self._result(claim, status, reason, evidence_ids)

        ordered = [results[claim.claim_id] for claim in high_risk_claims if claim.claim_id in results]
        status_counts = {status.value: 0 for status in SupportStatus}
        for result in ordered:
            status_counts[result.support_status.value] += 1
        blocking = {
            SupportStatus.UNCITED_HIGH_RISK.value,
            SupportStatus.UNSUPPORTED.value,
        }
        return {
            "claim_audits": [result.to_dict() for result in ordered],
            "high_risk_claim_count": len(high_risk_claims),
            "verifier_call_count": verifier_calls,
            "status_counts": status_counts,
            "claim_validation_passed": not any(
                result.support_status.value in blocking for result in ordered
            ),
        }

    def _verify_batch(
        self,
        pending: list[tuple[ParsedClaim, list[dict[str, Any]]]],
    ) -> dict[str, dict[str, Any]]:
        claims_payload = []
        for claim, evidence in pending:
            claims_payload.append(
                {
                    "claim_id": claim.claim_id,
                    "claim_text": claim.text,
                    "citation_ids": claim.citation_ids,
                    "evidence": evidence,
                }
            )
        default = {
            "claims": [
                {
                    "claim_id": claim.claim_id,
                    "support_status": SupportStatus.UNSUPPORTED.value,
                    "reason": "Verifier response was unavailable or invalid; conservative fallback applied.",
                }
                for claim, _ in pending
            ]
        }
        prompt = render_prompt(self.prompt_path.read_text(encoding="utf-8"), claims=claims_payload)
        try:
            parsed = self.llm_client.generate_json(prompt, default)
        except Exception as exc:  # noqa: BLE001 - validation must fail closed on provider errors.
            logger.warning(
                "Claim verifier failed exception_class=%s exception_repr=%r",
                exc.__class__.__name__,
                exc,
            )
            parsed = default
        if not isinstance(parsed, dict) or not isinstance(parsed.get("claims"), list):
            parsed = default
        return {
            str(item.get("claim_id")): item
            for item in parsed["claims"]
            if isinstance(item, dict) and item.get("claim_id")
        }

    @staticmethod
    def _evidence_by_source(
        evidence_blocks: list[dict[str, Any]],
        allowed_source_ids: set[str],
    ) -> dict[str, list[dict[str, Any]]]:
        mapped: dict[str, list[dict[str, Any]]] = {}
        for block in evidence_blocks:
            if not isinstance(block, dict):
                continue
            source_id = str(block.get("source_id") or "").upper()
            if not source_id or source_id not in allowed_source_ids:
                continue
            selected_text = str(
                block.get("selected_text") or block.get("original_text") or block.get("text") or ""
            ).strip()
            if not selected_text:
                continue
            mapped.setdefault(source_id, []).append(
                {
                    "source_id": source_id,
                    "chunk_ids": [str(item) for item in (block.get("chunk_ids") or [])]
                    or [str(block.get("chunk_id") or "")],
                    "selected_text": selected_text[:2500],
                }
            )
        return mapped

    @staticmethod
    def _non_content_reason(scope: ClaimScope) -> str:
        reasons = {
            ClaimScope.EVIDENCE_LIMITATION: (
                "Explicit evidence-limitation statement; content entailment is not applicable."
            ),
            ClaimScope.SOURCE_METADATA: (
                "Source-metadata statement requires metadata validation, not body-text entailment."
            ),
            ClaimScope.CORPUS_AVAILABILITY: (
                "Corpus-availability statement requires corpus metadata, not body-text entailment."
            ),
        }
        return reasons.get(scope, "Content entailment is not applicable.")

    @staticmethod
    def _result(
        claim: ParsedClaim,
        status: SupportStatus,
        reason: str,
        evidence_source_ids: list[str],
    ) -> ClaimAuditResult:
        return ClaimAuditResult(
            claim_text=claim.text,
            citation_ids=claim.citation_ids,
            claim_type=claim.claim_type,
            claim_scope=claim.claim_scope,
            is_factual=claim.is_factual,
            is_high_risk=claim.is_high_risk,
            support_status=status,
            reason=reason,
            evidence_source_ids=evidence_source_ids,
        )
