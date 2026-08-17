from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from .claim_verifier import (
    CITATION_GROUP_RE,
    ClaimScope,
    ParsedClaim,
    extract_report_claims,
)


MARKDOWN_RE = re.compile(r"(?:[*_`~#>|]|\[(?!S\d+(?:\s*,\s*S\d+)*\]))")
NON_WORD_RE = re.compile(r"[^\w%％]+", re.UNICODE)
FACT_ANCHOR_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*[%％]?|第\s*\d+(?:\s*[-—–至到]\s*\d+)?\s*条|Articles?\s+\d+)",
    re.IGNORECASE,
)
NON_BLOCKING_SCOPES = {
    ClaimScope.EVIDENCE_LIMITATION,
    ClaimScope.CORPUS_AVAILABILITY,
}


def normalize_claim_text(text: str) -> str:
    clean = CITATION_GROUP_RE.sub("", text or "")
    clean = MARKDOWN_RE.sub("", clean).casefold()
    return NON_WORD_RE.sub("", clean)


def _fact_anchors(text: str) -> tuple[str, ...]:
    return tuple(sorted(NON_WORD_RE.sub("", item.casefold()) for item in FACT_ANCHOR_RE.findall(text or "")))


def _same_claim(pre: ParsedClaim, post: ParsedClaim) -> bool:
    if pre.claim_type != post.claim_type or pre.claim_scope is not post.claim_scope:
        return False
    pre_text = normalize_claim_text(pre.text)
    post_text = normalize_claim_text(post.text)
    if not pre_text or not post_text:
        return False
    if pre_text == post_text:
        return True
    if _fact_anchors(pre.text) != _fact_anchors(post.text):
        return False
    return SequenceMatcher(None, pre_text, post_text).ratio() >= 0.92


def _claim_payload(claim: ParsedClaim) -> dict[str, Any]:
    return {
        "claim_id": claim.claim_id,
        "claim_text": claim.text,
        "citation_ids": claim.citation_ids,
        "claim_type": claim.claim_type,
        "claim_scope": claim.claim_scope.value,
    }


@dataclass(slots=True)
class HighRiskDelta:
    added: list[ParsedClaim]
    removed: list[ParsedClaim]
    retained: list[ParsedClaim]

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": [_claim_payload(claim) for claim in self.added],
            "removed": [_claim_payload(claim) for claim in self.removed],
            "retained": [_claim_payload(claim) for claim in self.retained],
        }


@dataclass(slots=True)
class RefinerGuardResult:
    accepted: bool
    round_index: int
    blocking_reasons: list[str]
    added_high_risk_claims: list[ParsedClaim]
    added_uncited_high_risk_claims: list[ParsedClaim]
    invalid_citation_claims: list[ParsedClaim]
    unmapped_citation_claims: list[ParsedClaim]
    delta: HighRiskDelta

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "accepted": self.accepted,
            "decision": "ACCEPT" if self.accepted else "REJECTED_UNSAFE_REWRITE",
            "blocking_reasons": self.blocking_reasons,
            "added_high_risk_claims": [
                _claim_payload(claim) for claim in self.added_high_risk_claims
            ],
            "added_uncited_high_risk_claims": [
                _claim_payload(claim) for claim in self.added_uncited_high_risk_claims
            ],
            "invalid_citation_claims": [
                _claim_payload(claim) for claim in self.invalid_citation_claims
            ],
            "unmapped_citation_claims": [
                _claim_payload(claim) for claim in self.unmapped_citation_claims
            ],
            "delta": self.delta.to_dict(),
        }


def high_risk_delta(pre_report: str, post_report: str) -> HighRiskDelta:
    pre_claims = [claim for claim in extract_report_claims(pre_report) if claim.is_high_risk]
    post_claims = [claim for claim in extract_report_claims(post_report) if claim.is_high_risk]
    matched_pre: set[int] = set()
    retained: list[ParsedClaim] = []
    added: list[ParsedClaim] = []

    for post_claim in post_claims:
        match_index = next(
            (
                index
                for index, pre_claim in enumerate(pre_claims)
                if index not in matched_pre and _same_claim(pre_claim, post_claim)
            ),
            None,
        )
        if match_index is None:
            added.append(post_claim)
        else:
            matched_pre.add(match_index)
            retained.append(post_claim)

    removed = [claim for index, claim in enumerate(pre_claims) if index not in matched_pre]
    return HighRiskDelta(added=added, removed=removed, retained=retained)


def evaluate_refiner_candidate(
    pre_report: str,
    candidate_report: str,
    allowed_source_ids: list[str],
    evidence_blocks: list[dict[str, Any]],
    *,
    round_index: int,
) -> RefinerGuardResult:
    delta = high_risk_delta(pre_report, candidate_report)
    allowed = {str(source_id).upper() for source_id in allowed_source_ids if source_id}
    mapped_sources = {
        str(block.get("source_id") or "").upper()
        for block in evidence_blocks
        if isinstance(block, dict)
        and block.get("source_id")
        and str(block.get("selected_text") or block.get("original_text") or block.get("text") or "").strip()
    }
    blocking_candidates = [
        claim for claim in delta.added if claim.claim_scope not in NON_BLOCKING_SCOPES
    ]
    uncited = [claim for claim in blocking_candidates if not claim.citation_ids]
    invalid = [
        claim
        for claim in blocking_candidates
        if claim.citation_ids and any(source_id not in allowed for source_id in claim.citation_ids)
    ]
    unmapped = [
        claim
        for claim in blocking_candidates
        if claim.citation_ids
        and not any(source_id in mapped_sources for source_id in claim.citation_ids)
    ]
    reasons: list[str] = []
    if uncited:
        reasons.append("ADDED_UNCITED_HIGH_RISK")
    if invalid:
        reasons.append("INVALID_CITATION_ID")
    if unmapped:
        reasons.append("NO_EVIDENCE_MAPPING")
    return RefinerGuardResult(
        accepted=not reasons,
        round_index=round_index,
        blocking_reasons=reasons,
        added_high_risk_claims=delta.added,
        added_uncited_high_risk_claims=uncited,
        invalid_citation_claims=invalid,
        unmapped_citation_claims=unmapped,
        delta=delta,
    )
