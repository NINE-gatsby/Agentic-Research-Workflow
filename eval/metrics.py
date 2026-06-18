from __future__ import annotations

import re
from typing import Any


def key_point_coverage(report: str, expected_points: list[str] | None = None) -> float:
    if not expected_points:
        return 1.0
    hits = 0
    normalized = report.lower()
    for point in expected_points:
        point = point.lower().strip()
        if point and point in normalized:
            hits += 1
    return round(hits / len(expected_points), 4)


def citation_coverage(report: str) -> float:
    reference_section = "## 参考依据" in report or "## 参考来源" in report
    citation_like = len(re.findall(r"(\[S\d+\]|source|confidence|来源|依据|参考)", report, re.IGNORECASE))
    section_count = max(1, len(re.findall(r"^##\s+", report, re.MULTILINE)))
    score = min(1.0, citation_like / (section_count + 2))
    return round(max(score, 0.2 if reference_section else 0.0), 4)


def hallucination_risk(report: str, issues: list[dict[str, Any]] | None = None) -> float:
    vague_markers = ("显著提升", "必然", "完全解决", "行业第一", "绝对")
    vague_count = sum(report.count(marker) for marker in vague_markers)
    factual_issues = sum(1 for issue in issues or [] if issue.get("type") == "factuality")
    citation_penalty = 0 if ("## 参考依据" in report or "## 参考来源" in report) else 2
    raw = vague_count + factual_issues + citation_penalty
    return round(min(1.0, raw / 8), 4)


def report_length(report: str) -> dict[str, int]:
    words = re.findall(r"[\w\u4e00-\u9fff]+", report)
    return {"characters": len(report), "tokens_approx": len(words)}


def issue_count(red_reviews: list[dict[str, Any]] | list[dict[str, str]] | None = None) -> int:
    if not red_reviews:
        return 0
    if red_reviews and "issues" in red_reviews[0]:
        return sum(len(review.get("issues", [])) for review in red_reviews)  # type: ignore[index]
    return len(red_reviews)


def compute_rule_metrics(
    report: str,
    expected_points: list[str] | None = None,
    red_reviews: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    for review in red_reviews or []:
        issues.extend(review.get("issues", []))
    return {
        "key_point_coverage": key_point_coverage(report, expected_points),
        "citation_coverage": citation_coverage(report),
        "hallucination_risk": hallucination_risk(report, issues),
        "report_length": report_length(report),
        "issue_count": issue_count(red_reviews),
    }
