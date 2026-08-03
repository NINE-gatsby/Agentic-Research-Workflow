from __future__ import annotations

import re
from typing import Any

from .evidence import EvidenceSource


class CitationFormatter:
    @staticmethod
    def inline(source_ids: list[str], limit: int = 2) -> str:
        unique: list[str] = []
        for source_id in source_ids:
            if source_id and source_id not in unique:
                unique.append(source_id)
            if len(unique) >= limit:
                break
        return " ".join(f"[{source_id}]" for source_id in unique)

    @classmethod
    def sources_from_task_results(cls, task_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        used_ids: list[str] = []
        source_by_id: dict[str, dict[str, Any]] = {}
        for item in task_results:
            result = item.get("result", {})
            if not isinstance(result, dict):
                continue
            for source in result.get("web_sources", []) or result.get("sources", []):
                if isinstance(source, dict) and source.get("source_id"):
                    source_by_id[str(source["source_id"])] = source
            for source_id in result.get("used_source_ids", []):
                source_id = str(source_id)
                if source_id in source_by_id and source_id not in used_ids:
                    used_ids.append(source_id)

        return [source_by_id[source_id] for source_id in sorted(used_ids, key=cls._sort_key)]

    @classmethod
    def format_reference_section(cls, sources: list[EvidenceSource | dict[str, Any]]) -> str:
        if not sources:
            return "## 参考来源\n\n- 本次运行未使用真实网页来源。"

        lines = ["## 参考来源", ""]
        for source in sources:
            payload = source.to_dict() if isinstance(source, EvidenceSource) else source
            published = payload.get("published_at") or "N/A"
            retrieved = payload.get("retrieved_at") or "N/A"
            lines.append(
                f"- [{payload.get('source_id')}] {payload.get('title')} - {payload.get('url')} "
                f"(published_at={published}, retrieved_at={retrieved})"
            )
        return "\n".join(lines)

    @classmethod
    def ensure_reference_section(cls, report: str, sources: list[dict[str, Any]]) -> str:
        section = cls.format_reference_section(sources)
        stripped = report.strip()
        pattern = re.compile(r"\n##\s+(参考来源|Sources|References)\n.*$", re.DOTALL)
        if pattern.search(stripped):
            return pattern.sub("\n" + section, stripped) + "\n"
        return f"{stripped}\n\n{section}\n"

    @staticmethod
    def _sort_key(source_id: str) -> int:
        try:
            return int(str(source_id).lstrip("S"))
        except ValueError:
            return 10_000
