from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from llm import LLMClient
from llm.prompt_utils import render_prompt


class EvaluatorAgent:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "evaluator_prompt.txt"

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")

    def _mock_score(self, report: str, red_reviews: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        high_issue_count = 0
        for review in red_reviews or []:
            high_issue_count += sum(1 for issue in review.get("issues", []) if issue.get("severity") == "high")
        repaired = "已补充边界条件" in report
        return {
            "factuality": 4 if repaired else 3,
            "completeness": 4 if repaired else 3,
            "logic": 4,
            "citation_quality": 4,
            "readability": 4,
            "overall": 4 if high_issue_count <= 1 and repaired else 3,
            "comments": "mock 评分：流程完整、结构清晰；事实性仍受本地知识库和模拟输出限制。",
        }

    async def evaluate(
        self,
        report: str,
        question: str = "",
        red_reviews: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.llm_client.provider == "mock":
            await asyncio.sleep(0.03)
            return self._mock_score(report, red_reviews)

        prompt = render_prompt(
            self._load_prompt(),
            question=question,
            report=report,
            red_reviews=red_reviews or [],
        )
        default = self._mock_score(report, red_reviews)
        return await asyncio.to_thread(self.llm_client.generate_json, prompt, default)
