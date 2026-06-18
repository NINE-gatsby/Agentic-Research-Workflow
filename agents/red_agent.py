from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from llm import LLMClient
from llm.prompt_utils import render_prompt


class RedAgent:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "red_agent_prompt.txt"

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")

    def _mock_review(self, report: str) -> dict[str, Any]:
        repaired = "已补充边界条件" in report
        issues: list[dict[str, str]] = []
        if not repaired:
            issues.append(
                {
                    "type": "completeness",
                    "severity": "high",
                    "location": "## 4. 挑战与风险 / ## 6. 结论",
                    "problem": "报告说明了风险，但没有明确 mock 模式、本地知识库和真实联网检索之间的边界。",
                    "suggestion": "补充边界条件和验证口径，避免读者误以为 mock 结果等价于真实研究结论。",
                }
            )
        has_reference_section = "## 参考依据" in report or "## 参考来源" in report
        has_traceable_citation = "confidence" in report or "[S" in report
        if not has_reference_section or not has_traceable_citation:
            issues.append(
                {
                    "type": "citation",
                    "severity": "medium",
                    "location": "## 参考来源",
                    "problem": "引用依据不够可追踪，缺少来源或置信度说明。",
                    "suggestion": "为关键结论补充来源标签、置信度或验证状态。",
                }
            )
        if "端到端工程闭环" in report:
            issues.append(
                {
                    "type": "expression",
                    "severity": "low",
                    "location": "全文",
                    "problem": "部分表达偏概括，需要结合任务日志和状态机说明增强可解释性。",
                    "suggestion": "保留概括表述，但增加工程机制说明。",
                }
            )
        return {"score": 88 if repaired else 76, "issues": issues}

    async def review(self, report: str, question: str = "") -> dict[str, Any]:
        if self.llm_client.provider == "mock":
            await asyncio.sleep(0.03)
            return self._mock_review(report)

        prompt = render_prompt(self._load_prompt(), question=question, report=report)
        default = self._mock_review(report)
        return await asyncio.to_thread(self.llm_client.generate_json, prompt, default)
