from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from llm import LLMClient
from llm.prompt_utils import render_prompt


class BlueAgent:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "blue_agent_prompt.txt"

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")

    @staticmethod
    def _prompt_evidence_blocks(evidence_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for block in evidence_blocks:
            if not isinstance(block, dict):
                continue
            selected_text = str(block.get("selected_text") or "").strip()
            if not selected_text or not block.get("source_id"):
                continue
            compact.append(
                {
                    "source_id": str(block["source_id"]),
                    "chunk_ids": [str(item) for item in (block.get("chunk_ids") or [])],
                    "selected_text": selected_text[:2500],
                }
            )
        return compact

    def _mock_repair(
        self,
        report: str,
        issues: list[dict[str, Any]],
        round_index: int,
    ) -> dict[str, Any]:
        if not issues:
            return {"actions": [], "revised_report": report}

        patch = """### Red-Blue 修复补充

已补充边界条件：本报告在 mock 模式下主要验证工作流、状态机、共享记忆和评估闭环，不把模拟研究结果视为真实联网检索结论。若切换到 OpenAI 或 DeepSeek 模式，应增加真实来源检索、引用去重、事实核验和人工抽检。当前引用中的 confidence 字段表示原型内的来源可信度估计，而不是外部事实验证分数。
"""
        if "已补充边界条件" in report:
            revised_report = report
        elif "## 6. 结论" in report:
            revised_report = report.replace("## 6. 结论", f"{patch}\n## 6. 结论")
        else:
            revised_report = f"{report}\n\n{patch}"

        actions = [
            {
                "action": "ADD",
                "target": "## 4. 挑战与风险之后",
                "reason": "回应 Red Agent 的 high severity 完整性问题。",
                "new_text": patch.strip(),
            },
            {
                "action": "VERIFY",
                "target": "## 参考依据",
                "reason": "确认 mock 引用仅作为流程展示依据，不代表真实外部检索。",
                "new_text": "已检查参考依据中的 source 与 confidence 字段。",
            },
        ]
        return {"actions": actions, "revised_report": revised_report}

    async def repair(
        self,
        report: str,
        issues: list[dict[str, Any]],
        question: str = "",
        round_index: int = 1,
        allowed_source_ids: list[str] | None = None,
        evidence_blocks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.llm_client.provider == "mock":
            await asyncio.sleep(0.03)
            return self._mock_repair(report, issues, round_index)

        prompt = render_prompt(
            self._load_prompt(),
            question=question,
            report=report,
            issues=issues,
            round_index=round_index,
            allowed_source_ids=allowed_source_ids or [],
            evidence_blocks=self._prompt_evidence_blocks(evidence_blocks or []),
        )
        default = self._mock_repair(report, issues, round_index)
        parsed = await asyncio.to_thread(self.llm_client.generate_json, prompt, default)
        if not isinstance(parsed, dict) or "revised_report" not in parsed:
            return default
        return parsed
