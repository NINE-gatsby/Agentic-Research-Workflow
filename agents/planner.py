from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm import LLMClient, parse_json_fallback
from llm.prompt_utils import render_prompt


DEFAULT_PLAN: list[dict[str, Any]] = [
    {
        "id": "task_1",
        "title": "背景与定义研究",
        "objective": "解释主题背景、核心概念、研究意义和适用边界。",
        "depends_on": [],
        "expected_output": "结构化背景说明",
    },
    {
        "id": "task_2",
        "title": "应用场景与需求分析",
        "objective": "梳理典型应用场景、用户需求、约束条件和评价目标。",
        "depends_on": ["task_1"],
        "expected_output": "场景、需求与目标清单",
    },
    {
        "id": "task_3",
        "title": "技术架构与关键机制",
        "objective": "分析系统组成、数据流、Agent 协作方式、调度与记忆机制。",
        "depends_on": ["task_1"],
        "expected_output": "技术架构分析",
    },
    {
        "id": "task_4",
        "title": "风险、评估与治理",
        "objective": "识别事实性、稳定性、成本、安全和可观测性风险，并提出评估方法。",
        "depends_on": ["task_2", "task_3"],
        "expected_output": "风险清单与评估框架",
    },
    {
        "id": "task_5",
        "title": "趋势与落地建议",
        "objective": "总结未来趋势、工程落地路径、优先级和可扩展方向。",
        "depends_on": ["task_4"],
        "expected_output": "趋势判断与实施建议",
    },
]


class PlannerAgent:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "planner_prompt.txt"

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")

    def _mock_plan_text(self) -> str:
        return json.dumps(DEFAULT_PLAN, ensure_ascii=False, indent=2)

    def plan(self, question: str) -> list[dict[str, Any]]:
        default = DEFAULT_PLAN
        if self.llm_client.provider == "mock":
            raw = self._mock_plan_text()
        else:
            prompt = render_prompt(self._load_prompt(), question=question)
            raw = self.llm_client.generate(prompt)

        parsed = parse_json_fallback(raw, default)
        if not isinstance(parsed, list):
            return default

        valid_tasks: list[dict[str, Any]] = []
        for index, item in enumerate(parsed, start=1):
            if not isinstance(item, dict):
                continue
            task_id = str(item.get("id") or f"task_{index}")
            valid_tasks.append(
                {
                    "id": task_id,
                    "title": str(item.get("title") or f"子任务 {index}"),
                    "objective": str(item.get("objective") or question),
                    "depends_on": list(item.get("depends_on") or []),
                    "expected_output": str(item.get("expected_output") or "结构化研究结论"),
                }
            )

        return valid_tasks if 4 <= len(valid_tasks) <= 6 else default
