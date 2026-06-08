from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from llm import LLMClient
from llm.prompt_utils import render_prompt
from memory.compression import ContextCompressor


class ResearcherAgent:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "researcher_prompt.txt"

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")

    def _mock_result(
        self,
        task: Any,
        question: str,
        related_memory: list[dict[str, Any]] | None,
        knowledge_base: str,
    ) -> dict[str, Any]:
        memory_hint = "；已参考共享记忆" if related_memory else ""
        source_hint = "sample_sources.md"
        return {
            "summary": f"{task.title}：围绕“{question}”完成子问题分析{memory_hint}。",
            "key_points": [
                f"{task.objective}",
                "建议用可观测的工作流状态记录每一步推理和执行结果。",
                "工程原型应优先保证 mock 模式、可重复运行和可解释日志。",
            ],
            "evidence": [
                {
                    "source": source_hint,
                    "quote": "本地知识库强调 DAG 调度、共享记忆和评估闭环是可展示原型的核心。",
                    "confidence": 0.82,
                }
            ],
            "limitations": [
                "当前原型不接入真实检索，事实覆盖依赖本地知识库和模型先验。",
                "mock 模式适合流程演示，不代表真实 LLM 输出质量。",
            ],
        }

    async def run(
        self,
        task: Any,
        question: str,
        memory_store: Any | None = None,
        knowledge_base: str = "",
    ) -> dict[str, Any]:
        related_memory: list[dict[str, Any]] = []
        if memory_store is not None:
            related_memory = memory_store.search_memory(task.objective, top_k=3)
        compressed_memory = ContextCompressor().compress(task.objective, related_memory)

        if self.llm_client.provider == "mock":
            await asyncio.sleep(0.05)
            return self._mock_result(task, question, related_memory, knowledge_base)

        prompt = render_prompt(
            self._load_prompt(),
            question=question,
            task_title=task.title,
            task_objective=task.objective,
            expected_output=task.expected_output,
            related_memory=related_memory,
            compressed_memory=compressed_memory,
            knowledge_base=knowledge_base[:4000],
        )
        default = self._mock_result(task, question, related_memory, knowledge_base)
        return await asyncio.to_thread(self.llm_client.generate_json, prompt, default)
