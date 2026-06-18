from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from llm import LLMClient
from llm.prompt_utils import render_prompt
from retrieval.citation_formatter import CitationFormatter


class SynthesizerAgent:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "synthesizer_prompt.txt"

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")

    def _mock_report(
        self,
        question: str,
        task_results: list[dict[str, Any]],
        memories: list[dict[str, Any]] | None = None,
    ) -> str:
        findings: list[str] = []
        memory_count = len(memories or [])
        used_sources = CitationFormatter.sources_from_task_results(task_results)
        for item in task_results:
            task = item.get("task", {})
            result = item.get("result", {})
            source_ids = list(result.get("used_source_ids", []))
            citation = CitationFormatter.inline(source_ids)
            findings.append(
                f"- **{task.get('title', '子任务')}**："
                f"{self._with_citation(str(result.get('summary', '')), citation)}"
            )
            for point in result.get("key_points", [])[:2]:
                findings.append(f"  - {self._with_citation(str(point), citation)}")

        findings_text = "\n".join(findings)
        reference_section = CitationFormatter.format_reference_section(used_sources)
        return f"""# {question}：研究报告

## 1. 问题背景

该问题涉及多智能体协作、任务拆解、共享记忆、自动评估和报告生成。面试可展示版原型的关键不在于覆盖所有真实世界事实，而在于展示端到端工程闭环：从问题规划到 DAG 执行，再到 Red-Blue 修复与评分。本次运行检索到 {memory_count} 条共享记忆用于辅助合成；若启用联网检索，正文中的来源标记会对应末尾的真实来源列表。

## 2. 核心发现

{findings_text}

## 3. 技术架构 / 关键机制

系统采用 Planner、Researcher、Synthesizer、Red、Blue、Evaluator 六类 Agent。Planner 生成 4 到 6 个子任务并声明依赖关系；DAG Scheduler 基于 asyncio 和 Semaphore 控制并发；Researcher 读取本地知识库和共享记忆；Synthesizer 生成初版 Markdown 报告；Red Agent 审查事实性、逻辑一致性与引用质量；Blue Agent 对高严重度问题执行 ADD、DELETE、MODIFY、VERIFY 修复。

## 4. 挑战与风险

- **事实性风险**：未接入真实联网搜索时，报告只能基于本地样例知识和模型输出，需要在 UI 与 README 中明确边界。
- **调度风险**：DAG 中的循环依赖、任务超时和失败重试需要状态机约束，避免任务状态不可解释。
- **引用质量风险**：引用应指向可追踪来源，mock 模式下引用只用于展示流程。
- **成本与稳定性风险**：真实 API 模式需要控制最大并发、超时和重试次数。

## 5. 未来趋势

更成熟的 DeepResearch Agent 会把轻量本地知识库扩展为可插拔检索器，并引入更严格的引用校验、事实核查、人工审批和多模型评审。在企业场景中，DAG 化工作流和共享记忆可以让复杂研究任务更容易审计和复现。

## 6. 结论

该原型展示了多 Agent 研究报告生成系统的关键工程能力：任务规划、依赖调度、并发执行、共享记忆、对抗式修复和自动评估。它适合作为 Agent 开发实习面试项目的基础版本。

{reference_section}
"""

    async def run(
        self,
        question: str,
        task_results: list[dict[str, Any]],
        memories: list[dict[str, Any]] | None = None,
    ) -> str:
        if self.llm_client.provider == "mock":
            await asyncio.sleep(0.05)
            return self._mock_report(question, task_results, memories)

        used_sources = CitationFormatter.sources_from_task_results(task_results)
        prompt = render_prompt(
            self._load_prompt(),
            question=question,
            task_results=task_results,
            memories=memories or [],
            sources=used_sources,
        )
        report = await asyncio.to_thread(self.llm_client.generate, prompt)
        return CitationFormatter.ensure_reference_section(report, used_sources)

    @staticmethod
    def _with_citation(text: str, citation: str) -> str:
        if not citation or "[S" in text:
            return text.strip()
        return f"{text.strip()} {citation}".strip()
