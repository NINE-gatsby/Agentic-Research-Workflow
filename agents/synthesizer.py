from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any

from context import ContextConfig, ContextManager, ContextPackage, EvidenceBlock
from llm import LLMClient
from llm.prompt_utils import render_prompt
from retrieval.citation_formatter import CitationFormatter


logger = logging.getLogger(__name__)


class SynthesizerAgent:
    def __init__(
        self,
        llm_client: LLMClient | None = None,
        context_config: ContextConfig | None = None,
        context_manager: ContextManager | None = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "synthesizer_prompt.txt"
        self.context_config = context_config or ContextConfig.from_env()
        self.context_manager = context_manager or ContextManager(self.context_config)
        self.last_context_package: ContextPackage | None = None
        self.last_task_results: list[dict[str, Any]] = []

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
                f"- **{task.get('title', 'Task')}**: "
                f"{self._with_citation(str(result.get('summary', '')), citation)}"
            )
            for point in result.get("key_points", [])[:2]:
                findings.append(f"  - {self._with_citation(str(point), citation)}")

        findings_text = "\n".join(findings)
        reference_section = CitationFormatter.format_reference_section(used_sources)
        if used_sources:
            first_source_id = str(used_sources[0].get("source_id") or "")
            citation_note = (
                "When web search is enabled, inline citations like "
                f"{CitationFormatter.inline([first_source_id], limit=1)} refer to sources listed at the end of the report."
                if first_source_id
                else "When web search is enabled, inline citations refer to sources listed at the end of the report."
            )
        else:
            citation_note = "No valid web citations were selected for the final synthesis context in this run."
        context_note = ""
        if self.last_context_package is not None:
            if self.last_context_package.evidence_insufficient:
                context_note = "\n\n> Evidence limitation: final synthesis context did not contain usable web evidence blocks."
            else:
                context_note = (
                    f"\n\n> Context compression: selected {self.last_context_package.selected_block_count} "
                    f"blocks from {self.last_context_package.original_candidate_count} candidates; "
                    f"compression ratio {self.last_context_package.compression_ratio}."
                )
        return f"""# {question}: Research Report

## 1. Background

This run used the multi-agent workflow to plan subtasks, collect evidence, and synthesize a Markdown report. Shared memory contributed {memory_count} retrieved memory items. {citation_note}{context_note}

## 2. Core Findings

{findings_text}

## 3. Technical Architecture / Key Mechanisms

The system uses Planner, Researcher, Synthesizer, Critic, Refiner, and Evaluator agents. Planner creates DAG tasks; the scheduler executes them with asyncio concurrency; Researcher collects local memory and web evidence; Synthesizer produces the report; Critic and Refiner handle bounded review and repair.

## 4. Challenges and Risks

- Factual risk: this stage provides traceable evidence blocks, but it does not perform claim-level citation verification.
- Context risk: compressed evidence may omit useful background when the token budget is tight.
- Retrieval risk: search and page fetching can fail partially; the report should preserve evidence limitations.

## 5. Future Trends

Enterprise research workflows will likely combine DAG-based agent orchestration, traceable retrieval, stronger citation verification, and human review for high-impact conclusions.

## 6. Conclusion

The prototype demonstrates an auditable research-report workflow with task planning, dependency scheduling, evidence-aware research, citation-preserving synthesis, bounded repair, and evaluation.

{reference_section}
"""

    async def run(
        self,
        question: str,
        task_results: list[dict[str, Any]],
        memories: list[dict[str, Any]] | None = None,
    ) -> str:
        filtered_task_results, context_package = self._prepare_task_results(question, task_results)
        self.last_context_package = context_package
        self.last_task_results = filtered_task_results
        if self.llm_client.provider == "mock":
            await asyncio.sleep(0.05)
            return self._mock_report(question, filtered_task_results, memories)

        used_sources = CitationFormatter.sources_from_task_results(filtered_task_results)
        prompt = render_prompt(
            self._load_prompt(),
            question=question,
            task_results=filtered_task_results,
            memories=memories or [],
            sources=used_sources,
            synthesizer_context=context_package.format_for_prompt() if context_package else "",
        )
        report = await asyncio.to_thread(self.llm_client.generate, prompt)
        return CitationFormatter.ensure_reference_section(report, used_sources)

    def _prepare_task_results(
        self,
        question: str,
        task_results: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], ContextPackage | None]:
        if not self.context_config.enabled:
            return task_results, None
        candidates: list[EvidenceBlock] = []
        run_id = ""
        for item in task_results:
            result = item.get("result", {}) if isinstance(item, dict) else {}
            package = result.get("context_package") if isinstance(result, dict) else None
            if not isinstance(package, dict):
                continue
            run_id = run_id or str(package.get("run_id") or "")
            for block in package.get("evidence_blocks", []):
                if isinstance(block, dict):
                    candidates.append(EvidenceBlock.from_dict(block))
        if not candidates:
            return task_results, None
        try:
            context_package = self.context_manager.build_context(
                query=question,
                task=None,
                candidates=candidates,
                token_budget=self.context_config.synthesizer_context_budget,
                mode="synthesizer",
                run_id=run_id or None,
            )
        except Exception as exc:  # noqa: BLE001 - synthesis should fall back to task summaries.
            logger.warning(
                "Synthesizer ContextManager failed exception_class=%s exception_repr=%r",
                exc.__class__.__name__,
                exc,
            )
            return task_results, None
        if context_package.evidence_insufficient:
            return self._filter_task_results(task_results, set(), set()), context_package
        allowed_sources = set(context_package.used_source_ids)
        allowed_chunks = set(context_package.used_chunk_ids)
        return self._filter_task_results(task_results, allowed_sources, allowed_chunks), context_package

    @staticmethod
    def _filter_task_results(
        task_results: list[dict[str, Any]],
        allowed_sources: set[str],
        allowed_chunks: set[str],
    ) -> list[dict[str, Any]]:
        filtered = deepcopy(task_results)
        for item in filtered:
            result = item.get("result", {}) if isinstance(item, dict) else {}
            if not isinstance(result, dict):
                continue
            result["used_source_ids"] = [
                source_id for source_id in result.get("used_source_ids", []) if source_id in allowed_sources
            ]
            result["used_chunk_ids"] = [
                chunk_id for chunk_id in result.get("used_chunk_ids", []) if chunk_id in allowed_chunks
            ]
            result["evidence_quotes"] = [
                quote
                for quote in result.get("evidence_quotes", [])
                if isinstance(quote, dict)
                and quote.get("source_id") in allowed_sources
                and (not allowed_chunks or quote.get("chunk_id") in allowed_chunks)
            ]
            if isinstance(result.get("evidence"), list):
                result["evidence"] = [
                    evidence
                    for evidence in result.get("evidence", [])
                    if not isinstance(evidence, dict)
                    or evidence.get("source_id") in allowed_sources
                    or evidence.get("source") == "sample_sources.md"
                ]
            if not result.get("used_source_ids") and result.get("evidence_quotes"):
                result["used_source_ids"] = sorted(
                    {str(item.get("source_id")) for item in result["evidence_quotes"] if item.get("source_id")}
                )
        return filtered

    @staticmethod
    def _with_citation(text: str, citation: str) -> str:
        if not citation or "[S" in text:
            return text.strip()
        return f"{text.strip()} {citation}".strip()