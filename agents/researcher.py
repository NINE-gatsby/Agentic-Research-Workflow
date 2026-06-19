from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from llm import LLMClient
from llm.prompt_utils import render_prompt
from memory.compression import ContextCompressor
from retrieval import ContentParser, EvidenceChunk, EvidenceStore, WebPageFetcher
from retrieval.citation_formatter import CitationFormatter
from retrieval.search import MockSearchProvider, SearchProvider, WebSearchConfig
from retrieval.source_policy import normalize_url, select_search_results
from retrieval.vector import Retriever, VectorRetrievalConfig


logger = logging.getLogger(__name__)


class ResearcherAgent:
    def __init__(
        self,
        llm_client: LLMClient | None = None,
        web_search_config: WebSearchConfig | None = None,
        search_provider: SearchProvider | None = None,
        web_fetcher: WebPageFetcher | None = None,
        content_parser: ContentParser | None = None,
        evidence_store: EvidenceStore | None = None,
        retriever: Retriever | None = None,
        run_id: str = "default_run",
        retrieval_config: VectorRetrievalConfig | None = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "researcher_prompt.txt"
        self.web_search_config = web_search_config or WebSearchConfig(enabled=False)
        self.search_provider = search_provider
        self.web_fetcher = web_fetcher
        self.content_parser = content_parser or ContentParser()
        self.evidence_store = evidence_store or EvidenceStore()
        self.retriever = retriever
        self.run_id = run_id
        self.retrieval_config = retrieval_config or VectorRetrievalConfig()
        self._fetch_status_by_source_id: dict[str, dict[str, Any]] = {}

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")

    def _mock_result(
        self,
        task: Any,
        question: str,
        related_memory: list[dict[str, Any]] | None,
        knowledge_base: str,
        web_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        web_payload = web_payload or self._empty_web_payload()
        if web_payload.get("evidence_quotes"):
            used_source_ids = list(web_payload.get("used_source_ids", []))
            citation = CitationFormatter.inline(used_source_ids)
            first_quotes = web_payload.get("evidence_quotes", [])[:2]
            key_points = [
                f"{task.objective} {citation}".strip(),
                "联网检索结果已被转换为 EvidenceChunk，并通过 source_id 保持可追溯。",
            ]
            key_points.extend(str(item.get("quote", ""))[:180] for item in first_quotes)
            return {
                "summary": f"{task.title}：围绕“{question}”完成证据驱动的子问题分析 {citation}".strip(),
                "key_points": key_points,
                "evidence": list(web_payload.get("evidence_quotes", [])),
                "used_source_ids": used_source_ids,
                "evidence_quotes": list(web_payload.get("evidence_quotes", [])),
                "search_queries": list(web_payload.get("search_queries", [])),
                "search_results": list(web_payload.get("search_results", [])),
                "web_sources": list(web_payload.get("web_sources", [])),
                "fetch_statuses": list(web_payload.get("fetch_statuses", [])),
                "retrieval_results": list(web_payload.get("retrieval_results", [])),
                "retrieval_trace": web_payload.get("retrieval_trace", {}),
                "vector_upsert": web_payload.get("vector_upsert"),
                "limitations": [
                    "本阶段实现来源追踪和内联引用，但尚未实现严格事实验证。",
                    *list(web_payload.get("limitations", [])),
                ],
            }

        if web_payload.get("evidence_insufficient"):
            return {
                "summary": f"{task.title}：联网检索未获得可用正文证据，当前子任务证据不足。",
                "key_points": [
                    "搜索 API 返回了候选来源，但网页抓取、正文解析或 fallback 未获得可用 EvidenceChunk。",
                    "本阶段不会把 snippet 或模型先验伪装成真实网页证据。",
                ],
                "evidence": [],
                "used_source_ids": [],
                "evidence_quotes": [],
                "search_queries": list(web_payload.get("search_queries", [])),
                "search_results": list(web_payload.get("search_results", [])),
                "web_sources": list(web_payload.get("web_sources", [])),
                "fetch_statuses": list(web_payload.get("fetch_statuses", [])),
                "failed_sources": list(web_payload.get("failed_sources", [])),
                "retrieval_results": list(web_payload.get("retrieval_results", [])),
                "retrieval_trace": web_payload.get("retrieval_trace", {}),
                "vector_upsert": web_payload.get("vector_upsert"),
                "evidence_insufficient": True,
                "limitations": [
                    "证据不足：所有候选网页均抓取失败、不可访问、非 HTML 或正文为空。",
                    *list(web_payload.get("limitations", [])),
                ],
            }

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
            "used_source_ids": [],
            "evidence_quotes": [],
            "search_queries": [],
            "search_results": [],
            "web_sources": [],
            "fetch_statuses": [],
            "failed_sources": [],
            "retrieval_results": [],
            "retrieval_trace": {},
            "vector_upsert": None,
            "evidence_insufficient": False,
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
        web_payload = await self._collect_web_evidence(task, question)

        if self.llm_client.provider == "mock":
            await asyncio.sleep(0.05)
            return self._mock_result(task, question, related_memory, knowledge_base, web_payload)

        prompt = render_prompt(
            self._load_prompt(),
            question=question,
            task_title=task.title,
            task_objective=task.objective,
            expected_output=task.expected_output,
            related_memory=related_memory,
            compressed_memory=compressed_memory,
            knowledge_base=knowledge_base[:4000],
            search_queries=web_payload.get("search_queries", []),
            web_evidence=self._format_evidence_context(web_payload.get("evidence_chunks", [])),
        )
        default = self._mock_result(task, question, related_memory, knowledge_base, web_payload)
        parsed = await asyncio.to_thread(self.llm_client.generate_json, prompt, default)
        return self._normalize_result(parsed, default, web_payload)

    def _search_provider(self) -> SearchProvider:
        if self.search_provider is not None:
            return self.search_provider
        self.search_provider = MockSearchProvider()
        return self.search_provider

    async def _collect_web_evidence(self, task: Any, question: str) -> dict[str, Any]:
        if not self.web_search_config.enabled:
            return self._empty_web_payload()

        provider = self._search_provider()
        fetcher = self.web_fetcher or WebPageFetcher(
            timeout=self.web_search_config.fetch_timeout,
            max_response_bytes=self.web_search_config.max_response_bytes,
            static_pages=provider.static_pages(),
        )
        self.web_fetcher = fetcher

        queries = self._generate_search_queries(task, question)
        search_results = await self._run_searches(provider, queries)
        if hasattr(fetcher, "static_pages"):
            fetcher.static_pages.update(provider.static_pages())

        unique_results = []
        seen_urls: set[str] = set()
        for result in search_results:
            normalized = normalize_url(result.url)
            if normalized in seen_urls:
                continue
            seen_urls.add(normalized)
            unique_results.append(result)

        attempt_limit = self.web_search_config.max_fetch_attempts_per_task or (
            self.web_search_config.max_pages_per_task * 2
        )
        candidate_results = select_search_results(
            unique_results,
            limit=max(self.web_search_config.max_pages_per_task, attempt_limit),
        )
        page_outputs = await self._collect_page_outputs(candidate_results[:attempt_limit], fetcher)

        chunks: list[EvidenceChunk] = []
        limitations: list[str] = []
        failed_sources: list[dict[str, Any]] = []
        for output in page_outputs:
            chunks.extend(output.get("chunks", []))
            if output.get("limitation"):
                limitations.append(str(output["limitation"]))
            if output.get("failed_source"):
                failed_sources.append(output["failed_source"])

        selected_chunks, retrieval_results, retrieval_trace, vector_upsert, retrieval_limitations = (
            await self._select_chunks_with_retriever(task, question, chunks)
        )
        limitations.extend(retrieval_limitations)
        used_source_ids = self._unique([chunk.source_id for chunk in selected_chunks])
        evidence_quotes = [self._quote_from_chunk(chunk) for chunk in selected_chunks]
        web_sources = self.evidence_store.source_dicts()
        fetch_statuses = self._fetch_statuses()
        evidence_insufficient = not selected_chunks

        return {
            "search_queries": queries,
            "search_results": [result.to_dict() for result in unique_results],
            "evidence_chunks": selected_chunks,
            "evidence_quotes": evidence_quotes,
            "used_source_ids": used_source_ids,
            "web_sources": web_sources,
            "fetch_statuses": fetch_statuses,
            "failed_sources": failed_sources,
            "retrieval_results": retrieval_results,
            "retrieval_trace": retrieval_trace,
            "vector_upsert": vector_upsert,
            "evidence_insufficient": evidence_insufficient,
            "limitations": limitations,
        }

    async def _collect_page_outputs(
        self,
        candidate_results: list[Any],
        fetcher: WebPageFetcher,
    ) -> list[dict[str, Any]]:
        if not candidate_results:
            return []

        outputs: list[dict[str, Any]] = []
        max_success_sources = self.web_search_config.max_pages_per_task
        concurrency = max(1, self.web_search_config.search_concurrency)

        for start in range(0, len(candidate_results), concurrency):
            if self._successful_source_count(outputs) >= max_success_sources:
                break
            batch = candidate_results[start : start + concurrency]
            results = await asyncio.gather(
                *(self._fetch_parse_and_store(result, fetcher) for result in batch),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, Exception):
                    logger.warning(
                        "Unhandled page task exception exception_class=%s exception_repr=%r",
                        result.__class__.__name__,
                        result,
                    )
                    outputs.append(
                        {
                            "chunks": [],
                            "limitation": f"Unhandled page task exception: {result.__class__.__name__}",
                            "failed_source": {
                                "url": "",
                                "fetch_status": "page_task_error",
                                "error": f"{result.__class__.__name__}: {repr(result)}",
                            },
                        }
                    )
                else:
                    outputs.append(result)
        return outputs

    async def _run_searches(
        self,
        provider: SearchProvider,
        queries: list[str],
    ) -> list[Any]:
        semaphore = asyncio.Semaphore(max(1, self.web_search_config.search_concurrency))

        async def run_one(query: str) -> list[Any]:
            async with semaphore:
                try:
                    return await provider.search(
                        query,
                        max_results=self.web_search_config.max_search_results,
                    )
                except Exception as exc:  # noqa: BLE001 - search failures should not kill a DAG task.
                    logger.warning("Search failed for query %r: %s", query, exc)
                    return []

        results = await asyncio.gather(*(run_one(query) for query in queries))
        merged: list[Any] = []
        for batch in results:
            merged.extend(batch)
        return merged

    async def _fetch_parse_and_store(
        self,
        search_result: Any,
        fetcher: WebPageFetcher,
    ) -> dict[str, Any]:
        try:
            fetch_result = await fetcher.fetch(search_result.url)
            parsed = self.content_parser.parse(
                fetch_result.html,
                url=fetch_result.final_url or search_result.url,
                title_hint=search_result.title,
                max_chars=self.web_search_config.max_content_chars,
            )
            content_origin = "direct_fetch"
            if (fetch_result.fetch_status != "success" or not parsed.chunks) and self._can_use_raw_content(
                search_result
            ):
                parsed = self.content_parser.parse_text(
                    search_result.raw_content or "",
                    url=fetch_result.final_url or search_result.url,
                    title_hint=search_result.title,
                    max_chars=self.web_search_config.max_content_chars,
                )
                content_origin = "tavily_raw_content"
                fetch_result.fetch_status = "fallback_success" if parsed.chunks else fetch_result.fetch_status
                fetch_result.content_origin = content_origin

            source = self.evidence_store.add_source(
                search_result=search_result,
                fetch_result=fetch_result,
                content_text=parsed.text,
                title=parsed.title or search_result.title,
            )
            self._record_fetch_status(source.source_id, search_result, fetch_result)
            if fetch_result.fetch_status not in {"success", "fallback_success"} or not parsed.chunks:
                failed = self._failed_source(search_result, fetch_result, source.source_id)
                return {
                    "chunks": [],
                    "limitation": (
                        f"{search_result.url} fetch_status={fetch_result.fetch_status} "
                        f"error={fetch_result.error or 'empty_content'}"
                    ),
                    "failed_source": failed,
                }
            chunks = self.evidence_store.add_chunks(source, parsed.chunks)
            return {
                "chunks": chunks,
                "content_origin": content_origin,
            }
        except Exception as exc:  # noqa: BLE001 - one URL must not fail the whole Researcher.
            logger.warning(
                "Page processing failed url=%s exception_class=%s exception_repr=%r",
                getattr(search_result, "url", ""),
                exc.__class__.__name__,
                exc,
            )
            return {
                "chunks": [],
                "limitation": f"{getattr(search_result, 'url', '')} page_processing_error={exc.__class__.__name__}",
                "failed_source": {
                    "url": getattr(search_result, "url", ""),
                    "fetch_status": "page_processing_error",
                    "error": f"{exc.__class__.__name__}: {repr(exc)}",
                },
            }

    async def _select_chunks_with_retriever(
        self,
        task: Any,
        question: str,
        chunks: list[EvidenceChunk],
    ) -> tuple[
        list[EvidenceChunk],
        list[dict[str, Any]],
        dict[str, Any],
        dict[str, Any] | None,
        list[str],
    ]:
        fallback_chunks = chunks[: max(1, self.web_search_config.max_pages_per_task * 2)]
        if not chunks or self.retriever is None:
            return fallback_chunks, [], {}, None, []

        task_id = getattr(task, "id", "")
        filters = {
            "run_id": self.run_id,
            "task_id": task_id,
            "run_task_key": f"{self.run_id}::{task_id}",
            "memory_type": "raw_evidence",
        }
        sources = {source.source_id: source for source in self.evidence_store.sources()}
        try:
            upsert_result = await asyncio.to_thread(
                self.retriever.upsert_chunks,
                chunks,
                run_id=self.run_id,
                task_id=task_id,
                sources=sources,
                memory_type="raw_evidence",
                source_type="web",
            )
            query_text = f"{question} {getattr(task, 'title', '')} {getattr(task, 'objective', '')}"
            search_with_trace = getattr(self.retriever, "hybrid_search_with_trace", None)
            if search_with_trace:
                hits, retrieval_trace = await asyncio.to_thread(
                    search_with_trace,
                    query_text,
                    dense_top_n=max(1, self.retrieval_config.dense_top_n),
                    sparse_top_n=max(1, self.retrieval_config.sparse_top_n),
                    final_top_k=max(1, self.retrieval_config.final_top_k),
                    filters=filters,
                )
            else:
                hits = await asyncio.to_thread(
                    self.retriever.hybrid_search,
                    query_text,
                    dense_top_n=max(1, self.retrieval_config.dense_top_n),
                    sparse_top_n=max(1, self.retrieval_config.sparse_top_n),
                    final_top_k=max(1, self.retrieval_config.final_top_k),
                    filters=filters,
                )
                retrieval_trace = {}
        except Exception as exc:  # noqa: BLE001 - retrieval failure should not break web evidence.
            logger.warning(
                "Vector retrieval failed task_id=%s exception_class=%s exception_repr=%r",
                task_id,
                exc.__class__.__name__,
                exc,
            )
            return fallback_chunks, [], {}, None, [f"Vector retrieval failed: {exc.__class__.__name__}"]

        retrieval_results = [hit.to_dict() for hit in hits]
        if not hits:
            return (
                fallback_chunks,
                retrieval_results,
                retrieval_trace,
                upsert_result.to_dict(),
                ["Vector retrieval returned no hits; using parsed evidence chunks."],
            )
        return [hit.chunk for hit in hits], retrieval_results, retrieval_trace, upsert_result.to_dict(), []
    def _generate_search_queries(self, task: Any, question: str) -> list[str]:
        candidates = [
            f"{question} {task.title}",
            f"{task.objective} {question}",
            f"{question} evidence sources",
            f"{task.title} {task.expected_output}",
        ]
        return self._unique(" ".join(candidate.split()) for candidate in candidates if candidate)[:4]

    @staticmethod
    def _format_evidence_context(chunks: list[EvidenceChunk]) -> str:
        if not chunks:
            return ""
        lines = []
        for chunk in chunks:
            lines.append(
                f"[{chunk.source_id}] {chunk.title}\n"
                f"URL: {chunk.url}\n"
                f"Chunk: {chunk.chunk_id}\n"
                f"Text: {chunk.text[:1200]}"
            )
        return "\n\n".join(lines)

    @staticmethod
    def _quote_from_chunk(chunk: EvidenceChunk) -> dict[str, Any]:
        return {
            "source_id": chunk.source_id,
            "chunk_id": chunk.chunk_id,
            "quote": chunk.text[:500],
            "title": chunk.title,
            "url": chunk.url,
            "published_at": chunk.published_at,
            "retrieved_at": chunk.retrieved_at,
        }

    @staticmethod
    def _normalize_result(
        parsed: Any,
        default: dict[str, Any],
        web_payload: dict[str, Any],
    ) -> dict[str, Any]:
        result = parsed if isinstance(parsed, dict) else dict(default)
        for key in (
            "used_source_ids",
            "evidence_quotes",
            "search_queries",
            "search_results",
            "web_sources",
            "fetch_statuses",
            "failed_sources",
            "retrieval_results",
            "retrieval_trace",
            "vector_upsert",
            "evidence_insufficient",
        ):
            if key not in result:
                if key == "evidence_insufficient":
                    fallback: Any = False
                elif key == "vector_upsert":
                    fallback = None
                else:
                    fallback = []
                result[key] = web_payload.get(key, default.get(key, fallback))
        if "limitations" not in result or not isinstance(result["limitations"], list):
            result["limitations"] = default.get("limitations", [])
        if "evidence" not in result or not isinstance(result["evidence"], list):
            result["evidence"] = web_payload.get("evidence_quotes", default.get("evidence", []))
        return result

    @staticmethod
    def _empty_web_payload() -> dict[str, Any]:
        return {
            "search_queries": [],
            "search_results": [],
            "evidence_chunks": [],
            "evidence_quotes": [],
            "used_source_ids": [],
            "web_sources": [],
            "fetch_statuses": [],
            "failed_sources": [],
            "retrieval_results": [],
            "retrieval_trace": {},
            "vector_upsert": None,
            "limitations": [],
            "evidence_insufficient": False,
        }

    @staticmethod
    def _unique(values: Any) -> list[str]:
        unique: list[str] = []
        for value in values:
            text = str(value).strip()
            if text and text not in unique:
                unique.append(text)
        return unique

    def _fetch_statuses(self) -> list[dict[str, Any]]:
        statuses: list[dict[str, Any]] = []
        for source in self.evidence_store.sources():
            statuses.append(
                self._fetch_status_by_source_id.get(
                    source.source_id,
                    {
                        "source_id": source.source_id,
                        "url": source.url,
                        "fetch_status": source.fetch_status,
                    },
                )
            )
        return statuses

    @staticmethod
    def _successful_source_count(outputs: list[dict[str, Any]]) -> int:
        source_ids: set[str] = set()
        for output in outputs:
            for chunk in output.get("chunks", []):
                source_ids.add(chunk.source_id)
        return len(source_ids)

    def _can_use_raw_content(self, search_result: Any) -> bool:
        return (
            self.web_search_config.allow_raw_content_fallback
            and getattr(search_result, "provider", "") == "tavily"
            and bool(getattr(search_result, "raw_content", None))
        )

    @staticmethod
    def _failed_source(search_result: Any, fetch_result: Any, source_id: str | None = None) -> dict[str, Any]:
        return {
            "source_id": source_id,
            "title": getattr(search_result, "title", ""),
            "url": getattr(search_result, "url", ""),
            "fetch_status": getattr(fetch_result, "fetch_status", "unknown"),
            "error": getattr(fetch_result, "error", None),
            "status_code": getattr(fetch_result, "status_code", None),
            "content_origin": getattr(fetch_result, "content_origin", "direct_fetch"),
            "diagnostics": getattr(fetch_result, "diagnostics", None),
        }

    def _record_fetch_status(self, source_id: str, search_result: Any, fetch_result: Any) -> None:
        self._fetch_status_by_source_id[source_id] = {
            "source_id": source_id,
            "title": getattr(search_result, "title", ""),
            "url": getattr(search_result, "url", ""),
            "fetch_status": getattr(fetch_result, "fetch_status", "unknown"),
            "error": getattr(fetch_result, "error", None),
            "status_code": getattr(fetch_result, "status_code", None),
            "content_origin": getattr(fetch_result, "content_origin", "direct_fetch"),
            "attempts": getattr(fetch_result, "attempts", 0),
            "elapsed_seconds": getattr(fetch_result, "elapsed_seconds", 0.0),
            "diagnostics": getattr(fetch_result, "diagnostics", None),
        }
