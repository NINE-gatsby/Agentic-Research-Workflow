from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from context import ContextConfig, ContextManager, ContextPackage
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
        context_config: ContextConfig | None = None,
        context_manager: ContextManager | None = None,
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
        self.context_config = context_config or ContextConfig.from_env()
        self.context_manager = context_manager or ContextManager(self.context_config)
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
        base_context = self._result_context_fields(web_payload)
        if web_payload.get("evidence_quotes"):
            used_source_ids = list(web_payload.get("used_source_ids", []))
            citation = CitationFormatter.inline(used_source_ids)
            first_quotes = web_payload.get("evidence_quotes", [])[:2]
            key_points = [
                f"{task.objective} {citation}".strip(),
                "Web evidence has been converted to EvidenceChunk and remains traceable by source_id and chunk_id.",
            ]
            key_points.extend(str(item.get("quote", "")) for item in first_quotes)
            return {
                "summary": f"{task.title}: evidence-driven analysis for '{question}' {citation}".strip(),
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
                "evidence_insufficient": False,
                "limitations": [
                    "This stage provides traceable citations but does not perform strict claim-level verification.",
                    *list(web_payload.get("limitations", [])),
                ],
                **base_context,
            }

        if web_payload.get("evidence_insufficient"):
            return {
                "summary": f"{task.title}: web search did not produce usable page evidence for this subtask.",
                "key_points": [
                    "Search returned candidate sources, but fetching, parsing, fallback content, or context selection produced no usable EvidenceChunk.",
                    "The pipeline does not turn snippets or model priors into fake web evidence.",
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
                    "Evidence is insufficient: no final context evidence block was selected.",
                    *list(web_payload.get("limitations", [])),
                ],
                **base_context,
            }

        memory_hint = "; shared memory used" if related_memory else ""
        return {
            "summary": f"{task.title}: subtask analysis for '{question}' completed{memory_hint}.",
            "key_points": [
                f"{task.objective}",
                "Record workflow state for every reasoning and execution step.",
                "Engineering prototypes should preserve mock mode, repeatable runs, and inspectable logs.",
            ],
            "evidence": [
                {
                    "source": "sample_sources.md",
                    "quote": "The local knowledge base emphasizes DAG scheduling, shared memory, and evaluation loops as core prototype capabilities.",
                    "confidence": 0.82,
                }
            ],
            "limitations": [
                "Without web search, factual coverage depends on the local knowledge base and model priors.",
                "Mock mode demonstrates workflow behavior and does not represent real LLM output quality.",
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
            **base_context,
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
            knowledge_base=self._format_knowledge_base(knowledge_base),
            search_queries=web_payload.get("search_queries", []),
            web_evidence=web_payload.get("context_prompt")
            or self._format_evidence_context(web_payload.get("evidence_chunks", [])),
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

        (
            selected_chunks,
            retrieval_results,
            retrieval_trace,
            vector_upsert,
            retrieval_limitations,
            context_package,
        ) = await self._select_chunks_with_retriever(task, question, chunks)
        limitations.extend(retrieval_limitations)
        if context_package:
            used_source_ids = list(context_package.used_source_ids)
            used_chunk_ids = list(context_package.used_chunk_ids)
        else:
            used_source_ids = self._unique([chunk.source_id for chunk in selected_chunks])
            used_chunk_ids = self._unique([chunk.chunk_id for chunk in selected_chunks])
        evidence_quotes = [self._quote_from_chunk(chunk) for chunk in selected_chunks]
        web_sources = self.evidence_store.source_dicts()
        fetch_statuses = self._fetch_statuses()
        evidence_insufficient = not selected_chunks
        context_stats = self._context_stats(context_package)

        return {
            "search_queries": queries,
            "search_results": [result.to_dict() for result in unique_results],
            "evidence_chunks": selected_chunks,
            "evidence_quotes": evidence_quotes,
            "used_source_ids": used_source_ids,
            "used_chunk_ids": used_chunk_ids,
            "web_sources": web_sources,
            "fetch_statuses": fetch_statuses,
            "failed_sources": failed_sources,
            "retrieval_results": retrieval_results,
            "retrieval_trace": retrieval_trace,
            "vector_upsert": vector_upsert,
            "context_package": context_package.to_dict() if context_package else {},
            "context_prompt": context_package.format_for_prompt() if context_package else "",
            "context_stats": context_stats,
            "context_warnings": list(context_package.warnings if context_package else []),
            "compression_ratio": context_package.compression_ratio if context_package else 0.0,
            "original_token_count": context_package.original_token_count if context_package else 0,
            "selected_token_count": context_package.selected_token_count if context_package else 0,
            "discarded_count": len(context_package.discarded_items) if context_package else 0,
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
        ContextPackage | None,
    ]:
        fallback_chunks = chunks[: max(1, self.web_search_config.max_pages_per_task * 2)]
        task_id = getattr(task, "id", "")
        query_text = f"{question} {getattr(task, 'title', '')} {getattr(task, 'objective', '')}"
        if not chunks:
            context_package = self._build_context_package(task, query_text, [])
            return [], [], {}, None, [], context_package
        if self.retriever is None:
            context_package = self._build_context_package(task, query_text, fallback_chunks)
            return self._chunks_from_context(context_package, fallback_chunks), [], {}, None, [], context_package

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
            search_with_trace = getattr(self.retriever, "hybrid_search_with_trace", None)
            if search_with_trace:
                hits, retrieval_trace = await asyncio.to_thread(
                    search_with_trace,
                    query_text,
                    dense_top_n=max(1, self.retrieval_config.dense_top_n),
                    sparse_top_n=max(1, self.retrieval_config.sparse_top_n),
                    final_top_k=max(1, self.retrieval_config.final_top_k, self.context_config.candidate_top_k),
                    filters=filters,
                )
            else:
                hits = await asyncio.to_thread(
                    self.retriever.hybrid_search,
                    query_text,
                    dense_top_n=max(1, self.retrieval_config.dense_top_n),
                    sparse_top_n=max(1, self.retrieval_config.sparse_top_n),
                    final_top_k=max(1, self.retrieval_config.final_top_k, self.context_config.candidate_top_k),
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
            context_package = self._build_context_package(task, query_text, fallback_chunks)
            return (
                self._chunks_from_context(context_package, fallback_chunks),
                [],
                {},
                None,
                [f"Vector retrieval failed: {exc.__class__.__name__}"],
                context_package,
            )

        retrieval_results = [hit.to_dict() for hit in hits]
        if not hits:
            context_package = self._build_context_package(task, query_text, fallback_chunks)
            return (
                self._chunks_from_context(context_package, fallback_chunks),
                retrieval_results,
                retrieval_trace,
                upsert_result.to_dict(),
                ["Vector retrieval returned no hits; using parsed evidence chunks."],
                context_package,
            )
        context_package = self._build_context_package(task, query_text, hits)
        return (
            self._chunks_from_context(context_package, [hit.chunk for hit in hits]),
            retrieval_results,
            retrieval_trace,
            upsert_result.to_dict(),
            [],
            context_package,
        )

    def _build_context_package(
        self,
        task: Any,
        query_text: str,
        candidates: list[Any],
    ) -> ContextPackage | None:
        if not self.context_config.enabled:
            return None
        try:
            return self.context_manager.build_context(
                query=query_text,
                task=task,
                candidates=candidates,
                token_budget=self.context_config.researcher_context_budget,
                mode="researcher",
                run_id=self.run_id,
            )
        except Exception as exc:  # noqa: BLE001 - context compression must degrade safely.
            logger.warning(
                "ContextManager failed task_id=%s exception_class=%s exception_repr=%r",
                getattr(task, "id", ""),
                exc.__class__.__name__,
                exc,
            )
            return None

    @staticmethod
    def _chunks_from_context(
        context_package: ContextPackage | None,
        fallback_chunks: list[EvidenceChunk],
    ) -> list[EvidenceChunk]:
        if context_package is None:
            return fallback_chunks
        chunks: list[EvidenceChunk] = []
        for block in context_package.evidence_blocks:
            chunks.append(
                EvidenceChunk(
                    chunk_id=block.chunk_id,
                    source_id=block.source_id,
                    text=block.selected_text,
                    position=0,
                    title=block.title,
                    url=block.url,
                    published_at=block.published_at,
                    retrieved_at=block.retrieved_at,
                )
            )
        return chunks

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
                f"Text: {chunk.text}"
            )
        return "\n\n".join(lines)

    @staticmethod
    def _quote_from_chunk(chunk: EvidenceChunk) -> dict[str, Any]:
        return {
            "source_id": chunk.source_id,
            "chunk_id": chunk.chunk_id,
            "quote": chunk.text,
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
        for key, value in ResearcherAgent._result_context_fields(web_payload).items():
            if key not in result:
                result[key] = value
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
            "used_chunk_ids": [],
            "web_sources": [],
            "fetch_statuses": [],
            "failed_sources": [],
            "retrieval_results": [],
            "retrieval_trace": {},
            "vector_upsert": None,
            "context_package": {},
            "context_stats": {"context_compression_enabled": False, "context_manager_version": "context-manager-v1"},
            "context_warnings": [],
            "compression_ratio": 0.0,
            "original_token_count": 0,
            "selected_token_count": 0,
            "discarded_count": 0,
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

    @staticmethod
    def _result_context_fields(web_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "used_chunk_ids": list(web_payload.get("used_chunk_ids", [])),
            "context_package": web_payload.get("context_package", {}),
            "context_stats": web_payload.get("context_stats", {}),
            "context_warnings": list(web_payload.get("context_warnings", [])),
            "compression_ratio": web_payload.get("compression_ratio", 0.0),
            "original_token_count": web_payload.get("original_token_count", 0),
            "selected_token_count": web_payload.get("selected_token_count", 0),
            "discarded_count": web_payload.get("discarded_count", 0),
        }

    @staticmethod
    def _context_stats(context_package: ContextPackage | None) -> dict[str, Any]:
        if context_package is None:
            return {
                "context_compression_enabled": False,
                "context_manager_version": "context-manager-v1",
            }
        return {
            "context_compression_enabled": True,
            "context_manager_version": context_package.context_manager_version,
            "token_counter": context_package.token_counter,
            "tokenizer_name": context_package.tokenizer_name,
            "candidate_count": context_package.original_candidate_count,
            "retrieved_candidate_count": context_package.retrieved_candidate_count,
            "valid_candidate_count": context_package.valid_candidate_count,
            "deduplicated_candidate_count": context_package.deduplicated_candidate_count,
            "discarded_count": context_package.discarded_count,
            "exact_duplicate_count": context_package.exact_duplicate_count,
            "near_duplicate_count": context_package.near_duplicate_count,
            "selected_block_count": context_package.selected_block_count,
            "selected_source_count": context_package.selected_source_count,
            "distinct_domain_count": context_package.distinct_domain_count,
            "original_token_count": context_package.original_token_count,
            "selected_token_count": context_package.selected_token_count,
            "compression_ratio": context_package.compression_ratio,
            "discarded_reasons": context_package.discarded_reasons,
            "fallback_used": context_package.fallback_used,
            "warnings": context_package.warnings,
            "used_source_ids": context_package.used_source_ids,
            "used_chunk_ids": context_package.used_chunk_ids,
        }

    @staticmethod
    def _format_knowledge_base(knowledge_base: str, max_chars: int = 4000) -> str:
        if len(knowledge_base) <= max_chars:
            return knowledge_base
        paragraphs = [part.strip() for part in knowledge_base.split("\n\n") if part.strip()]
        selected: list[str] = []
        total = 0
        for paragraph in paragraphs:
            next_total = total + len(paragraph) + 2
            if next_total > max_chars:
                break
            selected.append(paragraph)
            total = next_total
        return "\n\n".join(selected) if selected else knowledge_base[:max_chars]