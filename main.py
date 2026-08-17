from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from agents import BlueAgent, EvaluatorAgent, PlannerAgent, RedAgent, ResearcherAgent, SynthesizerAgent
from context import ContextConfig
from eval.claim_verifier import (
    ClaimVerifier,
    extract_citation_ids,
    remove_citation_ids,
    split_reference_section,
)
from eval.refiner_guard import evaluate_refiner_candidate
from eval.metrics import compute_rule_metrics
from llm import LLMClient
from memory import MemoryStore
from retrieval import WebPageFetcher
from retrieval.citation_formatter import CitationFormatter
from retrieval.search import WebSearchConfig, create_search_provider
from retrieval.source_policy import DEFAULT_USER_AGENT
from retrieval.vector import VectorRetrievalConfig, create_retriever
from runtime_profiles import (
    RUNTIME_PROFILE_NAMES,
    profile_value,
    resolve_runtime_profile,
    runtime_profile_defaults,
)
from workflow import DAGScheduler, ResearchTask


ROOT = Path(__file__).resolve().parent


def load_knowledge() -> str:
    path = ROOT / "data" / "knowledge" / "sample_sources.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _safe_slug(text: str, max_len: int = 50) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", text, flags=re.UNICODE).strip("_")
    return (slug[:max_len] or "report").lower()




def _runtime_profile_defaults(profile: str | None) -> dict[str, Any]:
    return runtime_profile_defaults(profile)


def _profile_value(explicit: Any, profile_values: dict[str, Any], key: str) -> Any:
    return profile_value(explicit, profile_values, key)
async def run_pipeline(
    question: str,
    provider: str = "mock",
    concurrency: int = 3,
    enable_red_blue: bool = True,
    enable_memory: bool = True,
    enable_web_search: bool = False,
    search_provider: str | None = None,
    max_search_results: int | None = None,
    max_pages_per_task: int | None = None,
    vector_store: str | None = None,
    qdrant_mode: str | None = None,
    qdrant_url: str | None = None,
    qdrant_collection: str | None = None,
    embedding_model: str | None = None,
    retrieval_mode: str | None = None,
    sparse_backend: str | None = None,
    bm25_model: str | None = None,
    bm25_tokenizer: str | None = None,
    hybrid_fusion: str | None = None,
    dense_top_n: int | None = None,
    sparse_top_n: int | None = None,
    final_top_k: int | None = None,
    enable_reranker: bool | None = None,
    enable_context_compression: bool | None = None,
    researcher_context_budget: int | None = None,
    synthesizer_context_budget: int | None = None,
    context_candidate_top_k: int | None = None,
    max_chunks_per_source: int | None = None,
    max_sources_per_domain: int | None = None,
    near_duplicate_threshold: float | None = None,
    keep_neighbor_sentences: bool | None = None,
    runtime_profile: str | None = None,
    validation_sample_limit: int = 20,
    save_outputs: bool = False,
) -> dict[str, Any]:
    llm_client = LLMClient(provider=provider)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    runtime_resolution = resolve_runtime_profile(
        runtime_profile=runtime_profile,
        search_provider=search_provider,
        vector_store=vector_store,
        qdrant_mode=qdrant_mode,
        qdrant_url=qdrant_url,
        qdrant_collection=qdrant_collection,
        embedding_model=embedding_model,
        retrieval_mode=retrieval_mode,
        sparse_backend=sparse_backend,
        bm25_model=bm25_model,
        bm25_tokenizer=bm25_tokenizer,
        hybrid_fusion=hybrid_fusion,
        dense_top_n=dense_top_n,
        sparse_top_n=sparse_top_n,
        final_top_k=final_top_k,
        enable_reranker=enable_reranker,
        enable_context_compression=enable_context_compression,
        researcher_context_budget=researcher_context_budget,
        synthesizer_context_budget=synthesizer_context_budget,
        context_candidate_top_k=context_candidate_top_k,
        max_chunks_per_source=max_chunks_per_source,
        max_sources_per_domain=max_sources_per_domain,
        near_duplicate_threshold=near_duplicate_threshold,
        keep_neighbor_sentences=keep_neighbor_sentences,
    )
    runtime_profile_name = runtime_resolution.runtime_profile
    search_provider_name = runtime_resolution.search_provider
    vector_config = runtime_resolution.vector_config
    context_config = runtime_resolution.context_config
    web_search_config = WebSearchConfig(
        enabled=enable_web_search,
        provider=search_provider_name,
        max_search_results=max(1, max_search_results or _env_int("SEARCH_MAX_RESULTS", 3)),
        max_pages_per_task=max(1, max_pages_per_task or _env_int("MAX_PAGES_PER_TASK", 4)),
        max_content_chars=max(500, _env_int("WEB_MAX_CONTENT_CHARS", 8000)),
        search_concurrency=max(1, min(concurrency, 4)),
        fetch_timeout=max(1.0, _env_float("WEB_FETCH_TIMEOUT", 10.0)),
        max_response_bytes=max(10_000, _env_int("WEB_MAX_RESPONSE_BYTES", 1_500_000)),
        max_fetch_attempts_per_task=max(1, _env_int("WEB_MAX_FETCH_ATTEMPTS_PER_TASK", max_pages_per_task or 4)),
        allow_raw_content_fallback=_env_bool("TAVILY_ALLOW_RAW_CONTENT_FALLBACK", False),
    )
    search_provider_instance = create_search_provider(search_provider_name) if enable_web_search else None
    retriever = create_retriever(vector_config) if enable_web_search and vector_config.enabled() else None
    web_fetcher = (
        WebPageFetcher(
            timeout=web_search_config.fetch_timeout,
            user_agent=os.getenv("WEB_USER_AGENT", DEFAULT_USER_AGENT),
            max_response_bytes=web_search_config.max_response_bytes,
            static_pages=search_provider_instance.static_pages() if search_provider_instance else {},
        )
        if enable_web_search
        else None
    )
    try:
        planner = PlannerAgent(llm_client)
        researcher = ResearcherAgent(
            llm_client,
            web_search_config=web_search_config,
            search_provider=search_provider_instance,
            web_fetcher=web_fetcher,
            retriever=retriever,
            run_id=run_id,
            retrieval_config=vector_config,
            context_config=context_config,
        )
        synthesizer = SynthesizerAgent(llm_client, context_config=context_config)
        red_agent = RedAgent(llm_client)
        blue_agent = BlueAgent(llm_client)
        claim_verifier = ClaimVerifier(llm_client)
        evaluator_agent = EvaluatorAgent(llm_client)
        knowledge_base = load_knowledge()
        memory_store = MemoryStore(ROOT / "outputs" / "logs" / "memory.sqlite") if enable_memory else None

        planned_tasks = planner.plan(question)
        tasks = [ResearchTask.from_dict(item) for item in planned_tasks]
        scheduler = DAGScheduler(
            tasks=tasks,
            task_executor=researcher,
            question=question,
            memory_store=memory_store,
            knowledge_base=knowledge_base,
            max_concurrency=concurrency,
            timeout=_env_float("TASK_TIMEOUT_SECONDS", 60.0 if enable_web_search else 20.0),
            max_retries=1,
        )
        try:
            completed_tasks = await scheduler.execute()
        finally:
            if web_fetcher is not None:
                await web_fetcher.aclose()
        deduplicated_count = memory_store.deduplicate() if memory_store else 0
        memory_conflicts = memory_store.detect_conflict() if memory_store else []
        memories = memory_store.search_memory(question, top_k=10) if memory_store else []
        task_results: list[dict[str, Any]] = [
            {"task": task.to_dict(), "result": task.result or {}} for task in completed_tasks
        ]
        used_sources = CitationFormatter.sources_from_task_results(task_results)
        web_sources = _collect_web_sources(task_results)
        search_queries = _collect_search_queries(task_results)
        fetch_statuses = _collect_fetch_statuses(task_results)
        fetch_summary = _summarize_fetch_statuses(fetch_statuses)
        retrieval_results = _collect_retrieval_results(task_results)
        retrieval_traces = _collect_retrieval_traces(task_results)
        vector_upserts = _collect_vector_upserts(task_results)
        collection_info = _collect_collection_info(retriever)
        retriever_info = _collect_retriever_info(retriever)

        initial_report = await synthesizer.run(question, task_results, memories)
        synthesized_task_results = getattr(synthesizer, "last_task_results", task_results) or task_results
        used_sources = CitationFormatter.sources_from_task_results(synthesized_task_results)
        synthesizer_context_package = (
            synthesizer.last_context_package.to_dict() if getattr(synthesizer, "last_context_package", None) else {}
        )
        context_packages = _collect_context_packages(task_results, synthesizer_context_package)
        context_summary = _summarize_context_packages(context_packages)
        allowed_source_ids = (
            list(synthesizer_context_package.get("used_source_ids", []))
            if synthesizer_context_package
            else [str(source.get("source_id")) for source in used_sources if source.get("source_id")]
        )
        refiner_evidence_blocks = (
            list(synthesizer_context_package.get("evidence_blocks", []))
            if synthesizer_context_package
            else []
        )
        final_report = initial_report
        red_reviews: list[dict[str, Any]] = []
        blue_actions: list[dict[str, Any]] = []
        refiner_guard: dict[str, Any] = {"rounds": []}

        if enable_red_blue:
            final_report, red_reviews, blue_actions, refiner_guard = await _run_refiner_rounds(
                report=final_report,
                question=question,
                red_agent=red_agent,
                blue_agent=blue_agent,
                allowed_source_ids=allowed_source_ids,
                evidence_blocks=refiner_evidence_blocks,
            )

        citation_validation = validate_report_citations_text(final_report, allowed_source_ids)
        if citation_validation["illegal_citations"]:
            final_report = strip_illegal_citations(final_report, citation_validation["illegal_citations"], used_sources)
            citation_validation = validate_report_citations_text(final_report, allowed_source_ids)
        used_sources = [source for source in used_sources if str(source.get("source_id")) in citation_validation["report_citations"]]
        final_report = CitationFormatter.ensure_reference_section(_report_body(final_report), used_sources)
        citation_validation = validate_report_citations_text(final_report, allowed_source_ids)
        claim_validation = await asyncio.to_thread(
            claim_verifier.audit,
            final_report,
            allowed_source_ids,
            refiner_evidence_blocks,
        )
        faithfulness_validation = {
            "citation_validation_passed": citation_validation["citation_validation_passed"],
            "claim_validation_passed": claim_validation["claim_validation_passed"],
            "faithfulness_validation_passed": (
                citation_validation["citation_validation_passed"]
                and claim_validation["claim_validation_passed"]
            ),
        }

        runtime_config = _runtime_config_dict(
            runtime_profile=runtime_profile_name,
            enable_web_search=enable_web_search,
            search_provider_name=search_provider_name if enable_web_search else "disabled",
            vector_config=vector_config,
            context_config=context_config,
        )

        evaluation = await evaluator_agent.evaluate(final_report, question, red_reviews)
        rule_metrics = compute_rule_metrics(final_report, red_reviews=red_reviews)
        logs = {
            "mode": "dag_scheduler",
            "run_id": run_id,
            "runtime_profile": runtime_profile_name,
            "runtime_config": runtime_config,
            "scheduler_logs": scheduler.logs,
            "concurrency": concurrency,
            "enable_red_blue": enable_red_blue,
            "enable_memory": enable_memory,
            "enable_web_search": enable_web_search,
            "search_provider": search_provider_name if enable_web_search else "disabled",
            "search_queries": search_queries,
            "web_source_count": len(web_sources),
            "used_source_count": len(used_sources),
            "fetch_statuses": fetch_statuses,
            "fetch_summary": fetch_summary,
            "vector_store": vector_config.vector_store if enable_web_search else "none",
            "retrieval_config": vector_config.to_safe_dict(),
            "retriever_info": retriever_info,
            "collection_info": collection_info,
            "retrieval_results": retrieval_results,
            "retrieval_traces": retrieval_traces,
            "vector_upserts": vector_upserts,
            "context_compression_enabled": context_config.enabled,
            "context_config": context_config.to_dict(),
            "context_packages": context_packages,
            "context_summary": context_summary,
            "citation_validation": citation_validation,
            "claim_validation": claim_validation,
            "faithfulness_validation": faithfulness_validation,
            "memory_count": len(memories),
            "deduplicated_memory_count": deduplicated_count,
            "memory_conflicts": memory_conflicts,
            "red_reviews": red_reviews,
            "blue_actions": blue_actions,
            "refiner_guard": refiner_guard,
            "evaluation": evaluation,
            "rule_metrics": rule_metrics,
        }

        output_paths: dict[str, Any] = {}
        context_package_paths: list[str] = []
        if save_outputs:
            validation_paths = save_validation_outputs(
                run_id=run_id,
                question=question,
                report=final_report,
                runtime_config=runtime_config,
                tasks=[task.to_dict() for task in completed_tasks],
                task_results=task_results,
                context_packages=context_packages,
                context_summary=context_summary,
                used_sources=used_sources,
                web_sources=web_sources,
                fetch_summary=fetch_summary,
                fetch_statuses=fetch_statuses,
                retrieval_results=retrieval_results,
                retrieval_traces=retrieval_traces,
                vector_upserts=vector_upserts,
                collection_info=collection_info,
                retriever_info=retriever_info,
                citation_validation=citation_validation,
                claim_validation=claim_validation,
                faithfulness_validation=faithfulness_validation,
                refiner_guard=refiner_guard,
                sample_limit=validation_sample_limit,
            )
            context_package_paths = validation_paths.get("context_packages", [])
            output_paths = save_report_and_logs(
                question=question,
                report=final_report,
                payload={
                    "question": question,
                    "run_id": run_id,
                    "runtime_config": runtime_config,
                    "tasks": _task_summary_rows(task_results),
                    "evaluation": evaluation,
                    "rule_metrics": rule_metrics,
                    "used_sources": used_sources,
                    "fetch_summary": fetch_summary,
                    "context_summary": context_summary,
                    "citation_validation": citation_validation,
                    "claim_validation": claim_validation,
                    "faithfulness_validation": faithfulness_validation,
                    "refiner_guard": refiner_guard,
                    "collection_info": collection_info,
                    "retriever_info": retriever_info,
                    "validation_dir": validation_paths.get("validation_dir"),
                },
            )
            output_paths.update(validation_paths)

        response = {
            "question": question,
            "tasks": [task.to_dict() for task in completed_tasks],
            "task_results": task_results,
            "synthesized_task_results": synthesized_task_results,
            "initial_report": initial_report,
            "final_report": final_report,
            "red_reviews": red_reviews,
            "blue_actions": blue_actions,
            "refiner_guard": refiner_guard,
            "evaluation": evaluation,
            "rule_metrics": rule_metrics,
            "memories": memories,
            "used_sources": used_sources,
            "web_sources": web_sources,
            "search_queries": search_queries,
            "fetch_statuses": fetch_statuses,
            "fetch_summary": fetch_summary,
            "retrieval_results": retrieval_results,
            "retrieval_traces": retrieval_traces,
            "vector_upserts": vector_upserts,
            "context_packages": context_packages,
            "context_summary": context_summary,
            "citation_validation": citation_validation,
            "claim_validation": claim_validation,
            "faithfulness_validation": faithfulness_validation,
            "runtime_config": runtime_config,
            "context_package_paths": context_package_paths,
            "collection_info": collection_info,
            "retriever_info": retriever_info,
            "run_id": run_id,
            "logs": logs,
            "output_paths": output_paths,
        }
        return response
    finally:
        if web_fetcher is not None:
            await web_fetcher.aclose()
        if retriever is not None:
            retriever.close()


async def _run_refiner_rounds(
    *,
    report: str,
    question: str,
    red_agent: Any,
    blue_agent: Any,
    allowed_source_ids: list[str],
    evidence_blocks: list[dict[str, Any]],
    max_rounds: int = 2,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    last_safe_report = report
    red_reviews: list[dict[str, Any]] = []
    accepted_actions: list[dict[str, Any]] = []
    guard_rounds: list[dict[str, Any]] = []

    for round_index in range(1, max_rounds + 1):
        review = await red_agent.review(last_safe_report, question)
        red_reviews.append(review)
        high_issues = [
            issue for issue in review.get("issues", []) if issue.get("severity") == "high"
        ]
        if not high_issues:
            break
        repair_result = await blue_agent.repair(
            last_safe_report,
            high_issues,
            question=question,
            round_index=round_index,
            allowed_source_ids=allowed_source_ids,
            evidence_blocks=evidence_blocks,
        )
        candidate_report = repair_result.get("revised_report", last_safe_report)
        if not isinstance(candidate_report, str):
            candidate_report = last_safe_report
        guard_result = evaluate_refiner_candidate(
            last_safe_report,
            candidate_report,
            allowed_source_ids,
            evidence_blocks,
            round_index=round_index,
        )
        guard_record = guard_result.to_dict()
        guard_record.update(
            {
                "input_report_chars": len(last_safe_report),
                "candidate_report_chars": len(candidate_report),
                "candidate_action_count": len(repair_result.get("actions", [])),
            }
        )
        guard_rounds.append(guard_record)
        if guard_result.accepted:
            last_safe_report = candidate_report
            accepted_actions.extend(repair_result.get("actions", []))

    return last_safe_report, red_reviews, accepted_actions, {"rounds": guard_rounds}

def _collect_context_packages(
    task_results: list[dict[str, Any]],
    synthesizer_context_package: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    packages: list[dict[str, Any]] = []
    for item in task_results:
        task = item.get("task", {}) if isinstance(item, dict) else {}
        result = item.get("result", {}) if isinstance(item, dict) else {}
        package = result.get("context_package") if isinstance(result, dict) else None
        if isinstance(package, dict) and package:
            row = dict(package)
            row.setdefault("task_id", task.get("id"))
            row.setdefault("mode", "researcher")
            packages.append(row)
    if synthesizer_context_package:
        row = dict(synthesizer_context_package)
        row["task_id"] = None
        row["mode"] = "synthesizer"
        packages.append(row)
    return packages


def _summarize_context_packages(context_packages: list[dict[str, Any]]) -> dict[str, Any]:
    if not context_packages:
        return {
            "package_count": 0,
            "selected_block_count": 0,
            "selected_source_count": 0,
            "original_token_count": 0,
            "selected_token_count": 0,
            "compression_ratio": 0.0,
            "discarded_reasons": {},
            "warnings": [],
        }
    discarded_reasons: dict[str, int] = {}
    warnings: list[str] = []
    original_tokens = 0
    selected_tokens = 0
    selected_blocks = 0
    selected_sources: set[str] = set()
    domains: set[str] = set()
    for package in context_packages:
        original_tokens += int(package.get("original_token_count") or 0)
        selected_tokens += int(package.get("selected_token_count") or 0)
        selected_blocks += int(package.get("selected_block_count") or 0)
        selected_sources.update(str(item) for item in package.get("used_source_ids", []) if item)
        for block in package.get("evidence_blocks", []):
            if isinstance(block, dict) and block.get("domain"):
                domains.add(str(block["domain"]))
        for reason, count in dict(package.get("discarded_reasons") or {}).items():
            discarded_reasons[str(reason)] = discarded_reasons.get(str(reason), 0) + int(count or 0)
        warnings.extend(str(item) for item in package.get("warnings", []) if item)
    ratio = float(selected_tokens) / float(original_tokens) if original_tokens else 0.0
    return {
        "package_count": len(context_packages),
        "selected_block_count": selected_blocks,
        "selected_source_count": len(selected_sources),
        "distinct_domain_count": len(domains),
        "original_token_count": original_tokens,
        "selected_token_count": selected_tokens,
        "compression_ratio": round(ratio, 4),
        "discarded_reasons": discarded_reasons,
        "warnings": warnings,
    }

def _collect_retriever_info(retriever: Any | None) -> dict[str, Any]:
    if retriever is None:
        return {"reranker_skipped": True, "reranker_model": "disabled", "reranker_kind": "disabled"}
    info = getattr(retriever, "reranker_info", None)
    if not info:
        return {}
    try:
        return dict(info())
    except Exception as exc:  # noqa: BLE001 - retriever info should not break pipeline output.
        return {"error": f"{exc.__class__.__name__}: {exc}"}

def _collect_collection_info(retriever: Any | None) -> dict[str, Any]:
    if retriever is None:
        return {}
    info = getattr(retriever, "collection_info", None)
    if not info:
        return {}
    try:
        return dict(info())
    except Exception as exc:  # noqa: BLE001 - collection info should not break pipeline output.
        return {"error": f"{exc.__class__.__name__}: {exc}"}


def _collect_search_queries(task_results: list[dict[str, Any]]) -> list[str]:
    queries: list[str] = []
    for item in task_results:
        result = item.get("result", {})
        if not isinstance(result, dict):
            continue
        for query in result.get("search_queries", []):
            query = str(query)
            if query and query not in queries:
                queries.append(query)
    return queries


def _collect_web_sources(task_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    for item in task_results:
        result = item.get("result", {})
        if not isinstance(result, dict):
            continue
        for source in result.get("web_sources", []):
            if isinstance(source, dict) and source.get("source_id"):
                sources[str(source["source_id"])] = source
    return [sources[key] for key in sorted(sources, key=_source_sort_key)]


def _collect_fetch_statuses(task_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    statuses: dict[str, dict[str, Any]] = {}
    for item in task_results:
        result = item.get("result", {})
        if not isinstance(result, dict):
            continue
        for status in result.get("fetch_statuses", []):
            if isinstance(status, dict) and status.get("source_id"):
                statuses[str(status["source_id"])] = status
    return [statuses[key] for key in sorted(statuses, key=_source_sort_key)]


def _collect_retrieval_results(task_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in task_results:
        task = item.get("task", {})
        result = item.get("result", {})
        if not isinstance(result, dict):
            continue
        for hit in result.get("retrieval_results", []):
            if isinstance(hit, dict):
                row = dict(hit)
                row["task_id"] = task.get("id")
                rows.append(row)
    return rows

def _collect_retrieval_traces(task_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in task_results:
        task = item.get("task", {})
        result = item.get("result", {})
        if not isinstance(result, dict):
            continue
        trace = result.get("retrieval_trace")
        if isinstance(trace, dict) and trace:
            row = dict(trace)
            row["task_id"] = task.get("id")
            rows.append(row)
    return rows

def _collect_vector_upserts(task_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in task_results:
        task = item.get("task", {})
        result = item.get("result", {})
        if not isinstance(result, dict):
            continue
        upsert = result.get("vector_upsert")
        if isinstance(upsert, dict):
            row = dict(upsert)
            row["task_id"] = task.get("id")
            rows.append(row)
    return rows


def _summarize_fetch_statuses(fetch_statuses: list[dict[str, Any]]) -> dict[str, Any]:
    success_statuses = {"success", "fallback_success"}
    success = [item for item in fetch_statuses if item.get("fetch_status") in success_statuses]
    failed = [item for item in fetch_statuses if item.get("fetch_status") not in success_statuses]
    fallback = [
        item
        for item in success
        if item.get("content_origin") in {"tavily_raw_content", "tavily_extract"}
    ]
    domains = set()
    for item in success:
        url = str(item.get("url") or "")
        try:
            domains.add(urlparse(url).netloc.lower())
        except Exception:
            continue
    domains.discard("")
    return {
        "success": len(success),
        "failed": len(failed),
        "fallback_success": len(fallback),
        "distinct_success_domains": len(domains),
        "total": len(fetch_statuses),
    }


def _source_sort_key(source_id: str) -> int:
    try:
        return int(str(source_id).lstrip("S"))
    except ValueError:
        return 10_000


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}

def _runtime_config_dict(
    *,
    runtime_profile: str,
    enable_web_search: bool,
    search_provider_name: str,
    vector_config: VectorRetrievalConfig,
    context_config: ContextConfig,
) -> dict[str, Any]:
    return {
        "runtime_profile": runtime_profile,
        "enable_web_search": enable_web_search,
        "search_provider": search_provider_name,
        "vector_store": vector_config.vector_store if enable_web_search else "none",
        "qdrant_mode": vector_config.qdrant_mode,
        "qdrant_url": vector_config.qdrant_url,
        "qdrant_collection": vector_config.qdrant_collection,
        "sparse_backend": vector_config.sparse_backend,
        "bm25_model": vector_config.bm25_model,
        "bm25_tokenizer": vector_config.bm25_tokenizer,
        "retrieval_mode": vector_config.retrieval_mode,
        "fusion_backend": f"qdrant_fusion_query_{vector_config.hybrid_fusion}"
        if vector_config.sparse_backend == "qdrant_bm25"
        else "python_rrf",
        "dense_top_n": vector_config.dense_top_n,
        "sparse_top_n": vector_config.sparse_top_n,
        "final_top_k": vector_config.final_top_k,
        "embedding_model": vector_config.embedding_model,
        "context_compression_enabled": context_config.enabled,
        "context_candidate_top_k": context_config.candidate_top_k,
        "researcher_context_budget": context_config.researcher_context_budget,
        "synthesizer_context_budget": context_config.synthesizer_context_budget,
        "max_chunks_per_source": context_config.max_chunks_per_source,
        "max_sources_per_domain": context_config.max_sources_per_domain,
        "near_duplicate_threshold": context_config.near_duplicate_threshold,
    }


def _split_reference_section(report: str) -> tuple[str, str]:
    return split_reference_section(report)


def _report_body(report: str) -> str:
    return _split_reference_section(report)[0]


def _extract_report_citations(report: str) -> list[str]:
    body = _report_body(report)
    found = extract_citation_ids(body)
    return sorted(set(found), key=_source_sort_key)


def validate_report_citations_text(report: str, allowed_source_ids: list[str]) -> dict[str, Any]:
    allowed = sorted({str(source_id) for source_id in allowed_source_ids if source_id}, key=_source_sort_key)
    report_ids = _extract_report_citations(report)
    illegal = [source_id for source_id in report_ids if source_id not in allowed]
    return {
        "report_citations": report_ids,
        "synthesizer_used_source_ids": allowed,
        "illegal_citations": illegal,
        "citation_validation_passed": not illegal,
    }


def strip_illegal_citations(report: str, illegal_citations: list[str], sources: list[dict[str, Any]]) -> str:
    body = _report_body(report)
    body = remove_citation_ids(body, illegal_citations)
    legal_sources = [source for source in sources if str(source.get("source_id")) not in set(illegal_citations)]
    return CitationFormatter.ensure_reference_section(body, legal_sources)


def save_validation_outputs(
    *,
    run_id: str,
    question: str,
    report: str,
    runtime_config: dict[str, Any],
    tasks: list[dict[str, Any]],
    task_results: list[dict[str, Any]],
    context_packages: list[dict[str, Any]],
    context_summary: dict[str, Any],
    used_sources: list[dict[str, Any]],
    web_sources: list[dict[str, Any]],
    fetch_summary: dict[str, Any],
    fetch_statuses: list[dict[str, Any]],
    retrieval_results: list[dict[str, Any]],
    retrieval_traces: list[dict[str, Any]],
    vector_upserts: list[dict[str, Any]],
    collection_info: dict[str, Any],
    retriever_info: dict[str, Any],
    citation_validation: dict[str, Any],
    claim_validation: dict[str, Any],
    faithfulness_validation: dict[str, Any],
    refiner_guard: dict[str, Any],
    sample_limit: int = 20,
) -> dict[str, Any]:
    validation_dir = ROOT / "outputs" / "validation" / run_id
    tasks_dir = validation_dir / "tasks"
    debug_dir = validation_dir / "debug"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    compact_packages = [_compact_context_package(package, sample_limit=sample_limit) for package in context_packages]
    context_paths: list[str] = []
    for package in compact_packages:
        task_id = str(package.get("task_id") or "synthesizer")
        mode = str(package.get("mode") or "context")
        path = tasks_dir / f"{task_id}_{mode}_context_package.json"
        path.write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
        context_paths.append(str(path))

    discarded_samples = _discarded_samples(context_packages, sample_limit=sample_limit)
    protected_examples = _protected_fact_examples(context_packages, limit=10)
    real_web_source_count, mock_source_count = _source_origin_counts(web_sources)
    point_count = int(collection_info.get("points_count") or 0) if collection_info else 0

    run_summary = {
        "run_id": run_id,
        "question": question,
        "qdrant_collection": runtime_config.get("qdrant_collection"),
        "point_count": point_count,
        "real_web_source_count": real_web_source_count,
        "mock_source_count": mock_source_count,
        "fetch_summary": fetch_summary,
        "task_count": len(tasks),
        "tasks": _task_summary_rows(task_results),
        "context_summary": context_summary,
        "protected_fact_examples": protected_examples,
        "discarded_reasons": context_summary.get("discarded_reasons", {}),
        "discarded_sample_counts": {reason: len(items) for reason, items in discarded_samples.items()},
        "report_citations": citation_validation.get("report_citations", []),
        "synthesizer_used_source_ids": citation_validation.get("synthesizer_used_source_ids", []),
        "illegal_citations": citation_validation.get("illegal_citations", []),
        "citation_validation_passed": citation_validation.get("citation_validation_passed", False),
        "claim_validation": claim_validation,
        "faithfulness_validation": faithfulness_validation,
        "refiner_guard": refiner_guard,
    }
    retrieval_summary = {
        "retrieval_result_count": len(retrieval_results),
        "retrieval_results": [_compact_retrieval_result(item) for item in retrieval_results],
        "retrieval_traces": [_compact_retrieval_trace(item) for item in retrieval_traces],
        "vector_upserts": vector_upserts,
        "collection_info": collection_info,
        "retriever_info": retriever_info,
    }
    sources_payload = {
        "used_sources": used_sources,
        "web_sources": web_sources,
        "fetch_statuses": fetch_statuses,
    }

    (validation_dir / "runtime_config.json").write_text(
        json.dumps(runtime_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (validation_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (validation_dir / "report.md").write_text(report, encoding="utf-8")
    (validation_dir / "sources.json").write_text(
        json.dumps(sources_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (validation_dir / "retrieval_summary.json").write_text(
        json.dumps(retrieval_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (validation_dir / "citation_validation.json").write_text(
        json.dumps(citation_validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (validation_dir / "claim_validation.json").write_text(
        json.dumps(claim_validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (debug_dir / "discarded_samples.json").write_text(
        json.dumps(discarded_samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "validation_dir": str(validation_dir),
        "runtime_config": str(validation_dir / "runtime_config.json"),
        "run_summary": str(validation_dir / "run_summary.json"),
        "validation_report": str(validation_dir / "report.md"),
        "sources": str(validation_dir / "sources.json"),
        "retrieval_summary": str(validation_dir / "retrieval_summary.json"),
        "citation_validation": str(validation_dir / "citation_validation.json"),
        "claim_validation": str(validation_dir / "claim_validation.json"),
        "discarded_samples": str(debug_dir / "discarded_samples.json"),
        "context_packages": context_paths,
    }


def _compact_context_package(package: dict[str, Any], *, sample_limit: int) -> dict[str, Any]:
    compact = dict(package)
    compact["evidence_blocks"] = [_compact_evidence_block(block) for block in package.get("evidence_blocks", [])]
    compact["discarded_items"] = _sample_records_by_reason(package.get("discarded_items", []), sample_limit)
    compact["discarded_sample_limited"] = len(compact["discarded_items"]) < len(package.get("discarded_items", []))
    return compact


def _compact_evidence_block(block: Any) -> dict[str, Any]:
    if not isinstance(block, dict):
        return {}
    row = dict(block)
    original = str(row.get("original_text") or "")
    if len(original) > 1200:
        row["original_text"] = original[:1200] + "..."
        row["original_text_truncated"] = True
    else:
        row["original_text_truncated"] = False
    return row


def _sample_records_by_reason(records: list[Any], sample_limit: int) -> list[dict[str, Any]]:
    sampled: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        reason = str(record.get("reason") or "unknown")
        counts[reason] = counts.get(reason, 0) + 1
        if counts[reason] <= sample_limit:
            sampled.append(record)
    return sampled


def _discarded_samples(context_packages: list[dict[str, Any]], *, sample_limit: int) -> dict[str, list[dict[str, Any]]]:
    samples: dict[str, list[dict[str, Any]]] = {}
    for package in context_packages:
        for record in package.get("discarded_items", []):
            if not isinstance(record, dict):
                continue
            reason = str(record.get("reason") or "unknown")
            bucket = samples.setdefault(reason, [])
            if len(bucket) < sample_limit:
                bucket.append(record)
    return samples


def _protected_fact_examples(context_packages: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for package in context_packages:
        for block in package.get("evidence_blocks", []):
            if not isinstance(block, dict):
                continue
            for fact in block.get("protected_facts", []):
                examples.append(
                    {
                        "source_id": block.get("source_id"),
                        "chunk_id": block.get("chunk_id"),
                        "fact": fact,
                    }
                )
                if len(examples) >= limit:
                    return examples
    return examples


def _source_origin_counts(sources: list[dict[str, Any]]) -> tuple[int, int]:
    mock_count = 0
    real_count = 0
    for source in sources:
        provider = str(source.get("provider") or "").lower()
        url = str(source.get("url") or "").lower()
        if provider == "mock" or "mock.local" in url:
            mock_count += 1
        else:
            real_count += 1
    return real_count, mock_count


def _task_summary_rows(task_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in task_results:
        task = item.get("task", {}) if isinstance(item, dict) else {}
        result = item.get("result", {}) if isinstance(item, dict) else {}
        package = result.get("context_package", {}) if isinstance(result, dict) else {}
        rows.append(
            {
                "task_id": task.get("id"),
                "title": task.get("title"),
                "status": task.get("status"),
                "retry_count": task.get("retry_count"),
                "original_candidate_count": package.get("original_candidate_count", 0),
                "retrieved_candidate_count": package.get("retrieved_candidate_count", package.get("original_candidate_count", 0)),
                "valid_candidate_count": package.get("valid_candidate_count", 0),
                "deduplicated_candidate_count": package.get("deduplicated_candidate_count", 0),
                "selected_block_count": package.get("selected_block_count", 0),
                "selected_token_count": package.get("selected_token_count", 0),
                "compression_ratio": package.get("compression_ratio", 0.0),
                "used_source_ids": package.get("used_source_ids", []),
                "used_chunk_ids": package.get("used_chunk_ids", []),
                "evidence_insufficient": package.get("evidence_insufficient", False),
                "discarded_reasons": package.get("discarded_reasons", {}),
            }
        )
    return rows


def _compact_retrieval_result(item: dict[str, Any]) -> dict[str, Any]:
    row = dict(item)
    text = str(row.get("text") or "")
    if len(text) > 500:
        row["text"] = text[:500] + "..."
        row["text_truncated"] = True
    payload = row.get("payload")
    if isinstance(payload, dict) and len(str(payload.get("text") or "")) > 500:
        payload = dict(payload)
        payload["text"] = str(payload.get("text") or "")[:500] + "..."
        row["payload"] = payload
    return row


def _compact_retrieval_trace(item: dict[str, Any]) -> dict[str, Any]:
    row = dict(item)
    for key in ("dense_rankings", "bm25_rankings", "rrf_rankings", "final_rankings"):
        values = row.get(key)
        if isinstance(values, list):
            row[key] = [_compact_retrieval_result(value) for value in values[:20] if isinstance(value, dict)]
    return row

def save_context_packages(
    *,
    run_id: str,
    question: str,
    context_packages: list[dict[str, Any]],
) -> list[str]:
    if not context_packages:
        return []
    slug = _safe_slug(question)
    context_dir = ROOT / "outputs" / "logs" / "context_packages"
    context_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for index, package in enumerate(context_packages, start=1):
        mode = str(package.get("mode") or "context")
        task_id = str(package.get("task_id") or "synthesizer")
        path = context_dir / f"{run_id}_{slug}_{index:02d}_{mode}_{task_id}.json"
        path.write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
        paths.append(str(path))
    return paths

def save_report_and_logs(question: str, report: str, payload: dict[str, Any]) -> dict[str, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = _safe_slug(question)
    reports_dir = ROOT / "outputs" / "reports"
    logs_dir = ROOT / "outputs" / "logs"
    reports_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / f"{timestamp}_{slug}.md"
    log_path = logs_dir / f"{timestamp}_{slug}.json"
    report_path.write_text(report, encoding="utf-8")
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"report": str(report_path), "log": str(log_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DeepResearch-Agent from CLI.")
    parser.add_argument("--question", required=True, help="Research question")
    parser.add_argument("--provider", default="mock", choices=["mock", "openai", "deepseek"])
    parser.add_argument(
        "--runtime-profile",
        default=None,
        choices=RUNTIME_PROFILE_NAMES,
        help="Apply a predefined runtime profile before explicit CLI overrides.",
    )
    parser.add_argument("--concurrency", default=3, type=int)
    parser.add_argument("--enable-web-search", action="store_true", help="Enable web search and page fetching")
    parser.add_argument("--search-provider", default=None, choices=["mock", "tavily"])
    parser.add_argument("--max-search-results", default=None, type=int)
    parser.add_argument("--max-pages-per-task", default=None, type=int)
    parser.add_argument("--vector-store", default=None, choices=["none", "qdrant"])
    parser.add_argument("--qdrant-mode", default=None, choices=["local", "server"])
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument("--qdrant-collection", default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--retrieval-mode", default=None, choices=["dense", "sparse", "bm25", "hybrid"])
    parser.add_argument("--sparse-backend", default=None, choices=["local_bm25", "qdrant_bm25"])
    parser.add_argument("--bm25-model", default=None)
    parser.add_argument("--bm25-tokenizer", default=None)
    parser.add_argument("--hybrid-fusion", default=None, choices=["rrf"])
    parser.add_argument("--dense-top-n", default=None, type=int)
    parser.add_argument("--sparse-top-n", default=None, type=int)
    parser.add_argument("--final-top-k", default=None, type=int)
    parser.add_argument("--enable-reranker", action="store_true", default=None)
    context_group = parser.add_mutually_exclusive_group()
    context_group.add_argument(
        "--enable-context-compression",
        dest="enable_context_compression",
        action="store_true",
        default=None,
        help="Enable query-aware context compression before agent prompts.",
    )
    context_group.add_argument(
        "--disable-context-compression",
        dest="enable_context_compression",
        action="store_false",
        help="Disable query-aware context compression and use legacy evidence formatting.",
    )
    parser.add_argument("--researcher-context-budget", default=None, type=int)
    parser.add_argument("--synthesizer-context-budget", default=None, type=int)
    parser.add_argument("--context-candidate-top-k", default=None, type=int)
    parser.add_argument("--max-chunks-per-source", default=None, type=int)
    parser.add_argument("--max-sources-per-domain", default=None, type=int)
    parser.add_argument("--near-duplicate-threshold", default=None, type=float)
    parser.add_argument("--keep-neighbor-sentences", action="store_true", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(
        run_pipeline(
            question=args.question,
            provider=args.provider,
            concurrency=args.concurrency,
            enable_web_search=args.enable_web_search,
            search_provider=args.search_provider,
            max_search_results=args.max_search_results,
            max_pages_per_task=args.max_pages_per_task,
            vector_store=args.vector_store,
            qdrant_mode=args.qdrant_mode,
            qdrant_url=args.qdrant_url,
            qdrant_collection=args.qdrant_collection,
            embedding_model=args.embedding_model,
            retrieval_mode=args.retrieval_mode,
            sparse_backend=args.sparse_backend,
            bm25_model=args.bm25_model,
            bm25_tokenizer=args.bm25_tokenizer,
            hybrid_fusion=args.hybrid_fusion,
            dense_top_n=args.dense_top_n,
            sparse_top_n=args.sparse_top_n,
            final_top_k=args.final_top_k,
            enable_reranker=args.enable_reranker,
            enable_context_compression=args.enable_context_compression,
            researcher_context_budget=args.researcher_context_budget,
            synthesizer_context_budget=args.synthesizer_context_budget,
            context_candidate_top_k=args.context_candidate_top_k,
            max_chunks_per_source=args.max_chunks_per_source,
            max_sources_per_domain=args.max_sources_per_domain,
            near_duplicate_threshold=args.near_duplicate_threshold,
            keep_neighbor_sentences=args.keep_neighbor_sentences,
            runtime_profile=args.runtime_profile,
            save_outputs=True,
        )
    )
    print("Tasks:")
    for task in result["tasks"]:
        print(f"- {task['id']}: {task['title']} -> {task['status']} (retry={task['retry_count']})")
    print(f"Evaluation overall: {result['evaluation'].get('overall')}/5")
    print(f"Used web sources: {len(result.get('used_sources', []))}")
    fetch_summary = result.get("fetch_summary") or {}
    if fetch_summary.get("total", 0):
        print(
            "Fetch summary: "
            f"success={fetch_summary.get('success', 0)}, "
            f"failed={fetch_summary.get('failed', 0)}, "
            f"fallback={fetch_summary.get('fallback_success', 0)}, "
            f"distinct_success_domains={fetch_summary.get('distinct_success_domains', 0)}"
        )
    vector_upserts = result.get("vector_upserts", [])
    if vector_upserts:
        upserted = sum(int(item.get("upserted", 0)) for item in vector_upserts)
        skipped = sum(int(item.get("skipped_duplicates", 0)) for item in vector_upserts)
        retriever_info = result.get("retriever_info") or result.get("logs", {}).get("retriever_info", {})
        print(
            "Vector summary: "
            f"store={result['logs'].get('vector_store')}, "
            f"retrieval_mode={result['logs'].get('retrieval_config', {}).get('retrieval_mode')}, "
            f"sparse_backend={result['logs'].get('retrieval_config', {}).get('sparse_backend')}, "
            f"fusion_backend={retriever_info.get('fusion_backend')}, "
            f"upserted={upserted}, skipped_duplicates={skipped}, "
            f"retrieved={len(result.get('retrieval_results', []))}, "
            f"reranker_skipped={retriever_info.get('reranker_skipped')}, "
            f"reranker_kind={retriever_info.get('reranker_kind')}"
        )
    context_summary = result.get("context_summary") or {}
    if context_summary.get("package_count", 0):
        print(
            "Context summary: "
            f"packages={context_summary.get('package_count', 0)}, "
            f"blocks={context_summary.get('selected_block_count', 0)}, "
            f"sources={context_summary.get('selected_source_count', 0)}, "
            f"tokens={context_summary.get('selected_token_count', 0)}/"
            f"{context_summary.get('original_token_count', 0)}, "
            f"compression_ratio={context_summary.get('compression_ratio', 0.0)}"
        )
    print(f"Report saved to: {result['output_paths'].get('report')}")
    print(f"Log saved to: {result['output_paths'].get('log')}")


if __name__ == "__main__":
    main()
