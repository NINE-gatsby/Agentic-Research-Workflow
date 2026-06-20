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
from eval.metrics import compute_rule_metrics
from llm import LLMClient
from memory import MemoryStore
from retrieval import WebPageFetcher
from retrieval.citation_formatter import CitationFormatter
from retrieval.search import WebSearchConfig, create_search_provider
from retrieval.source_policy import DEFAULT_USER_AGENT
from retrieval.vector import VectorRetrievalConfig, create_retriever
from workflow import DAGScheduler, ResearchTask


ROOT = Path(__file__).resolve().parent


def load_knowledge() -> str:
    path = ROOT / "data" / "knowledge" / "sample_sources.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _safe_slug(text: str, max_len: int = 50) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", text, flags=re.UNICODE).strip("_")
    return (slug[:max_len] or "report").lower()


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
    save_outputs: bool = False,
) -> dict[str, Any]:
    llm_client = LLMClient(provider=provider)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    search_provider_name = (search_provider or os.getenv("SEARCH_PROVIDER") or "mock").lower()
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
    vector_config = VectorRetrievalConfig.from_env(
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
    )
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
    planner = PlannerAgent(llm_client)
    researcher = ResearcherAgent(
        llm_client,
        web_search_config=web_search_config,
        search_provider=search_provider_instance,
        web_fetcher=web_fetcher,
        retriever=retriever,
        run_id=run_id,
        retrieval_config=vector_config,
    )
    synthesizer = SynthesizerAgent(llm_client)
    red_agent = RedAgent(llm_client)
    blue_agent = BlueAgent(llm_client)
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
    final_report = initial_report
    red_reviews: list[dict[str, Any]] = []
    blue_actions: list[dict[str, Any]] = []

    if enable_red_blue:
        for round_index in range(1, 3):
            review = await red_agent.review(final_report, question)
            red_reviews.append(review)
            high_issues = [
                issue for issue in review.get("issues", []) if issue.get("severity") == "high"
            ]
            if not high_issues:
                break
            repair_result = await blue_agent.repair(
                final_report,
                high_issues,
                question=question,
                round_index=round_index,
            )
            blue_actions.extend(repair_result.get("actions", []))
            final_report = repair_result.get("revised_report", final_report)

    evaluation = await evaluator_agent.evaluate(final_report, question, red_reviews)
    rule_metrics = compute_rule_metrics(final_report, red_reviews=red_reviews)
    logs = {
        "mode": "dag_scheduler",
        "run_id": run_id,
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
        "memory_count": len(memories),
        "deduplicated_memory_count": deduplicated_count,
        "memory_conflicts": memory_conflicts,
        "red_reviews": red_reviews,
        "blue_actions": blue_actions,
        "evaluation": evaluation,
        "rule_metrics": rule_metrics,
    }

    output_paths = {}
    if save_outputs:
        output_paths = save_report_and_logs(
            question=question,
            report=final_report,
            payload={
                "question": question,
                "tasks": [task.to_dict() for task in completed_tasks],
                "task_results": task_results,
                "initial_report": initial_report,
                "final_report": final_report,
                "red_reviews": red_reviews,
                "blue_actions": blue_actions,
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
                "collection_info": collection_info,
                "retriever_info": retriever_info,
                "logs": logs,
            },
        )

    response = {
        "question": question,
        "tasks": [task.to_dict() for task in completed_tasks],
        "task_results": task_results,
        "initial_report": initial_report,
        "final_report": final_report,
        "red_reviews": red_reviews,
        "blue_actions": blue_actions,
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
        "collection_info": collection_info,
        "retriever_info": retriever_info,
        "run_id": run_id,
        "logs": logs,
        "output_paths": output_paths,
    }
    if retriever is not None:
        retriever.close()
    return response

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
    print(f"Report saved to: {result['output_paths'].get('report')}")
    print(f"Log saved to: {result['output_paths'].get('log')}")


if __name__ == "__main__":
    main()
