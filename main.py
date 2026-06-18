from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from datetime import datetime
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
    save_outputs: bool = False,
) -> dict[str, Any]:
    llm_client = LLMClient(provider=provider)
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
                "logs": logs,
            },
        )

    return {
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
        "logs": logs,
        "output_paths": output_paths,
    }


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
    print(f"Report saved to: {result['output_paths'].get('report')}")
    print(f"Log saved to: {result['output_paths'].get('log')}")


if __name__ == "__main__":
    main()
