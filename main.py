from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from agents import BlueAgent, EvaluatorAgent, PlannerAgent, RedAgent, ResearcherAgent, SynthesizerAgent
from eval.metrics import compute_rule_metrics
from llm import LLMClient
from memory import MemoryStore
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
    save_outputs: bool = False,
) -> dict[str, Any]:
    llm_client = LLMClient(provider=provider)
    planner = PlannerAgent(llm_client)
    researcher = ResearcherAgent(llm_client)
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
        timeout=20,
        max_retries=1,
    )
    completed_tasks = await scheduler.execute()
    deduplicated_count = memory_store.deduplicate() if memory_store else 0
    memory_conflicts = memory_store.detect_conflict() if memory_store else []
    memories = memory_store.search_memory(question, top_k=10) if memory_store else []
    task_results: list[dict[str, Any]] = [
        {"task": task.to_dict(), "result": task.result or {}} for task in completed_tasks
    ]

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
        "logs": logs,
        "output_paths": output_paths,
    }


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(
        run_pipeline(
            question=args.question,
            provider=args.provider,
            concurrency=args.concurrency,
            save_outputs=True,
        )
    )
    print("Tasks:")
    for task in result["tasks"]:
        print(f"- {task['id']}: {task['title']} -> {task['status']} (retry={task['retry_count']})")
    print(f"Evaluation overall: {result['evaluation'].get('overall')}/5")
    print(f"Report saved to: {result['output_paths'].get('report')}")
    print(f"Log saved to: {result['output_paths'].get('log')}")


if __name__ == "__main__":
    main()
