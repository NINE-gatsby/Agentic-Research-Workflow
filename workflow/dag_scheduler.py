from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from typing import Any

from .state_machine import StateMachine
from .task import ResearchTask, TaskStatus, utc_now


TERMINAL_STATUSES = {TaskStatus.SUCCESS, TaskStatus.DEGRADED, TaskStatus.CANCELLED}


TaskExecutor = Callable[..., Awaitable[dict[str, Any]] | dict[str, Any]]


class DAGScheduler:
    def __init__(
        self,
        tasks: list[ResearchTask],
        task_executor: TaskExecutor | Any,
        question: str = "",
        memory_store: Any | None = None,
        knowledge_base: str = "",
        max_concurrency: int = 3,
        timeout: float = 30.0,
        max_retries: int = 1,
        fallback_enabled: bool = True,
        log_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.tasks = {task.id: task for task in tasks}
        self.task_executor = task_executor
        self.question = question
        self.memory_store = memory_store
        self.knowledge_base = knowledge_base
        self.semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.fallback_enabled = fallback_enabled
        self.log_callback = log_callback
        self.state_machine = StateMachine()
        self.logs: list[dict[str, Any]] = []

    def _log(
        self,
        task: ResearchTask,
        from_status: TaskStatus | None,
        to_status: TaskStatus,
        message: str,
    ) -> None:
        entry = {
            "timestamp": utc_now(),
            "task_id": task.id,
            "from": from_status.value if from_status else None,
            "to": to_status.value,
            "retry_count": task.retry_count,
            "message": message,
        }
        self.logs.append(entry)
        if self.log_callback:
            self.log_callback(entry)

    def _transition(self, task: ResearchTask, target: TaskStatus, message: str) -> None:
        previous = task.status
        self.state_machine.transition(task, target)
        self._log(task, previous, target, message)

    def _validate_dag(self) -> None:
        for task in self.tasks.values():
            for dep_id in task.depends_on:
                if dep_id not in self.tasks:
                    raise ValueError(f"Task {task.id} depends on missing task {dep_id}.")

        try:
            import networkx as nx

            graph = nx.DiGraph()
            for task in self.tasks.values():
                graph.add_node(task.id)
                for dep_id in task.depends_on:
                    graph.add_edge(dep_id, task.id)
            if not nx.is_directed_acyclic_graph(graph):
                raise ValueError("Task graph contains a cycle.")
        except ImportError:
            self._validate_dag_without_networkx()

    def _validate_dag_without_networkx(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(task_id: str) -> None:
            if task_id in visiting:
                raise ValueError("Task graph contains a cycle.")
            if task_id in visited:
                return
            visiting.add(task_id)
            for dep_id in self.tasks[task_id].depends_on:
                dfs(dep_id)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in self.tasks:
            dfs(task_id)

    def _dependencies_completed(self, task: ResearchTask) -> bool:
        return all(self.tasks[dep_id].status in TERMINAL_STATUSES for dep_id in task.depends_on)

    def _mark_ready_tasks(self) -> list[ResearchTask]:
        ready: list[ResearchTask] = []
        for task in self.tasks.values():
            if task.status == TaskStatus.PENDING and self._dependencies_completed(task):
                self._transition(task, TaskStatus.READY, "Dependencies completed; task is ready.")
                ready.append(task)
        return ready

    async def _call_executor(self, task: ResearchTask) -> dict[str, Any]:
        if hasattr(self.task_executor, "run"):
            result = self.task_executor.run(
                task=task,
                question=self.question,
                memory_store=self.memory_store,
                knowledge_base=self.knowledge_base,
            )
        else:
            result = self.task_executor(
                task=task,
                question=self.question,
                memory_store=self.memory_store,
                knowledge_base=self.knowledge_base,
            )

        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, dict):
            return {"summary": str(result), "key_points": [], "evidence": [], "limitations": []}
        return result

    def _fallback_result(self, task: ResearchTask) -> dict[str, Any]:
        return {
            "summary": f"{task.title} 未能稳定完成，系统返回降级结果。",
            "key_points": [
                "该任务已超过最大重试次数。",
                "降级结果用于保持 DAG 工作流继续完成。",
            ],
            "evidence": [],
            "limitations": [task.error or "Unknown execution error."],
            "degraded": True,
        }

    def _write_memory(self, task: ResearchTask, result: dict[str, Any], confidence: float) -> None:
        if self.memory_store is None:
            return
        content = json.dumps(result, ensure_ascii=False)
        self.memory_store.add_memory(
            task_id=task.id,
            agent_name="ResearcherAgent",
            content=content,
            source="task_result",
            confidence=confidence,
        )

    async def _run_with_retry(self, task: ResearchTask) -> None:
        while True:
            async with self.semaphore:
                if task.status == TaskStatus.READY:
                    self._transition(task, TaskStatus.RUNNING, "Task execution started.")
                try:
                    result = await asyncio.wait_for(self._call_executor(task), timeout=self.timeout)
                    task.result = result
                    task.error = None
                    self._transition(task, TaskStatus.SUCCESS, "Task execution succeeded.")
                    self._write_memory(task, result, confidence=0.85)
                    return
                except asyncio.TimeoutError:
                    task.error = f"Task timed out after {self.timeout} seconds."
                    self._transition(task, TaskStatus.TIMEOUT, task.error)
                except Exception as exc:  # noqa: BLE001 - scheduler must capture task failures.
                    task.error = str(exc)
                    self._transition(task, TaskStatus.FAILED, f"Task execution failed: {exc}")

            if task.retry_count < self.max_retries:
                task.retry_count += 1
                self._transition(task, TaskStatus.RETRYING, "Retry scheduled.")
                self._transition(task, TaskStatus.READY, "Retry is ready.")
                continue

            if self.fallback_enabled:
                task.result = self._fallback_result(task)
                self._transition(task, TaskStatus.DEGRADED, "Max retries exceeded; fallback result used.")
                self._write_memory(task, task.result, confidence=0.35)
                return

            return

    async def execute(self) -> list[ResearchTask]:
        self._validate_dag()

        while True:
            if all(task.status in TERMINAL_STATUSES for task in self.tasks.values()):
                return list(self.tasks.values())

            ready_tasks = self._mark_ready_tasks()
            if ready_tasks:
                await asyncio.gather(*(self._run_with_retry(task) for task in ready_tasks))
                continue

            blocked = [
                task
                for task in self.tasks.values()
                if task.status == TaskStatus.PENDING and not self._dependencies_completed(task)
            ]
            if blocked:
                await asyncio.sleep(0.01)
                continue

            return list(self.tasks.values())

