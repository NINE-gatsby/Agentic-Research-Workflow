import asyncio

from workflow import DAGScheduler, ResearchTask, TaskStatus


def test_scheduler_respects_dag_dependencies():
    order = []
    tasks = [
        ResearchTask(id="task_1", title="A", objective="A"),
        ResearchTask(id="task_2", title="B", objective="B", depends_on=["task_1"]),
        ResearchTask(id="task_3", title="C", objective="C", depends_on=["task_2"]),
    ]

    async def executor(task, **kwargs):
        order.append(task.id)
        await asyncio.sleep(0.01)
        return {"summary": task.id, "key_points": [], "evidence": [], "limitations": []}

    scheduler = DAGScheduler(tasks, task_executor=executor, max_concurrency=2, timeout=2)
    result = asyncio.run(scheduler.execute())

    assert [task.status for task in result] == [TaskStatus.SUCCESS, TaskStatus.SUCCESS, TaskStatus.SUCCESS]
    assert order.index("task_1") < order.index("task_2") < order.index("task_3")


def test_scheduler_retries_failed_task():
    attempts = {"task_1": 0}
    tasks = [ResearchTask(id="task_1", title="A", objective="A")]

    async def executor(task, **kwargs):
        attempts[task.id] += 1
        if attempts[task.id] == 1:
            raise RuntimeError("first failure")
        return {"summary": "ok", "key_points": [], "evidence": [], "limitations": []}

    scheduler = DAGScheduler(tasks, task_executor=executor, max_concurrency=1, timeout=2, max_retries=1)
    result = asyncio.run(scheduler.execute())

    assert result[0].status == TaskStatus.SUCCESS
    assert result[0].retry_count == 1
    assert attempts["task_1"] == 2

