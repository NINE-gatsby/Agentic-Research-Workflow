from __future__ import annotations

from .task import ResearchTask, TaskStatus


VALID_TRANSITIONS: dict[TaskStatus, set[TaskStatus]] = {
    TaskStatus.PENDING: {TaskStatus.READY, TaskStatus.CANCELLED},
    TaskStatus.READY: {TaskStatus.RUNNING, TaskStatus.CANCELLED},
    TaskStatus.RUNNING: {
        TaskStatus.SUCCESS,
        TaskStatus.FAILED,
        TaskStatus.TIMEOUT,
        TaskStatus.RETRYING,
        TaskStatus.CANCELLED,
    },
    TaskStatus.FAILED: {TaskStatus.RETRYING, TaskStatus.DEGRADED, TaskStatus.CANCELLED},
    TaskStatus.TIMEOUT: {TaskStatus.RETRYING, TaskStatus.DEGRADED, TaskStatus.CANCELLED},
    TaskStatus.RETRYING: {TaskStatus.READY, TaskStatus.RUNNING, TaskStatus.DEGRADED, TaskStatus.CANCELLED},
    TaskStatus.SUCCESS: set(),
    TaskStatus.DEGRADED: set(),
    TaskStatus.CANCELLED: set(),
}


class StateMachine:
    def can_transition(self, current: TaskStatus | str, target: TaskStatus | str) -> bool:
        current_status = TaskStatus(current)
        target_status = TaskStatus(target)
        return target_status in VALID_TRANSITIONS[current_status]

    def transition(self, task: ResearchTask, target: TaskStatus | str) -> None:
        target_status = TaskStatus(target)
        if not self.can_transition(task.status, target_status):
            raise ValueError(f"Illegal task transition: {task.status.value} -> {target_status.value}")
        task.status = target_status
        task.touch()

