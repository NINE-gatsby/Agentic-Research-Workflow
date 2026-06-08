from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskStatus(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    RETRYING = "RETRYING"
    DEGRADED = "DEGRADED"
    CANCELLED = "CANCELLED"


@dataclass
class ResearchTask:
    id: str
    title: str
    objective: str
    depends_on: list[str] = field(default_factory=list)
    expected_output: str = ""
    status: TaskStatus = TaskStatus.PENDING
    result: dict[str, Any] | None = None
    error: str | None = None
    retry_count: int = 0
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResearchTask":
        return cls(
            id=str(payload["id"]),
            title=str(payload.get("title") or payload["id"]),
            objective=str(payload.get("objective") or ""),
            depends_on=list(payload.get("depends_on") or []),
            expected_output=str(payload.get("expected_output") or ""),
        )

    def touch(self) -> None:
        self.updated_at = utc_now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "objective": self.objective,
            "depends_on": self.depends_on,
            "expected_output": self.expected_output,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "retry_count": self.retry_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

