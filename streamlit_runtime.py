from __future__ import annotations

import asyncio
import json
import re
import threading
import traceback
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit, urlunsplit


T = TypeVar("T")
_PIPELINE_LOCK = threading.Lock()


class PipelineAlreadyRunningError(RuntimeError):
    pass


def pipeline_is_running() -> bool:
    return _PIPELINE_LOCK.locked()


def run_in_worker(coroutine_factory: Callable[[], Awaitable[T]]) -> T:
    if not _PIPELINE_LOCK.acquire(blocking=False):
        raise PipelineAlreadyRunningError("A DeepResearch pipeline is already running.")
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="deepresearch-streamlit") as executor:
            future = executor.submit(_run_coroutine, coroutine_factory)
            return future.result()
    finally:
        _PIPELINE_LOCK.release()


def _run_coroutine(coroutine_factory: Callable[[], Awaitable[T]]) -> T:
    return asyncio.run(coroutine_factory())


def write_error_log(
    error: BaseException,
    *,
    runtime_config: dict[str, Any],
    output_root: str | Path = "outputs/logs/streamlit_errors",
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{timestamp}.json"
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exception_class": error.__class__.__name__,
        "message": _redact_text(str(error)),
        "traceback": _redact_text(
            "".join(traceback.format_exception(type(error), error, error.__traceback__))
        ),
        "runtime_config": _safe_runtime_config(runtime_config),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)

_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(api[_-]?key|authorization|proxy[_-]?password|password)\s*[:=]\s*([^\s,;]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]+")


def _redact_text(value: str) -> str:
    redacted = _SECRET_ASSIGNMENT.sub(r"\1=<redacted>", value or "")
    return _BEARER_TOKEN.sub("Bearer <redacted>", redacted)


def _safe_runtime_config(runtime_config: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in runtime_config.items():
        lowered = key.lower()
        if "api_key" in lowered or "password" in lowered or "authorization" in lowered:
            continue
        if lowered.endswith("url") and isinstance(value, str):
            safe[key] = _sanitize_url(value)
        else:
            safe[key] = value
    return safe


def _sanitize_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
        return urlunsplit((parts.scheme, f"{host}{port}", parts.path, "", ""))
    except (TypeError, ValueError):
        return "<invalid-url>"
