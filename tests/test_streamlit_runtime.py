from __future__ import annotations

import asyncio
import inspect
import threading
from pathlib import Path

import pytest

import main
from retrieval.vector.qdrant_store import QdrantVectorStore
from streamlit_runtime import PipelineAlreadyRunningError, pipeline_is_running, run_in_worker


def test_worker_uses_fresh_event_loop_for_each_run() -> None:
    async def probe() -> tuple[asyncio.AbstractEventLoop, int]:
        loop = asyncio.get_running_loop()
        pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task() and not task.done()]
        return loop, len(pending)

    first = run_in_worker(probe)
    second = run_in_worker(probe)

    assert first[0] is not second[0]
    assert first[0].is_closed()
    assert second[0].is_closed()
    assert first[1] == second[1] == 0
    assert pipeline_is_running() is False


def test_pipeline_guard_rejects_concurrent_worker() -> None:
    started = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    async def blocked() -> None:
        started.set()
        await asyncio.to_thread(release.wait, 5)

    def run_blocked() -> None:
        try:
            run_in_worker(blocked)
        except BaseException as exc:  # pragma: no cover - diagnostic capture.
            errors.append(exc)

    thread = threading.Thread(target=run_blocked)
    thread.start()
    assert started.wait(5)
    with pytest.raises(PipelineAlreadyRunningError):
        run_in_worker(lambda: asyncio.sleep(0))
    release.set()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert errors == []
    assert pipeline_is_running() is False


def test_worker_recovers_after_pipeline_exception() -> None:
    async def fail() -> None:
        raise RuntimeError("expected failure")

    with pytest.raises(RuntimeError, match="expected failure"):
        run_in_worker(fail)

    assert run_in_worker(lambda: asyncio.sleep(0, result="ok")) == "ok"


def test_app_does_not_create_or_close_streamlit_event_loop() -> None:
    source = Path("app.py").read_text(encoding="utf-8")

    assert "asyncio.run" not in source
    assert "new_event_loop" not in source
    assert "run_until_complete" not in source
    assert ".close()" not in source


def test_qdrant_close_is_idempotent() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.close_count = 0

        def close(self) -> None:
            self.close_count += 1

    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store._lock = threading.RLock()
    store._closed = False
    store.client = FakeClient()

    store.close()
    store.close()

    assert store.client.close_count == 1


def test_run_pipeline_releases_resources_on_late_error(monkeypatch) -> None:
    closed = {"fetcher": 0, "retriever": 0}
    original_close = main.WebPageFetcher.aclose

    async def tracked_close(self) -> None:
        closed["fetcher"] += 1
        await original_close(self)

    class FailingRetriever:
        def upsert_chunks(self, *args, **kwargs):
            raise RuntimeError("retrieval unavailable")

        def close(self) -> None:
            closed["retriever"] += 1

        def collection_info(self) -> dict[str, object]:
            return {}

        def reranker_info(self) -> dict[str, object]:
            return {}

    async def fail_evaluation(self, *args, **kwargs):
        raise RuntimeError("late evaluation failure")

    monkeypatch.setattr(main.WebPageFetcher, "aclose", tracked_close)
    monkeypatch.setattr(main, "create_retriever", lambda config: FailingRetriever())
    monkeypatch.setattr(main.EvaluatorAgent, "evaluate", fail_evaluation)

    with pytest.raises(RuntimeError, match="late evaluation failure"):
        asyncio.run(
            main.run_pipeline(
                question="Agent workflow",
                provider="mock",
                runtime_profile="local-hybrid",
                enable_web_search=True,
                search_provider="mock",
                enable_red_blue=False,
                enable_memory=False,
            )
        )

    assert closed["fetcher"] >= 1
    assert closed["retriever"] == 1
    assert "finally" in inspect.getsource(main.run_pipeline)
