import asyncio

import httpx

from agents.researcher import ResearcherAgent
from agents.synthesizer import SynthesizerAgent
from llm import LLMClient
from main import run_pipeline
from retrieval import WebPageFetcher
from retrieval.search import MockSearchProvider, SearchProvider, SearchResult, WebSearchConfig
from retrieval.search.base import utc_now
from workflow import DAGScheduler, ResearchTask, TaskStatus


class StaticSearchProvider(SearchProvider):
    provider_name = "test"

    def __init__(self, urls: list[str], raw_content_by_url: dict[str, str] | None = None) -> None:
        self.urls = urls
        self.raw_content_by_url = raw_content_by_url or {}

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        return [
            SearchResult(
                title=f"Source {index}",
                url=url,
                snippet=f"snippet {index}",
                published_at=None,
                provider="tavily" if url in self.raw_content_by_url else self.provider_name,
                retrieved_at=utc_now(),
                raw_content=self.raw_content_by_url.get(url),
            )
            for index, url in enumerate(self.urls[:max_results], start=1)
        ]


def _html(text: str) -> str:
    return f"<html><body><main><h1>Title</h1><p>{text}</p></main></body></html>"


def _researcher_with_transport(
    provider: SearchProvider,
    handler,
    max_pages_per_task: int = 2,
    max_fetch_attempts_per_task: int | None = None,
    allow_raw_content_fallback: bool = False,
) -> ResearcherAgent:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ResearcherAgent(
        LLMClient(provider="mock"),
        web_search_config=WebSearchConfig(
            enabled=True,
            provider="test",
            max_search_results=5,
            max_pages_per_task=max_pages_per_task,
            max_fetch_attempts_per_task=max_fetch_attempts_per_task,
            allow_raw_content_fallback=allow_raw_content_fallback,
        ),
        search_provider=provider,
        web_fetcher=WebPageFetcher(client=client, retries=0),
    )


async def _run_researcher(researcher: ResearcherAgent, title: str = "Evidence task"):
    task = ResearchTask(
        id="task_1",
        title=title,
        objective="Collect evidence",
        expected_output="Evidence summary",
    )
    try:
        return await researcher.run(task=task, question="How should agents cite sources?")
    finally:
        if researcher.web_fetcher is not None:
            await researcher.web_fetcher.aclose()
            if researcher.web_fetcher.client is not None:
                await researcher.web_fetcher.client.aclose()


def test_researcher_records_used_source_ids_with_mock_web_search():
    async def run():
        provider = MockSearchProvider()
        researcher = ResearcherAgent(
            LLMClient(provider="mock"),
            web_search_config=WebSearchConfig(
                enabled=True,
                provider="mock",
                max_search_results=2,
                max_pages_per_task=2,
            ),
            search_provider=provider,
            web_fetcher=WebPageFetcher(static_pages=provider.static_pages()),
        )
        task = ResearchTask(
            id="task_1",
            title="Evidence task",
            objective="Collect evidence",
            expected_output="Evidence summary",
        )
        return await researcher.run(task=task, question="How should agents cite sources?")

    result = asyncio.run(run())

    assert result["used_source_ids"]
    assert result["evidence_quotes"]
    assert result["search_queries"]
    assert all(item["source_id"] in result["used_source_ids"] for item in result["evidence_quotes"])


def test_researcher_succeeds_when_one_tavily_result_fetch_fails():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "bad.example.com":
            return httpx.Response(404, headers={"content-type": "text/html"}, text="missing")
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text=_html("Useful evidence from an accessible source."),
        )

    provider = StaticSearchProvider(["https://bad.example.com/a", "https://good.example.com/a"])
    researcher = _researcher_with_transport(provider, handler, max_pages_per_task=2)
    result = asyncio.run(_run_researcher(researcher))

    assert result.get("evidence_insufficient") is not True
    assert result["used_source_ids"]
    assert any(item["fetch_status"] == "http_404" for item in result["fetch_statuses"])
    assert all(quote["source_id"] in result["used_source_ids"] for quote in result["evidence_quotes"])


def test_first_result_failure_continues_to_next_result():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "first.example.com":
            raise httpx.ConnectError("connect failed", request=request)
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text=_html("Second source provides usable evidence."),
        )

    provider = StaticSearchProvider(["https://first.example.com/a", "https://second.example.com/a"])
    researcher = _researcher_with_transport(
        provider,
        handler,
        max_pages_per_task=1,
        max_fetch_attempts_per_task=2,
    )
    result = asyncio.run(_run_researcher(researcher))

    assert result["used_source_ids"]
    assert result["web_sources"]
    assert all("first.example.com" not in quote["url"] for quote in result["evidence_quotes"])


def test_all_pages_fail_returns_evidence_insufficient_without_fake_citations():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, headers={"content-type": "text/html"}, text="forbidden")

    provider = StaticSearchProvider(["https://locked.example.com/a", "https://locked2.example.com/a"])
    researcher = _researcher_with_transport(provider, handler, max_pages_per_task=2)
    result = asyncio.run(_run_researcher(researcher))

    assert result["evidence_insufficient"] is True
    assert result["used_source_ids"] == []
    assert result["evidence_quotes"] == []
    assert result["failed_sources"]
    assert result["evidence"] == []


def test_raw_content_fallback_uses_tavily_raw_content():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, headers={"content-type": "text/html"}, text="forbidden")

    provider = StaticSearchProvider(
        ["https://raw.example.com/a"],
        raw_content_by_url={"https://raw.example.com/a": "Raw Tavily content with usable evidence."},
    )
    researcher = _researcher_with_transport(
        provider,
        handler,
        max_pages_per_task=1,
        allow_raw_content_fallback=True,
    )
    result = asyncio.run(_run_researcher(researcher))

    assert result["used_source_ids"]
    assert result["fetch_statuses"][0]["content_origin"] == "tavily_raw_content"
    assert result["fetch_statuses"][0]["fetch_status"] == "fallback_success"


def test_one_task_fetch_failure_does_not_affect_other_task():
    class QueryAwareProvider(SearchProvider):
        provider_name = "test"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            host = "bad.example.com" if "Bad task" in query else "good.example.com"
            return [
                SearchResult(
                    title=host,
                    url=f"https://{host}/a",
                    snippet="snippet",
                    published_at=None,
                    provider="test",
                    retrieved_at=utc_now(),
                )
            ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "bad.example.com":
            return httpx.Response(404, headers={"content-type": "text/html"}, text="missing")
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text=_html("Good task has usable evidence."),
        )

    async def run():
        researcher = _researcher_with_transport(
            QueryAwareProvider(),
            handler,
            max_pages_per_task=1,
            max_fetch_attempts_per_task=1,
        )
        tasks = [
            ResearchTask(id="task_bad", title="Bad task", objective="Bad task"),
            ResearchTask(id="task_good", title="Good task", objective="Good task"),
        ]
        scheduler = DAGScheduler(
            tasks=tasks,
            task_executor=researcher,
            question="Question",
            max_concurrency=2,
            timeout=10,
            max_retries=0,
        )
        try:
            return await scheduler.execute()
        finally:
            if researcher.web_fetcher is not None:
                await researcher.web_fetcher.aclose()
                if researcher.web_fetcher.client is not None:
                    await researcher.web_fetcher.client.aclose()

    result = asyncio.run(run())

    assert [task.status for task in result] == [TaskStatus.SUCCESS, TaskStatus.SUCCESS]
    assert result[0].result["evidence_insufficient"] is True
    assert result[1].result["used_source_ids"]


def test_synthesizer_only_references_used_sources():
    async def run():
        task_results = [
            {
                "task": {"id": "task_1", "title": "A"},
                "result": {
                    "summary": "Finding",
                    "key_points": ["Point"],
                    "used_source_ids": ["S1"],
                    "web_sources": [
                        {
                            "source_id": "S1",
                            "title": "Used",
                            "url": "https://example.com/used",
                            "published_at": None,
                            "retrieved_at": "2026-01-01T00:00:00+00:00",
                        },
                        {
                            "source_id": "S2",
                            "title": "Unused",
                            "url": "https://example.com/unused",
                            "published_at": None,
                            "retrieved_at": "2026-01-01T00:00:00+00:00",
                        },
                    ],
                },
            }
        ]
        return await SynthesizerAgent(LLMClient(provider="mock")).run("Question", task_results, [])

    report = asyncio.run(run())

    assert "[S1]" in report
    assert "https://example.com/used" in report
    assert "https://example.com/unused" not in report
    assert "[S2]" not in report


def test_mock_pipeline_runs_with_web_search_disabled():
    result = asyncio.run(
        run_pipeline(
            question="Analyze agent workflows",
            provider="mock",
            concurrency=2,
            enable_red_blue=False,
            enable_memory=False,
            enable_web_search=False,
            save_outputs=False,
        )
    )

    assert result["final_report"]
    assert result["logs"]["enable_web_search"] is False
    assert result["used_sources"] == []
