import asyncio

import pytest

from retrieval.search import MockSearchProvider, SearchProviderError
from retrieval.search.tavily_search import TavilySearchProvider


def test_mock_search_provider_returns_structured_results():
    async def run():
        provider = MockSearchProvider()
        return await provider.search("agent workflow evidence", max_results=2)

    results = asyncio.run(run())

    assert len(results) == 2
    assert results[0].title
    assert results[0].url.startswith("https://mock.local/")
    assert results[0].snippet
    assert results[0].provider == "mock"
    assert results[0].retrieved_at


def test_tavily_provider_requires_api_key(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "")

    with pytest.raises(SearchProviderError):
        TavilySearchProvider()
