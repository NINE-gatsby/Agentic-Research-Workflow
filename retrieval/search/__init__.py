from .base import SearchProvider, SearchProviderError, SearchResult, WebSearchConfig
from .mock_search import MockSearchProvider
from .tavily_search import TavilySearchProvider


def create_search_provider(provider: str | None = None) -> SearchProvider:
    provider_name = (provider or "mock").strip().lower()
    if provider_name == "mock":
        return MockSearchProvider()
    if provider_name == "tavily":
        return TavilySearchProvider()
    raise SearchProviderError(f"Unsupported search provider: {provider_name}")


__all__ = [
    "MockSearchProvider",
    "SearchProvider",
    "SearchProviderError",
    "SearchResult",
    "TavilySearchProvider",
    "WebSearchConfig",
    "create_search_provider",
]
