from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


class SearchProviderError(RuntimeError):
    """Raised when a search provider cannot be configured or queried."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class WebSearchConfig:
    enabled: bool = False
    provider: str = "mock"
    max_search_results: int = 3
    max_pages_per_task: int = 4
    max_content_chars: int = 8000
    search_concurrency: int = 3
    fetch_timeout: float = 10.0
    max_response_bytes: int = 1_500_000
    max_fetch_attempts_per_task: int | None = None
    allow_raw_content_fallback: bool = False


@dataclass(slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    published_at: str | None
    provider: str
    retrieved_at: str
    raw_content: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        raw_content = data.pop("raw_content", None)
        data["raw_content_available"] = bool(raw_content)
        data["raw_content_chars"] = len(raw_content) if raw_content else 0
        return data


class SearchProvider(ABC):
    provider_name: str

    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        """Return structured search results for a query."""

    def static_pages(self) -> dict[str, str]:
        """Optional deterministic HTML pages used by mock providers and tests."""

        return {}
