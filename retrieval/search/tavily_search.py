from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from dotenv import load_dotenv

from .base import SearchProvider, SearchProviderError, SearchResult, utc_now


logger = logging.getLogger(__name__)


class TavilySearchProvider(SearchProvider):
    provider_name = "tavily"

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str | None = None,
        timeout: float = 15.0,
        include_raw_content: bool | None = None,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        if not self.api_key:
            raise SearchProviderError(
                "TAVILY_API_KEY is required when SEARCH_PROVIDER=tavily."
            )
        self.endpoint = endpoint or os.getenv("TAVILY_SEARCH_URL", "https://api.tavily.com/search")
        self.timeout = timeout
        raw_env = os.getenv("TAVILY_INCLUDE_RAW_CONTENT", "false").strip().lower()
        self.include_raw_content = include_raw_content if include_raw_content is not None else raw_env in {
            "1",
            "true",
            "yes",
            "on",
        }

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        payload: dict[str, Any] = {
            "api_key": self.api_key,
            "query": query,
            "max_results": max(1, max_results),
            "include_answer": False,
            "include_raw_content": self.include_raw_content,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(self.endpoint, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            logger.warning("Tavily search failed for query %r: %s", query, exc)
            raise SearchProviderError(f"Tavily search failed: {exc}") from exc
        except ValueError as exc:
            logger.warning("Tavily returned invalid JSON for query %r.", query)
            raise SearchProviderError("Tavily returned invalid JSON.") from exc

        raw_results = data.get("results", [])
        if not isinstance(raw_results, list):
            return []

        retrieved_at = utc_now()
        results: list[SearchResult] = []
        for item in raw_results[:max_results]:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            results.append(
                SearchResult(
                    title=str(item.get("title") or url),
                    url=url,
                    snippet=str(item.get("content") or item.get("snippet") or ""),
                    published_at=item.get("published_date") or item.get("published_at"),
                    provider=self.provider_name,
                    retrieved_at=retrieved_at,
                    raw_content=item.get("raw_content") if isinstance(item.get("raw_content"), str) else None,
                )
            )
        return results
