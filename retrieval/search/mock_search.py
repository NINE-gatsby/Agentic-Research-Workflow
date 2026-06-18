from __future__ import annotations

import hashlib
from html import escape

from .base import SearchProvider, SearchResult, utc_now


class MockSearchProvider(SearchProvider):
    provider_name = "mock"

    def __init__(self) -> None:
        self._pages: dict[str, str] = {}

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        safe_query = " ".join(query.split()) or "research"
        count = max(1, min(max_results, 5))
        results: list[SearchResult] = []
        for index in range(1, count + 1):
            digest = hashlib.md5(f"{safe_query}-{index}".encode("utf-8")).hexdigest()[:10]
            url = f"https://mock.local/research/{digest}/{index}"
            title = f"Mock research source {index}: {safe_query[:64]}"
            snippet = (
                f"Mock source {index} summarizes evidence about {safe_query}, "
                "workflow design, limitations, and evaluation."
            )
            self._pages[url] = self._build_page(title, safe_query, index)
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    published_at=None,
                    provider=self.provider_name,
                    retrieved_at=utc_now(),
                )
            )
        return results

    def static_pages(self) -> dict[str, str]:
        return dict(self._pages)

    @staticmethod
    def _build_page(title: str, query: str, index: int) -> str:
        safe_title = escape(title)
        safe_query = escape(query)
        return f"""
<!doctype html>
<html>
  <head>
    <title>{safe_title}</title>
    <script>window.__tracking = true;</script>
    <style>body {{ color: red; }}</style>
  </head>
  <body>
    <nav>Navigation should not become evidence.</nav>
    <main>
      <h1>{safe_title}</h1>
      <p>{safe_query} requires explicit task decomposition, evidence collection, and source tracking.</p>
      <p>Source {index} highlights that research agents should keep mock mode deterministic while real web search remains configurable.</p>
      <ul>
        <li>Evidence chunks need stable source identifiers for inline citations.</li>
        <li>Failed pages should be logged without stopping the whole DAG task.</li>
      </ul>
    </main>
  </body>
</html>
"""
