import asyncio
import logging

import httpx

from retrieval.web_fetcher import WebPageFetcher


def test_web_page_fetcher_handles_success_404_timeout_and_non_html():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<html><body><p>Hello</p></body></html>",
            )
        if request.url.path == "/missing":
            return httpx.Response(404, headers={"content-type": "text/html"}, text="missing")
        if request.url.path == "/forbidden":
            return httpx.Response(403, headers={"content-type": "text/html"}, text="forbidden")
        if request.url.path == "/rate-limit":
            return httpx.Response(429, headers={"content-type": "text/html"}, text="rate limit")
        if request.url.path == "/non-html":
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")
        if request.url.path == "/connect-error":
            raise httpx.ConnectError("connect failed", request=request)
        raise httpx.TimeoutException("timed out", request=request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            fetcher = WebPageFetcher(client=client, retries=0)
            return [
                await fetcher.fetch("https://example.com/ok"),
                await fetcher.fetch("https://example.com/missing"),
                await fetcher.fetch("https://example.com/forbidden"),
                await fetcher.fetch("https://example.com/rate-limit"),
                await fetcher.fetch("https://example.com/timeout"),
                await fetcher.fetch("https://example.com/non-html"),
                await fetcher.fetch("https://example.com/connect-error"),
            ]

    ok, missing, forbidden, rate_limit, timeout, non_html, connect_error = asyncio.run(run())

    assert ok.fetch_status == "success"
    assert "Hello" in ok.html
    assert missing.fetch_status == "http_404"
    assert forbidden.fetch_status == "http_403"
    assert rate_limit.fetch_status == "http_429"
    assert timeout.fetch_status == "timeout"
    assert non_html.fetch_status == "non_html"
    assert connect_error.fetch_status == "connect_error"
    assert connect_error.diagnostics["exception_class"] == "ConnectError"


def test_web_page_fetcher_rejects_non_http_urls():
    result = asyncio.run(WebPageFetcher(retries=0).fetch("file:///tmp/page.html"))

    assert result.fetch_status == "invalid_url"
    assert result.error


def test_web_page_fetcher_logs_exception_class_and_url(caplog):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connect failed", request=request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            fetcher = WebPageFetcher(client=client, retries=0)
            return await fetcher.fetch("https://example.com/connect-error")

    caplog.set_level(logging.DEBUG)
    result = asyncio.run(run())

    assert result.fetch_status == "connect_error"
    assert "exception_class=ConnectError" in caplog.text
    assert "url=https://example.com/connect-error" in caplog.text
