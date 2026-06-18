from __future__ import annotations

import asyncio
import logging
import ssl
import time
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from .search.base import utc_now
from .source_policy import DEFAULT_USER_AGENT, is_http_url, normalize_url


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FetchResult:
    url: str
    final_url: str
    status_code: int | None
    content_type: str | None
    html: str
    error: str | None
    fetch_status: str
    retrieved_at: str
    content_origin: str = "direct_fetch"
    attempts: int = 0
    elapsed_seconds: float = 0.0
    diagnostics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["html"] = ""
        return data


class WebPageFetcher:
    def __init__(
        self,
        timeout: float = 10.0,
        user_agent: str = DEFAULT_USER_AGENT,
        max_response_bytes: int = 1_500_000,
        retries: int = 1,
        client: httpx.AsyncClient | None = None,
        static_pages: dict[str, str] | None = None,
    ) -> None:
        self.timeout = self._build_timeout(timeout)
        self.user_agent = user_agent
        self.max_response_bytes = max(1024, max_response_bytes)
        self.retries = max(0, retries)
        self.client = client
        self.static_pages = static_pages or {}
        self._owned_client: httpx.AsyncClient | None = None

    async def fetch(self, url: str) -> FetchResult:
        normalized = normalize_url(url)
        retrieved_at = utc_now()
        if not is_http_url(normalized):
            return self._failed(normalized, "invalid_url", "Only http/https URLs are allowed.", retrieved_at)

        if normalized in self.static_pages:
            return FetchResult(
                url=normalized,
                final_url=normalized,
                status_code=200,
                content_type="text/html",
                html=self.static_pages[normalized],
                error=None,
                fetch_status="success",
                retrieved_at=retrieved_at,
                content_origin="direct_fetch",
                attempts=1,
                diagnostics={"url": normalized, "attempt": 1, "status_code": 200},
            )

        last_error = "Unknown fetch error."
        status = "error"
        max_attempts = self.retries + 1
        started = time.perf_counter()
        for attempt in range(1, max_attempts + 1):
            attempt_started = time.perf_counter()
            try:
                result = await self._fetch_once(normalized, retrieved_at, attempt)
                result.attempts = attempt
                result.elapsed_seconds = round(time.perf_counter() - started, 4)
                return result
            except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
                status = self._timeout_status(exc)
                last_error = self._exception_message(exc)
                retryable = isinstance(exc, (httpx.ConnectTimeout, httpx.ReadTimeout, asyncio.TimeoutError))
            except httpx.RemoteProtocolError as exc:
                status = "remote_protocol_error"
                last_error = self._exception_message(exc)
                retryable = True
            except httpx.ConnectError as exc:
                status = "ssl_error" if self._is_ssl_error(exc) else "connect_error"
                last_error = self._exception_message(exc)
                retryable = True
            except httpx.HTTPError as exc:
                status = "network_error"
                last_error = self._exception_message(exc)
                retryable = False
            except UnicodeError as exc:
                status = "encoding_error"
                last_error = self._exception_message(exc)
                retryable = False
            except Exception as exc:  # noqa: BLE001 - fetcher isolates untrusted network failures.
                status = "error"
                last_error = self._exception_message(exc)
                retryable = False

            elapsed = round(time.perf_counter() - attempt_started, 4)
            diagnostics = self._diagnostics(normalized, attempt, max_attempts, status, last_error, elapsed)
            logger.debug(
                "Fetch attempt failed url=%s attempt=%s/%s status=%s exception_class=%s "
                "exception_repr=%s status_code=%s timeout_type=%s elapsed_seconds=%s",
                normalized,
                attempt,
                max_attempts,
                status,
                diagnostics.get("exception_class"),
                diagnostics.get("exception_repr"),
                diagnostics.get("status_code"),
                diagnostics.get("timeout_type"),
                elapsed,
            )
            if retryable and attempt < max_attempts:
                await asyncio.sleep(0.2 * (attempt + 1))
                continue
            return self._failed(
                normalized,
                status,
                last_error,
                retrieved_at,
                attempts=attempt,
                elapsed_seconds=round(time.perf_counter() - started, 4),
                diagnostics=diagnostics,
            )

        return self._failed(
            normalized,
            status,
            last_error,
            retrieved_at,
            attempts=max_attempts,
            elapsed_seconds=round(time.perf_counter() - started, 4),
        )

    async def _fetch_once(self, url: str, retrieved_at: str, attempt: int) -> FetchResult:
        headers = {"User-Agent": self.user_agent, "Accept": "text/html,application/xhtml+xml"}
        client = self.client or await self._get_owned_client()
        async with client.stream("GET", url, headers=headers, follow_redirects=True) as response:
            status_code = response.status_code
            final_url = str(response.url)
            content_type = response.headers.get("content-type")
            if status_code >= 400:
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    content_type=content_type,
                    html="",
                    error=f"HTTP {status_code}",
                    fetch_status=f"http_{status_code}",
                    retrieved_at=retrieved_at,
                    attempts=attempt,
                    diagnostics={
                        "url": url,
                        "attempt": attempt,
                        "status_code": status_code,
                        "content_type": content_type,
                    },
                )

            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > self.max_response_bytes:
                    return FetchResult(
                        url=url,
                        final_url=final_url,
                        status_code=status_code,
                        content_type=content_type,
                        html="",
                        error="Response exceeded maximum allowed size.",
                        fetch_status="too_large",
                        retrieved_at=retrieved_at,
                        attempts=attempt,
                        diagnostics={
                            "url": url,
                            "attempt": attempt,
                            "status_code": status_code,
                            "content_type": content_type,
                            "bytes_read": total,
                        },
                    )
                chunks.append(chunk)

            body = b"".join(chunks)
            looks_html = body.lstrip().lower().startswith((b"<!doctype html", b"<html"))
            if content_type and "html" not in content_type.lower() and not looks_html:
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    content_type=content_type,
                    html="",
                    error=f"Non-HTML content type: {content_type}",
                    fetch_status="non_html",
                    retrieved_at=retrieved_at,
                    attempts=attempt,
                    diagnostics={
                        "url": url,
                        "attempt": attempt,
                        "status_code": status_code,
                        "content_type": content_type,
                        "bytes_read": total,
                    },
                )

            encoding = response.encoding or "utf-8"
            html = body.decode(encoding, errors="replace")
            return FetchResult(
                url=url,
                final_url=final_url,
                status_code=status_code,
                content_type=content_type,
                html=html,
                error=None,
                fetch_status="success",
                retrieved_at=retrieved_at,
                attempts=attempt,
                diagnostics={
                    "url": url,
                    "attempt": attempt,
                    "status_code": status_code,
                    "content_type": content_type,
                    "bytes_read": total,
                },
            )

    @staticmethod
    def _failed(
        url: str,
        status: str,
        error: str,
        retrieved_at: str,
        attempts: int = 0,
        elapsed_seconds: float = 0.0,
        diagnostics: dict[str, Any] | None = None,
    ) -> FetchResult:
        return FetchResult(
            url=url,
            final_url=url,
            status_code=None,
            content_type=None,
            html="",
            error=error,
            fetch_status=status,
            retrieved_at=retrieved_at,
            attempts=attempts,
            elapsed_seconds=elapsed_seconds,
            diagnostics=diagnostics,
        )

    async def _get_owned_client(self) -> httpx.AsyncClient:
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=self.timeout, follow_redirects=True)
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    @staticmethod
    def _build_timeout(timeout: float) -> httpx.Timeout:
        total = max(1.0, float(timeout))
        return httpx.Timeout(
            timeout=total,
            connect=min(10.0, total),
            read=total,
            write=min(10.0, total),
            pool=min(5.0, total),
        )

    @staticmethod
    def _timeout_status(exc: BaseException) -> str:
        if isinstance(exc, httpx.ConnectTimeout):
            return "connect_timeout"
        if isinstance(exc, httpx.ReadTimeout):
            return "read_timeout"
        if isinstance(exc, httpx.WriteTimeout):
            return "write_timeout"
        if isinstance(exc, httpx.PoolTimeout):
            return "pool_timeout"
        return "timeout"

    @staticmethod
    def _exception_message(exc: BaseException) -> str:
        return f"{exc.__class__.__name__}: {repr(exc)}"

    @staticmethod
    def _is_ssl_error(exc: BaseException) -> bool:
        current: BaseException | None = exc
        while current is not None:
            if isinstance(current, ssl.SSLError):
                return True
            current = current.__cause__  # type: ignore[assignment]
        return "ssl" in repr(exc).lower()

    @staticmethod
    def _diagnostics(
        url: str,
        attempt: int,
        max_attempts: int,
        status: str,
        error: str,
        elapsed_seconds: float,
    ) -> dict[str, Any]:
        exception_class = error.split(":", 1)[0] if ":" in error else None
        return {
            "url": url,
            "attempt": attempt,
            "max_attempts": max_attempts,
            "status_code": None,
            "timeout_type": status if "timeout" in status else None,
            "exception_class": exception_class,
            "exception_repr": error,
            "elapsed_seconds": elapsed_seconds,
        }
