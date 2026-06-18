from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import urldefrag, urlparse


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 AgenticResearchWorkflow/0.1"
)

HIGH_QUALITY_DOMAIN_HINTS = (
    ".gov",
    ".edu",
    "arxiv.org",
    "acm.org",
    "ieee.org",
    "nature.com",
    "science.org",
    "microsoft.com",
    "googleblog.com",
    "openai.com",
    "anthropic.com",
    "huggingface.co",
    "github.com",
    "ietf.org",
    "w3.org",
)

LOW_QUALITY_DOMAIN_HINTS = (
    "fxbaogao",
    "baogao",
    "report",
    "doc88",
    "wenku",
    "login",
    "signup",
    "register",
    "download",
    "paywall",
)

LOW_QUALITY_PATH_HINTS = (
    "/login",
    "/signup",
    "/register",
    "/download",
    "/user/",
    "/cart",
)


def normalize_url(url: str) -> str:
    cleaned = (url or "").strip()
    defragged, _fragment = urldefrag(cleaned)
    return defragged


def is_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def domain_from_url(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc.lower()


def score_url(url: str, title: str = "", snippet: str = "") -> int:
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    domain = parsed.netloc.lower()
    path = parsed.path.lower()
    haystack = f"{domain} {path} {title.lower()} {snippet.lower()}"
    score = 50

    if parsed.scheme == "https":
        score += 5
    if any(hint in domain for hint in HIGH_QUALITY_DOMAIN_HINTS):
        score += 35
    if domain.endswith((".gov", ".edu", ".org")):
        score += 10
    if any(token in haystack for token in ("official", "官方", "research", "paper", "whitepaper", "documentation")):
        score += 8
    if any(hint in haystack for hint in LOW_QUALITY_DOMAIN_HINTS):
        score -= 35
    if any(hint in path for hint in LOW_QUALITY_PATH_HINTS):
        score -= 30
    if path.endswith((".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx")):
        score -= 12
    if "?" in normalized and len(parsed.query) > 80:
        score -= 8
    return score


def select_search_results(results: Iterable[object], limit: int) -> list[object]:
    seen_urls: set[str] = set()
    seen_domains: set[str] = set()
    scored: list[tuple[int, int, object]] = []

    for index, result in enumerate(results):
        url = normalize_url(str(getattr(result, "url", "")))
        if not is_http_url(url) or url in seen_urls:
            continue
        seen_urls.add(url)
        title = str(getattr(result, "title", ""))
        snippet = str(getattr(result, "snippet", ""))
        scored.append((score_url(url, title, snippet), -index, result))

    ranked = [item[2] for item in sorted(scored, key=lambda item: (item[0], item[1]), reverse=True)]
    selected: list[object] = []
    overflow: list[object] = []
    for result in ranked:
        domain = domain_from_url(str(getattr(result, "url", "")))
        if domain and domain not in seen_domains:
            selected.append(result)
            seen_domains.add(domain)
        else:
            overflow.append(result)
        if len(selected) >= limit:
            return selected

    for result in overflow:
        selected.append(result)
        if len(selected) >= limit:
            break
    return selected
