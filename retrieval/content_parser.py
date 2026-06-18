from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from html.parser import HTMLParser


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ParsedContent:
    title: str
    text: str
    chunks: list[str]


class ContentParser:
    def __init__(self, chunk_chars: int = 1200, max_chunks: int = 6) -> None:
        self.chunk_chars = max(300, chunk_chars)
        self.max_chunks = max(1, max_chunks)

    def parse(
        self,
        html_text: str,
        url: str = "",
        title_hint: str = "",
        max_chars: int = 8000,
    ) -> ParsedContent:
        if not html_text:
            return ParsedContent(title=title_hint or url, text="", chunks=[])

        title = title_hint
        extracted = self._extract_with_trafilatura(html_text, url)
        if not extracted:
            title, extracted = self._extract_with_beautifulsoup(html_text, title_hint)
        if not extracted:
            title, extracted = self._extract_with_stdlib(html_text, title_hint)

        clean_text = self._clean_text(extracted)[:max_chars]
        chunks = self._chunk_text(clean_text)
        return ParsedContent(title=title or title_hint or url, text=clean_text, chunks=chunks)

    def parse_text(
        self,
        text: str,
        url: str = "",
        title_hint: str = "",
        max_chars: int = 8000,
    ) -> ParsedContent:
        clean_text = self._clean_text(text)[:max_chars]
        return ParsedContent(
            title=title_hint or url,
            text=clean_text,
            chunks=self._chunk_text(clean_text),
        )

    def _extract_with_trafilatura(self, html_text: str, url: str) -> str:
        try:
            import trafilatura  # type: ignore[import-not-found]

            extracted = trafilatura.extract(
                html_text,
                url=url or None,
                include_tables=True,
                include_comments=False,
                favor_recall=True,
            )
            return extracted or ""
        except Exception as exc:
            logger.debug("trafilatura extraction unavailable or failed: %s", exc)
            return ""

    def _extract_with_beautifulsoup(self, html_text: str, title_hint: str) -> tuple[str, str]:
        try:
            from bs4 import BeautifulSoup  # type: ignore[import-not-found]

            soup = BeautifulSoup(html_text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form"]):
                tag.decompose()
            title = title_hint or (soup.title.get_text(" ", strip=True) if soup.title else "")
            blocks = []
            for tag in soup.find_all(["h1", "h2", "h3", "p", "li", "td", "th"]):
                text = tag.get_text(" ", strip=True)
                if text:
                    blocks.append(text)
            return title, "\n".join(blocks)
        except Exception as exc:
            logger.debug("BeautifulSoup extraction unavailable or failed: %s", exc)
            return title_hint, ""

    def _extract_with_stdlib(self, html_text: str, title_hint: str) -> tuple[str, str]:
        parser = _HTMLTextExtractor()
        parser.feed(html_text)
        parser.close()
        return title_hint or parser.title, "\n".join(parser.blocks)

    def _chunk_text(self, text: str) -> list[str]:
        if not text:
            return []

        paragraphs = [part.strip() for part in text.split("\n") if part.strip()]
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            if len(current) + len(paragraph) + 1 <= self.chunk_chars:
                current = f"{current}\n{paragraph}".strip()
                continue
            if current:
                chunks.append(current)
            current = paragraph
            if len(chunks) >= self.max_chunks:
                break
        if current and len(chunks) < self.max_chunks:
            chunks.append(current)
        return chunks[: self.max_chunks]

    @staticmethod
    def _clean_text(text: str) -> str:
        text = html.unescape(text)
        text = re.sub(r"[\t\r\f\v]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        lines = [line.strip() for line in text.splitlines()]
        return "\n".join(line for line in lines if len(line) >= 2).strip()


class _HTMLTextExtractor(HTMLParser):
    block_tags = {"h1", "h2", "h3", "p", "li", "td", "th", "caption"}
    ignored_tags = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self.title = ""
        self._current: list[str] = []
        self._ignored_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.ignored_tags:
            self._ignored_depth += 1
            return
        if self._ignored_depth:
            return
        if tag == "title":
            self._in_title = True
        if tag in self.block_tags:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in self.ignored_tags and self._ignored_depth:
            self._ignored_depth -= 1
            return
        if self._ignored_depth:
            return
        if tag == "title":
            self._in_title = False
        if tag in self.block_tags:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title = f"{self.title} {text}".strip()
            return
        self._current.append(text)

    def close(self) -> None:
        self._flush()
        super().close()

    def _flush(self) -> None:
        if not self._current:
            return
        text = " ".join(self._current).strip()
        self._current = []
        if text:
            self.blocks.append(text)
