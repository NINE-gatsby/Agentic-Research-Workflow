from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any


logger = logging.getLogger(__name__)


def _safe_default(default: Any) -> Any:
    return copy.deepcopy(default)


def _parse_candidate(candidate: str) -> Any | None:
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _extract_code_blocks(text: str) -> list[str]:
    pattern = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
    return [match.group(1).strip() for match in pattern.finditer(text)]


def _extract_first_json_span(text: str) -> str | None:
    starts = [idx for idx, char in enumerate(text) if char in "[{"]
    pairs = {"{": "}", "[": "]"}
    opening = set(pairs)
    closing = set(pairs.values())

    for start in starts:
        stack: list[str] = []
        in_string = False
        escaped = False

        for idx in range(start, len(text)):
            char = text[idx]

            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
                continue

            if char in opening:
                stack.append(pairs[char])
                continue

            if char in closing:
                if not stack or char != stack[-1]:
                    break
                stack.pop()
                if not stack:
                    return text[start : idx + 1]

    return None


def parse_json_fallback(text: str, default: Any) -> Any:
    """Parse JSON with three fallback layers.

    Layer 1: direct json.loads.
    Layer 2: parse JSON fenced code blocks.
    Layer 3: extract the first balanced object or array span.
    """

    if not isinstance(text, str):
        logger.warning("JSON fallback received non-string text; returning default.")
        return _safe_default(default)

    direct = _parse_candidate(text.strip())
    if direct is not None:
        return direct

    for block in _extract_code_blocks(text):
        parsed = _parse_candidate(block)
        if parsed is not None:
            return parsed

    span = _extract_first_json_span(text)
    if span:
        parsed = _parse_candidate(span)
        if parsed is not None:
            return parsed

    logger.warning("Could not parse JSON after all fallback layers; returning default.")
    return _safe_default(default)

