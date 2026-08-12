from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

from .models import TokenCountResult


logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u4e00-\u9fff]")


class TokenCounter:
    def __init__(self, tokenizer_mode: str = "auto", model_name: str | None = None) -> None:
        self.tokenizer_mode = (tokenizer_mode or "auto").lower()
        self.model_name = model_name

    def count_text(self, text: str, model: str | None = None) -> TokenCountResult:
        model_name = model or self.model_name
        text = text or ""
        if not text:
            return TokenCountResult(
                token_count=0,
                estimated=True,
                tokenizer_name="empty",
                model_name=model_name,
                fallback_reason="empty_text",
            )

        if self.tokenizer_mode in {"auto", "tiktoken"}:
            result = self._count_with_tiktoken(text, model_name)
            if result is not None:
                return result
            if self.tokenizer_mode == "tiktoken":
                return self._heuristic_count(text, model_name, "tiktoken_unavailable")

        if model_name and self.tokenizer_mode in {"auto", "hf", "huggingface"}:
            result = self._count_with_hf(text, model_name)
            if result is not None:
                return result
            if self.tokenizer_mode in {"hf", "huggingface"}:
                return self._heuristic_count(text, model_name, "huggingface_tokenizer_unavailable")

        return self._heuristic_count(text, model_name, "tokenizer_unavailable")

    def _count_with_tiktoken(self, text: str, model_name: str | None) -> TokenCountResult | None:
        try:
            import tiktoken  # type: ignore

            try:
                encoding = tiktoken.encoding_for_model(model_name or "gpt-4o-mini")
                tokenizer_name = f"tiktoken:{encoding.name}"
            except Exception:
                encoding = tiktoken.get_encoding("cl100k_base")
                tokenizer_name = "tiktoken:cl100k_base"
            return TokenCountResult(
                token_count=len(encoding.encode(text)),
                estimated=False,
                tokenizer_name=tokenizer_name,
                model_name=model_name,
                fallback_reason=None,
            )
        except Exception as exc:  # noqa: BLE001 - tokenizer availability is optional.
            logger.debug("tiktoken unavailable for token counting: %r", exc)
            return None

    def _count_with_hf(self, text: str, model_name: str | None) -> TokenCountResult | None:
        if not model_name:
            return None
        try:
            tokenizer = _load_hf_tokenizer(model_name)
            if tokenizer is None:
                return None
            return TokenCountResult(
                token_count=len(tokenizer.encode(text, add_special_tokens=False)),
                estimated=False,
                tokenizer_name=f"huggingface:{model_name}",
                model_name=model_name,
                fallback_reason=None,
            )
        except Exception as exc:  # noqa: BLE001 - fallback must keep pipeline alive.
            logger.debug("HF tokenizer unavailable for token counting model=%s: %r", model_name, exc)
            return None

    @staticmethod
    def _heuristic_count(text: str, model_name: str | None, reason: str) -> TokenCountResult:
        cjk_count = len(_CJK_RE.findall(text))
        non_cjk_text = _CJK_RE.sub(" ", text)
        latin_tokens = _LATIN_TOKEN_RE.findall(non_cjk_text)
        # CJK text tends to be closer to one token per character; Latin text is closer
        # to word-like units plus punctuation. This is an estimate, not a tokenizer.
        count = cjk_count + len([token for token in latin_tokens if token.strip()])
        return TokenCountResult(
            token_count=max(1, count),
            estimated=True,
            tokenizer_name="heuristic:mixed-cjk-latin",
            model_name=model_name,
            fallback_reason=reason,
        )


@lru_cache(maxsize=4)
def _load_hf_tokenizer(model_name: str) -> Any | None:
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception as exc:  # noqa: BLE001 - no model download in token counting.
        logger.debug("Could not load local HF tokenizer model=%s: %r", model_name, exc)
        return None
