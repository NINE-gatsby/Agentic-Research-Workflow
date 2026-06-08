from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv

from .json_utils import parse_json_fallback


@dataclass(slots=True)
class LLMConfig:
    provider: str
    api_key: str | None
    base_url: str | None
    model: str
    temperature: float = 0.2


class LLMClient:
    """Small OpenAI-compatible LLM wrapper with a deterministic mock mode."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        load_dotenv()
        provider = (provider or os.getenv("LLM_PROVIDER") or "mock").lower()
        self.config = self._build_config(provider, model, temperature)

    @property
    def provider(self) -> str:
        return self.config.provider

    def _build_config(
        self, provider: str, model: str | None, temperature: float
    ) -> LLMConfig:
        if provider == "openai":
            return LLMConfig(
                provider="openai",
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=temperature,
            )
        if provider == "deepseek":
            return LLMConfig(
                provider="deepseek",
                api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                model=model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                temperature=temperature,
            )
        return LLMConfig(
            provider="mock",
            api_key=None,
            base_url=None,
            model=model or "mock-model",
            temperature=temperature,
        )

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        if self.config.provider == "mock":
            return "MOCK_RESPONSE"

        if not self.config.api_key:
            env_name = "OPENAI_API_KEY" if self.config.provider == "openai" else "DEEPSEEK_API_KEY"
            raise RuntimeError(f"{env_name} is required for provider={self.config.provider}.")

        from openai import OpenAI

        client = OpenAI(api_key=self.config.api_key, base_url=self.config.base_url)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
        )
        return response.choices[0].message.content or ""

    def generate_json(
        self,
        prompt: str,
        default: Any,
        system_prompt: str | None = None,
    ) -> Any:
        if self.config.provider == "mock":
            return default
        return parse_json_fallback(self.generate(prompt, system_prompt), default)

