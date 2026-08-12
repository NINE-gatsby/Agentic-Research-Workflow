from __future__ import annotations

import pytest

from context import ContextConfig, ContextManager, TokenCounter
import context.token_counter as token_counter_module


def test_context_config_ignores_embedding_model_env(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "legacy-hashing")
    monkeypatch.delenv("CONTEXT_TOKENIZER_MODEL", raising=False)

    config = ContextConfig.from_env()

    assert config.model_name is None


def test_explicit_context_tokenizer_env_reaches_token_counter(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "legacy-hashing")
    monkeypatch.setenv("CONTEXT_TOKENIZER_MODEL", "explicit-context-tokenizer")

    manager = ContextManager(ContextConfig.from_env())

    assert manager.token_counter.model_name == "explicit-context-tokenizer"


def test_auto_without_model_skips_hf_when_tiktoken_unavailable(monkeypatch) -> None:
    counter = TokenCounter(tokenizer_mode="auto", model_name=None)
    monkeypatch.setattr(counter, "_count_with_tiktoken", lambda text, model_name: None)

    hf_calls = 0

    def fail_if_called(model_name: str):
        nonlocal hf_calls
        hf_calls += 1
        raise AssertionError("HF loader path must not run without a context tokenizer model")

    monkeypatch.setattr(token_counter_module, "_load_hf_tokenizer", fail_if_called)

    result = counter.count_text("hello world")

    assert result.token_count > 0
    assert result.estimated is True
    assert result.tokenizer_name == "heuristic:mixed-cjk-latin"
    assert hf_calls == 0


def test_legacy_hashing_scenario_returns_without_hf_loader(monkeypatch) -> None:
    counter = TokenCounter(tokenizer_mode="auto", model_name=None)
    monkeypatch.setattr(counter, "_count_with_tiktoken", lambda text, model_name: None)
    hf_calls = 0

    def track_hf(text: str, model_name: str | None):
        nonlocal hf_calls
        hf_calls += 1
        return None

    monkeypatch.setattr(counter, "_count_with_hf", track_hf)

    result = counter.count_text("hello world")

    assert result.token_count > 0
    assert hf_calls == 0


def test_explicit_hf_load_failure_falls_back_to_heuristic(monkeypatch) -> None:
    counter = TokenCounter(tokenizer_mode="auto", model_name="explicit-context-tokenizer")
    monkeypatch.setattr(counter, "_count_with_tiktoken", lambda text, model_name: None)
    monkeypatch.setattr(token_counter_module, "_load_hf_tokenizer", lambda model_name: None)

    result = counter.count_text("hello world")

    assert result.token_count > 0
    assert result.estimated is True
    assert result.tokenizer_name == "heuristic:mixed-cjk-latin"
    assert result.model_name == "explicit-context-tokenizer"


def test_explicit_context_tokenizer_model_can_use_hf(monkeypatch) -> None:
    counter = TokenCounter(tokenizer_mode="auto", model_name="explicit-context-tokenizer")
    monkeypatch.setattr(counter, "_count_with_tiktoken", lambda text, model_name: None)
    seen_models: list[str | None] = []

    def use_hf(text: str, model_name: str | None):
        seen_models.append(model_name)
        return counter._heuristic_count(text, model_name, "test-hf-loader")

    monkeypatch.setattr(counter, "_count_with_hf", use_hf)

    result = counter.count_text("hello world")

    assert seen_models == ["explicit-context-tokenizer"]
    assert result.model_name == "explicit-context-tokenizer"


@pytest.mark.parametrize(
    "text",
    [
        "Version 2 ships on 2026-08-12.",
        "中文证据包含数字 2026。",
        "Agent 工作流 v2 has 4 evidence chunks.",
    ],
)
def test_heuristic_mixed_text_is_stable_and_positive(text: str) -> None:
    counter = TokenCounter(tokenizer_mode="heuristic")

    first = counter.count_text(text)
    second = counter.count_text(text)

    assert first.token_count == second.token_count
    assert first.token_count > 0
    assert first.estimated is True
    assert first.tokenizer_name == "heuristic:mixed-cjk-latin"
