from __future__ import annotations

from runtime_profiles import (
    RUNTIME_PROFILES,
    default_runtime_profile,
    resolve_runtime_profile,
    runtime_profile_defaults,
)


def test_default_runtime_profile_is_shared_and_non_empty(monkeypatch) -> None:
    monkeypatch.setenv("RUNTIME_PROFILE", "mock")

    assert default_runtime_profile() == "mock"
    assert runtime_profile_defaults(None)["vector_store"] == "none"


def test_runtime_profiles_resolve_expected_backends() -> None:
    mock = resolve_runtime_profile(runtime_profile="mock")
    local = resolve_runtime_profile(runtime_profile="local-hybrid")
    server = resolve_runtime_profile(runtime_profile="server-native")

    assert (mock.vector_config.vector_store, mock.vector_config.qdrant_mode) == ("none", "local")
    assert (local.vector_config.vector_store, local.vector_config.qdrant_mode) == ("qdrant", "local")
    assert local.vector_config.sparse_backend == "local_bm25"
    assert (server.vector_config.qdrant_mode, server.vector_config.sparse_backend) == ("server", "qdrant_bm25")
    assert server.vector_config.retrieval_mode == "hybrid"
    assert server.vector_config.hybrid_fusion == "rrf"


def test_explicit_ui_values_override_profile_defaults() -> None:
    resolved = resolve_runtime_profile(
        runtime_profile="server-native",
        search_provider="tavily",
        qdrant_url="http://127.0.0.1:7333",
        final_top_k=3,
        enable_context_compression=False,
    )

    assert resolved.search_provider == "tavily"
    assert resolved.vector_config.qdrant_url == "http://127.0.0.1:7333"
    assert resolved.vector_config.final_top_k == 3
    assert resolved.context_config.enabled is False


def test_profiles_and_safe_runtime_config_contain_no_api_key(monkeypatch) -> None:
    monkeypatch.setenv("QDRANT_API_KEY", "should-not-appear")
    resolved = resolve_runtime_profile(runtime_profile="server-native")
    safe = resolved.to_safe_dict(enable_web_search=True)

    assert all("api_key" not in key.lower() for key in safe)
    assert "should-not-appear" not in repr(safe)
    assert "should-not-appear" not in repr(RUNTIME_PROFILES)
