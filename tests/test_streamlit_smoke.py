from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import main
import streamlit_runtime
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_ROOT = ROOT / "outputs"


def _outputs_snapshot() -> dict[str, tuple[int, int, str]]:
    if not OUTPUTS_ROOT.exists():
        return {}
    snapshot: dict[str, tuple[int, int, str]] = {}
    for path in sorted(item for item in OUTPUTS_ROOT.rglob("*") if item.is_file()):
        stat = path.stat()
        snapshot[str(path.relative_to(OUTPUTS_ROOT))] = (
            stat.st_size,
            stat.st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    return snapshot


def _configure_isolated_outputs(monkeypatch, tmp_path: Path) -> Path:
    original_run_pipeline = main.run_pipeline
    original_write_error_log = streamlit_runtime.write_error_log
    error_root = tmp_path / "streamlit_errors"

    async def run_pipeline_without_outputs(*args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["save_outputs"] = False
        return await original_run_pipeline(*args, **kwargs)

    def write_error_log_to_temp(
        error: BaseException,
        *,
        runtime_config: dict[str, Any],
        output_root: str | Path = error_root,
    ) -> str:
        del output_root
        return original_write_error_log(
            error,
            runtime_config=runtime_config,
            output_root=error_root,
        )

    monkeypatch.setattr(main, "run_pipeline", run_pipeline_without_outputs)
    monkeypatch.setattr(streamlit_runtime, "write_error_log", write_error_log_to_temp)
    return error_root


def _app(monkeypatch, tmp_path: Path) -> tuple[AppTest, Path]:
    monkeypatch.setenv("RUNTIME_PROFILE", "mock")
    error_root = _configure_isolated_outputs(monkeypatch, tmp_path)
    return AppTest.from_file("app.py", default_timeout=60).run(), error_root


def test_streamlit_loads_and_mock_pipeline_survives_reruns(monkeypatch, tmp_path) -> None:
    before = _outputs_snapshot()
    app, error_root = _app(monkeypatch, tmp_path)

    assert not app.exception
    assert app.selectbox[0].label == "Runtime Profile"
    assert app.selectbox[0].value == "mock"
    assert app.button

    app.checkbox[0].uncheck().run()
    app.checkbox[1].uncheck().run()
    app.button[0].click().run(timeout=60)

    assert not app.exception
    assert app.session_state["runtime_profile"] == "mock"
    assert app.session_state["pipeline_running"] is False
    assert app.session_state["result"]
    assert all("runtime_profile" not in str(item.value) for item in app.error)
    assert app.button[0].disabled is False

    app.run()
    app.run()
    assert not app.exception
    assert app.session_state["runtime_profile"] == "mock"
    assert not error_root.exists()
    assert _outputs_snapshot() == before
    assert "save_outputs=True" in (ROOT / "app.py").read_text(encoding="utf-8")


def test_streamlit_business_error_is_reported_without_crashing(monkeypatch, tmp_path) -> None:
    before = _outputs_snapshot()
    monkeypatch.setenv("RUNTIME_PROFILE", "mock")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    error_root = _configure_isolated_outputs(monkeypatch, tmp_path)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    app.selectbox[1].select("openai").run()
    app.checkbox[0].uncheck().run()
    app.checkbox[1].uncheck().run()
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert app.error
    assert any("Run failed" in str(item.value) for item in app.error)
    assert app.session_state["pipeline_running"] is False
    error_logs = list(error_root.glob("*.json"))
    assert len(error_logs) == 1
    assert any(str(error_logs[0]) in str(item.value) for item in app.caption)
    assert _outputs_snapshot() == before
