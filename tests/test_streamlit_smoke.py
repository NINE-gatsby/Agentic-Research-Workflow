from __future__ import annotations

from streamlit.testing.v1 import AppTest


def _app(monkeypatch) -> AppTest:
    monkeypatch.setenv("RUNTIME_PROFILE", "mock")
    return AppTest.from_file("app.py", default_timeout=60).run()


def test_streamlit_loads_and_mock_pipeline_survives_reruns(monkeypatch) -> None:
    app = _app(monkeypatch)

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


def test_streamlit_business_error_is_reported_without_crashing(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("RUNTIME_PROFILE", "mock")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app = AppTest.from_file("app.py", default_timeout=30).run()
    app.selectbox[1].select("openai").run()
    app.checkbox[0].uncheck().run()
    app.checkbox[1].uncheck().run()
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert app.error
    assert any("Run failed" in str(item.value) for item in app.error)
    assert app.session_state["pipeline_running"] is False
