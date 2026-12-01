from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "app.py")


def start(monkeypatch, folder):
    monkeypatch.setenv("SCREENING_ARTIFACTS", str(folder))
    return AppTest.from_file(APP, default_timeout=60).run()


def test_without_model(tmp_path, monkeypatch):
    app = start(monkeypatch, tmp_path)
    assert not app.exception and app.info


def test_questionnaire_gives_estimate_with_disclaimer(trained, monkeypatch):
    folder, _ = trained
    app = start(monkeypatch, folder)
    assert not app.exception
    assert "not a medical device" in app.warning[0].value
    app.number_input(key="BMI").set_value(40)
    app.selectbox(key="HighBP").set_value(1)
    app.button[0].click().run()
    assert not app.exception
    assert any(m.label == "Estimated probability" for m in app.metric)
