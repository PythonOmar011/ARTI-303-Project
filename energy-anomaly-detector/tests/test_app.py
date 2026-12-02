"""Smoke test of the Streamlit interface (headless)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_on_bundled_sample():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Use bundled sample").run()
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert any(m.label == "Anomalies flagged" for m in at.metric)
