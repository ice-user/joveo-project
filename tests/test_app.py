"""The Streamlit screen loads and explains missing keys instead of crashing."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from talent_scout import config

APP = str(Path(__file__).parent.parent / "app.py")


def test_app_reports_missing_keys(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda *args, **kwargs: None)
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert "Missing settings" in app.error[0].value
