"""Which .env file is read."""

from talent_scout.config import load_settings

NAMES = ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER", "MIN_POSTINGS")


def _clear(monkeypatch):
    for name in NAMES:
        monkeypatch.setenv(name, "")  # setenv first so anything loaded is undone afterwards
        monkeypatch.delenv(name)


def test_env_files_in_parent_folders_are_ignored(monkeypatch, tmp_path):
    _clear(monkeypatch)
    (tmp_path / ".env").write_text("MIN_POSTINGS=7\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    assert load_settings(require_keys=False).min_postings == 25


def test_a_utf16_env_file_in_the_project_is_read(monkeypatch, tmp_path):
    _clear(monkeypatch)
    (tmp_path / ".env").write_text("MIN_POSTINGS=7\n", encoding="utf-16")
    monkeypatch.chdir(tmp_path)
    assert load_settings(require_keys=False).min_postings == 7
