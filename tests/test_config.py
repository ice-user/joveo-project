"""Which .env file is read, and which values are rejected before they can do harm."""

import pytest

from talent_scout.config import ConfigError, load_settings

NAMES = (
    "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY",
    "LLM_PROVIDER", "LLM_MODEL", "LLM_FALLBACK_MODEL", "LLM_TEMPERATURE", "TARGET_POSTINGS",
    "MIN_POSTINGS", "MAX_BROADEN_RETRIES", "MAX_API_CALLS_PER_RUN", "DEBUG",
)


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


def _load(monkeypatch, tmp_path, **env):
    """Load settings from an empty folder with exactly the given variables set."""
    _clear(monkeypatch)
    monkeypatch.chdir(tmp_path)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return load_settings(require_keys=False)


@pytest.mark.parametrize("raw", ["-0.1", "2.1", "3", "nan", "inf", "-inf", "abc"])
def test_temperature_outside_0_to_2_is_rejected(monkeypatch, tmp_path, raw):
    with pytest.raises(ConfigError, match="LLM_TEMPERATURE"):
        _load(monkeypatch, tmp_path, LLM_TEMPERATURE=raw)


@pytest.mark.parametrize("raw, expected", [("", None), ("0", 0.0), ("0.2", 0.2), ("2", 2.0)])
def test_temperature_at_the_edges_is_accepted(monkeypatch, tmp_path, raw, expected):
    assert _load(monkeypatch, tmp_path, LLM_TEMPERATURE=raw).llm_temperature == expected


@pytest.mark.parametrize("name", ["TARGET_POSTINGS", "MIN_POSTINGS", "MAX_BROADEN_RETRIES", "MAX_API_CALLS_PER_RUN"])
def test_negative_counts_are_rejected_not_clamped(monkeypatch, tmp_path, name):
    with pytest.raises(ConfigError, match=name):
        _load(monkeypatch, tmp_path, **{name: "-1"})


@pytest.mark.parametrize("name", ["TARGET_POSTINGS", "MIN_POSTINGS", "MAX_API_CALLS_PER_RUN"])
def test_zero_counts_that_must_be_positive_are_rejected(monkeypatch, tmp_path, name):
    with pytest.raises(ConfigError, match=name):
        _load(monkeypatch, tmp_path, **{name: "0"})


def test_zero_broaden_retries_is_accepted(monkeypatch, tmp_path):
    assert _load(monkeypatch, tmp_path, MAX_BROADEN_RETRIES="0").max_broaden_retries == 0


def test_min_above_target_is_rejected(monkeypatch, tmp_path):
    with pytest.raises(ConfigError, match=r"MIN_POSTINGS \(11\) must not exceed TARGET_POSTINGS \(10\)"):
        _load(monkeypatch, tmp_path, TARGET_POSTINGS="10", MIN_POSTINGS="11")


def test_min_equal_to_target_is_accepted(monkeypatch, tmp_path):
    settings = _load(monkeypatch, tmp_path, TARGET_POSTINGS="10", MIN_POSTINGS="10")
    assert (settings.target_postings, settings.min_postings) == (10, 10)


@pytest.mark.parametrize("name", ["TARGET_POSTINGS", "MIN_POSTINGS", "MAX_BROADEN_RETRIES", "MAX_API_CALLS_PER_RUN"])
def test_non_whole_counts_are_rejected(monkeypatch, tmp_path, name):
    with pytest.raises(ConfigError, match=name):
        _load(monkeypatch, tmp_path, **{name: "1.5"})


def test_a_budget_that_cannot_even_fetch_once_is_rejected(monkeypatch, tmp_path):
    # 4 calls with 2 retries reserve all 4 (RESERVED_CALLS_PER_RETRY=2), so the
    # first round would get a zero allowance and the run could never fetch.
    with pytest.raises(ConfigError, match="MAX_API_CALLS_PER_RUN"):
        _load(monkeypatch, tmp_path, MAX_API_CALLS_PER_RUN="4", MAX_BROADEN_RETRIES="2")


def test_a_budget_one_call_over_the_reserve_is_accepted(monkeypatch, tmp_path):
    settings = _load(monkeypatch, tmp_path, MAX_API_CALLS_PER_RUN="5", MAX_BROADEN_RETRIES="2")
    assert (settings.max_api_calls, settings.max_broaden_retries) == (5, 2)


def test_zero_retries_needs_no_reserve(monkeypatch, tmp_path):
    settings = _load(monkeypatch, tmp_path, MAX_API_CALLS_PER_RUN="1", MAX_BROADEN_RETRIES="0")
    assert (settings.max_api_calls, settings.max_broaden_retries) == (1, 0)
