"""CLI, Streamlit UI and real provider wiring, all offline."""

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import talent_scout.config
import talent_scout.graph
from conftest import job, page_of, fake_graph
from talent_scout import schemas
from talent_scout.config import Settings
from talent_scout.llm import build_llm_client
from talent_scout.tools.adzuna import AdzunaClient, make_search_tool
from test_graph import Vague

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def _vague():
    return Vague(role="Engineer", location="Texas", country="us")


def test_cli_asks_resumes_and_saves(monkeypatch, tmp_path, capsys, settings, adzuna):
    import cli

    adzuna.mock(side_effect=page_of([job(i, "Software Engineer") for i in range(40)]))
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_app", lambda s, plan_approval=False: fake_graph(s, _vague()))
    answers = iter(["software", "Austin"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(sys, "argv", ["cli.py", "Engineer", "Texas", "--out", str(tmp_path)])

    assert cli.main() == 0
    brief = json.loads((tmp_path / "brief.json").read_text(encoding="utf-8"))
    assert brief["location"] == "Austin"
    assert "Which city?" in (tmp_path / "transcript.md").read_text(encoding="utf-8")
    assert "Talent market brief" in (tmp_path / "brief.md").read_text(encoding="utf-8")


def test_streamlit_shows_questions_then_brief(monkeypatch, settings, adzuna):
    adzuna.mock(side_effect=page_of([job(i, "Software Engineer") for i in range(40)]))
    monkeypatch.setattr(talent_scout.config, "load_settings", lambda: settings)
    monkeypatch.setattr(talent_scout.graph, "build_app",
                        lambda s, plan_approval=False, store=None: fake_graph(s, _vague()))

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.text_input[0].input("Engineer, Texas")
    app.button[0].click().run()
    assert not app.exception
    assert app.subheader[0].value == "A quick question first"

    app.text_input(key="answer_0_0").input("software")
    app.text_input(key="answer_0_1").input("Austin")
    app.button[-1].click().run()
    assert not app.exception
    assert any("Talent market brief" in m.value for m in app.markdown)


@pytest.mark.parametrize("provider, model", [
    ("anthropic", "claude-sonnet-5-5"), ("openai", "gpt-test"), ("google", "gemini-test"),
])
def test_every_llm_schema_and_the_tool_bind_to_real_providers(provider, model):
    """Builds the request objects without sending anything."""
    settings = Settings(llm_api_key="test", llm_provider=provider, llm_model=model, llm_fallback_model="")
    client = build_llm_client(settings)
    for schema in (schemas.ParsedRequest, schemas.ClarityAssessment, schemas.SearchPlanDraft,
                   schemas.BatchSkills, schemas.MarketBriefDraft):
        client.primary.with_structured_output(schema, method="json_schema")
    tool = make_search_tool(AdzunaClient("a", "b"), settings)
    client.primary.bind_tools([tool])


def test_the_model_is_not_shown_injected_tool_arguments(settings):
    tool = make_search_tool(AdzunaClient("a", "b"), settings)
    shown = set(tool.tool_call_schema.model_json_schema()["properties"])
    assert shown == {"what", "country", "where", "page", "results_per_page", "max_days_old", "title_only"}
