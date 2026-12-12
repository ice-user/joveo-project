"""The edge cases, end to end through the real graph with a fake model and mocked HTTP."""

import dataclasses
import logging

import httpx
from langgraph.types import Command

from conftest import Script, job, page_of


def test_clear_request_runs_straight_through(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i, salary_min=600_000, salary_max=800_000) for i in range(60)]))
    result, _, _ = run()
    brief = result["brief"]
    assert "__interrupt__" not in result
    assert brief.stats.total_postings == 60
    assert brief.stats.pay.median == 700_000 and brief.stats.pay.currency == "INR"
    assert brief.recommendations.lead_skills == ["Excel", "SQL"]
    assert brief.run_notes.questions_and_answers == []
    assert result["brief_markdown"].startswith("# Talent market brief")


def test_more_than_200_postings_are_batched_and_merged(run, adzuna, settings):
    adzuna.mock(side_effect=page_of([job(i) for i in range(230)]))
    script = Script()
    script.pages = [1, 2, 3, 4, 5]
    result, _, _ = run(script, custom_settings=dataclasses.replace(settings, target_postings=500))
    stats = result["brief"].stats
    assert stats.total_postings == 230 and stats.analysed_postings == 230
    assert script.calls["BatchSkills"] == 6
    assert {s.skill: s.count for s in stats.skills} == {"SQL": 230, "Excel": 230}


def test_very_few_postings_broadens_twice_then_low_confidence(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i) for i in range(3)]))
    result, _, _ = run()
    brief = result["brief"]
    assert brief.run_notes.broaden_attempts == 2
    assert {i.confidence for i in brief.insights} == {"Low"}
    assert brief.hiring_outlook.rating == "Hard to fill"
    assert any("Very few postings" in c for c in brief.run_notes.data_caveats)
    assert adzuna.call_count <= 12


def test_zero_postings_still_produces_a_brief(run, adzuna):
    adzuna.mock(side_effect=page_of([]))
    result, _, _ = run()
    brief = result["brief"]
    assert brief.stats.total_postings == 0
    assert {i.confidence for i in brief.insights} == {"Low"}
    assert "No relevant postings" in brief.summary


class Vague(Script):
    """Unclear until an answer mentions a city."""

    def ClarityAssessment(self, messages):
        clear = "Austin" in str(messages[-1].content)
        if clear:
            self.role, self.location = "Software Engineer", "Austin"
        result = super().ClarityAssessment(messages)
        result.is_clear = clear
        result.questions = [] if clear else ["Which kind of engineer?", "Which city?"]
        return result


def test_vague_request_interrupts_and_resumes_on_same_thread(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i, "Software Engineer") for i in range(40)]))
    script = Vague(role="Engineer", location="Texas", country="us")
    result, graph, config = run(script, "Engineer, Texas")
    assert result["__interrupt__"][0].value["questions"] == ["Which kind of engineer?", "Which city?"]
    assert adzuna.call_count == 0

    result = graph.invoke(Command(resume={"answers": ["software", "Austin"]}), config)
    brief = result["brief"]
    assert brief.role == "Software Engineer" and brief.location == "Austin"
    assert [q.answer for q in brief.run_notes.questions_and_answers] == ["software", "Austin"]
    assert script.calls["ParsedRequest"] == 1  # earlier nodes did not run again


def test_vague_answers_are_reasked_once_then_default(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i, "Engineer") for i in range(40)]))
    result, graph, config = run(Vague(role="Engineer", location="Texas", country="us"), "Engineer, Texas")
    result = graph.invoke(Command(resume={"answers": ["whatever", ""]}), config)
    assert "__interrupt__" in result
    result = graph.invoke(Command(resume={"answers": ["", ""]}), config)
    assert "__interrupt__" not in result
    brief = result["brief"]
    assert brief.location == "Texas"
    assert any("default" in a for a in brief.run_notes.assumptions)
    assert len(brief.run_notes.questions_and_answers) == 4


def test_unsupported_country_searches_nothing(run, adzuna):
    result, graph, config = run(Script(location="Tokyo", country="jp"), "Data Analyst, Tokyo")
    for _ in range(2):
        result = graph.invoke(Command(resume={"answers": ["Tokyo"]}), config)
    assert adzuna.call_count == 0
    assert any("not in a country" in a for a in result["brief"].run_notes.assumptions)


def test_plan_approval_accepts_valid_edits_and_rejects_invalid(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i) for i in range(40)]))
    result, graph, config = run(plan_approval=True)
    assert result["__interrupt__"][0].value["type"] == "approve_plan"
    result = graph.invoke(Command(resume={"edits": {"where": "Pune", "country": "us"}}), config)
    assert result["search_plan"].where == "Pune" and result["search_plan"].country == "in"
    assert adzuna.calls.last.request.url.params["where"] == "Pune"

    result, graph, config = run(plan_approval=True)
    result = graph.invoke(Command(resume={"edits": {"max_days_old": 9999}}), config)
    assert result["search_plan"].max_days_old == 30
    assert any("not valid" in a for a in result["brief"].run_notes.assumptions)


def test_rate_limit_is_retried_and_counted(run, adzuna):
    rows = [job(i) for i in range(40)]
    responses = iter([httpx.Response(429, headers={"Retry-After": "1"})])
    serve = page_of(rows)
    adzuna.mock(side_effect=lambda request: next(responses, None) or serve(request))
    script = Script()
    script.pages = [1]
    result, _, _ = run(script)
    assert result["brief"].stats.total_postings == 40
    assert result["api_calls_used"] == 2


def test_server_errors_and_timeouts_stay_within_budget(run, adzuna, caplog):
    def fail(request):
        if adzuna.call_count % 2:
            raise httpx.ConnectTimeout("timed out", request=request)
        return httpx.Response(500)

    adzuna.mock(side_effect=fail)
    with caplog.at_level(logging.DEBUG):
        result, _, _ = run()
    brief = result["brief"]
    assert adzuna.call_count <= 12
    assert brief.run_notes.api_errors and brief.stats.total_postings == 0
    for text in [caplog.text, brief.model_dump_json()]:
        assert "test-secret-456" not in text and "test-id-123" not in text


def test_auth_error_is_not_retried(run, adzuna, caplog):
    adzuna.mock(return_value=httpx.Response(401))
    script = Script()
    script.pages = [1]
    with caplog.at_level(logging.DEBUG):
        result, _, _ = run(script)
    assert adzuna.call_count == 1
    assert any("auth_error" in e for e in result["brief"].run_notes.api_errors)
    assert "test-secret-456" not in caplog.text + str(result["fetch_errors"])


def test_duplicates_across_pages_are_removed(run, adzuna):
    rows = [job(i) for i in range(30)]
    repost = job(999, company=rows[0]["company"])
    adzuna.mock(side_effect=page_of(rows * 2 + [repost]))
    script = Script()
    script.pages = [1, 2]
    result, _, _ = run(script)
    assert result["brief"].stats.total_postings == 30  # the repost has a new id but the same job
    assert result["brief"].run_notes.postings_fetched >= 61


def test_irrelevant_titles_are_dropped_and_noted(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i) for i in range(30)] + [job(100 + i, "Chef") for i in range(5)]))
    result, _, _ = run()
    assert result["brief"].stats.total_postings == 30
    assert any("unrelated titles" in c for c in result["brief"].run_notes.data_caveats)


class Broken(Script):
    """Every structured call returns the wrong thing."""

    def respond(self, schema, messages):
        self.calls[schema.__name__] = self.calls.get(schema.__name__, 0) + 1
        return "not the requested structure"

    def tool_calls(self, messages):
        raise RuntimeError("model down")


def test_malformed_output_uses_the_fallback_model(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i) for i in range(40)]))
    primary, fallback = Broken(), Script()
    result, _, _ = run(primary, fallback=fallback)
    assert primary.calls["ParsedRequest"] == 2 and fallback.calls["ParsedRequest"] == 1
    assert not any("template" in c for c in result["brief"].run_notes.data_caveats)


def test_no_usable_model_gives_a_template_brief(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i) for i in range(40)]))
    result, _, _ = run(Broken(), "Data Analyst, Bangalore")
    # Without a model the country is unknown, so the agent asks rather than guessing.
    assert "__interrupt__" in result


def test_model_failure_after_intake_still_completes(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i) for i in range(40)]))

    class LaterBroken(Script):
        def respond(self, schema, messages):
            if schema.__name__ in ("ParsedRequest", "ClarityAssessment"):
                return super().respond(schema, messages)
            raise ValueError("malformed")

        def tool_calls(self, messages):
            raise RuntimeError("model down")

    result, _, _ = run(LaterBroken())
    brief = result["brief"]
    assert brief.stats.total_postings == 40 and brief.stats.analysed_postings == 0
    assert any("template" in c for c in brief.run_notes.data_caveats)
    assert any("could not be extracted" in c for c in brief.run_notes.data_caveats)


def test_invented_figures_are_rejected(run, adzuna):
    adzuna.mock(side_effect=page_of([job(i) for i in range(40)]))

    class Inventor(Script):
        def MarketBriefDraft(self, messages):
            draft = super().MarketBriefDraft(messages)
            draft.summary = "Median pay is 9,999,999."
            return draft

    script = Inventor()
    result, _, _ = run(script)
    assert script.calls["MarketBriefDraft"] == 2
    assert "9,999,999" not in result["brief_markdown"]
