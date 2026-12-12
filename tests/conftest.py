"""Shared fixtures. No test touches the network: httpx is mocked with respx and the model is fake."""

import json
import re
import uuid
from datetime import datetime, timezone

import httpx
import pytest
import respx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import ConfigDict

from talent_scout.config import Settings
from talent_scout.graph import build_graph, run_config
from talent_scout.llm import LLMClient
from talent_scout.nodes import Deps
from talent_scout.schemas import (
    BatchSkills, ClarityAssessment, InsightDraft, MarketBriefDraft, ParsedRequest, PostingSkills, SearchPlanDraft,
)
from talent_scout.tools.adzuna import AdzunaClient, make_search_tool

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)
SEARCH_URL = re.compile(r"https://api\.adzuna\.com/v1/api/jobs/.*")
KNOWN = ["SQL", "Python", "Excel", "Power BI", "Tableau", "COBOL", "Fortran"]


def data_in(messages, tag):
    """The JSON a prompt wrapped in <tag>."""
    for message in messages:
        found = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", str(message.content), re.DOTALL)
        if found:
            return json.loads(found.group(1))
    raise AssertionError(f"no {tag} in prompt")


class Script:
    """Default behaviour of the fake model. Tests replace single methods or set attributes."""

    def __init__(self, role="Data Analyst", location="Bangalore", country="in"):
        self.role, self.location, self.country = role, location, country
        self.calls: dict[str, int] = {}
        self.prompts: list[tuple[str, str]] = []
        self.pages = [1, 2]

    def respond(self, schema, messages):
        self.calls[schema.__name__] = self.calls.get(schema.__name__, 0) + 1
        self.prompts.append((schema.__name__, "\n".join(str(m.content) for m in messages)))
        return getattr(self, schema.__name__)(messages)

    def ParsedRequest(self, messages):
        return ParsedRequest(role=self.role, location=self.location, country_code=self.country, seniority="",
                             work_mode="any", currency="", preferred_currency="", preferred_country="")

    def ClarityAssessment(self, messages):
        return ClarityAssessment(is_clear=True, questions=[], reasons=[], role=self.role, location=self.location,
                                 country_code=self.country, seniority="", work_mode="any")

    def SearchPlanDraft(self, messages):
        return SearchPlanDraft(title_variants=[self.role], broader_variants=[f"{self.role} Specialist"],
                               where=self.location, region="")

    def BatchSkills(self, messages):
        rows = data_in(messages, "postings_data")
        return BatchSkills(items=[
            PostingSkills(posting_id=r["id"], skills=[s for s in KNOWN if s.lower() in r["description"].lower()])
            for r in rows
        ])

    def MarketBriefDraft(self, messages):
        stats = data_in(messages, "stats_data")["statistics"]
        return MarketBriefDraft(
            summary=f"There are {stats['total_postings']} relevant postings.",
            job_title=self.role,
            insights=[
                InsightDraft(statement="Demand is visible.", dimension="demand", confidence="High", skill=""),
                InsightDraft(statement="Pay is reported.", dimension="compensation", confidence="High", skill=""),
                InsightDraft(statement="Skills are clear.", dimension="skills", confidence="High", skill=""),
            ],
            outlook_reason="This follows from the posting volume and freshness.",
        )

    def tool_calls(self, messages):
        """One search per page on the first turn, then stop."""
        if any(m.type == "tool" for m in messages):
            return []
        plan = data_in(messages, "request_data")["plan"]
        return [
            {"name": "search_jobs", "id": uuid.uuid4().hex,
             "args": {"what": plan["title_variants"][0], "country": plan["country"], "page": page}}
            for page in self.pages
        ]


class FakeChatModel(BaseChatModel):
    """A LangChain chat model driven by a Script."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    script: object

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = AIMessage(content="", tool_calls=self.script.tool_calls(messages))
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda messages: self.script.respond(schema, messages))


def job(i, title="Data Analyst", **extra):
    row = {
        "id": str(i),
        "title": title,
        "company": {"display_name": f"Company {i}"},
        "location": {"display_name": "Bangalore", "area": ["India", "Karnataka"]},
        "created": "2026-12-01T10:00:00Z",
        "description": "We need SQL and Excel.",
    }
    row.update(extra)
    return row


def page_of(jobs, per_page=50):
    """A respx side effect that serves jobs page by page."""

    def handler(request):
        page = int(request.url.path.rsplit("/", 1)[1])
        chunk = jobs[(page - 1) * per_page: page * per_page]
        return httpx.Response(200, json={"count": len(jobs), "results": chunk})

    return handler


@pytest.fixture
def settings():
    return Settings(adzuna_app_id="test-id-123", adzuna_app_key="test-secret-456", llm_api_key="test")


@pytest.fixture
def adzuna():
    with respx.mock(assert_all_called=False) as router:
        yield router.get(url=SEARCH_URL)


def fake_graph(settings, script=None, fallback=None, plan_approval=False):
    """The real graph with a fake model and a no-wait Adzuna client (mock HTTP with the adzuna fixture)."""
    client = AdzunaClient(settings.adzuna_app_id, settings.adzuna_app_key, sleep=lambda _: None)
    llm = LLMClient(FakeChatModel(script=script or Script()), FakeChatModel(script=fallback) if fallback else None)
    deps = Deps(settings=settings, llm=llm, search_tool=make_search_tool(client, settings), now=lambda: NOW)
    return build_graph(deps, plan_approval=plan_approval)


@pytest.fixture
def run(settings):
    """Run the graph with a fake model. Returns (result, graph, config)."""

    def _run(script=None, request="Data Analyst, Bangalore", custom_settings=None, plan_approval=False,
             fallback=None):
        graph = fake_graph(custom_settings or settings, script, fallback, plan_approval)
        config = run_config(uuid.uuid4().hex)
        return graph.invoke({"raw_request": request}, config), graph, config

    return _run
