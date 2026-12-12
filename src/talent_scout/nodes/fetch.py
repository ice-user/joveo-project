"""fetch_agent (model picks queries), collect_postings and broaden_search."""

import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from .. import prompts
from ..llm import LLMError
from ..safety.sanitize import wrap_data
from ..schemas import SearchPlan
from ..state import ScoutState, merge_postings
from ..tools.adzuna import calls_used, round_allowance, round_artifacts
from . import Deps

SENIORITY_WORDS = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "intern", "trainee", "associate"}
STOPWORDS = SENIORITY_WORDS | {"the", "of", "and", "or", "an", "in", "for", "to", "with", "level", "remote"}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9+#]+", text.lower())
    return {w for w in words if len(w) > 1 and w not in STOPWORDS}


def is_relevant(title: str, plan: SearchPlan) -> bool:
    """True if the title shares a meaningful word with the role or one of its variants.

    Words of 5+ letters also match by prefix, so "engineer" matches "engineering".
    """
    wanted = set()
    for name in [plan.role, *plan.title_variants, *plan.broader_variants]:
        wanted |= _tokens(name)
    if not wanted:
        return True
    for word in _tokens(title):
        for target in wanted:
            if word == target or (min(len(word), len(target)) >= 5 and (word.startswith(target) or target.startswith(word))):
                return True
    return False


def _gathered(state: ScoutState) -> int:
    postings = list(state.get("postings", []))
    plan = state["search_plan"]
    for artifact in round_artifacts(state):
        postings = merge_postings(postings, [p for p in artifact.get("postings", []) if is_relevant(p["title"], plan)])
    return len(postings)


def _default_call(state: ScoutState) -> AIMessage | None:
    """The next untried title variant, used when the model cannot choose a query itself."""
    plan = state["search_plan"]
    tried = {q.lower() for q in state.get("queried", [])}
    tried |= {a.get("query", "").lower() for a in round_artifacts(state)}
    for title in plan.title_variants:
        if title.lower() not in tried:
            args = {"what": title, "country": plan.country, "where": plan.where, "max_days_old": plan.max_days_old}
            return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": args, "id": f"default_{uuid.uuid4().hex}"}])
    return None


def make_fetch_agent(deps: Deps):
    def fetch_agent(state: ScoutState) -> dict:
        """Reads search_plan, fetch_messages and the budget. Appends the model's next tool calls.

        Why: the model chooses which title variants and pages to query. It only ever sees counts
        and sanitised titles, and Python enforces when to stop.
        """
        plan = state["search_plan"]
        messages = state.get("fetch_messages", [])
        allowance = round_allowance(state, deps.settings)
        turns = sum(isinstance(m, AIMessage) for m in messages)
        errors = {a.get("error") for a in round_artifacts(state)}
        if (not plan.country or allowance < 1 or turns >= deps.settings.max_api_calls
                or "auth_error" in errors or _gathered(state) >= plan.target_postings):
            return {}

        opening = []
        if not messages:
            opening = [
                SystemMessage(prompts.FETCH_SYSTEM.format(target=plan.target_postings, allowance=allowance)),
                HumanMessage(wrap_data("request_data", {
                    "plan": plan.model_dump(), "already_searched": state.get("queried", []),
                })),
            ]
        history = [*messages, *opening]
        try:
            reply = deps.llm.with_tools([deps.search_tool], history)
        except LLMError:
            reply = _default_call(state)
            if reply is None:
                return {"fetch_messages": opening}
        if not reply.tool_calls and not any(isinstance(m, ToolMessage) for m in messages):
            reply = _default_call(state) or reply  # never finish a round without searching
        return {"fetch_messages": [*opening, reply]}

    return fetch_agent


def make_collect_postings(deps: Deps):
    def collect_postings(state: ScoutState) -> dict:
        """Reads tool artifacts. Writes postings, counters and errors, then clears fetch_messages.

        Why: full postings go from the tool to state without passing through any model's context.
        """
        plan = state["search_plan"]
        before = list(state.get("postings", []))
        found, errors, queried = [], [], []
        received = dropped = 0
        for artifact in round_artifacts(state):
            queried.append(artifact.get("query", ""))
            received += artifact.get("received", 0)
            if artifact.get("error") not in ("", None, "budget_exhausted"):
                errors.append(f"{artifact['error']}: {artifact.get('message', '')} (query '{artifact.get('query', '')}')")
            for posting in artifact.get("postings", []):
                if is_relevant(posting["title"], plan):
                    found.append(posting)
                else:
                    dropped += 1
        new_unique = merge_postings(before, found)[len(before):]
        flagged = [p["id"] for p in new_unique if p["flagged"]]
        return {
            "postings": found,
            "raw_fetched": received,
            "dropped_irrelevant": dropped,
            "queried": queried,
            "fetch_errors": errors,
            "flagged_postings": flagged,
            "api_calls_used": calls_used(state),
            "fetch_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        }

    return collect_postings


def widen(plan: SearchPlan, step: int) -> tuple[SearchPlan, str]:
    """Deterministic widening, one step per attempt. Returns the new plan and what changed."""
    if step == 1:
        plain = " ".join(w for w in plan.role.split() if w.lower().strip(".") not in SENIORITY_WORDS)
        titles = list(dict.fromkeys([*plan.broader_variants, plain or plan.role, *plan.title_variants]))[:6]
        days = max(plan.max_days_old, 60)
        note = f"Too few postings: added titles {', '.join(titles)} and included postings up to {days} days old."
        return plan.model_copy(update={"title_variants": titles, "max_days_old": days}), note
    place = plan.region if plan.region and plan.region.lower() != plan.where.lower() else ""
    note = f"Still too few postings: widened the area from '{plan.where or 'whole country'}' to '{place or 'whole country'}'"
    if plan.seniority:
        note += f" and dropped the seniority filter ('{plan.seniority}')"
    return plan.model_copy(update={"where": place, "seniority": "", "max_days_old": max(plan.max_days_old, 60)}), note + "."


def broaden_search(state: ScoutState) -> dict:
    """Reads search_plan and broaden_attempts. Writes a wider plan and records the change.

    Why: small markets need a wider net, and the user must be told when the scope changed.
    """
    attempt = state.get("broaden_attempts", 0) + 1
    plan, note = widen(state["search_plan"], attempt)
    return {"search_plan": plan, "broaden_attempts": attempt, "assumptions": [note]}
