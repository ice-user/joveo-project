"""plan_search (builds the search) and approve_plan (optional second pause)."""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from .. import prompts
from ..llm import LLMError
from ..safety.sanitize import clean_text, wrap_data
from ..schemas import SearchPlan, SearchPlanDraft
from ..state import ScoutState
from . import Deps

EDITABLE = {"title_variants", "where", "max_days_old"}


def _titles(values: list[str], limit: int) -> list[str]:
    seen: dict[str, str] = {}
    for value in values:
        title = clean_text(value, 100)
        if title:
            seen.setdefault(title.lower(), title)
    return list(seen.values())[:limit]


def make_plan_search(deps: Deps):
    def plan_search(state: ScoutState) -> dict:
        """Reads the clarified request. Writes search_plan.

        Why: the model suggests titles and place names; Python fixes the country, date range and
        target, and the result is a schema the user can inspect and edit.
        """
        role, location = state["role"], state.get("location", "")
        try:
            draft = deps.llm.structured(SearchPlanDraft, [
                SystemMessage(prompts.PLAN_SYSTEM),
                HumanMessage(wrap_data("request_data", {
                    "role": role, "location": location, "country_code": state.get("country", ""),
                    "seniority": state.get("seniority") or "",
                })),
            ])
        except LLMError:
            draft = SearchPlanDraft(title_variants=[role], broader_variants=[], where=location, region="")

        plan = SearchPlan(
            role=role,
            title_variants=_titles([role, *draft.title_variants], 4),
            broader_variants=_titles(draft.broader_variants, 4),
            where=clean_text(draft.where, 100),
            region=clean_text(draft.region, 100),
            country=state.get("country", ""),
            seniority=state.get("seniority") or "",
            max_days_old=30,
            target_postings=max(1, min(deps.settings.target_postings, 1000)),
        )
        return {"search_plan": plan}

    return plan_search


def approve_plan(state: ScoutState) -> dict:
    """Reads search_plan. Writes an edited search_plan if the user changes it.

    Why: lets the user correct titles, place or date range before API calls are spent. As in
    ask_user, nothing may run before interrupt().
    """
    plan = state["search_plan"]
    response = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
    edits = response.get("edits") if isinstance(response, dict) else None
    if not edits:
        return {}
    allowed = {k: v for k, v in edits.items() if k in EDITABLE} if isinstance(edits, dict) else {}
    try:
        if not allowed:
            raise ValueError("nothing editable")
        edited = SearchPlan.model_validate({**plan.model_dump(), **allowed})
    except (ValidationError, ValueError):
        return {"assumptions": ["Your plan edit was not valid, so the original search plan was used."]}
    edited.title_variants = _titles(edited.title_variants, 6) or plan.title_variants
    edited.where = clean_text(edited.where, 100)
    return {"search_plan": edited, "assumptions": ["The search plan was edited before fetching."]}
