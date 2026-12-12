"""The graph state and its reducers.

A reducer says how a node's output is combined with what is already there. Fields without one are
overwritten; fields with one accumulate, which matters for parallel workers and repeated loops.
"""

import operator
import re
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .schemas import BatchResult, MarketBrief, MarketStats, SearchPlan


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def posting_key(posting: dict) -> tuple[str, str, str] | None:
    """Same title, company and location means the same job reposted. Unknown company: no key."""
    company = _norm(posting.get("company", ""))
    if not company:
        return None
    return (_norm(posting.get("title", "")), company, _norm(posting.get("location", "")))


def merge_postings(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Reducer: append new postings, skipping repeats by Adzuna id, then by (title, company, location)."""
    merged = list(existing or [])
    ids = {p["id"] for p in merged}
    keys = {posting_key(p) for p in merged} - {None}
    for posting in new or []:
        key = posting_key(posting)
        if posting["id"] in ids or key in keys:
            continue
        merged.append(posting)
        ids.add(posting["id"])
        if key:
            keys.add(key)
    return merged


class ScoutState(TypedDict, total=False):
    # --- request ---
    raw_request: str                      # what the user typed, verbatim
    role: str                             # normalised role, e.g. "Data Analyst"
    location: str                         # e.g. "Bangalore"
    country: str                          # Adzuna country code from the allowlist, or "" if not covered
    seniority: str | None                 # e.g. "senior"
    work_mode: Literal["remote", "onsite", "hybrid", "any"]
    currency: str                         # derived from country
    # --- clarification (human in the loop) ---
    is_clear: bool                        # set by assess_request; the router reads it
    pending_questions: list[str]          # 1-3 questions waiting to be asked
    clarifications: Annotated[list[dict], operator.add]   # [{question, answer, round}]
    clarify_rounds: int                   # capped at 2
    assumptions: Annotated[list[str], operator.add]       # anything we decided for the user
    # --- search ---
    search_plan: SearchPlan               # title variants, place, date range, target count
    broaden_attempts: int                 # 0..max_broaden_retries
    api_calls_used: int                   # hard budget against rate limits
    fetch_messages: Annotated[list[AnyMessage], add_messages]  # tool-calling loop only
    postings: Annotated[list[dict], merge_postings]        # deduped, normalised, relevant
    raw_fetched: Annotated[int, operator.add]             # rows received before dedupe and filtering
    dropped_irrelevant: Annotated[int, operator.add]      # rows removed by the title filter
    queried: Annotated[list[str], operator.add]           # search terms already tried
    fetch_errors: Annotated[list[str], operator.add]      # API problems, keys redacted
    flagged_postings: Annotated[list[str], operator.add]  # ids kept out of the LLM by injection heuristics
    # --- analysis ---
    batch_results: Annotated[list[BatchResult], operator.add]  # written by parallel Send workers
    stats: MarketStats                    # deterministic numbers (Python, not the LLM)
    # --- output ---
    brief: MarketBrief
    brief_markdown: str
