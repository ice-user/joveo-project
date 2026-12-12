"""Parallel skill extraction: fan_out, one analyse_batch per chunk of postings."""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from .. import prompts
from ..llm import LLMError
from ..safety.sanitize import wrap_data
from ..safety.verify import verify_skills
from ..schemas import BatchResult, BatchSkills, PostingSkills
from ..skills import default_skill_book
from ..state import ScoutState
from . import Deps

BATCH_SIZE = 40


def analysable(postings: list[dict]) -> list[dict]:
    """Flagged postings still count towards demand, but their text never reaches a model."""
    return [p for p in postings if not p.get("flagged")]


def fan_out(state: ScoutState) -> dict:
    """Writes nothing. It is the junction the conditional edge dispatches from."""
    return {}


def dispatch_batches(state: ScoutState) -> list[Send] | str:
    """One Send per batch, carrying only id, title and description. Workers run in parallel."""
    rows = [
        {"id": p["id"], "title": p["title"], "description": p["description"]}
        for p in analysable(state.get("postings", []))
    ]
    if not rows:
        return "compute_stats"
    return [
        Send("analyse_batch", {"batch_id": i // BATCH_SIZE, "postings": rows[i:i + BATCH_SIZE]})
        for i in range(0, len(rows), BATCH_SIZE)
    ]


def make_analyse_batch(deps: Deps):
    def analyse_batch(payload: dict) -> dict:
        """Reads its Send payload (not the shared state). Appends one BatchResult.

        Why: batching keeps each prompt small. The model has no tools, and every skill it returns
        is checked against that posting's own text.
        """
        batch_id, rows = payload["batch_id"], payload["postings"]
        try:
            reply = deps.llm.structured(BatchSkills, [
                SystemMessage(prompts.ANALYSE_SYSTEM),
                HumanMessage(f"{wrap_data('postings_data', rows)}\n\n{prompts.ANALYSE_REMINDER}"),
            ])
        except LLMError:
            return {"batch_results": [BatchResult(batch_id=batch_id, posting_count=len(rows), failed=True)]}

        book = default_skill_book()
        by_id = {row["id"]: row for row in rows}
        found: dict[str, list[str]] = {}
        dropped = 0
        for item in reply.items:
            posting = by_id.get(item.posting_id)
            if posting is None:
                dropped += len(item.skills)
                continue
            kept, removed = verify_skills(item.skills, posting, book)
            dropped += removed
            found[item.posting_id] = list(dict.fromkeys([*found.get(item.posting_id, []), *kept]))
        items = [PostingSkills(posting_id=i, skills=s) for i, s in found.items()]
        return {"batch_results": [
            BatchResult(batch_id=batch_id, items=items, posting_count=len(rows), dropped_skills=dropped)
        ]}

    return analyse_batch
