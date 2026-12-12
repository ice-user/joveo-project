"""write_brief (model writes prose, Python writes numbers) and render_markdown."""

from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from .. import prompts
from ..llm import LLMError
from ..safety.sanitize import clean_text, escape_markdown, wrap_data
from ..safety.verify import brief_errors, draft_errors
from ..schemas import (
    QA, HiringOutlook, Insight, InsightDraft, MarketBrief, MarketBriefDraft, MarketStats,
    Recommendations, RunNotes, SalaryBand,
)
from ..state import ScoutState
from . import Deps

_RANK = {"Low": 0, "Medium": 1, "High": 2}
HIGH_N, MEDIUM_N = 30, 10
MAX_PAY_SPREAD = 0.5
MIN_SKILL_SHARE = 0.25
FRESH_SHARE = 0.4
CONCENTRATED_SHARE = 0.5


def rule_confidence(dimension: str, n: int, *, consistent: bool = True) -> str:
    """High = n >= 30 and consistent; Medium = n 10-29 or mixed; Low = n < 10."""
    if n < MEDIUM_N:
        return "Low"
    return "High" if n >= HIGH_N and consistent else "Medium"


def rate_outlook(stats: MarketStats, min_postings: int) -> str:
    """The hiring outlook rubric, decided in code so posting text cannot change it.

    Hard to fill: fewer than min_postings even after widening (a thin market).
    Competitive: at least 40% posted in the last 14 days and the top 3 employers hold under half.
    Favourable: otherwise.
    """
    if stats.total_postings < min_postings:
        return "Hard to fill"
    if stats.share_last_14_days >= FRESH_SHARE and stats.top3_employer_share < CONCENTRATED_SHARE:
        return "Competitive"
    return "Favourable"


def to_insight(draft: InsightDraft, stats: MarketStats) -> Insight:
    """Attach the count and evidence from the statistics, and cap the model's confidence by the rule."""
    consistent = True
    if draft.dimension == "demand":
        n, evidence = stats.total_postings, stats.demand_evidence_ids
    elif draft.dimension == "compensation":
        n, evidence = stats.pay.n, stats.pay.evidence_ids
        consistent = stats.pay.iqr_ratio is not None and stats.pay.iqr_ratio <= MAX_PAY_SPREAD
    else:
        by_name = {s.skill.lower(): s for s in stats.skills}
        skill = by_name.get(draft.skill.lower()) if draft.skill else None
        first = skill or (stats.skills[0] if stats.skills else None)
        n = skill.count if skill else stats.analysed_postings
        evidence = first.evidence_ids if first else []
        consistent = bool(first) and first.share >= MIN_SKILL_SHARE

    ceiling = rule_confidence(draft.dimension, n, consistent=consistent)
    if draft.dimension == "compensation" and not stats.pay.sufficient:
        ceiling = "Low"
    if draft.dimension == "skills" and not stats.skills:
        ceiling = "Low"
    confidence = min(draft.confidence, ceiling, key=_RANK.__getitem__)
    return Insight(
        statement=clean_text(draft.statement, 500), dimension=draft.dimension, confidence=confidence,
        posting_count=n, evidence_ids=list(evidence),
    )


def template_draft(role: str, location: str, stats: MarketStats, rating: str) -> MarketBriefDraft:
    """A brief written from the statistics alone, used when there is no data or no usable model."""
    total, pay = stats.total_postings, stats.pay
    if total == 0:
        summary = (f"No relevant postings were found for {role} in {location or 'the requested location'}. "
                   "Nothing here should be relied on for a hiring decision.")
        reason = "There is not enough data to judge this market, so treat the rating as unreliable."
    else:
        summary = (f"Found {total} relevant postings for {role} in {location}. "
                   f"{stats.posted_last_14_days} were posted in the last 14 days.")
        reason = f"Based on {total} postings, {stats.posted_last_14_days} of them from the last 14 days."

    pay_text = (
        f"Median disclosed pay is {pay.currency} {pay.median:,.0f} a year, middle 50% "
        f"{pay.p25:,.0f} to {pay.p75:,.0f}, from {pay.n} postings."
        if pay.sufficient else f"Insufficient pay data: only {pay.n} postings had usable salaries."
    )
    skill_text = (
        "Most requested skills: " + ", ".join(f"{s.skill} ({s.count})" for s in stats.skills[:5]) + "."
        if stats.skills else "No skills could be extracted from the postings."
    )
    insights = [
        InsightDraft(statement=f"{total} relevant postings were found.", dimension="demand",
                     confidence="High", skill=""),
        InsightDraft(statement=pay_text, dimension="compensation", confidence="High", skill=""),
        InsightDraft(statement=skill_text, dimension="skills", confidence="High", skill=""),
    ]
    return MarketBriefDraft(summary=summary, job_title=role, insights=insights, outlook_reason=reason)


def draft_prose(
    deps: Deps,
    role: str,
    location: str,
    stats: MarketStats,
    rating: str,
    *,
    max_days_old: int | None = None,
) -> tuple[MarketBriefDraft, bool]:
    """Ask the model for prose, retry once with the errors, else use the template.

    Returns (draft, used_template). The prompt holds statistics only, never raw postings.
    """
    figures = stats.model_dump(exclude={"demand_evidence_ids": True, "pay": {"evidence_ids"},
                                        "skills": {"__all__": {"evidence_ids"}}})
    payload = {"role": role, "location": location, "hiring_outlook_rating": rating,
               "max_broaden_attempts": deps.settings.max_broaden_retries, "statistics": figures}
    messages = [
        SystemMessage(prompts.BRIEF_SYSTEM),
        HumanMessage(f"{wrap_data('stats_data', payload)}\n\n{prompts.BRIEF_REMINDER}"),
    ]
    for _ in range(2):
        try:
            draft = deps.llm.structured(MarketBriefDraft, messages)
        except LLMError:
            break
        errors = draft_errors(draft, stats, rating=rating, role=role, location=location,
                              max_broaden=deps.settings.max_broaden_retries,
                              max_days_old=max_days_old, year=deps.now().year)
        if not errors:
            return draft, False
        messages = [*messages, HumanMessage(prompts.RETRY_NOTE.format(errors="\n".join(errors)))]
    return template_draft(role, location, stats, rating), True


def _caveats(state: ScoutState, stats: MarketStats, used_template: bool) -> list[str]:
    results = state.get("batch_results", [])
    failed = sum(r.posting_count for r in results if r.failed)
    dropped_skills = sum(r.dropped_skills for r in results)
    caveats = [
        "Adzuna descriptions are truncated snippets, so skill counts are a lower bound.",
        "Pay is annualised from employer-disclosed salaries only; no currency conversion.",
    ]
    if stats.pay.predicted_excluded:
        caveats.append(f"{stats.pay.predicted_excluded} salaries estimated by Adzuna were excluded.")
    if stats.pay.ambiguous_excluded:
        caveats.append(f"{stats.pay.ambiguous_excluded} salaries with an unclear pay period were excluded.")
    if state.get("dropped_irrelevant"):
        caveats.append(f"{state['dropped_irrelevant']} results with unrelated titles were dropped.")
    if dropped_skills:
        caveats.append(f"{dropped_skills} extracted skills were not in the posting text and were dropped.")
    if failed:
        caveats.append(f"Skills could not be extracted from {failed} postings.")
    if state.get("flagged_postings"):
        caveats.append("Postings flagged as possible prompt injection count towards demand but were not "
                       "analysed, and their employer names are withheld.")
    if state.get("work_mode", "any") != "any":
        caveats.append(f"Work mode '{state['work_mode']}' is not filtered: Adzuna has no such filter.")
    if stats.total_postings < MEDIUM_N:
        caveats.append("Very few postings were found. Treat every conclusion as indicative only.")
    if used_template:
        caveats.append("The written text was generated from a fixed template, not by the model.")
    return caveats


def assemble(deps: Deps, state: ScoutState, draft: MarketBriefDraft, rating: str, used_template: bool) -> MarketBrief:
    stats = state["stats"]
    band = None
    if stats.pay.sufficient:
        band = SalaryBand(minimum=stats.pay.p25, maximum=stats.pay.p75, currency=stats.pay.currency)
    return MarketBrief(
        role=state.get("role", ""),
        location=state.get("location", ""),
        generated_at=deps.now(),
        summary=clean_text(draft.summary, 1000),
        insights=[to_insight(i, stats) for i in draft.insights],
        recommendations=Recommendations(
            job_title=clean_text(draft.job_title, 100),
            salary_band=band,
            lead_skills=[s.skill for s in stats.skills[:6]],
        ),
        hiring_outlook=HiringOutlook(rating=rating, reason=clean_text(draft.outlook_reason, 250)),
        run_notes=RunNotes(
            questions_and_answers=[QA(question=c["question"], answer=c["answer"])
                                   for c in state.get("clarifications", [])],
            postings_fetched=state.get("raw_fetched", 0),
            postings_analysed=stats.analysed_postings,
            broaden_attempts=state.get("broaden_attempts", 0),
            api_errors=state.get("fetch_errors", []),
            flagged_postings=len(set(state.get("flagged_postings", []))),
            assumptions=list(dict.fromkeys(state.get("assumptions", []))),
            data_caveats=_caveats(state, stats, used_template),
        ),
        stats=stats,
    )


def make_write_brief(deps: Deps):
    def write_brief(state: ScoutState) -> dict:
        """Reads stats and run history. Writes brief.

        Why: the model writes sentences; counts, pay band, skills, confidence and rating are code.
        A draft that quotes unknown figures is retried once, then replaced by the template.
        """
        role, location, stats = state.get("role", ""), state.get("location", ""), state["stats"]
        rating = rate_outlook(stats, deps.settings.min_postings)
        if stats.total_postings == 0:
            draft, used_template = template_draft(role, location, stats, rating), True
        else:
            plan = state.get("search_plan")
            days = plan.max_days_old if plan else None
            draft, used_template = draft_prose(deps, role, location, stats, rating, max_days_old=days)
        brief = assemble(deps, state, draft, rating, used_template)
        if brief_errors(brief, stats, {p["id"] for p in state.get("postings", [])}):
            brief = assemble(deps, state, template_draft(role, location, stats, rating), rating, True)
        return {"brief": brief}

    return write_brief


def _money(value: float) -> str:
    return f"{value:,.0f}"


def markdown_for(brief: MarketBrief) -> str:
    """Fixed template. Every dynamic string is escaped; no links are ever produced."""
    esc = escape_markdown
    stats, pay, notes, recs = brief.stats, brief.stats.pay, brief.run_notes, brief.recommendations
    band = (f"{recs.salary_band.currency} {_money(recs.salary_band.minimum)} to "
            f"{_money(recs.salary_band.maximum)} a year" if recs.salary_band else "Insufficient data")

    heading = f"{esc(brief.role)}, {esc(brief.location)}" if brief.location else esc(brief.role)
    lines = [
        f"# Talent market brief: {heading}",
        "",
        f"Generated {brief.generated_at:%Y-%m-%d %H:%M} UTC",
        "",
        esc(brief.summary),
        "",
        f"## Hiring outlook: {brief.hiring_outlook.rating}",
        "",
        esc(brief.hiring_outlook.reason),
        "",
        "## Recommendations",
        "",
        f"- **Job title:** {esc(recs.job_title)}",
        f"- **Salary band (middle 50%):** {band}",
        f"- **Lead with these skills:** {', '.join(esc(s) for s in recs.lead_skills) or 'Insufficient data'}",
        "",
        "## Insights",
        "",
    ]
    for insight in brief.insights:
        lines.append(f"- **{insight.dimension.title()}** ({insight.confidence} confidence, "
                     f"{insight.posting_count} postings): {esc(insight.statement)}")

    lines += ["", "## Demand", "", f"{stats.total_postings} relevant postings.", "",
              "| Posted | Count |", "|---|---|"]
    lines += [f"| {label} | {count} |" for label, count in stats.recency.items()]
    lines += ["", "| Employer | Postings |", "|---|---|"]
    lines += [f"| {esc(e.name)} | {e.count} |" for e in stats.top_employers]
    lines += [f"| Not disclosed | {stats.employer_not_disclosed} |"]

    lines += ["", "## Pay", ""]
    if pay.sufficient:
        lines += [f"- Median: {pay.currency} {_money(pay.median)} a year",
                  f"- Middle 50%: {pay.currency} {_money(pay.p25)} to {_money(pay.p75)}",
                  f"- Salary points used: {pay.n}"]
    else:
        lines += [f"Insufficient data: {pay.n} usable salaries."]
    lines += [f"- Postings disclosing pay: {pay.disclosure_share:.0%}"]

    lines += ["", "## Skills", ""]
    if stats.skills:
        lines += ["| Skill | Postings | Share |", "|---|---|---|"]
        lines += [f"| {esc(s.skill)} | {s.count} | {s.share:.0%} |" for s in stats.skills]
    else:
        lines += ["Insufficient data."]

    lines += ["", "## Run notes", "",
              f"- Postings fetched: {notes.postings_fetched}",
              f"- Postings analysed for skills: {notes.postings_analysed}",
              f"- Search widened: {notes.broaden_attempts} time(s)",
              f"- Flagged postings: {notes.flagged_postings}"]
    for title, items in (("Questions asked", [f"{q.question} -> {q.answer or '(no answer)'}"
                                              for q in notes.questions_and_answers]),
                         ("Assumptions", notes.assumptions),
                         ("API errors", notes.api_errors),
                         ("Data caveats", notes.data_caveats)):
        if items:
            lines += ["", f"### {title}", ""] + [f"- {esc(item)}" for item in items]
    return "\n".join(lines) + "\n"


def render_markdown(state: ScoutState) -> dict:
    """Reads brief. Writes brief_markdown. Deterministic: no model writes the document."""
    return {"brief_markdown": markdown_for(state["brief"])}


def save_outputs(brief: MarketBrief, markdown: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(markdown, encoding="utf-8")
