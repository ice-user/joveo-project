"""Checks model output against the postings and the computed statistics."""

import re

from ..schemas import MarketBriefDraft, MarketStats
from ..skills import SkillBook

_NUMBER = re.compile(
    r"(?<![A-Za-z0-9.])(\d[\d,]*(?:\.\d+)?)\s*(%|(?:k|m|thousand|million|lakhs?|lpa|crores?)\b)?", re.IGNORECASE
)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "lakh": 1e5, "lakhs": 1e5, "lpa": 1e5,
          "crore": 1e7, "crores": 1e7}
_RANGE = re.compile(r"(\d[\d,.]*)\s*(?:-|–|to)\s*(\d[\d,.]*)\s*(k|m|thousand|million|lakhs?|lpa|crores?)\b", re.IGNORECASE)
_SMALL_COUNT = 10  # "the top 5 skills" is wording, not a statistic
_RATINGS = ("favourable", "competitive", "hard to fill")


def verify_skills(skills: list[str], posting: dict, book: SkillBook) -> tuple[list[str], int]:
    """Keep only skills that literally appear (or whose alias appears) in this posting.

    This removes hallucinated skills, and skills a model was talked into listing.
    Returns (canonical skills without repeats, number dropped).
    """
    text = f"{posting.get('title', '')} {posting.get('description', '')}"
    kept: dict[str, str] = {}
    dropped = 0
    for skill in skills:
        canonical = book.canonical(skill)
        if canonical and book.appears_in(canonical, skill, text):
            kept.setdefault(canonical.lower(), canonical)
        else:
            dropped += 1
    return list(kept.values()), dropped


def allowed_numbers(
    stats: MarketStats,
    broaden_attempts: int,
    max_broaden: int,
    extra_numbers: tuple[int | float, ...] = (),
) -> set[float]:
    """Every figure the prose may legitimately quote."""
    pay = stats.pay
    values: list[float] = [
        stats.total_postings, stats.analysed_postings, stats.posted_last_14_days, stats.employer_not_disclosed,
        pay.n, pay.disclosed, pay.predicted_excluded, pay.ambiguous_excluded, broaden_attempts, max_broaden,
        len(stats.top_employers), len(stats.skills),
        # fixed labels used in recency buckets, percentiles and date ranges
        3, 6, 7, 8, 10, 14, 25, 30, 31, 50, 60, 61, 75,
        *extra_numbers,
    ]
    values += list(stats.recency.values())
    values += [e.count for e in stats.top_employers]
    values += [s.count for s in stats.skills]
    shares = [stats.share_last_14_days, stats.top3_employer_share, pay.disclosure_share]
    shares += [s.share for s in stats.skills]
    values += [share * 100 for share in shares]
    values += [v for v in (pay.median, pay.p25, pay.p75) if v is not None]
    return {float(v) for v in values}


def unsupported_numbers(text: str, allowed: set[float], names: list[str]) -> list[str]:
    """Return the figures in the text that match no computed value (allowing for rounding)."""
    for name in sorted((n for n in names if n), key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9+#]){re.escape(name)}(?![A-Za-z0-9+#])"
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    # "12-18 lakh" means both ends are in lakh.
    text = _RANGE.sub(r"\1 \3 to \2 \3", text)
    bad = []
    for match in _NUMBER.finditer(text):
        raw, suffix = match.group(1).rstrip(","), (match.group(2) or "").lower()
        value = float(raw.replace(",", ""))
        if not suffix and value <= _SMALL_COUNT and value.is_integer():
            continue
        scale = _SCALE.get(suffix, 1)
        value *= scale
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        # Half a unit of the last digit written; large salary figures may also be rounded by 0.5%.
        tolerance = 0.5 * scale * 10 ** -decimals
        if value >= 1000:
            tolerance = max(tolerance, value * 0.005)
        if not any(abs(value - a) <= tolerance + 1e-9 for a in allowed):
            bad.append(match.group(0).strip())
    return bad


def draft_errors(
    draft: MarketBriefDraft,
    stats: MarketStats,
    *,
    rating: str,
    role: str,
    location: str,
    max_broaden: int,
    max_days_old: int | None = None,
    year: int | None = None,
) -> list[str]:
    """Problems that make a model's prose unacceptable. An empty list means it can be used."""
    errors = []
    extra = tuple(v for v in (max_days_old, year) if v is not None)
    allowed = allowed_numbers(stats, stats.broaden_attempts, max_broaden, extra_numbers=extra)
    names = [role, location] + [e.name for e in stats.top_employers] + [s.skill for s in stats.skills]
    prose = [draft.summary, draft.job_title, draft.outlook_reason] + [i.statement for i in draft.insights]

    for text in prose:
        bad = unsupported_numbers(text, allowed, names)
        if bad:
            errors.append(f"These figures are not in the statistics: {', '.join(bad)}")
    if not draft.summary.strip():
        errors.append("summary is empty")
    if not draft.insights:
        errors.append("there are no insights")
    if not draft.job_title.strip() or len(draft.job_title) > 100:
        errors.append("job_title must be 1-100 characters")

    reason = draft.outlook_reason.strip()
    if not reason or "\n" in reason or len(reason) > 250:
        errors.append("outlook_reason must be a single line under 250 characters")
    others = [r for r in _RATINGS if r != rating.lower()]
    if any(r in reason.lower() for r in others):
        errors.append(f"outlook_reason must explain the rating '{rating}', not another one")

    known_skills = {s.skill.lower() for s in stats.skills}
    for insight in draft.insights:
        if insight.skill and insight.skill.lower() not in known_skills:
            errors.append(f"'{insight.skill}' is not one of the computed skills")
    return errors


def brief_errors(brief, stats: MarketStats, posting_ids: set[str]) -> list[str]:
    """Final traceability check on the assembled brief."""
    errors = []
    counts = {stats.total_postings, stats.analysed_postings, stats.pay.n} | {s.count for s in stats.skills}
    top = {s.skill for s in stats.skills}
    for insight in brief.insights:
        if insight.posting_count not in counts:
            errors.append(f"posting_count {insight.posting_count} does not match the statistics")
        errors += [f"unknown evidence id {i}" for i in insight.evidence_ids if i not in posting_ids]
    errors += [f"lead skill {s} is not a computed skill" for s in brief.recommendations.lead_skills if s not in top]
    return errors
