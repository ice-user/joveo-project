"""Deterministic demand, pay and skill statistics. No model is involved here."""

import statistics
from collections import Counter
from datetime import date, datetime

from ..schemas import BatchResult, EmployerCount, MarketStats, PayStats, SkillCount
from ..state import ScoutState
from . import Deps

HOURS_PER_YEAR = 2080
MONTHS_PER_YEAR = 12
MIN_SALARY_POINTS = 5
TOP_EMPLOYERS = 10
TOP_SKILLS = 15
EVIDENCE_SAMPLE = 5

# currency: (hourly below, monthly from, monthly below, annual from, annual up to)
# Anything falling between the bands (typically a day rate or a typo) is ambiguous and excluded.
PERIOD_THRESHOLDS = {
    "USD": (200, 1_000, 20_000, 20_000, 2_000_000),
    "CAD": (200, 1_000, 20_000, 20_000, 2_000_000),
    "AUD": (200, 1_000, 20_000, 20_000, 2_000_000),
    "NZD": (200, 1_000, 20_000, 20_000, 2_000_000),
    "SGD": (200, 1_000, 20_000, 20_000, 2_000_000),
    "CHF": (200, 1_000, 20_000, 20_000, 2_000_000),
    "GBP": (150, 1_000, 10_000, 10_000, 1_500_000),
    "EUR": (150, 1_000, 10_000, 10_000, 1_500_000),
    "INR": (2_000, 10_000, 100_000, 200_000, 100_000_000),
    "ZAR": (500, 5_000, 80_000, 100_000, 20_000_000),
    "PLN": (300, 3_000, 40_000, 40_000, 5_000_000),
    "BRL": (300, 1_400, 40_000, 40_000, 5_000_000),
    "MXN": (500, 5_000, 150_000, 150_000, 30_000_000),
}


def _period(value: float, currency: str) -> str | None:
    hourly, month_from, month_below, annual_from, annual_max = PERIOD_THRESHOLDS[currency]
    if value < hourly:
        return "hourly"
    if month_from <= value < month_below:
        return "monthly"
    if annual_from <= value <= annual_max:
        return "annual"
    return None


def annual_salary(low: float | None, high: float | None, currency: str) -> float | None:
    """Annualised midpoint of a posting's salary, or None if its period cannot be told."""
    values = [v for v in (low, high) if v]
    if not values or currency not in PERIOD_THRESHOLDS:
        return None
    periods = {_period(v, currency) for v in values}
    if len(periods) != 1 or None in periods:
        return None
    factor = {"hourly": HOURS_PER_YEAR, "monthly": MONTHS_PER_YEAR, "annual": 1}[periods.pop()]
    return sum(values) / len(values) * factor


def pay_stats(postings: list[dict], currency: str) -> PayStats:
    """Median and middle 50% of employer-disclosed pay. Adzuna's predicted salaries are excluded."""
    points: list[tuple[float, str]] = []
    disclosed = predicted = ambiguous = 0
    for posting in postings:
        low, high = posting.get("salary_min"), posting.get("salary_max")
        if not (low or high):
            continue
        if posting.get("salary_is_predicted") == "1":
            predicted += 1
            continue
        disclosed += 1
        value = annual_salary(low, high, currency)
        if value is None:
            ambiguous += 1
        else:
            points.append((value, posting["id"]))

    result = PayStats(
        currency=currency,
        n=len(points),
        disclosed=disclosed,
        disclosure_share=round(disclosed / len(postings), 3) if postings else 0.0,
        predicted_excluded=predicted,
        ambiguous_excluded=ambiguous,
        evidence_ids=[i for _, i in points[:EVIDENCE_SAMPLE]],
    )
    if len(points) >= MIN_SALARY_POINTS:
        p25, median, p75 = statistics.quantiles([v for v, _ in points], n=4, method="inclusive")
        result.p25, result.median, result.p75 = round(p25), round(median), round(p75)
        result.iqr_ratio = round((p75 - p25) / median, 3)
        result.sufficient = True
    return result


def recency(postings: list[dict], today: date) -> tuple[dict[str, int], int]:
    """Posting counts by age, and how many are at most 14 days old."""
    buckets = {"0-7 days": 0, "8-30 days": 0, "31-60 days": 0, "over 60 days": 0, "unknown": 0}
    last_14 = 0
    for posting in postings:
        try:
            age = (today - datetime.strptime(posting.get("created", ""), "%Y-%m-%d").date()).days
        except ValueError:
            buckets["unknown"] += 1
            continue
        age = max(age, 0)
        last_14 += age <= 14
        label = "0-7 days" if age <= 7 else "8-30 days" if age <= 30 else "31-60 days" if age <= 60 else "over 60 days"
        buckets[label] += 1
    return buckets, last_14


def skill_counts(results: list[BatchResult]) -> tuple[list[SkillCount], int]:
    """Count each skill once per posting. Returns the top skills and the postings analysed."""
    holders: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    analysed = 0
    for result in results:
        if result.failed:
            continue
        analysed += result.posting_count
        for item in result.items:
            for skill in item.skills:
                key = skill.lower()
                names.setdefault(key, skill)
                holders.setdefault(key, set()).add(item.posting_id)
    ranked = sorted(holders.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:TOP_SKILLS]
    skills = [
        SkillCount(
            skill=names[key], count=len(ids), share=round(len(ids) / analysed, 3) if analysed else 0.0,
            evidence_ids=sorted(ids)[:EVIDENCE_SAMPLE],
        )
        for key, ids in ranked
    ]
    return skills, analysed


def compute(postings: list[dict], results: list[BatchResult], currency: str, today: date,
            broaden_attempts: int = 0) -> MarketStats:
    total = len(postings)
    buckets, last_14 = recency(postings, today)

    employers: Counter[str] = Counter()
    labels: dict[str, str] = {}
    not_disclosed = 0
    for posting in postings:
        if posting.get("flagged"):
            continue  # the name is untrustworthy text; keep it out of the brief
        name = posting.get("company", "")
        if not name:
            not_disclosed += 1
            continue
        labels.setdefault(name.lower(), name)
        employers[name.lower()] += 1
    top = employers.most_common(TOP_EMPLOYERS)

    skills, analysed = skill_counts(results)
    return MarketStats(
        total_postings=total,
        analysed_postings=analysed,
        recency=buckets,
        posted_last_14_days=last_14,
        share_last_14_days=round(last_14 / total, 3) if total else 0.0,
        top_employers=[EmployerCount(name=labels[key], count=count) for key, count in top],
        employer_not_disclosed=not_disclosed,
        top3_employer_share=round(sum(c for _, c in top[:3]) / total, 3) if total else 0.0,
        pay=pay_stats(postings, currency) if currency in PERIOD_THRESHOLDS else PayStats(currency=currency or "n/a"),
        skills=skills,
        broaden_attempts=broaden_attempts,
        demand_evidence_ids=[p["id"] for p in postings[:EVIDENCE_SAMPLE]],
    )


def make_compute_stats(deps: Deps):
    def compute_stats(state: ScoutState) -> dict:
        """Reads postings and batch_results. Writes stats.

        Why: every number in the brief comes from here, so it can be traced and unit-tested.
        """
        return {"stats": compute(
            state.get("postings", []), state.get("batch_results", []), state.get("currency", ""),
            deps.now().date(), state.get("broaden_attempts", 0),
        )}

    return compute_stats
