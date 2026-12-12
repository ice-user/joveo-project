"""All Pydantic models.

Two groups:
  * LLM-facing models: what a model is asked to return. Every field is required and there are no
    numeric constraints, so the same schema works with every provider. Python validates afterwards.
  * Domain models: what Python builds and stores. These carry the numbers.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

WorkMode = Literal["remote", "onsite", "hybrid", "any"]
Confidence = Literal["High", "Medium", "Low"]
Dimension = Literal["demand", "compensation", "skills"]
Rating = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------- LLM-facing

class ParsedRequest(BaseModel):
    """The hiring request split into fields. Use an empty string for anything not stated."""

    role: str
    location: str
    country_code: str = Field(description="Two-letter lowercase country code of the location, or empty")
    seniority: str
    work_mode: WorkMode
    currency: str = Field(description="Currency the user asked to see pay in, or empty")
    preferred_currency: str = Field(description="Only if the user says they ALWAYS want this currency, else empty")
    preferred_country: str = Field(description="Only if the user says this is their DEFAULT country, else empty")


class ClarityAssessment(BaseModel):
    """Is the request specific enough to search? Also returns the request updated with any answers."""

    is_clear: bool
    questions: list[str] = Field(description="At most 3 short questions; empty when clear")
    reasons: list[str]
    role: str
    location: str
    country_code: str
    seniority: str
    work_mode: WorkMode


class SearchPlanDraft(BaseModel):
    """Job-title variants and place names to search for."""

    title_variants: list[str] = Field(description="2-4 job titles employers use for this role")
    broader_variants: list[str] = Field(description="2-3 wider titles to try if too few results")
    where: str = Field(description="Place name for the job search; empty if the location is a whole country")
    region: str = Field(description="State or region containing a city; empty otherwise")


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str]


class BatchSkills(BaseModel):
    """Skills found in each job posting."""

    items: list[PostingSkills]


class InsightDraft(BaseModel):
    statement: str
    dimension: Dimension
    confidence: Confidence
    skill: str = Field(description="For a single-skill insight, that skill's exact name; else empty")


class MarketBriefDraft(BaseModel):
    """The prose parts of the brief. All numbers are filled in by code."""

    summary: str = Field(description="2-3 sentences")
    job_title: str = Field(description="Recommended job-ad title")
    insights: list[InsightDraft]
    outlook_reason: str = Field(description="One line explaining the given hiring outlook rating")


# ---------------------------------------------------------------- domain

class SearchPlan(BaseModel):
    """The search the agent will run. User edits at approve_plan are validated against this."""

    role: str = Field(min_length=1, max_length=120)
    title_variants: list[str] = Field(min_length=1, max_length=6)
    broader_variants: list[str] = Field(default_factory=list, max_length=6)
    where: str = Field(default="", max_length=100)
    region: str = Field(default="", max_length=100)
    country: str = Field(max_length=2)
    seniority: str = Field(default="", max_length=40)
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=100, ge=1, le=1000)


class BatchResult(BaseModel):
    """Verified output of one analyse_batch worker."""

    batch_id: int
    items: list[PostingSkills] = Field(default_factory=list)
    posting_count: int = 0
    dropped_skills: int = 0
    failed: bool = False


class EmployerCount(BaseModel):
    name: str
    count: int


class SkillCount(BaseModel):
    skill: str
    count: int
    share: float
    evidence_ids: list[str] = Field(default_factory=list)


class PayStats(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    n: int = 0
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    iqr_ratio: float | None = None
    disclosed: int = 0
    disclosure_share: float = 0.0
    predicted_excluded: int = 0
    ambiguous_excluded: int = 0
    sufficient: bool = False
    evidence_ids: list[str] = Field(default_factory=list)


class MarketStats(BaseModel):
    """Every number in the brief comes from here, computed by Python."""

    total_postings: int = 0
    analysed_postings: int = 0
    recency: dict[str, int] = Field(default_factory=dict)
    posted_last_14_days: int = 0
    share_last_14_days: float = 0.0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    employer_not_disclosed: int = 0
    top3_employer_share: float = 0.0
    pay: PayStats
    skills: list[SkillCount] = Field(default_factory=list)
    broaden_attempts: int = 0
    demand_evidence_ids: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    statement: str
    dimension: Dimension
    confidence: Confidence
    posting_count: int
    evidence_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    minimum: float
    maximum: float
    currency: str
    period: str = "annual"


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    lead_skills: list[str] = Field(max_length=6)


class HiringOutlook(BaseModel):
    rating: Rating
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA]
    postings_fetched: int
    postings_analysed: int
    broaden_attempts: int
    api_errors: list[str]
    flagged_postings: int
    assumptions: list[str]
    data_caveats: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: datetime
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: MarketStats
