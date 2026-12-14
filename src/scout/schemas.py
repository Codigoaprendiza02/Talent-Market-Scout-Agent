"""Pydantic v2 data contracts and LangGraph ScoutState definition."""

from __future__ import annotations

from datetime import datetime
import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator, model_validator

from scout.config import MAX_N, MAX_QUESTIONS_PER_ROUND

SlotName = Literal[
    "role",
    "location",
    "seniority",
    "remote",
    "currency",
    "budget",
    "company_context",
]
SlotStatus = Literal["resolved", "ambiguous", "missing", "no_preference", "defaulted"]
RemoteMode = Literal["remote", "onsite", "hybrid"]
SalaryPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly", "unknown"]
NormalizedPeriod = Literal["annual", "monthly", "hourly"]
InsightDimension = Literal["demand", "compensation", "skills"]
ConfidenceLevel = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


def _strip_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


class HiringRequest(BaseModel):
    """Structured representation of a user's hiring market request."""

    role: str = ""
    location: str = ""
    seniority: str | None = None
    remote: RemoteMode | None = None
    currency: str | None = None
    budget: str | None = None
    company_context: str | None = None
    raw_text: str = ""

    @field_validator("role", "location", "raw_text", mode="before")
    @classmethod
    def _strip_text(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("seniority", "budget", "company_context", mode="before")
    @classmethod
    def _clean_optional_text(cls, value: object) -> str | None:
        return _strip_optional(None if value is None else str(value))

    @field_validator("currency", mode="before")
    @classmethod
    def _clean_currency(cls, value: object) -> str | None:
        cleaned = _strip_optional(None if value is None else str(value))
        return cleaned.upper() if cleaned else None


class SlotState(BaseModel):
    """Resolution status for one input slot during clarification."""

    name: SlotName
    value: str | None = None
    status: SlotStatus
    candidates: list[str] = Field(default_factory=list)
    blocking: bool

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, value: object) -> str | None:
        return _strip_optional(None if value is None else str(value))


class SlotAssessmentOutput(BaseModel):
    """Structured LLM output for evaluating all hiring-request slots."""

    slots: list[SlotState]
    ambiguity_reasons: list[str] = Field(default_factory=list)


class ClarityQuestion(BaseModel):
    """Single targeted clarification question tied to one unresolved blocking slot."""

    slot: SlotName
    text: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)


class ClarityAssessment(BaseModel):
    """Outcome of clarity assessment plus 1-3 questions when clarification is needed."""

    is_clear: bool
    questions: list[ClarityQuestion] = Field(
        default_factory=list,
        min_length=0,
        max_length=MAX_QUESTIONS_PER_ROUND,
    )
    ambiguity_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_questions_match_clarity(self) -> ClarityAssessment:
        if self.is_clear and self.questions:
            raise ValueError("Clear assessments must not include clarifying questions.")
        if not self.is_clear and not self.questions:
            raise ValueError("Unclear assessments must include 1 to 3 clarifying questions.")
        return self


class QA(BaseModel):
    """Recorded question/answer pair from a clarification round."""

    slot: SlotName
    question: str = Field(min_length=1)
    answer: str
    round: int = Field(ge=1)


class SearchPlan(BaseModel):
    """Concrete Adzuna search parameters derived from the clarified request."""

    title_variants: list[str] = Field(min_length=1)
    country_code: str = Field(min_length=2, max_length=2)
    where: str = ""
    max_days_old: int = Field(default=30, ge=1)
    target_n: int = Field(default=100, ge=1, le=MAX_N)
    exclude_terms: list[str] = Field(default_factory=list)

    @field_validator("country_code")
    @classmethod
    def _lowercase_country(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("where", mode="before")
    @classmethod
    def _strip_where(cls, value: object) -> str:
        return "" if value is None else str(value).strip()


class Posting(BaseModel):
    """Normalized job posting returned by the jobs tool."""

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    company: str = ""
    location: str = ""
    created: datetime
    description: str = ""
    salary_min: float | None = Field(default=None, ge=0)
    salary_max: float | None = Field(default=None, ge=0)
    salary_period: SalaryPeriod = "annual"
    salary_is_predicted: bool = False
    currency: str = "USD"
    url: str = ""

    @model_validator(mode="after")
    def _validate_salary_range(self) -> Posting:
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("salary_min cannot exceed salary_max.")
        return self


class PostingSkills(BaseModel):
    """Explicit skills extracted for a single posting."""

    posting_id: str = Field(min_length=1)
    skills: list[str] = Field(default_factory=list)


class BatchResult(BaseModel):
    """Skill extraction output for one parallel posting batch."""

    items: list[PostingSkills] = Field(default_factory=list)


class SkillAlias(BaseModel):
    """Mapping from a raw extracted skill string to its canonical form."""

    raw: str = Field(min_length=1)
    canonical: str = Field(min_length=1)


class SkillCanonicalization(BaseModel):
    """Structured LLM output for canonicalizing long-tail skill names."""

    aliases: list[SkillAlias] = Field(default_factory=list)


class EmployerCount(BaseModel):
    """Employer posting count in the analyzed market sample."""

    name: str = Field(min_length=1)
    count: int = Field(ge=1)


class DemandStats(BaseModel):
    """Deterministic demand metrics computed from relevant postings."""

    n_relevant: int = Field(ge=0)
    api_total: int = Field(ge=0)
    pct_last_14d: float = Field(ge=0.0, le=100.0)
    top_employers: list[EmployerCount] = Field(default_factory=list)


class CompStats(BaseModel):
    """Deterministic compensation metrics after normalization and outlier trimming."""

    currency: str = Field(min_length=1)
    period: NormalizedPeriod = "annual"
    n_disclosed: int = Field(ge=0)
    disclosure_rate: float = Field(ge=0.0, le=1.0)
    median: float | None = Field(default=None, ge=0)
    p25: float | None = Field(default=None, ge=0)
    p75: float | None = Field(default=None, ge=0)
    n_predicted_excluded: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_quartiles(self) -> CompStats:
        if self.p25 is not None and self.median is not None and self.p25 > self.median:
            raise ValueError("p25 cannot exceed median.")
        if self.median is not None and self.p75 is not None and self.median > self.p75:
            raise ValueError("median cannot exceed p75.")
        return self


class SkillStat(BaseModel):
    """Frequency and share of a canonical skill across relevant postings."""

    name: str = Field(min_length=1)
    count: int = Field(ge=0)
    share: float = Field(ge=0.0, le=1.0)


class OutlookSignals(BaseModel):
    """Code-computed demand-pressure signals used to anchor hiring outlook."""

    volume_score: int = Field(default=0, ge=-2, le=2)
    competition_score: int = Field(default=0, ge=-2, le=2)
    compensation_score: int = Field(default=0, ge=-2, le=2)
    skill_stringency_score: int = Field(default=0, ge=-2, le=2)
    total_score: int = 0
    suggested_rating: OutlookRating = "Competitive"
    signal_notes: list[str] = Field(default_factory=list)


class MarketStats(BaseModel):
    """Complete deterministic market statistics computed in Python."""

    demand: DemandStats
    comp: CompStats
    skills: list[SkillStat] = Field(default_factory=list)
    quality_flags: list[str] = Field(default_factory=list)
    outlook_signals: OutlookSignals = Field(default_factory=OutlookSignals)


class Insight(BaseModel):
    """Evidence-backed market insight with code-assigned confidence and posting IDs."""

    statement: str = Field(min_length=1)
    dimension: InsightDimension
    confidence: ConfidenceLevel
    n_postings: int = Field(ge=0)
    evidence_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    """Recommended salary range anchored in normalized compensation stats."""

    min: float | None = Field(default=None, ge=0)
    max: float | None = Field(default=None, ge=0)
    currency: str = "USD"
    period: NormalizedPeriod = "annual"
    basis: str = ""

    @model_validator(mode="after")
    def _validate_band(self) -> SalaryBand:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("SalaryBand min cannot exceed max.")
        return self


class Recommendations(BaseModel):
    """Actionable hiring recommendations derived from market data."""

    job_title: str = Field(min_length=1)
    salary_band: SalaryBand
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment with a one-line justification."""

    rating: OutlookRating
    reason: str = Field(min_length=1)


class CompetitorPick(BaseModel):
    """LLM selection of a peer/competitor company present in the retrieved listings."""

    company: str = Field(min_length=1)
    note: str = Field(min_length=1)


class CompetitorMatch(BaseModel):
    """Verified competitor activity derived from retrieved job postings."""

    company: str = Field(min_length=1)
    posting_count: int = Field(ge=1)
    roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    pay_summary: str = ""
    note: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class RunNotesSummary(BaseModel):
    """Audit trail of clarifications, sample size, retries, assumptions, and warnings."""

    questions_asked: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(default=0, ge=0)
    retries_used: int = Field(default=0, ge=0)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    suggested_job_description: str = ""
    competitor_note: str = ""


class BriefDraft(BaseModel):
    """Structured narrative returned by the brief-writing LLM before code validation."""

    summary: str = Field(min_length=1)
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    outlook: HiringOutlook
    suggested_job_description: str = ""
    competitor_picks: list[CompetitorPick] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final validated market brief with code-assembled run notes and evidence."""

    summary: str = Field(min_length=1)
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendations
    outlook: HiringOutlook
    competitor_insights: list[CompetitorMatch] = Field(default_factory=list)
    run_notes: RunNotesSummary


class ScoutState(TypedDict, total=False):
    """Shared typed LangGraph state for the Talent Market Scout pipeline."""

    # Input
    request: HiringRequest
    # Clarification (HITL #1)
    slots: dict[str, SlotState]
    clarity: ClarityAssessment
    qa_log: Annotated[list[QA], operator.add]
    clarify_rounds: int
    # Planning (HITL #2, optional)
    plan: SearchPlan
    plan_approved: bool
    # Fetching
    messages: Annotated[list[AnyMessage], add_messages]
    postings: list[Posting]
    api_total_count: int
    retries: int
    fetch_errors: Annotated[list[str], operator.add]
    # Analysis
    batch_results: Annotated[list[BatchResult], operator.add]
    stats: MarketStats
    # Output
    brief: MarketBrief
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]
