"""Typed data models shared across the graph.

Models fall into three groups:
1. Inputs and plans: what the user asked for and how we search.
2. Evidence: postings from the jobs API and what the LLM extracted from them.
3. Outputs: statistics computed in Python and the final market brief.

Rule: the LLM never produces a number that appears in the brief. LLM output
models below carry text and labels only. Every count, share and salary figure
lives in models filled by Python code.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, ValidationInfo, field_validator


class Seniority(str, Enum):
    ANY = "any"
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"


class WorkMode(str, Enum):
    ANY = "any"
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


class Confidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Outlook(str, Enum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class PayPeriod(str, Enum):
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"
    UNKNOWN = "unknown"


class PayPeriodSource(str, Enum):
    TEXT = "text"
    MAGNITUDE = "magnitude"
    UNKNOWN = "unknown"


class Dimension(str, Enum):
    DEMAND = "demand"
    COMPENSATION = "compensation"
    SKILLS = "skills"


# 1. Inputs and plans


class HiringRequest(BaseModel):
    """The hiring request after parsing. Missing fields stay None."""

    role: str | None = Field(default=None, description="Job title in plain words")
    location: str | None = Field(default=None, description="City, region or country")
    country: str | None = Field(
        default=None, description="Two letter country code used by the jobs API, lowercase"
    )
    seniority: Seniority = Seniority.ANY
    work_mode: WorkMode = WorkMode.ANY
    currency: str | None = Field(default=None, description="Three letter currency code")

    @field_validator("country")
    @classmethod
    def _lower_country(cls, value: str | None) -> str | None:
        return value.strip().lower() if value else value

    @field_validator("currency")
    @classmethod
    def _upper_currency(cls, value: str | None) -> str | None:
        return value.strip().upper() if value else value

    @property
    def is_complete(self) -> bool:
        return bool(self.role and self.location and self.country)


class IntakeAssessment(BaseModel):
    """LLM output for the intake step: parsed request plus a clarity verdict."""

    request: HiringRequest
    is_clear: bool = Field(description="True only if role and location are unambiguous")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="One to three targeted questions when the request is unclear",
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Defaults applied without asking, in plain words"
    )


class QA(BaseModel):
    question: str
    answer: str
    round: int = Field(ge=1)


class SearchPlan(BaseModel):
    """How the agent searches. The LLM drafts it; Python clamps the limits."""

    title_variants: list[str] = Field(min_length=1, max_length=6)
    location: str
    country: str
    max_days_old: int = Field(default=7, ge=1, le=90)
    distance_km: int | None = Field(default=None, ge=1, le=500)
    target_postings: int = Field(default=150, ge=10, le=2000)
    rationale: str | None = None

    @field_validator("country")
    @classmethod
    def _lower_country(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("max_days_old", "target_postings", "distance_km", mode="before")
    @classmethod
    def _clamp_numbers(cls, value: object, info: ValidationInfo) -> object:
        """Clamp out of range numbers from the model instead of rejecting the plan."""
        limits = {"max_days_old": (1, 90), "target_postings": (10, 2000), "distance_km": (1, 500)}
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            low, high = limits[info.field_name]
            return int(min(max(value, low), high))
        return value

    @field_validator("title_variants")
    @classmethod
    def _dedupe_titles(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for title in value:
            key = title.strip().lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(title.strip())
        return unique


# 2. Evidence

_NON_WORD = re.compile(r"[^a-z0-9]+")


def _norm(text: str | None) -> str:
    return _NON_WORD.sub(" ", (text or "").lower()).strip()


class Posting(BaseModel):
    """One job posting, normalised from the jobs API."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    created: datetime | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_period_raw: str | None = Field(
        default=None, description="Pay period exactly as the source states it, if any"
    )
    salary_text: str | None = Field(
        default=None, description="Pay as free text from the source, parsed later if needed"
    )
    salary_is_estimate: bool = Field(
        default=False, description="True when the source estimated the pay, not the employer"
    )
    currency: str | None = None
    employment_type: str | None = None
    is_remote: bool | None = None
    source: str = Field(default="unknown", description="Which jobs tool returned this posting")
    publisher: str | None = Field(default=None, description="Site the posting was found on")
    source_query: str | None = None

    @field_validator("created")
    @classmethod
    def _as_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @property
    def dedupe_key(self) -> str:
        """Same job posted on several boards shares title, company and location."""
        return "|".join((_norm(self.title), _norm(self.company), _norm(self.location)))

    @property
    def has_disclosed_pay(self) -> bool:
        has_value = self.salary_min is not None or self.salary_max is not None
        return has_value and not self.salary_is_estimate


class PostingExtraction(BaseModel):
    """LLM output for one posting. Labels and lists only, no numbers."""

    posting_id: str
    relevant: bool = Field(description="True if the posting matches the requested role")
    skills: list[str] = Field(
        default_factory=list, description="Technical skills and tools named in the text"
    )
    soft_skills: list[str] = Field(default_factory=list)
    seniority: Seniority | None = None
    work_mode: WorkMode | None = None


class BatchExtraction(BaseModel):
    """LLM output for one batch of postings."""

    items: list[PostingExtraction]


class BatchAnalysis(BaseModel):
    """Result of one batch node, with run metadata added by Python."""

    batch_index: int
    posting_ids: list[str]
    extractions: list[PostingExtraction] = Field(default_factory=list)
    model: str | None = None
    error: str | None = None


# 3. Outputs, filled by Python


class NormalisedPay(BaseModel):
    """Annual pay for one posting after period detection and conversion."""

    posting_id: str
    annual: float
    currency: str | None = None
    period: PayPeriod
    period_source: PayPeriodSource
    converted: bool


class SalaryStats(BaseModel):
    currency: str
    postings_total: int
    postings_with_pay: int
    disclosure_share: float = Field(ge=0, le=1)
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    low: float | None = None
    high: float | None = None
    converted_count: int = 0
    ambiguous_count: int = 0
    estimates_excluded: int = 0
    outliers_removed: int = 0
    other_currency_excluded: int = 0
    posting_ids: list[str] = Field(default_factory=list)


class SkillCount(BaseModel):
    skill: str
    count: int
    share: float = Field(ge=0, le=1)
    posting_ids: list[str] = Field(default_factory=list)


class EmployerCount(BaseModel):
    name: str
    count: int
    is_agency: bool = False


class RecencyStats(BaseModel):
    newest: datetime | None = None
    oldest: datetime | None = None
    last_7_days: int = 0
    last_14_days: int = 0
    last_30_days: int = 0
    undated: int = 0


class MarketStats(BaseModel):
    postings_fetched: int
    postings_relevant: int
    postings_analysed: int
    salary: SalaryStats | None = None
    skills: list[SkillCount] = Field(default_factory=list)
    soft_skills: list[SkillCount] = Field(default_factory=list)
    employers: list[EmployerCount] = Field(default_factory=list)
    employer_count: int = Field(default=0, description="Distinct employers, before trimming")
    recency: RecencyStats = Field(default_factory=RecencyStats)
    work_mode_mix: dict[str, int] = Field(default_factory=dict)
    seniority_mix: dict[str, int] = Field(default_factory=dict)
    relevant_posting_ids: list[str] = Field(default_factory=list)


class InsightDraft(BaseModel):
    """A finding built by Python, with its evidence and confidence fixed."""

    id: str
    dimension: Dimension
    fact: str = Field(description="Plain statement with the exact numbers")
    confidence: Confidence
    posting_count: int = Field(ge=0)
    posting_ids: list[str] = Field(default_factory=list)


# LLM output for the writing step. Wording only.


class InsightWording(BaseModel):
    id: str = Field(description="Id of the insight draft being worded")
    text: str = Field(description="One sentence. Use only numbers present in the fact")


class BriefNarrative(BaseModel):
    summary: str = Field(description="Two or three sentences on the market")
    insights: list[InsightWording]
    job_title: str = Field(description="Suggested job title for the ad")
    outlook_reason: str = Field(description="One line explaining the hiring outlook")


# Final brief


class Insight(BaseModel):
    dimension: Dimension
    text: str
    confidence: Confidence
    posting_count: int = Field(ge=0)
    posting_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    currency: str
    period: PayPeriod = PayPeriod.YEAR
    low: float
    high: float
    basis: str = Field(description="How the band was derived, e.g. middle 50 percent")


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None = None
    top_skills: list[str] = Field(default_factory=list, max_length=8)


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str


class RunNotes(BaseModel):
    data_source: str = Field(
        default="live", description="'live' or 'offline (synthetic test data)'"
    )
    questions_and_answers: list[QA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    fetch_attempts: int = 0
    search_windows: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)


class EvidencePosting(BaseModel):
    """A posting behind the numbers, so every figure can be traced to its source."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    posted: datetime | None = None
    url: str | None = None
    source: str
    publisher: str | None = None


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: datetime
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: HiringOutlook
    run_notes: RunNotes
    evidence: list[EvidencePosting] = Field(default_factory=list)
    since_last: list[str] = Field(
        default_factory=list, description="Changes since this user's previous brief"
    )
    since_last_date: datetime | None = None
