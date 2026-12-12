"""Market statistics, confidence tags, hiring outlook and insight drafts.

All numbers in the brief come from here. Thresholds are module constants so
they can be read, justified and tuned in one place.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from agent.analysis.fmt import money, pct
from agent.analysis.pay import magnitude_share, salary_stats
from agent.analysis.skills import count_skills
from agent.schemas import (
    Confidence,
    Dimension,
    EmployerCount,
    InsightDraft,
    MarketStats,
    Outlook,
    PayPeriod,
    Posting,
    PostingExtraction,
    RecencyStats,
    Recommendations,
    SalaryBand,
)

# Confidence: number of postings behind a finding.
HIGH_MIN_POSTINGS = 40
MEDIUM_MIN_POSTINGS = 15
# Pay evidence is weaker when many periods were inferred from size or the range is wide.
MAGNITUDE_SHARE_DOWNGRADE = 0.30
WIDE_PAY_RATIO = 2.5

# Outlook: relevant postings dated within the last 7 days.
DEMAND_HIGH_PER_WEEK = 40
DEMAND_LOW_PER_WEEK = 15
SENIOR_SHARE_HARD = 0.40
MANY_EMPLOYERS = 20

TOP_SKILLS_IN_BRIEF = 5
TOP_EMPLOYERS = 8

_AGENCY = re.compile(
    r"staffing|recruit|consult|placement|manpower|talent solutions|\bhr\b|"
    r"search partners|confidential|jobs?\b|careers?\b",
    re.IGNORECASE,
)


def confidence_for(posting_count: int, downgrade: int = 0) -> Confidence:
    level = (
        2
        if posting_count >= HIGH_MIN_POSTINGS
        else 1
        if posting_count >= MEDIUM_MIN_POSTINGS
        else 0
    )
    level = max(0, level - downgrade)
    return (Confidence.LOW, Confidence.MEDIUM, Confidence.HIGH)[level]


def recency_stats(postings: list[Posting], now: datetime) -> RecencyStats:
    dated = [min(p.created, now) for p in postings if p.created is not None]
    stats = RecencyStats(undated=len(postings) - len(dated))
    if not dated:
        return stats
    stats.newest, stats.oldest = max(dated), min(dated)
    for days, field in ((7, "last_7_days"), (14, "last_14_days"), (30, "last_30_days")):
        cutoff = now - timedelta(days=days)
        setattr(stats, field, sum(1 for d in dated if d >= cutoff))
    return stats


def _employer_key(name: str) -> str:
    cleaned = re.sub(r"\b(pvt|private|ltd|limited|inc|llc|llp|corp|co)\b\.?", "", name.lower())
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def employer_counts(postings: list[Posting]) -> list[EmployerCount]:
    names: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for posting in postings:
        if not posting.company:
            continue
        key = _employer_key(posting.company)
        if not key:
            continue
        names.setdefault(key, posting.company.strip())
        counts[key] += 1
    return [
        EmployerCount(name=names[key], count=n, is_agency=bool(_AGENCY.search(names[key])))
        for key, n in counts.most_common()
    ]


def _mix(values: list[str | None]) -> dict[str, int]:
    return dict(Counter(v for v in values if v and v != "any").most_common())


def compute_market_stats(
    postings: list[Posting],
    extractions: list[PostingExtraction],
    *,
    currency: str | None,
    now: datetime | None = None,
) -> MarketStats:
    """Every number used in the brief, from postings and LLM labels."""
    now = now or datetime.now(timezone.utc)
    by_id = {p.id: p for p in postings}
    labelled = {e.posting_id: e for e in extractions if e.posting_id in by_id}
    relevant = [by_id[pid] for pid, e in labelled.items() if e.relevant]
    relevant_ids = {p.id for p in relevant}

    skills, _ = count_skills(
        {pid: e.skills for pid, e in labelled.items() if pid in relevant_ids}, by_id
    )
    soft, _ = count_skills(
        {pid: e.soft_skills for pid, e in labelled.items() if pid in relevant_ids},
        by_id,
        soft=True,
    )

    work_modes = []
    for p in relevant:
        label = labelled[p.id].work_mode
        if label is not None:
            work_modes.append(label.value)
        elif p.is_remote:
            work_modes.append("remote")
    seniority = [
        labelled[p.id].seniority.value for p in relevant if labelled[p.id].seniority is not None
    ]

    employers = employer_counts(relevant)
    return MarketStats(
        postings_fetched=len(postings),
        postings_relevant=len(relevant),
        postings_analysed=len(labelled),
        salary=salary_stats(relevant, default_currency=currency),
        skills=skills,
        soft_skills=soft,
        employers=employers[: TOP_EMPLOYERS * 2],
        employer_count=len(employers),
        recency=recency_stats(relevant, now),
        work_mode_mix=_mix(work_modes),
        seniority_mix=_mix(seniority),
        relevant_posting_ids=sorted(relevant_ids),
    )


@dataclass
class OutlookDecision:
    label: Outlook
    basis: str


def decide_outlook(stats: MarketStats) -> OutlookDecision:
    """Rule based outlook from demand signals in the postings.

    This sees demand only, not the supply of candidates, so it is a proxy:
    more postings per week and more senior roles mean harder hiring.
    """
    weekly = stats.recency.last_7_days
    employers = stats.employer_count
    senior_total = sum(stats.seniority_mix.values()) or 0
    senior = sum(stats.seniority_mix.get(k, 0) for k in ("senior", "lead"))
    senior_share = senior / senior_total if senior_total else 0.0

    facts = f"{weekly} relevant postings in the last 7 days from {employers} employers" + (
        f", {pct(senior_share)} senior or lead" if senior_total else ""
    )
    if stats.postings_relevant < MEDIUM_MIN_POSTINGS:
        # Too little evidence either way: few postings can mean low demand or scarce talent.
        return OutlookDecision(
            Outlook.COMPETITIVE,
            f"only {stats.postings_relevant} relevant postings, too few to judge demand, so the "
            "neutral outlook is used",
        )
    if weekly >= DEMAND_HIGH_PER_WEEK and senior_share >= SENIOR_SHARE_HARD:
        return OutlookDecision(Outlook.HARD_TO_FILL, facts)
    if weekly >= DEMAND_HIGH_PER_WEEK or (
        weekly >= DEMAND_LOW_PER_WEEK and employers >= MANY_EMPLOYERS
    ):
        return OutlookDecision(Outlook.COMPETITIVE, facts)
    if weekly < DEMAND_LOW_PER_WEEK:
        return OutlookDecision(Outlook.FAVOURABLE, facts)
    return OutlookDecision(Outlook.COMPETITIVE, facts)


def _pay_downgrade(stats: MarketStats, relevant: list[Posting]) -> int:
    salary = stats.salary
    if salary is None or not salary.posting_ids:
        return 0
    downgrade = 0
    paid = [p for p in relevant if p.id in set(salary.posting_ids)]
    if magnitude_share(paid) > MAGNITUDE_SHARE_DOWNGRADE:
        downgrade += 1
    if salary.p25 and salary.p75 and salary.p75 / salary.p25 > WIDE_PAY_RATIO:
        downgrade += 1
    return downgrade


def build_insights(stats: MarketStats, postings: list[Posting], *, days: int) -> list[InsightDraft]:
    """Findings with their numbers, evidence and confidence fixed by code."""
    relevant_ids = set(stats.relevant_posting_ids)
    relevant = [p for p in postings if p.id in relevant_ids]
    n = stats.postings_relevant
    drafts: list[InsightDraft] = []

    named = [e for e in stats.employers if not e.is_agency][:3]
    employer_text = (
        "; top direct employers: " + ", ".join(f"{e.name} ({e.count})" for e in named)
        if named
        else ""
    )
    drafts.append(
        InsightDraft(
            id="demand_volume",
            dimension=Dimension.DEMAND,
            fact=f"{n} relevant postings found in the last {days} days from "
            f"{stats.employer_count} employers{employer_text}",
            confidence=confidence_for(n),
            posting_count=n,
            posting_ids=stats.relevant_posting_ids,
        )
    )
    if n and stats.recency.last_7_days:
        drafts.append(
            InsightDraft(
                id="demand_recency",
                dimension=Dimension.DEMAND,
                fact=f"{stats.recency.last_7_days} of {n} postings "
                f"({pct(stats.recency.last_7_days / n)}) were posted in the last 7 days",
                confidence=confidence_for(n),
                posting_count=n,
                posting_ids=stats.relevant_posting_ids,
            )
        )

    salary = stats.salary
    if salary is not None and n:
        k = salary.postings_with_pay
        if salary.median is not None and salary.p25 is not None and salary.p75 is not None:
            fact = (
                f"Median annual pay {money(salary.median, salary.currency)}, middle 50% "
                f"{money(salary.p25, salary.currency)} to {money(salary.p75, salary.currency)}, "
                f"from {k} of {n} postings that disclose pay ({pct(salary.disclosure_share)})"
            )
        elif salary.median is not None:
            fact = (
                f"Only {k} of {n} postings disclose pay ({pct(salary.disclosure_share)}); "
                f"the values seen range {money(salary.low, salary.currency)} to "
                f"{money(salary.high, salary.currency)}, too few for a reliable band"
            )
        else:
            fact = f"None of the {n} postings disclose pay, so no salary range can be given"
        if salary.converted_count:
            fact += f"; {salary.converted_count} values converted to annual from other periods"
        if salary.other_currency_excluded:
            fact += f"; {salary.other_currency_excluded} values quoted in other currencies left out"
        drafts.append(
            InsightDraft(
                id="pay_range",
                dimension=Dimension.COMPENSATION,
                fact=fact,
                confidence=confidence_for(k, _pay_downgrade(stats, relevant)),
                posting_count=k,
                posting_ids=salary.posting_ids,
            )
        )

    for rank, skill in enumerate(stats.skills[:TOP_SKILLS_IN_BRIEF], start=1):
        drafts.append(
            InsightDraft(
                id=f"skill_{rank}",
                dimension=Dimension.SKILLS,
                fact=f"{skill.skill} is requested in {skill.count} of {n} postings "
                f"({pct(skill.share)})",
                confidence=confidence_for(skill.count),
                posting_count=skill.count,
                posting_ids=skill.posting_ids,
            )
        )

    if stats.work_mode_mix and n:
        remote = stats.work_mode_mix.get("remote", 0)
        hybrid = stats.work_mode_mix.get("hybrid", 0)
        labelled = sum(stats.work_mode_mix.values())
        drafts.append(
            InsightDraft(
                id="work_mode",
                dimension=Dimension.DEMAND,
                fact=f"{remote} of {labelled} postings with a stated work mode are remote "
                f"and {hybrid} are hybrid",
                confidence=confidence_for(labelled),
                posting_count=labelled,
                posting_ids=stats.relevant_posting_ids,
            )
        )
    return drafts


def build_recommendations(stats: MarketStats, job_title: str) -> Recommendations:
    band = None
    salary = stats.salary
    if salary and salary.p25 is not None and salary.p75 is not None:
        band = SalaryBand(
            currency=salary.currency,
            period=PayPeriod.YEAR,
            low=round(salary.p25, -3),
            high=round(salary.p75, -3),
            basis=f"middle 50% of {salary.postings_with_pay} postings that disclose pay",
        )
    return Recommendations(
        job_title=job_title,
        salary_band=band,
        top_skills=[s.skill for s in stats.skills[:TOP_SKILLS_IN_BRIEF]],
    )
