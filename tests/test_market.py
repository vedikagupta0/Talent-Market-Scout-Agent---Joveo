from datetime import datetime, timedelta, timezone

from agent.analysis.market import (
    build_insights,
    build_recommendations,
    compute_market_stats,
    confidence_for,
    decide_outlook,
    employer_counts,
    recency_stats,
)
from agent.schemas import (
    Confidence,
    Outlook,
    Posting,
    PostingExtraction,
    Seniority,
    WorkMode,
)

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def _posting(i, *, days_ago=1, company=None, pay=None, desc="SQL and Excel daily"):
    return Posting(
        id=f"p{i}",
        title="Data Analyst",
        company=company or f"Company {i % 25}",
        description=desc,
        created=NOW - timedelta(days=days_ago),
        salary_min=pay,
        salary_period_raw="YEAR" if pay else None,
        currency="INR",
    )


def _ext(posting, *, relevant=True, seniority=Seniority.MID, mode=WorkMode.ONSITE):
    return PostingExtraction(
        posting_id=posting.id,
        relevant=relevant,
        skills=["SQL", "Excel"],
        soft_skills=[],
        seniority=seniority,
        work_mode=mode,
    )


def test_confidence_thresholds_and_downgrade():
    assert confidence_for(40) is Confidence.HIGH
    assert confidence_for(39) is Confidence.MEDIUM
    assert confidence_for(15) is Confidence.MEDIUM
    assert confidence_for(14) is Confidence.LOW
    assert confidence_for(100, downgrade=1) is Confidence.MEDIUM
    assert confidence_for(10, downgrade=3) is Confidence.LOW


def test_recency_counts_and_future_dates_clamped():
    postings = [
        _posting(1, days_ago=2),
        _posting(2, days_ago=10),
        _posting(3, days_ago=-3),
        Posting(id="u", title="t"),
    ]
    stats = recency_stats(postings, NOW)
    assert stats.last_7_days == 2 and stats.last_14_days == 3 and stats.undated == 1
    assert stats.newest == NOW


def test_employers_merge_suffixes_and_flag_agencies():
    postings = [
        _posting(1, company="Acme Pvt Ltd"),
        _posting(2, company="ACME Private Limited"),
        _posting(3, company="TopTalent Staffing Solutions"),
    ]
    counts = employer_counts(postings)
    assert counts[0].count == 2 and not counts[0].is_agency
    assert counts[1].is_agency


def test_only_relevant_postings_are_counted():
    postings = [_posting(i, pay=800_000 + i * 10_000) for i in range(30)]
    extractions = [_ext(p, relevant=i % 3 != 0) for i, p in enumerate(postings)]
    stats = compute_market_stats(postings, extractions, currency="INR", now=NOW)
    assert stats.postings_fetched == 30 and stats.postings_analysed == 30
    assert stats.postings_relevant == 20
    assert stats.skills[0].skill in {"SQL", "Excel"} and stats.skills[0].count == 20
    assert stats.salary.postings_with_pay == 20
    assert set(stats.salary.posting_ids) <= set(stats.relevant_posting_ids)


def test_unanalysed_postings_are_not_relevant():
    postings = [_posting(i) for i in range(5)]
    stats = compute_market_stats(postings, [_ext(postings[0])], currency="INR", now=NOW)
    assert stats.postings_analysed == 1 and stats.postings_relevant == 1


def _stats(n, *, senior=False, days_ago=1):
    postings = [_posting(i, days_ago=days_ago) for i in range(n)]
    level = Seniority.SENIOR if senior else Seniority.MID
    return compute_market_stats(
        postings, [_ext(p, seniority=level) for p in postings], currency="INR", now=NOW
    )


def test_outlook_rules():
    thin = decide_outlook(_stats(5))
    assert thin.label is Outlook.COMPETITIVE and "too few to judge" in thin.basis
    assert decide_outlook(_stats(20, days_ago=20)).label is Outlook.FAVOURABLE
    assert decide_outlook(_stats(30)).label is Outlook.COMPETITIVE
    assert decide_outlook(_stats(50)).label is Outlook.COMPETITIVE
    assert decide_outlook(_stats(50, senior=True)).label is Outlook.HARD_TO_FILL
    decision = decide_outlook(_stats(50, senior=True))
    assert "50 relevant postings in the last 7 days" in decision.basis


def test_insights_carry_numbers_evidence_and_confidence():
    postings = [_posting(i, pay=600_000 + i * 20_000) for i in range(45)]
    stats = compute_market_stats(postings, [_ext(p) for p in postings], currency="INR", now=NOW)
    drafts = {d.id: d for d in build_insights(stats, postings, days=7)}
    assert drafts["demand_volume"].fact.startswith("45 relevant postings")
    assert drafts["demand_volume"].confidence is Confidence.HIGH
    pay = drafts["pay_range"]
    assert "Median annual pay ₹10.4 lakh" in pay.fact
    assert pay.posting_count == 45 and len(pay.posting_ids) == 45
    assert drafts["skill_1"].fact.endswith("in 45 of 45 postings (100%)")
    assert "work_mode" in drafts


def test_pay_insight_when_nobody_discloses_pay():
    postings = [_posting(i) for i in range(20)]
    stats = compute_market_stats(postings, [_ext(p) for p in postings], currency="INR", now=NOW)
    pay = {d.id: d for d in build_insights(stats, postings, days=7)}["pay_range"]
    assert "None of the 20 postings disclose pay" in pay.fact
    assert pay.confidence is Confidence.LOW and pay.posting_count == 0


def test_recommendations_band_from_quartiles():
    postings = [_posting(i, pay=600_000 + i * 20_000) for i in range(10)]
    stats = compute_market_stats(postings, [_ext(p) for p in postings], currency="INR", now=NOW)
    rec = build_recommendations(stats, "Data Analyst")
    assert rec.salary_band.low == 645_000.0 and rec.salary_band.high == 735_000.0
    assert rec.top_skills[:2] == ["Excel", "SQL"]
    assert build_recommendations(_stats(3), "X").salary_band is None
