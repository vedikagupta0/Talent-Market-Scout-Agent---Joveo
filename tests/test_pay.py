import pytest

from agent.analysis.pay import (
    find_pay_in_text,
    normalise_pay,
    period_from_magnitude,
    salary_stats,
)
from agent.schemas import PayPeriod, PayPeriodSource, Posting


def _p(pid="1", **kw):
    return Posting(id=pid, title="Data Analyst", **kw)


@pytest.mark.parametrize(
    ("text", "low", "high", "period", "currency"),
    [
        ("Salary: ₹8 - 12 LPA", 800_000, 1_200_000, PayPeriod.YEAR, "INR"),
        ("CTC 6 lakh per annum", 600_000, None, PayPeriod.YEAR, "INR"),
        ("Stipend ₹25,000 per month", 25_000, None, PayPeriod.MONTH, "INR"),
        ("Pay: Rs. 30000/month", 30_000, None, PayPeriod.MONTH, "INR"),
        ("INR 10,00,000 p.a.", 1_000_000, None, PayPeriod.YEAR, "INR"),
        ("Compensation $120,000 - $150,000 a year", 120_000, 150_000, PayPeriod.YEAR, "USD"),
        ("Pay: $45 an hour", 45, None, PayPeriod.HOUR, "USD"),
        ("Salary $90K-$110K", 90_000, 110_000, None, "USD"),
        ("Salary 12 to 18 lakhs", 1_200_000, 1_800_000, None, "INR"),
    ],
)
def test_find_pay_in_text(text, low, high, period, currency):
    found = find_pay_in_text(text)
    assert found is not None
    assert found.low == low and found.high == high
    assert found.period == period and found.currency == currency


@pytest.mark.parametrize(
    "text",
    [
        "3+ years of experience with SQL",
        "We have 200 employees across 5 offices",
        "Competitive salary and benefits",
        None,
    ],
)
def test_no_pay_found_in_text_without_amounts(text):
    assert find_pay_in_text(text) is None


@pytest.mark.parametrize(
    ("value", "currency", "expected"),
    [
        (45, "USD", PayPeriod.HOUR),
        (400, "USD", PayPeriod.DAY),
        (8_000, "USD", PayPeriod.MONTH),
        (95_000, "USD", PayPeriod.YEAR),
        (60_000, "INR", PayPeriod.MONTH),
        (900_000, "INR", PayPeriod.YEAR),
        (250_000, "INR", None),
        (50, "XYZ", None),
    ],
)
def test_period_from_magnitude(value, currency, expected):
    assert period_from_magnitude(value, currency) == expected


def test_structured_monthly_pay_is_converted():
    pay, reason = normalise_pay(
        _p(salary_min=50_000, salary_max=70_000, salary_period_raw="MONTH", currency="INR")
    )
    assert reason == "ok"
    assert pay.annual == 720_000 and pay.converted
    assert pay.period_source is PayPeriodSource.TEXT


def test_period_inferred_from_magnitude_is_marked():
    pay, _ = normalise_pay(_p(salary_min=40, salary_max=50, currency="USD"))
    assert pay.period is PayPeriod.HOUR and pay.annual == 45 * 2080
    assert pay.period_source is PayPeriodSource.MAGNITUDE


def test_swapped_min_max_and_single_value():
    pay, _ = normalise_pay(
        _p(salary_min=900_000, salary_max=600_000, currency="INR", salary_period_raw="YEAR")
    )
    assert pay.annual == 750_000
    pay, _ = normalise_pay(_p(salary_max=1_000_000, currency="INR", salary_period_raw="YEAR"))
    assert pay.annual == 1_000_000


def test_estimates_ambiguous_and_implausible_are_excluded():
    assert normalise_pay(_p(salary_min=1e6, salary_is_estimate=True))[1] == "estimate"
    assert normalise_pay(_p(salary_min=250_000, currency="INR"))[1] == "ambiguous"
    assert normalise_pay(_p(salary_min=5, currency="INR", salary_period_raw="YEAR"))[1] == (
        "implausible"
    )
    assert normalise_pay(_p())[1] == "none"


def test_pay_read_from_description():
    pay, _ = normalise_pay(
        _p(description="Great team. Salary: ₹8 - 12 LPA. Apply now.", currency="INR")
    )
    assert pay.annual == 1_000_000 and pay.currency == "INR"


def test_salary_stats_quartiles_disclosure_and_outliers():
    postings = [
        _p(str(i), salary_min=v, salary_max=v, salary_period_raw="YEAR", currency="INR")
        for i, v in enumerate(
            [
                600_000,
                700_000,
                800_000,
                900_000,
                1_000_000,
                1_100_000,
                1_200_000,
                1_300_000,
                29_000_000,
            ]
        )
    ]
    postings += [_p("x1"), _p("x2"), _p("x3", salary_min=1e6, salary_is_estimate=True)]
    stats = salary_stats(postings, default_currency="INR")
    assert stats.postings_total == 12
    assert stats.postings_with_pay == 8
    assert stats.outliers_removed == 1
    assert stats.estimates_excluded == 1
    assert stats.median == 950_000
    assert stats.p25 == 775_000 and stats.p75 == 1_125_000
    assert stats.disclosure_share == round(8 / 12, 4)
    assert "x1" not in stats.posting_ids


def test_salary_stats_without_any_pay():
    stats = salary_stats([_p("1"), _p("2")], default_currency="INR")
    assert stats.postings_with_pay == 0 and stats.median is None and stats.currency == "INR"


def test_quartiles_need_five_values():
    postings = [
        _p(str(i), salary_min=v, salary_period_raw="YEAR", currency="USD")
        for i, v in enumerate([90_000, 100_000, 110_000])
    ]
    stats = salary_stats(postings, default_currency="USD")
    assert stats.median == 100_000 and stats.p25 is None


def test_minority_currency_is_dropped_and_counted():
    postings = [
        _p(str(i), salary_min=1_000_000, salary_period_raw="YEAR", currency="INR") for i in range(3)
    ] + [_p("u", salary_min=100_000, salary_period_raw="YEAR", currency="USD")]
    stats = salary_stats(postings, default_currency="INR")
    assert stats.currency == "INR" and stats.postings_with_pay == 3
    assert stats.other_currency_excluded == 1 and stats.outliers_removed == 0


def test_foreign_pay_never_sets_the_market_currency():
    """A Bangalore brief stays in INR even when only euro salaries are disclosed."""
    postings = [
        _p(str(i), salary_min=46_000, salary_period_raw="YEAR", currency="EUR") for i in range(2)
    ] + [_p("x")]
    stats = salary_stats(postings, default_currency="INR")
    assert stats.currency == "INR" and stats.postings_with_pay == 0
    assert stats.other_currency_excluded == 2 and stats.median is None
