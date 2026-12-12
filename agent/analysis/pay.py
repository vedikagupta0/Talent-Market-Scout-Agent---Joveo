"""Pay normalisation: find the pay, detect its period, convert to annual.

Order of evidence for each posting
1. Structured min and max from the source, with the period the source states.
2. Pay written in the source's salary text or in the description.
3. If the period is still unknown, infer it from the size of the number,
   using ranges per currency. Values that fit no range are excluded.

Every converted value records how its period was found, so the brief can say
how many values were converted and how many were inferred.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass

from agent.schemas import NormalisedPay, PayPeriod, PayPeriodSource, Posting, SalaryStats

ANNUAL_FACTOR = {
    PayPeriod.HOUR: 2080,
    PayPeriod.DAY: 260,
    PayPeriod.WEEK: 52,
    PayPeriod.MONTH: 12,
    PayPeriod.YEAR: 1,
}

# Upper bounds of each period by currency, used only when no period is stated.
# A value above the monthly bound and above the annual floor is annual.
_MAGNITUDE = {
    #       hour  day     month     annual floor
    "USD": (200, 1_000, 20_000, 20_000),
    "GBP": (100, 800, 12_000, 12_000),
    "EUR": (100, 800, 12_000, 12_000),
    "CAD": (200, 1_000, 20_000, 20_000),
    "AUD": (200, 1_000, 20_000, 20_000),
    "SGD": (200, 1_000, 20_000, 20_000),
    "INR": (0, 10_000, 200_000, 300_000),
}

# Plausible annual pay per currency. Values outside are data errors.
_PLAUSIBLE_ANNUAL = {
    "USD": (10_000, 1_500_000),
    "GBP": (8_000, 1_000_000),
    "EUR": (8_000, 1_000_000),
    "INR": (60_000, 30_000_000),
}

_PERIOD_WORDS = (
    (PayPeriod.HOUR, r"(?:per|an|a|/)\s*(?:hour|hr)\b|hourly|\bph\b|/h\b"),
    (PayPeriod.DAY, r"(?:per|a|/)\s*day\b|daily"),
    (PayPeriod.WEEK, r"(?:per|a|/)\s*week\b|weekly"),
    (PayPeriod.MONTH, r"(?:per|a|/)\s*(?:month|mo)\b|monthly|\bp\.?\s?m\.?(?![a-z])|stipend"),
    (
        PayPeriod.YEAR,
        r"(?:per|a|/)\s*(?:year|yr|annum)\b|annual|yearly|\bp\.?\s?a\.?(?![a-z])|lpa|\bctc\b",
    ),
)

_CURRENCY_HINTS = (
    ("INR", r"₹|\brs\.?|\binr\b|lakh|lac\b|lpa|crore"),
    ("USD", r"\$|\busd\b"),
    ("GBP", r"£|\bgbp\b"),
    ("EUR", r"€|\beur\b"),
)

_NUM = r"\d+(?:[.,]\d+)*(?:\.\d+)?"
_UNIT = r"(?:\s*(?:k\b|lpa\b|lakhs?\b|lacs?\b|l\b|crores?\b|cr\b|mn\b|million\b))?"
_MONEY = re.compile(
    rf"(?P<cur>₹|rs\.?|inr|\$|usd|£|gbp|€|eur)?\s*(?P<low>{_NUM})(?P<lowunit>{_UNIT})"
    rf"(?:\s*(?:-|–|to)\s*(?:₹|rs\.?|inr|\$|usd|£|gbp|€|eur)?\s*(?P<high>{_NUM})(?P<highunit>{_UNIT}))?",
    re.IGNORECASE,
)
_PAY_CONTEXT = re.compile(
    r"salary|pay|ctc|compensation|stipend|lpa|lakh|per annum|per month|per hour|"
    r"an hour|a year|₹|\$|£|€|\binr\b|\busd\b",
    re.IGNORECASE,
)


@dataclass
class PayFinding:
    low: float
    high: float | None
    period: PayPeriod | None
    currency: str | None


def _to_number(text: str) -> float | None:
    cleaned = text.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _apply_unit(value: float, unit: str) -> tuple[float, bool]:
    """Returns the scaled value and whether the unit implies annual pay."""
    unit = unit.strip().lower()
    if unit == "k":
        return value * 1_000, False
    if unit in ("lpa",):
        return value * 100_000, True
    if unit in ("lakh", "lakhs", "lac", "lacs", "l"):
        return value * 100_000, False
    if unit in ("crore", "crores", "cr"):
        return value * 10_000_000, True
    if unit in ("mn", "million"):
        return value * 1_000_000, False
    return value, False


def detect_period(text: str) -> PayPeriod | None:
    lowered = text.lower()
    for period, pattern in _PERIOD_WORDS:
        if re.search(pattern, lowered):
            return period
    return None


def detect_currency(text: str) -> str | None:
    lowered = text.lower()
    for code, pattern in _CURRENCY_HINTS:
        if re.search(pattern, lowered):
            return code
    return None


def find_pay_in_text(text: str | None) -> PayFinding | None:
    """Find the first pay amount near pay words. Returns None when unsure."""
    if not text:
        return None
    # Split on sentence ends followed by a capital, so "Rs. 30000" stays whole.
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n", text):
        if not _PAY_CONTEXT.search(sentence):
            continue
        for match in _MONEY.finditer(sentence):
            low = _to_number(match.group("low"))
            if low is None or low <= 0:
                continue
            has_marker = bool(
                match.group("cur") or match.group("lowunit").strip() or match.group("highunit")
            )
            if not has_marker:
                continue
            low, low_annual = _apply_unit(low, match.group("lowunit") or "")
            high = None
            high_annual = False
            if match.group("high"):
                raw_high = _to_number(match.group("high"))
                if raw_high:
                    unit = match.group("highunit") or match.group("lowunit") or ""
                    high, high_annual = _apply_unit(raw_high, unit)
                    if not match.group("lowunit").strip() and match.group("highunit"):
                        low, low_annual = _apply_unit(_to_number(match.group("low")), unit)
            window = sentence[match.start() : match.end() + 40]
            period = detect_period(window) or detect_period(sentence)
            if period is None and (low_annual or high_annual):
                period = PayPeriod.YEAR
            currency = detect_currency(match.group(0)) or detect_currency(sentence)
            if high is not None and high < low:
                low, high = high, low
            return PayFinding(low=low, high=high, period=period, currency=currency)
    return None


def _period_from_raw(raw: str | None) -> PayPeriod | None:
    if not raw:
        return None
    raw = raw.strip().upper()
    mapping = {
        "HOUR": PayPeriod.HOUR,
        "DAY": PayPeriod.DAY,
        "WEEK": PayPeriod.WEEK,
        "MONTH": PayPeriod.MONTH,
        "YEAR": PayPeriod.YEAR,
        "ANNUAL": PayPeriod.YEAR,
    }
    return mapping.get(raw)


def period_from_magnitude(value: float, currency: str | None) -> PayPeriod | None:
    bounds = _MAGNITUDE.get((currency or "").upper())
    if bounds is None:
        return None
    hour, day, month, annual_floor = bounds
    if value < hour:
        return PayPeriod.HOUR
    if value < day:
        return PayPeriod.DAY
    if value < month:
        return PayPeriod.MONTH
    if value >= annual_floor:
        return PayPeriod.YEAR
    return None


def normalise_pay(posting: Posting) -> tuple[NormalisedPay | None, str]:
    """Annual pay for one posting, plus a reason code when none is produced.

    Reason codes: ok, estimate, none, ambiguous, implausible.
    """
    if posting.salary_is_estimate:
        return None, "estimate"

    low, high = posting.salary_min, posting.salary_max
    period = _period_from_raw(posting.salary_period_raw)
    currency = posting.currency
    source = PayPeriodSource.TEXT if period else PayPeriodSource.UNKNOWN

    if low is None and high is None:
        finding = find_pay_in_text(posting.salary_text) or find_pay_in_text(posting.description)
        if finding is None:
            return None, "none"
        low, high = finding.low, finding.high
        currency = finding.currency or currency
        period = finding.period
        source = PayPeriodSource.TEXT if period else PayPeriodSource.UNKNOWN

    if low is not None and high is not None and low > high:
        low, high = high, low
    point = (low + high) / 2 if low is not None and high is not None else (low or high)
    if not point or point <= 0:
        return None, "none"

    if period is None:
        period = period_from_magnitude(point, currency)
        if period is None:
            return None, "ambiguous"
        source = PayPeriodSource.MAGNITUDE

    annual = point * ANNUAL_FACTOR[period]
    bounds = _PLAUSIBLE_ANNUAL.get((currency or "").upper())
    if bounds and not bounds[0] <= annual <= bounds[1]:
        return None, "implausible"

    return (
        NormalisedPay(
            posting_id=posting.id,
            annual=round(annual, 2),
            currency=(currency or "").upper() or None,
            period=period,
            period_source=source,
            converted=period is not PayPeriod.YEAR,
        ),
        "ok",
    )


def _trim_outliers(values: list[NormalisedPay]) -> tuple[list[NormalisedPay], int]:
    """Drop values beyond 3 times the interquartile range, only with enough data."""
    if len(values) < 8:
        return values, 0
    annuals = sorted(v.annual for v in values)
    q1, _, q3 = statistics.quantiles(annuals, n=4, method="inclusive")
    spread = q3 - q1
    low, high = q1 - 3 * spread, q3 + 3 * spread
    kept = [v for v in values if low <= v.annual <= high]
    return kept, len(values) - len(kept)


def salary_stats(postings: list[Posting], *, default_currency: str | None) -> SalaryStats | None:
    """Pay statistics over the given postings. None when nothing is countable."""
    if not postings:
        return None
    reasons: Counter[str] = Counter()
    found: list[tuple[NormalisedPay, str | None]] = []
    for posting in postings:
        pay, reason = normalise_pay(posting)
        reasons[reason] += 1
        if pay is not None:
            found.append((pay, pay.currency or (default_currency or "").upper() or None))

    # The market's currency is the request's currency. Pay quoted in another currency
    # (often a remote role based abroad) is left out rather than mixed in.
    currency_counts = Counter(c for _, c in found if c)
    if default_currency:
        currency = default_currency.upper()
    elif currency_counts:
        currency = currency_counts.most_common(1)[0][0]
    else:
        currency = "UNKNOWN"
    same_currency = [p for p, c in found if c in (currency, None)]
    other_currency = len(found) - len(same_currency)
    kept, outliers = _trim_outliers(same_currency)

    stats = SalaryStats(
        currency=currency,
        postings_total=len(postings),
        postings_with_pay=len(kept),
        disclosure_share=round(len(kept) / len(postings), 4),
        converted_count=sum(1 for p in kept if p.converted),
        ambiguous_count=reasons["ambiguous"],
        estimates_excluded=reasons["estimate"],
        outliers_removed=outliers + reasons["implausible"],
        other_currency_excluded=other_currency,
        posting_ids=[p.posting_id for p in kept],
    )
    if not kept:
        return stats
    annuals = sorted(p.annual for p in kept)
    stats.low, stats.high = annuals[0], annuals[-1]
    stats.median = statistics.median(annuals)
    if len(annuals) >= 5:
        stats.p25, _, stats.p75 = statistics.quantiles(annuals, n=4, method="inclusive")
    return stats


def magnitude_share(postings: list[Posting]) -> float:
    """Share of countable pay values whose period was inferred from size."""
    sources = [normalise_pay(p)[0] for p in postings]
    counted = [s for s in sources if s is not None]
    if not counted:
        return 0.0
    return sum(1 for s in counted if s.period_source is PayPeriodSource.MAGNITUDE) / len(counted)
