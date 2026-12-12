"""Country codes, currencies and city name variants used for matching."""

from __future__ import annotations

COUNTRY_CURRENCY = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "ie": "EUR",
    "es": "EUR",
    "it": "EUR",
    "sg": "SGD",
    "ae": "AED",
}

COUNTRY_NAMES = {
    "in": ("india",),
    "us": ("united states", "usa", "us"),
    "gb": ("united kingdom", "uk", "england"),
    "ca": ("canada",),
    "au": ("australia",),
    "de": ("germany", "deutschland"),
    "fr": ("france",),
    "nl": ("netherlands",),
    "ie": ("ireland",),
    "es": ("spain",),
    "it": ("italy",),
    "sg": ("singapore",),
    "ae": ("united arab emirates", "uae"),
}

# Old and new names of the same city. Matching uses every name in a group.
_CITY_GROUPS = (
    ("bangalore", "bengaluru"),
    ("gurgaon", "gurugram"),
    ("mumbai", "bombay", "navi mumbai"),
    ("chennai", "madras"),
    ("kolkata", "calcutta"),
    ("delhi", "new delhi", "ncr", "delhi ncr"),
    ("pune", "poona"),
    ("hyderabad", "secunderabad"),
    ("noida", "greater noida"),
)


def currency_for(country: str | None) -> str | None:
    return COUNTRY_CURRENCY.get((country or "").lower())


def location_names(location: str, country: str | None = None) -> set[str]:
    """Every name that should count as a match for the requested location."""
    loc = location.strip().lower()
    names = {loc}
    for part in loc.replace(",", " , ").split(","):
        part = part.strip()
        if part:
            names.add(part)
    for group in _CITY_GROUPS:
        if names & set(group):
            names.update(group)
    code = (country or "").lower()
    if loc in COUNTRY_NAMES.get(code, ()) or loc == code:
        names.update(COUNTRY_NAMES.get(code, ()))
    return {n for n in names if n}


def is_country_level(location: str, country: str | None) -> bool:
    loc = location.strip().lower()
    code = (country or "").lower()
    return loc == code or loc in COUNTRY_NAMES.get(code, ())
