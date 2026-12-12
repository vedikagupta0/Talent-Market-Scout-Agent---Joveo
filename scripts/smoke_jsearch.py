"""One live JSearch call (1 credit) to confirm the key and the response shape.

Usage: python scripts/smoke_jsearch.py "Data Analyst" "Bangalore" in
"""

from __future__ import annotations

import sys
from collections import Counter

from agent.config import get_settings
from agent.sources.errors import SourceError
from agent.tools import build_clients


def main() -> int:
    defaults = ["Data Analyst", "Bangalore", "in"]
    args = sys.argv[1:4]
    title, location, country = args + defaults[len(args) :]
    settings = get_settings()
    if settings.offline:
        print("OFFLINE=true in .env, set it to false for a live check")
        return 1
    client = build_clients(settings).jsearch
    try:
        result = client.search(
            title=title, location=location, country=country, days=7, pages=1, run_id="smoke"
        )
    except SourceError as exc:
        print(f"FAILED: {exc}")
        return 1
    postings = result.postings
    print(
        f"query: {result.query}  credits used: {result.credits_used}  cached: {result.from_cache}"
    )
    print(f"postings: {len(postings)}")
    print(f"with disclosed pay: {sum(p.has_disclosed_pay for p in postings)}")
    print(f"pay periods: {dict(Counter(p.salary_period_raw for p in postings))}")
    print(f"dated: {sum(p.created is not None for p in postings)}")
    print(f"publishers: {dict(Counter(p.publisher for p in postings))}")
    for p in postings[:5]:
        print(
            f"  {p.title} | {p.company} | {p.location} | {p.created} | "
            f"{p.salary_min}-{p.salary_max} {p.currency} {p.salary_period_raw}"
        )
    print(f"monthly credits used so far: {client.budget.used_this_month()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
