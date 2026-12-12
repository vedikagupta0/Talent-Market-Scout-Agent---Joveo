"""Check every board in the boards file and report which slugs work.

Usage: python scripts/check_boards.py [path/to/company_boards.yaml]
"""

from __future__ import annotations

import sys
from pathlib import Path

from agent.sources.boards import board_params, board_url, load_boards, normalise_board_payload
from agent.sources.errors import SourceError
from agent.sources.http import build_client, get_json

_INDIA_WORDS = (
    "india",
    "bangalore",
    "bengaluru",
    "hyderabad",
    "pune",
    "mumbai",
    "chennai",
    "gurgaon",
    "gurugram",
    "noida",
    "delhi",
    "kolkata",
    "ahmedabad",
)


def _in_india(location: str | None) -> bool:
    text = (location or "").lower()
    return any(word in text for word in _INDIA_WORDS)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/company_boards.yaml")
    boards = load_boards(path)
    client = build_client()
    bad = 0
    for board in boards:
        try:
            payload = get_json(
                client,
                board_url(board),
                source=board.slug,
                params=board_params(board),
                max_attempts=2,
            )
        except SourceError as exc:
            bad += 1
            print(f"FAIL  {board.ats:10} {board.slug:20} {exc.message}")
            continue
        postings = normalise_board_payload(payload, board)
        india = sum(1 for p in postings if _in_india(p.location))
        print(f"ok    {board.ats:10} {board.slug:20} {len(postings):5} open, {india:4} in India")
    print(f"\n{len(boards) - bad} of {len(boards)} boards reachable")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
