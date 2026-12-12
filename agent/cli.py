"""Command line interface.

Usage
  python -m agent.cli "Data Analyst, Bangalore"
  python -m agent.cli "Engineer, Texas" --no-approve
  python -m agent.cli "Data Analyst, Bangalore" --offline
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from agent.logging_setup import setup_logging


def _ask(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def _on_update(node: str, update: dict[str, Any]) -> None:
    detail = ""
    if node == "intake":
        req = update.get("request")
        if req is not None:
            detail = f"role={req.role!r} location={req.location!r} clear={update.get('is_clear')}"
    elif node == "screen":
        detail = (update.get("search_windows") or [""])[-1]
    elif node == "tools":
        detail = "; ".join(
            m.content.splitlines()[0] + " -> " + m.content.splitlines()[1]
            for m in update.get("messages", [])
            if "\n" in m.content
        )
    elif node in ("plan", "broaden") and update.get("search_plan") is not None:
        plan = update["search_plan"]
        detail = f"titles={plan.title_variants} days={plan.max_days_old}"
    print(f"  [{node}] {detail}".rstrip())


def _answer_clarify(pause: dict[str, Any]) -> list[str]:
    print("\nThe agent needs a few details:")
    answers = []
    for question in pause["questions"]:
        answers.append(_ask(f"  {question}\n  > "))
    return answers


def _answer_plan(pause: dict[str, Any]) -> dict[str, Any]:
    plan = pause["plan"]
    print("\nSearch plan:")
    print(f"  titles:   {', '.join(plan['title_variants'])}")
    print(f"  location: {plan['location']} ({plan['country']})")
    print(f"  window:   last {plan['max_days_old']} days, about {plan['target_postings']} postings")
    if plan.get("rationale"):
        print(f"  why:      {plan['rationale']}")
    choice = _ask("Approve [a], edit [e] or cancel [c]? ").strip().lower() or "a"
    if choice.startswith("c"):
        return {"action": "cancel"}
    if choice.startswith("e"):
        edits: dict[str, Any] = {}
        titles = _ask("  Titles, comma separated (blank keeps): ").strip()
        days = _ask("  Days back (blank keeps): ").strip()
        if titles:
            edits["title_variants"] = titles
        if days.isdigit():
            edits["max_days_old"] = int(days)
        return {"action": "edit", "plan": edits}
    return {"action": "approve"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--no-approve", action="store_true", help="skip the plan approval pause")
    parser.add_argument("--offline", action="store_true", help="use recorded synthetic data")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    if args.offline:
        os.environ["OFFLINE"] = "true"
    setup_logging("INFO" if args.verbose else "WARNING")

    from agent.runner import Runner

    request = args.request or _ask("Hiring request (role and location): ")
    runner = Runner()
    step = runner.start(request, approve_plan=not args.no_approve, on_update=_on_update)
    while step.status == "paused":
        pause = step.pause or {}
        answer = _answer_clarify(pause) if pause.get("type") == "clarify" else _answer_plan(pause)
        step = runner.resume(step.thread_id, answer, on_update=_on_update)

    if step.status == "failed":
        print(f"\nStopped: {step.error}")
        return 1
    state = step.state
    print(
        f"\nRun finished: {len(state.get('candidate_ids', []))} postings ready for analysis "
        f"after {state.get('fetch_attempts', 0)} search pass(es)."
    )
    for line in state.get("search_windows", []):
        print(f"  {line}")
    for error in state.get("errors", []):
        print(f"  error: {error}")
    if step.state.get("assumptions"):
        print("Assumptions: " + "; ".join(step.state["assumptions"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
