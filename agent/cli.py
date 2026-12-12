"""Command line interface.

Usage
  python -m agent.cli "Data Analyst, Bangalore"
  python -m agent.cli "Engineer, Texas" --no-approve
  python -m agent.cli "Data Analyst, Bangalore" --offline
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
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


def save_brief(state: dict[str, Any], root: Path) -> Path:
    """Write brief.json, brief.md and the questions asked into a folder for this run."""
    brief = state["brief"]
    slug = re.sub(r"[^a-z0-9]+", "_", f"{brief.role} {brief.location}".lower()).strip("_")
    folder = root / f"{datetime.now():%Y%m%d_%H%M%S}_{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    questions = [qa.model_dump() for qa in state.get("clarifications", [])]
    (folder / "questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--no-approve", action="store_true", help="skip the plan approval pause")
    parser.add_argument("--offline", action="store_true", help="use recorded synthetic data")
    parser.add_argument("--out", default="runs", help="folder for saved briefs")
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
    if state.get("brief") is None:
        print("\nRun finished without a brief.")
        return 1
    folder = save_brief(state, Path(args.out))
    print("\n" + state["brief_markdown"].split("## Insights")[0].strip())
    print(f"\nBrief saved to {folder / 'brief.md'} and {folder / 'brief.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
