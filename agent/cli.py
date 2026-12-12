"""Command line interface.

Usage
  python -m agent.cli "Data Analyst, Bangalore"
  python -m agent.cli "Engineer, Texas" --answers "software; Austin" --yes
  python -m agent.cli "Data Analyst, Bangalore" --offline --no-approve
  python -m agent.cli "Data Analyst, Bangalore" --save-to samples/clear_request

Options
  --no-approve     skip the plan approval pause
  --yes            approve the plan automatically, but still show it
  --answers        answers to clarifying questions, separated by ';', used in order
  --offline        use recorded synthetic data instead of live job APIs
  --max-postings   cap on postings analysed (default from MAX_POSTINGS)
  --timeout        stop the run after this many seconds (default 600)
  --out            folder for timestamped run folders (default runs)
  --save-to        exact folder for this run's files, e.g. for samples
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
    elif node in ("plan", "broaden") and update.get("search_plan") is not None:
        plan = update["search_plan"]
        detail = f"titles={plan.title_variants} days={plan.max_days_old} at {plan.location}"
    elif node == "analyse_batch":
        result = (update.get("batch_results") or [None])[0]
        if result is not None:
            detail = (
                f"batch {result.batch_index + 1}: {len(result.extractions)} of "
                f"{len(result.posting_ids)} labelled" + (" (failed)" if result.error else "")
            )
    elif node == "aggregate" and update.get("outlook_label") is not None:
        detail = f"outlook={update['outlook_label'].value}"
    print(f"  [{node}] {detail}".rstrip(), flush=True)


class Answerer:
    """Answers pauses from --answers first, then interactively."""

    def __init__(self, preset: list[str], auto_approve: bool) -> None:
        self.preset = list(preset)
        self.auto_approve = auto_approve

    def clarify(self, pause: dict[str, Any]) -> list[str]:
        print("\nThe agent needs a few details:")
        answers = []
        for question in pause["questions"]:
            if self.preset:
                answer = self.preset.pop(0)
                print(f"  {question}\n  > {answer}")
            else:
                answer = _ask(f"  {question}\n  > ")
            answers.append(answer)
        return answers

    def plan(self, pause: dict[str, Any]) -> dict[str, Any]:
        plan = pause["plan"]
        print("\nSearch plan:")
        print(f"  titles:   {', '.join(plan['title_variants'])}")
        print(f"  location: {plan['location']} ({plan['country']})")
        print(
            f"  window:   last {plan['max_days_old']} days, about "
            f"{plan['target_postings']} postings"
        )
        if plan.get("rationale"):
            print(f"  why:      {plan['rationale']}")
        if self.auto_approve:
            print("Approved automatically (--yes).")
            return {"action": "approve"}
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


def save_brief(state: dict[str, Any], *, root: Path, exact: Path | None = None) -> Path:
    """Write brief.json, brief.md and questions.json for this run."""
    brief = state["brief"]
    if exact is not None:
        folder = exact
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", f"{brief.role} {brief.location}".lower()).strip("_")
        folder = root / f"{datetime.now():%Y%m%d_%H%M%S}_{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    questions = {
        "request": state.get("raw_request"),
        "questions_and_answers": [qa.model_dump() for qa in state.get("clarifications", [])],
    }
    (folder / "questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
    return folder


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--no-approve", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--answers", default="")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-postings", type=int)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--out", default="runs")
    parser.add_argument("--save-to")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Settings are read lazily, so these take effect for this run.
    if args.offline:
        os.environ["OFFLINE"] = "true"
    if args.max_postings:
        os.environ["MAX_POSTINGS"] = str(max(10, args.max_postings))
    setup_logging("INFO" if args.verbose else "WARNING")

    from agent.config import get_settings
    from agent.runner import Runner, RunTimeout

    get_settings.cache_clear()
    request = args.request or _ask("Hiring request (role and location): ")
    answerer = Answerer([a.strip() for a in args.answers.split(";") if a.strip()], args.yes)
    runner = Runner()
    try:
        step = runner.start(
            request,
            approve_plan=not args.no_approve,
            on_update=_on_update,
            timeout_seconds=args.timeout,
        )
        while step.status == "paused":
            pause = step.pause or {}
            answer = (
                answerer.clarify(pause) if pause.get("type") == "clarify" else answerer.plan(pause)
            )
            step = runner.resume(
                step.thread_id, answer, on_update=_on_update, timeout_seconds=args.timeout
            )
    except RunTimeout as exc:
        print(f"\nStopped: {exc}. Try a smaller --max-postings or a longer --timeout.")
        return 2
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 130

    if step.status == "failed":
        print(f"\nStopped: {step.error}")
        return 1
    state = step.state
    if state.get("brief") is None:
        print("\nRun finished without a brief.")
        return 1
    folder = save_brief(
        state, root=Path(args.out), exact=Path(args.save_to) if args.save_to else None
    )
    print("\n" + state["brief_markdown"].split("## Insights")[0].strip())
    print(f"\nBrief saved to {folder / 'brief.md'} and {folder / 'brief.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
