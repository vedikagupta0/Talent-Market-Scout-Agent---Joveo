"""One line descriptions of graph progress, shared by the CLI and the UI."""

from __future__ import annotations

from typing import Any

LABELS = {
    "intake": "Reading the request",
    "clarify": "Answers received",
    "plan": "Planning the search",
    "approve_plan": "Plan approved",
    "start_fetch": "Starting a search pass",
    "fetch_agent": "Choosing searches",
    "tools": "Searching job postings",
    "screen": "Screening postings",
    "broaden": "Too few postings, widening the search",
    "analyse_batch": "Analysing postings",
    "aggregate": "Computing market statistics",
    "write_brief": "Writing the brief",
    "render": "Formatting the brief",
}


def describe_update(node: str, update: dict[str, Any]) -> str:
    label = LABELS.get(node, node)
    detail = ""
    if node == "intake":
        req = update.get("request")
        if req is not None and update.get("is_clear"):
            detail = f"{req.role} in {req.location}"
        elif req is not None:
            detail = "needs clarification"
    elif node == "screen":
        detail = (update.get("search_windows") or [""])[-1]
    elif node in ("plan", "broaden") and update.get("search_plan") is not None:
        plan = update["search_plan"]
        detail = (
            f"{', '.join(plan.title_variants)} in {plan.location}, last {plan.max_days_old} days"
        )
    elif node == "start_fetch":
        detail = f"pass {update.get('fetch_attempts', 1)}"
    elif node == "analyse_batch":
        result = (update.get("batch_results") or [None])[0]
        if result is not None:
            detail = (
                f"batch {result.batch_index + 1}: {len(result.extractions)} of "
                f"{len(result.posting_ids)} labelled" + (", failed" if result.error else "")
            )
    elif node == "aggregate" and update.get("outlook_label") is not None:
        detail = f"outlook {update['outlook_label'].value}"
    return f"{label}: {detail}" if detail else label
