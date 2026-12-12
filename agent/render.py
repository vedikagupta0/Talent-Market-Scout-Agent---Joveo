"""Render a market brief as Markdown for people to read."""

from __future__ import annotations

from agent.analysis.fmt import money, pct
from agent.schemas import MarketBrief, MarketStats

EVIDENCE_ROWS = 25
_BADGE = {"Favourable": "🟢", "Competitive": "🟠", "Hard to fill": "🔴"}


def _cell(text: object) -> str:
    return str(text if text is not None else "").replace("|", "/").replace("\n", " ")


def brief_to_markdown(brief: MarketBrief, stats: MarketStats | None = None) -> str:
    lines: list[str] = []
    add = lines.append
    add(f"# Talent market brief: {brief.role}, {brief.location}")
    add("")
    if brief.run_notes.data_source != "live":
        add(
            "> **OFFLINE DEMO.** Built from synthetic test postings, not real job data. "
            "Every employer and link below is invented. Run without `--offline` for a real brief."
        )
        add("")
    add(
        f"_Generated {brief.generated_at:%d %b %Y %H:%M} UTC from "
        f"{brief.run_notes.postings_analysed} analysed job postings._"
    )
    add("")
    add("## Summary")
    add("")
    add(brief.summary)
    add("")
    if brief.since_last:
        when = f" ({brief.since_last_date:%d %b %Y})" if brief.since_last_date else ""
        add(f"## Since your last brief{when}")
        add("")
        for line in brief.since_last:
            add(f"- {line}")
        add("")
    badge = _BADGE.get(brief.outlook.label.value, "")
    add(f"## Hiring outlook: {badge} {brief.outlook.label.value}".replace("  ", " "))
    add("")
    add(brief.outlook.reason)
    add("")

    add("## Insights")
    add("")
    add("| Insight | Confidence | Postings |")
    add("| --- | --- | --- |")
    for insight in brief.insights:
        add(f"| {_cell(insight.text)} | {insight.confidence.value} | {insight.posting_count} |")
    add("")
    add(
        "Confidence: High = 40 or more postings behind the finding, Medium = 15 to 39, "
        "Low = fewer than 15. Pay confidence drops a level when many pay periods were inferred "
        "or the range is very wide."
    )
    add("")

    rec = brief.recommendations
    add("## Recommendations")
    add("")
    add(f"- **Job title:** {rec.job_title}")
    if rec.salary_band:
        band = rec.salary_band
        add(
            f"- **Salary band:** {money(band.low, band.currency)} to "
            f"{money(band.high, band.currency)} a year ({band.basis})"
        )
    else:
        add("- **Salary band:** not enough postings disclose pay to recommend a band")
    if rec.top_skills:
        add(f"- **Lead the job description with:** {', '.join(rec.top_skills)}")
    add("")

    if stats is not None:
        add("## Market snapshot")
        add("")
        add(
            f"- Postings: {stats.postings_fetched} fetched, {stats.postings_analysed} analysed, "
            f"{stats.postings_relevant} relevant"
        )
        recency = stats.recency
        if stats.postings_relevant:
            add(
                f"- Posted in the last 7 days: {recency.last_7_days}; last 30 days: "
                f"{recency.last_30_days}"
            )
        if stats.salary is not None:
            sal = stats.salary
            add(
                f"- Pay disclosed: {sal.postings_with_pay} of {sal.postings_total} "
                f"({pct(sal.disclosure_share)})"
                + (f"; {sal.converted_count} converted to annual" if sal.converted_count else "")
                + (
                    f"; {sal.other_currency_excluded} in other currencies left out"
                    if sal.other_currency_excluded
                    else ""
                )
                + (
                    f"; {sal.ambiguous_count} ambiguous values left out"
                    if sal.ambiguous_count
                    else ""
                )
            )
        add("")
        if stats.skills:
            add("| Skill | Postings | Share |")
            add("| --- | --- | --- |")
            for skill in stats.skills[:10]:
                add(f"| {_cell(skill.skill)} | {skill.count} | {pct(skill.share)} |")
            add("")
        direct = [e for e in stats.employers if not e.is_agency][:8]
        if direct:
            add("**Top hiring employers:** " + ", ".join(f"{e.name} ({e.count})" for e in direct))
            add("")

    notes = brief.run_notes
    add("## Run notes")
    add("")
    if notes.questions_and_answers:
        add("**Questions asked**")
        add("")
        for qa in notes.questions_and_answers:
            add(f"- {qa.question} **{qa.answer}**")
        add("")
    add(f"- Data source: {notes.data_source}")
    add(f"- Search passes: {notes.fetch_attempts}")
    for window in notes.search_windows:
        add(f"  - {window}")
    if notes.assumptions:
        add("- Assumptions:")
        for item in notes.assumptions:
            add(f"  - {item}")
    if notes.errors:
        add("- Issues handled during the run:")
        for item in notes.errors:
            add(f"  - {item}")
    if notes.models_used:
        add(f"- Models used: {', '.join(notes.models_used)}")
    add("")

    if brief.evidence:
        add("## Evidence")
        add("")
        shown = brief.evidence[:EVIDENCE_ROWS]
        if brief.run_notes.data_source != "live":
            add("_Synthetic postings from the offline test data._")
            add("")
        add(
            f"Newest {len(shown)} of {len(brief.evidence)} relevant postings. "
            "The JSON brief lists all of them with the ids each insight cites."
        )
        add("")
        add("| Posted | Title | Company | Location | Source |")
        add("| --- | --- | --- | --- | --- |")
        for e in shown:
            title = f"[{_cell(e.title)}]({e.url})" if e.url else _cell(e.title)
            posted = f"{e.posted:%d %b}" if e.posted else ""
            add(
                f"| {posted} | {title} | {_cell(e.company)} | {_cell(e.location)} | "
                f"{_cell(e.publisher or e.source)} |"
            )
        add("")
    return "\n".join(lines)
