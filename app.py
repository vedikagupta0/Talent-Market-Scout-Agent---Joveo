"""Streamlit UI for the Talent Market Scout Agent.

Run locally:  streamlit run app.py
The UI drives the same graph and Runner as the CLI. Each browser session has
its own thread id, so pauses resume on the right run.
"""

from __future__ import annotations

import html
import os
import uuid
from pathlib import Path

import streamlit as st


def _load_streamlit_secrets() -> None:
    """On Streamlit Cloud, keys live in st.secrets. Copy them into the environment."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(key, str(value))
    except Exception:  # noqa: BLE001  no secrets file locally is fine
        pass


_load_streamlit_secrets()

import logging  # noqa: E402

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402

from agent.analysis.fmt import money, pct  # noqa: E402
from agent.config import get_settings  # noqa: E402
from agent.progress import describe_update  # noqa: E402
from agent.runner import Runner, RunTimeout, Step  # noqa: E402
from agent.tools import set_clients_factory  # noqa: E402

log = logging.getLogger("talent_market_scout.app")

st.set_page_config(page_title="Talent Market Scout", page_icon="📋", layout="wide")

EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Backend Engineer, Pune"]
OUTLOOKS = ["Favourable", "Competitive", "Hard to fill"]
SIGNAL = {"Favourable": "#1F8A70", "Competitive": "#C7811B", "Hard to fill": "#B4372F"}
CONFIDENCE = {"High": "#1F8A70", "Medium": "#C7811B", "Low": "#9AA3B2"}
STYLE = (
    "<style>"
    + (Path(__file__).parent / "assets" / "style.css").read_text(encoding="utf-8")
    + "</style>"
)


def _e(text: object) -> str:
    return html.escape(str(text if text is not None else ""))


RUN_TIMEOUT_SECONDS = 600


@st.cache_resource
def get_runner() -> Runner:
    return Runner()


def _state() -> st.session_state:
    ss = st.session_state
    ss.setdefault("step", None)
    ss.setdefault("log", [])
    ss.setdefault("request", "")
    return ss


def _user() -> str:
    return (st.session_state.get("user") or "guest").strip() or "guest"


def _apply_settings(offline: bool, max_postings: int) -> None:
    """Settings are read from the environment; refresh cached clients when they change."""
    wanted = {"OFFLINE": "true" if offline else "false", "MAX_POSTINGS": str(max_postings)}
    if any(os.environ.get(k) != v for k, v in wanted.items()):
        os.environ.update(wanted)
        get_settings.cache_clear()
        set_clients_factory(None)
        # A fresh runner picks up the new settings, even after Streamlit reloads modules.
        get_runner.clear()


# Sidebar


def sidebar() -> tuple[bool, bool]:
    with st.sidebar:
        st.markdown("### Settings")
        approve = st.toggle("Review the search plan before searching", value=True)
        max_postings = st.slider("Most postings to analyse", 50, 250, 150, step=25)

        passcode = os.environ.get("APP_PASSCODE", "")
        live_allowed = True
        if passcode:
            entered = st.text_input("Passcode for live data", type="password")
            live_allowed = entered == passcode
            if not live_allowed:
                st.caption(
                    "Without the passcode the app runs on synthetic demo data, "
                    "so public visitors cannot spend the API quota."
                )
        mode = st.radio(
            "Data",
            ["Live job postings", "Offline demo (synthetic)"],
            index=0 if live_allowed else 1,
            disabled=not live_allowed,
        )
        offline = mode.startswith("Offline") or not live_allowed
        _apply_settings(offline, max_postings)

        st.text_input(
            "Your name",
            key="user",
            placeholder="optional",
            help="Remembers your usual country and currency, and compares each brief with "
            "your previous one for the same role.",
        )
        st.divider()
        if st.button("New search", width="stretch"):
            for key in ("step", "log", "request"):
                st.session_state.pop(key, None)
            st.rerun()
        st.caption(
            "LangGraph agent: clarifies the request, plans and runs the search, "
            "analyses postings in parallel batches and writes an evidence backed brief."
        )
    return approve, offline


# Running the graph


def drive(action, label: str) -> None:
    ss = _state()
    with st.status(label, expanded=True) as status:

        def hook(node: str, update: dict) -> None:
            line = describe_update(node, update)
            ss.log.append(line)
            status.write(line)

        try:
            step: Step = action(hook)
        except RunTimeout as exc:
            status.update(label="Timed out", state="error")
            st.error(f"{exc}. Try fewer postings in the sidebar.")
            return
        except Exception as exc:  # noqa: BLE001  show any failure instead of a stack trace
            log.exception("run failed")
            status.update(label="Something went wrong", state="error")
            ss.last_error = f"The run stopped unexpectedly: {type(exc).__name__}: {exc}"
            st.error(ss.last_error)
            return
        done = {"paused": "Waiting for your input", "done": "Brief ready", "failed": "Stopped"}
        status.update(
            label=done[step.status],
            state="error" if step.status == "failed" else "complete",
            expanded=False,
        )
    ss.step = step
    st.rerun()


def start(request: str, approve: bool) -> None:
    runner = get_runner()
    _state().log = []
    drive(
        lambda hook: runner.start(
            request,
            user=_user(),
            approve_plan=approve,
            thread_id=uuid.uuid4().hex[:12],
            on_update=hook,
            timeout_seconds=RUN_TIMEOUT_SECONDS,
        ),
        "Working on your request",
    )


def resume(value) -> None:
    st.session_state.pop("last_error", None)
    runner = get_runner()
    thread_id = _state().step.thread_id
    drive(
        lambda hook: runner.resume(
            thread_id, value, on_update=hook, timeout_seconds=RUN_TIMEOUT_SECONDS, user=_user()
        ),
        "Continuing",
    )


# Views


def request_form(approve: bool) -> None:
    ss = _state()
    st.markdown(
        "<div class='tms-ask'>Which role are you hiring for, and where?</div>"
        "<div class='tms-lede'>Get a market brief built from live job postings: demand, pay, "
        "the skills employers ask for, and how hard the role will be to fill. If the request "
        "is unclear, the agent asks first.</div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES, strict=True):
        if col.button(example, width="stretch"):
            ss.request = example
    with st.form("request_form"):
        text = st.text_input(
            "Role and location", value=ss.request, placeholder="Senior Data Analyst, Bangalore"
        )
        submitted = st.form_submit_button("Build market brief", type="primary")
    if submitted:
        if not text.strip():
            st.warning("Enter a role and a location.")
        else:
            ss.request = text.strip()
            start(ss.request, approve)


def clarify_view(pause: dict) -> None:
    st.markdown(f"#### A few details first (round {pause.get('round', 1)})")
    st.caption("Short answers are fine. Leave a box blank and the agent picks a sensible default.")
    with st.form("clarify_form"):
        answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(pause["questions"])]
        if st.form_submit_button("Continue", type="primary"):
            resume(answers)


def plan_view(pause: dict) -> None:
    plan = pause["plan"]
    st.markdown("#### Review the search plan")
    st.caption("Nothing has been searched yet. Approve, adjust, or cancel.")
    with st.form("plan_form"):
        titles = st.text_input(
            "Job titles to search (comma separated)", value=", ".join(plan["title_variants"])
        )
        c1, c2 = st.columns(2)
        location = c1.text_input("Location", value=plan["location"])
        days = c2.select_slider(
            "Posted within the last",
            options=[7, 14, 30],
            value=min([7, 14, 30], key=lambda d: abs(d - plan["max_days_old"])),
            format_func=lambda d: f"{d} days",
        )
        if plan.get("rationale"):
            st.caption(f"Why these titles: {plan['rationale']}")
        b1, b2 = st.columns([1, 5])
        go = b1.form_submit_button("Search", type="primary")
        cancel = b2.form_submit_button("Cancel")
    if cancel:
        resume({"action": "cancel"})
    elif go:
        edits = {}
        if titles.strip() != ", ".join(plan["title_variants"]):
            edits["title_variants"] = titles
        if location.strip() and location.strip() != plan["location"]:
            edits["location"] = location.strip()
        if days != plan["max_days_old"]:
            edits["max_days_old"] = days
        resume({"action": "edit", "plan": edits} if edits else {"action": "approve"})


def _skills_chart(stats) -> alt.Chart:
    data = pd.DataFrame(
        [{"Skill": s.skill, "Share": s.share, "Postings": s.count} for s in stats.skills[:10]]
    )
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=3, color="#2B59C3")
        .encode(
            x=alt.X("Share:Q", axis=alt.Axis(format="%", title="Share of relevant postings")),
            y=alt.Y("Skill:N", sort="-x", title=None),
            tooltip=["Skill", "Postings", alt.Tooltip("Share:Q", format=".0%")],
        )
        .properties(height=34 * len(data) + 20)
    )


def _pay_chart(salary) -> alt.Chart:
    rows = pd.DataFrame(
        [
            {
                "low": salary.low,
                "high": salary.high,
                "p25": salary.p25,
                "p75": salary.p75,
                "median": salary.median,
                "y": "Annual pay",
            }
        ]
    )
    axis = alt.Axis(title=f"Annual pay ({salary.currency})", format="~s", tickCount=5)
    pad = (salary.high - salary.low) * 0.08 or salary.median * 0.1
    scale = alt.Scale(domain=[max(0, salary.low - pad), salary.high + pad], nice=False)
    base = alt.Chart(rows).encode(y=alt.Y("y:N", title=None))
    whisker = base.mark_rule(color="#9CA3AF").encode(
        x=alt.X("low:Q", axis=axis, scale=scale), x2="high:Q"
    )
    box = base.mark_bar(size=26, color="#C9D6F2").encode(x="p25:Q", x2="p75:Q")
    median = base.mark_tick(color="#1B2A41", thickness=3, size=30).encode(x="median:Q")
    return (whisker + box + median).properties(height=110)


def brief_view(state: dict) -> None:
    brief = state["brief"]
    stats = state.get("stats")
    notes = brief.run_notes
    if notes.data_source != "live":
        st.markdown(
            "<div class='tms-offline'>Offline demo. Built from synthetic test postings, "
            "not real job data.</div>",
            unsafe_allow_html=True,
        )

    outlook = brief.outlook.label.value
    steps = "".join(
        f"<div class='tms-step{' on' if name == outlook else ''}'><div class='tms-bar' "
        f"style='background:{SIGNAL[name] if name == outlook else '#EEF1F5'}'></div>"
        f"<span>{name}</span></div>"
        for name in OUTLOOKS
    )
    st.markdown(
        f"<div class='tms-role'>Market brief for <b>{_e(brief.role)}</b> in "
        f"<b>{_e(brief.location)}</b></div>"
        f"<div class='tms-verdict'><div class='tms-verdict-label' style='color:{SIGNAL[outlook]}'>"
        f"{_e(outlook)}</div><div class='tms-scale'>{steps}</div>"
        f"<div class='tms-reason'>{_e(brief.outlook.reason)}</div></div>",
        unsafe_allow_html=True,
    )

    if stats is not None:
        sal = stats.salary
        has_median = bool(sal and sal.median)
        figures = [
            (stats.postings_relevant, "relevant postings"),
            (stats.employer_count, "hiring employers"),
            (pct(sal.disclosure_share) if sal else "0%", "of postings show pay"),
            (
                money(sal.median, sal.currency) if has_median else "n/a",
                "median annual pay" if has_median else "too little pay data",
            ),
        ]
        cells = "".join(
            f"<div class='tms-fig'><b>{_e(v)}</b><span>{_e(k)}</span></div>" for v, k in figures
        )
        st.markdown(f"<div class='tms-figures'>{cells}</div>", unsafe_allow_html=True)

    st.markdown(f"<div class='tms-summary'>{_e(brief.summary)}</div>", unsafe_allow_html=True)

    if brief.since_last:
        when = f" on {brief.since_last_date:%d %b}" if brief.since_last_date else ""
        items = "".join(f"<li>{_e(line)}</li>" for line in brief.since_last)
        st.markdown(
            f"<div class='tms-rec' style='margin:0 0 1.4rem 0'><h4 style='margin:0 0 0.3rem 0'>"
            f"Since your last brief{when}</h4><ul style='margin:0'>{items}</ul></div>",
            unsafe_allow_html=True,
        )

    tabs = st.tabs(["Insights", "Skills and pay", "Employers", "Evidence", "Run notes"])
    with tabs[0]:
        rows = "".join(
            f"<div class='tms-row'><div class='tms-dot' style='background:"
            f"{CONFIDENCE[i.confidence.value]}'></div>"
            f"<div class='tms-conf'>{i.confidence.value}</div>"
            f"<div class='tms-text'>{_e(i.text)}</div>"
            f"<div class='tms-count'>{i.posting_count} postings</div></div>"
            for i in brief.insights
        )
        rec = brief.recommendations
        if rec.salary_band:
            b = rec.salary_band
            band = (
                f"{money(b.low, b.currency)} to {money(b.high, b.currency)} a year "
                f"<span class='tms-note'>({_e(b.basis)})</span>"
            )
        else:
            band = (
                "<span class='tms-note'>Not enough postings disclose pay to suggest a band.</span>"
            )
        chips = "".join(f"<span class='tms-chip'>{_e(skill)}</span>" for skill in rec.top_skills)
        st.markdown(
            rows
            + "<div class='tms-rec'><h4 style='margin:0 0 0.4rem 0'>For the job ad</h4>"
            + f"<p>Title: <b>{_e(rec.job_title)}</b></p><p>Salary band: {band}</p>"
            + (f"<p>Lead with: {chips}</p>" if chips else "")
            + "</div><p class='tms-note' style='margin-top:0.8rem'>Confidence reflects the "
            "postings behind each finding: High is 40 or more, Medium 15 to 39, Low under 15.</p>",
            unsafe_allow_html=True,
        )
    with tabs[1]:
        left, right = st.columns(2)
        with left:
            st.markdown("**Most requested skills**")
            if stats is not None and stats.skills:
                st.altair_chart(_skills_chart(stats), width="stretch")
            else:
                st.info("No skills extracted.")
        with right:
            st.markdown("**Pay range**")
            sal = stats.salary if stats is not None else None
            if sal and sal.median and sal.p25 and sal.p75:
                st.altair_chart(_pay_chart(sal), width="stretch")
                st.caption(
                    f"Bar: middle 50%. Line: lowest to highest. Mark: median. "
                    f"From {sal.postings_with_pay} postings that disclose pay."
                )
            elif sal and sal.median:
                st.info(
                    f"Only {sal.postings_with_pay} postings disclose pay: "
                    f"{money(sal.low, sal.currency)} to {money(sal.high, sal.currency)}."
                )
            else:
                st.info("Too few postings disclose pay for a range.")
    with tabs[2]:
        direct = [e for e in (stats.employers if stats else []) if not e.is_agency][:10]
        if direct:
            data = pd.DataFrame([{"Employer": e.name, "Postings": e.count} for e in direct])
            st.altair_chart(
                alt.Chart(data)
                .mark_bar(cornerRadiusEnd=3, color="#5B6473")
                .encode(
                    x=alt.X("Postings:Q", title="Relevant postings"),
                    y=alt.Y("Employer:N", sort="-x", title=None),
                    tooltip=["Employer", "Postings"],
                )
                .properties(height=30 * len(data) + 20),
                width="stretch",
            )
            agencies = [e.name for e in (stats.employers if stats else []) if e.is_agency]
            if agencies:
                st.caption("Recruitment agencies, excluded above: " + ", ".join(agencies[:8]))
        else:
            st.info("No employer data.")
    with tabs[3]:
        rows = [
            {
                "Posted": e.posted,
                "Title": e.title,
                "Company": e.company,
                "Location": e.location,
                "Source": e.publisher or e.source,
                "Link": e.url,
            }
            for e in brief.evidence
        ]
        st.caption(f"All {len(rows)} relevant postings behind the numbers.")
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Link": st.column_config.LinkColumn("Link", display_text="open"),
                "Posted": st.column_config.DatetimeColumn(format="D MMM"),
            },
        )
    with tabs[4]:
        if notes.questions_and_answers:
            st.markdown("**Questions asked**")
            for qa in notes.questions_and_answers:
                st.markdown(f"- {qa.question} **{qa.answer}**")
        st.markdown(f"**Search passes:** {notes.fetch_attempts}")
        for window in notes.search_windows:
            st.markdown(f"- {window}")
        if notes.assumptions:
            st.markdown("**Assumptions**")
            for item in notes.assumptions:
                st.markdown(f"- {item}")
        if notes.errors:
            st.markdown("**Issues handled**")
            for item in notes.errors:
                st.markdown(f"- {item}")
        st.caption(
            f"Models used: {', '.join(notes.models_used) or 'none'}. "
            f"Data source: {notes.data_source}."
        )

    d1, d2, _ = st.columns([1, 1, 1])
    d1.download_button(
        "Download JSON",
        brief.model_dump_json(indent=2),
        file_name="market_brief.json",
        mime="application/json",
    )
    d2.download_button(
        "Download Markdown",
        state["brief_markdown"],
        file_name="market_brief.md",
        mime="text/markdown",
    )


def main() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    approve, _ = sidebar()
    st.markdown(
        "<div class='tms-brand'><b>Talent Market Scout</b>&nbsp; hiring market briefs from "
        "live job postings</div>",
        unsafe_allow_html=True,
    )
    ss = _state()
    step: Step | None = ss.step
    if step is None:
        request_form(approve)
    elif step.status == "paused":
        st.markdown(
            f"<div class='tms-role'>Request: <b>{_e(ss.request)}</b></div>", unsafe_allow_html=True
        )
        pause = step.pause or {}
        if pause.get("type") == "clarify":
            clarify_view(pause)
        else:
            plan_view(pause)
    elif step.status == "failed":
        st.error(step.error or "The run stopped.")
        if st.button("Try another request"):
            ss.step = None
            st.rerun()
    else:
        brief_view(step.state)
    if ss.get("last_error") and step is not None and step.status == "paused":
        st.error(ss.last_error)
    if ss.log:
        with st.expander("Agent steps"):
            for line in ss.log:
                st.markdown(f"- {line}")


main()
