import pytest

from agent.llm.errors import AllModelsFailed
from agent.llm.pool import set_pool_factory
from agent.runner import Runner
from agent.tools import set_clients_factory
from tests.fakes import FakePool, install_fake_clients

CLEAR = {
    "request": {"role": "Data Analyst", "location": "Bangalore", "country": "in"},
    "is_clear": True,
    "questions": [],
    "assumptions": ["Corrected 'Banglore' to Bengaluru"],
}
AMBIGUOUS = {
    "request": {"role": None, "location": "Texas", "country": "us"},
    "is_clear": False,
    "questions": ["Which kind of engineer?", "Whole state or a city?"],
}
RESOLVED = {
    "request": {"role": "Software Engineer", "location": "Austin", "country": "us"},
    "is_clear": True,
}
PLAN = {
    "title_variants": ["Data Analyst", "Business Data Analyst"],
    "location": "Bengaluru",
    "country": "in",
    "max_days_old": 7,
    "target_postings": 5000,
}


@pytest.fixture
def fake(request):
    pool = FakePool()
    set_pool_factory(lambda: pool)
    install_fake_clients()  # no tool calls scripted: the fetch agent falls back to direct search
    yield pool
    set_pool_factory(None)
    set_clients_factory(None)


def test_clear_request_skips_the_pause(fake):
    fake.scripts["IntakeAssessment"] = [CLEAR]
    fake.scripts["SearchPlan"] = [PLAN]
    step = Runner().start("Data Analyst, Banglore", approve_plan=False)
    assert step.status == "done"
    state = step.state
    assert state["is_clear"] and not state.get("clarifications")
    assert state["request"].currency == "INR"
    assert "Pay reported in INR, the local currency." in state["assumptions"]
    plan = state["search_plan"]
    assert plan.location == "Bangalore"  # the request wins over the model's spelling
    assert plan.target_postings == 250  # clamped to MAX_POSTINGS


def test_ambiguous_request_pauses_and_resumes_on_the_same_thread(fake):
    fake.scripts["IntakeAssessment"] = [AMBIGUOUS, RESOLVED]
    fake.scripts["SearchPlan"] = [
        {**PLAN, "title_variants": ["Software Engineer"], "location": "Austin", "country": "us"}
    ]
    runner = Runner()
    step = runner.start("Engineer, Texas", approve_plan=False)
    assert step.status == "paused"
    assert step.pause == {
        "type": "clarify",
        "round": 1,
        "questions": ["Which kind of engineer?", "Whole state or a city?"],
    }
    assert runner.is_paused(step.thread_id)

    done = runner.resume(step.thread_id, ["Software", "Austin"])
    assert done.status == "done" and done.thread_id == step.thread_id
    qa = done.state["clarifications"]
    assert [(q.question, q.answer) for q in qa] == [
        ("Which kind of engineer?", "Software"),
        ("Whole state or a city?", "Austin"),
    ]
    assert done.state["request"].role == "Software Engineer"
    intake_prompt = [c for c in fake.calls if c[0] == "intake"]
    assert len(intake_prompt) == 2


def test_answers_can_be_a_dict_or_single_string_and_blanks_are_marked(fake):
    fake.scripts["IntakeAssessment"] = [AMBIGUOUS, RESOLVED]
    fake.scripts["SearchPlan"] = [PLAN]
    runner = Runner()
    step = runner.start("Engineer, Texas", approve_plan=False)
    done = runner.resume(step.thread_id, {"Which kind of engineer?": "civil"})
    answers = [q.answer for q in done.state["clarifications"]]
    assert answers == ["civil", "(no answer)"]


def test_clarification_is_capped_then_forced(fake):
    fake.scripts["IntakeAssessment"] = [AMBIGUOUS, AMBIGUOUS, AMBIGUOUS]
    runner = Runner()
    step = runner.start("Engineer", approve_plan=False)
    step = runner.resume(step.thread_id, "idk")
    assert step.status == "paused" and step.pause["round"] == 2
    step = runner.resume(step.thread_id, "whatever")
    # Third intake is the final round; the role is still missing, so the run stops cleanly.
    assert step.status == "failed"
    assert "no clear role" in step.error


def test_unclear_without_questions_gets_a_fallback_question(fake):
    fake.scripts["IntakeAssessment"] = [{**AMBIGUOUS, "questions": []}]
    step = Runner().start("???", approve_plan=False)
    assert step.pause["questions"] == [
        "Which role are you hiring for, and in which city or country?"
    ]


def test_model_saying_clear_without_role_is_not_trusted(fake):
    fake.scripts["IntakeAssessment"] = [{**AMBIGUOUS, "is_clear": True, "questions": []}]
    step = Runner().start("Texas", approve_plan=False)
    assert step.status == "paused"


def test_intake_llm_outage_ends_cleanly(fake):
    fake.scripts["IntakeAssessment"] = [AllModelsFailed("intake", ["groq: rate_limit"])]
    step = Runner().start("Data Analyst, Bangalore", approve_plan=False)
    assert step.status == "failed" and "Could not read the request" in step.error


def test_plan_llm_outage_uses_default_plan(fake):
    fake.scripts["IntakeAssessment"] = [CLEAR]
    fake.scripts["SearchPlan"] = [AllModelsFailed("plan", ["x"])]
    step = Runner().start("Data Analyst, Bangalore", approve_plan=False)
    assert step.status == "done"
    assert step.state["search_plan"].title_variants == ["Data Analyst"]
    assert "default plan" in step.state["errors"][0]


def test_resume_on_a_finished_run_is_rejected(fake):
    fake.scripts["IntakeAssessment"] = [CLEAR]
    fake.scripts["SearchPlan"] = [PLAN]
    runner = Runner()
    step = runner.start("Data Analyst, Bangalore", approve_plan=False)
    with pytest.raises(ValueError, match="not waiting"):
        runner.resume(step.thread_id, "again")


def _to_approval(fake):
    fake.scripts["IntakeAssessment"] = [CLEAR]
    fake.scripts["SearchPlan"] = [PLAN]
    runner = Runner()
    step = runner.start("Data Analyst, Bangalore", approve_plan=True)
    assert step.status == "paused" and step.pause["type"] == "approve_plan"
    assert step.pause["plan"]["title_variants"] == ["Data Analyst", "Business Data Analyst"]
    return runner, step


def test_plan_approval_approve(fake):
    runner, step = _to_approval(fake)
    done = runner.resume(step.thread_id, {"action": "approve"})
    assert done.status == "done" and done.state["plan_approved"]


def test_plan_approval_edit_is_validated_and_clamped(fake):
    runner, step = _to_approval(fake)
    done = runner.resume(
        step.thread_id,
        {
            "action": "edit",
            "plan": {"title_variants": "BI Analyst, MIS Analyst", "max_days_old": 14},
        },
    )
    plan = done.state["search_plan"]
    assert plan.title_variants == ["Data Analyst", "BI Analyst", "MIS Analyst"]
    assert plan.max_days_old == 14
    assert any("edited by the user" in a for a in done.state["assumptions"])


def test_plan_approval_bad_edit_keeps_plan(fake):
    runner, step = _to_approval(fake)
    done = runner.resume(step.thread_id, {"action": "edit", "plan": {"title_variants": []}})
    assert done.state["search_plan"].title_variants == ["Data Analyst", "Business Data Analyst"]
    assert any("Plan edit ignored" in a for a in done.state["assumptions"])


def test_plan_approval_cancel(fake):
    runner, step = _to_approval(fake)
    done = runner.resume(step.thread_id, "cancel")
    assert done.status == "failed" and "cancelled" in done.error
