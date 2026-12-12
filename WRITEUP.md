# Talent Market Scout Agent: write-up

## Architecture

One LangGraph `StateGraph` with fourteen nodes, each doing one job and returning a partial update to a typed state (`agent/state.py`). The key decision is **a hard split between judgement and arithmetic**: the LLM spots ambiguity, plans titles, chooses tool calls, labels postings and words findings; Python computes every number, confidence tag and the outlook. The models the LLM fills have no numeric fields, and a final check rejects any number in the prose that is not in the computed facts. Every figure therefore traces to postings the brief lists.

Routing lives in the graph. Two conditional edges carry the decisions: *request clear?* after intake, and *enough postings?* after screening, which also fans out analysis batches through the Send API, each sized to a free tier model's per minute token limit. Python double checks model decisions that drive routing: a "clear" request with no role is not clear, and a broadened plan that does not widen is widened by rule. A reducer deduplicates postings by id and by title, company and location.

Every external call is treated as fallible. Job APIs retry on 429 and 5xx, stop on a bad key, and turn failures into notes. The LLM pool rotates across five free models, paces itself to each model's limits, and corrects malformed output once. If the model is down, planning and broadening fall back to rules, fetching searches every title directly, and the brief is written from the facts.

## Human in the loop

Two `interrupt()` pauses, with a checkpointer (in memory, or SQLite so runs survive a restart) keyed by thread id.

1. **Clarify.** When the role or location is ambiguous ("Engineer", "Texas"), `clarify` interrupts with 1 to 3 questions offering concrete options. The caller resumes with `Command(resume=answers)` on the same thread; answers join the state and intake runs again. Blank answers become recorded defaults. After two rounds the run proceeds, or ends cleanly if the role or location is still missing.
2. **Approve the plan.** An optional pause shows titles, location and window before any credits are spent: approve, edit (validated) or cancel.

The CLI and the Streamlit app share one `Runner`, so pauses behave the same in both. A LangGraph Store remembers each user's country and currency and compares each brief with their previous one.

## Failure modes

- **The outlook measures demand, not supply.** "Hard to fill" for Bangalore rests on 44 postings in a week with 56% senior roles: a proxy, not measured scarcity.
- **Pay is thin outside the US.** One of 44 Bangalore postings disclosed pay. The brief says so instead of inventing a band.
- **Skill shares are understated.** To fit token limits the model reads about 1,200 characters per posting, centred on the requirements, and misses skills mentioned elsewhere.
- **The title screen is blunt.** A word match keeps "Business Analyst (Data Analysis)" and drops "MIS Executive"; the relevance check fixes only the first kind of error.
- **Adjectives are unchecked.** Numbers are verified, but "strong demand outpacing qualified candidates" is judgement the data does not support.
- **Model variety.** Free models label postings slightly differently, so a rerun can move a skill share by a few points.
- **Adzuna was not usable.** New keys get 25 test calls, so JSearch replaced it, inheriting Google for Jobs' coverage and its stale or duplicate listings.

## What's next

- **Supply data** (candidates or applicants per posting) to make the outlook a real balance.
- **Pay estimates** where postings are silent, kept separate from disclosed pay.
- **Location comparison and weekly trends** from scheduled runs.
- **An evaluation set** of labelled postings to measure extraction and choose the best model per task.
