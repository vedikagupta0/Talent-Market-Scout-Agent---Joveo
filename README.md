# Talent Market Scout Agent

A LangGraph agent that turns a hiring request such as *"Data Analyst, Bangalore"* into an evidence backed talent market brief: how many jobs are open, what they pay, which skills employers want, and how hard the role will be to hire. It asks when the request is unclear, searches live job postings, analyses them in parallel batches, and cites the postings behind every number.

![Market brief in the web app](docs/images/brief.png)

| | |
| --- | --- |
| ![Clarifying questions for "Engineer, Texas"](docs/images/clarify.png) | ![Search plan review](docs/images/plan.png) |
| ![Skills and pay](docs/images/skills_pay.png) | ![Evidence table](docs/images/evidence.png) |
| ![Settings: plan review, posting limit, live or offline data, memory](docs/images/settings.png) | |

## What it does

1. **Reads the request** and decides whether it is clear. "Engineer" or "Texas" are not, so the graph **pauses** and asks 1 to 3 targeted questions, then resumes from the same point with the answers.
2. **Plans the search**: title variants, location, a 7 day window and a target size. A second, optional **pause** lets the user approve or edit the plan before any API credits are spent.
3. **Gathers postings** through tool calling. The model decides which tools to call and with which titles; Python pins every call to the approved plan, removes duplicates and screens out old or off title postings.
4. **Broadens the search** when there are too few relevant postings (window 7, then 14, then 30 days, more titles, then a wider area), **at most twice**, then continues and says so in the brief.
5. **Analyses postings in parallel batches** sized to a token budget and fanned out with the Send API. The model labels relevance, skills, seniority and work mode; it never produces numbers.
6. **Computes every figure in Python**: relevant postings, recency, top employers, pay median and middle 50% (converted to annual, in one currency), skills counted once per posting with spelling variants merged.
7. **Writes the brief** as Pydantic models, rendered to JSON and Markdown. A number check rejects any number in the prose that is not in the computed facts.
8. **Remembers** the user's usual country and currency, and compares each brief with their previous one for the same role and place.

## Architecture

```mermaid
flowchart TD
    S([start]) --> intake
    intake -- clear --> plan
    intake -- unclear --> clarify[/clarify: pause for answers/]
    clarify --> intake
    intake -- cannot continue --> E([end])
    plan --> approve[/approve_plan: optional pause/]
    approve -- cancelled --> E
    approve --> start_fetch --> fetch_agent
    fetch_agent -- tool calls --> tools[tools: search_job_postings, search_company_boards]
    tools --> fetch_agent
    fetch_agent -- done --> screen
    screen -- too few, retries left --> broaden --> start_fetch
    screen -- enough, or retries used --> batches{{analyse_batch x N via Send}}
    batches --> aggregate --> write_brief --> render --> remember --> E
```

The same diagram, generated from the compiled graph, is in [`docs/graph.mmd`](docs/graph.mmd) (`python scripts/export_graph.py`).

| Node | Job | LLM? |
| --- | --- | --- |
| `intake` | Parse the request, decide if it is clear. Python double checks the verdict and fills defaults. | Yes |
| `clarify` | `interrupt()` with the questions; resumed with `Command(resume=answers)` | No |
| `plan` | Title variants, window and size, clamped to the request and budget | Yes |
| `approve_plan` | Optional `interrupt()`: approve, edit or cancel the plan | No |
| `start_fetch` | Reset the agent's conversation for a new search pass | No |
| `fetch_agent` and `tools` | Tool calling loop over the job sources, capped at 3 turns | Yes |
| `screen` | Date window, title screen, newest first, cap at `MAX_POSTINGS` | No |
| `broaden` | Wider plan; Python guarantees the window grows and the country stays | Yes |
| `analyse_batch` | Label one batch of postings; split in half if too large | Yes |
| `aggregate` | All statistics, insight drafts, confidence and outlook | No |
| `write_brief` | Summary and wording, then the number check | Yes |
| `render`, `remember` | Markdown output; save snapshot and preferences | No |

**Two routing decisions**, both conditional edges: *request clear?* (`route_after_intake`) and *enough postings?* (`after_screen`, which also fans out the batches). **State** is a typed `TypedDict` (`agent/state.py`) whose docstring explains every field; merged fields use reducers, for example postings are deduplicated by id and by title, company and location.

### Where the numbers come from

The LLM never writes a number into the brief. It labels postings and words the findings; Python computes every count, share and salary and fixes each insight's confidence and evidence before the model sees it. The writer may only repeat numbers it was given: if it adds one, it gets one rewrite, then the brief falls back to the plain facts. Each insight carries the ids of the postings behind it, and the brief lists every posting with its link.

**Confidence**, by the number of postings behind a finding:

| Tag | Rule |
| --- | --- |
| High | 40 or more postings |
| Medium | 15 to 39 postings |
| Low | fewer than 15 |

Pay confidence drops one level when more than 30% of pay periods were inferred from the size of the number, and again when the top of the middle 50% is more than 2.5 times the bottom.

**Hiring outlook**, from demand signals in the postings:

| Outlook | Rule |
| --- | --- |
| Hard to fill | 40 or more relevant postings in the last 7 days and at least 40% senior or lead roles |
| Competitive | 40 or more a week, or 15 or more a week from 20 or more employers; also the neutral answer when there are fewer than 15 relevant postings in total |
| Favourable | fewer than 15 relevant postings a week |

## Data sources

| Source | Use | Notes |
| --- | --- | --- |
| [JSearch](https://www.openwebninja.com/api/jsearch) (Google for Jobs) | Main source, any role | Live postings from LinkedIn, Indeed, Naukri and company sites. Full descriptions and pay period. 200 free credits a month, one credit per 10 postings |
| Greenhouse, Lever and Ashby job boards | Second source, tech roles | Official public APIs of the companies in `data/company_boards.yaml`. Free, no key |

The brief recommends Adzuna; new Adzuna keys now get only 25 test calls in total, with full access behind a paid plan, so JSearch replaces it. Scraping libraries were rejected because the boards they scrape forbid it.

A credit budget (per run and per month, stored in `.cache/jsearch_usage.json`) is checked before every call, and responses are cached for 12 hours, so a repeated search costs nothing.

## Edge cases

Each is a test in `tests/test_edge_cases.py` that runs the whole graph.

| Case | Handling |
| --- | --- |
| More than 200 postings | Newest 250 kept, packed into token sized batches, analysed in parallel |
| Niche role or small town | Up to two broader searches, then a valid brief with Low confidence and a note that the evidence is thin |
| Vague request or vague answers | Questions with concrete options; blank answers become defaults recorded in the run notes; at most two rounds |
| Missing or inconsistent pay | Hourly, daily, monthly and annual pay converted to annual; pay read from text ("₹8 to 12 LPA"); estimates, ambiguous values and other currencies excluded and counted |
| API rate limits, timeouts, errors | Retries with backoff for 429 and 5xx; bad keys stop at once; failures become notes, never crashes |
| LLM rate limits and bad output | A pool of five free tier models, paced to each model's per minute limits, rotates on 429; malformed output gets one correction, then the next model |

## Setup

Python 3.10 or newer.

```bash
git clone <this repo> && cd Talent-Market-Scout-Agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev]"
cp .env.example .env    # then fill in the keys
```

Keys, all free and without a card:

| Variable | Where |
| --- | --- |
| `JSEARCH_API_KEY` | [openwebninja.com](https://www.openwebninja.com/api/jsearch) |
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) |
| `GOOGLE_API_KEY` | [aistudio.google.com](https://aistudio.google.com) |

The `.env` file can also live in the folder above the project. Every setting is documented in `.env.example`.

## Run

```bash
# Web app
streamlit run app.py

# Command line
python -m agent.cli "Data Analyst, Bangalore"
python -m agent.cli "Engineer, Texas" --answers "software; Austin" --yes --save-to samples/my_run

# No API credits: synthetic postings, real LLM calls
python -m agent.cli "Data Analyst, Bangalore" --offline --no-approve

# Tests (no network, no keys needed)
pytest
```

CLI options: `--no-approve`, `--yes`, `--answers`, `--offline`, `--max-postings`, `--timeout`, `--save-to`, `--out`, `--user`.

## Samples

Two live runs, each with `brief.json`, `brief.md` and `questions.json`:

| Folder | Request | Questions asked | Outlook |
| --- | --- | --- | --- |
| [`samples/clear_data_analyst_bangalore`](samples/clear_data_analyst_bangalore/brief.md) | Data Analyst, Bangalore | none | Hard to fill, 44 relevant postings, only 1 discloses pay |
| [`samples/ambiguous_engineer_texas`](samples/ambiguous_engineer_texas/brief.md) | Engineer, Texas | type of engineer; city or whole state | Hard to fill, 49 relevant postings, median $172k |

## Project layout

```
agent/
  graph.py          StateGraph, edges and routing
  state.py          typed state with reducers
  schemas.py        Pydantic models: request, plan, posting, stats, brief
  nodes/            intake, plan, fetch, analyse, brief
  tools.py          the two @tool job searches
  sources/          JSearch and job board clients, cache, credit budget, retries
  analysis/         pay, skills and market statistics (no LLM)
  llm/              model pool, error handling, prompts
  memory.py         long term memory in a LangGraph Store
  runner.py         start and resume runs; used by the CLI and the app
  cli.py, render.py
app.py              Streamlit app
data/               company job boards list
fixtures/           synthetic data for tests and offline mode
samples/            two live sample runs
tests/              187 tests
```

## Deploy

On [Streamlit Community Cloud](https://share.streamlit.io): new app, this repo, `app.py`, Python 3.11. Add `GROQ_API_KEY`, `GOOGLE_API_KEY`, `JSEARCH_API_KEY` and `APP_PASSCODE` as secrets. With a passcode set, visitors without it use the offline demo, so the public link cannot spend the API quota.

## Known limitations

- **Demand only.** The outlook reads postings, not how many candidates exist. "Hard to fill" means many senior roles posted this week, not measured scarcity.
- **Pay coverage.** Most Indian postings do not publish pay; the Bangalore sample has 1 of 44. The brief says so rather than guessing a band.
- **Skill shares are a floor.** To fit free tier token limits the model reads a shortened description, so some skills mentioned late in long postings are missed.
- **Google's index decides coverage.** JSearch returns what Google for Jobs holds, including its duplicates and stale listings; dedupe and the date window catch most of them.
- **Writer judgement.** Numbers are checked, adjectives are not: the writer can call demand "strong" on modest evidence.
- **Free tier speed.** A 150 posting run takes about one to two minutes because calls are paced to each model's per minute limit.

More detail in the [write-up](WRITEUP.md).
