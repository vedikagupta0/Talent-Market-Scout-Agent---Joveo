"""Generate SYNTHETIC fixtures for tests and the offline demo.

Every posting here is invented. Employers are named "Synthetic ..." so the data
can never be mistaken for real market evidence. Real sample runs in samples/
always come from live API calls.

Usage: python scripts/make_fixtures.py
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT = Path("fixtures")
ANCHOR = datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc)

SKILL_SETS = {
    "data": [
        "SQL",
        "Python",
        "Power BI",
        "Tableau",
        "Excel",
        "PostgreSQL",
        "Postgres",
        "pandas",
        "Statistics",
        "Looker",
        "dbt",
        "Snowflake",
        "MS Excel",
        "Py",
    ],
    "software": [
        "Python",
        "Java",
        "Go",
        "AWS",
        "Kubernetes",
        "Docker",
        "React",
        "TypeScript",
        "JS",
        "JavaScript",
        "PostgreSQL",
        "Microservices",
        "CI/CD",
        "Terraform",
    ],
    "civil": [
        "AutoCAD",
        "Civil 3D",
        "Revit",
        "Structural Analysis",
        "STAAD Pro",
        "Project Management",
        "Surveying",
    ],
    "niche": ["Underwater Welding", "Commercial Diving", "NDT", "Rigging"],
}
SECTORS = ["Analytics", "Tech", "Retail", "Finance", "Health", "Logistics"]
SOFT = ["communication", "stakeholder management", "problem solving", "teamwork"]


def _job(rng, idx, *, title, city, state, country, skills, pay):
    chosen = rng.sample(skills, k=min(len(skills), rng.randint(3, 6)))
    soft = rng.sample(SOFT, k=2)
    posted = ANCHOR - timedelta(days=rng.randint(0, 6), hours=rng.randint(0, 23))
    job = {
        "job_id": f"synthetic-{country}-{idx:04d}",
        "job_title": title,
        "employer_name": f"Synthetic {rng.choice(SECTORS)} Co {rng.randint(1, 25):02d}",
        "job_publisher": rng.choice(["LinkedIn", "Indeed", "Naukri", "Company site"]),
        "job_employment_type": "FULLTIME",
        "job_apply_link": f"https://example.com/jobs/{country}/{idx}",
        "job_description": (
            f"SYNTHETIC POSTING. We are hiring a {title} in {city}. "
            f"Requirements: {', '.join(chosen)}. Strong {soft[0]} and {soft[1]}."
        ),
        "job_is_remote": rng.random() < 0.15,
        "job_posted_at_datetime_utc": posted.isoformat().replace("+00:00", "Z"),
        "job_city": city,
        "job_state": state,
        "job_country": country.upper(),
        "job_min_salary": None,
        "job_max_salary": None,
        "job_salary_period": None,
    }
    drawn = pay(rng) if pay else None
    if drawn:
        low, high, period = drawn
        job.update(job_min_salary=low, job_max_salary=high, job_salary_period=period)
    return job


def _india_pay(rng):
    roll = rng.random()
    if roll < 0.40:
        return None
    if roll < 0.75:
        low = rng.randrange(400_000, 1_400_000, 50_000)
        return low, low + rng.randrange(100_000, 600_000, 50_000), "YEAR"
    if roll < 0.92:
        low = rng.randrange(35_000, 110_000, 5_000)
        return low, low + rng.randrange(5_000, 30_000, 5_000), "MONTH"
    return rng.randrange(250_000, 500_000, 50_000), None, None


def _us_pay(rng):
    roll = rng.random()
    if roll < 0.30:
        return None
    if roll < 0.80:
        low = rng.randrange(70_000, 150_000, 5_000)
        return low, low + rng.randrange(10_000, 50_000, 5_000), "YEAR"
    low = rng.randrange(30, 75)
    return low, low + rng.randrange(5, 20), "HOUR"


def _payload(jobs):
    return {"status": "OK", "request_id": "synthetic", "data": jobs}


def _set(rng, n, *, titles, city, state, country, skills, pay, start=0):
    jobs = []
    for i in range(n):
        job = _job(
            rng,
            start + i,
            title=rng.choice(titles),
            city=city,
            state=state,
            country=country,
            skills=skills,
            pay=pay,
        )
        jobs.append(job)
    return jobs


def main() -> None:
    rng = random.Random(42)
    js = OUT / "jsearch"
    js.mkdir(parents=True, exist_ok=True)

    analyst_titles = [
        "Data Analyst",
        "Senior Data Analyst",
        "Business Data Analyst",
        "Data Analyst II",
        "Sales Executive",
    ]
    files = {
        "data_analyst_in_bangalore_in.json": _set(
            rng,
            60,
            titles=analyst_titles,
            city="Bengaluru",
            state="Karnataka",
            country="in",
            skills=SKILL_SETS["data"],
            pay=_india_pay,
        ),
        "software_engineer_in_austin_tx_us.json": _set(
            rng,
            50,
            titles=["Software Engineer", "Senior Software Engineer", "Backend Engineer"],
            city="Austin",
            state="TX",
            country="us",
            skills=SKILL_SETS["software"],
            pay=_us_pay,
            start=100,
        ),
        "civil_engineer_in_houston_tx_us.json": _set(
            rng,
            30,
            titles=["Civil Engineer", "Structural Engineer"],
            city="Houston",
            state="TX",
            country="us",
            skills=SKILL_SETS["civil"],
            pay=_us_pay,
            start=200,
        ),
        "underwater_welder_in_kochi_in.json": _set(
            rng,
            4,
            titles=["Underwater Welder"],
            city="Kochi",
            state="Kerala",
            country="in",
            skills=SKILL_SETS["niche"],
            pay=_india_pay,
            start=300,
        ),
        "software_engineer_in_india_in.json": _set(
            rng,
            200,
            titles=["Software Engineer", "SDE II", "Backend Developer"],
            city="Bengaluru",
            state="Karnataka",
            country="in",
            skills=SKILL_SETS["software"],
            pay=_india_pay,
            start=400,
        ),
    }
    files["default_in.json"] = files["data_analyst_in_bangalore_in.json"][:20]
    files["default_us.json"] = files["software_engineer_in_austin_tx_us.json"][:20]
    for name, jobs in files.items():
        (js / name).write_text(json.dumps(_payload(jobs), indent=1), encoding="utf-8")

    boards = OUT / "boards"
    boards.mkdir(parents=True, exist_ok=True)
    published = (ANCHOR - timedelta(days=3)).isoformat()
    (boards / "greenhouse_synthetic-gh.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": 1,
                        "title": "Data Analyst",
                        "location": {"name": "Bengaluru, India"},
                        "first_published": published,
                        "absolute_url": "https://example.com/gh/1",
                        "content": "&lt;p&gt;SYNTHETIC. SQL, Python and Tableau.&lt;/p&gt;",
                    },
                    {
                        "id": 2,
                        "title": "Product Designer",
                        "location": {"name": "Bengaluru, India"},
                        "first_published": published,
                        "absolute_url": "https://example.com/gh/2",
                        "content": "&lt;p&gt;SYNTHETIC. Figma.&lt;/p&gt;",
                    },
                ]
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    (boards / "lever_synthetic-lv.json").write_text(
        json.dumps(
            [
                {
                    "id": "a1",
                    "text": "Senior Data Analyst",
                    "categories": {"location": "Remote - India", "commitment": "Full-time"},
                    "createdAt": int((ANCHOR - timedelta(days=5)).timestamp() * 1000),
                    "hostedUrl": "https://example.com/lv/a1",
                    "descriptionPlain": "SYNTHETIC. dbt, SQL.",
                    "salaryRange": {
                        "min": 1800000,
                        "max": 2600000,
                        "currency": "INR",
                        "interval": "per-year-salary",
                    },
                },
            ],
            indent=1,
        ),
        encoding="utf-8",
    )
    (boards / "ashby_synthetic-ab.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": "x9",
                        "title": "Data Analyst, Growth",
                        "location": "Bangalore",
                        "isRemote": False,
                        "publishedAt": published,
                        "jobUrl": "https://example.com/ab/x9",
                        "descriptionPlain": "SYNTHETIC. Looker and SQL.",
                        "compensation": {
                            "summaryComponents": [
                                {
                                    "compensationType": "Salary",
                                    "interval": "1 YEAR",
                                    "currencyCode": "INR",
                                    "minValue": 1500000,
                                    "maxValue": 2200000,
                                }
                            ]
                        },
                    },
                ]
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    (OUT / "company_boards.yaml").write_text(
        "# Synthetic boards used only in offline mode.\nboards:\n"
        + "".join(
            f"  - {{name: Synthetic {ats.title()} Co, ats: {ats}, slug: synthetic-{code}, "
            "countries: [in]}\n"
            for ats, code in (("greenhouse", "gh"), ("lever", "lv"), ("ashby", "ab"))
        ),
        encoding="utf-8",
    )
    (OUT / "README.md").write_text(
        "# Fixtures\n\nSynthetic data for tests and offline mode, generated by "
        '`scripts/make_fixtures.py`. Every employer is named "Synthetic ...". '
        "Nothing here is real market data; the briefs in `samples/` come from live runs.\n",
        encoding="utf-8",
    )
    print("fixtures written to", OUT)


if __name__ == "__main__":
    main()
