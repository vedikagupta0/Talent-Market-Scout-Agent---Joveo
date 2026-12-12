"""Skill names: merge spelling variants and count each skill once per posting."""

from __future__ import annotations

import re
from collections import defaultdict

from agent.schemas import Posting, SkillCount

# Canonical name: variants that mean the same skill (all compared in lowercase).
_ALIASES: dict[str, tuple[str, ...]] = {
    "SQL": ("sql", "structured query language"),
    "PostgreSQL": ("postgresql", "postgres", "psql", "postgre sql"),
    "MySQL": ("mysql", "my sql"),
    "Microsoft SQL Server": (
        "sql server",
        "mssql",
        "ms sql",
        "microsoft sql server",
        "t-sql",
        "tsql",
    ),
    "NoSQL": ("nosql", "no sql"),
    "MongoDB": ("mongodb", "mongo"),
    "Python": ("python", "py", "python3"),
    "R": ("r", "r programming", "r language"),
    "JavaScript": ("javascript", "js", "ecmascript"),
    "TypeScript": ("typescript", "ts"),
    "Java": ("java", "core java"),
    "Go": ("go", "golang"),
    "C++": ("c++", "cpp"),
    "C#": ("c#", "csharp", "c sharp"),
    "React": ("react", "reactjs", "react.js"),
    "Node.js": ("node", "nodejs", "node.js"),
    "Excel": ("excel", "ms excel", "microsoft excel", "advanced excel"),
    "Power BI": ("power bi", "powerbi", "microsoft power bi"),
    "Tableau": ("tableau",),
    "Looker": ("looker", "looker studio", "google data studio"),
    "pandas": ("pandas",),
    "NumPy": ("numpy",),
    "scikit-learn": ("scikit-learn", "scikit learn", "sklearn"),
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning", "dl"),
    "Natural Language Processing": ("nlp", "natural language processing"),
    "Statistics": ("statistics", "statistical analysis", "stats"),
    "A/B Testing": ("a/b testing", "ab testing", "a/b tests", "experimentation"),
    "dbt": ("dbt", "data build tool"),
    "Snowflake": ("snowflake",),
    "BigQuery": ("bigquery", "google bigquery"),
    "Apache Spark": ("spark", "apache spark", "pyspark"),
    "Apache Airflow": ("airflow", "apache airflow"),
    "Apache Kafka": ("kafka", "apache kafka"),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure", "microsoft azure"),
    "Google Cloud": ("gcp", "google cloud", "google cloud platform"),
    "Docker": ("docker",),
    "Kubernetes": ("kubernetes", "k8s"),
    "Terraform": ("terraform",),
    "CI/CD": ("ci/cd", "cicd", "ci cd", "continuous integration"),
    "Git": ("git", "github", "gitlab"),
    "REST APIs": ("rest", "rest api", "rest apis", "restful", "restful apis"),
    "Microservices": ("microservices", "micro services"),
    "ETL": ("etl", "elt", "etl pipelines"),
    "Data Visualization": (
        "data visualization",
        "data visualisation",
        "dashboards",
        "dashboarding",
    ),
    "Data Modeling": ("data modeling", "data modelling"),
    "SAS": ("sas",),
    "SPSS": ("spss",),
    "AutoCAD": ("autocad", "auto cad"),
    "Revit": ("revit",),
    "Civil 3D": ("civil 3d", "autocad civil 3d"),
    "STAAD Pro": ("staad pro", "staad.pro", "staad"),
    "Project Management": ("project management",),
}

_SOFT_ALIASES: dict[str, tuple[str, ...]] = {
    "Communication": (
        "communication",
        "communication skills",
        "verbal communication",
        "written communication",
    ),
    "Stakeholder Management": ("stakeholder management", "stakeholder communication"),
    "Problem Solving": ("problem solving", "problem-solving", "analytical thinking"),
    "Teamwork": ("teamwork", "collaboration", "team player"),
    "Leadership": ("leadership", "people management"),
    "Attention to Detail": ("attention to detail", "detail oriented", "detail-oriented"),
}

# Combined terms that must not be split on "/".
_KEEP_WHOLE = {"ci/cd", "a/b testing", "a/b tests", "tcp/ip", "pl/sql", "ui/ux"}

_VERSION = re.compile(r"\s*(?:v?\d+(?:\.\d+)*\+?|\d+\.x)$")


def _build_index(table: dict[str, tuple[str, ...]]) -> dict[str, str]:
    index = {}
    for canonical, variants in table.items():
        index[canonical.lower()] = canonical
        for variant in variants:
            index[variant] = canonical
    return index


_INDEX = _build_index(_ALIASES)
_SOFT_INDEX = _build_index(_SOFT_ALIASES)


def _clean(raw: str) -> str:
    text = raw.strip().strip(".;:,()[]").lower()
    text = re.sub(r"\s+", " ", text)
    return _VERSION.sub("", text).strip()


def split_terms(raw: str) -> list[str]:
    """Split combined terms like 'SQL/NoSQL' or 'Python, R' into parts.

    'and' is not a separator, so names like 'Sales and Marketing' stay whole.
    """
    lowered = raw.strip().lower()
    if lowered in _KEEP_WHOLE:
        return [raw.strip()]
    parts = re.split(r"\s*[/,;]\s*", raw)
    return [p for p in (part.strip() for part in parts) if p]


def canonical_skill(raw: str, *, soft: bool = False) -> str | None:
    """Canonical name for a raw skill string, or a tidy version of it."""
    cleaned = _clean(raw)
    if not cleaned or len(cleaned) > 40:
        return None
    index = _SOFT_INDEX if soft else _INDEX
    if cleaned in index:
        return index[cleaned]
    if len(cleaned) < 2:
        return None
    # Unknown skill: keep the casing the posting used, trimmed of versions.
    return _VERSION.sub("", raw.strip().strip(".;:,()[]")).strip() or None


def variants_of(canonical: str, *, soft: bool = False) -> set[str]:
    table = _SOFT_ALIASES if soft else _ALIASES
    return {canonical.lower(), *table.get(canonical, ())}


def _in_text(term: str, text: str) -> bool:
    pattern = rf"(?<![a-z0-9+#]){re.escape(term)}(?![a-z0-9+#])"
    return re.search(pattern, text) is not None


def skill_in_text(canonical: str, raw: str, text: str, *, soft: bool = False) -> bool:
    """Evidence check: the skill, or one of its known spellings, is in the text."""
    lowered = text.lower()
    candidates = variants_of(canonical, soft=soft) | {_clean(raw)}
    return any(c and _in_text(c, lowered) for c in candidates)


def count_skills(
    extracted: dict[str, list[str]],
    postings: dict[str, Posting],
    *,
    soft: bool = False,
    require_evidence: bool = True,
) -> tuple[list[SkillCount], int]:
    """Count skills once per posting.

    extracted maps posting id to the raw skill strings the LLM returned.
    Returns the counts sorted by frequency and the number of raw skills dropped
    because the posting text did not mention them.
    """
    holders: dict[str, set[str]] = defaultdict(set)
    dropped = 0
    for posting_id, raw_skills in extracted.items():
        posting = postings.get(posting_id)
        if posting is None:
            continue
        text = f"{posting.title}\n{posting.description}"
        seen: set[str] = set()
        for raw in raw_skills:
            for part in split_terms(raw):
                canonical = canonical_skill(part, soft=soft)
                if canonical is None or canonical in seen:
                    continue
                if require_evidence and not skill_in_text(canonical, part, text, soft=soft):
                    dropped += 1
                    continue
                seen.add(canonical)
                holders[canonical].add(posting_id)

    total = len(extracted) or 1
    counts = [
        SkillCount(
            skill=skill,
            count=len(ids),
            share=round(len(ids) / total, 4),
            posting_ids=sorted(ids),
        )
        for skill, ids in holders.items()
    ]
    counts.sort(key=lambda c: (-c.count, c.skill.lower()))
    return counts, dropped
