from agent.analysis.skills import canonical_skill, count_skills, skill_in_text, split_terms
from agent.schemas import Posting


def test_variants_merge_to_one_name():
    assert canonical_skill("Postgres") == canonical_skill("PostgreSQL") == "PostgreSQL"
    assert canonical_skill("MS Excel") == "Excel"
    assert canonical_skill("Python 3") == "Python"
    assert canonical_skill("JS") == "JavaScript"
    assert canonical_skill("k8s") == "Kubernetes"


def test_unknown_skill_keeps_its_casing():
    assert canonical_skill("Alteryx") == "Alteryx"
    assert canonical_skill("x") is None


def test_split_combined_terms_but_keep_known_pairs():
    assert split_terms("SQL/NoSQL") == ["SQL", "NoSQL"]
    assert split_terms("Python, R") == ["Python", "R"]
    assert split_terms("CI/CD") == ["CI/CD"]
    assert split_terms("Sales and Marketing") == ["Sales and Marketing"]


def test_evidence_check_accepts_known_spellings_only():
    text = "Experience with Postgres and C++ is a plus"
    assert skill_in_text("PostgreSQL", "PostgreSQL", text)
    assert skill_in_text("C++", "C++", text)
    assert not skill_in_text("Tableau", "Tableau", text)
    assert not skill_in_text("R", "R", "Strong reporting skills")


def test_counts_once_per_posting_and_drops_unsupported():
    postings = {
        "1": Posting(id="1", title="Analyst", description="SQL, Postgres, PostgreSQL, Excel"),
        "2": Posting(id="2", title="Analyst", description="sql and Tableau"),
        "3": Posting(id="3", title="Analyst", description="Python only"),
    }
    extracted = {
        "1": ["SQL", "Postgres", "PostgreSQL", "MS Excel"],
        "2": ["SQL", "Tableau", "Snowflake"],
        "3": ["Python"],
    }
    counts, dropped = count_skills(extracted, postings)
    by_name = {c.skill: c for c in counts}
    assert by_name["SQL"].count == 2 and by_name["SQL"].posting_ids == ["1", "2"]
    assert by_name["PostgreSQL"].count == 1
    assert by_name["Excel"].count == 1
    assert "Snowflake" not in by_name and dropped == 1
    assert counts[0].skill == "SQL"
    assert by_name["SQL"].share == round(2 / 3, 4)


def test_soft_skills_use_their_own_table():
    postings = {"1": Posting(id="1", title="t", description="Strong communication skills")}
    counts, _ = count_skills({"1": ["Communication skills"]}, postings, soft=True)
    assert counts[0].skill == "Communication"
