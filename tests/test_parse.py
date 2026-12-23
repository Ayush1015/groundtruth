from groundtruth.parse import parse_jd

JD = """Requirements:
- Strong Python programming skills
- Experience with LangGraph or a similar agent framework
- Familiarity with Docker and CI pipelines
- Knowledge of vector databases
We offer a competitive salary and a friendly team.
"""


def test_extracts_requirements_and_skips_benefits():
    reqs = parse_jd(JD)
    keywords = [r.keyword for r in reqs]
    assert "python" in keywords
    assert "langgraph" in keywords
    assert "vector-db" in keywords
    assert not any("salary" in r.text for r in reqs)


def test_requirement_ids_are_sequential():
    reqs = parse_jd(JD)
    assert [r.requirement_id for r in reqs] == [f"r{i+1}" for i in range(len(reqs))]


def test_duplicate_keywords_collapse():
    reqs = parse_jd("- Experience with Python\n- Strong Python skills")
    assert [r.keyword for r in reqs].count("python") == 1


def test_empty_jd_returns_nothing():
    assert parse_jd("") == []


def test_cap_on_requirement_count():
    lines = "\n".join(f"- Experience with Docker {i}" for i in range(30))
    assert len(parse_jd(lines)) <= 14
