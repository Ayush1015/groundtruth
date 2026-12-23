from groundtruth.lexicon import canonical, find_tech, tech_forms


def test_canonical_aliases():
    assert canonical("Postgres") == "postgresql"
    assert canonical("k8s") == "kubernetes"
    assert canonical("LangGraph") == "langgraph"


def test_find_tech_returns_canonical_names():
    found = find_tech("Experience with FastAPI, PostgreSQL and Docker")
    assert "fastapi" in found
    assert "postgresql" in found
    assert "docker" in found


def test_rest_needs_its_acronym_form():
    # "the rest of the code" must not read as a REST API requirement
    assert "rest" not in find_tech("The rest of the code is unchanged")
    assert "rest" in find_tech("Experience designing REST APIs")


def test_lambda_is_not_aws():
    assert "aws" not in find_tech("clusters.sort(key=lambda c: len(c.ids))")


def test_tech_forms_round_trip():
    assert "postgres" in tech_forms("postgresql")
