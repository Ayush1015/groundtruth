import json
from pathlib import Path

from groundtruth.ingest.artefacts import extract_artefacts, tech_for_name
from groundtruth.ingest.loader import RepoFile, file_kind


def repo_file(path: str, text: str, kind: str | None = None) -> RepoFile:
    return RepoFile("repo", path, Path("/tmp") / path, kind or file_kind(path), text)


def kinds(artefacts):
    return [a.kind for a in artefacts]


def test_package_json_dependencies_become_artefacts():
    text = json.dumps(
        {"dependencies": {"express": "^4.18.2", "pg": "^8.11.3"},
         "devDependencies": {"vitest": "^1.6.0"}},
        indent=2,
    )
    arts = extract_artefacts(repo_file("backend/package.json", text))
    names = {a.name: a.tech for a in arts}
    assert "express" in names and "node" in names["express"]
    assert names["pg"] == ["postgresql"]
    assert "vitest" in names["vitest"]
    assert all(a.line > 0 for a in arts)


def test_requirements_txt_becomes_artefacts():
    text = "fastapi==0.110.0\nuvicorn>=0.27\n# a comment\n-r other.txt\n"
    arts = extract_artefacts(repo_file("requirements.txt", text))
    names = {a.name for a in arts}
    assert {"fastapi", "uvicorn"} <= names
    assert all(a.kind == "dependency" for a in arts)


def test_workflow_steps_become_artefacts():
    text = """name: checks
on: [push]
jobs:
  test:
    runs-on: ubuntu-latest
    services:
      postgres:
        image: postgres:16-alpine
    steps:
      - uses: actions/checkout@v4
      - run: npm ci
      - run: pytest -q
"""
    arts = extract_artefacts(repo_file(".github/workflows/ci.yml", text))
    detail = " ".join(a.detail for a in arts)
    assert "postgres:16-alpine" in detail
    assert "npm ci" in detail
    assert "pytest -q" in detail
    ci = [a for a in arts if a.kind == "ci"]
    assert any("git" in a.tech for a in ci)          # actions/checkout is a git operation
    assert any("pytest" in a.tech for a in ci)


def test_sql_schema_becomes_an_artefact_with_its_constraints():
    text = (
        "CREATE TABLE payments (\n"
        "  payment_id TEXT PRIMARY KEY,\n"
        "  amount_minor BIGINT NOT NULL CHECK (amount_minor >= 0),\n"
        "  currency CHAR(3) NOT NULL,\n"
        "  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()\n"
        ");\n"
    )
    arts = extract_artefacts(repo_file("db/001_init.sql", text))
    schema = [a for a in arts if a.kind == "schema"]
    assert schema
    assert schema[0].name == "payments"
    assert "columns 5" in schema[0].detail
    assert "postgresql" in schema[0].tech       # TIMESTAMPTZ is Postgres-specific


def test_code_symbols_carry_a_signature():
    text = "def verify_signature(raw_body: bytes, signature: str) -> bool:\n    return True\n"
    arts = extract_artefacts(repo_file("src/signature.py", text))
    symbols = [a for a in arts if a.kind == "symbol"]
    assert symbols
    assert symbols[0].detail == "verify_signature(raw_body: bytes, signature: str)"
    assert "python" in symbols[0].tech


def test_routes_are_rest_evidence():
    text = '@app.post("/payments")\ndef create():\n    pass\n'
    arts = extract_artefacts(repo_file("app/main.py", text))
    routes = [a for a in arts if a.kind == "route"]
    assert routes and routes[0].name == "POST /payments"
    assert routes[0].tech == ["rest"]


def test_test_files_report_their_cases_and_framework():
    text = "import pytest\n\ndef test_duplicate_webhook():\n    assert True\n"
    arts = extract_artefacts(repo_file("tests/test_ledger.py", text))
    tests = [a for a in arts if a.kind == "test"]
    assert any(a.name == "test_duplicate_webhook" for a in tests)
    assert any("pytest" in a.tech for a in tests)


def test_a_logger_is_not_observability_and_a_hash_is_not_owasp():
    assert tech_for_name("winston") == []
    assert tech_for_name("bcryptjs") == []
    assert tech_for_name("pg") == ["postgresql"]


def test_setup_instructions_produce_no_artefacts():
    text = "# Service\n\npip install -r requirements.txt\npython -m app\n"
    arts = extract_artefacts(repo_file("README.md", text))
    assert [a for a in arts if a.kind == "dependency"] == []
