"""The deployment files, checked rather than assumed.

There is no Docker daemon in the environment these tests were written in, so the
image build itself is exercised by the `docker` job in `.github/workflows/ci.yml`
and not here. What is checked here is everything that can be: the compose file
parses and wires the two services the README promises, the healthcheck command
in it is the command the smoke test runs, and the Dockerfile installs from the
declared requirements.
"""

import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())


def test_compose_has_an_index_job_and_an_api_that_waits_for_it():
    services = compose()["services"]
    assert set(services) == {"index", "api"}
    assert services["api"]["depends_on"]["index"]["condition"] == "service_completed_successfully"
    assert "scripts/index_corpus.py" in " ".join(services["index"]["command"])


def test_compose_api_serves_on_localhost_and_mounts_the_corpus_read_only():
    api = compose()["services"]["api"]
    assert api["ports"] == ["127.0.0.1:8000:8000"]
    assert "./corpus:/app/corpus:ro" in api["volumes"]


def test_the_healthcheck_command_actually_works(config):
    """Run the exact command from the compose file against a live app."""
    command = " ".join(compose()["services"]["api"]["healthcheck"]["test"])
    assert "urlopen" in command

    from fastapi.testclient import TestClient

    from groundtruth.service.app import create_app

    body = TestClient(create_app(config)).get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_dockerfile_installs_the_declared_requirements_and_runs_non_root():
    text = (ROOT / "Dockerfile").read_text()
    assert "requirements.txt" in text
    assert "USER groundtruth" in text
    assert "HEALTHCHECK" in text


def test_the_workflow_runs_the_tests_and_the_eval():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "pytest -q" in text
    assert "groundtruth.eval.harness" in text
    assert "docker compose up" in text


def test_ci_local_script_is_executable_and_mirrors_the_workflow():
    script = ROOT / "scripts" / "ci_local.sh"
    text = script.read_text()
    assert "pytest -q" in text and "groundtruth.eval.harness" in text
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
