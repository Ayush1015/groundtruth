import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from groundtruth.config import Config
from groundtruth.ingest.chunker import chunk_file
from groundtruth.ingest.loader import RepoFile, file_kind
from groundtruth.store.store import EvidenceStore
from groundtruth.types import EvidenceChunk, Requirement

MINI_REPO = {
    "README.md": """# Ledger service

A small service that stores payment events once and reconciles them.

## What it does

- Verifies timestamped HMAC signatures against the raw request bytes.
- Uses PostgreSQL unique constraints on both event IDs and idempotency keys.
- Includes unit, SQL and HTTP tests, a signed demo and Docker Compose.

## Stack

Node.js, TypeScript and PostgreSQL. Run `docker compose up --build` to start.
""",
    "src/app.py": '''"""Order allocation service.

One dispatcher picks a partner for each order and writes the assignment in a
single transaction, so two workers cannot claim the same order twice.
"""

import os


def allocate(order_id: str) -> str:
    """Return the partner chosen for this order."""
    return "partner-1"
''',
    "tests/test_allocate.py": '''"""Tests for the allocation path."""

def test_allocate_returns_partner():
    assert True
''',
    "docs/benchmarks.md": """# Benchmarks

The guarded path keeps zero double assignments across every run.

| strategy | p50 |
| --- | ---: |
| naive | 1.12 ms |
| guarded | 1.37 ms |
""",
}


@pytest.fixture()
def mini_corpus(tmp_path: Path) -> Path:
    repo = tmp_path / "corpus" / "ledger-service"
    for rel, text in MINI_REPO.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path / "corpus"


@pytest.fixture()
def chunks(mini_corpus: Path):
    out = []
    for rel, text in MINI_REPO.items():
        repo_file = RepoFile(
            repo="ledger-service",
            path=rel,
            abs_path=mini_corpus / "ledger-service" / rel,
            kind=file_kind(rel),
            text=text,
        )
        out.extend(chunk_file(repo_file))
    return out


@pytest.fixture()
def store(chunks):
    return EvidenceStore(lexical_weight=0.4).build(chunks)


@pytest.fixture()
def config(tmp_path: Path, mini_corpus: Path) -> Config:
    cfg = Config()
    cfg.corpus_dir = mini_corpus
    cfg.artifacts_dir = tmp_path / "artifacts"
    return cfg


@pytest.fixture()
def hmac_evidence() -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id="repo:README.md:1-5",
        repo="repo",
        path="README.md",
        kind="readme",
        start_line=1,
        end_line=5,
        text="- Verifies timestamped HMAC signatures against the raw request bytes.",
    )


@pytest.fixture()
def requirement() -> Requirement:
    return Requirement(requirement_id="r1", text="Experience with PostgreSQL", keyword="postgresql", tech=["postgresql"])
