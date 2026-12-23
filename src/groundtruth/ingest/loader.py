"""Walk a directory of repositories and read the files worth indexing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Tuple

SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build",
    ".next", ".pytest_cache", "artifacts", "coverage", ".idea", ".vscode",
}

# Lockfiles are not indexed line by line: a package-lock.json is mostly hashes,
# and hashes tokenise into noise that competes with real evidence. They are read
# separately (see `lockfile_dependencies`) and their pinned versions are
# attached to the manifest chunk as artefacts.
SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "requirements.lock", "Cargo.lock",
}

BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp", ".pdf",
    ".zip", ".gz", ".tar", ".whl", ".joblib", ".pkl", ".pt", ".bin",
    ".woff", ".woff2", ".ttf", ".mp4", ".mov", ".mp3", ".csv", ".parquet",
    ".so", ".o", ".a", ".exe", ".dll", ".class", ".jar", ".lock",
}

CODE_SUFFIXES = {
    ".py": "code", ".js": "code", ".jsx": "code", ".ts": "code", ".tsx": "code",
    ".cpp": "code", ".cc": "code", ".c": "code", ".hpp": "code", ".h": "code",
    ".go": "code", ".rs": "code", ".java": "code", ".sql": "code",
    ".sh": "code", ".css": "code", ".html": "code",
}

MAX_FILE_BYTES = 400_000


@dataclass
class RepoFile:
    repo: str
    path: str          # relative to the repo root
    abs_path: Path
    kind: str
    text: str


def is_binary_name(path: Path) -> bool:
    return path.suffix.lower() in BINARY_SUFFIXES


def file_kind(rel_path: str) -> str:
    """Classify a file so retrieval and the MCP tools can filter by evidence type."""
    p = Path(rel_path)
    name = p.name.lower()
    parts = [part.lower() for part in p.parts]

    if name.startswith("readme") or name.endswith(".md") or name.endswith(".rst"):
        if any("bench" in part for part in parts) or "benchmark" in name:
            return "benchmark"
        if "test" in name or "tests" in parts:
            return "test"
        return "readme"
    if "test" in name or "tests" in parts or "spec" in name:
        return "test"
    if any(part in {"bench", "benchmark", "benchmarks", "perf"} for part in parts) or name in {
        "results.json", "benchmarks.md", "benchmark.md", "test_results.md", "perf.md"
    }:
        return "benchmark"
    if any(part in {".github", "workflows"} for part in parts):
        return "ci"
    if name in {"dockerfile", "docker-compose.yml", "docker-compose.yaml", "makefile",
                ".env.example", "pyproject.toml", "package.json", "pytest.ini",
                "tsconfig.json", "cmakelists.txt"}:
        return "config"
    suffix = p.suffix.lower()
    if suffix == ".sql":
        return "schema"
    if suffix in CODE_SUFFIXES:
        return CODE_SUFFIXES[suffix]
    return "other"


def iter_repo_files(corpus_dir: Path) -> Iterator[Tuple[str, Path]]:
    """Yield (repo_name, file_path) for every indexable file under corpus_dir."""
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        return
    for entry in sorted(corpus_dir.iterdir()):
        if not entry.is_dir() or entry.name in SKIP_DIRS:
            continue
        for root, dirs, files in os.walk(entry):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for filename in sorted(files):
                path = Path(root) / filename
                if filename in SKIP_FILES or is_binary_name(path):
                    continue
                try:
                    if path.stat().st_size > MAX_FILE_BYTES:
                        continue
                except OSError:
                    continue
                yield entry.name, path


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def load_corpus(corpus_dir: Path) -> List[RepoFile]:
    """Read every indexable file. Text is kept in memory; the corpus is small."""
    out: List[RepoFile] = []
    for repo, path in iter_repo_files(Path(corpus_dir)):
        rel = path.relative_to(Path(corpus_dir) / repo).as_posix()
        text = read_text(path)
        if not text.strip():
            continue
        out.append(RepoFile(repo=repo, path=rel, abs_path=path, kind=file_kind(rel), text=text))
    return out
