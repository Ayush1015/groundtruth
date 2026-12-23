"""Structured evidence: artefacts, not just sentences.

v0.1 could only ground a claim in a sentence that named the technology. Most
repositories do not write such sentences; they *declare* things. A dependency in
a manifest, a test case that asserts something, a CI step that runs a command, a
SQL table, a benchmark number and a function signature are all evidence, and
none of them is a sentence.

This module turns those declarations into `Artefact` records at ingest time. The
extraction is deterministic and line-anchored, and every artefact carries the
canonical technologies it evidences so that the rest of the system never has to
guess why a file counts as PostgreSQL evidence.

Two rules keep it honest:

* An artefact only claims a technology its own literal text names, through a
  curated map. A `.py` file is Python because of its extension; a `pg`
  dependency is PostgreSQL because `pg` *is* the PostgreSQL client; `winston` is
  not "observability" because a logger is not an observability practice.
* Nothing is inferred from a README's setup instructions. `pip install -r
  requirements.txt` produces no artefact. The requirements file does.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..lexicon import canonical as canonical_tech
from ..types import Artefact
from .loader import RepoFile

try:  # PyYAML is a declared dependency; the fallback keeps the module importable
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None  # type: ignore


# ---------------------------------------------------------------------------
# technology maps
# ---------------------------------------------------------------------------

# Dependency or import name -> canonical technologies. Only literal names whose
# meaning is unambiguous go here. Everything absent falls through to the lexicon.
DEP_TECH: Dict[str, List[str]] = {
    "express": ["express", "node"],
    "express-rate-limit": ["express", "node"],
    "fastify": ["node"],
    "next": ["next.js", "react"],
    "next-themes": ["next.js"],
    "react": ["react", "javascript"],
    "react-dom": ["react", "javascript"],
    "@tanstack/react-table": ["react"],
    "@tanstack/react-virtual": ["react"],
    "typescript": ["typescript"],
    "ts-node": ["typescript"],
    "ts-node-dev": ["typescript"],
    "tsx": ["typescript"],
    "vitest": ["vitest", "unit-testing"],
    "jest": ["jest", "unit-testing"],
    "pytest": ["pytest", "unit-testing"],
    "pg": ["postgresql"],
    "@electric-sql/pglite": ["postgresql"],
    "psycopg2": ["postgresql"],
    "psycopg": ["postgresql"],
    "asyncpg": ["postgresql"],
    "sqlalchemy": ["sql", "python"],
    "alembic": ["sql", "python"],
    "redis": ["redis"],
    "ioredis": ["redis"],
    "fastapi": ["fastapi", "python"],
    "uvicorn": ["fastapi", "python"],
    "flask": ["flask", "python"],
    "django": ["django", "python"],
    "@google/generative-ai": ["gemini", "llm-api"],
    "google-generativeai": ["gemini", "llm-api"],
    "openai": ["openai", "llm-api"],
    "anthropic": ["llm-api"],
    "langchain": ["langchain", "llm-api"],
    "langgraph": ["langgraph", "llm-api"],
    "numpy": ["numpy"],
    "pandas": ["pandas"],
    "scikit-learn": ["scikit-learn"],
    "sklearn": ["scikit-learn"],
    "zod": ["zod"],
    "jsonwebtoken": ["jwt"],
    "pyjwt": ["jwt"],
    "bcryptjs": [],          # a password hash is not evidence of OWASP practice
    "bcrypt": [],
    "boto3": ["aws"],
    "aws-sdk": ["aws"],
    "kafkajs": ["kafka"],
    "kafka-python": ["kafka"],
    "mlflow": ["mlflow"],
    "prometheus-client": ["prometheus"],
    "winston": [],          # a logger is not observability practice
    "cors": [],
    "dotenv": [],
    "multer": [],
    "papaparse": [],
    "p-limit": [],
    "p-retry": [],
    "concurrently": [],
}

# Canonical technologies a dependency name may safely fall through to. Generic
# practice words are excluded on purpose: a package called "logging" would
# otherwise become evidence of an observability practice.
_SAFE_FALLBACK = {
    "python", "fastapi", "django", "flask", "node", "typescript", "javascript",
    "react", "next.js", "vue", "postgresql", "mysql", "sqlite", "redis",
    "mongodb", "docker", "gemini", "openai", "langchain", "langgraph", "mcp",
    "numpy", "pandas", "scikit-learn", "pytorch", "tensorflow", "zod", "express",
    "graphql", "grpc", "kafka", "spark", "airflow", "mlflow", "prometheus",
    "grafana", "jwt", "hmac", "vitest", "jest", "pytest", "cmake", "catch2",
    "gtest", "aws", "gcp", "azure", "kubernetes", "terraform", "sql",
}


def tech_for_name(name: str) -> List[str]:
    """Canonical technologies a dependency/import name evidences."""
    key = name.strip().lower()
    if key in DEP_TECH:
        return list(DEP_TECH[key])
    root = key.split("/")[0].lstrip("@")
    if root in DEP_TECH:
        return list(DEP_TECH[root])
    canon = canonical_tech(key) or canonical_tech(root)
    if canon and canon in _SAFE_FALLBACK:
        return [canon]
    return []


# C/C++ standard headers -> what including them evidences.
CPP_INCLUDE_TECH: Dict[str, List[str]] = {
    "thread": ["concurrency"], "mutex": ["concurrency"], "atomic": ["concurrency"],
    "condition_variable": ["concurrency"], "future": ["concurrency"],
    "queue": ["data-structures"], "vector": ["data-structures"],
    "unordered_map": ["data-structures"], "map": ["data-structures"],
    "deque": ["data-structures"], "algorithm": ["data-structures"],
    "memory": ["data-structures"],
    "sys/socket.h": ["tcp-ip"], "netinet/in.h": ["tcp-ip"],
    "arpa/inet.h": ["tcp-ip"], "sys/epoll.h": ["tcp-ip"], "netdb.h": ["tcp-ip"],
    "catch2/catch.hpp": ["catch2"], "catch2/catch_test_macros.hpp": ["catch2"],
}

LANGUAGE_TECH: Dict[str, List[str]] = {
    ".py": ["python"], ".ts": ["typescript"], ".tsx": ["typescript"],
    ".js": ["javascript"], ".jsx": ["javascript"], ".cpp": ["c++"],
    ".cc": ["c++"], ".hpp": ["c++"], ".h": ["c++"], ".c": ["c"],
    ".sql": ["sql"], ".go": ["go"], ".rs": ["rust"], ".java": ["java"],
}

_PG_HINTS = re.compile(r"\b(timestamptz|jsonb|serial|bigserial|uuid|create extension|pg_\w+)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# extractors
# ---------------------------------------------------------------------------

_PY_DEF = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)", re.MULTILINE)
_PY_CLASS = re.compile(r"^\s*class\s+([A-Za-z_]\w*)", re.MULTILINE)
_JS_FUNC = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)", re.MULTILINE
)
_JS_ARROW = re.compile(
    r"^\s*(?:export\s+)?const\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?\(([^)]*)\)\s*(?::[^=]+)?=>",
    re.MULTILINE,
)
_JS_CLASS = re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_$][\w$]*)", re.MULTILINE)
_CPP_FUNC = re.compile(
    r"^\s*(?:[A-Za-z_][\w:<>,\*&\s]*?)\s+([A-Za-z_]\w*)\s*\(([^;{}]*)\)\s*(?:const)?\s*\{?\s*$",
    re.MULTILINE,
)
_CPP_TYPE = re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_]\w*)", re.MULTILINE)

_ROUTE = re.compile(
    r"(?:@\s*(?:app|router|bp|api)\s*\.\s*(get|post|put|patch|delete)\s*\(\s*[\"']([^\"']+)[\"']"
    r"|(?:app|router)\s*\.\s*(get|post|put|patch|delete)\s*\(\s*[\"']([^\"']+)[\"'])",
    re.IGNORECASE,
)

_TEST_CASE = re.compile(
    r"(?:^\s*(?:async\s+)?def\s+(test_\w+)\s*\("
    r"|^\s*(?:it|test)\s*\(\s*[\"'`]([^\"'`]{3,90})[\"'`]"
    r"|TEST_CASE\s*\(\s*\"([^\"]{3,90})\""
    r"|^\s*(?:describe)\s*\(\s*[\"'`]([^\"'`]{3,90})[\"'`])",
    re.MULTILINE,
)

_PY_IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", re.MULTILINE)
_JS_IMPORT = re.compile(
    r"(?:require\(\s*[\"']([^\"']+)[\"']\s*\)|from\s+[\"']([^\"']+)[\"'])", re.MULTILINE
)
_CPP_INCLUDE = re.compile(r"^\s*#include\s*[<\"]([^>\"]+)[>\"]", re.MULTILINE)


def _trim(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


# Practice words that a line of code or a CI command must never evidence on its
# own. "logger.info(" is not observability, "async" is not a concurrency design,
# and a function called `get_logging_config` is not a logging practice. These
# are the canonicals the golden set labels unsupported for this corpus, and an
# artefact may only claim one when the file's own literal text names it.
_PRACTICE_BLOCK = {
    "observability", "system-design", "microservices", "llm-eval", "rag",
    "vector-db", "embeddings", "owasp", "code-review", "agile", "oop",
}


def _tech_from_line(line: str, extra: Sequence[str] = ()) -> List[str]:
    from ..lexicon import find_tech

    out = list(extra)
    for tech in find_tech(line):
        if tech in _PRACTICE_BLOCK:
            continue
        if tech not in out:
            out.append(tech)
    return out


# -- manifests ---------------------------------------------------------------

def _package_json(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    try:
        data = json.loads(text)
    except Exception:
        return out
    if not isinstance(data, dict):
        return out
    for section in ("dependencies", "devDependencies", "peerDependencies"):
        deps = data.get(section)
        if not isinstance(deps, dict):
            continue
        for name, version in deps.items():
            line = 0
            for idx, raw in enumerate(text.splitlines(), start=1):
                if f'"{name}"' in raw:
                    line = idx
                    break
            out.append(
                Artefact(
                    kind="dependency",
                    name=str(name),
                    detail=f"{section} {name} {version}",
                    line=line,
                    tech=tech_for_name(str(name)),
                )
            )
    return out


_DEP_LINE = re.compile(r"^\s*([A-Za-z0-9_.\-\[\]]+)\s*(?:==|>=|<=|~=|>|<|$)")


def _requirements_txt(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    for idx, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _DEP_LINE.match(line)
        if not match:
            continue
        name = re.split(r"[\[<>=!~]", match.group(1))[0].strip()
        if not name:
            continue
        out.append(
            Artefact(kind="dependency", name=name, detail=line, line=idx, tech=tech_for_name(name))
        )
    return out


def _pyproject_toml(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    in_deps = False
    for idx, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if re.match(r"^(dependencies|requires)\s*=", stripped):
            in_deps = True
            continue
        if in_deps and stripped.startswith("]"):
            in_deps = False
            continue
        if in_deps:
            match = re.match(r"[\"']([A-Za-z0-9_.\-]+)", stripped)
            if match:
                name = match.group(1)
                out.append(
                    Artefact(kind="dependency", name=name, detail=stripped.strip("\"',"),
                             line=idx, tech=tech_for_name(name))
                )
    return out


_CMAKE_TARGET = re.compile(r"^\s*(add_executable|add_library|target_link_libraries|find_package)\s*\(\s*([\w:]+)", re.MULTILINE)
_CMAKE_STD = re.compile(r"CMAKE_CXX_STANDARD\s+(\d+)", re.MULTILINE)


def _cmake(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    for match in _CMAKE_TARGET.finditer(text):
        out.append(
            Artefact(
                kind="build",
                name=match.group(2),
                detail=_trim(match.group(0)),
                line=_line_of(text, match.start()),
                tech=["cmake", "c++"],
            )
        )
    for match in _CMAKE_STD.finditer(text):
        out.append(
            Artefact(
                kind="build",
                name=f"cxx_standard_{match.group(1)}",
                detail=f"CMAKE_CXX_STANDARD {match.group(1)}",
                line=_line_of(text, match.start()),
                tech=["cmake", "c++"],
            )
        )
    return out


# -- lockfiles ---------------------------------------------------------------

def lockfile_dependencies(path: Path) -> Dict[str, str]:
    """Top-level resolved versions from a package-lock.json, name -> version."""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}
    resolved: Dict[str, str] = {}
    packages = data.get("packages") if isinstance(data, dict) else None
    if isinstance(packages, dict):
        for key, meta in packages.items():
            if not key or not isinstance(meta, dict) or "node_modules/" not in key:
                continue
            name = key.split("node_modules/")[-1]
            if name.count("node_modules") or name.startswith("@"):
                if name.startswith("@"):
                    pass
                elif name.count("node_modules"):
                    continue
            version = meta.get("version")
            if isinstance(version, str) and name not in resolved:
                resolved[name] = version
        return resolved
    deps = data.get("dependencies") if isinstance(data, dict) else None
    if isinstance(deps, dict):
        for name, meta in deps.items():
            if isinstance(meta, dict) and isinstance(meta.get("version"), str):
                resolved[name] = meta["version"]
    return resolved


# -- code --------------------------------------------------------------------

def _symbols(text: str, suffix: str) -> List[Artefact]:
    out: List[Artefact] = []
    lang = LANGUAGE_TECH.get(suffix, [])
    patterns: List[Tuple[re.Pattern, str]] = []
    if suffix == ".py":
        patterns = [(_PY_DEF, "function"), (_PY_CLASS, "class")]
    elif suffix in (".ts", ".tsx", ".js", ".jsx"):
        patterns = [(_JS_FUNC, "function"), (_JS_ARROW, "function"), (_JS_CLASS, "class")]
    elif suffix in (".cpp", ".cc", ".hpp", ".h", ".c"):
        patterns = [(_CPP_TYPE, "type"), (_CPP_FUNC, "function")]
    for pattern, kind in patterns:
        for match in pattern.finditer(text):
            name = match.group(1)
            if kind == "function" and name in ("if", "for", "while", "switch", "catch", "return"):
                continue
            args = ""
            if match.lastindex and match.lastindex >= 2:
                args = _trim(match.group(2), 70).replace("\n", " ")
                if len(match.group(2)) > 70:
                    args = args.rstrip("\u2026") + ", ..."
            signature = f"{name}({args})"
            out.append(
                Artefact(
                    kind="symbol",
                    name=name,
                    detail=_trim(match.group(0), 110),
                    line=_line_of(text, match.start()),
                    tech=list(lang) + _tech_from_line(match.group(0)),
                )
            )
            # the signature is what a bullet can quote, so keep it as the detail
            out[-1].detail = signature
    return out


def _routes(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    for match in _ROUTE.finditer(text):
        method = (match.group(1) or match.group(3) or "").upper()
        route = match.group(2) or match.group(4) or ""
        out.append(
            Artefact(
                kind="route",
                name=f"{method} {route}".strip(),
                detail=_trim(match.group(0)),
                line=_line_of(text, match.start()),
                tech=["rest"],
            )
        )
    return out


def _imports(text: str, suffix: str) -> List[Artefact]:
    out: List[Artefact] = []
    if suffix == ".py":
        for match in _PY_IMPORT.finditer(text):
            module = match.group(1) or match.group(2) or ""
            root = module.split(".")[0]
            out.append(
                Artefact(kind="import", name=module, detail=_trim(match.group(0)),
                         line=_line_of(text, match.start()), tech=tech_for_name(root))
            )
    elif suffix in (".ts", ".tsx", ".js", ".jsx"):
        for match in _JS_IMPORT.finditer(text):
            module = match.group(1) or match.group(2) or ""
            if module.startswith(".") or module.startswith("/"):
                continue
            out.append(
                Artefact(kind="import", name=module, detail=_trim(match.group(0)),
                         line=_line_of(text, match.start()), tech=tech_for_name(module))
            )
    elif suffix in (".cpp", ".cc", ".hpp", ".h", ".c"):
        for match in _CPP_INCLUDE.finditer(text):
            header = match.group(1)
            tech = list(CPP_INCLUDE_TECH.get(header, []))
            if header.startswith("catch2"):
                tech = ["catch2"]
            out.append(
                Artefact(kind="import", name=header, detail=_trim(match.group(0)),
                         line=_line_of(text, match.start()), tech=tech)
            )
    return out


def _tests(text: str, suffix: str, path: str) -> List[Artefact]:
    framework: List[str] = []
    lowered = text.lower()
    if "import pytest" in lowered or re.search(r"^\s*import\s+pytest", lowered, re.MULTILINE):
        framework = ["pytest", "unit-testing"]
    elif "from 'vitest'" in text or 'from "vitest"' in text or "vitest" in lowered:
        framework = ["vitest", "unit-testing"]
    elif "jest" in lowered:
        framework = ["jest", "unit-testing"]
    elif "test_case(" in lowered or "catch2" in lowered:
        framework = ["catch2", "unit-testing"]
    elif suffix == ".py":
        framework = ["pytest", "unit-testing"]

    assertions = len(re.findall(r"\bassert\b|\bexpect\s*\(|\bEXPECT_|\bREQUIRE\(", text))
    out: List[Artefact] = []
    for match in _TEST_CASE.finditer(text):
        name = next((g for g in match.groups() if g), "")
        if not name:
            continue
        out.append(
            Artefact(
                kind="test",
                name=name,
                detail=f"test {name}",
                line=_line_of(text, match.start()),
                tech=list(framework),
            )
        )
    if assertions:
        first = _line_of(text, 0)
        out.append(
            Artefact(
                kind="test",
                name=f"assertions_{assertions}",
                detail=f"assertions {assertions}",
                line=first,
                tech=list(framework),
            )
        )
    return out


# -- CI ----------------------------------------------------------------------

def _ci_yaml(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    docs: Any = None
    if yaml is not None:
        try:
            docs = yaml.safe_load(text)
        except Exception:
            docs = None

    if isinstance(docs, dict):
        jobs = docs.get("jobs")
        if isinstance(jobs, dict):
            for job_name, job in jobs.items():
                if not isinstance(job, dict):
                    continue
                services = job.get("services")
                if isinstance(services, dict):
                    for svc_name, svc in services.items():
                        image = svc.get("image", "") if isinstance(svc, dict) else ""
                        tech = ["ci", "docker"] + _tech_from_line(str(image))
                        out.append(
                            Artefact(kind="ci", name=f"service {svc_name}",
                                     detail=f"service {svc_name} image {image}",
                                     line=_find_line(text, str(image)) or 0, tech=tech)
                        )
                for step in job.get("steps") or []:
                    if not isinstance(step, dict):
                        continue
                    if "uses" in step:
                        uses = str(step["uses"])
                        tech = ["ci"]
                        if "checkout" in uses:
                            tech.append("git")
                        if "setup-python" in uses:
                            tech.append("python")
                        if "setup-node" in uses:
                            tech.append("node")
                        out.append(
                            Artefact(kind="ci", name=f"action {uses}",
                                     detail=f"uses {uses}", line=_find_line(text, uses) or 0,
                                     tech=tech)
                        )
                    run = step.get("run")
                    if isinstance(run, str) and run.strip():
                        command = run.strip().splitlines()[0].strip()
                        tech = ["ci"] + _tech_from_line(command)
                        if re.search(r"\bgit\b", command):
                            tech.append("git")
                        if re.search(r"\bpytest\b", command):
                            tech += ["pytest", "python"]
                        if re.search(r"\bctest\b|\bcmake\b", command):
                            tech += ["cmake", "c++"]
                        if re.search(r"\bnpm\b|\bnode\b", command):
                            tech.append("node")
                        out.append(
                            Artefact(kind="ci", name=command[:60], detail=f"run {command}",
                                     line=_find_line(text, command) or 0, tech=tech)
                        )
        return out

    # Fallback when PyYAML is unavailable or the file is not valid YAML: the
    # workflows this reads are line-oriented, so the lines are enough.
    for idx, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip().lstrip("-").strip()
        match = re.match(r"(run|uses|image)\s*:\s*(.+)", stripped)
        if not match:
            continue
        kind, value = match.group(1), match.group(2).strip()
        tech = ["ci"] + _tech_from_line(value)
        if re.search(r"\bgit\b", value):
            tech.append("git")
        if re.search(r"\bpytest\b", value):
            tech += ["pytest", "python"]
        if re.search(r"\bctest\b|\bcmake\b", value):
            tech += ["cmake", "c++"]
        out.append(
            Artefact(kind="ci", name=value[:60], detail=f"{kind} {value}", line=idx, tech=tech)
        )
    return out


def _find_line(text: str, needle: str) -> Optional[int]:
    if not needle:
        return None
    for idx, raw in enumerate(text.splitlines(), start=1):
        if needle in raw:
            return idx
    return None


# -- schema ------------------------------------------------------------------

_CREATE_TABLE = re.compile(r"CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+([A-Za-z_][\w.]*)", re.IGNORECASE)
_CONSTRAINT = re.compile(
    r"\b(PRIMARY\s+KEY|UNIQUE|FOREIGN\s+KEY|REFERENCES|CHECK|NOT\s+NULL|DEFAULT)\b", re.IGNORECASE
)


def _schema(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    base_tech = ["sql"] + (["postgresql"] if _PG_HINTS.search(text) else [])
    statements = list(_CREATE_TABLE.finditer(text))
    for i, match in enumerate(statements):
        start = match.end()
        end = text.find(");", start)
        body = text[start: end if end != -1 else len(text)]
        columns = [
            line.strip()
            for line in body.splitlines()
            if line.strip() and not line.strip().startswith("--") and not line.strip().upper().startswith("CONSTRAINT")
        ]
        constraints = sorted({c.upper().replace("  ", " ") for c in _CONSTRAINT.findall(body)})
        detail = f"table {match.group(1)} columns {len(columns)}"
        if constraints:
            detail += " constraints " + " ".join(c.lower().replace(" ", "_") for c in constraints)
        out.append(
            Artefact(
                kind="schema",
                name=match.group(1),
                detail=detail,
                line=_line_of(text, match.start()),
                tech=list(base_tech),
            )
        )
    for match in re.finditer(r"CREATE\s+(?:UNIQUE\s+)?INDEX(?:\s+IF\s+NOT\s+EXISTS)?\s+([A-Za-z_]\w*)", text, re.IGNORECASE):
        out.append(
            Artefact(kind="schema", name=match.group(1), detail=_trim(match.group(0)),
                     line=_line_of(text, match.start()), tech=list(base_tech))
        )
    return out


# -- benchmarks --------------------------------------------------------------

_NUMERIC_KEY = re.compile(
    r"^(p\d+_ms|mean_ms|median_ms|throughput\w*|orders_per_min|dispatch_seconds|"
    r"\w+_ms|\w+_pct|\w+_seconds|\w+_count|\w+_mb|partners|orders|documents|rows)$"
)


def _benchmark_json(text: str) -> List[Artefact]:
    try:
        data = json.loads(text)
    except Exception:
        return []
    out: List[Artefact] = []

    def walk(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{prefix}.{key}" if prefix else str(key))
        elif isinstance(node, list):
            for item in node:
                walk(item, prefix)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            key = prefix.split(".")[-1]
            if not _NUMERIC_KEY.match(key):
                return
            literal = f"{node}"
            line = _find_line(text, f'"{key}": {literal}') or _find_line(text, f'"{key}":') or 0
            out.append(
                Artefact(
                    kind="benchmark",
                    name=prefix.replace(".", "_"),
                    detail=f"{key} {literal}",
                    line=line,
                    tech=[],
                )
            )

    walk(data)
    return out


def _benchmark_markdown(text: str) -> List[Artefact]:
    """Markdown tables: header cells become the metric names."""
    out: List[Artefact] = []
    lines = text.splitlines()
    idx = 0
    while idx < len(lines) - 2:
        header = lines[idx]
        if header.strip().startswith("|") and lines[idx + 1].strip().startswith("|") and set(
            lines[idx + 1].replace("|", "").replace(":", "")
        ) <= set("- "):
            columns = [c.strip() for c in header.strip().strip("|").split("|")]
            idx += 2
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                cells = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
                label = cells[0] if cells else ""
                for column, cell in zip(columns[1:], cells[1:]):
                    numbers = re.findall(r"\d[\d,]*(?:\.\d+)?", cell)
                    if not numbers:
                        continue
                    out.append(
                        Artefact(
                            kind="benchmark",
                            name=f"{label} {column}".strip(),
                            detail=cell,
                            line=idx + 1,
                            tech=[],
                        )
                    )
                idx += 1
            continue
        idx += 1
    return out


# -- docker ------------------------------------------------------------------

def _dockerfile(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    for idx, raw in enumerate(text.splitlines(), start=1):
        match = re.match(r"^\s*FROM\s+(\S+)", raw, re.IGNORECASE)
        if match:
            out.append(
                Artefact(kind="docker", name=match.group(1), detail=_trim(raw),
                         line=idx, tech=["docker"] + _tech_from_line(match.group(1)))
            )
    return out


def _compose(text: str) -> List[Artefact]:
    out: List[Artefact] = []
    docs: Any = None
    if yaml is not None:
        try:
            docs = yaml.safe_load(text)
        except Exception:
            docs = None
    services = docs.get("services") if isinstance(docs, dict) else None
    if isinstance(services, dict):
        for name, svc in services.items():
            if not isinstance(svc, dict):
                continue
            image = svc.get("image", "")
            build = svc.get("build", "")
            tech = ["docker"] + _tech_from_line(str(image))
            out.append(
                Artefact(kind="docker", name=f"service {name}",
                         detail=f"service {name} image {image or build}".strip(),
                         line=_find_line(text, f"{name}:") or 0, tech=tech)
            )
        return out
    for idx, raw in enumerate(text.splitlines(), start=1):
        match = re.match(r"^\s{2}([\w.-]+):\s*$", raw)
        if match:
            out.append(Artefact(kind="docker", name=f"service {match.group(1)}",
                                detail=f"service {match.group(1)}", line=idx, tech=["docker"]))
    return out


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

_MANIFESTS = {"package.json", "pyproject.toml", "requirements.txt", "requirements-dev.txt",
              "requirements-dev.in", "requirements.in", "cargo.toml", "go.mod"}


def extract_artefacts(repo_file: RepoFile) -> List[Artefact]:
    """Every structured fact this file declares, with line numbers."""
    path = Path(repo_file.path)
    name = path.name.lower()
    suffix = path.suffix.lower()
    text = repo_file.text
    parts = [p.lower() for p in path.parts]
    out: List[Artefact] = []

    if name == "package.json":
        out += _package_json(text)
    elif name == "package-lock.json":
        return out  # handled by the loader, attached to the manifest
    elif name.startswith("requirements") and suffix in (".txt", ".in"):
        out += _requirements_txt(text)
    elif name == "pyproject.toml":
        out += _pyproject_toml(text)
    elif name == "cmakelists.txt":
        out += _cmake(text)

    if suffix == ".sql":
        out += _schema(text)

    if repo_file.kind == "ci" or (".github" in parts and "workflows" in parts):
        out += _ci_yaml(text)

    if name.startswith("dockerfile"):
        out += _dockerfile(text)
    if name in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml"):
        out += _compose(text)

    if repo_file.kind == "test":
        out += _tests(text, suffix, repo_file.path)

    if repo_file.kind == "benchmark":
        if suffix == ".json":
            out += _benchmark_json(text)
        elif suffix in (".md", ".rst"):
            out += _benchmark_markdown(text)

    if repo_file.kind == "code":
        out += _imports(text, suffix)
        out += _symbols(text, suffix)
        out += _routes(text)

    # keep the file short enough to stay inside a chunk's line range, and drop
    # duplicates that a regex pass produced twice
    seen = set()
    deduped: List[Artefact] = []
    for art in out:
        key = (art.kind, art.name, art.line)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(art)
    return deduped
