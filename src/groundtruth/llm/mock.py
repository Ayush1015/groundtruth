"""Deterministic offline drafter.

It drafts the way an eager model does: for every requirement it looks for
evidence that can carry a bullet, writes one, and when it cannot find any it
declines. Declining is recorded, not hidden: `stats.skipped` counts the
requirements the drafter would not touch, which is why the eval can separate
"we said nothing" from "we said something false".

Two sources of evidence, in order:

1. **A prose line** that names the technology, quoted from a README, docstring
   or benchmark note. This is what v0.1 did and it produces the best-reading
   offline bullets.
2. **An artefact** (v0.2): a dependency, a lockfile pin, an import, a function
   signature, a route, a test case, a CI step, a SQL table, a benchmark number
   or a Docker image. A requirement no longer needs a sentence to match; it can
   match a declaration. The bullet is built from the artefact's own literals, so
   every content word in it is grounded by construction.

Two modes:

`evidence_first` (default) uses both sources.
`eager` ignores retrieval entirely and writes every bullet from the requirement
text. It is the pessimistic baseline: run it to see what the verifier refuses
when the drafter does no grounding work at all.

No network, no key, identical output on every machine.
"""

from __future__ import annotations

import re
from pathlib import Path as _Path
from typing import List, Optional, Sequence, Tuple

from ..lexicon import tech_forms
from ..types import Artefact, EvidenceChunk, Requirement
from ..verify.verifier import check_claim

VERBS = ["Built", "Implemented", "Wrote", "Designed", "Extended", "Tested"]

_CODE_START = re.compile(
    r"^(def |class |import |from |const |let |var |function |export |if |for |while |return "
    r"|#include|template|namespace|npm |node |python3? |pip |docker |curl |cmake |git |cd |"
    r"export |sudo |apt |make )"
)
_COMMENT_PREFIX = re.compile(r"^(#+|//+|/\*+|\*+|--+|\"\"\"|''')")
_CODE_HINTS = ("()", "{", "}", "};", " = ", "std::", "->", "=>", "&&", "||", "==", "|", "├", "└", "│", "`")
_NEGATIVE_START = re.compile(
    r"^(no|not|never|without|there is no|does not|doesn't|cannot|can't|isn't|no longer)\b",
    re.IGNORECASE,
)
_BOILERPLATE_START = re.compile(
    r"^(requirements?:|optional:|note:|see |read |run |install |usage:|output:|example|requires )",
    re.IGNORECASE,
)
# A line that says something, rather than naming a dependency.
_PROSE_VERB = re.compile(
    r"\b(is|are|was|were|uses|provides|implements|verifies|rejects|stores|records|includes|"
    r"builds|ships|handles|writes|exposes|applies|returns|supports|allows|makes|takes|holds|"
    r"wraps|validates|matches|merges|resolves|marks|flags|reconciles|persists|computes|scores|"
    r"ranks|filters|seeds|spawns|drains|cancels|retries|enforces|guards|prevents|keeps|runs|"
    r"starts|sends|receives|accepts|declines|releases|allocates|dispatches|indexes|queries|"
    r"measures|tracks|covers|checks|reports|drives|turns|reads|parses|maps|compares|derives)\b",
    re.IGNORECASE,
)
_THIRD_PERSON_START = re.compile(
    r"^(uses|provides|implements|verifies|rejects|stores|records|includes|builds|ships|handles|"
    r"writes|exposes|applies|returns|supports|allows|makes|takes|holds|wraps|validates|matches|"
    r"merges|resolves|marks|flags|reconciles|persists|computes|scores|ranks|filters|seeds|spawns|"
    r"drains|cancels|retries|enforces|guards|prevents|keeps|runs|starts|sends|receives|accepts|"
    r"declines|releases|allocates|dispatches|indexes|queries|measures|tracks|covers|checks|"
    r"reports|drives|turns|reads|parses|maps|compares|derives)\b",
    re.IGNORECASE,
)
_SETUP_HINTS = (
    "pip ", " -m ", ".exe", "npm ", "venv", "sudo", "cmake ", "git clone", "curl ",
    "https://", "http://", "\\",
)
_DOC_START = ("#", "//", "/*", "*", '"""', "'''", "--")


_BULLET = re.compile(r"^[-*+]\s+")
_LABEL = re.compile(r"^(requirements?|optional|note|requires)\s*:\s*", re.IGNORECASE)


def _clean(line: str) -> str:
    line = line.strip()
    line = _BULLET.sub("", line)
    line = _COMMENT_PREFIX.sub("", line).strip()
    return line.strip("\"'` ").strip()


def _usable(line: str, min_words: int = 6, min_chars: int = 40) -> bool:
    if not (min_chars <= len(line) <= 220):
        return False
    if line.endswith(":") or _CODE_START.match(line):
        return False
    if any(hint in line for hint in _CODE_HINTS):
        return False
    if _NEGATIVE_START.match(line):
        return False
    if any(hint in line for hint in _SETUP_HINTS):
        return False
    # a quotable line is prose: it opens with a capital and is not a list of
    # settings, a type annotation or a shell command
    if not line[:1].isupper():
        return False
    # "The two jobs Redis does" reads as a fragment once a verb is put in front
    # of it, so a line that opens with a determiner is not quotable
    if re.match(r"^(The|This|These|Those|It|A|An|There)\b", line):
        return False
    if any(ch in line for ch in ("(", ")", "=", ";", "\t", "**")):
        return False
    if not line.endswith((".", "!", "?")):
        return False
    return len([w for w in line.split() if len(w) > 2]) >= min_words


def _reads_like_prose(line: str) -> bool:
    return (
        line[:1].isupper()
        and bool(_PROSE_VERB.search(line))
        and not _BOILERPLATE_START.match(line)
        and line.endswith(".")
    )


def _mentions(text: str, forms: Sequence[str]) -> bool:
    low = text.lower()
    for form in forms:
        pattern = r"(?<![a-z0-9+#])" + re.escape(form.strip()) + r"(?![a-z0-9+#])"
        if re.search(pattern, low):
            return True
    return False


def _score(line: str, kind: str, position: int) -> float:
    score = 10.0                                  # it names the technology
    if _reads_like_prose(line):
        score += 6.0
    if kind in ("readme", "benchmark"):
        score += 3.0
    if line.endswith("."):
        score += 2.0
    if 60 <= len(line) <= 180:
        score += 1.0
    if _BOILERPLATE_START.match(line):
        score -= 5.0
    return score - 0.6 * position


def _display_form(requirement: Requirement) -> str:
    """Use the requirement's own capitalisation: Python, FastAPI, PostgreSQL."""
    for form in tech_forms(requirement.keyword) + [requirement.keyword]:
        match = re.search(re.escape(form.strip()), requirement.text, re.IGNORECASE)
        if match:
            return match.group(0)
    return requirement.keyword


def _best_line(evidence: Sequence[EvidenceChunk], forms: Sequence[str]) -> Optional[str]:
    """Best line that names the technology. None when no line names it."""
    best: Optional[Tuple[float, str]] = None
    for position, chunk in enumerate(evidence):
        for raw_line in chunk.text.splitlines():
            line = _clean(raw_line)
            if not _usable(line) or not _mentions(line, forms):
                continue
            score = _score(line, chunk.kind, position)
            if best is None or score > best[0]:
                best = (score, line)
    return best[1] if best else None


def _doc_line(chunk: EvidenceChunk) -> Optional[str]:
    """The first comment or docstring line of a source file that reads as prose.

    This is the one legitimate way a file's *language* becomes a claim: a .py
    file is Python evidence, and its own docstring is the sentence worth
    quoting. Nothing else is inferred from a path.
    """
    for raw_line in chunk.text.splitlines():
        stripped = raw_line.strip()
        if not stripped.startswith(_DOC_START):
            continue
        line = _clean(stripped)
        if _usable(line, min_words=3, min_chars=25):
            return line
    return None


def _basename(path: str) -> str:
    return _Path(path).name


def _frames(art: Artefact, requirement: Requirement, display: str, chunk: EvidenceChunk) -> List[str]:
    """Candidate bullets for one artefact, best reading first.

    Every frame is built from the artefact's own literals, so the content words
    are grounded before the verifier sees them. The verifier still decides: the
    drafter tries each frame in turn and keeps the first one that passes.
    """
    base = _basename(chunk.path)
    name = art.name
    detail = art.detail

    if art.kind == "dependency":
        return [
            f"Added {name} as a dependency in {base}.",
            f"Added {name} in {base}.",
        ]
    if art.kind == "lockfile":
        version = detail.rsplit(" ", 1)[-1]
        return [
            f"Pinned {name} {version} in {base}.",
            f"Pinned {name} in {base}.",
        ]
    if art.kind == "import":
        return [
            f"Imported {name} in {base}.",
            f"Imported {name}.",
        ]
    if art.kind == "symbol":
        return [
            f"Implemented {detail} in {display}.",
            f"Implemented {detail} in {base}.",
            f"Implemented {detail}.",
        ]
    if art.kind == "route":
        return [
            f"Added a {name} route in {base}.",
            f"Added a {name} route.",
        ]
    if art.kind == "test":
        if name.startswith("assertions_"):
            count = name.split("_", 1)[1]
            return [
                f"Wrote {count} assertions in {base}.",
                f"Wrote {count} assertions.",
            ]
        return [
            f"Wrote {name} in {base}.",
            f"Wrote {name}.",
        ]
    if art.kind == "ci":
        command = detail[4:] if detail.lower().startswith("run ") else detail
        return [
            f"Added a CI step that runs {command}.",
            f"Added a CI step for {name}.",
        ]
    if art.kind == "schema":
        return [
            f"Created the {name} table in {base}.",
            f"Created the {name} table.",
        ]
    if art.kind == "benchmark":
        value = detail.split(" ")[-1]
        return [
            f"Measured {name} at {value}.",
            f"Measured {name}.",
        ]
    if art.kind == "docker":
        # A compose service running postgres is Docker evidence, not PostgreSQL
        # evidence: the bullet must name what the artefact actually shows.
        if requirement.keyword != "docker":
            return []
        return [
            f"Added a Docker image based on {name} in {base}.",
            f"Added a Docker service for {name}.",
        ]
    if art.kind == "build":
        return [
            f"Added a CMake target {name} in {base}.",
            f"Added a CMake target {name}.",
        ]
    return []


class MockLLM:
    name = "mock"

    def __init__(self, mode: str = "evidence_first", verify_frames: bool = True) -> None:
        self.mode = mode
        self.verify_frames = verify_frames
        self._counter = 0
        self.last_ground = ""

    def _verb(self) -> str:
        self._counter += 1
        return VERBS[self._counter % len(VERBS)]

    # -- artefact path ---------------------------------------------------
    def _artefact_bullet(self, requirement: Requirement, evidence: Sequence[EvidenceChunk]) -> Optional[Tuple[str, str]]:
        display = _display_form(requirement)
        for chunk in evidence:
            for art in chunk.artefacts:
                if requirement.keyword not in art.tech:
                    continue
                for text in _frames(art, requirement, display, chunk):
                    if not self.verify_frames:
                        return text, art.kind
                    if check_claim(text, evidence).passed:
                        return text, art.kind
        return None

    def draft_claim(self, requirement: Requirement, evidence: Sequence[EvidenceChunk]) -> str:
        forms = tech_forms(requirement.keyword) + [requirement.keyword]
        self.last_ground = ""

        if self.mode == "eager":
            self.last_ground = "prose"
            return f"{self._verb()} {requirement.text.rstrip('.')} across production services."

        line = _best_line(evidence, forms)
        if line:
            body = _LABEL.sub("", line.rstrip(".")).strip()
            if body[:1].islower():
                body = body[:1].upper() + body[1:]
            self.last_ground = "prose"
            if _THIRD_PERSON_START.match(body):
                return f"{body}."
            return f"{self._verb()} {body}."

        display = _display_form(requirement)
        for chunk in evidence:
            if chunk.kind != "code":
                continue
            if not (_mentions(chunk.meta_text, forms) or _mentions(chunk.path, forms)):
                continue
            doc = _doc_line(chunk)
            if doc:
                self.last_ground = "prose"
                return f"{self._verb()} {doc.rstrip('.')} in {display}."

        artefact = self._artefact_bullet(requirement, evidence)
        if artefact is not None:
            text, kind = artefact
            self.last_ground = f"artefact:{kind}"
            return text

        return ""
