"""Core data structures passed between graph nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path as _Path
from typing import Any, Dict, List, Optional

# A file's extension is evidence of the language it is written in, and a file
# under tests/ is evidence that tests exist. The verifier is allowed to use
# that, so long as it says so: `meta_text` is what makes it explicit.
LANGUAGE_BY_SUFFIX: Dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".cpp": "cpp c++",
    ".cc": "cpp c++",
    ".c": "c",
    ".hpp": "cpp c++",
    ".h": "cpp c++",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".sql": "sql",
    ".sh": "shell bash",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".json": "json",
}


@dataclass
class Artefact:
    """One structured fact extracted from a file.

    v0.2's answer to the coverage problem. A README's setup instructions are not
    evidence of a skill, but a dependency in a manifest, a test case that
    asserts something, a CI step that runs a command, a SQL table definition, a
    benchmark number and a function signature all are. An artefact is that fact
    made explicit: a kind, a literal name, the line it came from and the
    canonical technologies it evidences.

    The artefact is rendered into the chunk's ground text, so the verifier can
    see it and a reader of the citation can see why a claim was allowed.
    """

    kind: str                      # dependency | lockfile | import | symbol | route |
                                   # test | ci | schema | benchmark | docker | language
    name: str                      # literal identifier, e.g. "express", "create_app"
    detail: str = ""               # the literal source line, trimmed
    line: int = 0                  # line number inside the file
    tech: List[str] = field(default_factory=list)   # canonical technologies

    def render(self) -> str:
        parts = [f"artefact {self.kind} {self.name}"]
        if self.tech:
            parts.append("tech " + " ".join(self.tech))
        if self.detail:
            parts.append(self.detail)
        return " ".join(parts).strip()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "detail": self.detail,
            "line": self.line,
            "tech": list(self.tech),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Artefact":
        return cls(
            kind=raw.get("kind", ""),
            name=raw.get("name", ""),
            detail=raw.get("detail", ""),
            line=int(raw.get("line", 0)),
            tech=list(raw.get("tech", [])),
        )


@dataclass
class EvidenceChunk:
    """One retrievable unit of repository evidence."""

    chunk_id: str
    repo: str
    path: str
    kind: str            # code | readme | test | benchmark | config | schema | ci | other
    start_line: int
    end_line: int
    text: str
    artefacts: List[Artefact] = field(default_factory=list)

    def cite(self) -> str:
        return f"{self.repo}/{self.path}:{self.start_line}-{self.end_line}"

    @property
    def meta_text(self) -> str:
        """Facts about the file that are evidence in their own right."""
        suffix = _Path(self.path).suffix.lower()
        parts = [f"repo {self.repo}", f"path {self.path}", f"kind {self.kind}"]
        language = LANGUAGE_BY_SUFFIX.get(suffix)
        if language:
            parts.append(f"language {language}")
        return " ".join(parts)

    @property
    def artefact_text(self) -> str:
        return "\n".join(a.render() for a in self.artefacts)

    def ground_text(self) -> str:
        """Everything the verifier may treat as evidence for this chunk."""
        block = self.artefact_text
        if block:
            return self.meta_text + "\n" + block + "\n" + self.text
        return self.meta_text + "\n" + self.text

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "repo": self.repo,
            "path": self.path,
            "kind": self.kind,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "text": self.text,
            "citation": self.cite(),
            "artefacts": [a.to_dict() for a in self.artefacts],
        }


@dataclass
class Requirement:
    """One thing a job description asks for."""

    requirement_id: str
    text: str
    keyword: str                 # canonical technology or short label
    tech: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requirement_id": self.requirement_id,
            "text": self.text,
            "keyword": self.keyword,
            "tech": self.tech,
        }


@dataclass
class Claim:
    """A drafted resume bullet, before or after verification."""

    claim_id: str
    requirement_id: str
    text: str
    evidence_ids: List[str]
    drafted_by: str = "mock"
    decision: str = "pending"          # pending | accepted | rewritten | refused
    reasons: List[str] = field(default_factory=list)
    unsupported_terms: List[str] = field(default_factory=list)
    unsupported_numbers: List[str] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    # which acceptance path let this through: "span" (verbatim run) or
    # "paraphrase" (vocabulary present, order free, in one region). Empty when
    # the claim was refused.
    accepted_by: str = ""
    ground: str = ""                   # "prose" | artefact kind, for the eval breakdown

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "requirement_id": self.requirement_id,
            "text": self.text,
            "evidence_ids": self.evidence_ids,
            "drafted_by": self.drafted_by,
            "decision": self.decision,
            "reasons": self.reasons,
            "unsupported_terms": self.unsupported_terms,
            "unsupported_numbers": self.unsupported_numbers,
            "citations": self.citations,
            "accepted_by": self.accepted_by,
            "ground": self.ground,
        }


@dataclass
class DraftResult:
    """Everything one JD run produced."""

    jd_title: str
    requirements: List[Requirement] = field(default_factory=list)
    claims: List[Claim] = field(default_factory=list)
    refused: List[Claim] = field(default_factory=list)

    @property
    def accepted(self) -> List[Claim]:
        return [c for c in self.claims if c.decision in ("accepted", "rewritten")]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "jd_title": self.jd_title,
            "requirements": [r.to_dict() for r in self.requirements],
            "accepted": [c.to_dict() for c in self.accepted],
            "refused": [c.to_dict() for c in self.refused],
            "stats": {
                "requirements": len(self.requirements),
                "drafted": len(self.claims) + len(self.refused),
                "accepted": len(self.accepted),
                "rewritten": len([c for c in self.claims if c.decision == "rewritten"]),
                "refused": len(self.refused),
            },
        }
