"""Turn a job description into a list of requirements.

Deliberately rule-based. A model-based parser would add a second place where
things can be invented, and the eval needs the requirement list to be the same
on every run so that differences in the numbers come from the drafter and the
verifier, not from parsing noise.
"""

from __future__ import annotations

import re
from typing import List

from .lexicon import find_tech
from .text import STOPWORDS, raw_tokens
from .types import Requirement

REQUIREMENT_CUES = (
    "experience", "proficien", "familiar", "knowledge of", "understanding of",
    "hands-on", "hands on", "exposure", "comfortable with", "working with",
    "strong in", "skilled in", "ability to", "must have", "required",
    "you have", "you will use", "bonus", "nice to have", "plus",
)

_MAX_REQUIREMENTS = 14


def _units(jd_text: str) -> List[str]:
    lines = []
    for line in jd_text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*•\u2022\d.)\s]+", "", line).strip()
        if not line:
            continue
        for piece in re.split(r"(?<=[.;])\s+(?=[A-Z])", line):
            piece = piece.strip()
            if piece:
                lines.append(piece)
    return lines


def _label(unit: str) -> str:
    """A short keyword for a requirement that names no known technology."""
    low = unit.lower()
    for cue in ("experience with", "knowledge of", "understanding of", "familiarity with",
                "proficiency in", "exposure to", "comfortable with", "ability to"):
        if cue in low:
            low = low.split(cue, 1)[1]
            break
    words = [w for w in re.findall(r"[a-z][a-z0-9+#.\-]*", low) if w not in STOPWORDS]
    return " ".join(words[:3]) or "general"


def parse_jd(jd_text: str, title: str = "") -> List[Requirement]:
    requirements: List[Requirement] = []
    seen = set()

    for unit in _units(jd_text):
        low = unit.lower()
        tech = find_tech(unit)
        has_cue = any(cue in low for cue in REQUIREMENT_CUES)
        if not tech and not has_cue:
            continue
        if not tech and len(raw_tokens(unit)) < 4:
            continue

        keyword = tech[0] if tech else _label(unit)
        if keyword in seen:
            # same technology asked for twice: keep the first, it is usually
            # the primary phrasing
            continue
        seen.add(keyword)
        requirements.append(
            Requirement(
                requirement_id=f"r{len(requirements) + 1}",
                text=unit.rstrip(".;"),
                keyword=keyword,
                tech=tech,
            )
        )
        if len(requirements) >= _MAX_REQUIREMENTS:
            break
    return requirements
