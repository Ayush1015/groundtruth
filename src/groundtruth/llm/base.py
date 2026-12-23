"""The one thing the graph needs from a language model.

The pipeline never asks a model for a final answer. It asks for a draft, and
every draft is then checked against retrieved evidence by deterministic code.
Swapping the model changes the drafts, not the safety property.
"""

from __future__ import annotations

from typing import List, Protocol, Sequence

from ..types import EvidenceChunk, Requirement


class LLMAdapter(Protocol):
    name: str

    def draft_claim(self, requirement: Requirement, evidence: Sequence[EvidenceChunk]) -> str:
        """Return one resume bullet for this requirement, or "" to skip it."""
