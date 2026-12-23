"""Which drafter runs.

`auto` (the default) uses Gemini when `GEMINI_API_KEY` is set and the offline
drafter when it is not. It wraps Gemini in `FallbackLLM`, so a failed call, a
rate limit or an empty answer degrades to the deterministic drafter for that
requirement instead of losing the run. Verification is identical either way: the
verifier never knows which drafter produced a claim, and it checks Gemini's
bullets exactly as it checks the offline ones.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

from ..types import EvidenceChunk, Requirement
from .base import LLMAdapter
from .gemini import GeminiLLM, GeminiUnavailable
from .mock import MockLLM


class FallbackLLM:
    """Primary drafter, with the offline drafter behind it."""

    def __init__(self, primary: LLMAdapter, fallback: MockLLM) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = f"{getattr(primary, 'name', 'primary')}+offline"
        self.last_ground = ""
        self.primary_ok = 0
        self.primary_failed = 0
        self.fallback_used = 0

    def draft_claim(self, requirement: Requirement, evidence: Sequence[EvidenceChunk]) -> str:
        try:
            text = self.primary.draft_claim(requirement, evidence)
        except GeminiUnavailable:
            text = ""
        except Exception:  # a broken adapter must not take the run down
            text = ""
        if text:
            self.primary_ok += 1
            self.last_ground = getattr(self.primary, "last_ground", "gemini") or "gemini"
            return text
        self.primary_failed += 1
        text = self.fallback.draft_claim(requirement, evidence)
        if text:
            self.fallback_used += 1
            self.last_ground = self.fallback.last_ground or "offline"
        return text

    def stats(self) -> Dict[str, int]:
        return {
            "primary_ok": self.primary_ok,
            "primary_failed": self.primary_failed,
            "fallback_used": self.fallback_used,
        }


def build_llm(kind: str = "auto", mode: str = "evidence_first", **kwargs: Any) -> LLMAdapter:
    kind = (kind or "auto").lower()
    if kind == "mock":
        return MockLLM(mode=mode)
    if kind == "gemini":
        return GeminiLLM(**kwargs)
    if kind == "auto":
        if os.environ.get("GEMINI_API_KEY") or kwargs.get("api_key"):
            return FallbackLLM(GeminiLLM(**kwargs), MockLLM(mode=mode))
        return MockLLM(mode=mode)
    raise ValueError(f"unknown llm adapter: {kind}")
