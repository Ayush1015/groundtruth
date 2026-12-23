"""Gemini adapter: the prose path.

The offline drafter quotes repository lines, so its bullets read like
documentation. This adapter is what turns evidence into a sentence a person
would put on a resume, and v0.2 makes it the default whenever a key is present.

The prompt asks for one bullet and forbids inventing numbers. That is a request,
not a control: the verifier is what actually enforces it, and it applies the same
checks to a Gemini bullet as to an offline one. Nothing here can make the
verifier accept a claim it would otherwise refuse.

The key is read from `GEMINI_API_KEY` and never logged, never written to disk and
never included in an error message: the request URL carries it as a query
parameter, so failures are re-raised with the URL stripped.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence

from ..types import EvidenceChunk, Requirement

DEFAULT_MODEL = "gemini-2.0-flash"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"

PROMPT = """You write resume bullets for a software engineer.

Rewrite the job requirement below as one resume bullet, using ONLY facts stated
in the evidence. Never invent a number, a technology, a scale or a result. Use
the evidence's own words for anything technical. Maximum 30 words. One sentence.
No markdown, no quotation marks, no preamble.

REQUIREMENT: {requirement}

EVIDENCE:
{evidence}

Return only the bullet text."""


class GeminiUnavailable(RuntimeError):
    """The call failed. The caller falls back to the offline drafter."""


def _clean(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    for line in text.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        line = line.strip('"').strip("'").strip()
        if line:
            return line[:300]
    return ""


class GeminiLLM:
    name = "gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 30.0,
        retries: int = 2,
        transport: Any = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model = model or os.environ.get("GT_GEMINI_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.retries = retries
        self.transport = transport
        self.last_ground = ""
        self.calls = 0
        self.errors = 0

    # -- request ---------------------------------------------------------
    def _prompt(self, requirement: Requirement, evidence: Sequence[EvidenceChunk]) -> str:
        block = "\n\n".join(f"[{c.cite()}]\n{c.text[:900]}" for c in evidence[:3])
        return PROMPT.format(requirement=requirement.text, evidence=block or "(none retrieved)")

    def _payload(self, requirement: Requirement, evidence: Sequence[EvidenceChunk]) -> Dict[str, Any]:
        return {
            "contents": [{"parts": [{"text": self._prompt(requirement, evidence)}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 200},
        }

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import httpx

        url = f"{API_ROOT}/{self.model}:generateContent"
        last: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                kwargs: Dict[str, Any] = {"timeout": self.timeout}
                if self.transport is not None:
                    kwargs["transport"] = self.transport
                with httpx.Client(**kwargs) as client:
                    response = client.post(
                        url, params={"key": self.api_key}, json=payload
                    )
                if response.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                if response.status_code >= 400:
                    raise GeminiUnavailable(f"HTTP {response.status_code}")
                return response.json()
            except GeminiUnavailable:
                raise
            except Exception as exc:  # network, timeout, decode
                last = exc
                if attempt < self.retries:
                    time.sleep(0.5 * (2 ** attempt))
                    continue
        raise GeminiUnavailable(type(last).__name__ if last else "request failed")

    # -- adapter ---------------------------------------------------------
    def draft_claim(self, requirement: Requirement, evidence: Sequence[EvidenceChunk]) -> str:
        if not self.api_key:
            raise GeminiUnavailable(
                "GEMINI_API_KEY is not set. Use the offline drafter (GT_LLM=mock) or set the key."
            )
        self.calls += 1
        data = self._post(self._payload(requirement, evidence))
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError):
            self.errors += 1
            return ""
        cleaned = _clean(text)
        self.last_ground = "gemini"
        return cleaned
