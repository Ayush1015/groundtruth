"""The Gemini path, tested without a key and without a network."""

import json

import httpx
import pytest

from groundtruth.llm.factory import FallbackLLM, build_llm
from groundtruth.llm.gemini import GeminiLLM, GeminiUnavailable
from groundtruth.llm.mock import MockLLM
from groundtruth.types import EvidenceChunk, Requirement


def evidence() -> EvidenceChunk:
    return EvidenceChunk(
        "c1", "repo", "README.md", "readme", 1, 3,
        "Verifies timestamped HMAC signatures against the raw request bytes.",
    )


def requirement() -> Requirement:
    return Requirement("r1", "Experience with webhook signature verification", "hmac", ["hmac"])


def transport(reply, status=200, seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=reply)

    return httpx.MockTransport(handler)


def ok_reply(text: str):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def test_gemini_returns_the_bullet_and_cleans_markdown():
    seen = []
    llm = GeminiLLM(api_key="test-key", transport=transport(ok_reply('```\n- "Verified HMAC signatures."\n```'), seen=seen))
    draft = llm.draft_claim(requirement(), [evidence()])
    assert draft == "Verified HMAC signatures."
    assert seen and seen[0].url.params["key"] == "test-key"
    assert "facts stated" in seen[0].content.decode()


def test_the_key_never_appears_in_an_error():
    def handler(request):
        raise httpx.ConnectError("boom")

    llm = GeminiLLM(api_key="super-secret-key", transport=httpx.MockTransport(handler), retries=0)
    with pytest.raises(GeminiUnavailable) as err:
        llm.draft_claim(requirement(), [evidence()])
    assert "super-secret-key" not in str(err.value)


def test_missing_key_is_an_error_not_a_silent_empty_answer():
    llm = GeminiLLM(api_key=None, transport=transport(ok_reply("x")))
    llm.api_key = None
    with pytest.raises(GeminiUnavailable):
        llm.draft_claim(requirement(), [evidence()])


def test_a_failed_call_falls_back_to_the_offline_drafter():
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    primary = GeminiLLM(api_key="k", transport=httpx.MockTransport(handler), retries=0)
    llm = FallbackLLM(primary, MockLLM())
    draft = llm.draft_claim(requirement(), [evidence()])
    assert draft
    assert llm.primary_failed == 1
    assert llm.fallback_used == 1


def test_an_empty_answer_also_falls_back():
    primary = GeminiLLM(api_key="k", transport=transport({"candidates": []}))
    llm = FallbackLLM(primary, MockLLM())
    assert llm.draft_claim(requirement(), [evidence()])
    assert llm.fallback_used == 1


def test_auto_uses_offline_without_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert build_llm("auto").name == "mock"


def test_auto_uses_gemini_with_a_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    llm = build_llm("auto")
    assert isinstance(llm, FallbackLLM)
    assert llm.name == "gemini+offline"


def test_a_gemini_bullet_is_verified_like_any_other():
    from groundtruth.verify.verifier import check_claim

    bullet = "Verified HMAC signatures for 40000 events."
    result = check_claim(bullet, [evidence()])
    assert not result.passed
    assert "40000" in result.unsupported_numbers
