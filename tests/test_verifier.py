from groundtruth.types import Claim, EvidenceChunk
from groundtruth.verify.verifier import (
    ACTION_VERBS,
    check_claim,
    rewrite_claim,
    split_clauses,
    verify_claim,
)


def ev(text: str, kind: str = "readme", path: str = "README.md") -> EvidenceChunk:
    return EvidenceChunk("c1", "repo", path, kind, 1, 2, text)


def test_verbatim_claim_passes(hmac_evidence):
    result = check_claim(
        "Verifies timestamped HMAC signatures against the raw request bytes.",
        [hmac_evidence],
    )
    assert result.passed, result.reasons


def test_claim_without_citation_is_refused():
    result = check_claim("Built a payments service.", [])
    assert not result.passed
    assert "no_evidence_cited" in result.reasons


def test_invented_number_is_refused(hmac_evidence):
    result = check_claim(
        "Verifies timestamped HMAC signatures against the raw request bytes for 40,000 events.",
        [hmac_evidence],
    )
    assert not result.passed
    assert "40000" in result.unsupported_numbers


def test_number_present_in_evidence_is_allowed():
    evidence = ev("The guarded path keeps p50 at 1.37 ms across every run.")
    assert check_claim("The guarded path keeps p50 at 1.37 ms.", [evidence]).passed


def test_unknown_technology_is_refused(hmac_evidence):
    result = check_claim(
        "Verifies timestamped HMAC signatures with LangGraph against the raw request bytes.",
        [hmac_evidence],
    )
    assert not result.passed
    assert "langgraph" in result.unsupported_tech


def test_negated_evidence_cannot_support_a_claim():
    evidence = ev("The cache is intentionally in-memory so it requires no Redis or other service.")
    result = check_claim("Uses Redis for caching across the fleet.", [evidence])
    assert not result.passed
    assert "negated_in_evidence" in result.reasons


def test_words_scattered_without_a_span_are_refused():
    evidence = ev("allocation service partner order queue worker dispatch latency score")
    result = check_claim("The service scores every partner and dispatches each order.", [evidence])
    assert not result.passed
    assert "no_verbatim_span" in result.reasons


def test_action_verbs_do_not_need_evidence():
    evidence = ev("Verifies timestamped HMAC signatures against the raw request bytes.")
    assert check_claim("Implemented timestamped HMAC signatures against the raw request bytes.", [evidence]).passed
    assert "implemented" in ACTION_VERBS


def test_nominalisation_is_not_forgiven():
    # "verification" is a content word, so it needs to appear in the evidence
    evidence = ev("Verifies timestamped HMAC signatures against the raw request bytes.")
    assert not check_claim("Implemented verification of HMAC signatures.", [evidence]).passed


def test_short_claims_skip_single_character_terms():
    evidence = ev("C++17 project with a bounded queue and worker threads")
    assert check_claim("C++17 project with a bounded queue.", [evidence]).passed


def test_split_clauses():
    assert split_clauses("Built a service; wrote tests and shipped it") == [
        "Built a service",
        "wrote tests",
        "shipped it",
    ]


def test_rewrite_drops_the_unsupported_clause(hmac_evidence):
    claim = (
        "Verifies timestamped HMAC signatures against the raw request bytes; "
        "handled 90000 requests per second in production"
    )
    rewritten, result = rewrite_claim(claim, [hmac_evidence])
    assert rewritten is not None
    assert "90000" not in rewritten
    assert result.passed


def test_rewrite_gives_up_when_nothing_survives():
    evidence = ev("A small service that reconciles payments.")
    rewritten, result = rewrite_claim("Built a LangGraph agent with 12 MCP tools.", [evidence])
    assert rewritten is None
    assert not result.passed


def test_verify_claim_sets_decisions(hmac_evidence):
    good = Claim("c1", "r1", "Verifies timestamped HMAC signatures against the raw request bytes.", ["c1"])
    verify_claim(good, [hmac_evidence])
    assert good.decision == "accepted"
    assert good.citations == ["repo/README.md:1-5"]

    bad = Claim("c2", "r1", "Deployed to Kubernetes across three regions.", ["c1"])
    verify_claim(bad, [hmac_evidence])
    assert bad.decision == "refused"
    assert bad.reasons
