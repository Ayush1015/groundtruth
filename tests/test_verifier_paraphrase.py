from groundtruth.types import Artefact, Claim, EvidenceChunk
from groundtruth.verify.verifier import check_claim, verify_claim


def ev(text: str, kind: str = "readme", path: str = "README.md", artefacts=None) -> EvidenceChunk:
    return EvidenceChunk("c1", "repo", path, kind, 1, 20, text, artefacts or [])


def test_a_true_paraphrase_is_accepted_and_records_its_path():
    evidence = ev(
        "Verifies timestamped HMAC signatures against the raw request bytes. "
        "Signatures more than five minutes old are rejected."
    )
    result = check_claim("Checks HMAC signatures on raw request bytes.", [evidence])
    assert result.passed
    assert result.accepted_by == "paraphrase"


def test_a_verbatim_claim_still_records_the_span_path():
    evidence = ev("Verifies timestamped HMAC signatures against the raw request bytes.")
    result = check_claim("Verifies timestamped HMAC signatures against the raw request bytes.", [evidence])
    assert result.passed
    assert result.accepted_by == "span"


def test_an_invented_number_fails_both_paths():
    evidence = ev("Verifies timestamped HMAC signatures against the raw request bytes.")
    result = check_claim("Verifies HMAC signatures for 40000 events per second.", [evidence])
    assert not result.passed
    assert "40000" in result.unsupported_numbers


def test_an_invented_tool_fails_both_paths():
    evidence = ev("Verifies timestamped HMAC signatures against the raw request bytes.")
    result = check_claim("Verifies HMAC signatures with LangGraph.", [evidence])
    assert not result.passed
    assert "langgraph" in result.unsupported_tech


def test_a_polarity_flip_fails_both_paths():
    evidence = ev("The service requires no Redis and stores everything in memory.")
    result = check_claim("Stores state in Redis.", [evidence])
    assert not result.passed
    assert "negated_in_evidence" in result.reasons


def test_words_scattered_across_a_long_chunk_are_refused():
    filler = " ".join(f"word{i}" for i in range(200))
    evidence = ev(
        "allocation service " + filler + " partner queue worker dispatch latency score " + filler + " order"
    )
    result = check_claim("The service scores every partner and dispatches each order.", [evidence])
    assert not result.passed
    assert "terms_not_local" in result.reasons or "unsupported_terms" in result.reasons


def test_an_artefact_can_carry_a_claim_without_a_sentence():
    # no sentence in this chunk names PostgreSQL; the dependency does
    art = Artefact(kind="dependency", name="pg", detail="dependencies pg 8.11.3", line=2, tech=["postgresql"])
    evidence = ev('{"dependencies": {"pg": "8.11.3"}}', kind="config", path="package.json", artefacts=[art])
    result = check_claim("Added pg as a dependency in package.json.", [evidence])
    assert result.passed, result.reasons


def test_paraphrase_can_be_disabled():
    evidence = ev("Verifies timestamped HMAC signatures against the raw request bytes.")
    strict = check_claim("Checks HMAC signatures on raw request bytes.", [evidence], paraphrase=False)
    assert not strict.passed
    assert "no_verbatim_span" in strict.reasons


def test_verify_claim_records_the_path_on_the_claim():
    evidence = ev("Verifies timestamped HMAC signatures against the raw request bytes.")
    claim = Claim("c1", "r1", "Checks HMAC signatures on raw request bytes.", ["c1"])
    verify_claim(claim, [evidence])
    assert claim.decision == "accepted"
    assert claim.accepted_by == "paraphrase"
