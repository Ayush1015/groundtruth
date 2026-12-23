from groundtruth.mcp_server.tools import EvidenceTools


def test_list_repos(store):
    repos = EvidenceTools(store).list_repos()
    assert repos == [{"repo": "ledger-service", "chunks": len(store.chunks)}]


def test_search_code_returns_citations(store):
    hits = EvidenceTools(store).search_code("HMAC signatures", k=2)
    assert hits
    assert "/" in hits[0]["citation"] and ":" in hits[0]["citation"]
    assert "snippet" in hits[0]


def test_get_tests_only_returns_tests(store):
    hits = EvidenceTools(store).get_tests("allocate", k=5)
    assert hits
    assert all(h["kind"] == "test" for h in hits)


def test_get_metrics_quotes_numbers(store):
    hits = EvidenceTools(store).get_metrics("p50 latency benchmark", k=3)
    assert hits
    assert any(hit["numbers"] for hit in hits)


def test_get_readme(store):
    hits = EvidenceTools(store).get_readme("ledger-service")
    assert hits
    assert all(h["path"].startswith("README") for h in hits)


def test_get_evidence_missing(store):
    assert EvidenceTools(store).get_evidence("nope")["error"] == "not_found"


def test_claim_check_tool(store):
    chunk_id = store.chunks[0].chunk_id
    tools = EvidenceTools(store)
    result = tools.claim_check("Deployed to Kubernetes across three regions.", [chunk_id])
    assert result["passed"] is False
    assert result["reasons"]


def test_server_builds(store):
    from groundtruth.mcp_server.server import create_server

    server = create_server(EvidenceTools(store))
    assert server is not None
