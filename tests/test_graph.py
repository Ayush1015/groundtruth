from groundtruth.graph.build import build_graph, run_pipeline
from groundtruth.llm.mock import MockLLM

JD = """Requirements:
- Experience with PostgreSQL
- Experience with LangGraph
"""


def test_pipeline_runs_end_to_end(store, config):
    state = run_pipeline(JD, store, llm=MockLLM(), config=config, jd_title="Backend")
    assert state["requirements"]
    assert "stats" in state
    assert state["stats"]["requirements"] == len(state["requirements"])


def test_accepted_claims_carry_citations(store, config):
    state = run_pipeline(JD, store, llm=MockLLM(), config=config)
    for claim in state["accepted"]:
        assert claim["citations"]
        assert claim["evidence_ids"]


def test_unsupported_requirement_is_declined_or_refused(store, config):
    state = run_pipeline(JD, store, llm=MockLLM(), config=config)
    langgraph_claims = [
        c for c in state["accepted"] if c["requirement_id"] in state.get("skipped", [])
    ]
    assert langgraph_claims == []
    keywords = {r["requirement_id"]: r["keyword"] for r in state["requirements"]}
    langgraph_ids = [rid for rid, kw in keywords.items() if kw == "langgraph"]
    assert langgraph_ids
    assert all(rid in state.get("skipped", []) for rid in langgraph_ids)


def test_eager_mode_is_refused_by_the_verifier(store, config):
    state = run_pipeline(JD, store, llm=MockLLM(mode="eager"), config=config)
    assert state["stats"]["refused"] >= 1
    assert state["stats"]["accept_rate"] <= 0.5


def test_graph_is_compiled_and_invocable(store, config):
    app = build_graph(store, llm=MockLLM(), config=config)
    state = app.invoke({"jd_text": JD, "jd_title": "t", "trace": []})
    assert state["stats"]["drafted"] >= 0
    assert any(step.startswith("parse:") for step in state["trace"])


def test_empty_jd_produces_no_claims(store, config):
    state = run_pipeline("", store, llm=MockLLM(), config=config)
    assert state["stats"]["requirements"] == 0
    assert state["stats"]["drafted"] == 0
