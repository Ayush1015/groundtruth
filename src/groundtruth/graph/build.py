"""Wire the nodes into a LangGraph state machine.

    parse_requirements -> retrieve_evidence -> draft_claims -> verify_claims -> assemble

Linear on purpose. There is no loop where the model gets another go after a
refusal, because a retry loop turns a refusal into a negotiation and the point
of the design is that an unsupported claim has nowhere to go.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from langgraph.graph import END, StateGraph

from ..config import Config
from ..llm.base import LLMAdapter
from ..llm.factory import build_llm
from ..store.store import EvidenceStore
from .nodes import make_nodes
from .state import PipelineState


def build_graph(store: EvidenceStore, llm: Optional[LLMAdapter] = None, config: Optional[Config] = None):
    config = config or Config()
    llm = llm or build_llm(config.llm, config.drafting_mode, **config.llm_kwargs())
    nodes = make_nodes(store, llm, config)

    graph = StateGraph(PipelineState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.set_entry_point("parse_requirements")
    graph.add_edge("parse_requirements", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "draft_claims")
    graph.add_edge("draft_claims", "verify_claims")
    graph.add_edge("verify_claims", "assemble")
    graph.add_edge("assemble", END)

    return graph.compile()


def run_pipeline(
    jd_text: str,
    store: EvidenceStore,
    llm: Optional[LLMAdapter] = None,
    config: Optional[Config] = None,
    jd_title: str = "",
) -> Dict[str, Any]:
    config = config or Config()
    app = build_graph(store, llm, config)
    state = app.invoke({"jd_text": jd_text, "jd_title": jd_title, "trace": []})
    return state
