"""HTTP surface.

Three things a caller can do: look at the index, search the evidence, and run
the graph on a job description. The interesting endpoint is /draft, and its
response always includes the refusals - a client that only renders `accepted`
is using the tool wrong.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from ..config import Config
from ..graph.build import run_pipeline
from ..index import load_or_build
from ..mcp_server.tools import EvidenceTools


class DraftRequest(BaseModel):
    jd_text: str = Field(..., description="Full job description text")
    jd_title: str = ""
    drafting_mode: str = "evidence_first"


class SearchResponse(BaseModel):
    query: str
    hits: List[Dict[str, Any]]


def create_app(config: Optional[Config] = None) -> FastAPI:
    config = config or Config()
    app = FastAPI(
        title="GroundTruth",
        description="Drafts resume claims from a job description and refuses anything the repository evidence cannot support.",
        version="0.2.0",
    )

    state: Dict[str, Any] = {}

    def store():
        if "store" not in state:
            state["store"] = load_or_build(config)
        return state["store"]

    @app.get("/health")
    def health() -> Dict[str, Any]:
        stats = store().stats()
        return {"status": "ok", "chunks": stats["chunks"], "repos": stats["repos"]}

    @app.get("/stats")
    def stats() -> Dict[str, Any]:
        return store().stats()

    @app.get("/search", response_model=SearchResponse)
    def search(q: str, k: int = 5, kind: Optional[str] = None) -> SearchResponse:
        tools = EvidenceTools(store())
        return SearchResponse(query=q, hits=tools.search_code(q, k=k, kind=kind))

    @app.post("/draft")
    def draft(request: DraftRequest) -> Dict[str, Any]:
        local = Config(**{**config.__dict__})
        local.drafting_mode = request.drafting_mode
        result = run_pipeline(
            request.jd_text,
            store(),
            config=local,
            jd_title=request.jd_title,
        )
        return {
            "jd_title": request.jd_title,
            "requirements": result.get("requirements", []),
            "accepted": result.get("accepted", []),
            "refused": result.get("refused", []),
            "stats": result.get("stats", {}),
            "trace": result.get("trace", []),
        }

    return app


app = create_app()
