"""MCP server exposing the evidence store.

Run it with:

    python -m groundtruth.mcp_server.server

It speaks stdio, so an MCP client (Claude Desktop, an IDE, another agent) starts
it as a subprocess and calls the tools. The index is read from GT_ARTIFACTS and
built from GT_CORPUS on first use, so no arguments are required.

mcp>=2 renamed FastMCP to MCPServer; mcp 1.x still exposes FastMCP. Both are
supported so the project runs on either.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from ..config import Config
from ..index import load_or_build
from .tools import EvidenceTools

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except Exception:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore


def _load_tools() -> EvidenceTools:
    config = Config()
    return EvidenceTools(load_or_build(config))


def create_server(tools: Optional[EvidenceTools] = None):
    tools = tools or _load_tools()
    server = _Server(
        name="groundtruth-evidence",
        instructions=(
            "Read-only access to a set of software repositories: code, READMEs, "
            "tests and benchmark numbers. Every result carries a citation of the "
            "form repo/path:start-end. Use claim_check before publishing any "
            "claim that cites this evidence."
        ),
    )

    @server.tool(description="Search indexed repository code and docs. Returns cited snippets.")
    def search_code(query: str, k: int = 5, repo: str = "", kind: str = "") -> List[Dict[str, Any]]:
        return tools.search_code(query, k=k, repo=repo or None, kind=kind or None)

    @server.tool(description="Retrieve test evidence: test files, cases and what they assert.")
    def get_tests(query: str = "", k: int = 5, repo: str = "") -> List[Dict[str, Any]]:
        return tools.get_tests(query, k=k, repo=repo or None)

    @server.tool(description="Retrieve benchmark evidence with the numbers quoted from the files.")
    def get_metrics(query: str = "", k: int = 8, repo: str = "") -> List[Dict[str, Any]]:
        return tools.get_metrics(query, k=k, repo=repo or None)

    @server.tool(description="Read the README sections of one repository.")
    def get_readme(repo: str, k: int = 3) -> List[Dict[str, Any]]:
        return tools.get_readme(repo, k=k)

    @server.tool(description="List the repositories in the index with chunk counts.")
    def list_repos() -> List[Dict[str, Any]]:
        return tools.list_repos()

    @server.tool(description="Fetch one evidence chunk by its chunk id.")
    def get_evidence(chunk_id: str) -> Dict[str, Any]:
        return tools.get_evidence(chunk_id)

    @server.tool(description="Check a claim against cited evidence. Returns pass/fail and reasons.")
    def claim_check(claim: str, chunk_ids: List[str], span_tokens: int = 4) -> Dict[str, Any]:
        return tools.claim_check(claim, chunk_ids, span_tokens)

    return server


def main() -> None:
    server = create_server()
    server.run(transport=os.environ.get("GT_MCP_TRANSPORT", "stdio"))


if __name__ == "__main__":
    main()
