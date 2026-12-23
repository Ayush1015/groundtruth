"""Tool implementations behind the MCP server.

Kept separate from the server object so they can be tested without a transport:
the server is a thin wrapper that advertises these functions and returns their
results as JSON.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..store.store import EvidenceStore
from ..text import numbers, sentences


class EvidenceTools:
    def __init__(self, store: EvidenceStore) -> None:
        self.store = store

    def list_repos(self) -> List[Dict[str, Any]]:
        counts: Dict[str, int] = {}
        for chunk in self.store.chunks:
            counts[chunk.repo] = counts.get(chunk.repo, 0) + 1
        return [{"repo": repo, "chunks": counts[repo]} for repo in sorted(counts)]

    def search_code(
        self, query: str, k: int = 5, repo: Optional[str] = None, kind: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        hits = self.store.search(
            query,
            k=max(1, min(int(k), 25)),
            kinds=[kind] if kind else None,
            repos=[repo] if repo else None,
        )
        return [
            {
                "citation": h.chunk.cite(),
                "repo": h.chunk.repo,
                "path": h.chunk.path,
                "kind": h.chunk.kind,
                "lines": [h.chunk.start_line, h.chunk.end_line],
                "score": round(h.score, 4),
                "snippet": h.chunk.text[:600],
            }
            for h in hits
        ]

    def get_tests(self, query: str = "", k: int = 5, repo: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.search_code(query or "test", k=k, repo=repo, kind="test")

    def get_metrics(self, query: str = "", k: int = 8, repo: Optional[str] = None) -> List[Dict[str, Any]]:
        """Benchmark and measurement evidence, with the numbers pulled out.

        Every returned number is quoted from the file. Nothing is computed or
        inferred here, because a computed metric is exactly what the verifier
        cannot check.
        """
        hits = self.store.search(
            query or "benchmark latency throughput",
            k=max(1, min(int(k), 25)),
            kinds=["benchmark", "readme"],
            repos=[repo] if repo else None,
        )
        out: List[Dict[str, Any]] = []
        for hit in hits:
            found = []
            for line in hit.chunk.text.splitlines():
                if numbers(line):
                    found.append(line.strip()[:200])
                if len(found) >= 4:
                    break
            out.append(
                {
                    "citation": hit.chunk.cite(),
                    "repo": hit.chunk.repo,
                    "path": hit.chunk.path,
                    "score": round(hit.score, 4),
                    "numbers": found,
                }
            )
        return out

    def get_readme(self, repo: str, k: int = 3) -> List[Dict[str, Any]]:
        hits = self.store.search(
            repo.replace("-", " ").replace("_", " ") + " overview",
            k=max(1, min(int(k), 10)),
            kinds=["readme"],
            repos=[repo],
        )
        return [
            {
                "citation": h.chunk.cite(),
                "repo": h.chunk.repo,
                "path": h.chunk.path,
                "text": h.chunk.text[:1200],
            }
            for h in hits
        ]

    def get_evidence(self, chunk_id: str) -> Dict[str, Any]:
        chunk = self.store.get(chunk_id)
        if chunk is None:
            return {"error": "not_found", "chunk_id": chunk_id}
        return chunk.to_dict()

    def claim_check(self, claim: str, chunk_ids: List[str], span_tokens: int = 4) -> Dict[str, Any]:
        """Expose the verifier itself as a tool.

        Useful for a client that wants to test a claim before publishing it:
        the same four checks the graph runs, callable on demand.
        """
        from ..verify.verifier import check_claim

        evidence = [c for c in (self.store.get(cid) for cid in chunk_ids) if c is not None]
        return check_claim(claim, evidence, span_tokens).to_dict()
