"""The five nodes of the graph.

Each node is a pure function of (state, dependencies). The dependencies - the
store, the model adapter, the config - are captured in a closure by
`make_nodes`, which is what keeps the graph itself free of I/O.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from ..config import Config
from ..lexicon import tech_forms
from ..llm.base import LLMAdapter
from ..parse import parse_jd
from ..store.store import EvidenceStore
from ..types import Artefact, Claim, EvidenceChunk, Requirement
from ..verify.verifier import verify_claim

NodeFn = Callable[[Dict[str, Any]], Dict[str, Any]]


def _chunk_from_dict(d: Dict[str, Any]) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=d["chunk_id"],
        repo=d["repo"],
        path=d["path"],
        kind=d["kind"],
        start_line=int(d["start_line"]),
        end_line=int(d["end_line"]),
        text=d["text"],
        artefacts=[Artefact.from_dict(a) for a in d.get("artefacts", [])],
    )


def make_nodes(store: EvidenceStore, llm: LLMAdapter, config: Config) -> Dict[str, NodeFn]:
    def parse_requirements(state: Dict[str, Any]) -> Dict[str, Any]:
        requirements = parse_jd(state.get("jd_text", ""), state.get("jd_title", ""))
        return {
            "requirements": [r.to_dict() for r in requirements],
            "trace": state.get("trace", []) + [f"parse: {len(requirements)} requirements"],
        }

    def retrieve_evidence(state: Dict[str, Any]) -> Dict[str, Any]:
        retrieval: Dict[str, List[Dict[str, Any]]] = {}
        for raw in state.get("requirements", []):
            requirement = Requirement(**raw)
            query = requirement.text
            if requirement.keyword:
                query = f"{query} {' '.join(tech_forms(requirement.keyword))}"
            hits = store.search(
                query,
                k=config.top_k,
                min_score=config.min_score,
            )
            # Artefact retrieval: a requirement can match a declaration as well
            # as a sentence, so chunks carrying an artefact tagged with the
            # requirement's technology join the candidate set even when their
            # prose never names it.
            seen = {h.chunk.chunk_id for h in hits}
            merged = [h.chunk for h in hits]
            for hit in store.search_by_tech(requirement.keyword, query, k=config.artefact_k):
                if hit.chunk.chunk_id in seen:
                    continue
                seen.add(hit.chunk.chunk_id)
                merged.append(hit.chunk)
            retrieval[requirement.requirement_id] = [c.to_dict() for c in merged]
        total = sum(len(v) for v in retrieval.values())
        return {
            "retrieval": retrieval,
            "trace": state.get("trace", []) + [f"retrieve: {total} evidence chunks"],
        }

    def draft_claims(state: Dict[str, Any]) -> Dict[str, Any]:
        drafts: List[Dict[str, Any]] = []
        skipped: List[str] = []
        retrieval = state.get("retrieval", {})
        for raw in state.get("requirements", []):
            requirement = Requirement(**raw)
            evidence = [_chunk_from_dict(d) for d in retrieval.get(requirement.requirement_id, [])]
            text = llm.draft_claim(requirement, evidence)
            if not text:
                skipped.append(requirement.requirement_id)
                continue
            claim = Claim(
                claim_id=f"{requirement.requirement_id}-c1",
                requirement_id=requirement.requirement_id,
                text=text.strip(),
                evidence_ids=[c.chunk_id for c in evidence],
                drafted_by=getattr(llm, "name", "unknown"),
                ground=getattr(llm, "last_ground", "") or "prose",
            )
            drafts.append(claim.to_dict())
        return {
            "drafts": drafts,
            "skipped": skipped,
            "trace": state.get("trace", []) + [
                f"draft: {len(drafts)} claims, {len(skipped)} requirements declined"
            ],
        }

    def verify_claims(state: Dict[str, Any]) -> Dict[str, Any]:
        retrieval = state.get("retrieval", {})
        accepted: List[Dict[str, Any]] = []
        refused: List[Dict[str, Any]] = []
        for raw in state.get("drafts", []):
            evidence = [_chunk_from_dict(d) for d in retrieval.get(raw["requirement_id"], [])]
            claim = Claim(
                claim_id=raw["claim_id"],
                requirement_id=raw["requirement_id"],
                text=raw["text"],
                evidence_ids=raw["evidence_ids"],
                drafted_by=raw.get("drafted_by", "unknown"),
                ground=raw.get("ground", "prose"),
            )
            verify_claim(
                claim,
                evidence,
                config.require_span_tokens,
                paraphrase=config.paraphrase,
                paraphrase_window=config.paraphrase_window,
            )
            (accepted if claim.decision in ("accepted", "rewritten") else refused).append(claim.to_dict())
        return {
            "accepted": accepted,
            "refused": refused,
            "trace": state.get("trace", [])
            + [f"verify: {len(accepted)} accepted, {len(refused)} refused"],
        }

    def assemble(state: Dict[str, Any]) -> Dict[str, Any]:
        accepted = state.get("accepted", [])
        refused = state.get("refused", [])
        drafted = len(accepted) + len(refused)
        by_path: Dict[str, int] = {}
        by_ground: Dict[str, int] = {}
        for claim in accepted:
            path = claim.get("accepted_by") or "unknown"
            by_path[path] = by_path.get(path, 0) + 1
            ground = claim.get("ground") or "prose"
            by_ground[ground] = by_ground.get(ground, 0) + 1
        stats = {
            "requirements": len(state.get("requirements", [])),
            "skipped": len(state.get("skipped", [])),
            "drafted": drafted,
            "accepted": len(accepted),
            "rewritten": len([c for c in accepted if c["decision"] == "rewritten"]),
            "refused": len(refused),
            "accepted_by": by_path,
            "ground": by_ground,
            "accept_rate": round(len(accepted) / drafted, 4) if drafted else 0.0,
            "refusal_rate": round(len(refused) / drafted, 4) if drafted else 0.0,
        }
        return {"stats": stats, "trace": state.get("trace", []) + ["assemble: done"]}

    return {
        "parse_requirements": parse_requirements,
        "retrieve_evidence": retrieve_evidence,
        "draft_claims": draft_claims,
        "verify_claims": verify_claims,
        "assemble": assemble,
    }
