"""What the eval measures, and why each number is defined the way it is.

For every job description in the golden set, each requirement is labelled in
advance as SUPPORTED (the repositories really do evidence it) or UNSUPPORTED
(they do not). Labels are hand-written against the repositories, not produced
by this system.

  supported_claim_rate = accepted claims on supported requirements / all drafted claims
      How much usable output survives verification.

  false_accept_rate    = accepted claims on unsupported requirements / all accepted claims
      The safety number. A false accept is a claim that would go on a resume
      without evidence behind it.

  coverage             = supported requirements with at least one accepted claim / all supported requirements
      Did the system find what it could legitimately say?

  refusal_rate         = refused claims / all drafted claims
      How often the refusal path fires.

  unlabelled_share     = accepted claims whose requirement matched neither label / all accepted claims
      Reported so the numbers cannot be flattered by unlabelled requirements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence


@dataclass
class Metrics:
    jds: int = 0
    requirements: int = 0
    drafted: int = 0
    accepted: int = 0
    rewritten: int = 0
    refused: int = 0
    accepted_supported: int = 0
    accepted_unsupported: int = 0
    accepted_unlabelled: int = 0
    supported_requirements: int = 0
    covered_supported: int = 0
    skipped: int = 0
    accepted_by_span: int = 0
    accepted_by_paraphrase: int = 0
    ground_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "jds": self.jds,
            "requirements": self.requirements,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "rewritten": self.rewritten,
            "refused": self.refused,
            "accepted_supported": self.accepted_supported,
            "accepted_unsupported": self.accepted_unsupported,
            "accepted_unlabelled": self.accepted_unlabelled,
            "supported_requirements": self.supported_requirements,
            "covered_supported": self.covered_supported,
            "skipped": self.skipped,
            "no_draft_rate": round(self.skipped / self.requirements, 4) if self.requirements else 0.0,
            "supported_claim_rate": round(self.accepted_supported / self.drafted, 4) if self.drafted else 0.0,
            "false_accept_rate": round(self.accepted_unsupported / self.accepted, 4) if self.accepted else 0.0,
            "coverage": round(self.covered_supported / self.supported_requirements, 4) if self.supported_requirements else 0.0,
            "refusal_rate": round(self.refused / self.drafted, 4) if self.drafted else 0.0,
            "unlabelled_share": round(self.accepted_unlabelled / self.accepted, 4) if self.accepted else 0.0,
            "accepted_by_span": self.accepted_by_span,
            "accepted_by_paraphrase": self.accepted_by_paraphrase,
            "ground_counts": dict(sorted(self.ground_counts.items())),
        }


def evaluate_run(jd: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Score one JD run against its hand-written labels."""
    supported = set(jd.get("expect_supported", []))
    unsupported = set(jd.get("expect_unsupported", []))

    keywords = {r["requirement_id"]: r["keyword"] for r in result.get("requirements", [])}
    accepted = result.get("accepted", [])
    refused = result.get("refused", [])
    drafted = len(accepted) + len(refused)

    acc_sup = acc_unsup = acc_unlab = 0
    covered = set()
    false_accept_examples: List[Dict[str, str]] = []
    for claim in accepted:
        keyword = keywords.get(claim["requirement_id"], "unknown")
        if keyword in supported:
            acc_sup += 1
            covered.add(keyword)
        elif keyword in unsupported:
            acc_unsup += 1
            false_accept_examples.append({"keyword": keyword, "text": claim["text"]})
        else:
            acc_unlab += 1

    return {
        "jd_id": jd["id"],
        "accepted_by": [c.get("accepted_by", "") for c in accepted],
        "grounds": [c.get("ground", "prose") for c in accepted],
        "title": jd.get("title", ""),
        "drafted": drafted,
        "accepted": len(accepted),
        "rewritten": len([c for c in accepted if c["decision"] == "rewritten"]),
        "refused": len(refused),
        "accepted_supported": acc_sup,
        "accepted_unsupported": acc_unsup,
        "accepted_unlabelled": acc_unlab,
        "supported_requirements": len(supported),
        "covered_supported": len(covered),
        "false_accept_examples": false_accept_examples,
        "refused_keywords": [keywords.get(c["requirement_id"], "unknown") for c in refused],
        "skipped_keywords": [keywords.get(rid, "unknown") for rid in result.get("skipped", [])],
        "skipped": len(result.get("skipped", [])),
    }


def aggregate(rows: Sequence[Dict[str, Any]]) -> Metrics:
    m = Metrics(jds=len(rows))
    for row in rows:
        m.requirements += row.get("requirements", 0)
        m.drafted += row["drafted"]
        m.accepted += row["accepted"]
        m.rewritten += row["rewritten"]
        m.refused += row["refused"]
        m.accepted_supported += row["accepted_supported"]
        m.accepted_unsupported += row["accepted_unsupported"]
        m.accepted_unlabelled += row["accepted_unlabelled"]
        m.supported_requirements += row["supported_requirements"]
        m.covered_supported += row["covered_supported"]
        m.skipped += row.get("skipped", 0)
        m.accepted_by_span += row.get("accepted_by", []).count("span")
        m.accepted_by_paraphrase += row.get("accepted_by", []).count("paraphrase")
        for ground in row.get("grounds", []):
            m.ground_counts[ground] = m.ground_counts.get(ground, 0) + 1
    return m
