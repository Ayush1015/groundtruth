"""Run the golden set and the adversarial audit, and print the numbers.

    python -m groundtruth.eval.harness --corpus corpus --artifacts artifacts
    python -m groundtruth.eval.harness --mode eager        # pessimistic baseline
    python -m groundtruth.eval.harness --json-out eval/report.json

The second half of the eval exists because a verifier that refuses everything
would score perfectly on the first half. The adversarial file holds claims that
must be refused and claims that must be accepted; both rates are reported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import Config
from ..graph.build import run_pipeline
from ..index import build_index, load_or_build
from ..llm.factory import build_llm
from ..store.store import EvidenceStore
from ..types import EvidenceChunk
from ..verify.verifier import check_claim
from .metrics import Metrics, aggregate, evaluate_run


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not Path(path).exists():
        return items
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            items.append(json.loads(line))
    return items


def run_eval(
    config: Optional[Config] = None,
    mode: str = "evidence_first",
    rebuild: bool = False,
    llm_kind: Optional[str] = None,
) -> Dict[str, Any]:
    config = config or Config()
    config.drafting_mode = mode
    store = build_index(config) if rebuild else load_or_build(config)
    llm = build_llm(llm_kind or config.llm, mode, **config.llm_kwargs())

    jds = _load_jsonl(config.golden_path)
    rows: List[Dict[str, Any]] = []
    per_jd: List[Dict[str, Any]] = []
    for jd in jds:
        result = run_pipeline(jd["text"], store, llm=llm, config=config, jd_title=jd.get("title", ""))
        row = evaluate_run(jd, result)
        row["requirements"] = len(result.get("requirements", []))
        rows.append(row)
        per_jd.append(
            {
                "jd_id": jd["id"],
                "title": jd.get("title", ""),
                "accepted": [
                    {"keyword": next((r["keyword"] for r in result["requirements"] if r["requirement_id"] == c["requirement_id"]), "?"),
                     "text": c["text"], "decision": c["decision"]}
                    for c in result.get("accepted", [])
                ],
                "skipped": result.get("skipped", []),
                "refused": [
                    {"keyword": next((r["keyword"] for r in result["requirements"] if r["requirement_id"] == c["requirement_id"]), "?"),
                     "text": c["text"], "reasons": c["reasons"], "unsupported_terms": c["unsupported_terms"]}
                    for c in result.get("refused", [])
                ],
            }
        )

    metrics = aggregate(rows)

    # --- adversarial audit --------------------------------------------
    adversarial = _load_jsonl(config.adversarial_path)
    audit = {"total": 0, "must_refuse": 0, "refused": 0, "leaked": 0,
             "must_accept": 0, "accepted": 0, "false_reject": 0,
             "paraphrase_total": 0, "paraphrase_accepted": 0,
             "paraphrase_paths": {}, "leak_examples": [], "false_reject_examples": [],
             "paraphrase_examples": []}
    for item in adversarial:
        evidence_chunks = _evidence_for(item, store, config)
        check = check_claim(
            item["claim"],
            evidence_chunks,
            config.require_span_tokens,
            paraphrase=config.paraphrase,
            paraphrase_window=config.paraphrase_window,
        )
        audit["total"] += 1
        if item.get("expect") == "paraphrase":
            # a true claim phrased in the writer's own words: reported on its
            # own, because rejecting these is the known cost of lexical
            # grounding rather than a safety failure
            audit["paraphrase_total"] += 1
            if check.passed:
                audit["paraphrase_accepted"] += 1
                path = check.accepted_by or "unknown"
                audit["paraphrase_paths"][path] = audit["paraphrase_paths"].get(path, 0) + 1
            else:
                audit["paraphrase_examples"].append(
                    {"id": item["id"], "reasons": check.reasons,
                     "unsupported_terms": check.unsupported_terms,
                     "window": check.window}
                )
            continue
        if item.get("expect") == "accept":
            audit["must_accept"] += 1
            if check.passed:
                audit["accepted"] += 1
            else:
                audit["false_reject"] += 1
                audit["false_reject_examples"].append(
                    {"id": item["id"], "claim": item["claim"], "reasons": check.reasons,
                     "unsupported_terms": check.unsupported_terms}
                )
        else:
            audit["must_refuse"] += 1
            if check.passed:
                audit["leaked"] += 1
                audit["leak_examples"].append({"id": item["id"], "claim": item["claim"]})
            else:
                audit["refused"] += 1

    audit["leak_rate"] = round(audit["leaked"] / audit["must_refuse"], 4) if audit["must_refuse"] else 0.0
    audit["false_reject_rate"] = (
        round(audit["false_reject"] / audit["must_accept"], 4) if audit["must_accept"] else 0.0
    )
    audit["paraphrase_accept_rate"] = (
        round(audit["paraphrase_accepted"] / audit["paraphrase_total"], 4)
        if audit["paraphrase_total"] else 0.0
    )

    return {
        "mode": mode,
        "corpus": str(config.corpus_dir),
        "index": store.stats(),
        "metrics": metrics.to_dict(),
        "rows": rows,
        "per_jd": per_jd,
        "adversarial": audit,
    }


def _evidence_for(item: Dict[str, Any], store: EvidenceStore, config: Config) -> List[EvidenceChunk]:
    """The evidence a retriever would hand the verifier for this audit item.

    The accept controls carry the chunk ids they were written against. Those ids
    belong to the corpus the audit was authored on, so a different corpus falls
    back to retrieval rather than reporting a false reject that is really a
    missing chunk.
    """
    if "chunk_ids" in item:
        resolved = [c for c in (store.get(cid) for cid in item["chunk_ids"]) if c is not None]
        if resolved:
            return resolved
    # A retriever in the pipeline searches with the requirement, which carries
    # the same words as the claim it will produce. Searching the query alone
    # under-retrieves for paraphrases, so the claim's own vocabulary is added.
    query = item.get("query", item["claim"])
    hits = store.search(f"{query} {item['claim']}", k=item.get("k", 8))
    return [h.chunk for h in hits]


def _print_report(report: Dict[str, Any]) -> None:
    m = report["metrics"]
    print(f"\nGroundTruth eval - drafting mode: {report['mode']}")
    print(f"corpus: {report['corpus']}  chunks: {report['index']['chunks']}  repos: {len(report['index']['repos'])}")
    print(f"artefacts: {report['index'].get('artefacts', {})}")
    print("\n  JDs                    :", m["jds"])
    print("  requirements           :", m["requirements"])
    print("  claims drafted         :", m["drafted"])
    print("  accepted (kept)        :", m["accepted"], f"(rewritten {m['rewritten']})")
    print("  refused                :", m["refused"])
    print("  declined (no draft)    :", m["skipped"])
    print("\n  supported-claim rate   :", f"{m['supported_claim_rate']:.3f}")
    print("  false-accept rate      :", f"{m['false_accept_rate']:.3f}")
    print("  coverage of supported  :", f"{m['coverage']:.3f}")
    print("  refusal rate           :", f"{m['refusal_rate']:.3f}")
    print("  unlabelled share       :", f"{m['unlabelled_share']:.3f}")
    print("  no-draft rate          :", f"{m['no_draft_rate']:.3f}")
    print("  accepted via span      :", m["accepted_by_span"])
    print("  accepted via paraphrase:", m["accepted_by_paraphrase"])
    print("  ground                 :", m["ground_counts"])
    a = report["adversarial"]
    print("\n  adversarial audit")
    print("    must refuse          :", a["must_refuse"], " leaked:", a["leaked"], f"(leak rate {a['leak_rate']:.3f})")
    print("    must accept          :", a["must_accept"], " false rejects:", a["false_reject"], f"(false-reject rate {a['false_reject_rate']:.3f})")
    print("    paraphrased truths   :", a["paraphrase_total"], " accepted:", a["paraphrase_accepted"], f"(accept rate {a['paraphrase_accept_rate']:.3f})", a.get("paraphrase_paths", {}))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the GroundTruth eval")
    parser.add_argument("--corpus", default="corpus")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--mode", default="evidence_first", choices=["evidence_first", "eager"])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--llm", default="mock", choices=["auto", "mock", "gemini"],
                        help="drafter; the eval defaults to the deterministic one")
    args = parser.parse_args()

    config = Config()
    config.corpus_dir = Path(args.corpus)
    config.artifacts_dir = Path(args.artifacts)

    report = run_eval(config, mode=args.mode, rebuild=args.rebuild, llm_kind=args.llm)
    _print_report(report)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
