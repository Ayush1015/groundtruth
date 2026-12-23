"""Draft claims for one job description and show what was refused.

    python scripts/demo.py --jd data/golden/jds.jsonl --jd-id jd01
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from groundtruth.config import Config
from groundtruth.graph.build import run_pipeline
from groundtruth.index import load_or_build
from groundtruth.llm.factory import build_llm


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft claims for one JD")
    parser.add_argument("--jd", default="data/golden/jds.jsonl")
    parser.add_argument("--jd-id", default="jd01")
    parser.add_argument("--corpus", default="corpus")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--mode", default="evidence_first", choices=["evidence_first", "eager"])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    config = Config()
    config.corpus_dir = Path(args.corpus)
    config.artifacts_dir = Path(args.artifacts)
    store = load_or_build(config)

    jds = [json.loads(line) for line in Path(args.jd).read_text(encoding="utf-8").splitlines() if line.strip()]
    jd = next((item for item in jds if item["id"] == args.jd_id), None)
    if jd is None:
        raise SystemExit(f"no job description with id {args.jd_id} in {args.jd}")

    result = run_pipeline(
        jd["text"],
        store,
        llm=build_llm("mock", args.mode),
        config=config,
        jd_title=jd.get("title", ""),
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    keywords = {r["requirement_id"]: r["keyword"] for r in result["requirements"]}
    print(f"\n{jd.get('title', args.jd_id)}  ({args.mode})\n")
    print("ACCEPTED")
    for claim in result["accepted"]:
        print(f"  [{keywords.get(claim['requirement_id'], '?')}] {claim['text']}")
        print(f"      cites: {', '.join(claim['citations'])}")
    print("\nREFUSED")
    for claim in result["refused"]:
        print(f"  [{keywords.get(claim['requirement_id'], '?')}] {claim['text']}")
        print(f"      reasons: {', '.join(claim['reasons'])}; unsupported: {', '.join(claim['unsupported_terms'][:6])}")
    print("\nDECLINED (no draft written)")
    print("  " + ", ".join(keywords.get(rid, "?") for rid in result.get("skipped", [])))
    print("\nstats:", json.dumps(result["stats"]))


if __name__ == "__main__":
    main()
