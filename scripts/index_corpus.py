"""Build the evidence index from a directory of repositories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from groundtruth.config import Config
from groundtruth.index import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a directory of repositories")
    parser.add_argument("--corpus", default="corpus")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--chunk-chars", type=int, default=1100)
    args = parser.parse_args()

    config = Config()
    config.corpus_dir = Path(args.corpus)
    config.artifacts_dir = Path(args.artifacts)
    config.chunk_chars = args.chunk_chars

    if not config.corpus_dir.exists():
        raise SystemExit(f"corpus directory not found: {config.corpus_dir}")

    store = build_index(config)
    stats = store.stats()
    print(f"indexed {stats['chunks']} chunks from {len(stats['repos'])} repositories")
    print("kinds:", stats["kinds"])
    print(f"saved to {config.artifacts_dir}")


if __name__ == "__main__":
    main()
