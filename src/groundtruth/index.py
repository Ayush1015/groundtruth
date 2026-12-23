"""Build the evidence index from a directory of repositories."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from .config import Config
from .ingest.artefacts import lockfile_dependencies, tech_for_name
from .ingest.chunker import chunk_file
from .ingest.loader import load_corpus
from .store.store import EvidenceStore
from .types import Artefact, EvidenceChunk


def _attach_lockfile_facts(chunks: List[EvidenceChunk], corpus_dir: Path) -> None:
    """Pin versions onto the manifest chunks from the sibling lockfile.

    A package-lock.json is not indexed (its bytes are mostly hashes), but the
    resolved version of a declared dependency is evidence in its own right, so
    it is attached to the package.json chunk that declares it. The citation
    therefore points at the manifest, and the artefact says which lockfile
    supplied the version.
    """
    for chunk in chunks:
        if Path(chunk.path).name != "package.json":
            continue
        directory = Path(chunk.path).parent
        lockfile = corpus_dir / chunk.repo / directory / "package-lock.json"
        if not lockfile.exists():
            continue
        resolved = lockfile_dependencies(lockfile)
        if not resolved:
            continue
        for art in list(chunk.artefacts):
            if art.kind != "dependency":
                continue
            version = resolved.get(art.name)
            if not version:
                continue
            chunk.artefacts.append(
                Artefact(
                    kind="lockfile",
                    name=art.name,
                    detail=f"lockfile package-lock.json pins {art.name} {version}",
                    line=art.line,
                    tech=tech_for_name(art.name),
                )
            )


def build_index(config: Config) -> EvidenceStore:
    files = load_corpus(config.corpus_dir)
    chunks: list[EvidenceChunk] = []
    for repo_file in files:
        chunks.extend(chunk_file(repo_file, max_chars=config.chunk_chars))
    _attach_lockfile_facts(chunks, Path(config.corpus_dir))
    store = EvidenceStore(lexical_weight=config.lexical_weight)
    store.build(chunks)
    config.ensure_dirs()
    store.save(config.artifacts_dir)
    return store


def load_or_build(config: Config) -> EvidenceStore:
    index_dir = Path(config.artifacts_dir)
    if (index_dir / "chunks.json").exists():
        return EvidenceStore.load(index_dir)
    return build_index(config)


def index_stats(config: Config) -> Dict[str, object]:
    store = load_or_build(config)
    return store.stats()
