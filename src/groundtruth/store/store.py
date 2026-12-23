"""A small in-process vector store with a lexical side-channel.

Dense hashing embeddings alone rank badly on short technical queries ("pytest",
"SSRF", "epoll"), because rare tokens and common ones get similar treatment.
So every search blends cosine similarity with a BM25 score computed over the
same tokeniser. The blend is a configuration value, not a constant buried in
the code, and `search` can return its two components for inspection.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..text import content_tokens
from ..types import Artefact, EvidenceChunk
from .embeddings import HashingEmbedder, build_embedder


@dataclass
class SearchHit:
    chunk: EvidenceChunk
    score: float
    dense: float
    lexical: float


@dataclass
class EvidenceStore:
    embedder: HashingEmbedder = field(default_factory=HashingEmbedder)
    chunks: List[EvidenceChunk] = field(default_factory=list)
    lexical_weight: float = 0.4
    vectors: Optional[np.ndarray] = None

    # ---- build ---------------------------------------------------------
    def build(self, chunks: Sequence[EvidenceChunk], embedder: Optional[object] = None) -> "EvidenceStore":
        self.chunks = list(chunks)
        self.embedder = embedder or self.embedder
        # index what the verifier may cite: body plus file metadata
        documents = [c.ground_text() for c in self.chunks]
        self.embedder.fit(documents)
        self.vectors = self.embedder.encode_many(documents)
        self._index_lexical()
        return self

    def _index_lexical(self) -> None:
        self._tf: List[Dict[str, int]] = []
        self._len: List[int] = []
        df: Dict[str, int] = {}
        for chunk in self.chunks:
            toks = content_tokens(chunk.ground_text())
            counts: Dict[str, int] = {}
            for tok in toks:
                counts[tok] = counts.get(tok, 0) + 1
            self._tf.append(counts)
            self._len.append(max(1, len(toks)))
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1
        self._meta_tokens = [set(content_tokens(c.meta_text)) for c in self.chunks]
        n = max(1, len(self.chunks))
        self._idf = {tok: math.log(1 + (n - c + 0.5) / (c + 0.5)) for tok, c in df.items()}
        self._avg_len = sum(self._len) / n if self._len else 1.0

    # ---- query ---------------------------------------------------------
    def _bm25(self, query_tokens: Sequence[str]) -> np.ndarray:
        k1, b = 1.5, 0.75
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        for i, counts in enumerate(self._tf):
            norm = k1 * (1 - b + b * self._len[i] / self._avg_len)
            total = 0.0
            for tok in query_tokens:
                tf = counts.get(tok, 0)
                if not tf:
                    continue
                total += self._idf.get(tok, 0.0) * (tf * (k1 + 1)) / (tf + norm)
            scores[i] = total
        return scores

    def search(
        self,
        query: str,
        k: int = 4,
        kinds: Optional[Iterable[str]] = None,
        repos: Optional[Iterable[str]] = None,
        min_score: float = 0.0,
    ) -> List[SearchHit]:
        if not self.chunks or self.vectors is None:
            return []
        qvec = self.embedder.encode(query)
        dense = self.vectors @ qvec
        lexical = self._bm25(content_tokens(query))
        lex_max = float(lexical.max()) if lexical.size and lexical.max() > 0 else 1.0
        lexical_norm = lexical / lex_max

        combined = (1 - self.lexical_weight) * dense + self.lexical_weight * lexical_norm

        # Metadata match boost. A .py file is Python evidence and a Dockerfile
        # is Docker evidence even though the words are rare in the corpus, so a
        # query token that appears in a chunk's own metadata lifts that chunk.
        query_terms = set(content_tokens(query))
        if query_terms and getattr(self, "_meta_tokens", None):
            overlap = np.array(
                [len(query_terms & meta) / len(query_terms) for meta in self._meta_tokens],
                dtype=np.float32,
            )
            combined = combined + 0.15 * overlap

        allowed_kinds = set(kinds) if kinds else None
        allowed_repos = set(repos) if repos else None

        order = np.argsort(-combined)
        hits: List[SearchHit] = []
        for idx in order:
            chunk = self.chunks[int(idx)]
            if allowed_kinds and chunk.kind not in allowed_kinds:
                continue
            if allowed_repos and chunk.repo not in allowed_repos:
                continue
            score = float(combined[int(idx)])
            if score < min_score:
                continue
            hits.append(
                SearchHit(
                    chunk=chunk,
                    score=score,
                    dense=float(dense[int(idx)]),
                    lexical=float(lexical_norm[int(idx)]),
                )
            )
            if len(hits) >= k:
                break
        return hits

    def search_by_tech(self, tech: str, query: str = "", k: int = 4) -> List[SearchHit]:
        """Chunks that carry an artefact tagged with a canonical technology.

        This is how a requirement matches an artefact instead of a sentence: a
        chunk with a `python` symbol, a `postgresql` dependency or a `pytest`
        test case is candidate evidence whatever its prose says. Ranking inside
        the candidate set still uses the hybrid score, so the most relevant
        file comes first.
        """
        if not tech:
            return []
        candidates = [i for i, chunk in enumerate(self.chunks)
                      if any(tech in art.tech for art in chunk.artefacts)]
        if not candidates:
            return []
        if self.vectors is None:
            return []
        qvec = self.embedder.encode(query or tech)
        dense = self.vectors @ qvec
        lexical = self._bm25(content_tokens(query or tech))
        lex_max = float(lexical.max()) if lexical.size and lexical.max() > 0 else 1.0
        lexical_norm = lexical / lex_max
        scored = sorted(
            candidates,
            key=lambda i: -(
                (1 - self.lexical_weight) * float(dense[i])
                + self.lexical_weight * float(lexical_norm[i])
                + 0.05 * min(len([a for a in self.chunks[i].artefacts if tech in a.tech]), 4)
            ),
        )
        out: List[SearchHit] = []
        for i in scored[:k]:
            out.append(SearchHit(chunk=self.chunks[i], score=float(dense[i]),
                                 dense=float(dense[i]), lexical=float(lexical_norm[i])))
        return out

    def get(self, chunk_id: str) -> Optional[EvidenceChunk]:
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None

    def artefacts(self, kinds: Optional[Iterable[str]] = None) -> List[Artefact]:
        allowed = set(kinds) if kinds else None
        out: List[Artefact] = []
        for chunk in self.chunks:
            for art in chunk.artefacts:
                if allowed is None or art.kind in allowed:
                    out.append(art)
        return out

    def by_kind(self, kind: str, limit: int = 50) -> List[EvidenceChunk]:
        return [c for c in self.chunks if c.kind == kind][:limit]

    def repos(self) -> List[str]:
        return sorted({c.repo for c in self.chunks})

    def stats(self) -> Dict[str, object]:
        kinds: Dict[str, int] = {}
        for chunk in self.chunks:
            kinds[chunk.kind] = kinds.get(chunk.kind, 0) + 1
        artefacts: Dict[str, int] = {}
        for chunk in self.chunks:
            for art in chunk.artefacts:
                artefacts[art.kind] = artefacts.get(art.kind, 0) + 1
        return {
            "chunks": len(self.chunks),
            "repos": self.repos(),
            "kinds": kinds,
            "artefacts": artefacts,
            "embedder": getattr(self.embedder, "name", "unknown"),
            "dim": getattr(self.embedder, "dim", 0),
        }

    # ---- persistence ---------------------------------------------------
    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=1), encoding="utf-8"
        )
        (directory / "embedder.json").write_text(
            json.dumps(self.embedder.state()), encoding="utf-8"
        )
        if self.vectors is not None:
            np.save(directory / "vectors.npy", self.vectors)
        (directory / "store.json").write_text(
            json.dumps({"lexical_weight": self.lexical_weight}), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "EvidenceStore":
        directory = Path(directory)
        raw_chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        chunks = [
            EvidenceChunk(
                chunk_id=c["chunk_id"],
                repo=c["repo"],
                path=c["path"],
                kind=c["kind"],
                start_line=int(c["start_line"]),
                end_line=int(c["end_line"]),
                text=c["text"],
                artefacts=[Artefact.from_dict(a) for a in c.get("artefacts", [])],
            )
            for c in raw_chunks
        ]
        state = json.loads((directory / "embedder.json").read_text(encoding="utf-8"))
        embedder = HashingEmbedder.from_state(state)
        meta = json.loads((directory / "store.json").read_text(encoding="utf-8"))
        store = cls(embedder=embedder, chunks=chunks, lexical_weight=float(meta["lexical_weight"]))
        vectors_path = directory / "vectors.npy"
        store.vectors = (
            np.load(vectors_path)
            if vectors_path.exists()
            else embedder.encode_many([c.ground_text() for c in chunks])
        )
        store._index_lexical()
        return store
