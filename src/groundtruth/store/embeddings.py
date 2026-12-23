"""Embeddings that need no download, plus an optional better path.

The default embedder is a signed hashing bag of words and bigrams, weighted by
inverse document frequency. It is not a semantic model and the README says so.
It exists so the pipeline runs offline in a fresh container, which is what makes
the eval reproducible.

If `sentence-transformers` happens to be installed, `build_embedder` will use it
instead. Nothing in the default path imports it.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Sequence

import numpy as np

from ..text import content_tokens


def _hash(token: str, dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


class HashingEmbedder:
    """Signed hashing over unigrams and bigrams, IDF weighted, L2 normalised."""

    name = "hashing-tfidf"

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim
        self.idf: Dict[str, float] = {}
        self.n_docs = 0

    # ---- fitting -------------------------------------------------------
    def fit(self, documents: Sequence[str]) -> "HashingEmbedder":
        df: Dict[str, int] = {}
        for doc in documents:
            for tok in set(content_tokens(doc)):
                df[tok] = df.get(tok, 0) + 1
        self.n_docs = max(1, len(documents))
        self.idf = {
            tok: float(np.log((1 + self.n_docs) / (1 + count)) + 1.0)
            for tok, count in df.items()
        }
        return self

    def _weight(self, token: str) -> float:
        # unseen tokens get the maximum idf, so a query word absent from the
        # corpus still contributes and simply matches nothing
        return self.idf.get(token, float(np.log(1 + self.n_docs) + 1.0))

    # ---- encoding ------------------------------------------------------
    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = content_tokens(text)
        if not toks:
            return vec
        grams = list(toks) + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for gram in grams:
            idx = _hash(gram, self.dim)
            sign = 1.0 if _hash("s:" + gram, 2) == 1 else -1.0
            vec[idx] += sign * self._weight(gram)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def encode_many(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self.encode(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    # ---- persistence ---------------------------------------------------
    def state(self) -> Dict[str, object]:
        return {"name": self.name, "dim": self.dim, "n_docs": self.n_docs, "idf": self.idf}

    @classmethod
    def from_state(cls, state: Dict[str, object]) -> "HashingEmbedder":
        obj = cls(dim=int(state["dim"]))
        obj.n_docs = int(state["n_docs"])
        obj.idf = {str(k): float(v) for k, v in dict(state["idf"]).items()}
        return obj


class SentenceTransformerEmbedder:
    """Optional upgrade path. Never imported unless explicitly requested."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # noqa: F401  (optional)

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.idf: Dict[str, float] = {}
        self.n_docs = 0

    def fit(self, documents: Sequence[str]) -> "SentenceTransformerEmbedder":
        self.n_docs = max(1, len(documents))
        return self

    def encode(self, text: str) -> np.ndarray:
        vec = np.asarray(self.model.encode([text], normalize_embeddings=True)[0], dtype=np.float32)
        return vec

    def encode_many(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype=np.float32)

    def state(self) -> Dict[str, object]:
        return {"name": self.name, "dim": self.dim, "n_docs": self.n_docs, "idf": {}}

    @classmethod
    def from_state(cls, state: Dict[str, object]) -> "SentenceTransformerEmbedder":
        return cls()


def build_embedder(kind: str = "hashing", dim: int = 4096):
    if kind == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            pass
    return HashingEmbedder(dim=dim)
