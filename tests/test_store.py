from groundtruth.store.embeddings import HashingEmbedder, build_embedder
from groundtruth.store.store import EvidenceStore


def test_embedding_is_deterministic_and_normalised():
    emb = HashingEmbedder(dim=512).fit(["a b c", "d e f"])
    v1 = emb.encode("postgresql transaction")
    v2 = emb.encode("postgresql transaction")
    assert (v1 == v2).all()
    assert abs(float((v1 ** 2).sum()) - 1.0) < 1e-5


def test_build_embedder_falls_back_to_hashing():
    assert build_embedder("sentence-transformers").name in ("hashing-tfidf", "sentence-transformers")


def test_search_returns_relevant_chunk(store):
    hits = store.search("HMAC signatures raw request bytes", k=3)
    assert hits
    assert "HMAC" in hits[0].chunk.text


def test_search_respects_kind_filter(store):
    hits = store.search("tests", k=10, kinds=["test"])
    assert hits
    assert all(h.chunk.kind == "test" for h in hits)


def test_search_respects_min_score(store):
    assert store.search("kubernetes terraform helm", k=3, min_score=0.9) == []


def test_metadata_boost_finds_language_files(store):
    # the word "python" is not in the corpus prose, but .py files are Python
    hits = store.search("python", k=3)
    assert any(h.chunk.path.endswith(".py") for h in hits)


def test_save_and_load_roundtrip(store, tmp_path):
    store.save(tmp_path / "idx")
    loaded = EvidenceStore.load(tmp_path / "idx")
    assert len(loaded.chunks) == len(store.chunks)
    assert loaded.search("HMAC", k=1)[0].chunk.chunk_id == store.search("HMAC", k=1)[0].chunk.chunk_id


def test_stats_shape(store):
    stats = store.stats()
    assert stats["chunks"] == len(store.chunks)
    assert "readme" in stats["kinds"]
    assert stats["repos"] == ["ledger-service"]


def test_get_by_id(store):
    chunk = store.chunks[0]
    assert store.get(chunk.chunk_id) is chunk
    assert store.get("missing") is None
