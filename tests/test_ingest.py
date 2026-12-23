from pathlib import Path

from groundtruth.ingest.chunker import chunk_file, chunk_text
from groundtruth.ingest.loader import RepoFile, file_kind, load_corpus


def test_file_kind_classification():
    assert file_kind("README.md") == "readme"
    assert file_kind("tests/test_api.py") == "test"
    assert file_kind("docs/benchmarks.md") == "benchmark"
    assert file_kind("Dockerfile") == "config"
    assert file_kind("src/main.py") == "code"


def test_component_named_result_is_not_a_benchmark():
    # a React component called ResultCard is source, not a benchmark report
    assert file_kind("client/src/components/ResultCard.jsx") == "code"


def test_markdown_chunks_keep_heading_boundaries(chunks):
    readme = [c for c in chunks if c.path == "README.md"]
    assert len(readme) >= 2
    assert any("What it does" in c.text for c in readme)


def test_chunks_carry_line_numbers(chunks):
    for chunk in chunks:
        assert chunk.start_line >= 1
        assert chunk.end_line >= chunk.start_line


def test_code_chunks_split_on_definitions():
    text = "import os\n\n\ndef a():\n    return 1\n\n\ndef b():\n    return 2\n"
    repo_file = RepoFile("r", "m.py", Path("/tmp/m.py"), "code", text)
    parts = chunk_file(repo_file)
    assert any("def a" in c.text for c in parts)
    assert any("def b" in c.text for c in parts)


def test_chunk_text_packs_paragraphs():
    text = "\n\n".join(["word " * 30, "other " * 30])
    parts = chunk_text(text, max_chars=100)
    assert len(parts) >= 2


def test_load_corpus_skips_binaries_and_lockfiles(mini_corpus):
    (mini_corpus / "ledger-service" / "logo.png").write_bytes(b"\x89PNG")
    (mini_corpus / "ledger-service" / "package-lock.json").write_text("{}")
    files = load_corpus(mini_corpus)
    paths = {f.path for f in files}
    assert "logo.png" not in paths
    assert "package-lock.json" not in paths
    assert "README.md" in paths
