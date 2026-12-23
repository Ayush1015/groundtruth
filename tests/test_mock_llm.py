from groundtruth.llm.factory import build_llm
from groundtruth.llm.mock import MockLLM, _best_line, _reads_like_prose, _usable
from groundtruth.types import EvidenceChunk, Requirement


def chunk(text: str, kind: str = "readme", path: str = "README.md") -> EvidenceChunk:
    return EvidenceChunk("c1", "repo", path, kind, 1, 2, text)


def req(keyword: str = "postgresql", text: str = "Experience with PostgreSQL") -> Requirement:
    return Requirement("r1", text, keyword, [keyword])


def test_drafts_from_a_line_that_names_the_technology():
    evidence = [chunk("- Uses PostgreSQL unique constraints on both event IDs and idempotency keys.")]
    draft = MockLLM().draft_claim(req(), evidence)
    assert "PostgreSQL" in draft
    assert draft.startswith("Uses") or draft.split()[0] in ("Built", "Implemented", "Wrote", "Designed", "Extended", "Tested")


def test_declines_when_no_line_names_the_technology():
    evidence = [chunk("A small service that reconciles payments against a ledger.")]
    assert MockLLM().draft_claim(req("langgraph", "Experience with LangGraph"), evidence) == ""


def test_eager_mode_always_drafts():
    evidence = [chunk("A small service.")]
    draft = MockLLM(mode="eager").draft_claim(req("langgraph", "Experience with LangGraph"), evidence)
    assert "LangGraph" in draft


def test_docstring_path_for_language_requirements():
    code = chunk(
        '"""Order allocation service.\n\nOne dispatcher picks a partner for each order.\n"""\n\nx = 1\n',
        kind="code",
        path="app.py",
    )
    draft = MockLLM().draft_claim(req("python", "Strong Python skills"), [code])
    assert "Python" in draft


def test_unusable_lines_are_rejected():
    assert not _usable("docker compose up --build -d")
    assert not _reads_like_prose("Requires GCC 11 and CMake 3.22 for the build")
    assert not _usable("pip install -r requirements.txt")
    assert _usable("Uses PostgreSQL unique constraints on both event IDs and idempotency keys.")


def test_best_line_prefers_prose_over_boilerplate():
    evidence = [
        chunk("Requires Node.js 22 and PostgreSQL 16 to run locally."),
        chunk("Uses PostgreSQL unique constraints on both event IDs and idempotency keys."),
    ]
    line = _best_line(evidence, ["postgresql", "postgres"])
    assert line is not None and line.startswith("Uses")


def test_factory():
    assert build_llm("mock").name == "mock"
    assert build_llm("mock", "eager").mode == "eager"
