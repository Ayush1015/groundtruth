"""Split files into retrievable chunks that keep their line numbers.

Chunk boundaries matter for two reasons. Retrieval works better on coherent
units than on whole files, and every claim the system emits has to cite a
specific span, so a chunk must be able to say which lines it came from.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from .loader import RepoFile
from .artefacts import extract_artefacts
from ..types import Artefact, EvidenceChunk

_MIN_CHUNK = 80
_CODE_BOUNDARY = re.compile(r"^(?:async\s+)?(?:def|class|function|export\s+(?:default\s+)?function|const\s+\w+\s*=\s*(?:async\s*)?\(|func|pub\s+fn|int\s+main)\b")


def _split_markdown(text: str) -> List[Tuple[int, int, str]]:
    """Markdown chunks: one per heading section, split further if long."""
    lines = text.splitlines()
    sections: List[Tuple[int, int, List[str]]] = []
    start = 0
    buf: List[str] = []
    for idx, line in enumerate(lines):
        if line.startswith("#") and buf:
            sections.append((start, idx - 1, buf))
            start = idx
            buf = [line]
        else:
            buf.append(line)
    if buf:
        sections.append((start, len(lines) - 1, buf))

    out: List[Tuple[int, int, str]] = []
    for start_line, end_line, body in sections:
        body_text = "\n".join(body).strip()
        if not body_text:
            continue
        out.append((start_line + 1, end_line + 1, body_text))
    return out


def _split_code(text: str) -> List[Tuple[int, int, str]]:
    """Code chunks: cut at top-level definition boundaries, then cap the size."""
    lines = text.splitlines()
    starts = [0]
    for idx, line in enumerate(lines):
        if idx and _CODE_BOUNDARY.match(line) and line[:1] not in (" ", "\t"):
            starts.append(idx)
    starts.append(len(lines))

    out: List[Tuple[int, int, str]] = []
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        body = "\n".join(lines[a:b]).strip("\n")
        if body.strip():
            out.append((a + 1, b, body))
    return out


def chunk_text(text: str, max_chars: int = 1100) -> List[Tuple[int, int, str]]:
    """Generic fallback: blank-line paragraphs, packed up to max_chars."""
    lines = text.splitlines()
    blocks: List[Tuple[int, int, str]] = []
    start = 0
    buf: List[str] = []
    for idx, line in enumerate(lines):
        if not line.strip() and buf:
            blocks.append((start + 1, idx, "\n".join(buf)))
            buf = []
            start = idx + 1
        else:
            if not buf:
                start = idx
            buf.append(line)
    if buf:
        blocks.append((start + 1, len(lines), "\n".join(buf)))

    packed: List[Tuple[int, int, str]] = []
    cur_start, cur_end, cur_text = None, None, ""
    for a, b, body in blocks:
        if not body.strip():
            continue
        if cur_text and len(cur_text) + len(body) > max_chars:
            packed.append((cur_start, cur_end, cur_text))
            cur_start, cur_end, cur_text = a, b, body
        else:
            if cur_text:
                cur_text += "\n\n" + body
                cur_end = b
            else:
                cur_start, cur_end, cur_text = a, b, body
    if cur_text:
        packed.append((cur_start, cur_end, cur_text))
    return packed


def _cap(chunks: List[Tuple[int, int, str]], max_chars: int) -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    for a, b, body in chunks:
        if len(body) <= max_chars:
            out.append((a, b, body))
            continue
        lines = body.splitlines()
        step = max(1, len(lines) // max(1, (len(body) // max_chars) + 1))
        for i in range(0, len(lines), step):
            piece = "\n".join(lines[i : i + step]).strip()
            if len(piece) >= 20:
                out.append((a + i, min(b, a + i + step - 1), piece))
    return out


def _attach(artefacts: List[Artefact], a: int, b: int) -> List[Artefact]:
    """Artefacts whose source line falls inside this chunk's range."""
    return [art for art in artefacts if a <= art.line <= b]


def chunk_file(repo_file: RepoFile, max_chars: int = 1100) -> List[EvidenceChunk]:
    if repo_file.kind in ("readme", "benchmark") or repo_file.path.endswith((".md", ".rst")):
        raw = _split_markdown(repo_file.text)
    elif repo_file.kind in ("code", "schema"):
        raw = _split_code(repo_file.text)
    else:
        raw = chunk_text(repo_file.text, max_chars)

    try:
        artefacts = extract_artefacts(repo_file)
    except Exception:  # a malformed file must not take the corpus down
        artefacts = []

    chunks: List[EvidenceChunk] = []
    for a, b, body in _cap(raw, max_chars):
        if len(body.strip()) < _MIN_CHUNK and repo_file.kind == "code":
            # tiny stubs still carry signal in small repos; keep them but they
            # will rank low on their own.
            pass
        if not body.strip():
            continue
        cid = f"{repo_file.repo}:{repo_file.path}:{a}-{b}"
        chunks.append(
            EvidenceChunk(
                chunk_id=cid,
                repo=repo_file.repo,
                path=repo_file.path,
                kind=repo_file.kind,
                start_line=a,
                end_line=b,
                text=body,
                artefacts=_attach(artefacts, a, b),
            )
        )
    return chunks
