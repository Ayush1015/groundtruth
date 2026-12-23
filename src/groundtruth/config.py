"""Runtime configuration.

Defaults are chosen so that `python -m groundtruth.eval.harness` works on a
fresh clone with no API key, no model download and no network.

`GT_LLM` selects the drafter:

  auto    (default) Gemini when GEMINI_API_KEY is set, offline otherwise
  gemini  Gemini only; a missing key is an error, not a silent fallback
  mock    the deterministic offline drafter, never any network
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Config:
    # where the evidence comes from
    corpus_dir: Path = field(default_factory=lambda: Path(os.environ.get("GT_CORPUS", "corpus")))
    artifacts_dir: Path = field(default_factory=lambda: Path(os.environ.get("GT_ARTIFACTS", "artifacts")))

    # retrieval
    chunk_chars: int = 1100
    top_k: int = 6
    artefact_k: int = 4          # extra candidates retrieved by artefact tag
    embedding_dim: int = 4096
    lexical_weight: float = 0.4
    min_score: float = 0.08

    # drafting
    llm: str = field(default_factory=lambda: os.environ.get("GT_LLM", "auto"))
    drafting_mode: str = "evidence_first"  # evidence_first | eager
    gemini_model: str = field(default_factory=lambda: os.environ.get("GT_GEMINI_MODEL", "gemini-2.0-flash"))
    gemini_api_key: Optional[str] = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY"))

    # verification
    require_span_tokens: int = 4
    paraphrase: bool = field(default_factory=lambda: os.environ.get("GT_PARAPHRASE", "1") != "0")
    paraphrase_window: int = field(default_factory=lambda: _env_int("GT_PARAPHRASE_WINDOW", 60))
    max_claims_per_requirement: int = 1

    # eval
    golden_path: Path = field(default_factory=lambda: REPO_ROOT / "data" / "golden" / "jds.jsonl")
    adversarial_path: Path = field(default_factory=lambda: REPO_ROOT / "data" / "golden" / "adversarial.jsonl")

    def ensure_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def llm_kwargs(self) -> dict:
        kwargs = {"model": self.gemini_model}
        if self.gemini_api_key:
            kwargs["api_key"] = self.gemini_api_key
        return kwargs
