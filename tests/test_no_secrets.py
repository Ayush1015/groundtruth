"""A committed API key is the one defect this project must never ship.

The pattern is Google's: `AIza` followed by 35 URL-safe characters. It is
checked in the test suite and again in CI, so a key pasted into a README or a
script fails the build instead of leaking for months.
"""

import re
from pathlib import Path

KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{35}")
ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "artifacts", "__pycache__", ".pytest_cache"}


def test_no_google_api_key_is_committed():
    hits = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or set(path.parts) & SKIP:
            continue
        if path.suffix in {".npy", ".joblib", ".png", ".pdf", ".zip"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if KEY_PATTERN.search(text):
            hits.append(str(path.relative_to(ROOT)))
    assert hits == [], f"a Google API key is committed in: {hits}"


def test_env_example_documents_the_key_without_a_value():
    text = (ROOT / ".env.example").read_text()
    assert "GEMINI_API_KEY" in text
    assert KEY_PATTERN.search(text) is None
