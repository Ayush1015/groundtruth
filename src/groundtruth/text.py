"""Tokenisation and normalisation shared by retrieval and verification.

The verifier's whole argument rests on being able to say "this word in the claim
does not occur anywhere in the evidence this claim cites". That requires one
tokeniser used by both sides, otherwise a token can look absent only because the
two sides split it differently.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set

# Words that carry no assertion on their own. Kept deliberately short: every
# word added here is a word the verifier stops checking.
STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "so", "as",
    "at", "by", "for", "from", "in", "into", "of", "on", "onto", "over",
    "to", "with", "within", "without", "via", "per", "across", "after",
    "before", "during", "under", "between", "through", "about", "against",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "has", "have", "had", "do", "does", "did", "doing",
    "i", "we", "you", "he", "she", "it", "they", "them", "their", "our",
    "my", "your", "his", "her", "its", "this", "that", "these", "those",
    "which", "who", "whom", "whose", "what", "when", "where", "why", "how",
    "not", "no", "nor", "only", "also", "both", "each", "any", "all", "some",
    "more", "most", "much", "many", "few", "other", "such", "own", "same",
    "can", "could", "should", "would", "may", "might", "must", "will",
    "up", "down", "out", "off", "again", "further", "once", "here", "there",
    "one", "two", "three", "very", "just", "too", "now", "yet", "still",
    "built", "build", "builds", "using", "used", "use", "uses", "wrote",
    "written", "made", "make", "makes", "worked", "works", "work",
}

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#._-]*|\d[\d,]*(?:\.\d+)?%?")
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


def raw_tokens(text: str) -> List[str]:
    """Every token, stopwords included. Used for verbatim-span checks."""
    return [m.group(0) for m in _TOKEN_RE.finditer(text)]


_SIBILANT_ES = ("ses", "xes", "zes", "ches", "shes")


def stem(token: str) -> str:
    """A deliberately small suffix stripper.

    Not a linguistically correct stemmer. It exists so that "pipelines" in a
    claim matches "pipeline" in the evidence, and nothing more. The rules are
    ordered longest-first so that one pass is enough, and the plural rule skips
    words that already end in s ("redis", "analysis") because stripping those
    turns two different words into the same token.
    """
    t = token
    if len(t) <= 3:
        return t
    if t.endswith(_SIBILANT_ES):
        return t[:-2]
    for suffix, replacement in (
        ("ingly", ""),
        ("edly", ""),
        ("ing", ""),
        ("ies", "y"),
        ("ied", "y"),
        ("ed", ""),
        ("ly", ""),
        ("s", ""),
    ):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            if suffix == "s" and t.endswith(("ss", "us", "is")):
                continue
            return t[: -len(suffix)] + replacement
    return t


def normalise(token: str) -> str:
    return stem(token.lower().strip("._-"))


_URL_RE = re.compile(r"https?://\S+|www\.\S+")


def content_tokens(text: str) -> List[str]:
    """Normalised tokens that carry an assertion.

    URLs are stripped before tokenising. They are not assertions, and leaving
    them in makes every token of a link look like evidence.
    """
    out: List[str] = []
    for tok in raw_tokens(_URL_RE.sub(" ", text)):
        low = tok.lower()
        if low in STOPWORDS:
            continue
        out.append(normalise(low))
    return out


def content_set(text: str) -> Set[str]:
    return set(content_tokens(text))


def numbers(text: str) -> List[str]:
    """Numeric literals, comma-stripped so 10,000 and 10000 compare equal."""
    return [m.group(0).replace(",", "") for m in _NUM_RE.finditer(text)]


def sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
    return [p.strip() for p in parts if p.strip()]


def ngrams(tokens: Iterable[str], n: int) -> Set[tuple]:
    seq = list(tokens)
    return {tuple(seq[i : i + n]) for i in range(0, max(0, len(seq) - n + 1))}


# --- v0.2: word families and locality -------------------------------------
#
# The strict token comparison is what makes the verifier cheap and auditable,
# but it rejects a true claim written in other words: "protection" against
# evidence that says "protects", "moving" against "move". The second-chance
# path in the verifier uses `family()` instead, which collapses a word to a
# crude lemma so those pairs compare equal.
#
# It is deliberately not a stemmer for information retrieval. It strips one
# derivational suffix, then the inflectional suffixes `stem()` already knows,
# then a trailing "e". Two words that share a family key are treated as the
# same word for the term check only; numbers and technology names are still
# compared exactly.

_DERIVATIONAL = (
    "ational", "ations", "ation", "ition", "ments", "ment", "ances", "ance",
    "ences", "ence", "ities", "ity", "ives", "ive", "ions", "ion", "ness",
    "ally", "ical", "ers", "ors", "er", "or", "al", "ly",
)


def family(token: str) -> str:
    """A crude lemma used only by the paraphrase path's term check."""
    t = token.lower().strip("._-")
    # "server-side" and "server side" should compare equal, so compound
    # punctuation is removed rather than treated as a separator.
    t = t.replace("-", "").replace("_", "")
    for suffix in _DERIVATIONAL:
        if t.endswith(suffix) and len(t) - len(suffix) >= 4:
            t = t[: -len(suffix)]
            break
    t = stem(t)
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    return t


def family_set(text: str) -> Set[str]:
    return {family(tok) for tok in raw_tokens(_URL_RE.sub(" ", text))}


def claim_families(text: str, exempt: Set[str] | None = None) -> List[str]:
    """Family keys for the words in a claim that carry an assertion."""
    exempt = exempt or set()
    out: List[str] = []
    for tok in raw_tokens(_URL_RE.sub(" ", text)):
        low = tok.lower()
        if low in STOPWORDS or low in exempt:
            continue
        if _NUM_RE.fullmatch(tok):
            continue
        key = family(tok)
        if len(key) <= 1:
            continue
        if key not in out:
            out.append(key)
    return out


def family_parts(token: str) -> List[str]:
    """Split a compound token so "order-to-partner" can match three words."""
    parts = [p for p in re.split(r"[-._/]", token) if p]
    return [family(p) for p in parts if len(family(p)) > 1]


def family_present(token: str, evidence_families: Set[str]) -> bool:
    """True when the token, or every part of a compound token, is present."""
    key = family(token)
    if key in evidence_families:
        return True
    parts = family_parts(token)
    return len(parts) > 1 and all(p in evidence_families for p in parts)


def smallest_window(tokens: List[str], needed: Set[str]) -> Optional[int]:
    """Length of the shortest run of tokens that contains every needed token.

    This is the locality test behind the paraphrase path: a claim's words may
    appear in any order, but they have to appear together. Words pulled from
    opposite ends of a long chunk leave no such window.
    """
    if not needed:
        return 0
    missing = len(needed)
    counts: Dict[str, int] = {}
    best: Optional[int] = None
    left = 0
    for right, tok in enumerate(tokens):
        if tok in needed:
            counts[tok] = counts.get(tok, 0) + 1
            if counts[tok] == 1:
                missing -= 1
        while missing == 0:
            span = right - left + 1
            if best is None or span < best:
                best = span
            left_tok = tokens[left]
            if left_tok in needed:
                counts[left_tok] -= 1
                if counts[left_tok] == 0:
                    missing += 1
            left += 1
    return best
