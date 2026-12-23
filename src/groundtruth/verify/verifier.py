"""The verifier.

A claim is allowed through only if deterministic checks pass against the
evidence it cites. There are two acceptance paths, and every claim records which
one let it through.

PATH 1, `span` - the strict path:

1. CITATION   the claim cites at least one retrieved chunk.
2. TERMS      every content word in the claim occurs in that evidence. (Resume
              action verbs are exempt; they are not assertions.)
3. NUMBERS    every number in the claim occurs in that evidence. This is the
              check that kills invented metrics, which is the failure mode
              that costs an engineer an interview.
4. SPAN       the claim contains at least one verbatim run of N tokens from the
              evidence.
5. POLARITY   if every evidence sentence naming the technology negates it, the
              claim is refused.

PATH 2, `paraphrase` - the second chance, added in v0.2:

When path 1 fails only because the wording is not verbatim, a claim written in
the writer's own words is accepted if

2'. TERMS     every content word occurs in the cited evidence, compared by word
              family ("protection" against "protects"), in any order, and
3'. NUMBERS   every number matches exactly, and
4'. LOCALITY  those words sit together: the shortest run of evidence tokens that
              contains all of them is at most `paraphrase_window` tokens.

Numbers and technology names are compared exactly on both paths, and the
polarity check applies to both. A claim that invents a metric, names a tool the
evidence never mentions, or flips a negation is refused on both paths.

What path 2 gives up: word order. What it keeps: the vocabulary has to be the
evidence's vocabulary, and it has to appear in one region of one cited chunk
rather than being assembled from words scattered across a long file.

A claim that fails is rewritten by dropping the offending clauses, then checked
again. If nothing survives, the claim is refused and recorded with the reason.

This is lexical grounding, not entailment. It cannot catch a sentence whose
words all appear in the evidence but whose meaning does not. The README states
that limit, and `data/golden/adversarial.jsonl` measures how often it bites.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..lexicon import find_tech, tech_forms as _tech_forms
from ..text import (
    STOPWORDS,
    claim_families,
    content_tokens,
    family,
    family_present,
    family_set,
    normalise,
    numbers,
    raw_tokens,
    smallest_window,
)
from ..types import Claim, EvidenceChunk

# Action verbs a resume bullet may open with. Exempt from the term check
# because "Built the X" asserts nothing about X beyond what follows.
ACTION_VERBS: Set[str] = {
    "build", "built", "implement", "implemented", "write", "wrote", "written",
    "design", "designed", "develop", "developed", "create", "created",
    "ship", "shipped", "add", "added", "extend", "extended", "test", "tested",
    "lead", "led", "own", "owned", "run", "ran", "deliver", "delivered",
    "engineer", "engineered", "refactor", "refactored", "maintain", "maintained",
    "automate", "automated", "integrate", "integrated", "migrate", "migrated",
    "review", "reviewed", "deploy", "deployed", "cut", "reduce", "reduced",
    "improve", "improved", "support", "supported", "use", "used", "using",
    "practise", "practised", "practice", "practiced", "handle", "handled",
    "participate", "participated", "contribute", "contributed", "collaborate",
    "collaborated", "write", "authored", "author", "import", "imported",
    "pin", "pinned", "measure", "measured", "expose", "exposed", "declare",
    "declared", "wire", "wired", "cover", "covered", "seed", "seeded",
    "check", "checks", "checked", "validate", "validates", "validated",
    "ensure", "ensures", "expose", "exposes", "persist", "persists",
    "record", "records", "reject", "rejects", "accept", "accepts",
    "return", "returns", "provide", "provides", "store", "stores",
}

# Words that flip the meaning of a sentence. A claim that quotes "requires no
# Redis" is not evidence of Redis, and a bag-of-words check cannot see that on
# its own, so polarity is checked explicitly.
_NEGATION = re.compile(
    r"\b(no|not|never|without|cannot|can't|doesn't|don't|isn't|aren't|won't|"
    r"no longer|intentionally|deliberately|avoid|avoids|avoids)\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT = re.compile(r"(?:;\s*)|(?:,\s+(?=(?:and|while|with|which|then)\b))|(?:\s+and\s+)")


@dataclass
class CheckResult:
    passed: bool
    reasons: List[str] = field(default_factory=list)
    unsupported_terms: List[str] = field(default_factory=list)
    unsupported_numbers: List[str] = field(default_factory=list)
    unsupported_tech: List[str] = field(default_factory=list)
    matched_span: str = ""
    accepted_by: str = ""                 # "span" | "paraphrase" | ""
    window: Optional[int] = None          # shortest run of evidence tokens holding the claim's words
    family_matched: List[str] = field(default_factory=list)   # words matched only by family

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "accepted_by": self.accepted_by,
            "reasons": self.reasons,
            "unsupported_terms": self.unsupported_terms,
            "unsupported_numbers": self.unsupported_numbers,
            "unsupported_tech": self.unsupported_tech,
            "matched_span": self.matched_span,
            "window": self.window,
            "family_matched": self.family_matched,
        }


def split_clauses(text: str) -> List[str]:
    parts = [p.strip(" .") for p in _CLAUSE_SPLIT.split(text) if p and p.strip(" .")]
    return parts or [text.strip()]


def _evidence_texts(evidence: Sequence[EvidenceChunk]) -> str:
    return "\n".join(c.ground_text() for c in evidence)


def _number_present(number: str, evidence_numbers: Set[str], evidence_text: str) -> bool:
    if number in evidence_numbers:
        return True
    stripped = number.rstrip("%")
    if stripped in evidence_numbers:
        return True
    # 1.37 in the claim, "1.37 ms" in the evidence: already covered above.
    # 10 in the claim, "10,000" in the evidence: not covered, and should not be.
    return False


def _spans(text: str, n: int) -> Set[Tuple[str, ...]]:
    toks = [t.lower() for t in raw_tokens(text)]
    return {tuple(toks[i : i + n]) for i in range(0, max(0, len(toks) - n + 1))}


def _shortest_window(
    claim: str, evidence: Sequence[EvidenceChunk], min_share: float = 0.6
) -> Optional[int]:
    """Smallest run of tokens inside one chunk that holds the claim's vocabulary.

    Every claim word has to be somewhere in the cited evidence (the family term
    check enforces that). This function asks the stricter question: do enough of
    them sit together, in one region of one chunk, to call the claim grounded?
    `min_share` is the fraction that must be inside the window. At 1.0 a claim
    assembled from words spread across several chunks fails; at 0.6 the core of
    the claim has to be local while a peripheral word may come from a second
    cited chunk.
    """
    needed = set(claim_families(claim, ACTION_VERBS))
    if not needed:
        return 0
    required = max(1, int(len(needed) * min_share + 0.999))
    best: Optional[int] = None
    for chunk in evidence:
        tokens = [family(tok) for tok in raw_tokens(chunk.ground_text())]
        present = needed & set(tokens)
        if len(present) < required:
            continue
        span = smallest_window(tokens, present)
        if span is not None and (best is None or span < best):
            best = span
    return best


def check_claim(
    text: str,
    evidence: Sequence[EvidenceChunk],
    require_span_tokens: int = 4,
    paraphrase: bool = True,
    paraphrase_window: int = 60,
) -> CheckResult:
    """Run the checks. Pure function: no state, no model, no network."""
    result = CheckResult(passed=False)

    if not text.strip():
        result.reasons.append("empty_claim")
        return result
    if not evidence:
        result.reasons.append("no_evidence_cited")
        return result

    ev_text = _evidence_texts(evidence)
    ev_terms = set(content_tokens(ev_text))
    # "Dockerfile" in a path is evidence of Docker; "cpp" is evidence of C++.
    # Canonical names found in the evidence are therefore evidence too, and so
    # are the technology tags on extracted artefacts.
    ev_terms |= set(find_tech(ev_text))
    ev_numbers = set(numbers(ev_text))

    # --- 2. terms (strict) ---------------------------------------------
    claim_terms = [
        normalise(t)
        for t in raw_tokens(text)
        if t.lower() not in STOPWORDS and t.lower() not in ACTION_VERBS
    ]
    missing: List[str] = []
    for term in claim_terms:
        if term in ev_terms:
            continue
        if len(term) <= 1:
            continue
        if term.isdigit():
            continue  # handled by the number check
        if term not in missing:
            missing.append(term)
    result.unsupported_terms = missing

    # --- 2'. terms (word family, for the paraphrase path) --------------
    ev_families = family_set(ev_text)
    family_missing: List[str] = []
    family_matched: List[str] = []
    for tok in raw_tokens(text):
        low = tok.lower()
        if low in STOPWORDS or low in ACTION_VERBS or len(low) <= 1:
            continue
        if low.isdigit():
            continue
        if family_present(low, ev_families):
            if normalise(low) not in ev_terms:
                family_matched.append(low)
            continue
        family_missing.append(low)
    result.family_matched = sorted(set(family_matched))

    # --- 3. numbers ----------------------------------------------------
    bad_numbers = [n for n in numbers(text) if not _number_present(n, ev_numbers, ev_text)]
    result.unsupported_numbers = bad_numbers

    # --- technology scope ---------------------------------------------
    claim_tech = set(find_tech(text))
    ev_tech = set(find_tech(ev_text))
    unknown_tech = sorted(t for t in claim_tech if t not in ev_tech and t not in ACTION_VERBS)
    result.unsupported_tech = unknown_tech

    # --- polarity ------------------------------------------------------
    negated: List[str] = []
    for tech in claim_tech:
        if tech not in ev_tech:
            continue
        sentences_with_tech = [
            sentence
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", ev_text)
            if any(
                re.search(r"(?<![a-z0-9+#])" + re.escape(form.strip()) + r"(?![a-z0-9+#])", sentence.lower())
                for form in _tech_forms(tech)
            )
        ]
        if sentences_with_tech and all(_NEGATION.search(sentence) for sentence in sentences_with_tech):
            negated.append(tech)
    result.unsupported_tech.extend(t for t in negated if t not in result.unsupported_tech)

    # --- 4. verbatim span ---------------------------------------------
    claim_spans = _spans(text, require_span_tokens)
    ev_spans = _spans(ev_text, require_span_tokens)
    common = claim_spans & ev_spans
    span_ok = bool(common)
    if span_ok:
        result.matched_span = " ".join(sorted(common, key=len, reverse=True)[0])

    # --- 4'. locality of the claim's vocabulary ------------------------
    window = _shortest_window(text, evidence)
    result.window = window
    window_ok = window is not None and window <= paraphrase_window

    # --- decision ------------------------------------------------------
    hard_failures: List[str] = []
    if bad_numbers:
        hard_failures.append("unsupported_numbers")
    if unknown_tech:
        hard_failures.append("unsupported_technology")
    if negated:
        hard_failures.append("negated_in_evidence")

    strict_ok = not missing and not hard_failures and span_ok
    loose_ok = paraphrase and not family_missing and not hard_failures and window_ok

    if strict_ok:
        result.passed = True
        result.accepted_by = "span"
    elif loose_ok:
        result.passed = True
        result.accepted_by = "paraphrase"
    else:
        if missing:
            result.reasons.append("unsupported_terms")
        result.reasons.extend(hard_failures)
        if not span_ok:
            result.reasons.append("no_verbatim_span")
        if paraphrase and not family_missing and not window_ok:
            result.reasons.append("terms_not_local")
    return result


def rewrite_claim(
    text: str,
    evidence: Sequence[EvidenceChunk],
    require_span_tokens: int = 4,
    paraphrase: bool = True,
    paraphrase_window: int = 60,
) -> Tuple[Optional[str], CheckResult]:
    """Drop the clauses that carry unsupported atoms, then re-check.

    Returns (rewritten_text_or_None, final_check). None means nothing survived.
    """
    first = check_claim(text, evidence, require_span_tokens, paraphrase, paraphrase_window)
    if first.passed:
        return text, first

    bad_terms = set(first.unsupported_terms)
    bad_numbers = set(first.unsupported_numbers)
    bad_tech = set(first.unsupported_tech)

    kept: List[str] = []
    for clause in split_clauses(text):
        clause_check = check_claim(clause, evidence, require_span_tokens, paraphrase, paraphrase_window)
        clause_terms = {normalise(t) for t in raw_tokens(clause)}
        if clause_check.passed or (
            not (clause_terms & bad_terms)
            and not (set(numbers(clause)) & bad_numbers)
            and not (set(find_tech(clause)) & bad_tech)
        ):
            kept.append(clause)

    if not kept:
        return None, first

    candidate = ", ".join(kept) if len(kept) > 1 else kept[0]
    if not candidate.endswith("."):
        candidate += "."
    final = check_claim(candidate, evidence, require_span_tokens, paraphrase, paraphrase_window)
    if final.passed:
        return candidate, final
    return None, final


def verify_claim(
    claim: Claim,
    evidence: Sequence[EvidenceChunk],
    require_span_tokens: int = 4,
    paraphrase: bool = True,
    paraphrase_window: int = 60,
) -> Claim:
    """Attach a decision and its reasons to a claim. Mutates and returns it."""
    claim.citations = [c.cite() for c in evidence]
    check = check_claim(claim.text, evidence, require_span_tokens, paraphrase, paraphrase_window)
    if check.passed:
        claim.decision = "accepted"
        claim.reasons = []
        claim.accepted_by = check.accepted_by
        return claim

    rewritten, final = rewrite_claim(
        claim.text, evidence, require_span_tokens, paraphrase, paraphrase_window
    )
    if rewritten is not None:
        claim.text = rewritten
        claim.decision = "rewritten"
        claim.accepted_by = final.accepted_by
        claim.reasons = ["rewritten_after:" + ",".join(check.reasons)]
        return claim

    claim.decision = "refused"
    claim.reasons = final.reasons
    claim.unsupported_terms = final.unsupported_terms
    claim.unsupported_numbers = final.unsupported_numbers
    claim.accepted_by = ""
    return claim
