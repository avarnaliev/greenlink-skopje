"""The evidence of an answer (package D2, 16.11.2026).

The model's claims are cleaned first: "|" becomes "/", line breaks and runs of white space one space, and a claim is
cut to max_claim_chars at a word boundary. A citation whose claim is then empty is dropped, a label cited before
(in brackets or another case) too, and at most max_citations are kept; on the path without a readable source only
guide labels (G<n>). Packing's evidence_lines turns them into lines, and the labels that name nothing of the pack are
counted. When no line is left, fallback_citations finds lines by the numbers of the answer, except on the path
without a readable source.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.answering.postprocess import cut_at_word
from genai_skopje.packing import Packed, evidence_lines, fallback_citations

_SPACES = re.compile(r"\s+")
GUIDE_PREFIX = "G"


@dataclass(frozen=True)
class AnswerEvidence:
    lines: tuple[str, ...]
    # Cited labels that name nothing of the pack, or that the path does not take.
    unknown: int
    # The lines were found by the numbers of the answer.
    fallback: bool


def clean_claim(text: str, limit: int) -> str:
    return cut_at_word(_SPACES.sub(" ", text.replace("|", "/")).strip(), limit)


def _key(label: str) -> str:
    return label.strip().strip("[]").strip().upper()


def chosen_citations(citations: Sequence[tuple[str, str]], settings: AnsweringSettings, *,
                     guides_only: bool) -> tuple[list[tuple[str, str]], int]:
    """The citations to write lines for, and how many were left out for not being guide labels."""
    chosen: list[tuple[str, str]] = []
    seen: set[str] = set()
    outside = 0
    for label, claim in citations:
        claim, key = clean_claim(claim, settings.max_claim_chars), _key(label)
        if not claim or key in seen:
            continue
        if guides_only and not key.startswith(GUIDE_PREFIX):
            outside += 1
            continue
        seen.add(key)
        chosen.append((label, claim))
    return chosen[:settings.max_citations], outside


def evidence_for(answer: str, citations: Sequence[tuple[str, str]], packed: Packed, settings: RunSettings, *,
                 guides_only: bool) -> AnswerEvidence:
    chosen, outside = chosen_citations(citations, settings.answering, guides_only=guides_only)
    found = evidence_lines(chosen, packed, settings.packing)
    unknown = len(found.unknown) + outside
    if found.lines or guides_only:
        return AnswerEvidence(found.lines, unknown, False)
    lines = evidence_lines(fallback_citations(answer, packed, settings.packing), packed, settings.packing).lines
    return AnswerEvidence(lines, unknown, bool(lines))
