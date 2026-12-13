"""The parts of a question (skeleton v2, 30.11.2026): the program splits the Question, never the Context, into the
sentences that end with "?". A sentence without one ("Give the count for each.") is glued to the part before it, or
to the next one when it comes first. A "." is the end of a sentence only before white space and a capital letter, a
quote or a bracket, and not after an abbreviation, a single letter or a word with a dot inside ("U.S.", "No. 5",
"3.5 km" stay whole). Without a "?" the whole question is one part; the parts over `limit` are glued to the last.
"""

import re
from collections.abc import Collection

# The end of a sentence: marks, closing quotes or brackets, then white space or the end of the text.
_END = re.compile(r"([.!?]+)([\"')\]]*)(\s+|$)")
_OPENERS = "\"'(["
_CLOSERS = "\"')]"


def _abbreviation(token: str, abbreviations: Collection[str]) -> bool:
    word = token.lstrip(_OPENERS).lower()
    return (len(word) == 1 and word.isalpha()) or "." in word or word in abbreviations


def sentences(text: str, abbreviations: Collection[str] = ()) -> list[str]:
    """The sentences of `text`, in order, without the white space between them."""
    found: list[str] = []
    start = 0
    for match in _END.finditer(text):
        marks, rest = match.group(1), match.end()
        if "?" not in marks and match.group(3):
            following = text[rest:rest + 1]
            if not (following.isupper() or following in _OPENERS):
                continue
            tokens = text[start:match.start(1)].split()
            if marks == "." and tokens and _abbreviation(tokens[-1], abbreviations):
                continue
        found.append(text[start:match.end(2)].strip())
        start = rest
    tail = text[start:].strip()
    if tail:
        found.append(tail)
    return [item for item in found if item]


def split_parts(question: str, limit: int, abbreviations: Collection[str] = ()) -> list[str]:
    """The parts of `question`: at most `limit`, each a sentence with a "?" and the sentences glued to it; [] for a
    question without text."""
    parts: list[str] = []
    leading: list[str] = []
    for sentence in sentences(question, abbreviations):
        if sentence.rstrip(_CLOSERS).endswith("?"):
            parts.append(" ".join([*leading, sentence]))
            leading = []
        elif parts:
            parts[-1] = f"{parts[-1]} {sentence}"
        else:
            leading.append(sentence)
    if leading:
        parts.append(" ".join(leading))
    keep = max(limit, 1)
    if len(parts) > keep:
        parts[keep - 1:] = [" ".join(parts[keep - 1:])]
    return parts
