"""The answer as it goes into the submission (package D2, 16.11.2026): one line without Markdown headings or bold,
its white space collapsed, cut at the last sentence end within max_answer_chars (else at a word boundary). An answer
of nothing but white space and marks is None.

No answer starts with "#": render_submission refuses a line that does (review round 1, 16.11.2026). Cleaning only
deletes characters and never adds any (the owner's decision of 16.11.2026): bold goes first, then heading marks ("#"s
before white space at the start of a line), then any "#" left at the start ("#3 has 4 trees" is "3 has 4 trees"),
again until nothing changes. A "#" inside the answer stays ("zone #3")."""

import re

_HEADING = re.compile(r"^[ \t]*#+(?:[ \t]+|$)", re.MULTILINE)
_LEADING_SIGNS = re.compile(r"\A#+")
_SPACES = re.compile(r"\s+")
# A sentence ends at ".", "!" or "?" before white space or the end: "3.48" goes on.
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")


def cut_at_word(text: str, limit: int) -> str:
    """`text` within `limit` characters, cut at the last space that keeps it within them; a word longer than the
    limit is cut inside."""
    if len(text) <= limit:
        return text
    # A space at the limit keeps the whole word before it; one at the start would leave nothing.
    space = text[:limit + 1].rfind(" ")
    return (text[:space] if space > 0 else text[:limit]).rstrip()


def _one_line(text: str) -> str:
    """The text on one line, without bold, heading marks or a "#" at its start; repeated until nothing changes."""
    text, before = text.replace("**", ""), None
    while text != before:
        before = text
        text = _SPACES.sub(" ", _HEADING.sub("", text)).strip()
        text = _LEADING_SIGNS.sub("", text)
    return text


def clean_answer(text: str, limit: int) -> str | None:
    text = _one_line(text)
    if not text:
        return None
    if len(text) <= limit:
        return text
    ends = [match.end() for match in _SENTENCE_END.finditer(text) if match.end() <= limit]
    return text[:ends[-1]] if ends else cut_at_word(text, limit)
