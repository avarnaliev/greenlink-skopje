"""One evidence line in the submission: `SOURCE_ID | original file, locator | supported claim`."""

from genai_skopje.dataset import Source

_FORBIDDEN = ("|", "\n", "\r")


class EvidenceError(ValueError):
    """An evidence part is empty or would break the line's three-part format."""


def evidence_line(source: Source, locator: str, claim: str) -> str:
    locator, claim = locator.strip(), claim.strip()
    if not locator or not claim:
        raise EvidenceError(f"{source.source_id}: the locator and the claim must not be empty.")
    if any(mark in part for part in (locator, claim) for mark in _FORBIDDEN):
        raise EvidenceError(f"{source.source_id}: the locator or the claim contains '|' or a line break.")
    if not locator.startswith(source.original_file):
        locator = f"{source.original_file}, {locator}"
    return f"{source.source_id} | {locator} | {claim}"
