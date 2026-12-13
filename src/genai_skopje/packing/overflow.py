"""What does not fit (package V2, 16.11.2026).

The hits are taken round-robin by source, so one large source does not fill the evidence: the best place of each
source, then the second of each, and so on. A place longer than piece_max_tokens keeps windows of cut_window_chars
around the question's words it holds (hit.matched), in the order of the text, joined by "…"; without them its
start. A place that does not fit what is left of the evidence budget is dropped, and a smaller one after it may
still fit.
"""

import re
from collections.abc import Callable, Sequence

from genai_skopje.packing.config import PackingSettings
from genai_skopje.packing.model import Label
from genai_skopje.packing.shapes import CUT, Place
from genai_skopje.packing.tokens import estimate_tokens


class Evidence:
    """The labels and blocks of the evidence as they are added, within a budget of tokens. A block holds at most one
    E number: a piece, or a row with the labels of its cells."""

    def __init__(self, settings: PackingSettings, budget: int, number: int = 0) -> None:
        self.settings, self.left, self.number = settings, budget, number
        self.labels: dict[str, Label] = {}
        self.blocks: list[str] = []
        self.tokens = self.included = self.dropped = self.cut = 0

    def peek(self) -> str:
        """The label the next numbered block gets."""
        return f"E{self.number + 1}"

    def add(self, block: str, labels: list[Label], *, cut: bool = False, cap: int | None = None,
            numbered: bool = True) -> bool:
        """Adds the block when it fits what is left (and `cap`, a smaller limit of the caller), else counts it as
        dropped. A block with labels takes the next E number (its row's, or that of its cells), unless it is not
        `numbered`: a row labelled before keeps its number."""
        tokens = estimate_tokens(block, self.settings)
        if tokens > self.left or (cap is not None and tokens > cap):
            self.dropped += 1
            return False
        self.left -= tokens
        self.tokens += tokens
        self.blocks.append(block)
        self.labels |= {label.label: label for label in labels}
        if labels:
            self.included += 1
            self.number += numbered
        self.cut += cut
        return True


def fit_prefix(text: str, budget: int, block: Callable[[str], str], settings: PackingSettings) -> str | None:
    """The longest start of `text`, with "…" where it is cut, whose block fits `budget` tokens; None when not even
    the block of "…" fits. The estimate grows with the text, so the start is found by halving."""
    if estimate_tokens(block(text), settings) <= budget:
        return text
    if estimate_tokens(block(CUT), settings) > budget:
        return None
    low, high = 0, len(text) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_tokens(block(text[:middle] + CUT), settings) <= budget:
            low = middle
        else:
            high = middle - 1
    return text[:low] + CUT


def round_robin(places: Sequence[Place]) -> list[Place]:
    by_source: dict[str, list[Place]] = {}
    for place in places:
        by_source.setdefault(place.hit.source_id, []).append(place)
    queues = list(by_source.values())
    return [queue[i] for i in range(max(map(len, queues), default=0)) for queue in queues if i < len(queue)]


def _windows(text: str, matched: Sequence[str], width: int) -> list[tuple[int, int]]:
    half = width // 2
    spans = sorted((max(0, m.start() - half), min(len(text), m.end() + half))
                   for term in matched for m in re.finditer(re.escape(term), text, re.IGNORECASE))
    merged: list[tuple[int, int]] = []
    for start, end in spans or [(0, min(len(text), width))]:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _joined(text: str, windows: Sequence[tuple[int, int]]) -> str:
    inner = CUT.join(text[start:end] for start, end in windows)
    return (CUT if windows[0][0] > 0 else "") + inner + (CUT if windows[-1][1] < len(text) else "")


def cut_around(text: str, matched: Sequence[str], settings: PackingSettings) -> str:
    """`text`, or its windows around the matched words within piece_max_tokens (see the module)."""
    limit = settings.piece_max_tokens
    if estimate_tokens(text, settings) <= limit:
        return text
    windows = _windows(text, matched, settings.cut_window_chars)
    kept = []
    for window in windows:
        if estimate_tokens(_joined(text, kept + [window]), settings) > limit:
            break
        kept.append(window)
    if kept:
        return _joined(text, kept)
    # Not even the first window fits: as much of the text from its start as does.
    start = windows[0][0]
    lead = CUT if start > 0 else ""
    return lead + (fit_prefix(text[start:], limit, lambda part: lead + part, settings) or "")
