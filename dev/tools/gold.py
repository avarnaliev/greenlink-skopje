"""The gold evidence of Train and dev questions as targets of the B2 measurements (#679, 19.11.2026).

An evidence item is read as retrieval_eval reads it (parse_evidence): one target per locator, with the question's
sources whose file the item names; an item without a known file or locator is a target without one. A pack reaches a
target when it gives the model a label of it: a cell by its own cell label, a row by its row or a cell of it, a key by
its key or a label whose text holds the key's value as a whole token (case-blind), anything else by the same locator.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from genai_skopje.dataset import Source, TrainExample
from genai_skopje.locators import Cell, Key, Locator, SheetRow
from genai_skopje.packing.model import Label
from retrieval_eval import parse_evidence


@dataclass(frozen=True)
class Target:
    question_id: str
    # The question's sources with the cited file; empty when the item names none of them.
    source_ids: tuple[str, ...]
    # None: the item could not be read as a locator.
    locator: Locator | None


def targets(example: TrainExample, sources: Mapping[str, Source]) -> list[Target]:
    own = [sources[source_id] for source_id in example.question.source_ids]
    return [Target(example.question.id, gold.source_ids, gold.locator)
            for item in example.evidence for gold in parse_evidence(item, own)]


def _row(cell: str) -> int:
    return int(cell.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))


def _holds(text: str, value: str) -> bool:
    return re.search(rf"(?<![\w/]){re.escape(value)}(?![\w/])", text, re.IGNORECASE) is not None


def reached(target: Target, labels: Iterable[Label]) -> bool:
    if target.locator is None:
        return False
    own = [label for label in labels if label.source_id in target.source_ids]
    match target.locator:
        case Key(_, value):
            return any(label.locator == target.locator or _holds(label.text, value) for label in own)
        case SheetRow(sheet, row):
            return any(label.locator == target.locator or (isinstance(label.locator, Cell) and
                                                           label.locator.sheet == sheet and
                                                           _row(label.locator.cell) == row) for label in own)
    return any(label.locator == target.locator for label in own)
