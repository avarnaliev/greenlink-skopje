"""The shared types of the period-series family: a spreadsheet as a table of period labels against numeric columns.

Nothing here knows a particular file: columns, labels and units come from the file at answer time.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    index: int            # 0-based position in the header row
    letter: str           # spreadsheet column letter, e.g. "D"
    title: str            # header text as in the file
    percent: bool         # stored as a fraction to be shown x100 (from the header "%"/"percent" or the dictionary)
    unit: str | None      # unit word found in the header or dictionary, e.g. "kWh", "kVA", None


@dataclass(frozen=True)
class Row:
    label: str            # period label as written, e.g. "2031/2032", "31/32" or "2031"
    sheet_row: int        # 1-based row number in the sheet
    values: tuple[float | None, ...]   # by column index; None = no number; index 0 is the label column (None)
    texts: tuple[tuple[int, str], ...] = ()   # (column index, text) of the cells that hold non-numeric text


@dataclass(frozen=True)
class Table:
    key: str              # source id
    role_words: tuple[str, ...]   # lower-case words of the original file name stem
    sheet: str
    columns: tuple[Column, ...]   # without the label column
    rows: tuple[Row, ...]         # only rows with a label
    dimension: str | None         # the sheet's declared dimension ref, e.g. "A1:P53", if any
    last_row: int                 # last row number present in the sheet XML (including empty rows)
    label_title: str = ""         # header text of the label column


_LABEL = re.compile(r"^\s*(\d{2}|\d{4})\s*[/\-–—]\s*(\d{2}|\d{4})\s*$")
_YEAR = re.compile(r"^\s*(\d{4})\s*$")
_LONG = re.compile(r"^\s*(\d{4})\s*[/\-–—]")


def century_of(labels: Iterable[str]) -> int:
    """The century base (e.g. 2000) of the first label written with a four-digit start year, else 2000."""
    for label in labels:
        match = _LONG.match(label or "")
        if match:
            return int(match.group(1)) // 100 * 100
    return 2000


def period_key(label: str, century: int | None = None) -> tuple[int, int] | None:
    """(start_year, end_year) of a label: "2031/2032" -> (2031, 2032); "31/32" -> (2031, 2032) using the
    century that makes it a consecutive pair. `century` (e.g. 2000, from `century_of` over the labels of the same
    table) is used for two-digit years, else 2000. None when the text is not a label of two years, or when the
    two years are not consecutive. A plain calendar year ("2031") is the key (2031, 2031)."""
    plain = _YEAR.match(label or "")
    if plain is not None:
        return (int(plain.group(1)), int(plain.group(1)))
    match = _LABEL.match(label or "")
    if match is None:
        return None
    first, second = match.group(1), match.group(2)
    base = 2000 if century is None else century
    start = int(first) if len(first) == 4 else base + int(first)
    if len(second) == 4:
        end = int(second)
    else:
        end = start // 100 * 100 + int(second)
        if end <= start:
            end += 100
    if end != start + 1:
        return None
    return (start, end)
