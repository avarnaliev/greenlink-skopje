"""The shared contract of the linked-tables family (F03, 30.11.2026, experiment): how a table's columns, a codebook's
codes and the topics and units of its facts are written. The facts themselves are `genai_skopje.gtfs.facts.Fact`.

A table at answer time is a name (the file stem, lower case) and `Columns`: column name -> the column's values as
stripped text. Data row n (1-based, the header is row 0) is index n-1, and its `RowRef` is
`RowRef(file=<table name>, row=n, field=<column>)`; a workbook cell is `RowRef(file="<stem>:<sheet>", row=<the
sheet's row>, field="")`.
"""

import re
from collections.abc import Mapping, Sequence

# Column name (lower case, stripped) -> the column's values as stripped text, "" when empty; all columns of a
# table have the same length.
Columns = Mapping[str, Sequence[str]]
# Canonical code -> label, for one field.
CodeMap = Mapping[str, str]
# The canonical codes of one field whose label means "no data / unknown / out of range / not applicable".
MissingCodes = frozenset[str]

LINKED_TOPICS = ("codebook", "term", "link", "count", "share", "flag", "lookup", "date", "change", "age")
LINKED_UNITS = ("count", "share", "sum", "date", "time", "datetime", "years")

_INTEGER_TEXT = re.compile(r"[+-]?[0-9]+(?:\.0+)?", re.ASCII)


def canonical_code(raw: object) -> str:
    """The text form used to compare a code in a table with a code in a codebook.

    An integer-valued number ("01", "1", "1.0", "+1", 1.0, 1) becomes "1" and "-01" becomes "-1"; any other text or
    float keeps its stripped text (a float as its shortest repr); None is "". Same rule as the tool table's
    `_canonical_number` for numbers."""
    if raw is None:
        return ""
    if isinstance(raw, int) and not isinstance(raw, bool):
        return str(raw)
    if isinstance(raw, float):
        return str(int(raw)) if raw.is_integer() else repr(raw)
    text = str(raw).strip()
    if _INTEGER_TEXT.fullmatch(text):
        return str(int(text.split(".")[0]))
    return text


def column_of(columns: Columns, name: str) -> Sequence[str] | None:
    """The column called `name` (case and surrounding blanks ignored), or None when the table has none."""
    wanted = name.strip().lower()
    if not wanted:
        return None
    found = columns.get(wanted)
    if found is not None:
        return found
    for key, values in columns.items():
        if key.strip().lower() == wanted:
            return values
    return None
