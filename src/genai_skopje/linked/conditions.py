"""What a part of a question asks for, as conditions the program found (F03, 30.11.2026): the program builds them
from the part, its Context and the guide; the model never writes them."""

from dataclasses import dataclass, field
from datetime import date

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.dates import Window


@dataclass(frozen=True)
class LabelPick:
    """A codebook label matched whole in the text: the codes of `field` (in every table that has the field when
    `table` is "") whose label is `label`; `ref` is the codebook row, for the evidence."""
    table: str
    field: str
    codes: tuple[str, ...]
    label: str
    ref: RowRef | None = None


@dataclass(frozen=True)
class NumberRange:
    """A numeric condition on `column` ("" when the text names no column for it). None bounds are open."""
    column: str
    low: float | None = None
    high: float | None = None
    low_inclusive: bool = True
    high_inclusive: bool = False
    text: str = ""


@dataclass(frozen=True)
class Conditions:
    labels: tuple[LabelPick, ...] = ()
    flags: tuple[str, ...] = ()
    ranges: tuple[NumberRange, ...] = ()
    dates: tuple[date, ...] = ()
    windows: tuple[Window, ...] = ()
    weekdays: frozenset[int] = frozenset()
    # Groups of labels of one field the program could not decide between: a closed choice for the model.
    ambiguous: tuple[tuple[LabelPick, ...], ...] = ()
    # The table the part names for each flag in `flags` ("" when it names none or several): one column per flag.
    flag_tables: tuple[str, ...] = ()
    # Two years written in the PART as a span ("between 2023 and 2024"), first and last year inclusive; not numeric ranges.
    year_spans: tuple[tuple[int, int], ...] = ()
    # Labels the part (or a guide definition) EXCLUDES ("non-X", "not X", "excluding X", "except X", "other than X"):
    # every one is a != filter on its field, on ONE table like the picks. Not in `sources`.
    excludes: tuple[LabelPick, ...] = ()
    # The table the part names for each range in `ranges` ("" when it names none or several): one column per range.
    range_tables: tuple[str, ...] = ()
    # For a range whose column is "": the (table, column) candidates, best first, at most 3; () for a range with its column.
    # Parallel to `ranges`.
    range_choices: tuple[tuple[tuple[str, str], ...], ...] = ()
    # Record ids written in the text that exist in a key column: (table, column, value), at most 5; and a sub-record
    # number written as "<word> N" where the word is a word of a key column's name: the same triple.
    keys: tuple[tuple[str, str, str], ...] = ()
    # The (table, field, code) of an explicit "<column_name> N" value, so the codebook entries of that code can be shown.
    code_refs: tuple[tuple[str, str, str], ...] = ()
    # Where each condition came from ("part", "context", "guide"), in the order above, for the notes of the facts.
    sources: tuple[str, ...] = field(default_factory=tuple)

    def empty(self) -> bool:
        return not (self.labels or self.flags or self.ranges or self.dates or self.windows or self.weekdays
                    or self.year_spans or self.excludes or self.keys)
