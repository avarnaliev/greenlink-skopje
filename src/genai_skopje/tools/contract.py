"""The contract between the answering agent and the structured data tools (#678, 19.11.2026).

The model sees a catalogue of each source of its question (SourceCatalogue) and returns a plan (plan.py): lookups
that name a place by its labels, and operations over the results of earlier steps. Code runs the plan: a lookup gives
the exact stored value, the text the source shows and a locator; an operation gives a value at full precision with
every citation it used. An operand is always an earlier step, or a number the question itself gives
(QuestionNumber); never a number the model typed. A failure is a value, ToolError, with the closest labels, so the
model can revise its plan.

Every citation is a Cited: a locator of locators.py that format_locator can write, so the answer's evidence lines
come from the executed plan through evidence_line (evidence.py). A cell is cited as its Cell, a row as its SheetRow, a
note as its Note, a record as its Key, a whole column of a table as its Column; no new locator form (decision of
19.11.2026).

The operations keep the names of the dev recipes in dev/tools/recipes.py, the reference for their arithmetic: a tool
package lifts difference, percent_change, share, ratio_to_base, per_unit, pp_difference, largest (ties refused),
area (WGS84 to British National Grid), days_between (start, end; the recipe "date": calendar days without the start
day) and the key sets of "set" (only_in_first, in_both, count, blank, distinct, duplicates). The scale of per_unit
comes from the units of the catalogue, never from the model (decision of 19.11.2026).

The tool packages implement the protocols at the end of this module and register their executors by name
(check_executors); this module implements none of them.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from genai_skopje.dataset import Source
from genai_skopje.locators import Column, Locator, can_format
from genai_skopje.readers import Scalar
from genai_skopje.tools.config import ToolSettings

LOOKUP_KINDS = ("cell", "row", "column", "note", "record", "field")
# The lookups of a workbook and those of a table (CSV, GeoJSON, GeoPackage, SQLite).
WORKBOOK_LOOKUPS = ("cell", "row", "column", "note")
TABLE_LOOKUPS = ("record", "field")
# The field a record lookup names to get the geometry of its record.
GEOMETRY_FIELD = "geometry"
SOURCE_KINDS = ("workbook", "table", "text", "unreadable")
FIELD_KINDS = ("text", "number", "date", "bool", "mixed", "geometry")
VALUE_KINDS = ("number", "text", "date", "bool", "empty", "geometry")
GEOMETRY_KINDS = ("Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon")
RESULT_KINDS = ("number", "bool", "list")
# Which number of a workbook cell an operation uses: the stored one, or the one the program shows (see
# OperationExecutor).
VALUE_MODES = ("stored", "shown")
ANSWER_FORMATS = ("number", "yes_no", "text", "list")
TOOL_ERROR_KINDS = ("malformed", "over_steps", "duplicate_id", "unknown_operation", "missing_field",
                    "unexpected_field", "bad_reference", "not_in_question", "wrong_operands", "wrong_source_kind",
                    "unknown_source", "unknown_sheet", "ambiguous", "unknown_row", "unknown_column", "unknown_key",
                    "unknown_field", "unknown_note", "not_a_number", "unknown_unit", "divide_by_zero", "tie", "empty",
                    "over_limit", "unsupported_crs", "bad_date", "not_available", "wrong_format")
# The part of a plan an error is about.
ERROR_FIELDS = ("plan", "values", "steps", "id", "do", "source", "sheet", "block", "row", "column", "where", "note",
                "args", "unit", "answer", "format", "decimals")

# What a step gives: one value, several cells of a workbook, a whole column of a table, a geometry, the geometries of
# a column (review round 2, 19.11.2026), a yes or no, or a list of keys.
ONE = "one"
MANY = "many"
SERIES = "series"
GEOMETRY = "geometry"
GEOMETRIES = "geometries"
BOOL = "bool"
LIST = "list"
_CUT = "…"


@dataclass(frozen=True)
class Signature:
    """The operands of an operation: one operand of a shape in `alone`, or `least` to `most` operands (None: up to
    plan_max_steps) of a shape in `accepts`."""
    least: int
    most: int | None
    alone: frozenset[str]
    accepts: frozenset[str]
    result: str
    # The units the plan may ask for; the first is the default.
    units: tuple[str, ...] = ()


def _two(result: str = ONE) -> Signature:
    return Signature(2, 2, frozenset(), frozenset({ONE}), result)


def _over(*shapes: str, result: str = ONE) -> Signature:
    return Signature(1, 1, frozenset(shapes), frozenset(), result)


OPERATIONS: Mapping[str, Signature] = {
    # Scalar operations (A4): two values, in the order the name says: new and old, part and whole, value and base.
    "difference": _two(), "percent_change": _two(), "share": _two(), "ratio": _two(), "ratio_to_base": _two(),
    "pp_difference": _two(), "per_unit": _two(), "greater": _two(BOOL),
    "sum": Signature(1, None, frozenset({MANY, SERIES}), frozenset({ONE}), ONE),
    "mean": Signature(1, None, frozenset({MANY, SERIES}), frozenset({ONE}), ONE),
    "largest": Signature(1, None, frozenset({MANY}), frozenset({ONE}), ONE),
    "smallest": Signature(1, None, frozenset({MANY}), frozenset({ONE}), ONE),
    # Table operations (A5).
    # count also takes the list of a key set (review round 1, 19.11.2026).
    "count": _over(MANY, SERIES, LIST), "blank": _over(MANY, SERIES), "distinct": _over(MANY, SERIES),
    "duplicates": _over(SERIES, result=LIST),
    "only_in_first": Signature(2, 2, frozenset(), frozenset({SERIES}), LIST),
    "in_both": Signature(2, 2, frozenset(), frozenset({SERIES}), LIST),
    # Dates and geometry (A6). days_between and years_between take (start, end); an end before its start is the
    # executor's error bad_date, never a negative number (review round 1, 19.11.2026).
    "days_between": _two(), "years_between": _two(),
    # Of one geometry, or the total of a column of them (review round 1, 19.11.2026).
    "area": Signature(1, 1, frozenset({GEOMETRY, GEOMETRIES}), frozenset(), ONE, ("m2", "ha", "km2")),
    "length": Signature(1, 1, frozenset({GEOMETRY, GEOMETRIES}), frozenset(), ONE, ("m", "km")),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _texts(items: object) -> bool:
    return isinstance(items, tuple) and all(isinstance(item, str) for item in items)


def _tuples(item: object, *names: str) -> None:
    """Refuses a list where the contract keeps a tuple: a frozen type stays unchangeable (review round 1,
    19.11.2026)."""
    for name in names:
        _require(isinstance(getattr(item, name), tuple), f"{type(item).__name__}.{name} is a tuple.")


# The catalogue of a source: what the model sees of it.

@dataclass(frozen=True)
class ColumnLabel:
    column: str
    # The headings over the column, from the top header row down: ("2031", "Total") under a block of years.
    labels: tuple[str, ...]
    unit: str = ""

    def __post_init__(self) -> None:
        _tuples(self, "labels")


@dataclass(frozen=True)
class RowLabel:
    row: int
    text: str


@dataclass(frozen=True)
class SheetBlock:
    header_rows: tuple[int, ...]
    # Column A of the header row, such as the area a block of stacked tables is about.
    label: str
    columns: tuple[ColumnLabel, ...]
    rows: tuple[RowLabel, ...]
    unit: str = ""
    # Rows left out for the size of the catalogue.
    rows_cut: int = 0

    def __post_init__(self) -> None:
        _tuples(self, "header_rows", "columns", "rows")


@dataclass(frozen=True)
class SheetCatalogue:
    # As the readers cite it.
    name: str
    title: str
    rows: int
    blocks: tuple[SheetBlock, ...]
    # False when the sheet is too large to map.
    complete: bool = True
    # The markers its cells show instead of a number, such as "[z]", "[x]" or "[c]", in the order first seen.
    markers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _tuples(self, "blocks")
        _require(_texts(self.markers), "The markers of a sheet are a tuple of texts.")


@dataclass(frozen=True)
class NoteEntry:
    """A note of a workbook's notes sheet: its number in column A, the start of its text in column B (as
    sheets.note_text reads it)."""
    number: int
    text: str

    def __post_init__(self) -> None:
        _require(isinstance(self.number, int) and not isinstance(self.number, bool) and self.number >= 1,
                 "A note number is a whole number from 1.")
        _require(isinstance(self.text, str), "A note text is text.")


def note_entry(number: int, text: str, settings: ToolSettings) -> NoteEntry:
    """A note as the catalogue shows it: its white space collapsed, cut to catalogue_note_chars."""
    plain = " ".join(text.split())
    limit = settings.catalogue_note_chars
    return NoteEntry(number, plain if len(plain) <= limit else plain[:limit - 1] + _CUT)


@dataclass(frozen=True)
class FieldCatalogue:
    # As a Key or Column locator names it, such as "properties.reference".
    name: str
    kind: str
    non_empty: int
    distinct: int
    key_like: bool
    samples: tuple[str, ...]
    unit: str = ""

    def __post_init__(self) -> None:
        _require(self.kind in FIELD_KINDS, f"A field kind is one of {', '.join(FIELD_KINDS)}.")
        _tuples(self, "samples")


@dataclass(frozen=True)
class TableCatalogue:
    # The table of a GeoPackage or SQLite file; None for a CSV or GeoJSON file.
    table: str | None
    records: int
    fields: tuple[FieldCatalogue, ...]
    geometry: str | None
    crs: str | None

    def __post_init__(self) -> None:
        _tuples(self, "fields")


@dataclass(frozen=True)
class SourceCatalogue:
    # S1, S2, ... in the order of the question's Source_IDs, as packing names them.
    alias: str
    source_id: str
    file: str
    kind: str
    sheets: tuple[SheetCatalogue, ...] = ()
    tables: tuple[TableCatalogue, ...] = ()
    # The reader's error kind, or "source", of an unreadable source.
    problem: str | None = None
    # Sheets, tables or fields left out for the size of the catalogue.
    cut: int = 0
    # The sheet of a workbook that holds its numbered notes, and the notes (review round 1, 19.11.2026).
    notes_sheet: str | None = None
    notes: tuple[NoteEntry, ...] = ()

    def __post_init__(self) -> None:
        _tuples(self, "sheets", "tables", "notes")
        _require(self.kind in SOURCE_KINDS, f"A source kind is one of {', '.join(SOURCE_KINDS)}.")
        _require(bool(self.sheets) == (self.kind == "workbook"), "Only a workbook has sheets, and it has some.")
        _require(bool(self.tables) == (self.kind == "table"), "Only a table source has tables, and it has some.")
        _require((self.problem is not None) == (self.kind == "unreadable"), "Only an unreadable source has a problem.")
        _require(self.notes_sheet is None or self.notes_sheet in (sheet.name for sheet in self.sheets),
                 "The notes sheet is a sheet of the workbook.")
        _require(not self.notes or self.notes_sheet is not None, "Only a workbook with a notes sheet has notes.")
        numbers = [note.number for note in self.notes]
        _require(len(set(numbers)) == len(numbers), "Each note number comes once.")


# What a lookup gives.

@dataclass(frozen=True)
class Cited:
    """A place of a source that an evidence line can cite."""
    source_id: str
    locator: Locator
    # What the place shows, for a claim.
    text: str

    def __post_init__(self) -> None:
        _require(bool(self.source_id), "A citation names its source.")
        _require(can_format(self.locator), "A citation's locator cannot be written as an evidence line.")


# How deep GeoJSON nests the coordinates of each kind (RFC 7946): a position is one level.
_DEPTHS = {"Point": 1, "MultiPoint": 2, "LineString": 2, "MultiLineString": 3, "Polygon": 3, "MultiPolygon": 4}


def _depth(part: object) -> int | None:
    """The depth of non-empty nested tuples whose innermost ones hold numbers only, or None when they are not."""
    if not isinstance(part, tuple) or not part:
        return None
    if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in part):
        return 1
    depths = {_depth(item) for item in part}
    return None if len(depths) != 1 or None in depths else depths.pop() + 1


@dataclass(frozen=True)
class Geometry:
    kind: str
    # As GeoJSON nests them, in tuples.
    coordinates: tuple
    # Such as "EPSG:4326" for GeoJSON (RFC 7946) or "EPSG:27700" for British National Grid.
    crs: str

    def __post_init__(self) -> None:
        _require(self.kind in GEOMETRY_KINDS, f"A geometry kind is one of {', '.join(GEOMETRY_KINDS)}.")
        _tuples(self, "coordinates")
        _require(_depth(self.coordinates) == _DEPTHS[self.kind],
                 "Geometry coordinates are non-empty nested tuples of numbers, as deep as the kind says.")
        _require(bool(self.crs), "A geometry names its CRS.")


@dataclass(frozen=True)
class Subject:
    """What a value is about: its source (Source_ID), sheet, block (SheetBlock.label, such as an area of stacked
    tables) and row label; for a record, its source and key as the row ("reference=T1"). A field "" is unknown, or not
    shared by the operands of a result (review round 2, 19.11.2026)."""
    source: str
    sheet: str = ""
    block: str = ""
    row: str = ""

    def __post_init__(self) -> None:
        _require(all(isinstance(part, str) for part in (self.source, self.sheet, self.block, self.row)),
                 "The fields of a subject are text.")


@dataclass(frozen=True)
class Value:
    kind: str
    # The value as stored: a number at full precision, text, a boolean, or None.
    stored: Scalar
    # What the source shows: "4,763" for a stored 4762.815394.
    shown: str
    unit: str
    # What it is about: source, sheet, block and row, or source and key.
    subject: Subject
    cited: Cited
    geometry: Geometry | None = None
    # The column label of a workbook cell, such as its year (review round 1, 19.11.2026).
    heading: str = ""

    def __post_init__(self) -> None:
        _require(self.kind in VALUE_KINDS, f"A value kind is one of {', '.join(VALUE_KINDS)}.")
        _require(isinstance(self.subject, Subject), "A value has a subject.")
        _require(isinstance(self.cited, Cited), "A value cites a Cited place.")
        _require(self.kind != "number" or isinstance(self.stored, float), "A number value stores a float.")
        _require(self.kind != "empty" or self.stored is None, "An empty value stores nothing.")
        _require((self.kind == GEOMETRY) == (self.geometry is not None), "Only a geometry value has a geometry.")


@dataclass(frozen=True)
class Series:
    """A whole column of a table, cited once by its Column locator; the column GEOMETRY_FIELD holds geometries."""
    label: str
    values: tuple[Scalar | Geometry, ...]
    cited: Cited

    def __post_init__(self) -> None:
        _tuples(self, "values")
        _require(all(isinstance(value, (str, int, float, Geometry)) or value is None for value in self.values),
                 "A series holds values or geometries.")
        _require(isinstance(self.cited, Cited), "A series cites a Cited place.")
        _require(isinstance(self.cited.locator, Column), "A series is cited by its Column locator.")


@dataclass(frozen=True)
class LookupResult:
    step: str
    # One for a cell, note or record; several for a row or column of a sheet.
    values: tuple[Value, ...] = ()
    series: Series | None = None

    def __post_init__(self) -> None:
        _tuples(self, "values")
        _require(bool(self.values) != (self.series is not None), "A lookup result holds either values or a series.")


@dataclass(frozen=True)
class QuestionNumber:
    """A number the question or its Context gives, which a plan may use as an operand ("q:4,000")."""
    number: float
    text: str

    def __post_init__(self) -> None:
        _require(math.isfinite(self.number), "A question number is finite.")


# The steps of a plan, as parse_plan (plan.py) reads them: the source is its alias, a sheet its cited name.

@dataclass(frozen=True)
class CellLookup:
    id: str
    source: str
    sheet: str
    row: str
    column: str
    # The label of a block of stacked tables, such as an area; "" for any.
    block: str = ""


@dataclass(frozen=True)
class RowLookup:
    id: str
    source: str
    sheet: str
    row: str
    block: str = ""


@dataclass(frozen=True)
class ColumnLookup:
    id: str
    source: str
    sheet: str
    column: str
    block: str = ""


@dataclass(frozen=True)
class NoteLookup:
    id: str
    source: str
    sheet: str
    note: int


@dataclass(frozen=True)
class RecordLookup:
    """One field of the one record whose `where` field has that value; GEOMETRY_FIELD for its geometry."""
    id: str
    source: str
    where: tuple[str, str]
    field: str

    def __post_init__(self) -> None:
        _tuples(self, "where")


@dataclass(frozen=True)
class FieldLookup:
    """A whole column of a table, or of the records whose `where` field has that value; GEOMETRY_FIELD for their
    geometries."""
    id: str
    source: str
    field: str
    where: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        _require(self.where is None or isinstance(self.where, tuple), "FieldLookup.where is a tuple.")


LookupStep = CellLookup | RowLookup | ColumnLookup | NoteLookup | RecordLookup | FieldLookup


@dataclass(frozen=True)
class OperationStep:
    id: str
    name: str
    # The ids of earlier steps, and numbers the question gives.
    args: tuple[str | QuestionNumber, ...]
    # Of an area or a length only: the first of its signature's units by default.
    unit: str | None = None

    def __post_init__(self) -> None:
        _tuples(self, "args")
        _require(self.name in OPERATIONS, "An operation step names a known operation.")
        units = OPERATIONS[self.name].units
        _require(self.unit in units if units else self.unit is None, "A unit is one its operation takes.")


Step = LookupStep | OperationStep


@dataclass(frozen=True)
class AnswerSpec:
    format: str
    # The steps whose results the answer gives.
    steps: tuple[str, ...]
    # Of a number answer only; None: as the question's Context says.
    decimals: int | None = None

    def __post_init__(self) -> None:
        _tuples(self, "steps")
        _require(self.format in ANSWER_FORMATS, f"An answer format is one of {', '.join(ANSWER_FORMATS)}.")
        _require(self.decimals is None or (isinstance(self.decimals, int) and not isinstance(self.decimals, bool)
                                           and self.decimals >= 0), "Decimals are a whole number, 0 or more.")


@dataclass(frozen=True)
class Plan:
    """A plan that parse_plan accepted: unique ids, operands only of earlier steps, so its steps run in order."""
    values: str
    steps: tuple[Step, ...]
    answer: AnswerSpec

    def __post_init__(self) -> None:
        _tuples(self, "steps")
        _require(self.values in VALUE_MODES, f"A value mode is one of {', '.join(VALUE_MODES)}.")

    def step(self, step_id: str) -> Step:
        found = next((step for step in self.steps if step.id == step_id), None)
        if found is None:
            raise KeyError(step_id)
        return found


# The operations whose result names a winner.
_WINNERS = ("largest", "smallest")
# What the value of a result of each kind is; bool is no number.
_KIND_CHECKS = {"number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
                BOOL: lambda value: isinstance(value, bool), LIST: _texts}
# The kind of result each shape an operation gives is.
_RESULT_KIND = {ONE: "number", BOOL: "bool", LIST: "list"}


@dataclass(frozen=True)
class OperationResult:
    step: str
    name: str
    # At full precision: the answer rounds, never an operation.
    value: float | int | bool | str | tuple[str, ...]
    kind: str
    # Carried from the operands: "ML", "%", "percentage points", "days", "ha".
    unit: str
    cites: tuple[Cited, ...]
    # What its operands share (shared_subject), else None.
    subject: Subject | None = None
    # Of largest and smallest only, and always: the winning operand itself, a Value of a row or column or an earlier
    # result, with its own subject, heading, citation and unit; the answer (B5) names the winner by it. Tie only when
    # the extreme value is equal across two or more candidates, never because of a shared subject or heading (owner
    # decision, 20.11.2026).
    winner: "Value | OperationResult | None" = None

    def __post_init__(self) -> None:
        _require(self.name in OPERATIONS, "An operation result names a known operation.")
        _require((self.name in _WINNERS) == (self.winner is not None),
                 "Largest and smallest carry their winner; no other operation has one.")
        _require(self.winner is None or isinstance(self.winner, (Value, OperationResult)),
                 "A winner is a Value or an OperationResult.")
        _require(self.kind in RESULT_KINDS, f"A result kind is one of {', '.join(RESULT_KINDS)}.")
        expected = _RESULT_KIND[OPERATIONS[self.name].result]
        _require(self.kind == expected, f"{self.name} gives a {expected} result.")
        _require(_KIND_CHECKS[self.kind](self.value), f"A {self.kind} result holds a {self.kind}.")
        _require(self.subject is None or isinstance(self.subject, Subject), "A result subject is a Subject or None.")
        _tuples(self, "cites")
        _require(all(isinstance(cited, Cited) for cited in self.cites), "An operation cites Cited places only.")


Operand = LookupResult | OperationResult | QuestionNumber
Operands = tuple[Operand, ...]


def shared_subject(operands: Sequence[Operand]) -> Subject | None:
    """What every operand is about: of each value of a lookup, or of an operation's result; a number of the question
    is passed over. Each field all of them share stays, each that differs is "". None when one has no subject (a
    series, a result without one), or when no field is shared."""
    subjects: list[Subject | None] = []
    for operand in operands:
        if isinstance(operand, OperationResult):
            subjects.append(operand.subject)
        elif isinstance(operand, LookupResult):
            subjects += [value.subject for value in operand.values] if operand.series is None else [None]
    if not subjects or None in subjects:
        return None
    parts = [values[0] if len(set(values)) == 1 else ""
             for values in zip(*((subject.source, subject.sheet, subject.block, subject.row) for subject in subjects))]
    return Subject(*parts) if any(parts) else None


@dataclass(frozen=True)
class ToolError:
    """Why a plan or a step failed. The model reads error_text; the run log only log_code, never `wanted` or
    `closest`, which hold text of the model and of the source."""
    kind: str
    # The step's position in the plan, from 1; 0 for the plan as a whole.
    position: int
    field: str
    # What the plan asked for, as the model wrote it.
    wanted: str = ""
    closest: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(self.kind in TOOL_ERROR_KINDS, "A tool error kind is one of TOOL_ERROR_KINDS.")
        _require(isinstance(self.position, int) and not isinstance(self.position, bool) and self.position >= 0,
                 "A tool error position is a whole number, 0 or more.")
        _require(isinstance(self.wanted, str), "What a tool error wanted is text.")
        _require(self.field in ERROR_FIELDS, "A tool error field is one of ERROR_FIELDS.")
        _require(_texts(self.closest), "The closest labels are a tuple of texts.")

    @property
    def log_code(self) -> str:
        return f"{self.kind}_at_{self.position}"


def _quoted(text: str, limit: int) -> str:
    return "'" + (text if len(text) <= limit else text[:limit - 1] + _CUT) + "'"


def error_text(error: ToolError, settings: ToolSettings) -> str:
    """The error as the model reads it: "step 2, row: unknown_row 'Totl'; closest: 'Total', 'Totals'". The model's
    own text and each label are cut to error_wanted_chars (#680, 20.11.2026)."""
    limit = settings.error_wanted_chars
    where = f"step {error.position}" if error.position else "plan"
    text = f"{where}, {error.field}: {error.kind}" + (f" {_quoted(error.wanted, limit)}" if error.wanted else "")
    return text + ("; closest: " + ", ".join(_quoted(label, limit) for label in error.closest)
                   if error.closest else "")


# What the tool packages implement (A1 to A6); the agent (B3) calls them through these protocols.

class CatalogueProvider(Protocol):
    def __call__(self, source: Source, alias: str) -> SourceCatalogue: ...


class LookupExecutor(Protocol):
    """One kind of lookup; `values` is the plan's value mode (VALUE_MODES)."""

    def __call__(self, step: LookupStep, catalogue: SourceCatalogue, values: str) -> LookupResult | ToolError: ...


class OperationExecutor(Protocol):
    """One operation, over the results of its operands in the plan's order. `values` is the plan's value mode: the
    number of a workbook cell is its stored float at full precision ("stored"), or the text the cell shows, parsed as
    written ("shown": "2,198" is 2198.0, "12.5%" is 12.5 percent), as the Context of a question asks. The dev recipes
    call the second mode "displayed"; the contract keeps "shown", the name Value.shown uses (review round 2,
    19.11.2026). A number of the question (QuestionNumber) and a table's values are the same in both modes."""

    def __call__(self, step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError: ...


def check_executors(executors: Mapping[str, object]) -> None:
    """Refuses an executor registered under a name that is no lookup kind or operation of this contract."""
    unknown = sorted(set(executors) - set(LOOKUP_KINDS) - set(OPERATIONS))
    _require(not unknown, f"Executors for names outside the contract: {', '.join(unknown)}.")
