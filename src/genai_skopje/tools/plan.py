"""The plan the model returns (#678, 19.11.2026): one JSON object under the grammar of plan_schema, which goes to the
model server as `format`.

    {"values": "stored",
     "steps": [{"id": "a", "do": "cell", "source": "S1", "sheet": "Results", "row": "Total", "column": "2032"},
               {"id": "b", "do": "cell", "source": "S1", "sheet": "Results", "row": "Total", "column": "2031"},
               {"id": "c", "do": "percent_change", "args": ["a", "b"]}],
     "answer": {"format": "number", "steps": ["c"], "decimals": 2}}

A step is one flat object, whatever its kind, so the grammar stays small for a small model; which fields each kind
needs is checked in code. "where" is "field=value", as a Key locator writes it.

parse_plan reads what the model wrote into a Plan, or gives every error it finds, in the order of the plan, so one
revision can fix them all: a missing or malformed part, a duplicate id, an unknown kind, a field a kind needs or does
not take, an operand that is no earlier step (a number typed by the model never is one), a number of the question
("q:4,000") that the question or its Context does not write, operands of the wrong number or shape for the
operation, and an answer whose steps do not give its format. A step that failed is not checked again as an operand
or an answer step. Texts are read without the spaces at their ends; keys the schema does not name are
ignored. A lookup names a source by its alias, else its file, of the kind it reads (a workbook or a table), and a
sheet of that workbook, compared by label_key; whether a row, column, block, field or key exists is for the lookup,
which matches labels tolerantly.
"""

import bisect
import re
import unicodedata
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from genai_skopje.tools.config import ToolSettings
from genai_skopje.tools.contract import (ANSWER_FORMATS, BOOL, GEOMETRIES, GEOMETRY, GEOMETRY_FIELD, LIST,
                                         LOOKUP_KINDS, MANY, ONE, OPERATIONS, SERIES, VALUE_MODES, WORKBOOK_LOOKUPS,
                                         AnswerSpec, CellLookup, ColumnLookup, FieldLookup, LookupStep, NoteLookup,
                                         OperationStep, Plan, QuestionNumber, RecordLookup, RowLookup, Signature,
                                         SourceCatalogue, ToolError)

# The fields of a step, in the order the model writes them.
STEP_FIELDS = ("id", "do", "source", "sheet", "block", "row", "column", "where", "note", "args", "unit")
_TEXT = {"type": "string"}
# The fields a lookup kind needs, and those it may have besides.
_LOOKUP_FIELDS = {"cell": (("source", "sheet", "row", "column"), ("block",)),
                  "row": (("source", "sheet", "row"), ("block",)),
                  "column": (("source", "sheet", "column"), ("block",)),
                  "note": (("source", "sheet", "note"), ()),
                  "record": (("source", "where", "column"), ()),
                  "field": (("source", "column"), ("where",))}
# The shapes of the steps an answer of each format may give.
_FORMAT_SHAPES = {"number": {ONE}, "yes_no": {BOOL}, "text": {ONE, MANY, LIST}, "list": {LIST, MANY, SERIES}}
_KINDS = LOOKUP_KINDS + tuple(OPERATIONS)
# An id never starts so: it is how a plan names a number of the question.
QUESTION_PREFIX = "q:"
# A number as a question writes it: thousands with commas, with a no-break space (U+00A0 or U+202F) or with none, a
# point before the decimals; a plain space never joins two numbers ("Top 5 100-metre segments", review round 2,
# 19.11.2026). It is taken whole or not at all (review round 1, 19.11.2026): never after a letter, digit, point or
# comma ("A1", "km2", "1.2.3"), nor when a digit, or a point or comma and a digit, follows ("19.11.2026", "1,5",
# "1,2345"). A minus counts only where no letter, digit or point comes before it ("2024-2025" is 2024 and 2025).
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?:[\u00a0\u202f]\d{3})+|\d+)(?:\.\d+)?"
_SEPARATORS = str.maketrans("", "", ",\u00a0\u202f")
_MINUS = "[-−]"
_QUESTION_NUMBER = re.compile(
    rf"(?:(?<![\w.,])(?P<sign>{_MINUS}))?(?<![\w.,])(?P<number>{_NUMBER})(?![.,]?\d)")
_OPERAND = re.compile(rf"(?P<sign>{_MINUS})?(?P<number>{_NUMBER})")
# A part that failed, as opposed to an absent optional one.
_FAILED = object()


def _units() -> list[str]:
    return list(dict.fromkeys(unit for signature in OPERATIONS.values() for unit in signature.units))


def plan_schema(settings: ToolSettings) -> dict:
    texts = {name: _TEXT for name in ("source", "sheet", "block", "row", "column", "where")}
    step = {"type": "object", "additionalProperties": False, "required": ["id", "do"],
            "properties": {"id": {"type": "string", "maxLength": settings.plan_max_id_chars},
                           "do": {"enum": list(LOOKUP_KINDS) + list(OPERATIONS)}} | texts | {
                "note": {"type": "integer", "minimum": 1},
                "args": {"type": "array", "maxItems": settings.plan_max_steps, "items": _TEXT},
                "unit": {"enum": _units()}}}
    answer = {"type": "object", "additionalProperties": False, "required": ["format", "steps"],
              "properties": {"format": {"enum": list(ANSWER_FORMATS)},
                             "steps": {"type": "array", "minItems": 1, "maxItems": settings.plan_max_answer_steps,
                                       "items": _TEXT},
                             "decimals": {"type": "integer", "minimum": 0, "maximum": settings.plan_max_decimals}}}
    return {"type": "object", "additionalProperties": False, "required": ["values", "steps", "answer"],
            "properties": {"values": {"enum": list(VALUE_MODES)},
                           "steps": {"type": "array", "minItems": 1, "maxItems": settings.plan_max_steps,
                                     "items": step},
                           "answer": answer}}


def label_key(text: str) -> str:
    """A label as it is compared: without diacritics, its case folded, "|" and runs of white space one space."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    return " ".join(plain.casefold().replace("|", " ").split())


def closest_labels(wanted: str, candidates: Sequence[str], n: int) -> tuple[str, ...]:
    """At most n distinct candidates, the closest to `wanted` by their keys first; equally close ones in their
    order. Standard library difflib; no cutoff, so an error always shows the model what there is. As in
    difflib.get_close_matches, the cheap upper bounds come first: a candidate that cannot beat the n-th best so far
    is never compared in full (review round 1, 19.11.2026)."""
    if n <= 0:
        return ()
    matcher = SequenceMatcher()
    # difflib caches what it knows of the second sequence: the wanted label, compared with every candidate.
    matcher.set_seq2(label_key(wanted))
    best: list[tuple[float, int, str]] = []
    for index, candidate in enumerate(dict.fromkeys(candidates)):
        matcher.set_seq1(label_key(candidate))
        worst = -best[-1][0] if len(best) == n else -1.0
        # A candidate that can at most tie the n-th best loses to it: the earlier one stays.
        if matcher.real_quick_ratio() <= worst or matcher.quick_ratio() <= worst:
            continue
        ratio = matcher.ratio()
        if ratio > worst:
            bisect.insort(best, (-ratio, index, candidate))
            del best[n:]
    return tuple(candidate for _, _, candidate in best)


def parse_plan(data: object, catalogues: Mapping[str, SourceCatalogue], question: str,
               settings: ToolSettings) -> Plan | tuple[ToolError, ...]:
    """The plan in `data` (the model's JSON), or every error found in it. `catalogues` are the question's sources by
    alias; `question` is its text with its Context."""
    if not isinstance(data, dict):
        return (ToolError("malformed", 0, "plan"),)
    reading = _Reading(catalogues, question, settings)
    values = reading.choice(data, "values", VALUE_MODES)
    items = reading.items(data)
    if items is None:
        return tuple(reading.errors)
    steps = [step for position, item in enumerate(items, start=1) if (step := reading.step(position, item))]
    answer = reading.answer(data)
    if reading.errors:
        return tuple(reading.errors)
    return Plan(values, tuple(steps), answer)


def _plain(match: re.Match) -> str:
    """A number without its thousands separators, its decimals as written: "-4000", "4.000", "12.50"."""
    return ("-" if match["sign"] else "") + match["number"].translate(_SEPARATORS)


def question_numbers(question: str) -> dict[str, str]:
    """The numbers a question writes, by their plain form, each as first written: {"4000": "4,000"}."""
    numbers: dict[str, str] = {}
    for match in _QUESTION_NUMBER.finditer(question):
        numbers.setdefault(_plain(match), match[0])
    return numbers


def _wanted(value: object) -> str:
    return value if isinstance(value, str) else str(value)


class _Reading:
    """One plan being read: the errors so far, and the shape of each step read so far by its id (None for one that
    failed)."""

    def __init__(self, catalogues: Mapping[str, SourceCatalogue], question: str, settings: ToolSettings) -> None:
        self.catalogues, self.question, self.settings = catalogues, question, settings
        self.errors: list[ToolError] = []
        self.known: dict[str, str | None] = {}
        self.numbers = question_numbers(question)

    def fail(self, kind: str, position: int, field: str, wanted: object = "", among: Sequence[str] = ()) -> None:
        closest = closest_labels(_wanted(wanted), among, self.settings.error_max_closest)
        self.errors.append(ToolError(kind, position, field, _wanted(wanted), closest))

    def choice(self, data: dict, key: str, allowed: Sequence[str]) -> str | None:
        if key not in data:
            self.fail("missing_field", 0, key)
            return None
        value = data[key]
        if not isinstance(value, str) or value.strip() not in allowed:
            self.fail("malformed", 0, key, value, allowed)
            return None
        return value.strip()

    def items(self, data: dict) -> list | None:
        if "steps" not in data:
            self.fail("missing_field", 0, "steps")
            return None
        items = data["steps"]
        if not isinstance(items, list) or not items:
            self.fail("malformed", 0, "steps")
            return None
        if len(items) > self.settings.plan_max_steps:
            self.fail("over_steps", 0, "steps", len(items))
            return None
        return items

    def step(self, position: int, item: object) -> LookupStep | OperationStep | None:
        if not isinstance(item, dict):
            self.fail("malformed", position, "steps")
            return None
        step_id = self.step_id(position, item)
        kind = self.kind(position, item)
        before = len(self.errors)
        step, shape = None, None
        if kind in LOOKUP_KINDS:
            step, shape = self.lookup(position, item, step_id or "", kind)
        elif kind is not None:
            step, shape = self.operation(position, item, step_id or "", OPERATIONS[kind], kind)
        good = step_id is not None and step is not None and len(self.errors) == before
        if step_id is not None:
            self.known[step_id] = shape if good else None
        return step if good else None

    def step_id(self, position: int, item: dict) -> str | None:
        if "id" not in item:
            self.fail("missing_field", position, "id")
            return None
        raw = item["id"]
        text = raw.strip() if isinstance(raw, str) else ""
        if (not text or len(text) > self.settings.plan_max_id_chars
                or text.casefold().startswith(QUESTION_PREFIX)):
            self.fail("malformed", position, "id", raw)
            return None
        if text in self.known:
            self.fail("duplicate_id", position, "id", text)
            return None
        return text

    def kind(self, position: int, item: dict) -> str | None:
        if "do" not in item:
            self.fail("missing_field", position, "do")
            return None
        kind = item["do"]
        if not isinstance(kind, str) or kind.strip() not in _KINDS:
            self.fail("unknown_operation", position, "do", kind, _KINDS)
            return None
        return kind.strip()

    def fields(self, position: int, item: dict, needed: Sequence[str], optional: Sequence[str]) -> dict | None:
        """The values of the fields a kind needs and may have, in the schema's order; None after any error."""
        found, good = {}, True
        for name in STEP_FIELDS[2:]:
            if name not in item:
                if name in needed:
                    self.fail("missing_field", position, name)
                    good = False
                continue
            if name not in needed and name not in optional:
                self.fail("unexpected_field", position, name)
                good = False
                continue
            value = self.value(position, name, item[name])
            good = good and value is not _FAILED
            found[name] = value
        return found if good else None

    def value(self, position: int, name: str, raw: object) -> object:
        """A field's value, read; _FAILED after its error. A unit is checked against its operation."""
        if name == "unit":
            return raw
        if name == "note":
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
                return raw
        elif name == "args":
            if isinstance(raw, list) and all(isinstance(arg, str) for arg in raw):
                return [arg.strip() for arg in raw]
        elif isinstance(raw, str) and 0 < len(raw.strip()) <= self.settings.plan_max_text_chars:
            text = raw.strip()
            if name != "where":
                return text
            field, equals, value = (part.strip() for part in text.partition("="))
            if field and equals and value:
                return field, value
        self.fail("malformed", position, name, raw)
        return _FAILED

    def lookup(self, position: int, item: dict, step_id: str, kind: str) -> tuple[LookupStep | None, str | None]:
        found = self.fields(position, item, *_LOOKUP_FIELDS[kind])
        catalogue = self.source(position, found["source"], kind) if found is not None else None
        if catalogue is None:
            return None, None
        source, sheet, block = catalogue.alias, found.get("sheet"), found.get("block", "")
        if sheet is not None:
            sheet = self.sheet(position, sheet, catalogue)
            if sheet is None:
                return None, None
        match kind:
            case "cell":
                return CellLookup(step_id, source, sheet, found["row"], found["column"], block), ONE
            case "row":
                return RowLookup(step_id, source, sheet, found["row"], block), MANY
            case "column":
                return ColumnLookup(step_id, source, sheet, found["column"], block), MANY
            case "note":
                return NoteLookup(step_id, source, sheet, found["note"]), ONE
        geometry = label_key(found.get("column", "")) == GEOMETRY_FIELD
        field = GEOMETRY_FIELD if geometry else found.get("column")
        if kind == "record":
            return RecordLookup(step_id, source, found["where"], field), GEOMETRY if geometry else ONE
        return FieldLookup(step_id, source, field, found.get("where")), GEOMETRIES if geometry else SERIES

    def source(self, position: int, wanted: str, kind: str) -> SourceCatalogue | None:
        """The catalogue a lookup names by its alias, else by its file, of the kind the lookup reads."""
        catalogues = list(self.catalogues.values())
        key = label_key(wanted)
        found = ([catalogue for catalogue in catalogues if label_key(catalogue.alias) == key]
                 or [catalogue for catalogue in catalogues if label_key(catalogue.file) == key])
        if not found:
            self.fail("unknown_source", position, "source", wanted,
                      [catalogue.alias for catalogue in catalogues] + [catalogue.file for catalogue in catalogues])
            return None
        if len(found) > 1:
            self.fail("ambiguous", position, "source", wanted, [catalogue.alias for catalogue in found])
            return None
        needed = "workbook" if kind in WORKBOOK_LOOKUPS else "table"
        if found[0].kind != needed:
            self.fail("wrong_source_kind", position, "source", wanted,
                      [catalogue.alias for catalogue in catalogues if catalogue.kind == needed])
            return None
        return found[0]

    def sheet(self, position: int, wanted: str, catalogue: SourceCatalogue) -> str | None:
        """The name of the one sheet of the workbook whose name is `wanted` as compared."""
        names = [sheet.name for sheet in catalogue.sheets]
        found = [name for name in names if label_key(name) == label_key(wanted)]
        if len(found) != 1:
            self.fail("ambiguous" if found else "unknown_sheet", position, "sheet", wanted, found or names)
            return None
        return found[0]

    def operation(self, position: int, item: dict, step_id: str, signature: Signature,
                  name: str) -> tuple[OperationStep | None, str | None]:
        found = self.fields(position, item, ("args",), ("unit",) if signature.units else ())
        if found is None:
            return None, None
        args = self.operands(position, found["args"], signature)
        unit = None
        if signature.units:
            unit = found.get("unit", signature.units[0])
            unit = unit.strip() if isinstance(unit, str) else unit
            if unit not in signature.units:
                self.fail("unknown_unit", position, "unit", unit, signature.units)
                return None, None
        if args is None:
            return None, None
        return OperationStep(step_id, name, args, unit), signature.result

    def operands(self, position: int, args: list[str],
                 signature: Signature) -> tuple[str | QuestionNumber, ...] | None:
        shapes: list[str | None] = []
        operands: list[str | QuestionNumber] = []
        for arg in args:
            if arg.casefold().startswith(QUESTION_PREFIX):
                number = self.question_number(position, arg)
                if number is None:
                    return None
                operands.append(number)
                shapes.append(ONE)
                continue
            if arg not in self.known:
                self.fail("bad_reference", position, "args", arg, list(self.known))
                return None
            operands.append(arg)
            shapes.append(self.known[arg])
        most = signature.most or self.settings.plan_max_steps
        allowed = signature.alone if len(args) == 1 else signature.accepts
        if not signature.least <= len(args) <= most or any(shape not in allowed for shape in shapes if shape):
            self.fail("wrong_operands", position, "args")
            return None
        return tuple(operands)

    def question_number(self, position: int, arg: str) -> QuestionNumber | None:
        """The number "q:<number>" names, when the question writes it: 4,000, 4\u00a0000 and 4000 are the same number;
        4.000 and 4, or 12.50 and 12.5, are not."""
        match = _OPERAND.fullmatch(arg[len(QUESTION_PREFIX):].strip())
        text = self.numbers.get(_plain(match)) if match else None
        if text is None:
            self.fail("not_in_question", position, "args", arg, list(self.numbers.values()))
            return None
        return QuestionNumber(float(_plain(match)), text)

    def answer(self, data: dict) -> AnswerSpec | None:
        if "answer" not in data:
            self.fail("missing_field", 0, "answer")
            return None
        raw = data["answer"]
        if not isinstance(raw, dict):
            self.fail("malformed", 0, "answer")
            return None
        answer_format = self.choice(raw, "format", ANSWER_FORMATS)
        steps = self.answer_steps(raw)
        decimals = self.decimals(raw, answer_format)
        if answer_format is None or steps is None or decimals is _FAILED:
            return None
        if any(shape not in _FORMAT_SHAPES[answer_format] for shape in map(self.known.get, steps) if shape):
            self.fail("wrong_format", 0, "format", answer_format)
            return None
        return AnswerSpec(answer_format, steps, decimals)

    def answer_steps(self, raw: dict) -> tuple[str, ...] | None:
        if "steps" not in raw:
            self.fail("missing_field", 0, "answer")
            return None
        steps = raw["steps"]
        if (not isinstance(steps, list) or not 1 <= len(steps) <= self.settings.plan_max_answer_steps
                or not all(isinstance(step, str) for step in steps)):
            self.fail("malformed", 0, "answer")
            return None
        steps = [step.strip() for step in steps]
        duplicate = next((step for number, step in enumerate(steps) if step in steps[:number]), None)
        if duplicate is not None:
            self.fail("malformed", 0, "answer", duplicate)
            return None
        unknown = [step for step in steps if step not in self.known]
        if unknown:
            self.fail("bad_reference", 0, "answer", unknown[0], list(self.known))
            return None
        return tuple(steps)

    def decimals(self, raw: dict, answer_format: str | None) -> object:
        if "decimals" not in raw:
            return None
        decimals = raw["decimals"]
        if (isinstance(decimals, bool) or not isinstance(decimals, int)
                or not 0 <= decimals <= self.settings.plan_max_decimals):
            self.fail("malformed", 0, "decimals", decimals)
            return _FAILED
        if answer_format is not None and answer_format != "number":
            self.fail("wrong_format", 0, "decimals", answer_format)
            return _FAILED
        return decimals
