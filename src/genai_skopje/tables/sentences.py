"""The facts of the tables family as plain sentences (F02, experiment, 30.11.2026): `sentence_of(fact)` turns the name,
value, unit and note of a fact into one English sentence in the shape of an answer, with the unit written and the
singular or plural right. A few patterns by the shape of the name; anything else gets the generic sentence
`The <name> is <value> <unit> (<note>).`. Pure; the fact functions stay as they are and the provider applies this at
its boundary. General for any CSV tables."""

import re
from collections.abc import Callable
from dataclasses import replace

from genai_skopje.tables.base import Fact

MAX_SENTENCE_CHARS = 240
_ID = re.compile(r"\[(\w+)\] (.*)", re.DOTALL)
_COUNTED = re.compile(r"(.*) \((\d+) (rows|dates|cells|days)\)", re.DOTALL)
_ZERO_NOTE = re.compile(r"counting the (\d+) missing (cells|days) as zero")
_DIFF = re.compile(r"(\d{4}-\d\d-\d\d): (\S+) vs (\S+) \(diff (-?[\d.eE+-]+)\)")
_IN_TABLE = re.compile(r"(.*?) in table (\S+)(.*)", re.DOTALL)
_GROUP_PART = re.compile(r" for [^=]+=.*", re.DOTALL)
_ROWS_OF = re.compile(r"rows of table (\S+)(?: where (.*))?", re.DOTALL)
_WHERE_DATE = re.compile(r" where \w+ is (\d{4}-\d\d-\d\d)")


def _text(value: object) -> str:
    if value is None:
        return "not given"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _count(value: object, singular: str, plural: str | None = None) -> str:
    """`1 date`, `2 dates`; a value that is not a number is shown as it is with the plural."""
    return f"{_text(value)} {singular if value == 1 else plural or singular + 's'}"


def _has(value: object, one: str = "has", many: str = "have") -> str:
    return one if value == 1 else many


def _note(fact: Fact, template: str = " ({})") -> str:
    return template.format(fact.note) if fact.note else ""


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def _fit(text: str) -> str:
    """At most MAX_SENTENCE_CHARS: a long list is cut at its last separator, never the number before it."""
    text = " ".join(text.split())
    if len(text) <= MAX_SENTENCE_CHARS:
        return text
    room = MAX_SENTENCE_CHARS - 4
    cut = max(text.rfind("; ", 0, room), text.rfind(", ", 0, room))
    if cut < room // 2:
        cut = room
    return text[:cut].rstrip(" ,;:(") + " ..."


def _generic(fact: Fact) -> str:
    name = fact.name if fact.name.startswith("the ") else f"the {fact.name}"
    if fact.value is None:
        return f"{_upper(name)} has no value{_note(fact)}."
    unit = fact.unit[:-1] if fact.value == 1 and fact.unit.endswith("s") else fact.unit
    unit = f" {unit}" if unit else ""
    return f"{_upper(name)} is {_text(fact.value)}{unit}{_note(fact)}."


# ------------------------------------------------------------------------------------------------ the patterns

def _inventory_rows(m: re.Match, fact: Fact) -> str:
    return f"Table {m[1]} has {_count(fact.value, 'data row')}."


def _inventory_columns(m: re.Match, fact: Fact) -> str:
    return f"Table {m[1]} has {_count(fact.value, 'column')}{_note(fact)}."


def _column_profile(m: re.Match, fact: Fact) -> str:
    return f"Column {m[1]} of table {m[2]}: {_text(fact.value)}."


def _row_of(m: re.Match, fact: Fact) -> str:
    label = m[3]
    if label in ("first row", "last row"):
        return f"The {label} of table {m[2]} is row {m[1]}: {_text(fact.value)}."
    return f"Row {m[1]} of table {m[2]} ({label}): {_text(fact.value)}{_note(fact, '; {}')}."


def _extreme_row(m: re.Match, fact: Fact) -> str:
    return f"The row of table {m[1]} with the {m[2]} {m[3]} is {m[4]}: {_text(fact.value)}."


def _unique_columns(m: re.Match, fact: Fact) -> str:
    tail = f": {fact.note}" if fact.note else ""
    return f"In table {m[1]}, {_count(fact.value, 'column')} {_has(fact.value)} a unique value in every row{tail}."


def _unique_pairs(m: re.Match, fact: Fact) -> str:
    tail = f": {fact.note}" if fact.note else ""
    return (f"In table {m[1]}, {_count(fact.value, 'pair')} of columns together "
            f"{'identifies' if fact.value == 1 else 'identify'} every row{tail}.")


def _date_column(m: re.Match, fact: Fact) -> str:
    return f"The date column of table {m[1]} is {_text(fact.value)}."


def _subkey_column(m: re.Match, fact: Fact) -> str:
    return f"In table {m[1]}, the column that tells apart the rows of one date is {_text(fact.value)}{_note(fact)}."


def _distinct_dates(m: re.Match, fact: Fact) -> str:
    return f"Table {m[1]} has {_count(fact.value, 'distinct date')}."


def _edge_date(m: re.Match, fact: Fact) -> str:
    return f"The {m[1]} date in table {m[2]} is {_text(fact.value)}."


def _gap_dates(m: re.Match, fact: Fact) -> str:
    return (f"Table {m[1]} has {_count(fact.value, 'calendar date')} without a row between its first and last "
            f"date{_note(fact)}.")


def _distinct_labels(m: re.Match, fact: Fact) -> str:
    return f"Table {m[2]} has {_count(fact.value, f'distinct {m[1]} label')}{_note(fact)}."


def _usual_rows(m: re.Match, fact: Fact) -> str:
    return f"The usual number of rows per date in table {m[1]} is {_text(fact.value)}{_note(fact)}."


def _short_dates(m: re.Match, fact: Fact) -> str:
    tail = f": {fact.note}" if fact.note else ""
    return (f"{_count(fact.value, 'date')} of table {m[1]} {_has(fact.value)} fewer rows than the usual "
            f"{m[2]}{tail}.")


def _missing_cells(m: re.Match, fact: Fact) -> str:
    return f"Table {m[2]} is missing {_count(fact.value, f'(date, {m[1]}) cell')}{_note(fact)}."


def _rows_on(m: re.Match, fact: Fact) -> str:
    return f"On {m[2]}, table {m[1]} has {_count(fact.value, 'row')}."


def _labels_present(m: re.Match, fact: Fact) -> str:
    return f"On {m[2]}, table {m[3]} has {_count(fact.value, f'{m[1]} label')} present{_note(fact)}."


def _labels_missing(m: re.Match, fact: Fact) -> str:
    return f"On {m[2]}, table {m[3]} has {_count(fact.value, f'{m[1]} label')} missing{_note(fact)}."


def _edge_label(m: re.Match, fact: Fact) -> str:
    return f"On {m[3]}, the {m[1]} {m[2]} label in table {m[4]} is {_text(fact.value)}."


def _sum_on_date(m: re.Match, fact: Fact) -> str:
    return f"On {m[3]}, the sum of {m[1]} over the rows of table {m[2]} is {_text(fact.value)}."


def _total(m: re.Match, fact: Fact) -> str:
    return f"The total of {m[1]} in table {m[2]} is {_text(fact.value)}."


def _differs(m: re.Match, fact: Fact) -> str:
    column, left, right = m[1], m[2], m[3]
    where = f"between table {left} and table {right}"
    if fact.value == 0:
        return f"The daily sum of {column} does not differ {where}{_note(fact)}."
    found = _DIFF.findall(fact.note)
    if not found:
        return f"The daily sum of {column} differs {where} on {_count(fact.value, 'date')}{_note(fact, ': {}')}."
    shown = ", ".join(f"{day} ({a} vs {b}, a difference of {diff})" for day, a, b, diff in found)
    tail = " and more" if len(found) < fact.value else ""
    return f"The daily sum of {column} differs {where} on {_count(fact.value, 'date')}: {shown}{tail}."


def _only_one(m: re.Match, fact: Fact) -> str:
    where = f"of table {m[1]} and table {m[2]}, judged by {m[3]}"
    if fact.value == 0:
        return f"No date is present in only one {where}."
    verb = "is" if fact.value == 1 else "are"
    return f"{_count(fact.value, 'date')} {verb} present in only one {where}{_note(fact, ': {}')}."


def _identity(m: re.Match, fact: Fact) -> str:
    if fact.value == 0:
        return f"In table {m[1]}, {m[2]} holds in every row{_note(fact)}."
    return f"In table {m[1]}, {m[2]} does not hold in {_count(fact.value, 'row')}{_note(fact)}."


def _extreme(m: re.Match, fact: Fact) -> str:
    return f"The {m[1]} {m[2]} in table {m[3]} is {_text(fact.value)}{_note(fact)}."


_RULES: tuple[tuple[re.Pattern, Callable[[re.Match, Fact], str]], ...] = tuple(
    (re.compile(pattern, re.DOTALL), handler) for pattern, handler in (
        (r"number of data rows in table (\S+)", _inventory_rows),
        (r"number of columns in table (\S+)", _inventory_columns),
        (r"column (\S+) of table (\S+)", _column_profile),
        (r"row (\d+) of table (\S+) \((.*)\)", _row_of),
        (r"the row of table (\S+) with the (smallest|largest) (\S+) \((.*)\)", _extreme_row),
        (r"columns of table (\S+) whose value is unique in every row", _unique_columns),
        (r"pairs of columns of table (\S+) that together identify every row", _unique_pairs),
        (r"date column of table (\S+)", _date_column),
        (r"column that tells apart the rows of one date in table (\S+)", _subkey_column),
        (r"number of distinct dates in table (\S+)", _distinct_dates),
        (r"(first|last) date in table (\S+)", _edge_date),
        (r"calendar dates without a row in table (\S+) between its first and last date", _gap_dates),
        (r"number of distinct (\S+) labels in table (\S+)", _distinct_labels),
        (r"usual number of rows per date in table (\S+)", _usual_rows),
        (r"dates of table (\S+) with fewer rows than the usual (\d+)", _short_dates),
        (r"missing \(date, (\S+)\) cells in table (\S+)", _missing_cells),
        (r"number of rows of table (\S+) dated (\S+)", _rows_on),
        (r"number of (\S+) labels present on (\S+) in table (\S+)", _labels_present),
        (r"number of (\S+) labels missing on (\S+) in table (\S+)", _labels_missing),
        (r"(first|last) (\S+) label on (\S+) in table (\S+)", _edge_label),
        (r"sum of column (\S+) over the rows of table (\S+) dated (\S+)", _sum_on_date),
        (r"total of (\S+) in table (\S+)", _total),
        (r"dates where the daily sum of (\S+) differs between table (\S+) and table (\S+)", _differs),
        (r"dates present in only one of table (\S+) and table (\S+), judged by (\S+)", _only_one),
        (r"rows of table (\S+) where (.+) does not hold", _identity),
        (r"(smallest|largest) (\S+) in table (\S+)", _extreme),
    ))


# --------------------------------------------------------------------------------------- analysis and expression

def _rounded(fact: Fact) -> str:
    """` (14.88 rounded)` when the note shows the number rounded to something else than the value."""
    if isinstance(fact.value, bool) or not isinstance(fact.value, (int, float)):
        return ""
    m = re.match(r"shown (\S+?)(?:;|$)", fact.note)
    return f" ({m[1]} rounded)" if m and float(m[1]) != float(fact.value) else ""


def _expression(rid: str, body: str, fact: Fact) -> str:
    m = re.fullmatch(r"(.*?)(?: with (\w+ = .*))?", body, re.DOTALL)
    expr, used = (m[1], m[2]) if m else (body, None)
    given = f", with {used}," if used else ""
    return f"[{rid}] The expression {expr}{given} is {_text(fact.value)}{_rounded(fact)}."


def _groups_left_out(rid: str, fact: Fact) -> str:
    return (f"[{rid}] {_count(fact.value, 'group')} {'is' if fact.value == 1 else 'are'} not shown"
            f"{_note(fact, ': {}')}.")


def _groups_tied(rid: str, body: str, fact: Fact) -> str:
    tail = fact.note.split(": ", 1)[1] if ": " in fact.note else fact.note
    verb = "ties" if fact.value == 1 else "tie"
    return f"[{rid}] {_count(fact.value, 'group')} {verb} with the {body.split('with the ', 1)[1]}: {tail}."


def _aggregate(rid: str, body: str, fact: Fact) -> str:
    counted = _COUNTED.fullmatch(body)
    count = counted[2] if counted else ""
    if counted:
        body = counted[1]
    qualifier = ""
    if " over the rows present" in body or " over the dates present" in body:
        body = body.replace(" over the rows present", "").replace(" over the dates present", "")
        noun = "rows" if counted and counted[3] == "rows" else "dates"
        qualifier = f", over the {count} {noun} present," if count else ""
    zero = _ZERO_NOTE.search(fact.note)
    body = body.replace(" counting missing cells as zero", "")
    if zero:
        qualifier = f", counting the {zero[1]} missing {zero[2]} as zero,"
    body = _WHERE_DATE.sub(r" on \1", body)
    if fact.value is None:
        return f"[{rid}] The {body} has no value{_note(fact, ': {}')}."
    if counted and counted[3] == "rows" and not qualifier and not body.startswith("count of rows"):
        rows = f"{count} row{'' if count == '1' else 's'}"
        if _GROUP_PART.search(body):
            return f"[{rid}] The {body} is {_text(fact.value)}{_rounded(fact)} ({rows})."
        m = _IN_TABLE.fullmatch(body)
        if m:
            return (f"[{rid}] The {m[1]} over the {rows.replace(' row', ' matching row')} of table "
                    f"{m[2]}{m[3]} is {_text(fact.value)}{_rounded(fact)}.")
    return f"[{rid}] The {body}{qualifier} is {_text(fact.value)}{_rounded(fact)}."


def _rows_matching(rid: str, body: str, fact: Fact) -> str | None:
    m = _ROWS_OF.fullmatch(body)
    if m is None:
        return None
    return f"[{rid}] {_count(fact.value, 'row')} of table {m[1]} {'matches' if fact.value == 1 else 'match'}: {m[2] or 'no filter'}."


def _analysis(fact: Fact) -> str | None:
    m = _ID.fullmatch(fact.name)
    if m is None:
        return None
    rid, body = m[1], m[2]
    if not fact.refs:
        return _expression(rid, body, fact)
    if body == "groups not shown":
        return _groups_left_out(rid, fact)
    if body.startswith("groups tied with the last group"):
        return _groups_tied(rid, body, fact)
    if body.startswith("rows of table "):
        return _rows_matching(rid, body, fact)
    return _aggregate(rid, body, fact)


def _build(fact: Fact) -> str:
    if fact.topic == "analysis":
        text = _analysis(fact)
        if text is not None:
            return text
    for pattern, handler in _RULES:
        m = pattern.fullmatch(fact.name)
        if m:
            return handler(m, fact)
    return _generic(fact)


def sentence_of(fact: Fact) -> str:
    """One plain English sentence for the fact, at most MAX_SENTENCE_CHARS characters. Never raises: a fact the
    patterns do not know, or one they fail on, gets the generic sentence."""
    try:
        text = _build(fact)
    except Exception:
        text = _generic(fact)
    return _fit(text)


def with_sentence(fact: Fact) -> Fact:
    return fact if fact.sentence else replace(fact, sentence=sentence_of(fact))
