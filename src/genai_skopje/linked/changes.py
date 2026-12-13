"""The table of changes (F03, section G, 30.11.2026, experiment): a long-form table with one row per change: key
column(s), variable, old value, new value and date. The columns are named by the caller, or guessed from generic
header words. The facts are `genai_skopje.gtfs.facts.Fact` with topic "change"; a missing column gives no fact.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.codes import Columns, canonical_code, column_of
from genai_skopje.linked.dates import DateConvention, parse_date


@dataclass(frozen=True)
class ChangeColumns:
    """The roles of a table of changes. `keys` are one or more columns; the others may be "" when the table has none."""
    keys: tuple[str, ...]
    variable: str = ""
    old: str = ""
    new: str = ""
    date: str = ""


@dataclass(frozen=True)
class ChangeSettings:
    """Generic header words for each role (lower case; a column matches when its name, split at "_", holds one)."""
    key_words: tuple[str, ...] = ("id", "key", "code", "no", "number", "index", "ref")
    variable_words: tuple[str, ...] = ("variable", "field", "attribute", "column", "item")
    old_words: tuple[str, ...] = ("old", "before", "previous", "previously", "from")
    new_words: tuple[str, ...] = ("new", "after", "current", "replacement", "replaced", "to")
    date_words: tuple[str, ...] = ("date", "time", "when", "changed", "effective")
    # The one value column of a long-form table (key, variable, value, date): the new value, when no new-value word is found.
    value_words: tuple[str, ...] = ("value",)
    max_rows: int = 20


def _words(name: str) -> list[str]:
    return name.strip().lower().replace("_", " ").split()


def _find(columns: Columns, words: tuple[str, ...], taken: set[str]) -> str:
    for name in columns:
        if name not in taken and any(word in _words(name) for word in words):
            return name
    return ""


def guess_change_columns(columns: Columns, settings: ChangeSettings = ChangeSettings()) -> ChangeColumns | None:
    """Guess the roles by the generic header words of `settings`. Variable, old, new and date are found first (each
    column used once); every remaining column with a key word in its name is a key. None when no key or no variable
    column is found."""
    taken: set[str] = set()
    roles: dict[str, str] = {}
    for role, words in (("variable", settings.variable_words), ("old", settings.old_words),
                        ("new", settings.new_words), ("date", settings.date_words)):
        found = _find(columns, words, taken)
        if not found and role == "new":
            found = _find(columns, settings.value_words, taken)
        roles[role] = found
        if found:
            taken.add(found)
    keys = tuple(name for name in columns
                 if name not in taken and any(word in _words(name) for word in settings.key_words))
    if not keys or not roles["variable"]:
        return None
    return ChangeColumns(keys, roles["variable"], roles["old"], roles["new"], roles["date"])


def select_changes(columns: Columns, spec: ChangeColumns, key: Mapping[str, str] | None = None,
                   variable: str = "") -> list[int] | None:
    """The 0-based rows whose key columns equal `key` (column -> value; None or empty: every row) and whose variable
    equals `variable` (case-insensitive; "": any). Keys are compared as codes (`canonical_code`: "01" finds "1").
    None when a column that is needed is missing."""
    tests: list[tuple[Sequence[str], str, Callable[[str], str]]] = []
    for name, wanted in (key or {}).items():
        found = column_of(columns, name)
        if found is None:
            return None
        tests.append((found, canonical_code(wanted), canonical_code))
    if variable:
        found = column_of(columns, spec.variable)
        if found is None:
            return None
        tests.append((found, variable.strip().lower(), str.lower))
    size = len(next(iter(columns.values()), ()))
    return [i for i in range(size) if all(norm(found[i]) == wanted for found, wanted, norm in tests)]


def year_column(columns: Columns, spec: ChangeColumns, words: Sequence[str] = ("year",)) -> str:
    """The column of a table of changes that holds the year of the event: not a key, variable, old, new or date column,
    and with one of `words` in its name (a name split at "_"); "" when there is none."""
    taken = {*spec.keys, spec.variable, spec.old, spec.new, spec.date}
    return next((name for name in columns if name not in taken and any(word in _words(name) for word in words)), "")


def _cannot(table: str, reason: str) -> Fact:
    return Fact("change", f"number of change rows in table {table}: cannot be determined", None, "", (), reason,
                f"The number of change rows in table {table} cannot be determined: {reason}.")


def change_facts(columns: Columns, table: str, spec: ChangeColumns, key: Mapping[str, str] | None = None,
                 variable: str = "", per_variable: bool = False, date_from: date | None = None,
                 date_until: date | None = None, convention: DateConvention | None = None,
                 settings: ChangeSettings = ChangeSettings(),
                 label_of: Callable[[str, str], str | None] | None = None, year: str = "") -> list[Fact]:
    """Facts about the changes of `table`, restricted to the rows with the given `key` (column -> value), the given
    `variable`, and a date range (`date_from` included, `date_until` excluded; needs `spec.date`; a row whose date
    is not readable, or is ambiguous without `convention`, is left out and counted in the note; a range without a
    usable date column gives one "cannot be determined" fact and no counts).

    Returned, in order: one fact per selected row (the first `settings.max_rows`), value "variable: old -> new on
    date" with the key values in its name and a ref to the row; the number of rows; the number of distinct keys;
    and with `per_variable` one count per variable. A missing column gives no facts. `label_of(variable, code)` (the
    code canonical) may give the meaning of a value; the sentence then says "1 (Alpha)". `year` names a column of the
    table whose value is said for each row as "event year Y". Every count carries a ref to the table's header whose
    field is the filter text (the variable column when there is no filter)."""
    selected = select_changes(columns, spec, key, variable)
    key_values = [column_of(columns, name) for name in spec.keys]
    variables = column_of(columns, spec.variable)
    if selected is None or variables is None or any(found is None for found in key_values):
        return []
    olds = column_of(columns, spec.old) if spec.old else None
    news = column_of(columns, spec.new) if spec.new else None
    dates = column_of(columns, spec.date) if spec.date else None
    years = column_of(columns, year) if year else None
    skipped = 0
    if (date_from or date_until) and dates is None:
        reason = (f"a date range is asked for but {spec.date!r} is not a column of the table" if spec.date
                  else "a date range is asked for but no date column is named for the table of changes")
        return [_cannot(table, reason)]
    if date_from or date_until:
        kept = []
        written = unreadable = 0
        for index in selected:
            day = parse_date(dates[index], convention)
            has_text = bool(dates[index].strip())
            written += has_text
            if day is None:
                skipped += 1
                unreadable += has_text
            elif not ((date_from and day < date_from) or (date_until and day >= date_until)):
                kept.append(index)
        if written and unreadable == written:
            reason = f"no row of {spec.date} can be read as a date ({unreadable} rows unreadable)"
            return [_cannot(table, reason)]
        selected = kept
    note = f"{skipped} rows with an unreadable date left out" if skipped else ""
    scope = " ".join(f"{k}={v}" for k, v in (key or {}).items())
    scope = f" for {scope}" if scope else ""
    scope += f" of variable {variable}" if variable else ""
    def shown(variable_name: str, value: str) -> str:
        if not value:
            return "(empty)"
        label = label_of(variable_name, canonical_code(value)) if label_of else None
        return f"{value} ({label})" if label else value

    facts: list[Fact] = []
    for index in selected[:settings.max_rows]:
        keys = ", ".join(f"{n}={found[index]}" for n, found in zip(spec.keys, key_values))
        text = variables[index]
        said = f"variable {text} changed"
        if olds is not None and news is not None:
            said += f" from {shown(text, olds[index])} to {shown(text, news[index])}"
        elif news is not None:
            said += f" to {shown(text, news[index])}"
        elif olds is not None:
            said += f" from {shown(text, olds[index])}"
        if dates is not None and dates[index]:
            said += f" on {dates[index]}"
        if years is not None and years[index]:
            said += f" (event year {years[index]})"
        if olds is not None or news is not None:
            text += f": {olds[index] if olds is not None else ''} -> {news[index] if news is not None else ''}"
        if dates is not None:
            text += f" on {dates[index]}"
        facts.append(Fact("change", f"change in table {table} ({keys})", text, "", (RowRef(table, index + 1, ""),),
                          sentence=f"In table {table}, for {keys}: {said}."))
    distinct = {tuple(found[i] for found in key_values) for i in selected}
    detail = f" ({note})" if note else ""
    header = (RowRef(table, None, scope.strip().removeprefix("for ").strip() or spec.variable),)
    facts.append(Fact("change", f"number of change rows in table {table}{scope}", len(selected), "count", header, note,
                      f"Table {table} has {len(selected)} change rows{scope}{detail}."))
    facts.append(Fact("change", f"number of distinct keys ({', '.join(spec.keys)}) in the changes of table "
                                f"{table}{scope}", len(distinct), "count", header,
                      sentence=f"The change rows of table {table}{scope} concern {len(distinct)} distinct "
                               f"({', '.join(spec.keys)})."))
    if len(spec.keys) > 1:
        # The main key: the key column with most distinct values; "distinct <key>" counts that column alone.
        sets = {name: {found[i] for i in selected} for name, found in zip(spec.keys, key_values)}
        main = max(spec.keys, key=lambda name: len(sets[name]))
        facts.append(Fact("change", f"number of distinct {main} in the changes of table {table}{scope}",
                          len(sets[main]), "count", header,
                          sentence=f"The change rows of table {table}{scope} concern {len(sets[main])} distinct "
                                   f"{main}."))
    if years is not None:
        # The event year of each key, a fact of its own: the years of the key's change rows, in the order they occur.
        per_key: dict[tuple[str, ...], list[str]] = {}
        for index in selected:
            held = per_key.setdefault(tuple(found[index] for found in key_values), [])
            if years[index] and years[index] not in held:
                held.append(years[index])
        for values, held in list(per_key.items())[:settings.max_rows]:
            if not held:
                continue
            keys = ", ".join(f"{n}={v}" for n, v in zip(spec.keys, values))
            facts.append(Fact("change", f"event year ({year}) of the changes in table {table} ({keys})",
                              ", ".join(held), "", (RowRef(table, None, year),),
                              sentence=f"The event year of the changes in table {table} for {keys} is "
                                       f"{', '.join(held)}."))
    if per_variable:
        counts: dict[str, int] = {}
        for index in selected:
            counts[variables[index]] = counts.get(variables[index], 0) + 1
        for name in sorted(counts):
            facts.append(Fact("change", f"number of change rows of variable {name} in table {table}{scope}",
                              counts[name], "count", header,
                              sentence=f"Variable {name} has {counts[name]} change rows in table {table}{scope}."))
    return facts
