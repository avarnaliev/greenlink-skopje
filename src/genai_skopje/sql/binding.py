"""Binding the reading of the understanding phase to the real schema (package D1, 25.11.2026), after the table choice
and without any model.

Each filter of each part gets a Binding:
  readings  its column phrase: the columns of the candidate tables whose name (or original header) has the phrase's
            words in any order (date_confirmed for "confirmed date"); else, for a phrase with a date word, a yes/no
            column with the other words ("confirmed", holding only the lexicon's true and false values and some true
            one) that must be true, with each date column of its table (the ISO companion when the dates are written
            day- or month-first). Both kinds are offered when both exist, each with sample values; none is unknown.
  values    a text value (not a number, a date or a period), in the columns of its readings first, else in every text
            column of the candidate tables. First an exact search over the whole column, in any ASCII case, as a
            parameter and within link_max_vm_steps; with it the sampled values that fold to the same text in the
            other script ('Центар' with 'Centar'). Else the sampled distinct values: the same folded text or the same
            word stems ("damaged" is 'Damage') is bound, several are AMBIGUOUS; a subset or a prefix ("residential
            buildings" and 'Residential', "park" and 'Parking') is never bound, only offered as CLOSEST, to check. A
            value and a data value of the other polarity ("non-residential" and 'Residential', either way) never
            match: with nothing else, POLARITY_MISMATCH with the data's value for the note. Nothing found is UNKNOWN
            ("no such value") only when every search and sample was complete, else NOT_SAMPLED ("not among the
            sampled values").
Values are folded the same way on both sides: case and Latin accents; when the two sides are written in different
scripts, also Cyrillic to Latin as sql/linking.py does, then the Latin Macedonian digraphs of the lexicon ("Shuto" and
"Шуто" are both "suto"), while Latin meets Latin and Cyrillic meets Cyrillic as written ("sell" never meets 'Shell',
"Шара" never 'Сара'); words are stemmed without "-ing".
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from genai_skopje.answering.lexicon import EQUALS, Lexicon, find_phrases
from genai_skopje.answering.understanding import EXCLUDE, Filter, Part, Understanding
from genai_skopje.sql.engine import SessionTable, SqlSession, fold_latin_accents
from genai_skopje.sql.linking import transliterate_and_fold
from genai_skopje.sql.store import ISO_DATE_UNITS

BOUND, AMBIGUOUS, UNKNOWN = "bound", "ambiguous", "unknown"
NOT_SAMPLED, CLOSEST, POLARITY_MISMATCH = "not_sampled", "closest", "polarity_mismatch"
# The score from which a sampled value binds: the same text (3) or the same word stems (2); below it, only offered.
_SAME = 2.0
# The score of the same text once folded ("Центар" and "Centar").
_EQUAL = 3.0
_WORD_RE = re.compile(r"[^\W_]+")
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
# A value that is no text to look up: a number or an ISO date.
_NOT_TEXT_RE = re.compile(r"[-+]?\d[\d.,]*|\d{4}-\d{2}-\d{2}(?:[ T][\d:]+)?")
# Endings taken off a word, the first that fits, so a plural, a past form and a final e meet one stem; never "-ing",
# which makes another word ("parking" is no "park", review 1 of D1).
_ENDINGS = (("ies", "y"), ("ed", ""), ("es", ""), ("s", ""), ("e", ""))
_ROW = "_row"
UNDERSTANDING_HEAD = ("Understanding of the question (read by the model, checked by the program; use the exact columns "
                      "and values):")


@dataclass(frozen=True)
class Reading:
    """One reading of a column phrase: a column, or a yes/no column `flag` equal to `flag_true` with a date column."""
    table: str
    column: str
    flag: str = ""
    flag_true: str = ""
    # Sample values of the column, when the phrase has more than one reading.
    samples: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    table: str
    column: str
    value: str


@dataclass(frozen=True)
class Binding:
    # The part and the filter, from 1.
    part: int
    filter: int
    readings: tuple[Reading, ...]
    values: tuple[Candidate, ...] = ()
    # BOUND, AMBIGUOUS, CLOSEST, UNKNOWN, NOT_SAMPLED or POLARITY_MISMATCH; "" when the filter has no text value.
    value_status: str = ""
    # The data values that would match but for their polarity ("Residential" for "non-residential"), for the note.
    other_polarity: tuple[Candidate, ...] = ()

    @property
    def column_status(self) -> str:
        return _status(self.readings)


def _status(found: Sequence[object]) -> str:
    return BOUND if len(found) == 1 else AMBIGUOUS if found else UNKNOWN


def _stem(word: str) -> str:
    for ending, instead in _ENDINGS:
        if len(word) > len(ending) + 2 and word.endswith(ending) and not word.endswith("ss"):
            return word[:-len(ending)] + instead
    return word


_CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")


def _folder(lexicon: Lexicon) -> Callable[[str], str]:
    """Folding of a value: case, Latin accents and Cyrillic to Latin as sql/linking.py does, then the Latin Macedonian
    digraphs of the lexicon ("Shuto" and "Шуто" are both "suto"; review 2 of D1, 26.11.2026); used only when the two
    sides of a comparison are written in different scripts (reviews 3 and 4)."""
    digraphs = lexicon.digraphs
    pattern = re.compile("|".join(sorted(map(re.escape, digraphs), key=len, reverse=True)) or "(?!)")

    def fold(text: str) -> str:
        return pattern.sub(lambda match: digraphs[match[0]], transliterate_and_fold(text))

    return fold


def _stems(text: str, fold: Callable[[str], str] = transliterate_and_fold) -> tuple[str, ...]:
    return tuple(_stem(word) for word in _WORD_RE.findall(fold(_CAMEL_RE.sub(" ", text))))


def _bag(text: str) -> tuple[str, ...]:
    """The stems of `text` as a multiset, so "confirmed date" is date_confirmed (review 1 of D1, 26.11.2026)."""
    return tuple(sorted(_stems(text)))


def _norm(text: str, fold: Callable[[str], str]) -> str:
    return " ".join(fold(text).split())


def _score(wanted: str, stems: set[str], data: str, fold: Callable[[str], str]) -> float:
    """How well a data value matches the wanted text: 3 the same text, 1 to 2 the stems, 1 a prefix, 0 none."""
    norm = _norm(data, fold)
    if norm == wanted:
        return 3.0
    found = set(_stems(data, fold))
    if found and stems and (found <= stems or stems <= found):
        return 1.0 + len(found & stems) / len(found | stems)
    if min(len(norm), len(wanted)) >= 4 and (norm.startswith(wanted) or wanted.startswith(norm)):
        return 1.0
    return 0.0


class _Binder:
    def __init__(self, session: SqlSession, tables: Sequence[SessionTable], lexicon: Lexicon, *, max_values: int,
                 max_val_chars: int, sample_rows: int | None, max_cols: int, max_offered: int,
                 max_samples: int) -> None:
        self.session, self.tables, self.lexicon = session, tables, lexicon
        self.max_values, self.max_val_chars, self.sample_rows = max_values, max_val_chars, sample_rows
        self.max_cols, self.max_offered, self.max_samples = max_cols, max_offered, max_samples
        self.date_stems = {_stem(word) for word in lexicon.date_words}
        self.fold = _folder(lexicon)

    def values(self, table: str, column: str, count: int) -> tuple[str, ...]:
        found, _ = self.session.sample_column_values(table, column, max_values=count,
                                                     max_val_chars=self.max_val_chars, sample_rows=self.sample_rows)
        return found

    def flag_true(self, table: SessionTable, column: str) -> str:
        """The true value of a yes/no column as the data writes it; "" when the column is not one."""
        known = set(self.lexicon.true_values) | set(self.lexicon.false_values)
        values, complete = self.session.sample_column_values(table.sql_name, column, max_values=len(known),
                                                              max_val_chars=self.max_val_chars,
                                                              sample_rows=self.sample_rows)
        if not complete or not all(value.casefold() in known for value in values):
            return ""
        return next((value for value in values if value.casefold() in self.lexicon.true_values), "")

    def readings(self, phrase: str) -> tuple[Reading, ...]:
        words = _bag(phrase)
        if not words:
            return ()
        found = [Reading(table.sql_name, col.name) for table in self.tables for col in table.meta.columns
                 if col.name != _ROW and words in (_bag(col.name), _bag(col.original))]
        flag_words = tuple(word for word in words if word not in self.date_stems)
        if 0 < len(flag_words) < len(words):
            for table in self.tables:
                named = {reading.column for reading in found if reading.table == table.sql_name}
                cols = [col for col in table.meta.columns if col.name != _ROW and col.name not in named]
                dates = ([col for col in cols if col.unit in ISO_DATE_UNITS]
                         or [col for col in cols if self.date_stems & set(_stems(col.name))])
                for flag in (col for col in cols if _bag(col.name) == flag_words):
                    true = self.flag_true(table, flag.name)
                    found += [Reading(table.sql_name, date.name, flag.name, true) for date in dates if true]
        if len(found) < 2:
            return tuple(found)
        return tuple(Reading(reading.table, reading.column, reading.flag, reading.flag_true,
                             self.values(reading.table, reading.column, self.max_samples)) for reading in found)

    def iso_twin(self, reading: Reading) -> str:
        """The ISO companion of the reading's column (package B), or the column itself."""
        table = next(table for table in self.tables if table.sql_name == reading.table)
        return next((col.name for col in table.meta.columns
                     if col.unit in ISO_DATE_UNITS and col.name.startswith(f"{reading.column}_iso")), reading.column)

    def candidates(self, value: str,
                   readings: tuple[Reading, ...]) -> tuple[tuple[Candidate, ...], str, tuple[Candidate, ...]]:
        """The data values `value` matches, with their status and the values only their polarity keeps from matching:
        in the reading's own columns first, else in every text column; in each, an exact search over the whole column
        first, then the sampled values. Nothing found is POLARITY_MISMATCH when a value of the other polarity would
        match, UNKNOWN when every search and sample was complete, else NOT_SAMPLED."""
        own = [(reading.table, reading.column) for reading in readings if not reading.flag]
        texts = [(table.sql_name, col.name) for table in self.tables for col in table.meta.columns
                 if col.name != _ROW and col.sql_type == "TEXT"][:self.max_cols]
        complete = True
        others: list[Candidate] = []
        for columns in (own, texts):
            exact: list[Candidate] = []
            for table, column in columns:
                hits = self.session.find_values(table, column, value, limit=self.max_offered)
                complete = complete and hits is not None
                exact += [Candidate(table, column, hit) for hit in hits or ()]
            found, best, sampled, other = self._best(value, columns)
            if exact:
                # The same text in the other script ("Центар" for "Centar") is offered with the exact match.
                exact += [candidate for candidate in found if best >= _EQUAL and candidate not in exact]
                return tuple(exact[:self.max_offered]), _status(exact[:self.max_offered]), ()
            complete = complete and sampled
            others += [candidate for candidate in other if candidate not in others]
            if found:
                return found, _status(found) if best >= _SAME else CLOSEST, ()
        if others:
            return (), POLARITY_MISMATCH, tuple(others[:self.max_offered])
        return (), UNKNOWN if complete else NOT_SAMPLED, ()

    def _polar(self, text: str) -> bool:
        return any(table == "polarity" for table, _, _, _ in find_phrases(self.lexicon, text))

    def _best(self, value: str,
              columns: Sequence[tuple[str, str]]) -> tuple[tuple[Candidate, ...], float, bool, list[Candidate]]:
        """The best sampled values for `value`, their score, whether every sample was complete, and the values that
        would match but have the other polarity: a value with a polarity word ("Non-commercial", "non-residential")
        never matches one without it, either way (review 2 of D1, 26.11.2026)."""
        polar = self._polar(value)
        # Folding through Latin, with the digraphs, only when the two sides are written in different scripts: Latin
        # meets Latin and Cyrillic meets Cyrillic as written, in any case (reviews 3 and 4 of D1, 26.11.2026).
        folds = {False: fold_latin_accents, True: self.fold}
        wanted = {mixed: (_norm(value, fold), set(_stems(value, fold))) for mixed, fold in folds.items()}
        cyrillic = _CYRILLIC_RE.search(value) is not None
        scored: list[tuple[float, Candidate]] = []
        other: list[Candidate] = []
        complete = True
        for table, column in columns:
            values, whole = self.session.sample_column_values(table, column, max_values=self.max_values,
                                                              max_val_chars=self.max_val_chars,
                                                              sample_rows=self.sample_rows)
            complete = complete and whole
            for data in values:
                mixed = cyrillic != (_CYRILLIC_RE.search(data) is not None)
                score = _score(*wanted[mixed], data, folds[mixed])
                if score > 0.0 and self._polar(data) == polar:
                    scored.append((score, Candidate(table, column, data)))
                elif score > 0.0:
                    other.append(Candidate(table, column, data))
        best = max((score for score, _ in scored), default=0.0)
        found = tuple(candidate for score, candidate in scored if score == best)[:self.max_offered]
        return found, best, complete, other


def _bind(binder: _Binder, part: int, index: int, condition: Filter) -> Binding:
    readings = binder.readings(condition.column)
    if condition.period is not None:
        return Binding(part, index, tuple(replace(reading, column=binder.iso_twin(reading))
                                          for reading in readings))
    if not condition.value or _NOT_TEXT_RE.fullmatch(condition.value.strip()):
        return Binding(part, index, readings)
    found, status, other = binder.candidates(condition.value, readings)
    return Binding(part, index, readings, found, status, other)


def bind_filter(session: SqlSession, table: SessionTable, lexicon: Lexicon, part: int, index: int, condition: Filter,
                column: str, *, max_values: int = 64, max_val_chars: int = 80, sample_rows: int | None = None,
                max_cols: int = 60, max_offered: int = 4, max_samples: int = 3) -> Binding:
    """The binding of one filter to the `column` of `table` the model chose among the program's (phase 6, the owner's
    design of 29.11.2026): a period on its ISO companion; a text value searched as bind_understanding searches it, in
    that column first, else in the other text columns of the table."""
    binder = _Binder(session, (table,), lexicon, max_values=max_values, max_val_chars=max_val_chars,
                     sample_rows=sample_rows, max_cols=max_cols, max_offered=max_offered, max_samples=max_samples)
    reading = Reading(table.sql_name, column)
    if condition.period is not None:
        return Binding(part, index, (replace(reading, column=binder.iso_twin(reading)),))
    if not is_text_value(condition.value):
        return Binding(part, index, (reading,))
    found, status, other = binder.candidates(condition.value, (reading,))
    return Binding(part, index, (reading,), found, status, other)


def is_text_value(value: str) -> bool:
    """True when a filter's value is text to look up: not empty, a number or an ISO date."""
    return bool(value) and not _NOT_TEXT_RE.fullmatch(value.strip())


def value_matcher(lexicon: Lexicon) -> Callable[[str, str], float]:
    """How well a data value matches a wanted text, as bind_understanding scores the sampled values (phase 6,
    29.11.2026): 3 the same text once folded, 1 to 2 the word stems, 1 a prefix, 0 none; -1 when the two have other
    polarities ("non-residential" and 'Residential'), which never match."""
    folds = {False: fold_latin_accents, True: _folder(lexicon)}
    polar: dict[str, bool] = {}

    def is_polar(text: str) -> bool:
        if text not in polar:
            polar[text] = any(table == "polarity" for table, _, _, _ in find_phrases(lexicon, text))
        return polar[text]

    def score(value: str, data: str) -> float:
        if is_polar(value) != is_polar(data):
            return -1.0
        fold = folds[(_CYRILLIC_RE.search(value) is not None) != (_CYRILLIC_RE.search(data) is not None)]
        return _score(_norm(value, fold), set(_stems(value, fold)), data, fold)

    return score


def bind_understanding(reading: Understanding, session: SqlSession, tables: Sequence[SessionTable],
                       lexicon: Lexicon, *, max_values: int = 64, max_val_chars: int = 80,
                       sample_rows: int | None = None, max_cols: int = 60, max_offered: int = 4,
                       max_samples: int = 3) -> tuple[Binding, ...]:
    """The binding of each filter of `reading` to the columns and values of `tables` in `session`."""
    binder = _Binder(session, tables, lexicon, max_values=max_values, max_val_chars=max_val_chars,
                     sample_rows=sample_rows, max_cols=max_cols, max_offered=max_offered, max_samples=max_samples)
    return tuple(_bind(binder, part, index, condition)
                 for part, item in enumerate(reading.parts, start=1)
                 for index, condition in enumerate(item.filters, start=1))


def _quoted(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _column(binding: Binding | None, phrase: str) -> str:
    def one(reading: Reading) -> str:
        column = f"{reading.table}.{reading.column}"
        return f"{reading.table}.{reading.flag} = {_quoted(reading.flag_true)} and {column}" if reading.flag else column

    readings = binding.readings if binding is not None else ()
    if not readings:
        return f'"{phrase}" (no column found)'
    if len(readings) == 1:
        return one(readings[0])
    return "one of: " + "; ".join(f"{one(reading)} (e.g. {', '.join(reading.samples)})" for reading in readings)


def _condition(condition: Filter, binding: Binding | None) -> str:
    """One condition in exact form: the bound columns and data values, or what stays doubtful."""
    negate = condition.polarity == EXCLUDE
    period = condition.period
    if period is not None and condition.comparator in (EQUALS, "between"):
        span = f"from {period.start} to {period.end} (both included)"
        return f"{_column(binding, condition.column)} {'not ' if negate else ''}{span}"
    if period is not None:
        bound = period.start if period.start == period.end else f"the period from {period.start} to {period.end}"
        return f"{_column(binding, condition.column)} {'not ' if negate else ''}{condition.comparator} {bound}"
    if condition.comparator == EQUALS:
        op = "!=" if negate else "="
    else:
        op = f"{'not ' if negate else ''}{condition.comparator}"
    values = binding.values if binding is not None else ()
    if values:
        items = [f"{found.table}.{found.column} {op} {_quoted(found.value)}" for found in values]
        check = "closest, check" if binding is not None and binding.value_status == CLOSEST else ""
        if len(items) == 1:
            return f"{check}: {items[0]}" if check else items[0]
        return f"{check + ' ' if check else ''}one of: " + "; ".join(items)
    if binding is not None and binding.value_status == UNKNOWN:
        return f'{_column(binding, condition.column)} {op} "{condition.value}" (no such value found in the data)'
    if binding is not None and binding.value_status == POLARITY_MISMATCH:
        other = ", ".join(_quoted(found.value) for found in binding.other_polarity)
        return (f'{_column(binding, condition.column)} {op} "{condition.value}" (note: the data has {other} with the '
                f'other polarity; check include or exclude)')
    if binding is not None and binding.value_status == NOT_SAMPLED:
        return f'{_column(binding, condition.column)} {op} "{condition.value}" (not among the sampled values)'
    return f"{_column(binding, condition.column)} {op} {condition.value}"


def _part_line(index: int, part: Part) -> str:
    line = f"({index}) {part.op} of {part.measure}" + (f" ({part.entity})" if part.entity else "")
    line += "".join(f'; {name} "{text}"' for name, text in (("source", part.source), ("table", part.table)) if text)
    # The columns the model chose in phase 6 (29.11.2026), next to the words they were chosen for.
    line += "".join(f"; {role}: {words} -> column {part.table}.{column}" for role, words, column in (
        ("measure", part.measure, part.measure_column), ("entity", part.entity, part.entity_column)) if column)
    operands = [f"part {part.part}" if part.part else "", f"whole {part.whole}" if part.whole else "",
                f"old {part.old}" if part.old else "", f"new {part.new}" if part.new else ""]
    if part.compare is not None:
        operands.append(f"{part.compare.lhs} {part.compare.op} {part.compare.rhs}")
    shown = ", ".join(item for item in operands if item)
    line += f": {shown}" if shown else ""
    if part.depends_on:
        line += "; depends on " + ", ".join(f"({item})" for item in part.depends_on)
    # The part's own answer type, when the program's parts gave it (review 1 of phases 2-3).
    return line + (f" -> {part.answer_type}" if part.answer_type else "")


def render_understanding(reading: Understanding | None, bindings: Sequence[Binding]) -> str:
    """The Understanding block of the SQL turn: the parts in the order of the answer, each with its conditions in
    exact form, the order and the answer type; "" without a reading."""
    if reading is None:
        return ""
    bound = {(binding.part, binding.filter): binding for binding in bindings}
    lines = [UNDERSTANDING_HEAD]
    for index, part in enumerate(reading.parts, start=1):
        lines.append(_part_line(index, part))
        lines += [f"    - {_condition(condition, bound.get((index, number)))}"
                  for number, condition in enumerate(part.filters, start=1)]
        lines += [f"    note: {note}" for note in part.notes]
    lines.append("Order of the answer: " + ", ".join(f"({index})" for index in range(1, len(reading.parts) + 1)))
    decimals = reading.decimals
    plural = "" if decimals == 1 else "s"
    lines.append(f"Answer type: {reading.answer_type}"
                 + (f" with {decimals} decimal{plural}" if decimals is not None else ""))
    return "\n".join(lines)
