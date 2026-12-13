"""The `cells` kind: the values a table of the paper prints for the rows and the column a part names, with their printed
ranges, and what follows from them (100 minus a share, the order, a comparison with a number the part gives). A fact
exists only when the part names a row and a column and they lead to exactly one table; the program picks the rows, the
column and does every computation (figures.py); nothing here is specific to one paper."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from genai_skopje.articles import figures, passages
from genai_skopje.articles.figures import Number, Threshold
from genai_skopje.articles.paper import CODE, Cell, Paper, Row, Table
from genai_skopje.articles.words import (MAX_KEYS, Words, first_phrase, has_phrase, page_refs, phrase_at,
                                          printed_numbers, without_units)
from genai_skopje.gtfs.facts import Fact

TOPIC = "articles"
_PRINTED = re.compile(r"(?:(?<![\d.])-)?\d[\d,]*(?:\.\d+)?")
_DASH = "–"


@dataclass(frozen=True)
class Named:
    """A table with the rows a part names."""
    table: Table
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class Printed:
    """A cell as it is printed: the value, its bounds, and the number and the shares the program computes with."""
    label: str
    text: str
    value: float | None
    low: float | None
    high: float | None
    decimals: int
    sign: str = ""


def _decimals(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def printed(label: str, cell: Cell, max_chars: int | None = None) -> Printed:
    """The cell written as the paper prints its numbers: "27.5 [20.1–30.9]" (the bounds only when it has a range). A
    cell with a number longer than `max_chars` characters has no value."""
    found = _PRINTED.findall(cell.text.replace("−", "-"))
    if cell.value is None or not found or (max_chars is not None and any(len(item) > max_chars for item in found)):
        return Printed(label, cell.text, None, None, None, 0)
    sign = "%" if "%" in cell.text else ""
    if cell.low is not None and cell.high is not None and len(found) >= 3:
        text = f"{found[0]}{sign} [{found[1]}{_DASH}{found[2]}]"
        return Printed(label, text, cell.value, cell.low, cell.high, max(map(_decimals, found[:3])), sign)
    return Printed(label, f"{found[0]}{sign}", cell.value, None, None, _decimals(found[0]), sign)


_CODE = re.compile(rf"({CODE})\s+(\S.*)")


def split_code(label: str) -> tuple[str, str]:
    """A label with a leading code ("4.1.2 Some Name", "K-3 text", "R-12 text") as (code, text); ("", label) without
    one. A code has a dot, a hyphen or a letter, a plain number is none. Dotted codes are the shape of rows of a general
    checklist or indicator table."""
    match = _CODE.fullmatch(label.strip())
    return (match.group(1), match.group(2)) if match else ("", label.strip())


def _loose(char: str, around: str) -> bool:
    """Whether a character next to a phrase leaves it a whole word: no letter, digit, underscore or `around` character."""
    return not char or not (char.isalnum() or char == "_" or char in around)


def _mentions(phrase: str, text: str, around: str = "") -> list[tuple[int, int]]:
    """The places where a phrase stands in a text as whole words (no letter, digit, underscore or `around` character
    next to it). No regular expression is built from the phrase: a very long label costs a search of the text only."""
    found = []
    at = text.find(phrase) if phrase else -1
    while at != -1:
        end = at + len(phrase)
        if _loose(text[at - 1] if at else "", around) and _loose(text[end] if end < len(text) else "", around):
            found.append((at, end))
        at = text.find(phrase, at + 1)
    return found


def _code_mentions(code: str, text: str) -> list[tuple[int, int]]:
    """The places where a code stands in a text: not after a letter, digit, underscore or dot, and not before a
    letter, digit, underscore or a dot and a digit (the code "1.2" is no part of "1.2.1" or "1.25")."""
    found = []
    at = text.find(code) if code else -1
    while at != -1:
        end = at + len(code)
        after = text[end:end + 2]
        if (_loose(text[at - 1] if at else "", ".") and _loose(after[:1], "")
                and not (after[:1] == "." and after[1:].isdigit())):
            found.append((at, end))
        at = text.find(code, at + 1)
    return found


def named_rows(table: Table, part: str, words: Words) -> tuple[Row, ...]:
    """The rows whose label stands in the part as whole words (not inside a hyphenated word), without its leading code,
    or whose code the part writes; a label that is short or only general words is no name. A row whose every mention
    lies inside the mention of a longer label of another row ("high" in "high income") is not named."""
    folded = passages.fold(part)
    skip = tuple(words.stop) + tuple(words.row_skip)
    found: list[tuple[Row, list[tuple[int, int]]]] = []
    for row in table.rows:
        code, text = split_code(row.label)
        label = passages.fold(text).strip()
        spans: list[tuple[int, int]] = []
        if len(label) >= words.row_min_chars and passages.words(label, skip):
            spans = _mentions(label, folded, "-")
        if not spans and code:
            spans = _code_mentions(passages.fold(code).rstrip("."), folded)
        if spans:
            found.append((row, spans))
    return tuple(row for row, spans in found if not all(
        any(o[0] <= span[0] and span[1] <= o[1] and o[1] - o[0] > span[1] - span[0]
            for other, others in found if other is not row for o in others) for span in spans))


def _norm(text: str) -> str:
    """Folded text with hyphens, underscores and runs of spaces as one space ("label-7" is "label 7")."""
    return " ".join(re.sub(r"[-_\s]+", " ", passages.fold(text)).split())


def named_tables(paper: Paper, part: str, words: Words) -> list[Named]:
    """The tables with at least one named row, in the order of the paper."""
    found = []
    for table in paper.tables:
        rows = named_rows(table, part, words)
        if rows:
            found.append(Named(table, rows))
    return found


def _content(tokens: list[str]) -> set[str]:
    return {token for token in tokens if not token.isdigit()}


def named_columns(item: Named, part: str, words: Words) -> list[int]:
    """The columns the part names: those whose whole label the part writes as a phrase (hyphens and spaces alike; the
    longest when one label holds another; none when two columns carry the same label), else those with a header word
    that no other column of the table has and that the part writes (row names, numbers and the units after numbers do
    not count)."""
    table = item.table
    labels = [_norm(column) for column in table.columns]
    folded_part = " ".join(re.sub(r"[_\s]+", " ", passages.fold(part)).split())
    # a label is written with spaces or with hyphens; inside a longer hyphenated word ("boat-size") it is no mention
    whole = [i for i, label in enumerate(labels) if len(label) >= words.row_min_chars and labels.count(label) == 1
             and any(_mentions(form, folded_part, "-") for form in (label, label.replace(" ", "-")))]
    whole = [i for i in whole if not any(i != j and labels[i] in labels[j] for j in whole)]
    if whole:
        return whole
    label_words = {w for row in item.rows for w in words.toks(row.label, False)}
    # no word of a hyphenated word (one pass over the words: a pattern that needs a hyphen rescans every run of letters)
    unjoined = re.sub(r"[a-z]+(?:-[a-z]+)*", lambda m: " " if "-" in m.group() else m.group(), passages.fold(part))
    asked = _content(words.toks(without_units(unjoined, words))) - label_words
    heads = [_content(words.toks(column)) for column in table.columns]
    return [i for i, head in enumerate(heads)
            if any(sum(word in other for other in heads) == 1 for word in head & asked)]


def _unit_kinds(text: str, words: Words) -> set[str]:
    """The units a text names, in their short form, and "%" for a percent."""
    text = text[:words.max_sentence_chars]
    tokens = passages.words(text, ())      # tokenised once, not once per unit
    kinds = {words.canon(unit) for unit in words.units if phrase_at(tokens, unit) is not None}
    if "%" in text or "percent" in passages.fold(text):
        kinds.add("%")
    return kinds - {""}


def _unit_matches(item: Named, part: str, words: Words) -> bool:
    """A unit the part names is one the caption or the columns of the table carry (none named: always)."""
    kinds = _unit_kinds(part, words)
    return not kinds or bool(kinds & _unit_kinds(" ".join([item.table.caption, *item.table.columns]), words))


def matching_table(paper: Paper, part: str, words: Words) -> tuple[Named, list[int]] | None:
    """The one table the part leads to, with its columns: a table with a named row and a named column, whose unit is
    not another than the one the part names. None when no table or two or more tables do."""
    found = []
    for item in named_tables(paper, part, words):
        columns = named_columns(item, part, words)
        if columns and _unit_matches(item, part, words):
            found.append((item, columns))
    return found[0] if len(found) == 1 else None


def _name(table: Table) -> str:
    return f"Table {table.number}" if table.number is not None else f"The table on page {table.page}"


def _column_name(table: Table, index: int) -> str:
    label = " ".join(table.columns[index].split()) if index < len(table.columns) else ""
    return label or f"column {index + 1}"


def _number(item: Printed) -> Number:
    return Number(value=item.value or 0.0, text=item.text, decimals=item.decimals, percent=True, unit=None, start=0,
                  end=len(item.text), low=item.low, high=item.high)


def _written(value: float, low: float | None, high: float | None, decimals: int, sign: str) -> str:
    text = figures.fmt(value, decimals) + sign
    if low is None or high is None:
        return text
    return f"{text} [{figures.fmt(low, decimals)}{_DASH}{figures.fmt(high, decimals)}]"


def _is_share(items: list[Printed], marked: bool) -> bool:
    """Values that are shares: a "%" in a cell or a word of share in the header or caption (`marked`), and all within
    0..100; values within 0..100 alone are not enough."""
    numbers = [x for item in items for x in (item.value, item.low, item.high) if x is not None]
    return (marked or any("%" in item.text for item in items)) and bool(items) and all(
        item.value is not None for item in items) and all(0 <= x <= 100 for x in numbers)


@dataclass(frozen=True)
class Ask:
    """What the part asks of the values besides printing them."""
    complement: bool
    order: bool
    low_first: bool
    thresholds: tuple[Threshold, ...]

    @staticmethod
    def of(part: str, words: Words, names: Sequence[str] = ()) -> "Ask":
        """What the part asks; the row names (`names`) are no words of the ask ("Lowest Moor" is no word of an order)."""
        asked = {number.value for number in printed_numbers(part, words)}
        limits = figures.thresholds_in(part, words.threshold_words(), words.units, words.threshold_gap,
                                       words.max_number_chars)
        # The words of a limit ("at least", "at most") and the row names are no words of an order or a complement.
        blank = list(part)
        for item in limits:
            blank[item.start:item.start + len(item.text)] = " " * len(item.text)
        said = passages.fold("".join(blank))
        chars = list(said)
        for name in names:
            for start, end in _mentions(name, said, "-"):
                chars[start:end] = " " * (end - start)
        said = "".join(chars)
        # The direction is decided by the words of the high and of the low end only ("from highest to lowest": the first
        # one named); the neutral words (order, rank) ask an order and leave the default, highest first.
        high = first_phrase(said, words.order_high)
        low = first_phrase(said, words.order_low)
        return Ask(has_phrase(said, words.complement),
                   has_phrase(said, [*words.order, *words.order_high, *words.order_low]),
                   low is not None and (high is None or low < high),
                   tuple(item for item in limits if item.value in asked))


def _verdict(value: float, threshold: Threshold) -> str:
    return "meets" if figures.meets(value, threshold) else "does not meet"


def _fixed(items: list[Printed]) -> int:
    return max((item.decimals for item in items), default=0)


def _unit_of_values(table: Table, column: int, words: Words) -> bool:
    """Whether a unit names the unit of the values: any unit word in the header of the column, or in the caption in
    parentheses ("(min)") or after "in" ("in minutes"). A unit attached to a number in the caption ("older than
    3 years", "within 40 m of") is a condition of the values, not their unit."""
    header = table.columns[column] if column < len(table.columns) else ""
    caption = table.caption[:words.max_sentence_chars]       # a caption is read up to the length of a sentence
    inside = re.findall(r"\(([^()]*)\)", caption)
    after_in = re.findall(r"(?<!\w)in\s+([\w%]+)", caption, re.IGNORECASE)
    named = [header, *inside, *after_in]
    return bool(_unit_kinds(" ".join(named), words) - {"%", "percent"})


def _percent_named(table: Table, column: int, words: Words) -> bool:
    """Whether the header of the column or the caption of the table says share ("%", percent, proportion ...) and no
    unit names the unit of the values (minutes, metres ...)."""
    text = " ".join([table.caption, table.columns[column] if column < len(table.columns) else ""])
    if _unit_of_values(table, column, words):
        return False
    return "%" in text or "percent" in passages.fold(text) or has_phrase(text, words.shares)


def _unit_fits(threshold: Threshold, table: Table, column: int, words: Words) -> bool:
    """A limit with a unit is compared with the values only when the header of the column or the caption carries that unit
    ("percent" and "%" are one unit); a limit without a unit always is."""
    if threshold.unit is None:
        return True
    header = table.columns[column] if column < len(table.columns) else ""
    kinds = _unit_kinds(" ".join([table.caption, header]), words)
    unit = words.canon(threshold.unit)
    return unit in kinds or (unit == "percent" and "%" in kinds)


def _chunk(table: Table, column: int, items: list[Printed], ask: Ask, words: Words) -> tuple[str, list[str]]:
    """The text of one column of a table and the keys of what it says: the values the program derived (the complements,
    else the bounds it compared, else the order), else the printed values."""
    head = f"{_name(table)} (column {_column_name(table, column)}, p. {table.page})"
    text = f"{head}: " + "; ".join(f"{item.label} {item.text}" for item in items)
    values = [item for item in items if item.value is not None]
    base = [(item.label, item.value, item.low, item.high) for item in values]
    decimals = _fixed(items)
    comps: list[str] = []
    bounds: list[str] = []
    if ask.complement and _is_share(items, _percent_named(table, column, words)):
        found = [(item, figures.complement(_number(item))) for item in values]
        text += "; 100 minus: " + "; ".join(
            f"{item.label} {_written(n.value, n.low, n.high, n.decimals, item.sign)}" for item, n in found)
        base = [(item.label, n.value, n.low, n.high) for item, n in found]
        comps = [figures.fmt(n.value, n.decimals) for _, n in found]
    ranked: list[str] = []
    if ask.order and len(base) > 1:
        order = figures.rank([(label, value) for label, value, _, _ in base], descending=not ask.low_first)
        text += f"; order from {'lowest' if ask.low_first else 'highest'}: " + ", ".join(
            f"{label} {figures.fmt(value, decimals)}" for label, value in order)
        ranked = [label for label, _ in order]
    for threshold in (t for t in ask.thresholds if _unit_fits(t, table, column, words)):
        rows = []
        for label, value, low, high in base:
            sides = [f"value {figures.fmt(value, decimals)} {_verdict(value, threshold)}"]
            for name, bound in (("low", low), ("high", high)):
                if bound is not None:
                    sides.append(f"{name} {figures.fmt(bound, decimals)} {_verdict(bound, threshold)}")
                    bounds.append(figures.fmt(bound, decimals))
            rows.append(f"{label}: " + ", ".join(sides))
        text += f"; against {threshold.text}: " + "; ".join(rows)
    return text, [*comps, *bounds] or ranked or [item.text.split(" ")[0] for item in values]


def _fit(build: Callable[[list], tuple[str, list[str]]], rows: list, room: int) -> tuple[str, list[str]]:
    """build(rows) -> (text, keys), with trailing rows dropped until the text fits `room` (one row stays)."""
    text, keys = build(rows)
    while len(text) > room and len(rows) > 1:
        rows = rows[:-1]
        text, keys = build(rows)
    return text, keys


def _all_columns(table: Table, rows: list[Row], words: Words) -> tuple[str, list[str]]:
    """The named rows of a table over all its columns, as printed."""
    pieces, keys = [], []
    for row in rows:
        shown = [(index, printed(row.label, cell, words.max_number_chars)) for index, cell in enumerate(row.cells)
                 if cell.text.strip()]
        pieces.append(f"{row.label}: " + "; ".join(f"{_column_name(table, index)} {item.text}" for index, item in shown))
        keys += [item.text.split(" ")[0] for _, item in shown if item.value is not None]
    return f"{_name(table)} (p. {table.page}): " + ". ".join(pieces), keys


def _keys(keys: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(key for key in keys if key))[:MAX_KEYS]


def cell_facts(paper: Paper, part: str, words: Words) -> list[Fact]:
    """The facts of the cells kind, none unless the part names a row and a column and they lead to one table: one sentence
    with the named column (or columns) of that table for the named rows, then the named rows of the table over all its
    columns."""
    found = matching_table(paper, part, words)
    if found is None:
        return []
    item, columns = found
    source_id = paper.source.source_id
    ask = Ask.of(part, words, [passages.fold(split_code(row.label)[1]).strip() for row in item.rows])
    sentence, keys, pages = "", [], []
    for column in columns:
        rows = [printed(row.label, row.cells[column], words.max_number_chars) for row in item.rows
                if column < len(row.cells) and row.cells[column].text.strip()]
        room = words.cells_chars - len(sentence) - 1
        text, got = _fit(lambda r, c=column: _chunk(item.table, c, r, ask, words), rows, room)
        if not rows or len(text) > room:
            continue
        sentence = f"{sentence}. {text}" if sentence else text
        keys += got
        pages.append(item.table.page)
    if not sentence:
        return []
    text, got = _fit(lambda r: _all_columns(item.table, r, words), list(item.rows), words.cells_chars - 1)
    facts = [Fact(TOPIC, "values of the named rows in the table", sentence, "", page_refs(source_id, pages),
                  sentence=sentence + ".", keys=_keys(keys))]
    if len(text) < words.cells_chars:
        facts.append(Fact(TOPIC, f"{_name(item.table).lower()}, the named rows", text, "",
                          page_refs(source_id, [item.table.page]), sentence=text + ".", keys=_keys(got)))
    return facts
