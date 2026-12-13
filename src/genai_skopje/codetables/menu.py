"""The menu of the codetables family: the kinds of facts about CSV registers and their documentation, how each is computed,
and the kinds the program is sure a part of a question needs.

Every kind is one general function of the tables, the documents and what the text names (anchors.py); it returns facts
with a plain one-sentence statement with the file, the column and the numbers. The program computes every number; the
code knows no particular column, file, place or code. Counts are records, the header excluded.
"""

import itertools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.answering.postprocess import cut_at_word
from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.codetables.anchors import (Anchors, Corpus, Entity, Place, columns_of, coordinate_partners,
                                          extension_of, has_words, is_coordinate_name, is_numeric, is_text, key_of,
                                          named_first, ordered_docs, ordered_tables, stem_of)
from genai_skopje.codetables.docs import Definition, fold, fold_words
from genai_skopje.codetables.table import (ColumnProfile, Table, TableError, comma_digit_counts, key_count, key_overlap,
                                        name_words, pair_count, rows_where, value_pairs)

FORMAT, VALUES, KEYS, PAIRS, COUNTS, LINK, CODES, ENTITY, DEFINE = (
    "format", "values", "keys", "pairs", "counts", "link", "codes", "entity", "define")

# Nine kinds. Each is one computation with parameters (the columns, the tables, the codes, the values come from the
# question and the files); `format` is the one kind of its own computation, see format_facts.
KINDS = (
    Kind(FORMAT, "how a file is encoded (accented letters) and how it writes numbers (a decimal comma or a point)"),
    Kind(VALUES, "how many records of a numeric column are blank, zero, negative, positive or not numeric"),
    Kind(KEYS, "how many distinct combinations of some columns a table holds and how many records repeat one"),
    Kind(PAIRS, "in how many records a pair of coordinate columns is complete or only one of the two is filled"),
    Kind(COUNTS, "the number of records for each value of a column: the meaning of each code of a coded column, or "
                 "the distinct labels, the most common ones and the records of a named label"),
    Kind(LINK, "how to link two tables: the columns to match, whether that key is unique and how many keys are in "
               "both, only in the first and only in the second"),
    Kind(CODES, "the code of a named item in the documentation and in a table, and whether a code is present"),
    Kind(ENTITY, "the rows or the number of records of a named value (a place, a name) in the tables"),
    Kind(DEFINE, "what the documentation says a field means, or the general description of the register"),
)
# The order the program tries kinds in when it is sure of several.
SURE_ORDER = (FORMAT, CODES, LINK, KEYS, PAIRS, VALUES, COUNTS, ENTITY, DEFINE)

# Words that ask for a categorical split/breakdown (rather than a generic count).
_SPLIT_WORDS = ("split", "breakdown", "break down", "categories", "category", "by type")
_COUNTS_EXPLICIT = (*_SPLIT_WORDS, "label", "labels", "each value")
_JOIN_FIELD_WORDS = ("field", "fields", "column", "columns", "which")
_QUOTED = re.compile(r"[«\"]([^«»\"]{2,40})[»\"]")
_MEASURE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:mm|cm|km|m|kg|ha|%)\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\d*\b")

# General knowledge: how a codec is called in plain words.
CODEC_NAMES = {"cp1252": "Windows-1252, Western European", "windows-1252": "Windows-1252, Western European",
               "latin-1": "ISO-8859-1, Western European", "latin1": "ISO-8859-1, Western European",
               "iso-8859-1": "ISO-8859-1, Western European", "iso-8859-15": "ISO-8859-15, Western European",
               "cp1250": "Windows-1250, Central European", "iso-8859-2": "ISO-8859-2, Central European",
               "cp1251": "Windows-1251, Cyrillic", "cp437": "IBM PC code page 437", "mac-roman": "Mac Roman",
               "utf-16": "UTF-16"}
_DECIMAL_COMMA = re.compile(r"(?<![\d,.])\d+,\d{1,2}(?![\d,])")
_INTEGER = re.compile(r"^\d+$")
_MAX_TABLE_PAIRS = 4
_MAX_FORMAT_COLUMNS = 3
_ENTITY_ROWS = 3


def _count(number: int, noun: str = "record") -> str:
    """"1 record", "2 records"."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _verb(number: int, plural: str, singular: str) -> str:
    return singular if number == 1 else plural


def _slash(names: Sequence[str]) -> str:
    return "/".join(names)


def _table_ref(table: Table, column: str = "") -> RowRef:
    return RowRef(table.source_id, None, column)


def _keys_in(sentence: str, candidates: Sequence[str], limit: int = 4) -> tuple[str, ...]:
    """Up to `limit` distinct non-empty values that appear literally as whole tokens in `sentence`."""
    found: list[str] = []
    for item in candidates:
        text = item.strip()
        if (text and text not in found
                and re.search(rf"(?<![\w.]){re.escape(text)}(?![\w]|\.\d)", sentence) is not None):
            found.append(text)
            if len(found) >= limit:
                break
    return tuple(found)


def _int_text(raw: str) -> str | None:
    """A whole number written in `raw` as a normal integer text ("007" is "7"), None when it is not one."""
    text = raw.strip()
    return str(int(text)) if _INTEGER.match(text) else None


def _first_columns(corpus: Corpus, anchors: Anchors) -> list[tuple[Table, str, ColumnProfile]]:
    """(table, column, profile) of each used column in each table that has it, the column in the order of mention,
    the named tables first."""
    found = []
    for name in dict.fromkeys(item.name for item in anchors.used_columns()):
        for table in ordered_tables(corpus, anchors):
            if name in table.profiles and any(item.source_id == table.source_id and item.name == name
                                              for item in anchors.used_columns()):
                found.append((table, name, table.profiles[name]))
    return found


# ------------------------------------------------------------------------------------------------- format


def _point_form(raw: str) -> str:
    text = raw.strip().replace(" ", "")
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        other = "." if decimal == "," else ","
        text = text.replace(other, "")
        return text.replace(",", ".")
    return text.replace(",", ".")


def format_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int) -> list[Fact]:
    """How a file is written: its encoding (the first byte that is not UTF-8 and the codec that does read it) and the
    notation of its numbers (a decimal comma). It is a kind of its own because it decodes bytes and reads number
    notation; every other kind counts or compares values that are already decoded. It serves any question about a
    file's text encoding or about a column's number notation, whatever the file or the column."""
    tables = named_first(corpus, anchors) or list(corpus.tables)
    pattern = _DECIMAL_COMMA.search(text) is not None
    facts = []
    for table in tables:
        encoding = table.encoding
        file = table.file
        shown = f"; the first non-ASCII word reads '{encoding.sample_word}'" if encoding.sample_word else ""
        if encoding.utf8_ok:
            mark = " (with a byte order mark)" if encoding.name == "utf-8-sig" else ""
            sentence = f"{file} decodes completely as UTF-8{mark}{shown}."
            value: str | int = "UTF-8"
        else:
            plain = CODEC_NAMES.get(encoding.name.lower(), encoding.name)
            sentence = (f"{file} does not decode as UTF-8 (the first invalid byte is at offset "
                        f"{encoding.first_bad_offset}); it decodes completely as {encoding.name} ({plain}){shown}.")
            value = encoding.first_bad_offset or 0
        refs = [_table_ref(table)]
        named = columns_of(anchors, table)
        wanted = [name for name in named if table.profiles[name].decimal_comma] if named else []
        if pattern and not wanted:
            wanted = [name for name in table.header if name in table.profiles
                      and table.profiles[name].decimal_comma]
        key_candidates: list[str] = (["UTF-8"] if encoding.utf8_ok
                                     else [encoding.name, str(encoding.first_bad_offset or 0)])
        for name in wanted[:_MAX_FORMAT_COLUMNS]:
            profile = table.profiles[name]
            try:
                short, long, first = comma_digit_counts(table, name)
            except TableError:
                continue
            if first is None:
                continue
            pointed = _point_form(first)
            sentence += (f" {name}: {short} of {_count(profile.numeric, 'value')} are a number with a comma followed by "
                         f"one or two digits, and {_count(long, 'value')} {_verb(long, 'have', 'has')} a comma "
                         f"followed by three digits; the first value '{first}' read with a decimal comma is "
                         f"{pointed}.")
            if encoding.utf8_ok:
                key_candidates.append(pointed)
            refs.append(_table_ref(table, name))
        facts.append(Fact(FORMAT, f"encoding of {file}", value, "", tuple(refs), sentence=sentence,
                          keys=_keys_in(sentence, key_candidates)))
    return facts[:limit]


# ------------------------------------------------------------------------------------------------- values


def _values_fact(table: Table, name: str, profile: ColumnProfile) -> Fact:
    present = table.rows - profile.blank
    low = profile.zero + profile.negative
    sentence = (f"In {table.file} ({_count(table.rows)}), {name} is blank in {_count(profile.blank)} and present "
                f"in {present}; zero or negative: {low} ({profile.zero} zero, {profile.negative} "
                f"negative); {profile.positive} of {table.rows} positive; {profile.non_numeric} not numeric.")
    if profile.blank > 0 and low > 0:
        key_candidates = [str(profile.blank), str(low)]
    elif profile.blank > 0:
        key_candidates = [str(profile.blank)]
    elif low > 0:
        key_candidates = [item for count, label in ((profile.zero, "zero"), (profile.negative, "negative"))
                          if count > 0 for item in (f"{count} {label}",)]
    else:
        key_candidates = ["0", str(profile.positive)]
    return Fact(VALUES, f"{name} in {table.file}", profile.blank, "count", (_table_ref(table, name),),
                sentence=sentence, keys=_keys_in(sentence, key_candidates))


def values_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int) -> list[Fact]:
    return [_values_fact(table, name, profile) for table, name, profile in _first_columns(corpus, anchors)][:limit]


# --------------------------------------------------------------------------------------------------- keys


def keys_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int) -> list[Fact]:
    groups = [(table, columns_of(anchors, table)) for table in ordered_tables(corpus, anchors)]
    groups = sorted([(table, columns) for table, columns in groups if columns], key=lambda item: -len(item[1]))
    facts = []
    for table, columns in groups:
        try:
            found = key_count(table, columns)
        except TableError:
            continue
        names = _slash(columns)
        if found.extra_rows:
            repeat = (f"{_count(found.extra_rows)} {_verb(found.extra_rows, 'repeat', 'repeats')} a combination "
                      f"({found.repeated_keys} {_verb(found.repeated_keys, 'combinations appear', 'combination appears')} "
                      f"more than once)")
            key_candidates = [str(found.distinct), str(found.rows), str(found.extra_rows)]
        else:
            repeat = "no combination appears twice (0 duplicates)"
            key_candidates = [str(found.distinct), "0 duplicates"]
        sentence = (f"In {table.file}, {_count(found.rows)} {_verb(found.rows, 'hold', 'holds')} {found.distinct} "
                    f"distinct {names} {_verb(found.distinct, 'combinations', 'combination')}: {repeat}; "
                    f"{_count(found.rows_with_blank)} {_verb(found.rows_with_blank, 'have', 'has')} a blank part.")
        facts.append(Fact(KEYS, f"distinct {names} in {table.file}", found.distinct, "count",
                          tuple(_table_ref(table, name) for name in columns), sentence=sentence,
                          keys=_keys_in(sentence, key_candidates)))
    return facts[:limit]


# -------------------------------------------------------------------------------------------------- pairs


def _pairs_of(table: Table, named: Sequence[str], cfg: AnsweringSettings) -> tuple[list[tuple[str, str]],
                                                                                   list[tuple[str, str]]]:
    """(the pairs the text names, the other coordinate-like pairs) of a table."""
    like = [name for name in named if is_coordinate_name(name, cfg)]
    asked = [(a, b) for a, b in itertools.combinations(like, 2) if coordinate_partners(a, b, cfg)]
    if not asked and len(like) == 2:
        asked = [(like[0], like[1])]
    every = [name for name in dict.fromkeys(table.header) if is_coordinate_name(name, cfg)]
    others = [(a, b) for a, b in itertools.combinations(every, 2)
              if coordinate_partners(a, b, cfg) and (a, b) not in asked]
    return asked, others


def table_has_pairs(table: Table, cfg: AnsweringSettings) -> bool:
    return bool(_pairs_of(table, (), cfg)[1])


def pairs_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int) -> list[Fact]:
    """Of two columns that go together (partner words of the settings, such as two axes), the records in which both are
    filled, only the first, only the second or neither: a computation on two columns at once, which `values` (one
    column) and `keys` (distinct combinations) do not do."""
    tables = ordered_tables(corpus, anchors)
    grouped_asked: list[tuple[Table, list[tuple[str, str]]]] = []
    single_asked, others = [], []
    for table in tables:
        first, rest = _pairs_of(table, columns_of(anchors, table), cfg)
        if len(first) >= 2:
            grouped_asked.append((table, first))
        else:
            single_asked += [(table, pair) for pair in first]
        others += [(table, pair) for pair in rest]
    facts = []
    for table, pairs in grouped_asked:
        clauses, refs, key_candidates = [], [], []
        first_both = 0
        for a, b in pairs:
            try:
                found = pair_count(table, a, b)
            except TableError:
                continue
            if not clauses:
                first_both = found.both
            clauses.append(f"{a}/{b} is complete in {_count(found.both)} (only {a} in {found.only_a}, "
                           f"only {b} in {found.only_b}, both blank in {found.neither})")
            refs.extend((_table_ref(table, a), _table_ref(table, b)))
            key_candidates.append(str(found.both))
        if clauses:
            names = ", ".join(f"{a}/{b}" for a, b in pairs)
            key_candidates.extend(f"{a}/{b}" for a, b in pairs)
            sentence = f"In {table.file} ({_count(table.rows)}), {'; '.join(clauses)}."
            facts.append(Fact(PAIRS, f"{names} in {table.file}", first_both, "count", tuple(refs),
                              sentence=sentence, keys=_keys_in(sentence, key_candidates)))
    for table, (a, b) in single_asked + others:
        try:
            found = pair_count(table, a, b)
        except TableError:
            continue
        sentence = (f"In {table.file} ({_count(table.rows)}), {a}/{b} is complete in {_count(found.both)}; only {a} "
                    f"in {found.only_a}, only {b} in {found.only_b}, both blank in {found.neither}.")
        key_candidates = [str(found.both), str(found.neither)] if found.both else [str(found.neither), "0"]
        facts.append(Fact(PAIRS, f"{a}/{b} in {table.file}", found.both, "count",
                          (_table_ref(table, a), _table_ref(table, b)), sentence=sentence,
                          keys=_keys_in(sentence, key_candidates)))
    return facts[:limit]


# ------------------------------------------------------------------------------------------------ counts


def _def_text_of(corpus: Corpus, source_id: str, page: int, field: str) -> str:
    return next((d.text for d in corpus.defs
                 if (d.source_id, d.page, d.field) == (source_id, page, field)), "")


def code_meanings(corpus: Corpus, table: Table, column: str, profile: ColumnProfile) -> dict[str, str]:
    """The meanings of the codes of a column. Matched only when the column name matches the code list's defined field
    (exact folded name, suffix words, or an abbreviated prefix whose remaining words appear in the field's definition
    with non-numeric codes matching the column); never by value overlap alone and never merely because the column name
    appears as a word inside another field's prose description."""
    key = key_of(column)
    words = fold_words(column)
    if not key:
        return {}
    for code_list in corpus.lists:
        field = fold_words(code_list.field)
        if key_of(code_list.field) == key or (field and words[-len(field):] == field):
            return dict(code_list.codes)
    # Abbreviated column name (e.g. CAT_TYPE -> Category: Type ...) whose non-numeric values are all codes of the list.
    values = {value for value, _ in profile.values}
    if not values or all(_INTEGER.match(v) for v in values):
        return {}
    for code_list in corpus.lists:
        field = fold_words(code_list.field)
        codes = {code for code, _ in code_list.codes}
        if (len(field) == 1 and len(words) >= 2 and len(words[0]) >= 3
                and field[0].startswith(words[0]) and values <= codes):
            def_text = _def_text_of(corpus, code_list.source_id, code_list.page, code_list.field)
            if set(words[1:]) <= set(fold_words(def_text)):
                return dict(code_list.codes)
    return {}


def _auto_split_column(corpus: Corpus, table: Table, cfg: AnsweringSettings) -> str | None:
    """The sole non-numeric column of `table` whose name matches a code list of the documents and whose values are all
    codes of that list; None when zero or more than one column qualifies."""
    matched: list[str] = []
    for name in table.header:
        profile = table.profiles.get(name)
        if (profile is None or profile.distinct is None
                or not (2 <= profile.distinct <= cfg.codetables_split_max_values)
                or is_coordinate_name(name, cfg) or is_numeric(profile)):
            continue
        meanings = code_meanings(corpus, table, name, profile)
        if meanings and {value for value, _ in profile.values} <= set(meanings):
            matched.append(name)
    return matched[0] if len(matched) == 1 else None


def _is_coded(corpus: Corpus, table: Table, name: str, profile: ColumnProfile) -> bool:
    """A coded column: nothing in it, or its name matches a code list of the documents containing all its values."""
    if profile.distinct is None:
        return False
    if profile.distinct == 0:
        return True
    meanings = code_meanings(corpus, table, name, profile)
    return bool(meanings) and {value for value, _ in profile.values} <= set(meanings)


def _label_places(entity: Entity) -> list[tuple[str, str, str]]:
    return [(place.source_id, place.column, place.value) for place in entity.places if place.kind == "column"]


def _coded_fact(corpus: Corpus, table: Table, name: str, cfg: AnsweringSettings) -> Fact | None:
    """The counts of a coded column with the meaning of each code."""
    profile = table.profiles[name]
    if profile.distinct is None:
        return None
    if profile.distinct == 0 and profile.blank == table.rows:
        sentence = f"In {table.file}, {name} is blank in all {_count(table.rows)}: there is no value to split by."
        return Fact(COUNTS, f"{name} in {table.file}", 0, "count", (_table_ref(table, name),), sentence=sentence,
                    keys=_keys_in(sentence, [str(table.rows), "blank"]))
    meanings = code_meanings(corpus, table, name, profile)
    shown = profile.values[:cfg.codetables_split_max_values]
    parts = [f"{value} ({meanings[value]}) {count}" if value in meanings else f"{value} {count}"
             for value, count in shown]
    rest = profile.values[cfg.codetables_split_max_values:]
    if rest:
        parts.append(f"{len(rest)} more values on {_count(sum(count for _, count in rest))}")
    sentence = (f"In {table.file}, {name} over {_count(table.rows)}: {'; '.join(parts)}; blank {profile.blank}; "
                f"total {table.rows}.")
    key_candidates = [*(str(count) for _, count in shown[:3]), str(table.rows)]
    return Fact(COUNTS, f"{name} in {table.file}", shown[0][1] if shown else 0, "count",
                (_table_ref(table, name),), sentence=sentence, keys=_keys_in(sentence, key_candidates))


def _named_column_labels(anchors: Anchors, table: Table, name: str, profile: ColumnProfile) -> list[tuple[str, int]]:
    """Distinct labels of `(table, name)` named among `anchors.entities`, with their exact counts."""
    found: list[tuple[str, int]] = []
    seen: set[str] = set()
    for entity in anchors.entities:
        for source_id, column, value in _label_places(entity):
            folded = fold(value)
            if source_id != table.source_id or column != name or folded in seen:
                continue
            seen.add(folded)
            count = sum(number for label, number in profile.values if fold(label) == folded)
            found.append((value, count))
    return found


def _labels_fact(table: Table, name: str, profile: ColumnProfile, cfg: AnsweringSettings,
                 named_labels: Sequence[tuple[str, int]] = ()) -> Fact:
    """The distinct labels of a text column (its distinct values are listed) and the most common ones."""
    top = ", ".join(f"{value} ({count})" for value, count in profile.values[:cfg.codetables_top_labels])
    included = ""
    if named_labels:
        bits = ", ".join(f"'{value}' on {_count(count)}" for value, count in named_labels[:2])
        included = f" (including {bits})"
    sentence = (f"In {table.file}, {name} has {profile.distinct} distinct labels over {_count(table.rows)}"
                f"{included}; the most common are {top}." if top else
                f"In {table.file}, {name} has no label in any of {_count(table.rows)}.")
    if named_labels:
        key_candidates = [str(profile.distinct), *(item for value, count in named_labels[:2]
                                                   for item in (str(count), value)), str(table.rows)]
    else:
        key_candidates = [str(profile.distinct), *(str(count) for _, count in profile.values[:2]), str(table.rows)]
    return Fact(COUNTS, f"{name} in {table.file}", profile.distinct, "count", (_table_ref(table, name),),
                sentence=sentence, keys=_keys_in(sentence, key_candidates))


def counts_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int) -> list[Fact]:
    """The counts by value of one column. A named column whose values are codes of a matched list of the documents
    gives the counts with the meaning of each code; a text column with listed labels gives the distinct labels and the
    most common (a column the documents point at counts only as such a text column); a named number column with at most
    codetables_split_max_values distinct values gives its counts, one with more gives none; the labels the text names
    add the records of each. With no named column and an explicit split/breakdown request, a sole name-matched coded
    column of the table."""
    facts: list[Fact] = []
    targets: set[tuple[str, str]] = set()
    used_cols = _first_columns(corpus, anchors)
    for table, name, profile in used_cols:
        explicit = any(item.source_id == table.source_id and item.name == name for item in anchors.columns)
        if profile.distinct is None:
            continue
        if _is_coded(corpus, table, name, profile):
            # Codes of a matched list of the documents, with their meanings (a named column only).
            if explicit and (fact := _coded_fact(corpus, table, name, cfg)) is not None:
                facts.append(fact)
        elif is_text(profile):
            targets.add((table.source_id, name))
            named_labels = _named_column_labels(anchors, table, name, profile)
            facts.append(_labels_fact(table, name, profile, cfg, named_labels))
        elif explicit and profile.distinct <= cfg.codetables_split_max_values and (
                fact := _coded_fact(corpus, table, name, cfg)) is not None:
            # A few values of a number column; a measurement with many values gives no counts (that is `values`).
            facts.append(fact)
    # When the part already names a numeric column with values words (blank/zero/negative), do not emit unrelated
    # entity counts from another column.
    asking_numeric = (has_words(text, cfg.codetables_values_words)
                      and any(is_numeric(profile) for _, _, profile in used_cols))
    seen: set[tuple[str, str, str]] = set()
    if not asking_numeric:
        for entity in anchors.entities:
            for source_id, column, value in _label_places(entity):
                table = corpus.table(source_id)
                if table is None or (source_id, column, fold(value)) in seen:
                    continue
                if targets and (source_id, column) not in targets:
                    continue
                seen.add((source_id, column, fold(value)))
                profile = table.profiles[column]
                count = sum(number for label, number in profile.values if fold(label) == fold(value))
                sentence = f"In {table.file}, the label '{value}' of {column} is on {_count(count)}."
                facts.append(Fact(COUNTS, f"'{value}' in {column} of {table.file}", count, "count",
                                  (_table_ref(table, column),), sentence=sentence,
                                  keys=_keys_in(sentence, [str(count), value])))
    if not facts and not anchors.used_columns() and has_words(text, _SPLIT_WORDS):
        for table in ordered_tables(corpus, anchors):
            name = _auto_split_column(corpus, table, cfg)
            if name is not None and (fact := _coded_fact(corpus, table, name, cfg)) is not None:
                facts.append(fact)
    return facts[:limit]


# ------------------------------------------------------------------------------------------------- link


@dataclass(frozen=True)
class JoinKey:
    """Columns to match: `left` of the first table with `right` of the second; `unique_right` and `unique_left` say in
    which table the combination is unique (no blank, one record each)."""
    left: tuple[str, ...]
    right: tuple[str, ...]
    unique_left: bool
    unique_right: bool


def _unique(table: Table, columns: Sequence[str]) -> bool:
    if table.rows == 0:
        return False
    profiles = [table.profiles[name] for name in columns]
    if len(columns) == 1 and profiles[0].distinct is not None:
        return profiles[0].blank == 0 and profiles[0].distinct == table.rows
    if all(item.distinct is not None for item in profiles) and _product([item.distinct for item in profiles]) < table.rows:
        return False
    try:
        found = key_count(table, list(columns))
    except TableError:
        return False
    return found.distinct == table.rows and found.rows_with_blank == 0


def _product(sizes: Sequence[int | None]) -> int:
    total = 1
    for size in sizes:
        total *= size or 0
    return total


def candidate_pairs(left: Table, right: Table, cfg: AnsweringSettings) -> list[tuple[str, str]]:
    """Pairs of columns (of the first table, of the second) that share a word of their names and whose values agree: at
    least codetables_join_min_share of the smaller set of values is in both (a column over the cap: of its distinct keys,
    as counted over the whole file). A pair that shares only noise words (codetables_join_noise_words) is kept, after the
    pairs that share another word. The best agreement first."""
    noise = set(cfg.codetables_join_noise_words)
    found: list[tuple[int, float, int, int, str, str]] = []
    for order, a in enumerate(dict.fromkeys(left.header)):
        for b in dict.fromkeys(right.header):
            shared = name_words(a) & name_words(b)
            if not shared or a not in left.profiles or b not in right.profiles:
                continue
            pa, pb = left.profiles[a], right.profiles[b]
            if pa.distinct is not None and pb.distinct is not None:
                if not pa.distinct or not pb.distinct:
                    continue
                inter = len({value for value, _ in pa.values} & {value for value, _ in pb.values})
                share = inter / min(pa.distinct, pb.distinct)
            else:
                try:
                    found_overlap = key_overlap(left, [a], right, [b])
                except TableError:
                    continue
                inter = found_overlap.both
                smaller = min(found_overlap.left_distinct, found_overlap.right_distinct)
                share = inter / smaller if smaller else 0.0
            if inter == 0 or share < cfg.codetables_join_min_share:
                continue
            found.append((0 if shared - noise else 1, -share, -len(shared), order, a, b))
    return [(a, b) for *_, a, b in sorted(found)]


def find_key(left: Table, right: Table, cfg: AnsweringSettings) -> tuple[JoinKey | None, list[tuple[str, str]]]:
    """The smallest set of candidate pairs (one to three) whose combination is unique in one of the two tables, and
    all the candidate pairs."""
    pairs = candidate_pairs(left, right, cfg)
    best: JoinKey | None = None
    for size in (1, 2, 3):
        for combo in itertools.combinations(pairs[:cfg.codetables_join_max_candidates], size):
            a_cols, b_cols = tuple(item[0] for item in combo), tuple(item[1] for item in combo)
            if len(set(a_cols)) < size or len(set(b_cols)) < size:
                continue
            unique_right, unique_left = _unique(right, b_cols), _unique(left, a_cols)
            if unique_right or unique_left:
                if unique_right:
                    return JoinKey(a_cols, b_cols, unique_left, True), pairs
                best = best or JoinKey(a_cols, b_cols, True, False)
        if best is not None:
            return best, pairs
    return None, pairs


def table_pairs(corpus: Corpus, anchors: Anchors) -> list[tuple[Table, Table]]:
    """The pairs of tables to join or compare: the named ones first; a small table is no partner of a register."""
    tables = [item for item in ordered_tables(corpus, anchors) if not corpus.small(item)]
    named = [item for item in tables if item.source_id in anchors.tables]
    others = [item for item in tables if item not in named]
    if len(named) >= 2:
        found = list(itertools.combinations(named, 2))
    elif named:
        found = [(named[0], other) for other in others]
    else:
        found = list(itertools.combinations(tables, 2))
    return found[:_MAX_TABLE_PAIRS]


def big_tables(corpus: Corpus) -> list[Table]:
    return [table for table in corpus.tables if not corpus.small(table)]


def link_anchored(corpus: Corpus, anchors: Anchors) -> bool:
    """Two big tables are anchored: both are named, or they are the only two big tables."""
    big = big_tables(corpus)
    return len(big) == 2 or sum(item.source_id in anchors.tables for item in big) >= 2


def link_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int,
               own: Anchors | None = None) -> list[Fact]:
    """How two big tables link: the smallest unique key, with how many of its combinations are in both tables, then the
    matched text columns that are not keys. When the part itself names one of those non-key columns (and not a join-key
    column), that non-key column comes first so a follow-up part asking about it gets its own first fact."""
    facts = []
    own_cols = ({(item.source_id, item.name) for item in own.used_columns()} if own is not None else set())
    ask_fields = has_words(text, _JOIN_FIELD_WORDS)
    for left, right in table_pairs(corpus, anchors):
        key, pairs = find_key(left, right, cfg)
        x, y, xs, ys = left, right, (), ()
        key_fact: Fact | None = None
        if key is not None:
            # The table where the key is unique is the one that is linked to.
            x, y, xs, ys = ((left, right, key.left, key.right) if key.unique_right
                            else (right, left, key.right, key.left))
            try:
                distinct_y = key_count(y, list(ys)).distinct
                found = key_overlap(x, list(xs), y, list(ys))
            except TableError:
                continue
            match = " and ".join(f"{a} = {b}" for a, b in zip(xs, ys))
            sentence = (f"To link {x.file} to {y.file}, match {match} ({_slash(ys)} is unique in {y.file}: "
                        f"{_count(y.rows)}, {distinct_y} distinct); {x.file} has {found.left_distinct} distinct "
                        f"{_slash(xs)} combinations over {_count(x.rows)}; {found.both} are in both, "
                        f"{found.only_left} only in {x.file} and {found.only_right} only in {y.file}.")
            if ask_fields:
                link_keys = [f"{a} = {b}" for a, b in zip(xs, ys)]
            elif found.only_left or found.only_right:
                link_keys = [str(n) for n in (found.only_left, found.only_right) if n > 0]
            else:
                link_keys = [str(found.both)]
            key_fact = Fact(LINK, f"link key of {x.file} and {y.file}", found.both, "count",
                            tuple(_table_ref(item, name) for item, names in ((x, xs), (y, ys)) for name in names),
                            sentence=sentence, keys=_keys_in(sentence, link_keys))
        named_non_keys: list[Fact] = []
        other_non_keys: list[Fact] = []
        key_col_set = {(x.source_id, name) for name in xs} | {(y.source_id, name) for name in ys}
        own_names_key = bool(own_cols & key_col_set)
        for a, b in pairs:
            in_x, in_y = (a, b) if y is right else (b, a)
            if in_x in xs or in_y in ys:
                continue
            profile = y.profiles[in_y]
            if not is_text(profile) or not profile.values or (profile.blank == 0 and profile.distinct == y.rows):
                continue
            sentence = (f"{in_y} is not a key in {y.file}: {profile.distinct} distinct values over "
                        f"{_count(y.rows)}; the most common is on {_count(profile.values[0][1])}.")
            fact = Fact(LINK, f"{in_y} in {y.file}", profile.distinct, "count",
                        (_table_ref(y, in_y),), sentence=sentence,
                        keys=_keys_in(sentence, [str(profile.distinct), str(profile.values[0][1])]))
            if not own_names_key and ((x.source_id, in_x) in own_cols or (y.source_id, in_y) in own_cols):
                named_non_keys.append(fact)
            else:
                other_non_keys.append(fact)
        facts.extend(named_non_keys)
        if key_fact is not None:
            facts.append(key_fact)
        facts.extend(other_non_keys)
    return facts[:limit]


# -------------------------------------------------------------------------------------------------- codes


@dataclass(frozen=True)
class DocCode:
    """A named item of a document with its code, and the other names of the document with the same code."""
    entity: Entity
    source_id: str
    name: str
    code: str
    page: int
    line: int
    others: tuple[str, ...]


def doc_codes(corpus: Corpus, anchors: Anchors) -> list[DocCode]:
    found = []
    for entity in anchors.entities:
        own = fold_words(entity.name)
        for item in corpus.numbered:
            if fold_words(item.name) != own or not any(p.kind == "doc" and p.source_id == item.source_id
                                                       for p in entity.places):
                continue
            others = tuple(dict.fromkeys(other.name for other in corpus.numbered
                                         if other.source_id == item.source_id and other.code == item.code
                                         and fold_words(other.name) != own))
            found.append(DocCode(entity, item.source_id, item.name, item.code, item.page, item.line, others))
    return found


def doc_ref(corpus: Corpus, source_id: str, page: int, line: int) -> RowRef:
    """Where a place of a document is: a page of a PDF, a line of a text file, the document as a whole for JSON."""
    extension = extension_of(corpus.file_of(source_id))
    if extension == ".pdf":
        return RowRef(source_id, page, "#page")
    if extension in (".json", ".geojson"):
        return RowRef(source_id, None, "#doc")
    return RowRef(source_id, line, "#line")


def _whole_numbers(profile: ColumnProfile) -> set[str] | None:
    """The values of a column as normal integers, None when it has none, has too many to know or has one that is not a
    whole number."""
    if not profile.values or profile.distinct is None:
        return None
    found = {_int_text(value) for value, _ in profile.values}
    return None if None in found else found  # type: ignore[return-value]


def _big_overlap(corpus: Corpus, values: set[str]) -> int:
    """The most values a set of codes shares with a whole-number column of a big table."""
    best = 0
    for table in corpus.tables:
        if corpus.small(table):
            continue
        for profile in table.profiles.values():
            if (other := _whole_numbers(profile)) is not None:
                best = max(best, len(values & other))
    return best


def small_code_column(corpus: Corpus, table: Table, row: dict[str, str], skip: str,
                      codes: set[str]) -> tuple[str, str] | None:
    """The whole-number column of a row of a small table whose values look like codes: the one whose values meet the
    document's codes and the whole-number columns of the big tables most. (column, the row's value)."""
    best: tuple[int, str, str] | None = None
    for name in dict.fromkeys(table.header):
        profile = table.profiles.get(name)
        values = _whole_numbers(profile) if profile is not None else None
        if name == skip or values is None or _int_text(row.get(name, "")) is None:
            continue
        score = len(values & codes) + _big_overlap(corpus, values)
        if score > 0 and (best is None or score > best[0]):
            best = (score, name, row[name])
    return None if best is None else (best[1], best[2])


def _joined(parts: Sequence[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


@dataclass(frozen=True)
class TableCode:
    """A named item of a small table with its code: the whole-number column of its row that looks like a code."""
    entity: Entity
    table: Table
    row: dict[str, str]
    name: str
    column: str
    code: str
    name_column: str = ""


def table_codes(corpus: Corpus, anchors: Anchors) -> list[TableCode]:
    found = []
    codes = {_int_text(item.code) for item in corpus.numbered} - {None}
    for entity in anchors.entities:
        for place in entity.places:
            table = corpus.table(place.source_id)
            if place.kind != "cell" or table is None:
                continue
            row = next((r for r in corpus.rows.get(table.source_id, [])
                        if fold_words(r.get(place.column, "")) == fold_words(place.value)), None)
            if row is None:
                continue
            picked = small_code_column(corpus, table, row, place.column, codes)  # type: ignore[arg-type]
            if picked is not None:
                found.append(TableCode(entity, table, row, place.value, picked[0], picked[1], place.column))
    return found


@dataclass(frozen=True)
class CodeGroup:
    """The items that name their codes in one place (a document, or a column of a small table) and the codes that place
    holds: the codes a big table's column is compared with."""
    source_id: str
    items: tuple[tuple[str, str], ...]
    known: frozenset[str]
    from_table: bool = False
    # The whole small table: its names (by words) with their codes.
    mapping: tuple[tuple[str, str], ...] = ()


def code_groups(corpus: Corpus, anchors: Anchors) -> list[CodeGroup]:
    """Documents first (their numbered names), then the small tables for the items no document numbers."""
    groups: dict[str, list[tuple[str, str]]] = {}
    known: dict[str, set[str]] = {}
    mappings: dict[str, dict[str, str]] = {}
    in_documents = doc_codes(corpus, anchors)
    for item in in_documents:
        groups.setdefault(item.source_id, []).append((item.name, _int_text(item.code) or item.code))
        known[item.source_id] = {_int_text(other.code) for other in corpus.numbered
                                 if other.source_id == item.source_id} - {None}
    for item in table_codes(corpus, anchors):
        if any(item.entity is other.entity for other in in_documents):
            continue
        groups.setdefault(item.table.source_id, []).append((item.name, _int_text(item.code) or item.code))
        known.setdefault(item.table.source_id, set()).update(
            _whole_numbers(item.table.profiles[item.column]) or set())
        mappings.setdefault(item.table.source_id, {}).update(
            {_words_fold(row.get(item.name_column, "")): code for row in corpus.rows[item.table.source_id]
             if (code := _int_text(row.get(item.column, ""))) is not None})
    return [CodeGroup(source_id, tuple(dict.fromkeys(items)), frozenset(known[source_id]),
                      corpus.table(source_id) is not None, tuple(mappings.get(source_id, {}).items()))
            for source_id, items in groups.items()]


def _agreement(corpus: Corpus, table: Table, column: str, group: CodeGroup) -> float:
    """How well a column of a big table agrees, row by row, with the codes the small table gives to names: the share of
    the rows whose text column (the one that holds most of the names, by words) has the code of its name in `column`."""
    mapping = dict(group.mapping)
    if not mapping:
        return 0.0
    best: tuple[int, str] | None = None
    for name, profile in table.profiles.items():
        if profile.distinct is None or not is_text(profile):
            continue
        meet = len(set(mapping) & {_words_fold(value) for value, _ in profile.values})
        if meet * 2 >= len(mapping) and (best is None or meet > best[0]):
            best = (meet, name)
    if best is None:
        return 0.0
    try:
        pairs = value_pairs(table, best[1], column)
    except TableError:
        return 0.0
    judged = agreed = 0
    for (label, value), count in pairs.items():
        wanted = mapping.get(_words_fold(label))
        if wanted is not None:
            judged += count
            agreed += count if _int_text(value) == wanted else 0
    return agreed / judged if judged else 0.0


def codes_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int) -> list[Fact]:
    """The code of a named item in each place that gives one (a document, a small table) compared with the other, then
    whether that code is present in the code column of a big table: it joins a name to a code and a code to records, which
    `entity` (a value) and `counts` (a column) do not."""
    facts = []
    # The comparison of the document with a small table comes first.
    table_by_entity = {id(item.entity): item for item in table_codes(corpus, anchors)}
    for item in doc_codes(corpus, anchors):
        other = table_by_entity.get(id(item.entity))
        if other is None:
            continue
        doc_file = corpus.file_of(item.source_id)
        also = f" (where {_joined(list(item.others))} also has {item.code})" if item.others else ""
        verdict = "agree" if _int_text(other.code) == _int_text(item.code) else "differ"
        sentence = (f"The code of {item.name} is {item.code} in {doc_file}{also} and {other.code} in "
                    f"{other.table.file} (column {other.column}): they {verdict}.")
        facts.append(Fact(CODES, f"code of {item.name}", item.code, "", (
            doc_ref(corpus, item.source_id, item.page, item.line),
            RowRef(other.table.source_id, int(other.row["_row"]), ""), _table_ref(other.table, other.column)),
            sentence=sentence, keys=_keys_in(sentence, [item.code, other.code, verdict])))
    groups = code_groups(corpus, anchors)
    for table in corpus.tables:
        if corpus.small(table) or not groups:
            continue
        best: tuple[float, float, int, str, CodeGroup] | None = None
        for name in dict.fromkeys(table.header):
            profile = table.profiles.get(name)
            values = _whole_numbers(profile) if profile is not None else None
            if values is None or len(values) < 3 or not is_numeric(profile):
                continue
            for group in groups:
                # The share of the column's distinct values that are codes of the group: a column of many numbers
                # is not the code column of a few codes. A tie: the column that agrees with the names row by row.
                share = len(values & group.known) / len(values)
                if share < 0.5:
                    continue
                score = (round(share, 6), _agreement(corpus, table, name, group), len(values))
                if best is None or score > best[:3]:
                    best = (*score, name, group)
        if best is None:
            continue
        name, group = best[3], best[4]
        profile = table.profiles[name]
        by_code: dict[str, int] = {}
        for value, number in profile.values:
            code = _int_text(value)
            if code is not None:
                by_code[code] = by_code.get(code, 0) + number
        grouped: dict[str, list[str]] = {}
        for item_name, code in group.items:
            grouped.setdefault(code, []).append(item_name)
        clauses = []
        total = 0
        for index, (code, names) in enumerate(grouped.items()):
            number = by_code.get(code, 0)
            total += number
            label = f"{code} ({' and '.join(dict.fromkeys(names))} in {corpus.file_of(group.source_id)})"
            if number == 0:
                clauses.append(f"no record with code {label}" if index == 0 else f"none with code {label}")
            else:
                clauses.append(f"{_count(number)} with code {label}" if index == 0 else f"{number} with code {label}")
        present = sorted(by_code, key=int)
        more = len(present) > cfg.codetables_split_max_values
        listed = ", ".join(present[:cfg.codetables_split_max_values]) + (", ..." if more else "")
        verdict = (f"not present in any of {_count(table.rows)}" if total == 0 else
                   f"{total} of {_count(table.rows)} {_verb(total, 'carry', 'carries')} one of these codes")
        sentence = f"In {table.file}, {name} has {_joined(clauses)}: {verdict}; the codes present are {listed}."
        code_keys = (list(grouped)[:3] if total == 0 else [str(total), *list(grouped)[:3]])
        facts.append(Fact(CODES, f"codes in {name} of {table.file}", total, "count",
                          (_table_ref(table, name),), sentence=sentence, keys=_keys_in(sentence, code_keys)))
    return facts[:limit]


# ------------------------------------------------------------------------------------------------- entity


def _words_fold(text: str) -> str:
    """A value folded by its words: "A - B" and "A-B" are the same."""
    return " ".join(fold_words(text))


def entity_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int) -> list[Fact]:
    rows: list[Fact] = []
    counts: list[Fact] = []
    absent: list[Fact] = []
    seen_rows: set[tuple[str, str]] = set()
    seen_columns: set[tuple[str, str, str]] = set()
    for entity in anchors.entities:
        for place in entity.places:
            table = corpus.table(place.source_id)
            if table is None:
                continue
            if place.kind == "cell":
                kept = 0
                abs_here = _absent_facts(corpus, table, place, entity)
                attached_absent = False
                for row in corpus.rows.get(table.source_id, []):
                    if kept >= _ENTITY_ROWS or (table.source_id, row["_row"]) in seen_rows:
                        continue
                    if not any(name != "_row" and _words_fold(value) == _words_fold(place.value)
                               for name, value in row.items()):
                        continue
                    seen_rows.add((table.source_id, row["_row"]))
                    kept += 1
                    cells = "; ".join(f"{name} = {value}" for name, value in row.items() if name != "_row" and value)
                    sentence = f"In {table.file}, row {row['_row']} ({place.value}): {cells}."
                    refs: list[RowRef] = [RowRef(table.source_id, int(row["_row"]), "")]
                    extras = list(dict.fromkeys(
                        value for name, value in row.items()
                        if name != "_row" and value and _words_fold(value) != _words_fold(place.value)
                    ))
                    key_candidates = extras or [place.value]
                    if abs_here and not attached_absent:
                        attached_absent = True
                        abs_rows: list[str] = []
                        for abs_fact in abs_here:
                            sentence += f" {abs_fact.sentence}"
                            refs.extend(abs_fact.refs)
                            for k in abs_fact.keys:
                                if _INTEGER.match(k):
                                    abs_rows.append(k)
                        descriptive = [item for item in extras if len(item.split()) >= 2]
                        if descriptive:
                            key_candidates = [max(descriptive, key=len)]
                        elif abs_rows and extras:
                            key_candidates = [abs_rows[0], *extras[:2]]
                        elif abs_rows:
                            key_candidates = [abs_rows[0], place.value]
                    rows.append(Fact(ENTITY, f"row {row['_row']} of {table.file}", int(row["_row"]), "",
                                     tuple(refs), sentence=sentence,
                                     keys=_keys_in(sentence, key_candidates)))
                if not attached_absent:
                    absent.extend(abs_here)
            elif place.kind == "column":
                key = (table.source_id, place.column, _words_fold(place.value))
                if key in seen_columns:
                    continue
                seen_columns.add(key)
                try:
                    number = rows_where(table, place.column, [place.value], _words_fold)[place.value]
                except TableError:
                    continue
                sentence = f"In {table.file}, {place.column} = '{place.value}' on {number} of {_count(table.rows)}."
                counts.append(Fact(ENTITY, f"'{place.value}' in {place.column} of {table.file}", number, "count",
                                   (_table_ref(table, place.column),), sentence=sentence,
                                   keys=_keys_in(sentence, [str(number), str(table.rows)])))
    return (rows + counts + absent)[:limit]


def _absent_facts(corpus: Corpus, small: Table, place: Place, entity: Entity) -> list[Fact]:
    """For a value of a column of a small table: the big tables with a text column that holds at least half of the
    values of that column but not this one (the words compared, so "A - B" is "A-B")."""
    wanted = {fold_words(row.get(place.column, "")) for row in corpus.rows.get(small.source_id, [])} - {()}
    mine = fold_words(place.value)
    found = []
    for table in corpus.tables:
        if corpus.small(table):
            continue
        for name, profile in table.profiles.items():
            if profile.distinct is None or not is_text(profile):
                continue
            have = {fold_words(value) for value, _ in profile.values}
            if wanted and len(wanted & have) * 2 >= len(wanted) and mine not in have:
                sentence = (f"In {table.file}, {name} has no record for '{place.value}' "
                            f"(0 of {_count(table.rows)}).")
                found.append(Fact(ENTITY, f"'{place.value}' in {name} of {table.file}", 0, "count",
                                  (_table_ref(table, name),), sentence=sentence,
                                  keys=_keys_in(sentence, ["no record", str(table.rows)])))
                break
    return found


# -------------------------------------------------------------------------------------------------- define


def _definition_keys(field: str, text: str) -> list[str]:
    """Salient literal phrases from a definition text: quoted terms, measurements with units, uppercase acronyms
    distinct from `field`, or the short definition itself."""
    if not text:
        return [field]
    found: list[str] = []
    found.extend(m.group(1).strip() for m in _QUOTED.finditer(text))
    found.extend(m.group(0).strip() for m in _MEASURE.finditer(text))
    field_key = key_of(field)
    found.extend(m.group(0) for m in _ACRONYM.finditer(text) if key_of(m.group(0)) != field_key)
    if len(text) <= 60:
        found.append(text.rstrip("."))
    if not found:
        found.append(cut_at_word(text, 40).rstrip(".,;:"))
    return found


def _definition_fact(corpus: Corpus, item: Definition, cfg: AnsweringSettings, label: str = "") -> Fact:
    file = corpus.file_of(item.source_id)
    text = cut_at_word(" ".join(item.text.split()), cfg.codetables_definition_chars)
    shown = label or item.field
    sentence = f"{file} defines {shown}: {text}" if text else f"{file} defines {shown}."
    return Fact(DEFINE, f"definition of {item.field}", item.field, "",
                (doc_ref(corpus, item.source_id, item.page, item.line),), sentence=sentence,
                keys=_keys_in(sentence, _definition_keys(shown, text)))


def define_facts(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str, limit: int) -> list[Fact]:
    order = {doc.source_id: place for place, doc in enumerate(ordered_docs(corpus, anchors))}
    definitions_found = []
    for named in anchors.fields:
        for item in sorted(named.definitions, key=lambda d: order.get(d.source_id, len(order))):
            definitions_found.append(_definition_fact(corpus, item, cfg))
    code_lists_found = []
    seen: set[tuple[str, str]] = set()
    for code in anchors.codes:
        if (code.source_id, code.field) in seen:
            continue
        seen.add((code.source_id, code.field))
        items_here = [item for item in anchors.codes if (item.source_id, item.field) == (code.source_id, code.field)]
        pairs = "; ".join(f"{item.code} = {item.meaning}" for item in items_here)
        item = next((d for d in corpus.defs if d.source_id == code.source_id and d.field == code.field
                     and d.page == code.page), None)
        ref = doc_ref(corpus, code.source_id, code.page, item.line if item else 1)
        sentence = f"{corpus.file_of(code.source_id)} lists the codes of {code.field}: {pairs}."
        code_lists_found.append(Fact(DEFINE, f"codes of {code.field}", code.field, "", (ref,), sentence=sentence,
                                     keys=_keys_in(sentence, [entry.meaning for entry in items_here])))
    # The codes the text names come first: the list of codes is what is asked.
    facts = code_lists_found + definitions_found
    if not facts:
        # In the order of the settings' list of labels, then of the documents.
        for label in dict.fromkeys(key_of(label) for label in cfg.codetables_scope_labels):
            for item in sorted(corpus.defs, key=lambda d: order.get(d.source_id, len(order))):
                if key_of(item.field) == label:
                    facts.append(_definition_fact(corpus, item, cfg))
    return facts[:limit]


# ---------------------------------------------------------------------------------------------- the menu

MAKERS: dict[str, Callable[[Corpus, Anchors, AnsweringSettings, str, int], list[Fact]]] = {
    FORMAT: format_facts, VALUES: values_facts, KEYS: keys_facts, PAIRS: pairs_facts, COUNTS: counts_facts,
    LINK: link_facts, CODES: codes_facts, ENTITY: entity_facts, DEFINE: define_facts,
}


def facts_of_kind(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, kind: str, text: str,
                  limit: int, own: Anchors | None = None) -> list[Fact]:
    """At most `limit` facts of `kind` for what `text` names; [] for an unknown kind or when nothing is found."""
    make = MAKERS.get(kind)
    if make is None or limit <= 0:
        return []
    try:
        if kind == LINK:
            return link_facts(corpus, anchors, cfg, text, limit, own=own)
        return make(corpus, anchors, cfg, text, limit)
    except TableError:
        return []


def define_or_quantity(text: str, cfg: AnsweringSettings) -> tuple[bool, bool]:
    """(the part asks what something means, the part asks for a quantity), by whole phrases of the two word lists,
    the longest phrase first: "mean of" is a quantity and "what does X mean" is a definition, though "mean" is in both
    lists (the same phrase in both counts as a definition)."""
    words = fold_words(text)
    phrases = [(fold_words(item), True) for item in cfg.codetables_define_words] + [
        (fold_words(item), False) for item in cfg.codetables_quantity_words]
    taken = [False] * len(words)
    defined = quantity = False
    # Longest first; among the same length the definition first.
    for own, is_define in sorted((item for item in phrases if item[0]), key=lambda item: (-len(item[0]), not item[1])):
        for start in range(len(words) - len(own) + 1):
            if words[start:start + len(own)] == own and not any(taken[start:start + len(own)]):
                taken[start:start + len(own)] = [True] * len(own)
                defined, quantity = defined or is_define, quantity or not is_define
    return defined, quantity


def sure_kinds_of(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str,
                  own: Anchors | None = None) -> list[str]:
    """The kinds the words of `text` and what it names make certain, in SURE_ORDER (a named code of a list of the
    documents puts `define` before `counts`). When `own` is given (the anchors of `text` alone), `values` requires the
    numeric column to be named in `text` itself."""
    return sure_and_reserve_of(corpus, anchors, cfg, text, own)[0]


def sure_and_reserve_of(corpus: Corpus, anchors: Anchors, cfg: AnsweringSettings, text: str,
                      own: Anchors | None = None) -> tuple[list[str], list[str]]:
    """The sure kinds in SURE_ORDER and, among them, the reserve ones: `entity` when it is sure only for lack of any
    other kind (the part names a document entity and nothing else is sure)."""
    tables = corpus.tables
    columns = _first_columns(corpus, anchors)
    own_columns = _first_columns(corpus, own) if own is not None else columns
    named = [(table, name, profile) for table, name, profile in columns
             if any(item.source_id == table.source_id and item.name == name for item in anchors.columns)]
    like = [name for _, name, _ in named if is_coordinate_name(name, cfg)]
    sure: set[str] = set()
    if tables and has_words(text, cfg.codetables_format_words):
        sure.add(FORMAT)
    if has_words(text, cfg.codetables_values_words) and any(is_numeric(profile) for _, _, profile in own_columns):
        sure.add(VALUES)
    strict_keys_words = tuple(word for word in cfg.codetables_keys_words if fold(word) != "distinct")
    multi_col_in_one_table = any(len({name for t, name, _ in named if t.source_id == table.source_id}) >= 2
                                 for table in tables)
    if named and (has_words(text, strict_keys_words)
                  or (multi_col_in_one_table and has_words(text, cfg.codetables_keys_words))):
        sure.add(KEYS)
    coordinates = bool(like) and len(like) == len(named)
    named_pair = any(coordinate_partners(a, b, cfg) for a, b in itertools.combinations(like, 2))
    # Pairs only for coordinates: named columns that are coordinates, or the words of a coordinate; never a bare "pair".
    if (named_pair or (has_words(text, cfg.codetables_pairs_words)
                       and (like or any(table_has_pairs(table, cfg) for table in tables)))
            or (coordinates and has_words(text, cfg.codetables_keys_words))):
        sure.add(PAIRS)
        if coordinates:
            sure.discard(KEYS)
            sure.discard(VALUES)
            sure.discard(COUNTS)
    if (tables and not (PAIRS in sure and coordinates)
            and not (KEYS in sure and multi_col_in_one_table and not has_words(text, _COUNTS_EXPLICIT))
            and (own is None or bool(own_columns or own.entities) or has_words(text, _COUNTS_EXPLICIT))
            and has_words(text, cfg.codetables_counts_words)
            and facts_of_kind(corpus, anchors, cfg, COUNTS, text, 1)):
        sure.add(COUNTS)
    if link_anchored(corpus, anchors) and has_words(text, cfg.codetables_link_words):
        sure.add(LINK)
        if not (own.columns if own is not None else anchors.columns):
            sure.discard(VALUES)
    if has_words(text, cfg.codetables_codes_words) and (doc_codes(corpus, anchors) or table_codes(corpus, anchors)):
        sure.add(CODES)
    # Sure for a value of a small table or a numbered name of a document (unless the doc name is merely the stem of
    # an already-named table while another kind is already sure), never for a big table's text column alone.
    named_stems = {fold_words(stem_of(table.file)) for table in tables if table.source_id in anchors.tables}
    has_cell_entity = any(place.kind == "cell" for entity in anchors.entities for place in entity.places)
    has_other_doc_entity = any(
        place.kind == "doc" and fold_words(entity.name) not in named_stems
        for entity in anchors.entities for place in entity.places
    )
    reserve: set[str] = set()
    if has_cell_entity or has_other_doc_entity:
        sure.add(ENTITY)
    elif not sure and any(place.kind == "doc" for entity in anchors.entities for place in entity.places):
        sure.add(ENTITY)
        reserve.add(ENTITY)
    defined, quantity = define_or_quantity(text, cfg)
    # A field or a code with a definition is enough unless a quantity is asked (how many, an average, a total, ...).
    if (corpus.defs or corpus.lists) and (defined or ((anchors.fields or anchors.codes) and not quantity)):
        sure.add(DEFINE)
    order = list(SURE_ORDER)
    if anchors.codes:
        order.remove(DEFINE)
        order.insert(order.index(COUNTS), DEFINE)
    return [kind for kind in order if kind in sure], [kind for kind in order if kind in reserve]
