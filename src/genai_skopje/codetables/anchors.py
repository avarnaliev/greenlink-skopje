"""What a question names in the files of the codetables family: tables, columns, named values (entities), codes and
fields that a document defines.

`build_corpus` opens the tables and reads the documents of the question's sources once; `anchors_for` finds what one
text (the whole question, or one part of it) names. Nothing here knows a particular file, column, place or code: they
come from the text and from the files at answer time, the words that steer the program from the settings.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.codetables.docs import (CodeList, Definition, DocText, NumberedName, code_lists, definitions, fold,
                                       fold_words, named_in, numbered_names, read_doc)
from genai_skopje.codetables.table import ColumnProfile, Table, TableError, name_words, open_table, parse_number, read_rows
from genai_skopje.sources import source_path

_MAX_NGRAM = 4
_SHORT_KEY = 3
_CODE_TOKEN = re.compile(r"(?<![\w])[A-Z][A-Z0-9]{0,3}(?![\w])")
_MAX_CELL_CHARS = 60
_PDF = ".pdf"
_JSON = (".json",)
SUPPORTED_EXTENSIONS = frozenset({".csv", ".pdf", ".json", ".md", ".txt"})


def is_identifier_field(name: str) -> bool:
    """Whether a defined field name has the shape of a tabular column identifier (contains '_' or is an uppercase
    acronym of two or more characters with at least one letter)."""
    stripped = name.strip()
    return ("_" in stripped) or (len(stripped) >= 2 and stripped.isupper() and any(c.isalpha() for c in stripped))


def has_structured_dictionary(corpus: "Corpus") -> bool:
    """Whether the corpus documents look like a structured field-and-codebook dictionary: at least one code list and
    at least one identifier-shaped field definition."""
    return bool(corpus.lists) and any(is_identifier_field(item.field) for item in corpus.defs)


def stem_of(file: str) -> str:
    """The file name without its folders and its last extension."""
    name = file.replace("\\", "/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def extension_of(file: str) -> str:
    name = file.replace("\\", "/").rsplit("/", 1)[-1]
    return ("." + name.rsplit(".", 1)[1].lower()) if "." in name else ""


def key_of(name: str) -> str:
    """A name as one folded string without separators: "Date_painted", "date painted" and "DatePainted" agree."""
    return "".join(fold_words(name))


def is_text(profile: ColumnProfile) -> bool:
    return profile.non_numeric > profile.numeric


def is_numeric(profile: ColumnProfile) -> bool:
    return profile.numeric > 0 and profile.numeric >= profile.non_numeric


@dataclass(frozen=True)
class Place:
    """Where a named value was found: `kind` is "doc" (a numbered name of a document), "cell" (a cell of a small table)
    or "column" (a value of a text column of a table); `value` is the text as the file has it."""
    kind: str
    source_id: str
    column: str = ""
    value: str = ""


@dataclass(frozen=True)
class Entity:
    name: str
    places: tuple[Place, ...]
    position: int = 0


@dataclass(frozen=True)
class NamedColumn:
    source_id: str
    name: str
    position: int = 0


@dataclass(frozen=True)
class NamedCode:
    code: str
    meaning: str
    source_id: str
    field: str
    page: int


@dataclass(frozen=True)
class NamedField:
    """A field a document defines that the text names: `definitions` are its definitions in the documents."""
    name: str
    definitions: tuple[Definition, ...]
    position: int = 0


@dataclass
class Corpus:
    """The tables and the documents of one question, read once."""
    tables: list[Table] = field(default_factory=list)
    docs: list[DocText] = field(default_factory=list)
    sources: dict[str, Source] = field(default_factory=dict)
    defs: list[Definition] = field(default_factory=list)
    lists: list[CodeList] = field(default_factory=list)
    numbered: list[NumberedName] = field(default_factory=list)
    rows: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    candidates: dict[tuple[str, ...], tuple[str, list[Place]]] = field(default_factory=dict)
    settings: AnsweringSettings | None = None

    def table(self, source_id: str) -> Table | None:
        return next((item for item in self.tables if item.source_id == source_id), None)

    def doc(self, source_id: str) -> DocText | None:
        return next((item for item in self.docs if item.source_id == source_id), None)

    def small(self, table: Table) -> bool:
        return table.source_id in self.rows

    def file_of(self, source_id: str) -> str:
        source = self.sources.get(source_id)
        return source.original_file if source is not None else source_id


def _add(candidates: dict[tuple[str, ...], tuple[str, list[Place]]], name: str, place: Place, min_chars: int) -> None:
    words = fold_words(name)
    if not words or sum(c.isalpha() for c in "".join(words)) < min_chars or len(name) > _MAX_CELL_CHARS:
        return
    if parse_number(name) is not None:
        return
    shown, places = candidates.setdefault(words, (name, []))
    if place not in places:
        places.append(place)


def build_corpus(question: Question, sources: Mapping[str, Source], data_dir: Path, reader_settings: ReaderSettings,
                 cfg: AnsweringSettings, cache_dir: Path | None = None) -> Corpus:
    """The tables (sources of the question whose original file ends in .csv) and the documents (the other sources that
    read as text) of the question, with the definitions, code lists, numbered names and the values that can be named."""
    corpus = Corpus(settings=cfg)
    for source_id in dict.fromkeys(question.source_ids):
        source = sources.get(source_id)
        if source is None:
            continue
        corpus.sources[source_id] = source
        if extension_of(source.original_file) == ".csv":
            try:
                path = source_path(data_dir, source)
                corpus.tables.append(open_table(path, source_id, source.original_file,
                                                fallback_encodings=cfg.codetables_fallback_encodings,
                                                distinct_cap=cfg.codetables_distinct_cap,
                                                max_bytes=cfg.codetables_max_file_bytes, cache_dir=cache_dir))
            except (DataError, TableError):
                continue
        else:
            doc = read_doc(data_dir, source, reader_settings, cache_dir)
            if doc is not None:
                corpus.docs.append(doc)
    for doc in corpus.docs:
        found = definitions(doc)
        corpus.defs.extend(found)
        corpus.lists.extend(code_lists(found, cfg.codetables_code_marks, cfg.codetables_code_joins))
        corpus.numbered.extend(numbered_names(doc))
    for item in corpus.numbered:
        _add(corpus.candidates, item.name, Place("doc", item.source_id, value=item.name), cfg.codetables_min_name_chars)
    for table in corpus.tables:
        if table.rows <= cfg.codetables_small_table_rows:
            try:
                rows = read_rows(table, cfg.codetables_small_table_rows)
            except TableError:
                continue
            corpus.rows[table.source_id] = rows
            for row in rows:
                for column, value in row.items():
                    if column != "_row" and value:
                        _add(corpus.candidates, value, Place("cell", table.source_id, column, value),
                             cfg.codetables_min_name_chars)
            continue
        for name, profile in table.profiles.items():
            if (profile.distinct is not None and profile.distinct <= cfg.codetables_entity_max_distinct
                    and is_text(profile)):
                for value, _ in profile.values:
                    _add(corpus.candidates, value, Place("column", table.source_id, name, value),
                         cfg.codetables_min_name_chars)
    return corpus


@dataclass(frozen=True)
class Anchors:
    """What one text names. `tables` and `docs` are named explicitly (a file name, or a file-type word); a lone table is
    still the table of the question without being named (see `Corpus` users). `doc_columns` are the columns that the
    definitions of the documents give for the words of the text; they serve only when `columns` is empty."""
    tables: tuple[str, ...] = ()
    docs: tuple[str, ...] = ()
    columns: tuple[NamedColumn, ...] = ()
    doc_columns: tuple[NamedColumn, ...] = ()
    entities: tuple[Entity, ...] = ()
    codes: tuple[NamedCode, ...] = ()
    fields: tuple[NamedField, ...] = ()

    def used_columns(self) -> tuple[NamedColumn, ...]:
        return self.columns or self.doc_columns

    def any(self) -> bool:
        return bool(self.tables or self.docs or self.columns or self.doc_columns or self.entities or self.codes or self.fields)


def has_words(text: str, items: Sequence[str]) -> bool:
    """Whether the text holds any of the words or phrases (whole words, next to each other, folded)."""
    words = fold_words(text)
    for item in items:
        own = fold_words(item)
        if own and any(words[start:start + len(own)] == own for start in range(len(words) - len(own) + 1)):
            return True
    return False


def _tokens(text: str) -> list[str]:
    """The identifiers of the text: runs of letters, digits and "_", folded (so "Pt_X" is one token, "can't" two)."""
    return re.findall(r"\w+", fold(text))


def _ngrams(text: str) -> dict[str, int]:
    """Every run of one to four tokens of the text joined without separators and without "_", with the index of its
    first token (the first place wins): "Date_painted" and "date painted" give the same key."""
    tokens = [token.replace("_", "") for token in _tokens(text)]
    found: dict[str, int] = {}
    for start in range(len(tokens)):
        for size in range(1, _MAX_NGRAM + 1):
            if start + size <= len(tokens):
                found.setdefault("".join(tokens[start:start + size]), start)
    return found


def _exact(header: str, text: str) -> int | None:
    """The word index of the first place where the header stands as written (any case, any white space inside), None
    when it does not; a header of fewer than three characters only in the same case, so that "a" is no column "A"."""
    if not header.strip():
        return None
    pattern = r"(?<![\w])" + r"\s+".join(re.escape(part) for part in header.split()) + r"(?![\w])"
    found = re.search(pattern, text, flags=0 if len(header) < _SHORT_KEY else re.IGNORECASE)
    return None if found is None else len(_tokens(text[:found.start()]))


def steering_words(cfg: AnsweringSettings) -> set[str]:
    """The words of the settings' word lists (they steer the program and name no column) and the stop words."""
    lists = (cfg.codetables_format_words + cfg.codetables_values_words + cfg.codetables_keys_words + cfg.codetables_pairs_words
             + cfg.codetables_counts_words + cfg.codetables_codes_words + cfg.codetables_define_words
             + cfg.codetables_quantity_words + cfg.codetables_link_words + cfg.codetables_decline_words
             + cfg.family_stop_words)
    return {word for item in lists for word in fold_words(item)}


def named_columns(corpus: Corpus, text: str, cfg: AnsweringSettings | None = None) -> tuple[NamedColumn, ...]:
    """The columns the text names, in the order of mention: a header written as it is (any case) first; a header equal
    after folding with "_" and spaces left out only when no header of the same folded name is written as it is; and,
    for an identifier that no header of the table equals, the headers whose name words end with the identifier's words
    ("WIDTH" names OLD_WIDTH when the table has no WIDTH; words of the settings' lists and stop words never do)."""
    grams = _ngrams(text)
    found: list[NamedColumn] = []
    for table in corpus.tables:
        groups: dict[str, list[str]] = {}
        for header in dict.fromkeys(table.header):
            groups.setdefault(key_of(header), []).append(header)
        for key, headers in groups.items():
            exact = [(header, place) for header in headers if (place := _exact(header, text)) is not None]
            if exact:
                found.extend(NamedColumn(table.source_id, header, place) for header, place in exact)
            elif len(key) >= _SHORT_KEY and key in grams:
                found.extend(NamedColumn(table.source_id, header, grams[key]) for header in headers)
        if cfg is not None:
            found.extend(_tail_columns(table, text, groups, {item.name for item in found
                                                              if item.source_id == table.source_id}, cfg))
    return tuple(sorted(found, key=lambda item: item.position))


def _tail_columns(table: Table, text: str, groups: Mapping[str, Sequence[str]], named: set[str],
                  cfg: AnsweringSettings) -> list[NamedColumn]:
    """Headers of `table` whose last words are the words of an identifier of the text that no header of the table
    equals; the longest identifier of a header counts."""
    tokens = [re.findall(r"[^\W_]+", token) for token in _tokens(text)]
    skip = steering_words(cfg)
    found: dict[str, NamedColumn] = {}
    # The identifiers a header of the table equals are named already: their parts name nothing more.
    covered = {place for start in range(len(tokens)) for size in range(1, _MAX_NGRAM + 1)
               if "".join(word for token in tokens[start:start + size] for word in token) in groups
               for place in range(start, start + size)}
    for start in range(len(tokens)):
        for size in range(_MAX_NGRAM, 0, -1):
            if start + size > len(tokens) or covered & set(range(start, start + size)):
                continue
            gram = [word for token in tokens[start:start + size] for word in token]
            if not gram or all(word in skip for word in gram) or len("".join(gram)) < _SHORT_KEY:
                continue
            if "".join(gram) in groups:
                continue
            for header in groups_headers(groups):
                header_words = fold_words(header)
                if (header not in named and header not in found and len(header_words) > len(gram)
                        and list(header_words[-len(gram):]) == gram):
                    found[header] = NamedColumn(table.source_id, header, start)
    return list(found.values())


def groups_headers(groups: Mapping[str, Sequence[str]]) -> list[str]:
    return [header for headers in groups.values() for header in headers]


def named_tables(corpus: Corpus, text: str, cfg: AnsweringSettings) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The source IDs of the tables and of the documents the text names: the file name (its words, next to each other)
    or a file-type word for the files of that type."""
    types = {word.split(":", 1)[0].strip(): word.split(":", 1)[1].strip() for word in cfg.codetables_file_words
             if ":" in word}
    # A type word counts as a word of its own, not as the end of a file name ("a.csv").
    wanted = {extension for word, extension in types.items()
              if re.search(rf"(?<![\w.]){re.escape(word)}(?!\w)", text, flags=re.IGNORECASE)}
    tables = [item.source_id for item in corpus.tables
              if named_in(text, [stem_of(item.file)], cfg.codetables_min_name_chars)
              or extension_of(item.file) in wanted]
    docs = [item.source_id for item in corpus.docs
            if named_in(text, [stem_of(corpus.file_of(item.source_id))], cfg.codetables_min_name_chars)
            or extension_of(corpus.file_of(item.source_id)) in wanted]
    return tuple(tables), tuple(docs)


def named_entities(corpus: Corpus, text: str, cfg: AnsweringSettings) -> tuple[Entity, ...]:
    """The values the text names, in the order of mention, each with where it was found."""
    names = [shown for shown, _ in corpus.candidates.values()]
    words = fold_words(text)
    found = []
    for shown in named_in(text, names, cfg.codetables_min_name_chars):
        own = fold_words(shown)
        position = next((start for start in range(len(words)) if words[start:start + len(own)] == own), 0)
        found.append(Entity(shown, tuple(corpus.candidates[own][1]), position))
    return tuple(sorted(found, key=lambda item: item.position))


def named_codes(corpus: Corpus, text: str, columns: Sequence[NamedColumn]) -> tuple[NamedCode, ...]:
    """Upper-case codes of the text that are codes of a list of the documents: two or more of one list, or one of a
    list of a field the text names as a column."""
    tokens = list(dict.fromkeys(_CODE_TOKEN.findall(text)))
    headers = {key_of(item.name) for item in columns}
    found: list[NamedCode] = []
    for code_list in corpus.lists:
        meanings = dict(code_list.codes)
        here = [token for token in tokens if token in meanings]
        if len(here) >= 2 or (here and key_of(code_list.field) in headers):
            found.extend(NamedCode(token, meanings[token], code_list.source_id, code_list.field, code_list.page)
                         for token in here)
    return tuple(found)


def named_fields(corpus: Corpus, text: str) -> tuple[NamedField, ...]:
    """The fields of the documents' definitions the text names (a name written as it is, any case, or equal after
    folding), in the order of mention. Only fields that match a table header in the same question, a code list, or
    an identifier-shaped column name are kept, so prose labels never trigger definitions."""
    grams = _ngrams(text)
    table_headers = {key_of(header) for table in corpus.tables for header in table.header}
    list_fields = {key_of(code_list.field) for code_list in corpus.lists}
    by_key: dict[str, list[Definition]] = {}
    for item in corpus.defs:
        key = key_of(item.field)
        if not key:
            continue
        if key in table_headers or key in list_fields or is_identifier_field(item.field):
            by_key.setdefault(key, []).append(item)
    found = []
    for key, items in by_key.items():
        shown = items[0].field
        place = _exact(shown, text)
        if place is None and len(key) >= _SHORT_KEY and key in grams:
            place = grams[key]
        if place is not None and key:
            found.append(NamedField(shown, tuple(items), place))
    return tuple(sorted(found, key=lambda item: item.position))


def doc_columns(corpus: Corpus, text: str, cfg: AnsweringSettings) -> tuple[NamedColumn, ...]:
    """The columns that the definitions of the documents give for the words of the text: a word of at least
    codetables_stem_chars letters, and a definition whose text holds a word that starts with the same letters. The field
    of the definition is a header of a table by its folded name, else the column whose values are all codes of the
    definition's code list."""
    size = cfg.codetables_stem_chars
    skip = set(cfg.family_stop_words)
    stems = {word[:size] for word in fold_words(text) if len(word) >= size and word not in skip}
    if not stems or not corpus.defs:
        return ()
    scored = []
    for order, item in enumerate(corpus.defs):
        own = {word[:size] for word in fold_words(f"{item.field} {item.text}") if len(word) >= size}
        if score := len(stems & own):
            scored.append((-score, order, item))
    found: list[NamedColumn] = []
    for _, _, item in sorted(scored, key=lambda entry: entry[:2])[:cfg.codetables_doc_columns_max]:
        for column in _columns_of_definition(corpus, item):
            if column not in found:
                found.append(column)
    return tuple(found)


def _columns_of_definition(corpus: Corpus, item: Definition) -> list[NamedColumn]:
    key = key_of(item.field)
    named = [NamedColumn(table.source_id, header) for table in corpus.tables for header in dict.fromkeys(table.header)
             if key and key_of(header) == key]
    if named:
        return named
    codes = {code for code_list in corpus.lists
             if (code_list.source_id, code_list.page, code_list.field) == (item.source_id, item.page, item.field)
             for code, _ in code_list.codes}
    return [NamedColumn(table.source_id, name)
            for table in corpus.tables for name, profile in table.profiles.items()
            if codes and is_text(profile) and profile.values and profile.distinct
            and {value for value, _ in profile.values} <= codes]


def anchors_for(corpus: Corpus, text: str) -> Anchors:
    """What `text` names in the files of `corpus`."""
    cfg = corpus.settings
    assert cfg is not None
    tables, docs = named_tables(corpus, text, cfg)
    columns = named_columns(corpus, text, cfg)
    return Anchors(tables, docs, columns, () if columns else doc_columns(corpus, text, cfg),
                   named_entities(corpus, text, cfg), named_codes(corpus, text, columns),
                   named_fields(corpus, text))


def merged(part: Anchors, whole: Anchors) -> Anchors:
    """The anchors of a part, tables, columns and values falling back to the whole question's when the part names none
    (the columns that documents give for the part come before the whole question's named columns); the codes and the
    defined fields are the part's own, so that a part about the encoding is not given the definitions of another."""
    columns, by_docs = part.columns, part.doc_columns
    if not columns and not by_docs:
        columns, by_docs = whole.columns, whole.doc_columns
    return Anchors(part.tables or whole.tables, part.docs or whole.docs, columns, by_docs,
                   part.entities or whole.entities, part.codes, part.fields)


def ordered_tables(corpus: Corpus, anchors: Anchors) -> list[Table]:
    """All tables, the named ones first (a lone table counts as named)."""
    first = [item for item in corpus.tables if item.source_id in anchors.tables]
    return first + [item for item in corpus.tables if item not in first]


def named_first(corpus: Corpus, anchors: Anchors) -> list[Table]:
    """The tables the text names; the lone table of the question when it names none."""
    named = [item for item in corpus.tables if item.source_id in anchors.tables]
    return named or (list(corpus.tables) if len(corpus.tables) == 1 else [])


def ordered_docs(corpus: Corpus, anchors: Anchors) -> list[DocText]:
    first = [item for item in corpus.docs if item.source_id in anchors.docs]
    return first + [item for item in corpus.docs if item not in first]


def columns_of(anchors: Anchors, table: Table) -> list[str]:
    """The names of the used columns that belong to `table`, in the order of mention, each once."""
    return list(dict.fromkeys(item.name for item in anchors.used_columns() if item.source_id == table.source_id))


def is_coordinate_name(name: str, cfg: AnsweringSettings) -> bool:
    return bool(name_words(name) & set(cfg.codetables_coordinate_words))


def coordinate_partners(first: str, second: str, cfg: AnsweringSettings) -> bool:
    """Whether two column names differ by one word that makes a pair (x and y, lat and lon, ...)."""
    one, two = name_words(first), name_words(second)
    for pair in cfg.codetables_coordinate_pairs:
        left, _, right = pair.partition(":")
        for a, b in ((left, right), (right, left)):
            if a in one and b in two and one - {a} == two - {b}:
                return True
    return False
