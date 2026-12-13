"""The document layer of the codetables family: the text of a data dictionary, a catalogue or a note, and what it says
about the fields of a register.

A document is read as lines per page (one page for a document without pages). From those lines this module finds
definitions of a field (`Name : text`, a markdown bullet with backticks, or a metadata form `Label * value`), lists
of codes with their meanings (`N = North, S = South`), names followed by a number in brackets (`Name (12)`), and the
lines that carry given words. It never calls a model and never raises for odd text: a document that cannot be read
is None and text that has no such shape gives fewer results. Nothing here knows a particular field, code or place:
those come from the documents and from the question.

Folding compares text without case, accents and typographic variants; words are the alphanumeric runs of the folded
text, so every other character, a slash and a hyphen included, only separates words.
"""

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Source
from genai_skopje.readers.dispatch import choose_reader, source_input
from genai_skopje.readers.encoding import text_lines
from genai_skopje.readers.jsondoc import load_json, scalar_text
from genai_skopje.readers.pdf import _extract_pages

_TYPOGRAPHIC = str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "′": "'", "“": '"',
                              "”": '"', "„": '"', "‐": "-", "‑": "-", "‒": "-",
                              "–": "-", "—": "-", "−": "-", "œ": "oe", "æ": "ae",
                              " ": " "})
_WORD = re.compile(r"[^\W_]+")
# A string value of a JSON document at most this long, with no line break, is kept as a `key: value` line.
_SHORT_VALUE = 200
_TEXT_READERS = ("text", "markdown")
_JSON_READERS = ("json",)


def fold(text: str) -> str:
    """Lower case, accents removed, typographic apostrophes, quotes and dashes as ASCII."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_TYPOGRAPHIC))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def fold_words(text: str) -> tuple[str, ...]:
    """The alphanumeric words of the folded text: `Pt_X` is ("pt", "x")."""
    return tuple(_WORD.findall(fold(text)))


def named_in(text: str, candidates: Iterable[str], min_chars: int = 4) -> list[str]:
    """The candidates whose folded words occur, in that order and next to each other, in the folded words of text
    (whole words only), each once, the longest first. Every character that is no letter or digit is a separator, so
    "Upper-Ford", "upper / ford" and "Upper Ford" are the same name. A candidate with fewer than min_chars letters
    in all is skipped."""
    words = fold_words(text)
    found: dict[tuple[str, ...], tuple[int, str]] = {}
    for candidate in candidates:
        own = fold_words(candidate)
        if not own or own in found or sum(c.isalpha() for c in "".join(own)) < min_chars:
            continue
        if any(words[start:start + len(own)] == own for start in range(len(words) - len(own) + 1)):
            found[own] = (len("".join(own)), candidate)
    ordered = sorted(found.values(), key=lambda item: -item[0])
    return [candidate for _, candidate in ordered]


@dataclass(frozen=True)
class DocText:
    """The lines of each page of a document; a document without pages has one page. Line numbers count from 1 in
    these lines (a running header or footer of a PDF is already left out)."""
    source_id: str
    file: str
    pages: tuple[tuple[str, ...], ...]
    # A JSON document: the `key: value` lines of its flattening are no definitions (see `definitions`).
    json: bool = False


def read_doc(data_dir: Path, source: Source, reader_settings: ReaderSettings,
             cache_dir: Path | None = None) -> DocText | None:
    """The text of a PDF (lines per page, without the lines that run on two or more pages once digits are replaced
    by "#"), of a JSON document (one page: the lines of its long strings, and `key: value` for its short values)
    or of a text or markdown file (one page). Any other source, and any source that cannot be read, gives None."""
    try:
        inp = source_input(data_dir, source, reader_settings, cache_dir)
        kind = choose_reader(inp, reader_settings).name
        if kind == "pdf":
            pages = _without_running_lines([[_clean(line) for line in page]
                                            for page in _extract_pages(inp, reader_settings)])
        elif kind in _JSON_READERS:
            pages = [[_clean(line) for line in _json_lines(load_json(inp, reader_settings))]]
        elif kind in _TEXT_READERS:
            pages = [[_clean(line).strip() for line in text_lines(inp, reader_settings)]]
        else:
            return None
    except Exception:  # noqa: BLE001 - an unreadable document is no document, whatever the reason
        return None
    return DocText(source.source_id, source.file, tuple(tuple(page) for page in pages), kind in _JSON_READERS)


def _clean(text: str) -> str:
    """The text without control, format and private-use characters (a tab is a space), as PDF text carries them."""
    return "".join(c for c in text.replace("	", " ") if unicodedata.category(c) not in ("Cc", "Co", "Cf"))


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def _without_running_lines(pages: list[list[str]]) -> list[list[str]]:
    if len(pages) < 2:
        return pages
    seen: dict[str, int] = {}
    for page in pages:
        for shape in {_shape(line) for line in page}:
            seen[shape] = seen.get(shape, 0) + 1
    return [[line for line in page if seen[_shape(line)] < 2] for page in pages]


def _json_lines(node: object, key: str = "") -> list[str]:
    """The text lines of a JSON value: a string with a line break or over the short size as its own lines, closed
    by two blank lines so that no definition runs on into the next value; any other scalar under a key as
    `key: value`."""
    if isinstance(node, dict):
        return [line for name, value in node.items() for line in _json_lines(value, str(name))]
    if isinstance(node, list):
        return [line for value in node for line in _json_lines(value)]
    if node is None:
        return []
    text = scalar_text(node).strip()
    if not text:
        return []
    if not isinstance(node, str) or ("\n" not in text and "\r" not in text and len(text) <= _SHORT_VALUE):
        return [f"{key}: {text}" if key else text]
    return [line.strip() for line in text.splitlines()] + ["", ""]


@dataclass(frozen=True)
class Definition:
    """A field and what the document says about it; page and line (from 1) are where it starts."""
    source_id: str
    page: int
    line: int
    field: str
    text: str


_TICKED = re.compile(r"^[-*]\s*`([^`]{1,60})`\s*(?:\([^)]*\))?\s*:\s*(.*)$")
_PLAIN = re.compile(r"^(?:-\s*)?(\w{1,40})\s*:\s*(.*)$")
_FORM = re.compile(r"^([^\W\d_][\w'’-]*(?: [\w'’-]+){0,3})\s*\*(?:\s+(.*))?$")


def _start(line: str) -> tuple[str, str, bool] | None:
    """(field, first text, plain) when the line starts a definition; plain is the `Label : text` shape."""
    line = line.strip()
    for shape in (_TICKED, _PLAIN, _FORM):
        found = shape.match(line)
        if found:
            name, rest = found.group(1).strip(), (found.group(2) or "").strip()
            if shape is _PLAIN and (rest.startswith("//") or not any(c.isalpha() for c in name)):
                continue
            return name, rest, shape is _PLAIN
    return None


def _blankish(line: str) -> bool:
    return not any(c.isalnum() for c in line)


def _scan(doc: DocText) -> list[tuple[int, int, str, tuple[str, str, bool] | None, bool, bool]]:
    """The lines that count, as (page, line, text, start, is_open, adjacent): `start` is (field, first text, plain)
    for a line that starts a definition, `is_open` that a definition is open, `adjacent` that no blank line came just
    before."""
    scanned = []
    is_open, blanks = False, 0
    for page_number, page in enumerate(doc.pages, start=1):
        for line_number, raw in enumerate(page, start=1):
            if _blankish(raw):
                blanks += 1
                if blanks >= 2:
                    is_open = False
                continue
            begun = _start(raw)
            if doc.json and begun is not None and begun[2]:
                # The plain `Name : text` shape of a JSON document is a key and its value, not a definition.
                begun = None
            scanned.append((page_number, line_number, raw.strip(), begun, is_open, blanks == 0))
            blanks = 0
            is_open = is_open or begun is not None
    return scanned


def definitions(doc: DocText) -> list[Definition]:
    """The definitions of the document in order. One runs over the lines after its start (across a page break too)
    up to the next start, two blank lines in a row, or the end; its text is those lines joined by single spaces.
    A label that starts a definition two or more times in the document, each time right after another definition
    with no blank gap, in the plain `Label : text` shape (never the markdown or the `Label * text` shape), is a
    sub-attribute repeated under several fields: it is no definition of its own but is appended to
    the text of the definition before it as "Label : text"."""
    scanned = _scan(doc)
    seen: dict[str, list[bool]] = {}
    for _, _, _, begun, is_open, adjacent in scanned:
        if begun:
            seen.setdefault(_field_key(begun[0]), []).append(is_open and adjacent and begun[2])
    repeated = {key for key, flags in seen.items() if len(flags) >= 2 and all(flags)}
    found: list[tuple[int, int, str, list[str]]] = []
    open_parts: list[str] | None = None
    for page_number, line_number, raw, begun, is_open, adjacent in scanned:
        if begun and _field_key(begun[0]) in repeated and is_open and adjacent and open_parts is not None:
            open_parts.append(f"{begun[0]} : {begun[1]}".strip())
        elif begun:
            open_parts = [begun[1]] if begun[1] else []
            found.append((page_number, line_number, begun[0], open_parts))
        elif is_open and open_parts is not None:
            open_parts.append(raw)
    return [Definition(doc.source_id, page, line, name, " ".join(parts)) for page, line, name, parts in found]


def _field_key(name: str) -> str:
    return "".join(fold_words(name))


def find_definitions(defs: Iterable[Definition], name: str) -> list[Definition]:
    """The definitions of the field called name, in document order. The comparison folds, and ignores underscores
    and spaces: "Date_painted", "date painted" and "Date_Painted" are one name."""
    key = _field_key(name)
    return [d for d in defs if key and _field_key(d.field) == key]


@dataclass(frozen=True)
class CodeList:
    """The codes of a field and their meanings, in the order of the definition."""
    source_id: str
    page: int
    field: str
    codes: tuple[tuple[str, str], ...]


def _pair_pattern(marks: Sequence[str]) -> re.Pattern[str] | None:
    options = []
    for mark in marks:
        bare = mark.strip()
        if not bare:
            continue
        if bare[0].isalnum():
            options.append(rf"\s+{re.escape(bare)}\s+")
        elif bare == ":":
            options.append(r"\s*:\s+")
        else:
            options.append(rf"\s*{re.escape(bare)}\s*")
    if not options:
        return None
    return re.compile(rf"(?<![\w])([A-Z0-9]{{1,4}})(?:{'|'.join(options)})")


_MEANING_END = re.compile(r"[,;]|\.(?:\s|$)")


def code_lists(defs: Iterable[Definition], marks: Sequence[str] = ("=", ":"),
               joins: Sequence[str] = ()) -> list[CodeList]:
    """The code lists inside the text of each definition: a code of 1 to 4 upper case letters or digits, a mark,
    and a meaning that ends at a comma, a semicolon, a full stop, " et " / " and ", or the next code. Fewer than two
    pairs is no list."""
    pattern = _pair_pattern(marks)
    trailing = (re.compile(r"\s+(?:" + "|".join(re.escape(item) for item in joins) + r")$", re.IGNORECASE)
                if joins else None)
    found: list[CodeList] = []
    if pattern is None:
        return found
    for definition in defs:
        starts = list(pattern.finditer(definition.text))
        pairs: list[tuple[str, str]] = []
        for index, start in enumerate(starts):
            end = starts[index + 1].start() if index + 1 < len(starts) else len(definition.text)
            meaning = _MEANING_END.split(definition.text[start.end():end])[0].strip()
            meaning = _clean(meaning)
            meaning = (trailing.sub("", meaning) if trailing is not None else meaning).strip(" .,;:")
            pair = (start.group(1), meaning)
            if meaning and pair not in pairs:
                pairs.append(pair)
        if len(pairs) >= 2:
            found.append(CodeList(definition.source_id, definition.page, definition.field, tuple(pairs)))
    return found


@dataclass(frozen=True)
class NumberedName:
    """A name followed by a number in brackets on a line of its own; two names may share a code."""
    source_id: str
    page: int
    line: int
    name: str
    code: str


_NUMBERED = re.compile(r"^[\W\d_]*([^\W\d_](?:[^\W\d_]|[ '’/-])*?)\s*\((\d+)\)\s*$")


def numbered_names(doc: DocText) -> list[NumberedName]:
    """The lines of the shape `Name (12)` in order: a name of letters, spaces, hyphens, apostrophes and slashes, a
    whole number in brackets at the end, with or without a space before the bracket. Any characters before the first
    letter (a bullet glyph, a dash, spaces) are skipped."""
    return [NumberedName(doc.source_id, page_number, line_number, found.group(1).strip(), found.group(2))
            for page_number, page in enumerate(doc.pages, start=1)
            for line_number, line in enumerate(page, start=1)
            for found in [_NUMBERED.match(line)] if found]


@dataclass(frozen=True)
class Mention:
    """A line of a document, with where it is."""
    source_id: str
    page: int
    line: int
    text: str


def lines_with(doc: DocText, words: Sequence[str]) -> list[Mention]:
    """The lines whose folded words contain every one of the given words (each folded and split the same way)."""
    wanted = {word for item in words for word in fold_words(item)}
    if not wanted:
        return []
    return [Mention(doc.source_id, page_number, line_number, line.strip())
            for page_number, page in enumerate(doc.pages, start=1)
            for line_number, line in enumerate(page, start=1) if wanted <= set(fold_words(line))]
