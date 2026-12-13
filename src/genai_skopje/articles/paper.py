"""Scientific articles (PDF and HTML) as sentences, layout tables and a front page text, with a JSON cache.

Tables are read from the layout text of a PDF page (pypdf extraction_mode="layout"): a "Table N." caption, the header
line(s) that give the column labels by their x positions, the data lines (a value with a bracketed range may wrap over
two lines), and the footnote lines under the table. Nothing here knows a single document: the rules are general for
journal articles. Every failure ends in a PaperError.
"""

import bisect
import contextlib
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

from pypdf import PdfReader

from genai_skopje.dataset import DataError, Source
from genai_skopje.readers.pdf import _LOCK, _quiet_pypdf
from genai_skopje.sources import file_sha256, source_path

_CACHE_FOLDER = "articles"
_CACHE_VERSION = 3
_SHA256 = re.compile(r"[0-9a-f]{64}")


class PaperError(Exception):
    """An article cannot be read; `code` is short: unreadable, missing, sha_mismatch, too_large, empty, encrypted,
    unsupported."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PaperLimits:
    max_bytes: int = 64 * 1024 * 1024
    max_pages: int = 300
    max_text_chars: int = 3_000_000
    # A table with more columns than this is not read as a table.
    max_table_columns: int = 24
    block_bytes: int = 1024 * 1024
    # The part of an HTML text that is its front.
    front_chars: int = 3000
    # A sentence that is one of these headings (References, ...) starts the end matter: it and what follows are cut.
    end_headings: tuple[str, ...] = ("references", "bibliography")


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    layout: str


@dataclass(frozen=True)
class Sentence:
    text: str
    page: int


@dataclass(frozen=True)
class Cell:
    text: str
    value: float | None
    low: float | None
    high: float | None


@dataclass(frozen=True)
class Row:
    label: str
    cells: tuple[Cell, ...]
    # The row number printed before the name ("4 Riverside", or a column of numbers).
    index: str | None = None
    # Text columns before the label (a region, a province), carried down while the column is blank.
    group: str = ""


@dataclass(frozen=True)
class Table:
    number: int | None
    caption: str
    page: int
    # The labels of the cells of each row, in order.
    columns: tuple[str, ...]
    rows: tuple[Row, ...]
    notes: str
    # The header of the label column.
    label_header: str = ""


@dataclass(frozen=True)
class Citation:
    surname: str
    year: str


@dataclass(frozen=True)
class Paper:
    source: Source
    pages: tuple[Page, ...]
    sentences: tuple[Sentence, ...]
    tables: tuple[Table, ...]
    front: str


# ---------------------------------------------------------------------------------------------- citations

_UPPER = "A-ZÀ-ÖØ-Þ"
_SURNAME = rf"[{_UPPER}][^\W\d_]*(?:['’\-][^\W\d_]+)*"
_CITATION = re.compile(
    rf"(?P<s>{_SURNAME})(?P<mid>\s+et\s+al\.?|\s+(?:and|&)\s+{_SURNAME})"
    rf"(?:\s*\(\s*|\s*,\s*\(?\s*)(?P<y>(?:19|20)\d{{2}})(?![\d])")


def citations(context: str) -> list[Citation]:
    """The (surname, year) pairs cited in a text, by the forms of an author citation only: "Name et al. (2044)",
    "Name et al., 2044", "Name and Other (2044)", "Name & Other (2044)". The year follows a "(" or a ","; a single
    "Name (2044)" or "Name and Other 2044" is no citation (it may be places and a year). The first surname of a pair,
    in order of appearance, without repeats."""
    found: list[Citation] = []
    for match in _CITATION.finditer(context):
        citation = Citation(match.group("s"), match.group("y"))
        if citation not in found:
            found.append(citation)
    return found


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()


def _author_block(front: str, author_chars: int) -> str:
    """The part of a front text where the authors stand: what comes before the first "Abstract" heading, else the first
    author_chars characters."""
    found = re.search(r"(?<!\w)abstract(?!\w)", front, re.IGNORECASE)
    return front[:found.start()] if found is not None and found.start() > 0 else front[:author_chars]


def cites(paper_front: str, citation: Citation, author_chars: int = 1500) -> bool:
    """The surname as a whole word in the author block of the front text, and the year anywhere in the front text (case
    and accents ignored)."""
    block = _fold(_author_block(paper_front, author_chars))
    front = _fold(paper_front)
    surname = re.escape(_fold(citation.surname))
    # an author identifier glued to the name ("NameID 1") does not hide it
    return (re.search(rf"(?<![\w-]){surname}(?:id)?(?![\w-])", block) is not None
            and re.search(rf"(?<!\d){re.escape(citation.year)}(?!\d)", front) is not None)


# ---------------------------------------------------------------------------------------------- cells

_NUM = r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?"
_SEP = r"(?:–|—|-|to|,|;)"
_RANGE = re.compile(rf"(?P<v>{_NUM})\s*(?:%\s*)?[\[(]\s*(?P<lo>{_NUM})\s*(?:%\s*)?{_SEP}\s*(?P<hi>{_NUM})\s*(?:%\s*)?[\])]")
_PAREN = re.compile(rf"(?P<v>{_NUM})\s*(?:%\s*)?\(\s*(?:{_NUM})\s*(?:%\s*)?\)")
_PLUS_MINUS = re.compile(rf"(?P<v>{_NUM})\s*±\s*(?:{_NUM})")
_PLAIN = re.compile(rf"(?P<v>{_NUM})\s*%?")
_OPEN_RANGE = re.compile(rf"(?:{_NUM})\s*(?:%\s*)?[\[(][^\])]*")
_CLOSER = re.compile(r"-?\d[\d.,]{0,40}\s*(?:%\s*)?[\])]")      # a bounded run: no rescan of long digit lines


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def parse_cell(text: str) -> Cell:
    """A cell text as a value; "27.5[20.1–30.9]" gives 27.5 with its range, "12 (4.5)" gives 12, a word gives None."""
    clean = text.strip().replace("−", "-")
    if match := _RANGE.fullmatch(clean):
        return Cell(text.strip(), _number(match["v"]), _number(match["lo"]), _number(match["hi"]))
    for pattern in (_PAREN, _PLUS_MINUS, _PLAIN):
        if match := pattern.fullmatch(clean):
            return Cell(text.strip(), _number(match["v"]), None, None)
    return Cell(text.strip(), None, None, None)


def _is_value(text: str) -> bool:
    clean = text.strip().replace("−", "-")
    return parse_cell(clean).value is not None or _OPEN_RANGE.fullmatch(clean) is not None


# ---------------------------------------------------------------------------------------------- limits and files

def _file(source: Source, data_dir: Path, limits: PaperLimits) -> tuple[Path, str]:
    """The verified file of a source and its kind, "pdf" or "html"."""
    try:
        path = source_path(data_dir, source)
        size = path.stat().st_size
    except (DataError, OSError):
        raise PaperError("missing", f"{source.source_id}: the file is missing or does not match the manifest.") \
            from None
    if size > limits.max_bytes:
        raise PaperError("too_large", f"{source.source_id}: larger than {limits.max_bytes} bytes.")
    try:
        digest = file_sha256(path, limits.block_bytes)
    except OSError:
        raise PaperError("unreadable", f"{source.source_id}: the file cannot be read.") from None
    if digest != source.sha256:
        raise PaperError("sha_mismatch", f"{source.source_id}: the file does not match its manifest SHA256.")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return path, "pdf"
    if suffix in (".html", ".htm"):
        return path, "html"
    raise PaperError("unsupported", f"{source.source_id}: not a PDF or HTML file.")


def _pdf_pages(path: Path, limits: PaperLimits, first_only: bool) -> list[Page]:
    """The pages of a PDF, plain and layout text; only the first page when asked."""
    name = path.name
    try:
        with _LOCK, _quiet_pypdf(), path.open("rb") as handle:
            reader = PdfReader(handle, strict=False)
            if reader.is_encrypted:
                raise PaperError("encrypted", f"{name} is encrypted.")
            count = len(reader.pages)
            if count == 0:
                raise PaperError("empty", f"{name} has no pages.")
            if count > limits.max_pages:
                raise PaperError("too_large", f"{name} has more than {limits.max_pages} pages.")
            pages, total = [], 0
            for index in range(1 if first_only else count):
                page = reader.pages[index]
                text = page.extract_text().replace("\x00", "")
                layout = page.extract_text(extraction_mode="layout").replace("\x00", "")
                total += len(text)
                if total > limits.max_text_chars:
                    raise PaperError("too_large", f"{name} has more than {limits.max_text_chars} characters.")
                pages.append(Page(index + 1, text, "\n".join(line.rstrip() for line in layout.splitlines())))
    except PaperError:
        raise
    except Exception:
        # Whatever pypdf raises (damage, limits, missing optional packages) is one clean error, never its text.
        raise PaperError("unreadable", f"{name} cannot be read as a PDF document.") from None
    if not any(page.text.strip() for page in pages):
        raise PaperError("empty", f"{name} has no text layer.")
    return pages


# ---------------------------------------------------------------------------------------------- HTML

_SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "aside", "form", "button", "select", "head",
         "template", "iframe"}
_BLOCK = {"p", "div", "section", "article", "main", "li", "ul", "ol", "br", "h1", "h2", "h3", "h4", "h5", "h6",
          "tr", "td", "th", "table", "figure", "figcaption", "blockquote", "header", "dd", "dt", "dl", "pre"}
_META = ("citation_title", "citation_author", "citation_publication_date", "citation_date", "dc.title", "dc.creator",
         "dc.date")


class _Html(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.main = 0
        self.blocks: list[str] = [""]
        self.main_blocks: list[str] = [""]
        self.meta: list[str] = []

    def _cut(self) -> None:
        for blocks in (self.blocks, self.main_blocks):
            if blocks[-1]:
                blocks.append("")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "meta":
            fields = dict(attrs)
            if (fields.get("name") or "").lower() in _META and fields.get("content"):
                self.meta.append(str(fields["content"]).strip())
        if tag in _SKIP:
            self.skip += 1
        if tag in ("main", "article"):
            self.main += 1
        if tag in _BLOCK:
            self._cut()

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP and self.skip:
            self.skip -= 1
        if tag in ("main", "article") and self.main:
            self.main -= 1
        if tag in _BLOCK:
            self._cut()

    def handle_data(self, data: str) -> None:
        if self.skip:
            return
        self.blocks[-1] += data
        if self.main:
            self.main_blocks[-1] += data


def _html_blocks(raw: bytes) -> tuple[list[str], list[str]]:
    """The text blocks of the article body (the main element when there is one) and the meta lines."""
    parser = _Html()
    parser.feed(raw.decode("utf-8", errors="replace"))
    parser.close()
    chosen = parser.main_blocks if any(b.strip() for b in parser.main_blocks) else parser.blocks
    blocks = [" ".join(block.split()) for block in chosen]
    return [block for block in blocks if block], parser.meta


# ---------------------------------------------------------------------------------------------- sentences

_DIGITS = re.compile(r"\d+")
_ABBREVIATIONS = {"al", "fig", "figs", "vs", "no", "nos", "eq", "eqs", "ref", "refs", "dr", "mr", "mrs", "ms", "prof",
                  "approx", "ca", "cf", "sec", "tab", "vol", "pp", "st", "inc", "ltd", "co", "viz", "resp", "ed",
                  "eds", "suppl", "ch"}
_DOTTED = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]")
_BOUNDARY = re.compile(r"([.!?][\"”’')\]]*)[ \t]+")
_OPENERS = "“\"‘'(["
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
_URL_LINE = re.compile(r"(?:https?://|doi:)\S+")
_PAGE_NUMBER = re.compile(r"\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?")


def _normal_line(line: str) -> str:
    return " ".join(_DIGITS.sub("#", line).split())


_EDGE = 2


def _edges(lines: list[str]) -> set[int]:
    """The indexes of the first and last lines of a page (blank lines left out of the count)."""
    filled = [i for i, text in enumerate(lines) if text.strip()]
    return set(filled[:_EDGE]) | set(filled[-_EDGE:])


def _repeated(pages: list[list[str]]) -> set[str]:
    """Edge lines (first and last of a page, digits ignored) that stand on most pages: running headers and footers.
    A link alone on a line is never one: each table has its own."""
    if len(pages) < 2:
        return set()
    need = max(2, -(-len(pages) * 3 // 5))
    counts: Counter[str] = Counter()
    for lines in pages:
        edge = _edges(lines)
        counts.update({_normal_line(text) for i, text in enumerate(lines) if i in edge
                       and not _URL_LINE.fullmatch(text.strip())})
    return {text for text, count in counts.items() if count >= need}


def _starts_sentence(text: str, at: int) -> bool:
    while at < len(text) and text[at] in _OPENERS:
        at += 1
    return at < len(text) and (text[at].isdigit() or text[at].isupper())


def _abbreviation(before: str) -> bool:
    words = before.split()
    token = words[-1].strip("([\"“'‘").rstrip(".") if words else ""
    return (token.lower() in _ABBREVIATIONS or len(token) == 1 and token.isalpha()
            or _DOTTED.fullmatch(token) is not None)


def _split(text: str) -> list[tuple[int, str]]:
    """(offset, sentence) of a text; a newline is a hard break."""
    out: list[tuple[int, str]] = []
    offset = 0
    for piece in text.split("\n"):
        start = 0
        for match in _BOUNDARY.finditer(piece):
            if not _starts_sentence(piece, match.end()):
                continue
            if match.group(1)[0] == "." and _abbreviation(piece[start:match.start()]):
                continue
            out.append((offset + start, piece[start:match.start() + len(match.group(1))]))
            start = match.end()
        out.append((offset + start, piece[start:]))
        offset += len(piece) + 1
    return [(at, " ".join(s.split())) for at, s in out if any(c.isalpha() for c in s)]


def _join_at(lines: list[str]) -> tuple[str, list[int]]:
    """Lines as one text and the offset of each line in it: hyphenated line ends are joined, a short line without a
    stop before a capital is a heading that ends a sentence (a newline)."""
    text, starts = "", []
    for line in lines:
        if not text:
            pass
        elif _FIELD.match(line):
            text += "\n"
        elif text.endswith("-") and len(text) > 1 and text[-2].isalpha() and (
                line[:1].islower() or (line[:1].isupper() and text[-2].isupper())):
            text = text[:-1]
        elif len(text) - text.rfind("\n") - 1 < 60 and text[-1] not in ".,;:!?)-]" and line[:1].isupper():
            text += "\n"
        else:
            text += " "
        starts.append(len(text))
        text += line
    return text, starts


def _join(lines: list[str]) -> str:
    return _join_at(lines)[0]


def _clean(line: str) -> str:
    for old, new in _LIGATURES.items():
        line = line.replace(old, new)
    return " ".join(line.split())


def _pdf_sentences(pages: tuple[Page, ...], table_words: dict[int, set[str]],
                   limits: PaperLimits = PaperLimits()) -> list[Sentence]:
    raw = [[_clean(line) for line in page.text.splitlines() if line.strip()] for page in pages]
    drop = _repeated(raw)
    kept: list[tuple[int, str]] = []
    for page, lines in zip(pages, raw, strict=True):
        words = table_words.get(page.number, set())
        edge = _edges(lines)
        for position, line in enumerate(lines):
            if ((position in edge and _normal_line(line) in drop) or _PAGE_NUMBER.fullmatch(line)
                    or _URL_LINE.fullmatch(line)):
                continue
            tokens = line.split()
            share = sum(token in words for token in tokens) / len(tokens) if tokens else 0
            if words and (share == 1 if len(tokens) <= 8 else share >= 0.9):
                continue
            kept.append((page.number, line))
    kept = kept[:_end_at([line for _, line in kept], limits)]
    text, starts = _join_at([line for _, line in kept])
    out = []
    # The page of a sentence is the page of the line it starts on.
    for at, sentence in _split(text):
        out.append(Sentence(sentence, kept[max(0, bisect.bisect_right(starts, at) - 1)][0]))
    return out


_DROP = re.compile(r"\bPMC?ID\b|(?:19|20)\d\d\s*;\s*\d+(?:\(\d+\))?\s*:\s*\d+", re.IGNORECASE)
_LINK = re.compile(r"https?://\S+|www\.\S+|doi:?\s*10\.\S+|\b10\.\d{4,9}/\S+", re.IGNORECASE)
# A line that starts a field of the front page ("Published: June 3, 2031") starts a sentence of its own.
_FIELD = re.compile(r"[A-Z][A-Za-z ]{2,24}:\s")


def _end_at(texts: list[str], limits: PaperLimits) -> int:
    """The index of the first text that is a heading of limits.end_headings in the last two thirds, else len(texts)."""
    headings = {" ".join(re.sub(r"[\d.:]+", " ", heading).split()).casefold() for heading in limits.end_headings}
    for at, text in enumerate(texts):
        if at >= len(texts) // 3 and " ".join(re.sub(r"[\d.:]+", " ", text).split()).casefold() in headings:
            return at
    return len(texts)


def _tidy(sentences: list[Sentence]) -> list[Sentence]:
    """The sentences without reference entries (a PMID, "2031;12:101-9"); a link or a DOI is cut out of a sentence
    and the sentence goes when fewer than three words are left."""
    out = []
    for item in sentences:
        if _DROP.search(item.text):
            continue
        text = " ".join(_LINK.sub(" ", item.text).split())
        if text != item.text and len(text.split()) < 3:
            continue
        out.append(Sentence(text, item.page) if text != item.text else item)
    return out


# ---------------------------------------------------------------------------------------------- tables

_CAPTION = re.compile(r"(?:Table|TABLE)\s+(\d+)\s*[.:]?\s*(.*)")
_CONTINUED = re.compile(r"\(?(?:continued|cont\.?)\)?\.?", re.IGNORECASE)
_TAIL_CONTINUED = re.compile(r"\s*\(\s*continued\s*\)\s*$", re.IGNORECASE)
_SEGMENT = re.compile(r"\S+(?: \S+)*")
_WIDE = 8
_INDEX = re.compile(r"(\d{1,4})")
# The code of a row of a checklist or an indicator table: letters with a dot or a hyphen and numbers ("K-3", "R-12",
# "T.2.1"), letters with a number ("B12"), or numbers with dots ("1.2.1"). A plain number is no code.
CODE = r"(?:[A-Za-z]{1,4}[-.]\d+(?:[.-]\d+)*|[A-Za-z]{1,4}\d+|\d+(?:\.\d+)+)"
# A line of a table that starts with such a code (capital letters only, a number with dots is a value).
_IDENT_LINE = re.compile(r"[A-Z]{1,4}[-.]\d+(?:[.-]\d+)*(?:\s|$)")
_INDEX_NAME = re.compile(r"(\d{1,4})\s+([A-ZÀ-ÖØ-Þ].*)")


@dataclass(frozen=True)
class _Seg:
    x0: int
    x1: int
    text: str

    @property
    def centre(self) -> float:
        return (self.x0 + self.x1) / 2


def _glued(first: _Seg, second: _Seg) -> bool:
    """A cell split by a double space inside a comparison or a bracket: "(>  20000)"."""
    return first.text.endswith(("(>", "(<", ">", "<", "(", "=")) or second.text.startswith(")")


def _segments(line: str) -> list[_Seg]:
    out: list[_Seg] = []
    for seg in _raw_segments(line):
        if out and _glued(out[-1], seg):
            out[-1] = _Seg(out[-1].x0, seg.x1, f"{out[-1].text} {seg.text}")
        else:
            out.append(seg)
    return out


def _raw_segments(line: str) -> list[_Seg]:
    """The cells of a layout line (text separated by two or more spaces); a run of plain numbers separated by single
    spaces is several cells."""
    out = []
    for match in _SEGMENT.finditer(line):
        text = match.group()
        tokens = text.split()
        if len(tokens) > 1 and all(_PLAIN.fullmatch(t.replace("−", "-")) for t in tokens):
            at = match.start()
            for token in tokens:
                begin = line.index(token, at)
                out.append(_Seg(begin, begin + len(token), token))
                at = begin + len(token)
        else:
            out.append(_Seg(match.start(), match.end(), text))
    return out


def _table_like(line: str) -> bool:
    segs = _segments(line)
    return len(segs) >= 2 and any(b.x0 - a.x1 >= _WIDE for a, b in zip(segs, segs[1:], strict=False))


def _ends(text: str) -> bool:
    text = text.rstrip()
    return text.endswith((".", "?", "!")) or _CONTINUED.fullmatch(text) is not None


@dataclass
class _Caption:
    number: int
    text: str
    first: int  # index of the first line after the caption


def _caption_at(lines: list[str], at: int) -> _Caption | None:
    match = _CAPTION.fullmatch(lines[at].strip())
    if match is None:
        return None
    parts, index = [match.group(2).strip()], at + 1
    while not _ends(parts[-1]) and index < len(lines) and index - at < 5 and not _table_like(lines[index]):
        parts.append(lines[index].strip())
        index += 1
    if not _ends(parts[-1]) and not (index < len(lines) and _table_like(lines[index])):
        return None
    if sum(_table_like(line) for line in lines[index:index + 12]) < 3:
        return None
    return _Caption(int(match.group(1)), _join([p for p in parts if p]), index)


@dataclass
class _Frag:
    number: int
    caption: str
    page: int
    header: list[str]
    grid: list[list[str]]
    notes: list[str]
    words: set[str]


def _cost(seg: _Seg, head: _Seg) -> float:
    gap = max(0, head.x0 - seg.x1, seg.x0 - head.x1)
    return gap * 4 + abs(seg.centre - head.centre)


def _assign(segs: list[_Seg], heads: list[_Seg]) -> list[int]:
    """The column of each segment: in order, each to its own column, at least total distance; more segments than
    columns go to the nearest column."""
    n, m = len(segs), len(heads)
    if n > m:
        return [min(range(m), key=lambda j: _cost(seg, heads[j])) for seg in segs]
    inf = float("inf")
    best = [[inf] * (m + 1) for _ in range(n + 1)]
    take = [[False] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        best[0][j] = 0.0
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            use = best[i - 1][j - 1] + _cost(segs[i - 1], heads[j - 1])
            skip = best[i][j - 1]
            take[i][j] = use <= skip
            best[i][j] = min(use, skip)
    cols, j = [], m
    for i in range(n, 0, -1):
        while not take[i][j]:
            j -= 1
        cols.append(j - 1)
        j -= 1
    return cols[::-1]


@dataclass
class _Line:
    cols: dict[int, str]
    x0: int
    blank: bool
    values: bool
    index: bool
    joined: bool  # closes the ranges of the line before
    unclosed: list[tuple[int, float]]
    # The line starts with an id of a requirement ("K-3 Minimum hook ...").
    ident: bool = False


def _unclosed(cols: dict[int, str], segs: list[_Seg], assigned: list[int]) -> list[tuple[int, float]]:
    return [(col, seg.centre) for seg, col in zip(segs, assigned, strict=True)
            if _OPEN_RANGE.fullmatch(seg.text.replace("−", "-"))]


def _glue(first: str, second: str) -> str:
    return first + second if first.endswith(("-", "–", "—")) else f"{first} {second}"


def _data_lines(raw: list[tuple[str, bool]], heads: list[_Seg]) -> list[_Line]:
    out: list[_Line] = []
    for text, blank in raw:
        segs = _segments(text)
        closers = [s for s in segs if _CLOSER.fullmatch(s.text.replace("−", "-"))]
        previous = out[-1] if out else None
        if closers and previous is not None and not blank and previous.unclosed \
                and len(closers) <= len(previous.unclosed):
            open_cells = list(previous.unclosed)
            line = _Line({}, segs[0].x0, False, False, False, True, [])
            texts = [s for s in segs if s not in closers]
            for seg, col in zip(texts, _assign(texts, heads) if texts else [], strict=True):
                line.cols[col] = (line.cols[col] + " " if col in line.cols else "") + seg.text
            for seg in closers:
                if len(closers) == len(open_cells):
                    col, _ = open_cells.pop(0)
                else:
                    col, centre = min(open_cells, key=lambda c: abs(c[1] - seg.centre))
                    open_cells.remove((col, centre))
                previous.cols[col] = _glue(previous.cols[col], seg.text)
            previous.unclosed = open_cells
            out.append(line)
            continue
        assigned = _assign(segs, heads)
        cols: dict[int, str] = {}
        for seg, col in zip(segs, assigned, strict=True):
            cols[col] = f"{cols[col]} {seg.text}" if col in cols else seg.text
        first = segs[0].text
        index = bool(_INDEX_NAME.fullmatch(first)) or (len(segs) > 1 and _INDEX.fullmatch(first) is not None)
        out.append(_Line(cols, segs[0].x0, blank, any(_is_value(s.text) for s in segs), index, False,
                         _unclosed(cols, segs, assigned), _IDENT_LINE.match(first) is not None))
    return out


def _header(region: list[tuple[str, bool]]) -> tuple[list[_Seg], list[str], int]:
    """The header cells with their labels, and the number of lines the header takes."""
    if not _table_like(region[0][0]):
        # No header line: the first line with cells gives their positions, without labels.
        first = _segments(next(line for line, _ in region if _table_like(line)))
        return first, [""] * len(first), 0
    first = _segments(region[0][0])
    labels = [s.text for s in first]
    heads = list(first)
    left = first[0].x0
    used = 1
    while used < len(region) and used < 3:
        segs = _segments(region[used][0])
        if (any(_is_value(s.text) or _INDEX.fullmatch(s.text) for s in segs)
                or segs[0].x0 <= left + 2 or region[used][1]):
            break
        for seg in segs:
            near = min(range(len(heads)), key=lambda j: _cost(seg, heads[j]))
            labels[near] = f"{labels[near]} {seg.text}"
            head = heads[near]
            heads[near] = _Seg(min(head.x0, seg.x0), max(head.x1, seg.x1), labels[near])
        used += 1
    return heads, labels, used


def _lowercase_wrap(text: str, previous: str) -> bool:
    return (text[:1].islower() or text[:1] in ")],"
            or previous.rstrip().endswith(("/", ",", "-", "(", " and", " of", "&")))


def _group_rows(lines: list[_Line], ncols: int) -> list[list[str]]:
    """The rows of a table as one text per column."""
    value_lines = [line for line in lines if line.values]
    numeric = len(value_lines) >= 2
    indexed = numeric and sum(line.index for line in lines) >= 3 \
        and sum(line.index for line in value_lines) >= 0.6 * len(value_lines)
    key = None if numeric else _key_column(lines)
    # A table of requirements: every line that starts with an id starts a row, the other lines continue it.
    by_id = sum(line.ident for line in lines) >= 2
    rows: list[dict[int, str]] = []
    first_x: list[int] = []
    for line in lines:
        start = True
        if line.joined:
            start = False
        elif by_id and rows:
            start = line.ident
        elif rows and not line.blank:
            if numeric and not line.values and not line.index:
                label_cols = [c for c in line.cols if c in rows[-1]]
                if indexed:
                    start = line.x0 < first_x[-1] - 2
                else:
                    start = not (label_cols and (
                        line.x0 > first_x[-1] + 2
                        or any(_lowercase_wrap(line.cols[c], rows[-1][c]) for c in label_cols)))
            elif not numeric and key is not None:
                start = key in line.cols
        if start or not rows:
            rows.append(dict(line.cols))
            first_x.append(line.x0)
        else:
            for col, text in line.cols.items():
                rows[-1][col] = f"{rows[-1][col]} {text}" if col in rows[-1] else text
    return [[row.get(c, "") for c in range(ncols)] for row in rows]


def _key_column(lines: list[_Line]) -> int | None:
    """In a table of words, the column of short codes that start each row (M.B.7, ZK.1, 12), or None."""
    counts: Counter[int] = Counter()
    for line in lines:
        for col, text in line.cols.items():
            if len(text.split()) == 1 and len(text) <= 12 and (any(c.isdigit() for c in text) or "." in text):
                counts[col] += 1
    if not counts or counts.most_common(1)[0][1] < 2:
        return None
    top = max(counts.values())
    return min(col for col, count in counts.items() if count == top)


def _page_lines(page: Page, drop: set[str]) -> list[tuple[str, bool]]:
    layout = page.layout.splitlines()
    edge = _edges(layout)
    out, blank = [], False
    for position, raw in enumerate(layout):
        # A "(Continued)" printed after the last row at the foot of a page is no cell.
        line = raw if _CAPTION.match(raw.strip()) else _TAIL_CONTINUED.sub("", raw)
        if not line.strip():
            blank = True
            continue
        if not (position in edge and _normal_line(line) in drop):
            out.append((line, blank))
        blank = False
    return out


def _page_fragments(page: Page, drop: set[str], limits: PaperLimits) -> list[_Frag]:
    lines = _page_lines(page, drop)
    texts = [line for line, _ in lines]
    out: list[_Frag] = []
    at = 0
    while at < len(lines):
        caption = _caption_at(texts, at)
        if caption is None:
            at += 1
            continue
        end, url = len(lines), False
        for index in range(caption.first, len(lines)):
            if _URL_LINE.fullmatch(texts[index].strip()):
                end, url = index, True
                break
            if _caption_at(texts, index) is not None:
                end = index
                break
        region = lines[caption.first:end]
        at = end + 1 if url else end
        if not any(_table_like(line) for line, _ in region):
            continue
        last = max(i for i, (line, _) in enumerate(region) if _table_like(line) or _CLOSER.search(line)
                   or any(_is_value(s.text) for s in _segments(line)))
        # Lines under the last row that are indented belong to it (a wrapped cell); the others are notes.
        left = min(s.x0 for line, _ in region[:last + 1] for s in _segments(line))
        while last + 1 < len(region) and (_segments(region[last + 1][0])[0].x0 > left + 1) and not region[last + 1][1]:
            last += 1
        notes = [line.strip() for line, _ in region[last + 1:]] if url else []
        region = region[:last + 1]
        heads, labels, used = _header(region)
        if len(labels) > limits.max_table_columns:
            continue
        grid = _group_rows(_data_lines(region[used:], heads), len(labels))
        words = {w for line, _ in region for w in line.split()}
        out.append(_Frag(caption.number, caption.text, page.number, labels, grid, notes, words))
    return out


def _build_table(frags: list[_Frag]) -> Table:
    first = frags[0]
    grid = [row for frag in frags for row in frag.grid]
    ncols = len(first.header)
    parsed = [[parse_cell(text) for text in row] for row in grid]

    def share(col: int, test: Callable[[str], bool]) -> float:
        cells = [row[col] for row in grid if row[col]]
        return sum(test(c) for c in cells) / len(cells) if cells else 0.0

    split_names = share(0, lambda c: _INDEX_NAME.fullmatch(c) is not None) >= 0.6
    # The number column is the first column, or the second when the first has blanks (a region printed once).
    index_col = None
    if not split_names and _index_column(grid, 0):
        index_col = 0
    elif not split_names and ncols > 1 and any(not row[0] for row in grid) and _index_column(grid, 1):
        index_col = 1
    first_value = next((c for c in range(ncols) if c != index_col and share(c, lambda t: _is_value(t)) >= 0.5), None)
    lead = [c for c in range(ncols) if c != index_col and (first_value is None or c < first_value)]
    # The label is the first leading column that is filled in every row; the columns before it, blank in some rows,
    # are groups (a region printed once for its rows); the leading columns after it are cells of text.
    blanks = [sum(not row[c] for row in grid) > 0.1 * len(grid) for c in lead]
    full = [c for c, blank in zip(lead, blanks, strict=True) if not blank]
    label_col = full[0] if full else (lead[-1] if lead else None)
    groups = [c for c in lead if label_col is not None and c < label_col]
    value_cols = [c for c in range(ncols) if c != index_col and first_value is not None and c >= first_value]
    cell_cols = [c for c in lead if label_col is not None and c > label_col] + value_cols
    rows, group = [], ""
    for row, cells in zip(grid, parsed, strict=True):
        index = row[index_col] if index_col is not None and row[index_col] else None
        label = row[label_col] if label_col is not None else ""
        row_cells = [cells[c] for c in cell_cols]
        if index is not None and _INDEX.fullmatch(index) is None:
            # A row of totals printed without a number: its name stands in the number column and its values are
            # packed to the left.
            packed = [cells[c] for c in range(index_col + 1, ncols) if row[c]]
            index, label = None, index
            if len(packed) == len(cell_cols):
                row_cells = packed
        if split_names and (match := _INDEX_NAME.fullmatch(label)):
            index, label = match.group(1), match.group(2)
        if groups:
            head = " ".join(row[c] for c in groups if row[c])
            group = head or group
        rows.append(Row(label, tuple(row_cells), index, group))
    header = first.header
    label_header = header[label_col] if label_col is not None else ""
    notes = " ".join(n for frag in frags for n in frag.notes)
    return Table(first.number, first.caption, first.page, tuple(header[c] for c in cell_cols), tuple(rows), notes,
                 label_header)


def _index_column(grid: list[list[str]], col: int) -> bool:
    values = [row[col] for row in grid if row[col]]
    numbers = [int(v) for v in values if _INDEX.fullmatch(v)]
    if len(numbers) < 3 or len(numbers) < len(values) - 1:
        return False
    return all(a < b for a, b in zip(numbers, numbers[1:], strict=False))


def _tables(pages: tuple[Page, ...], limits: PaperLimits) -> tuple[list[Table], dict[int, set[str]]]:
    drop = _repeated([[line for line in page.layout.splitlines() if line.strip()] for page in pages])
    groups: list[list[_Frag]] = []
    words: dict[int, set[str]] = {}
    for page in pages:
        for frag in _page_fragments(page, drop, limits):
            words.setdefault(frag.page, set()).update(frag.words)
            last = groups[-1][-1] if groups else None
            if last is not None and frag.number == last.number and len(frag.header) == len(last.header) \
                    and (_CONTINUED.fullmatch(frag.caption) or frag.caption == last.caption):
                groups[-1].append(frag)
            else:
                groups.append([frag])
    return [_build_table(group) for group in groups], words


# ---------------------------------------------------------------------------------------------- cache

def _cache_path(cache_dir: Path | None, sha256: str, limits: PaperLimits = PaperLimits()) -> Path | None:
    """The cache file of a source: its hash and a hash of the limits and word lists that change the parse."""
    if cache_dir is None or not _SHA256.fullmatch(sha256):
        return None
    key = hashlib.sha256(json.dumps(asdict(limits), sort_keys=True).encode()).hexdigest()[:12]
    return cache_dir / _CACHE_FOLDER / f"{sha256}-{key}.json"


def _from_json(source: Source, data: dict) -> Paper:
    if data["version"] != _CACHE_VERSION:
        raise ValueError("version")
    tables = tuple(
        Table(t["number"], t["caption"], t["page"], tuple(t["columns"]),
              tuple(Row(r["label"], tuple(Cell(**c) for c in r["cells"]), r["index"], r["group"]) for r in t["rows"]),
              t["notes"], t["label_header"])
        for t in data["tables"])
    return Paper(source, tuple(Page(**p) for p in data["pages"]), tuple(Sentence(**s) for s in data["sentences"]),
                 tables, data["front"])


def _read_cache(path: Path | None, source: Source) -> Paper | None:
    if path is None:
        return None
    try:
        return _from_json(source, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _write_cache(path: Path | None, paper: Paper) -> None:
    if path is None:
        return
    data = {"version": _CACHE_VERSION, "pages": [asdict(p) for p in paper.pages],
            "sentences": [asdict(s) for s in paper.sentences], "tables": [asdict(t) for t in paper.tables],
            "front": paper.front}
    # Written whole and renamed, so a reader never sees half a file; a cache that cannot be written is no error.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    except OSError:
        return
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False)
        os.replace(name, path)
    except OSError:
        with contextlib.suppress(OSError):
            Path(name).unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------- entry points

def _html_text(path: Path, limits: PaperLimits) -> tuple[list[str], list[str]]:
    try:
        blocks, meta = _html_blocks(path.read_bytes())
    except OSError:
        raise PaperError("unreadable", f"{path.name} cannot be read.") from None
    if sum(len(b) for b in blocks) > limits.max_text_chars:
        raise PaperError("too_large", f"{path.name} has more than {limits.max_text_chars} characters.")
    if not blocks:
        raise PaperError("empty", f"{path.name} has no text.")
    return blocks, meta


def _html_front(blocks: list[str], meta: list[str], limits: PaperLimits) -> str:
    return "\n".join([*meta, " ".join(blocks)[:limits.front_chars]])


def read_front(source: Source, data_dir: Path, limits: PaperLimits) -> str:
    """The front text of an article, read cheaply: the first page of a PDF, the start of an HTML text."""
    path, kind = _file(source, data_dir, limits)
    if kind == "pdf":
        return _pdf_pages(path, limits, True)[0].text
    blocks, meta = _html_text(path, limits)
    return _html_front(blocks, meta, limits)


def open_paper(source: Source, data_dir: Path, limits: PaperLimits, cache_dir: Path | None) -> Paper:
    """The whole article: pages, sentences, tables (PDF only) and front text; cached as JSON under
    cache_dir/articles/<sha256>.json."""
    path, kind = _file(source, data_dir, limits)
    cache = _cache_path(cache_dir, source.sha256, limits)
    if (cached := _read_cache(cache, source)) is not None:
        return cached
    if kind == "pdf":
        pages = tuple(_pdf_pages(path, limits, False))
        tables, words = _tables(pages, limits)
        paper = Paper(source, pages, tuple(_tidy(_pdf_sentences(pages, words, limits))), tuple(tables),
                      pages[0].text)
    else:
        blocks, meta = _html_text(path, limits)
        found = [Sentence(text, 0) for block in blocks for _, text in _split(_clean(block))]
        sentences = tuple(_tidy(found[:_end_at([item.text for item in found], limits)]))
        paper = Paper(source, (), sentences, (), _html_front(blocks, meta, limits))
    _write_cache(cache, paper)
    return paper
