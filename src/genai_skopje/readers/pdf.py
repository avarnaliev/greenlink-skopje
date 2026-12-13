"""PDF documents with a text layer, read with pypdf 7.1.1 (BSD-3-Clause, pure Python) (#670, 19.11.2026).

A page is a piece cited as "page N" when its text fits in max_chunk_chars; a longer page is cut between lines into
pieces cited as "page N, line L" or "page N, lines A-B", and a single line longer than that is cut inside it but
keeps its line number. The lines of a page are its extracted text lines, stripped, without blank lines and NUL
characters, counted from 1. A page without text gives no piece; the pages keep their numbers.

pypdf never writes to the standard output or error, never warns and never logs while it reads here: its log is held
in this module for the time of a call.
"""

import contextlib
import io
import logging
import math
import re
import threading
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import DependencyError, FileNotDecryptedError, LimitReachedError, WrongPasswordError

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Locator, Page, PageLine, PageLines, PageTable, PageTableRow
from genai_skopje.readers import Input, Piece, ReadError, ReaderSpec
from genai_skopje.readers.ocr import ocr_scanned_pages
from genai_skopje.readers.text import Locate, Packer

_LOGGER = "pypdf"
# pypdf reports a stream it cannot decompress only in this log, and goes on with what it could decode.
_DECODING_LOGGER = "pypdf.filters"
# pypdf raises LimitReachedError for a cycle in the document and an impossible CID width range too; their messages
# start so, and they are damage, not size (#670, review 1, 19.11.2026).
_DAMAGE_LIMITS = ("Detected cycle", "Detected cyclic", "Detected loop", "Invalid CID width range")
_ENCRYPTED = "is encrypted."
_STRUCTURE_LIMIT = "exceeds a PDF structure or decompression limit."
_OPTIONAL_PACKAGE = "uses a PDF feature that requires an optional package."
_NOT_READ = "uses a PDF feature that pypdf does not read."
_CANNOT_READ = "cannot be read as a PDF document."
# The standard streams, the warning filters and the pypdf logger are global: one PDF is read at a time (review 1,
# 19.11.2026).
_LOCK = threading.Lock()


class _Problems(logging.Handler):
    """Counts the decoding problems pypdf logs; it writes nothing anywhere."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.decoding = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.decoding += record.name == _DECODING_LOGGER


@contextlib.contextmanager
def _quiet_pypdf() -> Iterator[_Problems]:
    """No warning, no log record and nothing on the standard output or error from pypdf; its logger only counts
    the decoding problems and is restored after."""
    logger = logging.getLogger(_LOGGER)
    saved = logger.level, logger.propagate, logger.handlers[:]
    problems = _Problems()
    logger.setLevel(logging.WARNING)
    logger.propagate, logger.handlers = False, [problems]
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            yield problems
    finally:
        logger.setLevel(saved[0])
        logger.propagate, logger.handlers = saved[1], saved[2]


def _read_error(name: str, error: Exception) -> ReadError:
    """The ReadError of a pypdf failure; never its text, which may quote the document."""
    if isinstance(error, LimitReachedError):
        if str(error).startswith(_DAMAGE_LIMITS):
            return ReadError("damaged", f"{name} {_CANNOT_READ}")
        return ReadError("too_large", f"{name} {_STRUCTURE_LIMIT}")
    if isinstance(error, MemoryError):
        return ReadError("too_large", f"{name} {_STRUCTURE_LIMIT}")
    if isinstance(error, (FileNotDecryptedError, WrongPasswordError)):
        return ReadError("unsupported", f"{name} {_ENCRYPTED}")
    if isinstance(error, DependencyError):
        return ReadError("unsupported", f"{name} {_OPTIONAL_PACKAGE}")
    if isinstance(error, NotImplementedError):
        return ReadError("unsupported", f"{name} {_NOT_READ}")
    return ReadError("damaged", f"{name} {_CANNOT_READ}")


def _call_pypdf[T](name: str, call: Callable[[], T]) -> T:
    """The result of one call into pypdf; any failure inside it is a ReadError (review 1, 19.11.2026). Only pypdf is
    called here: a failure of this module's own code is never wrapped."""
    try:
        return call()
    except Exception as error:
        raise _read_error(name, error) from None


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.replace("\x00", "").splitlines() if line.strip()]


def _extract_pages(inp: Input, settings: ReaderSettings) -> list[list[str]]:
    """The lines of each page, in page order; a ReadError when the document cannot be read whole."""
    if inp.size > settings.max_pdf_bytes:
        raise ReadError("too_large", f"{inp.name} is larger than {settings.max_pdf_bytes} bytes.")
    with _LOCK, _quiet_pypdf() as problems, inp.open() as handle:
        pages, total = _pages(inp, _call_pypdf(inp.name, lambda: PdfReader(handle, strict=False)), settings)
    # Scanned pages are read by OCR when it is configured and pypdf decoded the whole document (round 013).
    if settings.ocr_models_dir and not problems.decoding:
        pages, total = ocr_scanned_pages(inp, pages, total, settings)
    if total == 0:
        # A stream that would not decompress is damage; a document that decodes cleanly to no text is a scan.
        if problems.decoding:
            raise ReadError("damaged", f"{inp.name} {_CANNOT_READ}")
        raise ReadError("unsupported", f"{inp.name} has no text layer; OCR is required.")
    return pages


def _pages(inp: Input, reader: PdfReader, settings: ReaderSettings) -> tuple[list[list[str]], int]:
    if _call_pypdf(inp.name, lambda: reader.is_encrypted):
        # No password is tried, not even the empty one (decision of 19.11.2026).
        raise ReadError("unsupported", f"{inp.name} {_ENCRYPTED}")
    page_count = _call_pypdf(inp.name, lambda: len(reader.pages))
    if page_count == 0:
        raise ReadError("damaged", f"{inp.name} has no pages.")
    if page_count > settings.max_pdf_pages:
        raise ReadError("too_large", f"{inp.name} has more than {settings.max_pdf_pages} pages.")
    pages, total = [], 0
    for index in range(page_count):
        lines = _lines(_call_pypdf(inp.name, lambda: reader.pages[index].extract_text()))
        total += len("\n".join(lines))
        if total > settings.max_pdf_text_chars:
            raise ReadError("too_large", f"{inp.name} has more than {settings.max_pdf_text_chars} characters of text.")
        pages.append(lines)
    return pages, total


def _page_locate(page: int) -> Locate:
    return lambda first, last: PageLine(page, first) if first == last else PageLines(page, first, last)


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    for number, lines in enumerate(_extract_pages(inp, settings), start=1):
        if not lines:
            continue
        whole = "\n".join(lines)
        if len(whole) <= settings.max_chunk_chars:
            yield Piece(Page(number), whole)
            continue
        packer = Packer(settings.max_chunk_chars, _page_locate(number))
        for line_number, line in enumerate(lines, start=1):
            yield from packer.add(line_number, line)
        yield from packer.flush()


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    # The document is read first, so a damaged, encrypted or oversized one is a ReadError for any locator.
    pages = _extract_pages(inp, settings)
    match locator:
        case Page(page):
            page, first, last = page, 1, None
        case PageLine(page, line):
            page, first, last = page, line, line
        case PageLines(page, first, last):
            pass
        case PageTable(page, table_no):
            for tbl in extract_pdf_tables(inp, settings):
                if tbl.page == page and tbl.table == table_no:
                    lines_out = [" | ".join(tbl.headers), *(" | ".join(r) for r in tbl.rows)]
                    return "\n".join(lines_out)[:settings.max_chunk_chars]
            return None
        case PageTableRow(page, table_no, row_no):
            for tbl in extract_pdf_tables(inp, settings):
                if tbl.page == page and tbl.table == table_no:
                    if 1 <= row_no <= len(tbl.rows):
                        return " | ".join(tbl.rows[row_no - 1])[:settings.max_chunk_chars]
                    return None
            return None
        case _:
            return None
    if not 1 <= page <= len(pages):
        return None
    lines = pages[page - 1]
    last = len(lines) if last is None else last
    # A page without text has no line, so it has no place either.
    if not 1 <= first <= last <= len(lines):
        return None
    return "\n".join(lines[first - 1:last])[:settings.max_chunk_chars]


_LAYOUT_SEG_RE = re.compile(r"\S+(?: \S+)*")


@dataclass(frozen=True)
class PdfTable:
    page: int
    table: int
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


def _has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _number_type(cell: str) -> str | None:
    """The SQL type the store gives a table cell that is a number, or None for any other cell."""
    from genai_skopje.sql.store import _ColAnalyzer, _parse_grid_cell

    probe = _ColAnalyzer()
    probe.feed(_parse_grid_cell(cell)[0])
    return None if probe.failed or probe.non_empty != 1 else probe.finish()[0]


def _parse_block_grid(
    block_segs: list[list[tuple[int, int, str]]], settings: ReaderSettings,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]] | None:
    spans = sorted((s, e) for segs in block_segs for s, e, _ in segs)
    bands: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        bs, be = bands[-1]
        if s <= be:
            bands[-1] = (bs, max(be, e))
        else:
            bands.append((s, e))
    k = len(bands)
    if k > settings.pdf_table_max_columns:
        return None
    grid: list[tuple[str, ...]] = []
    for segs in block_segs:
        cells = [""] * k
        for s, e, txt in segs:
            col_idx = next(idx for idx, (bs, be) in enumerate(bands) if bs <= s and e <= be)
            if cells[col_idx] != "":
                return None
            cells[col_idx] = txt
        grid.append(tuple(cells))
    min_pop = max(2, math.ceil(settings.pdf_table_min_filled_share * k))
    pop_counts = [sum(1 for c in row if c) for row in grid]
    if pop_counts[0] < min_pop or \
            sum(1 for p in pop_counts if p >= min_pop) < math.ceil(settings.pdf_table_min_full_rows_share * len(grid)):
        return None
    max_words = settings.pdf_table_max_value_words
    numeric_cols = [
        j for j in range(k)
        if (col_vals := [r[j] for r in grid[1:] if r[j]])
        and sum(1 for val in col_vals if _has_digit(val) and len(val.split()) <= max_words) * 2 >= len(col_vals)
    ]
    full_short_matrix = all(c != "" and len(c.split()) <= max_words for r in grid for c in r)
    if not (numeric_cols or full_short_matrix):
        return None
    # A first row whose numbers are all whole, such as years, is the header as in b1336eb. One with another number is a
    # header only over text: a cell that is no number over a column of numbers, or a table without such a column; else
    # every row is data (decision of 25.11.2026).
    first_types = [_number_type(cell) for cell in grid[0]]
    if any(sql_type not in (None, "INTEGER") for sql_type in first_types):
        number_cols = [
            j for j in range(k)
            if (col_vals := [r[j] for r in grid[1:] if r[j]])
            and sum(1 for val in col_vals if _number_type(val) is not None) * 2 >= len(col_vals)
        ]
        if number_cols and not any(grid[0][j] and first_types[j] is None for j in number_cols):
            return tuple(f"col_{j + 1}" for j in range(k)), tuple(grid)
    headers = tuple(h if h else f"col_{j + 1}" for j, h in enumerate(grid[0]))
    return headers, tuple(grid[1:])


def _is_bullet_list(lines: list[str], bullets: tuple[str, ...]) -> bool:
    """A block is a bullet list when every line starts with a bullet mark and the first character after it and its
    spaces is a letter. A dash cell or a sign before a number never makes one (decision of 25.11.2026)."""
    return all(
        any(line.startswith(bullet) and line[len(bullet):].lstrip()[:1].isalpha() for bullet in bullets)
        for line in lines
    )


def _extract_page_tables(page_num: int, layout_text: str, settings: ReaderSettings) -> list[PdfTable]:
    entries: list[tuple[int, str, list[tuple[int, int, str]]]] = []
    blank_before = 0
    for raw_line in layout_text.replace("\x00", "").splitlines():
        rline = raw_line.rstrip()
        if not rline.strip():
            blank_before += 1
            continue
        segs = [(m.start(), m.end(), m.group(0)) for m in _LAYOUT_SEG_RE.finditer(rline)]
        entries.append((blank_before, rline.strip(), segs))
        blank_before = 0

    tables: list[PdfTable] = []
    max_chars = settings.pdf_table_max_cell_chars
    idx = 0
    n = len(entries)
    while idx < n:
        _, _, segs0 = entries[idx]
        if len(segs0) < 2 or any(len(t) > max_chars for _, _, t in segs0):
            idx += 1
            continue
        run_start = idx
        run_segs = [segs0]
        idx += 1
        while idx < n:
            b_gap, _, segs_i = entries[idx]
            if b_gap >= 2 or len(segs_i) < 2 or any(len(t) > max_chars for _, _, t in segs_i):
                break
            run_segs.append(segs_i)
            idx += 1
        # A bullet list is never a table (round 019b, 25.11.2026).
        if len(run_segs) >= settings.pdf_table_min_rows and \
                not _is_bullet_list([text for _, text, _ in entries[run_start:idx]], settings.pdf_table_bullets):
            parsed = _parse_block_grid(run_segs, settings)
            if parsed is not None:
                headers, rows = parsed
                title = ""
                if run_start > 0 and entries[run_start][0] <= 2:
                    _, prev_txt, prev_segs = entries[run_start - 1]
                    if len(prev_segs) == 1 and len(prev_txt) <= settings.pdf_table_max_title_chars:
                        title = prev_txt
                tables.append(PdfTable(page_num, len(tables) + 1, title, headers, rows))
    return tables


def extract_pdf_tables(inp: Input, settings: ReaderSettings) -> list[PdfTable]:
    """Conservatively extracts strictly column-aligned tables from PDF layout text."""
    if inp.size > settings.max_pdf_bytes:
        raise ReadError("too_large", f"{inp.name} is larger than {settings.max_pdf_bytes} bytes.")
    with _LOCK, _quiet_pypdf() as problems, inp.open() as handle:
        reader = _call_pypdf(inp.name, lambda: PdfReader(handle, strict=False))
        if _call_pypdf(inp.name, lambda: reader.is_encrypted):
            raise ReadError("unsupported", f"{inp.name} {_ENCRYPTED}")
        page_count = _call_pypdf(inp.name, lambda: len(reader.pages))
        if page_count == 0:
            raise ReadError("damaged", f"{inp.name} has no pages.")
        if page_count > settings.max_pdf_pages:
            raise ReadError("too_large", f"{inp.name} has more than {settings.max_pdf_pages} pages.")
        layout_pages: list[str] = []
        total = 0
        for index in range(page_count):
            raw = _call_pypdf(inp.name, lambda i=index: reader.pages[i].extract_text(extraction_mode="layout"))
            total += len("\n".join(_lines(raw)))
            if total > settings.max_pdf_text_chars:
                raise ReadError("too_large", f"{inp.name} has more than {settings.max_pdf_text_chars} characters of text.")
            layout_pages.append(raw)
    if total == 0:
        if problems.decoding:
            raise ReadError("damaged", f"{inp.name} {_CANNOT_READ}")
        return []
    out: list[PdfTable] = []
    for page_num, layout_text in enumerate(layout_pages, start=1):
        out.extend(_extract_page_tables(page_num, layout_text, settings))
    return out


PDF = ReaderSpec("pdf", 1, _read, _resolve, None)
