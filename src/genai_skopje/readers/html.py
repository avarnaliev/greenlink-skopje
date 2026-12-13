"""Streamed HTML reader using the standard library `html.parser` (#653, 18.11.2026).

Drops <script>, <style>, <noscript>, <template>, <svg>, comments and doctype text; tracks 1-based source line numbers
after CRLF/CR normalization and emits Section/Line/Lines pieces within max_chunk_chars.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Line, Lines, Locator, Section, TableCell, TableHeader, TableRow
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.encoding import detect_html_encoding, text_blocks
from genai_skopje.readers.text import Locate, lines_locator, section_locate

_VOID = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
})
_SKIP = frozenset({"script", "style", "noscript", "template", "svg"})
_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_BLOCKS = frozenset({
    "address", "article", "aside", "blockquote", "caption", "dd", "details", "div", "dt", "figcaption", "figure",
    "footer", "header", "li", "main", "nav", "option", "p", "pre", "section", "summary", "title",
})
_LIST_CONTAINERS = frozenset({"ul", "ol", "menu"})
_TABLE_SECTIONS = frozenset({"table", "thead", "tbody", "tfoot"})
_SELECT_CONTAINERS = frozenset({"select", "datalist", "optgroup"})
_RUBY_CONTAINERS = frozenset({"ruby", "rtc"})
_P_CLOSERS = frozenset({
    "address", "article", "aside", "blockquote", "details", "div", "dl", "fieldset", "figcaption", "figure", "footer",
    "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "main", "menu", "nav", "ol", "p", "pre",
    "search", "section", "table", "ul",
})
_P_BARRIERS = frozenset({
    "html", "body", "div", "td", "th", "caption", "li", "dd", "dt", "blockquote", "article", "aside", "details",
    "dialog", "fieldset", "figcaption", "figure", "footer", "form", "header", "main", "nav", "section", "template",
    "applet", "button", "marquee", "object",
})
_IMPLICIT_CLOSE: dict[str, tuple[tuple[str, ...], frozenset[str]]] = {
    **{tag: (("p",), _P_BARRIERS) for tag in _P_CLOSERS},
    "li": (("li",), _LIST_CONTAINERS),
    "dt": (("dt", "dd"), frozenset({"dl"})),
    "dd": (("dt", "dd"), frozenset({"dl"})),
    "option": (("option",), _SELECT_CONTAINERS),
    "optgroup": (("option", "optgroup"), frozenset({"select"})),
    "rt": (("rt", "rp"), _RUBY_CONTAINERS),
    "rp": (("rt", "rp"), _RUBY_CONTAINERS),
    "td": (("td", "th"), frozenset({"tr"})),
    "th": (("td", "th"), frozenset({"tr"})),
    "tr": (("td", "th", "tr"), _TABLE_SECTIONS),
    "thead": (("td", "th", "tr", "thead", "tbody", "tfoot"), frozenset({"table"})),
    "tbody": (("td", "th", "tr", "thead", "tbody", "tfoot"), frozenset({"table"})),
    "tfoot": (("td", "th", "tr", "thead", "tbody", "tfoot"), frozenset({"table"})),
}
# Only the table extraction, on with the HTML tables, closes an open <caption> at a row or a section and takes it for
# the title; the passages stay as before round 019 (round 019b, 25.11.2026).
_IMPLICIT_CLOSE_TABLES = {
    **_IMPLICIT_CLOSE,
    **{tag: ((*targets, "caption"), barrier) for tag, (targets, barrier) in _IMPLICIT_CLOSE.items()
       if tag in ("tr", "thead", "tbody", "tfoot")},
}
_SPACES = re.compile(r"[ \t\r\n]+")
_PRE_LEAD = re.compile(r"^(?:[ \t]*\n)+")
_FOOTNOTE_SUFFIX_RE = re.compile(r"(?:\s*(?:\[[^\]]{1,20}\]|\*{1,3}|[†‡¹²³⁴⁵⁶⁷⁸⁹⁰]))+$")
_SINGLE_FOOTNOTE_RE = re.compile(r"\[[^\]]{1,20}\]|\*{1,3}|[†‡¹²³⁴⁵⁶⁷⁸⁹⁰]")
# A star, a dagger, or one digit from 1 to 9 in brackets (decision of 25.11.2026) after the text of a header.
_HEADER_MARK_RE = re.compile(r"\s*(\*{1,3}|[†‡]|\[[1-9]\])$")
_SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"
# One to three superscripts right after a letter or a digit that is not itself a superscript.
_HEADER_SUPERSCRIPT_RE = re.compile(rf"(?<=[^\W_{_SUPERSCRIPTS}])[{_SUPERSCRIPTS}]{{1,3}}$")
_UNIT_POWERS = frozenset({"²", "³"})
_COL_INDEX_RE = re.compile(r"col_([1-9]\d*)", re.IGNORECASE)


@dataclass(frozen=True)
class HtmlTable:
    index: int
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


def strip_header_footnotes(header: str) -> tuple[str, tuple[str, ...]]:
    """Separates trailing footnote marks from a column header: `*`, `†` or `‡`, one digit from 1 to 9 in brackets
    (`Revenue [1]`), or one to three superscripts right after a number or a word (`Population 2021¹`). Units stay in
    the name: one letter in brackets (`Length [m]`), `[m2]`, `[ha]`, `[%]`, `(%)`, a bracketed year and the power of a
    unit (`m²`, `m³`) are no footnotes (round 019b, 25.11.2026)."""
    base, marks = header.strip(), []
    while True:
        star = _HEADER_MARK_RE.search(base)
        if star is not None and star.start() > 0:
            marks.append(star.group(1))
            base = base[:star.start()]
            continue
        sup = _HEADER_SUPERSCRIPT_RE.search(base)
        if sup is None or (sup.group(0) in _UNIT_POWERS and base[sup.start() - 1].isalpha()):
            break
        marks.append(sup.group(0))
        base = base[:sup.start()]
    return base, tuple(reversed(marks))


def strip_value_footnotes(value: str) -> tuple[str, tuple[str, ...]]:
    """Separates trailing footnote markers (`[1]`, `*`, `†`, superscripts) from a table value such as `1,250 [a]`."""
    trimmed = value.strip()
    match = _FOOTNOTE_SUFFIX_RE.search(trimmed)
    if match is not None:
        base = trimmed[:match.start()].strip()
        if base:
            return base, tuple(_SINGLE_FOOTNOTE_RE.findall(match.group(0)))
    return trimmed, ()


def _parse_span_attr(raw: str | None, *, allow_zero: bool) -> int:
    if raw is None:
        return 1
    try:
        val = int(raw.strip())
    except ValueError:
        return 1
    if allow_zero and val == 0:
        return 0
    return val if val >= 1 else 1


@dataclass(frozen=True)
class _Span:
    first: int
    last: int
    text: str
    section: str | None
    section_id: int = 0
    is_heading: bool = False


@dataclass
class _TableState:
    open_order: int = 0
    heading_before: str = ""
    caption: str = ""
    headers: list[str] | None = None
    in_header_section: bool = False
    in_explicit_section: bool = False
    section_seq: int = 0
    cells: list[tuple[bool, str]] = field(default_factory=list)
    raw_row_cells: list[tuple[bool, str, int, int]] = field(default_factory=list)
    raw_rows: list[tuple[bool, int, list[tuple[bool, str, int, int]]]] = field(default_factory=list)
    row_first: int | None = None
    row_last: int = 0
    # A table over a limit is no table: its cells are no longer kept, and only it is left out (round 019b, 25.11.2026).
    too_large: bool = False
    # Preserves an enclosing outer table cell if a nested <table> starts inside <td>/<th>.
    saved_cell: tuple[bool | None, int, int, list[str], int | None, int] | None = None


class _HtmlExtractor(HTMLParser):
    def __init__(self, name: str, max_depth: int, *, table_limits: ReaderSettings | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self.name = name
        self.max_depth = max_depth
        self.table_limits = table_limits
        self.stack: list[str] = []
        self.spans: list[_Span] = []
        self.tables: list[_TableState] = []
        self.extracted_tables: list[tuple[int, HtmlTable]] = []
        self._table_seq = 0
        self.section: str | None = None
        self.section_id = 0
        self._heading_tag: str | None = None
        self._buf: list[str] = []
        self._first: int | None = None
        self._last = 0
        self._cell_is_th: bool | None = None
        self._cell_colspan = 1
        self._cell_rowspan = 1
        self._in_title = False
        self._pending = False

    def _check_depth(self) -> None:
        if len(self.stack) + 1 > self.max_depth:
            raise ReadError("damaged", f"{self.name} is nested deeper than {self.max_depth} levels.")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        self._auto_close(tag)
        self._check_depth()
        if tag == "br" and not self._skipping():
            self._flush_inline()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        self._auto_close(tag)
        self._check_depth()
        if tag in _VOID:
            if tag == "br" and not self._skipping():
                self._flush_inline()
            return
        if tag in _SKIP or self._skipping():
            self.stack.append(tag)
            return
        if tag == "title":
            self.stack.append(tag)
            self._in_title = True
            self._reset_buf()
            return
        if tag == "table":
            saved = None
            if self._cell_is_th is not None:
                saved = (
                    self._cell_is_th, self._cell_colspan, self._cell_rowspan,
                    self._buf, self._first, self._last,
                )
                self._cell_is_th = None
                self._cell_colspan = 1
                self._cell_rowspan = 1
                self._reset_buf()
            else:
                self._flush_inline()
            self._table_seq += 1
            self.tables.append(_TableState(
                open_order=self._table_seq,
                heading_before=self.section or "",
                saved_cell=saved,
            ))
        elif tag in ("thead", "tbody", "tfoot") and self.tables:
            t = self.tables[-1]
            t.in_header_section = tag == "thead"
            t.section_seq += 1
            t.in_explicit_section = True
        elif tag == "tr" and self.tables:
            t = self.tables[-1]
            t.cells = []
            t.raw_row_cells = []
            t.row_first = None
            t.row_last = 0
        elif tag in ("td", "th") and self.tables:
            attr_map = {k.lower(): v for k, v in attrs if k}
            colspan = _parse_span_attr(attr_map.get("colspan"), allow_zero=False)
            rowspan = _parse_span_attr(attr_map.get("rowspan"), allow_zero=True)
            limits = self.table_limits
            if limits is not None and (colspan > limits.max_repeated_columns or rowspan > limits.max_repeated_rows):
                self._drop_table(self.tables[-1])
            self._cell_is_th = tag == "th"
            self._cell_colspan = colspan
            self._cell_rowspan = rowspan
            self._reset_buf()
        elif tag in _HEADINGS:
            self._flush_inline()
            self._heading_tag = tag
        elif tag in _BLOCKS:
            self._flush_inline()
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag not in self.stack:
            return
        while True:
            top = self.stack[-1]
            self._close_one(top)
            self.stack.pop()
            if top == tag:
                break

    def _close_one(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
            self._reset_buf()
            return
        if self._skipping():
            return
        if tag == self._heading_tag:
            first, last, text = self._take_text(collapse=True)
            self._heading_tag = None
            if text:
                self.section_id += 1
                self.section = text
                self.spans.append(_Span(first, last, text, text, self.section_id, is_heading=True))
            return
        if tag in ("td", "th") and self.tables:
            self._close_cell()
        elif tag == "tr" and self.tables:
            self._close_row()
        elif tag in ("thead", "tbody", "tfoot") and self.tables:
            t = self.tables[-1]
            if tag == "thead":
                t.in_header_section = False
            t.section_seq += 1
            t.in_explicit_section = False
        elif tag == "caption" and self.tables and self.table_limits is not None:
            first, last, text = self._take_text(collapse="pre" not in self.stack)
            if text:
                self.tables[-1].caption = self.tables[-1].caption or text
                self.spans.append(_Span(first, last, text, self.section, self.section_id))
        elif tag == "table" and self.tables:
            closed = self.tables.pop()
            if closed.saved_cell is not None:
                (
                    self._cell_is_th, self._cell_colspan, self._cell_rowspan,
                    self._buf, self._first, self._last,
                ) = closed.saved_cell
            if self.table_limits is not None:
                built = self._finalize_table(closed)
                if built is not None:
                    self.extracted_tables.append((closed.open_order, built))
        elif tag in _BLOCKS:
            self._flush_inline()

    def handle_data(self, data: str) -> None:
        if self._skipping() or self._in_title:
            return
        if not data.strip():
            if self._buf:
                self._buf.append(data)
            elif "pre" in self.stack and (tail := data.rsplit("\n", 1)[-1]):
                self._buf.append(tail)
            return
        self._pending = True
        self._buf.append(data)

    def updatepos(self, i: int, j: int) -> int:
        start = self.getpos()[0]
        pos = super().updatepos(i, j)
        if not self._pending:
            return pos
        self._pending = False
        lines = self.rawdata[i:j].split("\n")
        first = next(idx for idx, s in enumerate(lines) if unescape(s).strip())
        last = next(idx for idx in range(len(lines) - 1, -1, -1) if unescape(lines[idx]).strip())
        if self._first is None:
            self._first = start + first
        self._last = max(self._last, start + last)
        return pos

    def finish(self) -> None:
        self.close()
        while self.stack:
            self._close_one(self.stack[-1])
            self.stack.pop()
        self._flush_inline()

    def _skipping(self) -> bool:
        return any(tag in _SKIP for tag in self.stack)

    def _auto_close(self, tag: str) -> None:
        rules = _IMPLICIT_CLOSE if self.table_limits is None else _IMPLICIT_CLOSE_TABLES
        if rule := rules.get(tag):
            self._pop_to(*rule)

    def _pop_to(self, targets: tuple[str, ...], barrier: frozenset[str]) -> None:
        cut = None
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i] in barrier:
                break
            if self.stack[i] in targets:
                cut = i
        if cut is not None:
            while len(self.stack) > cut:
                self._close_one(self.stack[-1])
                self.stack.pop()

    def _reset_buf(self) -> None:
        self._buf, self._first, self._last = [], None, 0

    def _take_text(self, *, collapse: bool) -> tuple[int, int, str]:
        raw = "".join(self._buf)
        first = self._first or self.getpos()[0]
        last = self._last or first
        self._reset_buf()
        if not raw.strip():
            return first, last, ""
        text = _SPACES.sub(" ", raw).strip() if collapse else _PRE_LEAD.sub("", raw).rstrip(" \t\r\n")
        return first, last, text

    def _flush_inline(self) -> None:
        if self._heading_tag is not None or self._cell_is_th is not None:
            if self._buf:
                self._buf.append(" ")
            return
        first, last, text = self._take_text(collapse="pre" not in self.stack)
        if text:
            self.spans.append(_Span(first, last, text, self.section, self.section_id))

    def _close_cell(self) -> None:
        is_th = bool(self._cell_is_th)
        colspan, rowspan = self._cell_colspan, self._cell_rowspan
        self._cell_is_th = None
        self._cell_colspan = 1
        self._cell_rowspan = 1
        first, last, text = self._take_text(collapse="pre" not in self.stack)
        table = self.tables[-1]
        table.cells.append((is_th, text))
        if not table.too_large:
            table.raw_row_cells.append((is_th, text, colspan, rowspan))
        if text:
            table.row_first = first if table.row_first is None else min(table.row_first, first)
            table.row_last = max(table.row_last, last)

    @staticmethod
    def _drop_table(table: _TableState) -> None:
        table.too_large = True
        table.raw_rows = []
        table.raw_row_cells = []

    def _close_row(self) -> None:
        table = self.tables[-1]
        cells = table.cells
        raw_cells = table.raw_row_cells
        table.cells = []
        table.raw_row_cells = []
        if raw_cells:
            sec_id = table.section_seq if table.in_explicit_section else -1
            table.raw_rows.append((table.in_header_section, sec_id, raw_cells))
        non_empty = [(is_th, val) for is_th, val in cells if val]
        if not non_empty:
            return
        first = table.row_first or self.getpos()[0]
        last = table.row_last or first
        if table.headers is None and (table.in_header_section or all(is_th for is_th, _ in non_empty)):
            table.headers = [val for _, val in cells]
            line = "; ".join(h for h in table.headers if h)
        elif table.headers:
            parts = [f"{table.headers[i]}: {val}" if i < len(table.headers) and table.headers[i] else val
                     for i, (_, val) in enumerate(cells) if val]
            line = "; ".join(parts)
        else:
            line = " | ".join(val for _, val in non_empty)
        self.spans.append(_Span(first, last, line, self.section, self.section_id))

    def _finalize_table(self, state: _TableState) -> HtmlTable | None:
        assert self.table_limits is not None
        if state.too_large:
            return None
        raw_rows = list(state.raw_rows)
        while raw_rows and not any(txt for _, txt, _, _ in raw_rows[-1][2]):
            raw_rows.pop()
        if not raw_rows:
            return None
        sec_end: dict[int, int] = {}
        for idx, (_, sec_id, _) in enumerate(raw_rows):
            if sec_id >= 0:
                sec_end[sec_id] = idx + 1

        limits = self.table_limits
        active: dict[int, tuple[bool, str, int]] = {}
        expanded: list[tuple[bool, dict[int, tuple[bool, str]]]] = []
        max_col = 0
        for r_idx, (in_thead, sec_id, r_cells) in enumerate(raw_rows):
            for c in [k for k, v in active.items() if v[2] <= r_idx]:
                del active[c]
            row_map: dict[int, tuple[bool, str]] = {c: (v[0], v[1]) for c, v in active.items()}
            col = 0
            bound = sec_end[sec_id] if sec_id >= 0 else len(raw_rows)
            for is_th, txt, cspan, rspan in r_cells:
                while col in row_map:
                    col += 1
                # The grid is filled to rows x columns, written or not: a cell that would take the table over either
                # limit leaves it out before it is expanded, and its text stays (round 019b, 25.11.2026).
                end_c = col + cspan
                if end_c > limits.max_sqlite_columns or (r_idx + 1) * max(max_col, end_c) > limits.max_sheet_cells:
                    return None
                end_r = bound if rspan == 0 else min(bound, r_idx + rspan)
                if rspan == 0 and end_r - r_idx > limits.max_repeated_rows:
                    return None
                for c in range(col, col + cspan):
                    row_map[c] = (is_th, txt)
                    if end_r > r_idx + 1:
                        active[c] = (is_th, txt, end_r)
                col += cspan
            max_col = max(max_col, max(row_map) + 1)
            expanded.append((in_thead, row_map))

        grid_rows = [
            (in_thead, [row_map.get(c, (False, "")) for c in range(max_col)])
            for in_thead, row_map in expanded
        ]
        grid_rows = [(in_thead, dense) for in_thead, dense in grid_rows if any(txt for _, txt in dense)]

        if any(in_thead for in_thead, _ in grid_rows):
            header_rows = [r for in_thead, r in grid_rows if in_thead]
            data_rows = [r for in_thead, r in grid_rows if not in_thead]
        elif all(is_th for is_th, txt in grid_rows[0][1] if txt):
            h_end = 0
            while h_end < len(grid_rows) and all(is_th for is_th, txt in grid_rows[h_end][1] if txt):
                h_end += 1
            header_rows = [r for _, r in grid_rows[:h_end]]
            data_rows = [r for _, r in grid_rows[h_end:]]
        elif len(grid_rows) >= 2:
            header_rows = [grid_rows[0][1]]
            data_rows = [r for _, r in grid_rows[1:]]
        else:
            return None

        if not data_rows:
            return None

        headers = tuple(
            " - ".join(dict.fromkeys(hr[c][1] for hr in header_rows if hr[c][1])) or f"col_{c + 1}"
            for c in range(max_col)
        )
        rows = tuple(tuple(txt for _, txt in dr) for dr in data_rows)
        return HtmlTable(0, state.caption or state.heading_before, headers, rows)


def _parse_html_doc(
    inp: Input, settings: ReaderSettings, *, with_tables: bool = False,
) -> tuple[list[_Span], int, list[HtmlTable]]:
    if inp.size > settings.max_html_bytes:
        raise ReadError("too_large", f"{inp.name} has {inp.size} bytes, over the limit of "
                                     f"{settings.max_html_bytes}.")
    extractor = _HtmlExtractor(inp.name, settings.max_markup_depth, table_limits=settings if with_tables else None)
    pending_cr = False
    encoding = detect_html_encoding(inp, settings)
    for block in text_blocks(inp, settings, encoding):
        if pending_cr:
            if block.startswith("\n"):
                block = block[1:]
            pending_cr = False
        if block.endswith("\r"):
            pending_cr = True
            block = block[:-1].replace("\r\n", "\n").replace("\r", "\n") + "\n"
        else:
            block = block.replace("\r\n", "\n").replace("\r", "\n")
        extractor.feed(block)
    extractor.finish()
    if not extractor.spans:
        raise ReadError("damaged", f"{inp.name} has no readable text.")
    ordered_tables: list[HtmlTable] = []
    if with_tables and extractor.extracted_tables:
        for idx, (_, tbl) in enumerate(sorted(extractor.extracted_tables, key=lambda item: item[0]), start=1):
            ordered_tables.append(HtmlTable(idx, tbl.title, tbl.headers, tbl.rows))
    return extractor.spans, extractor.getpos()[0], ordered_tables


def _parse_html(inp: Input, settings: ReaderSettings) -> tuple[list[_Span], int]:
    spans, total_lines, _ = _parse_html_doc(inp, settings, with_tables=False)
    return spans, total_lines


def extract_html_tables(inp: Input, settings: ReaderSettings) -> list[HtmlTable]:
    """Extracts structured 1-indexed HTML tables with rowspan/colspan expansion and caption/heading titles."""
    _, _, tables = _parse_html_doc(inp, settings, with_tables=True)
    return tables


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    spans, _ = _parse_html(inp, settings)
    limit = settings.max_chunk_chars
    locate: Locate = lines_locator
    section: str | None = None
    buf: list[str] = []
    size = 0
    first = last = 0

    def flush() -> Iterator[Piece]:
        nonlocal size, first, last
        if buf:
            yield Piece(locate(first, last), "\n".join(buf))
            buf.clear()
            size = first = last = 0

    for span in spans:
        if span.is_heading:
            yield from flush()
            section = span.section
            locate = section_locate(section) if section is not None else lines_locator
        if len(span.text) > limit:
            yield from flush()
            for pos in range(0, len(span.text), limit):
                yield Piece(locate(span.first, span.last), span.text[pos:pos + limit], continued=pos > 0)
            continue
        if buf and size + 1 + len(span.text) > limit:
            yield from flush()
        if not buf:
            first, last = span.first, span.last
            size = len(span.text)
        else:
            first = min(first, span.first)
            last = max(last, span.last)
            size += 1 + len(span.text)
        buf.append(span.text)
    yield from flush()


def _find_html_column(headers: tuple[str, ...], wanted: str) -> int | None:
    from genai_skopje.sql.store import _unique_name

    target = wanted.strip()
    target_cf = target.casefold()
    clean_hdrs = [strip_header_footnotes(hdr)[0] or f"col_{j + 1}" for j, hdr in enumerate(headers)]
    used_cols = {"_row"}
    sql_names = [_unique_name(ch, used_cols, f"col_{j + 1}") for j, ch in enumerate(clean_hdrs)]

    for candidates in (
        [i for i, hdr in enumerate(headers) if hdr == target],
        [i for i, hdr in enumerate(headers) if hdr.casefold() == target_cf],
        [i for i, ch in enumerate(clean_hdrs) if ch.casefold() == target_cf],
    ):
        if len(candidates) == 1:
            return candidates[0]
    for idx, sql_name in enumerate(sql_names):
        if sql_name == target_cf:
            return idx
    col_match = _COL_INDEX_RE.fullmatch(target)
    if col_match is not None:
        pos = int(col_match.group(1)) - 1
        if 0 <= pos < len(headers):
            return pos
    return None


def _resolve_table(inp: Input, locator: TableHeader | TableRow | TableCell, settings: ReaderSettings) -> str | None:
    tables = extract_html_tables(inp, settings)
    if not locator.table.isdigit():
        return None
    t_idx = int(locator.table)
    if not (1 <= t_idx <= len(tables)):
        return None
    tbl = tables[t_idx - 1]
    if isinstance(locator, TableHeader):
        return " | ".join(tbl.headers)[:settings.max_chunk_chars]
    if isinstance(locator, TableRow):
        if not (1 <= locator.row <= len(tbl.rows)):
            return None
        vals = tbl.rows[locator.row - 1]
        return " | ".join(vals)[:settings.max_chunk_chars] if any(v.strip() for v in vals) else None
    if not (1 <= locator.row <= len(tbl.rows)):
        return None
    col_idx = _find_html_column(tbl.headers, locator.column)
    if col_idx is None:
        return None
    cell_val = tbl.rows[locator.row - 1][col_idx].strip()
    if not cell_val:
        return None
    return f"{tbl.headers[col_idx]}: {cell_val}"[:settings.max_chunk_chars]


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    if isinstance(locator, (TableHeader, TableRow, TableCell)):
        return _resolve_table(inp, locator, settings)
    spans, total_lines = _parse_html(inp, settings)
    match locator:
        case Line(line):
            first, last, want_section = line, line, None
        case Lines(first, last):
            want_section = None
        case Section(title, first, last):
            want_section = title
        case _:
            return None
    if first < 1 or last < first or last > total_lines:
        return None
    if want_section is None:
        matched = [span for span in spans if span.first <= last and span.last >= first]
        return "\n".join(span.text for span in matched)[:settings.max_chunk_chars] if matched else None
    groups: dict[int, list[_Span]] = {}
    for span in spans:
        if span.section_id > 0 and span.section == want_section:
            groups.setdefault(span.section_id, []).append(span)
    for group in groups.values():
        if group[0].first <= first and last <= max(s.last for s in group):
            matched = [s for s in group if s.first <= last and s.last >= first]
            if matched:
                return "\n".join(s.text for s in matched)[:settings.max_chunk_chars]
    return None


# Version 2 (round 019b, 25.11.2026): the passages cached by round 019, with its captions, are read again.
HTML = ReaderSpec("html", 2, _read, _resolve, detect_html_encoding)
