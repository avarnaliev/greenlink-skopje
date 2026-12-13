"""Streamed OOXML text document (.docx) reader over SafeZip and xmlsafe (#653, 18.11.2026).

Follows officeDocument and styles relationships within zip and XML limits, drops deleted revisions and field
instructions, tracks heading styles and outline levels as Section locators, and formats tables row by row.
"""

import posixpath
from collections.abc import Iterator
from dataclasses import dataclass, field

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Line, Lines, Locator, Section
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.text import Packer, section_locate
from genai_skopje.readers.xmlsafe import START, TEXT, xml_events
from genai_skopje.readers.ziplimits import SafeZip

_DOC_REL_SUFFIX = "/officeDocument"
_STYLES_REL_SUFFIX = "/styles"
_DEFAULT_DOC = "word/document.xml"
_DEFAULT_STYLES = "word/styles.xml"
_SKIP_TEXT = frozenset({"del", "delText", "instrText", "Fallback", "commentReference"})
_VALID_LEVELS = frozenset(str(i) for i in range(9))


def _local(tag: str) -> str:
    return tag.rsplit(":", 1)[-1]


def _attr(attrs: dict[str, str], local: str) -> str | None:
    for key, value in attrs.items():
        if _local(key) == local:
            return value
    return None


def _rel_target(base_part: str | None, target: str, name: str) -> str:
    cleaned = target.lstrip("/")
    if base_part and not target.startswith("/"):
        joined = posixpath.join(posixpath.dirname(base_part), cleaned)
    else:
        joined = cleaned
    normalized = posixpath.normpath(joined)
    if normalized in ("", ".") or normalized.startswith("../") or normalized == "..":
        raise ReadError("damaged", f"{name} names an unusable document part.")
    return normalized


def _rels_targets(package: SafeZip, rels_part: str, base_part: str | None, inp: Input,
                  settings: ReaderSettings) -> dict[str, str]:
    found: dict[str, str] = {}
    if not package.has(rels_part):
        return found
    with package.open(rels_part) as stream:
        for event in xml_events(stream, f"{inp.name}: {rels_part}", settings):
            if event[0] == START and _local(event[1]) == "Relationship":
                kind = _attr(event[2], "Type") or ""
                target = _attr(event[2], "Target") or ""
                mode = _attr(event[2], "TargetMode") or ""
                if target and mode.lower() != "external":
                    found[kind] = _rel_target(base_part, target, inp.name)
    return found


def _heading_styles(package: SafeZip, styles_part: str, inp: Input, settings: ReaderSettings) -> set[str]:
    headings: set[str] = set()
    if not package.has(styles_part):
        return headings
    style_id: str | None = None
    with package.open(styles_part) as stream:
        for event in xml_events(stream, f"{inp.name}: {styles_part}", settings):
            if event[0] == START:
                local = _local(event[1])
                if local == "style" and _attr(event[2], "type") == "paragraph":
                    style_id = _attr(event[2], "styleId")
                elif style_id is not None and local == "name":
                    val = (_attr(event[2], "val") or "").strip().casefold()
                    if val.startswith("heading"):
                        headings.add(style_id)
                elif style_id is not None and local == "outlineLvl":
                    val = (_attr(event[2], "val") or "").strip()
                    if val in _VALID_LEVELS:
                        headings.add(style_id)
            elif event[0] != TEXT and _local(event[1]) == "style":
                style_id = None
    return headings


@dataclass
class _Table:
    headers: list[str] | None = None
    in_header_row: bool = False
    row_cells: list[str] | None = None
    cell_lines: list[str] = field(default_factory=list)


def _logical_lines(inp: Input, settings: ReaderSettings) -> list[tuple[str, str | None]]:
    """Extracts [(line_text, heading_title_or_None)] from the docx package."""
    lines: list[tuple[str, str | None]] = []
    with SafeZip(inp, settings) as package:
        top_rels = _rels_targets(package, "_rels/.rels", None, inp, settings)
        doc_part = next((t for k, t in top_rels.items() if k.endswith(_DOC_REL_SUFFIX)), _DEFAULT_DOC)
        if not package.has(doc_part):
            raise ReadError("damaged", f"{inp.name} is missing its document part.")
        doc_rels_part = posixpath.join(posixpath.dirname(doc_part), "_rels", posixpath.basename(doc_part) + ".rels")
        doc_rels = _rels_targets(package, doc_rels_part, doc_part, inp, settings)
        styles_part = next((t for k, t in doc_rels.items() if k.endswith(_STYLES_REL_SUFFIX)), _DEFAULT_STYLES)
        heading_ids = _heading_styles(package, styles_part, inp, settings)

        skip_depth = 0
        paragraphs = 0
        in_t = False
        para_stack: list[list] = []
        tables: list[_Table] = []

        with package.open(doc_part) as stream:
            for event in xml_events(stream, f"{inp.name}: {doc_part}", settings):
                kind = event[0]
                if kind == TEXT:
                    if skip_depth == 0 and in_t and para_stack:
                        para_stack[-1][0].append(event[1])
                    continue
                local = _local(event[1])
                if kind == START:
                    if skip_depth > 0 or local in _SKIP_TEXT:
                        skip_depth += 1
                        continue
                    if local == "tbl":
                        tables.append(_Table())
                    elif local == "tr" and tables and tables[-1].row_cells is None:
                        tables[-1].row_cells = []
                        tables[-1].in_header_row = False
                    elif local == "tblHeader" and tables and tables[-1].row_cells is not None:
                        tables[-1].in_header_row = True
                    elif local == "tc" and tables and tables[-1].row_cells is not None:
                        tables[-1].cell_lines = []
                    elif local == "p":
                        paragraphs += 1
                        if paragraphs > settings.max_docx_paragraphs:
                            raise ReadError("too_large", f"{inp.name} has more than {settings.max_docx_paragraphs} "
                                                         f"paragraphs.")
                        para_stack.append([[], False])
                    elif para_stack:
                        if local == "pStyle":
                            val = (_attr(event[2], "val") or "").strip()
                            if val in heading_ids or val.casefold().startswith("heading"):
                                para_stack[-1][1] = True
                        elif local == "outlineLvl":
                            val = (_attr(event[2], "val") or "").strip()
                            if val in _VALID_LEVELS:
                                para_stack[-1][1] = True
                        elif local == "t":
                            in_t = True
                        elif local == "tab":
                            para_stack[-1][0].append("\t")
                        elif local in ("br", "cr"):
                            para_stack[-1][0].append("\n")
                        elif local == "noBreakHyphen":
                            para_stack[-1][0].append("-")
                else:
                    if skip_depth > 0:
                        skip_depth -= 1
                        continue
                    if local == "t":
                        in_t = False
                    elif local == "p" and para_stack:
                        p_parts, p_is_heading = para_stack.pop()
                        raw = "".join(p_parts)
                        in_t = False
                        parts = [part.strip() for part in raw.splitlines() if part.strip()]
                        if tables:
                            if parts:
                                tables[-1].cell_lines.append(" ".join(parts))
                        elif parts:
                            if p_is_heading:
                                title = " ".join(parts)
                                lines.append((title, title))
                            else:
                                for part in parts:
                                    lines.append((part, None))
                    elif local == "tc" and tables and tables[-1].row_cells is not None:
                        tables[-1].row_cells.append(" ".join(tables[-1].cell_lines).strip())
                        tables[-1].cell_lines = []
                    elif local == "tr" and tables and tables[-1].row_cells is not None:
                        tbl = tables[-1]
                        cells = tbl.row_cells
                        tbl.row_cells = None
                        non_empty = [c for c in cells if c]
                        if non_empty:
                            if tbl.headers is None and tbl.in_header_row:
                                tbl.headers = cells
                                row_text = "; ".join(non_empty)
                            elif tbl.headers:
                                paired = [f"{tbl.headers[i]}: {c}" if i < len(tbl.headers) and tbl.headers[i] else c
                                          for i, c in enumerate(cells) if c]
                                row_text = "; ".join(paired)
                            else:
                                row_text = " | ".join(non_empty)
                            if len(tables) > 1:
                                tables[-2].cell_lines.append(row_text)
                            else:
                                lines.append((row_text, None))
                    elif local == "tbl" and tables:
                        tables.pop()

    if not lines:
        raise ReadError("damaged", f"{inp.name} has no readable text.")
    return lines


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    packer = Packer(settings.max_chunk_chars)
    for number, (line, heading) in enumerate(_logical_lines(inp, settings), start=1):
        if heading is not None:
            yield from packer.flush()
            packer = Packer(settings.max_chunk_chars, section_locate(heading))
        yield from packer.add(number, line)
    yield from packer.flush()


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    lines = _logical_lines(inp, settings)
    match locator:
        case Line(line):
            first, last, want_section = line, line, None
        case Lines(first, last):
            want_section = None
        case Section(title, first, last):
            want_section = title
        case _:
            return None
    if first < 1 or last < first or last > len(lines):
        return None
    if want_section is not None:
        current: str | None = None
        for number, (_, heading) in enumerate(lines[:last], start=1):
            if heading is not None:
                if first < number <= last:
                    return None
                current = heading
        if current != want_section:
            return None
    return "\n".join(line for line, _ in lines[first - 1:last])[:settings.max_chunk_chars]


DOCX = ReaderSpec("docx", 1, _read, _resolve, None)
