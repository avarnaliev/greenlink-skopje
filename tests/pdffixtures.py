"""Minimal PDF documents built inside the tests (#670, 19.11.2026): no binary fixture is kept in the repository.

build() writes numbered objects, a cross-reference table and a trailer with the right offsets; text_pdf() writes a
document with one line of text per string, in a standard font, or with every character drawn by a code of 0x80 or
more that only a /ToUnicode map turns back into text (as a subset font of a real document does).
"""

import zlib

HEADER = b"%PDF-1.7\n"


def build(objects: dict[int, bytes], root: int = 1, trailer: bytes = b"", header: bytes = HEADER) -> bytes:
    """A PDF document of `objects` ({number: body}), with `root` as its catalogue and `trailer` added to the
    trailer dictionary."""
    out = bytearray(header + b"%\xe2\xe3\xcf\xd3\n")
    offsets = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += b"%d 0 obj\n" % number + objects[number] + b"\nendobj\n"
    size = max(objects) + 1
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for number in range(1, size):
        out += b"%010d 00000 n \n" % offsets[number] if number in offsets else b"0000000000 65535 f \n"
    out += b"trailer\n<< /Size %d /Root %d 0 R %s>>\nstartxref\n%d\n%%%%EOF\n" % (size, root, trailer, xref)
    return bytes(out)


def stream(data: bytes, extra: bytes = b"", compress: bool = False) -> bytes:
    """A stream object's body; `compress` deflates it with /FlateDecode."""
    if compress:
        data, extra = zlib.compress(data), b"/Filter /FlateDecode " + extra
    return b"<< /Length %d %s>>\nstream\n" % (len(data), extra) + data + b"\nendstream"


def _codes(pages: list[list[str]]) -> dict[str, int]:
    characters = sorted({character for lines in pages for line in lines for character in line})
    if len(characters) > 0x7F:
        raise ValueError("Too many distinct characters for one simple font.")
    return {character: 0x80 + index for index, character in enumerate(characters)}


def _to_unicode(codes: dict[str, int]) -> bytes:
    pairs = b"".join(b"<%02X> <%04X>\n" % (code, ord(character)) for character, code in codes.items())
    return (b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
            b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            b"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
            b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
            b"%d beginbfchar\n" % len(codes) + pairs + b"endbfchar\nendcmap\n"
            b"CMapName currentdict /CMap defineresource pop\nend\nend\n")


def content(lines: list[str], codes: dict[str, int] | None = None) -> bytes:
    """A content stream drawing each line under the one before."""
    if not lines:
        return b""
    shown = []
    for line in lines:
        data = bytes(codes[c] for c in line) if codes is not None else line.encode("cp1252")
        shown.append(b"<" + data.hex().upper().encode("ascii") + b"> Tj")
    return b"BT\n/F1 12 Tf\n14 TL\n72 760 Td\n" + b"\nT*\n".join(shown) + b"\nET"


def text_pdf(pages: list[list[str]], *, cyrillic: bool = False, compress: bool = False) -> bytes:
    """A document with a page per list of lines; an empty list is a page without text."""
    codes = _codes(pages) if cyrillic else None
    first = 5
    kids = b" ".join(b"%d 0 R" % (first + 2 * index) for index in range(len(pages)))
    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>",
               2: b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages))}
    if codes is None:
        objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    else:
        objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 4 0 R >>"
        objects[4] = stream(_to_unicode(codes))
    for index, lines in enumerate(pages):
        page = first + 2 * index
        objects[page] = (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> "
                         b">> /Contents %d 0 R >>" % (page + 1))
        objects[page + 1] = stream(content(lines, codes), compress=compress)
    return build(objects)


def positioned_pdf(pages: list[list[tuple[float, float, str]]], *, font_size: int = 10, compress: bool = False) -> bytes:
    """Builds a PDF where each item on a page is drawn at exact `(x, y, text)` coordinates in Helvetica."""
    first = 4
    kids = b" ".join(b"%d 0 R" % (first + 2 * index) for index in range(len(pages)))
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages)),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    }
    for index, items in enumerate(pages):
        page = first + 2 * index
        ops: list[bytes] = []
        if items:
            ops.append(b"BT\n/F1 %d Tf" % font_size)
            for x, y, text in items:
                hex_bytes = text.encode("cp1252").hex().upper().encode("ascii")
                ops.append(b"1 0 0 1 %.1f %.1f Tm <%s> Tj" % (x, y, hex_bytes))
            ops.append(b"ET")
        objects[page] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> "
            b">> /Contents %d 0 R >>" % (page + 1)
        )
        objects[page + 1] = stream(b"\n".join(ops), compress=compress)
    return build(objects)
