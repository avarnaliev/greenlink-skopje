"""The PDF reader (#670, 19.11.2026). Every document is built inside the tests by pdffixtures."""

import concurrent.futures
import io
import logging
import re
import struct
import sys
import threading
import warnings
import zlib

import pytest
from pypdf import PageObject, PdfReader, PdfWriter, apply_configuration
from pypdf.errors import (DependencyError, FileNotDecryptedError, LimitReachedError, PdfReadError, PdfStreamError,
                          PyPdfError, WrongPasswordError)

from genai_skopje.locators import (Line, Lines, Member, Page, PageLine, PageLines, Row, format_locator,
                                   parse_locator)
from genai_skopje.readers import Piece, ReadError
from genai_skopje.readers import pdf as pdf_module
from genai_skopje.readers.pdf import PDF
from pdffixtures import HEADER, build, stream, text_pdf
from readerfixtures import DEFAULTS, CountingInput, given, settings

CITY = "Зелен катастар на Град Скопје"


def pieces(data: bytes, limits=DEFAULTS) -> list[Piece]:
    return list(PDF.read(given(data, "plan.pdf"), limits))


def resolve(data: bytes, locator, limits=DEFAULTS) -> str | None:
    return PDF.resolve(given(data, "plan.pdf"), locator, limits)


def test_the_pdf_reader_reads_binary_files_without_a_text_encoding() -> None:
    assert (PDF.name, PDF.version, PDF.encoding) == ("pdf", 1, None)


def test_each_page_is_a_piece_whose_locator_reads_back_and_resolves_to_its_text() -> None:
    data = text_pdf([["Parks of the city", "Trees planted: 120"], ["Second page"], ["Third page", "two lines"]],
                    compress=True)

    found = pieces(data)

    assert found == [Piece(Page(1), "Parks of the city\nTrees planted: 120"), Piece(Page(2), "Second page"),
                     Piece(Page(3), "Third page\ntwo lines")]
    for piece in found:
        assert parse_locator(format_locator(piece.locator)) == piece.locator
        assert resolve(data, piece.locator) == piece.text


def test_a_page_without_text_is_skipped_and_keeps_the_page_numbers() -> None:
    data = text_pdf([["first"], [], ["third"]])

    assert [piece.locator for piece in pieces(data)] == [Page(1), Page(3)]
    assert resolve(data, Page(2)) is None
    assert resolve(data, PageLine(2, 1)) is None
    assert resolve(data, Page(3)) == "third"


def test_lines_are_stripped_blank_lines_dropped_and_nul_characters_removed() -> None:
    data = text_pdf([["Tre\x00es", "   indented   ", "last"]])

    assert pieces(data) == [Piece(Page(1), "Trees\nindented\nlast")]
    assert resolve(data, PageLine(1, 2)) == "indented"


def test_a_page_longer_than_a_chunk_is_cut_between_lines_cited_by_page_lines() -> None:
    limits = settings(max_chunk_chars=20)
    data = text_pdf([["intro"], ["alpha beta gamma", "delta epsilon", "zeta", "eta theta iota kappa"]])

    found = pieces(data, limits)

    assert found == [Piece(Page(1), "intro"), Piece(PageLine(2, 1), "alpha beta gamma"),
                     Piece(PageLines(2, 2, 3), "delta epsilon\nzeta"), Piece(PageLine(2, 4), "eta theta iota kappa")]
    for piece in found:
        assert parse_locator(format_locator(piece.locator)) == piece.locator
        assert resolve(data, piece.locator, limits) == piece.text
    # The whole page is cut at max_chunk_chars.
    assert resolve(data, Page(2), limits) == "alpha beta gamma\ndel"


def test_a_single_line_longer_than_a_chunk_is_cut_inside_and_keeps_its_line_number() -> None:
    limits = settings(max_chunk_chars=10)
    data = text_pdf([["abcdefghijklmnopqrstuvwxy"]])

    assert pieces(data, limits) == [Piece(PageLine(1, 1), "abcdefghij"),
                                    Piece(PageLine(1, 1), "klmnopqrst", continued=True),
                                    Piece(PageLine(1, 1), "uvwxy", continued=True)]
    assert resolve(data, PageLine(1, 1), limits) == "abcdefghij"


def test_cyrillic_text_drawn_by_glyph_codes_is_read_through_its_to_unicode_map() -> None:
    data = text_pdf([[CITY, "Општина Центар"]], cyrillic=True)
    # The words are not in the file as text: only the /ToUnicode map turns the codes back into them.
    assert CITY.encode("utf-8") not in data and CITY.encode("cp1251") not in data

    assert pieces(data) == [Piece(Page(1), f"{CITY}\nОпштина Центар")]
    assert resolve(data, Page(1)) == f"{CITY}\nОпштина Центар"
    assert resolve(data, PageLine(1, 1)) == CITY


# Step 5 (#670, 19.11.2026): damaged, truncated, encrypted, empty, scanned and cyclic documents, and pypdf kept quiet.
SECRET = "SECRET-MARKER-670"
FONT = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"


def one_page(contents: bytes, page_extra: bytes = b"", more: dict[int, bytes] | None = None) -> bytes:
    """A document of one page with a font; `contents` is object 4, the page's content stream."""
    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>", 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> "
                  b"/Contents 4 0 R %s>>" % page_extra,
               4: contents, 5: FONT}
    return build(objects | (more or {}))


def failure(data: bytes, locator=Page(1), limits=DEFAULTS) -> tuple[ReadError, ReadError]:
    """The ReadError of reading and of resolving `data`: both must fail alike."""
    with pytest.raises(ReadError) as reading:
        pieces(data, limits)
    with pytest.raises(ReadError) as resolving:
        resolve(data, locator, limits)
    assert (reading.value.kind, str(reading.value)) == (resolving.value.kind, str(resolving.value))
    return reading.value, resolving.value


def encrypted(user: str) -> bytes:
    writer = PdfWriter(clone_from=io.BytesIO(text_pdf([[f"{SECRET} words"]])))
    writer.encrypt(user, "owner-password", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


RAW_ENCRYPT = (b"/Encrypt << /Filter /Standard /V 1 /R 2 /O <" + b"00" * 32 + b"> /U <" + b"00" * 32
               + b"> /P -4 >> /ID [<01> <01>] ")


@pytest.mark.parametrize("data", [encrypted("user-password"), encrypted(""),
                                  build({1: b"<< /Type /Catalog /Pages 2 0 R >>",
                                         2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                                         3: b"<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>",
                                         4: stream(f"BT ({SECRET}) Tj ET".encode())}, trailer=RAW_ENCRYPT)],
                         ids=["password", "owner-password-only", "raw-encrypt-dictionary"])
def test_an_encrypted_document_is_unsupported(data: bytes) -> None:
    # The decision of 19.11.2026: no password is tried, not even the empty one.
    error, _ = failure(data)

    assert (error.kind, str(error)) == ("unsupported", "plan.pdf is encrypted.")


IMAGE = stream(b"\x80", b"/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
                        b"/BitsPerComponent 8 ")


@pytest.mark.parametrize("data", [text_pdf([[], []]),
                                  one_page(stream(b"q 612 0 0 792 0 0 cm /Im1 Do Q"), b"",
                                           {3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
                                               b"<< /XObject << /Im1 6 0 R >> >> /Contents 4 0 R >>", 6: IMAGE})],
                         ids=["empty-pages", "scanned-image"])
def test_a_document_without_a_text_layer_needs_ocr(data: bytes) -> None:
    error, _ = failure(data)

    assert (error.kind, str(error)) == ("unsupported", "plan.pdf has no text layer; OCR is required.")


WHOLE = text_pdf([[f"{SECRET} on the first page", "and more"]])
FLATE = text_pdf([[f"{SECRET} compressed"]], compress=True)


@pytest.mark.parametrize("data", [b"", HEADER, WHOLE[:len(WHOLE) // 2], WHOLE.replace(b"xref", b"xrfe"),
                                  FLATE.replace(b"x\x9c", b"x\x9d")],
                         ids=["zero-bytes", "header-only", "truncated", "corrupt-xref", "corrupt-flate-stream"])
def test_a_document_that_cannot_be_parsed_is_damaged(data: bytes) -> None:
    error, _ = failure(data)

    assert (error.kind, str(error)) == ("damaged", "plan.pdf cannot be read as a PDF document.")
    assert SECRET not in str(error)


def test_a_document_without_pages_is_damaged() -> None:
    error, _ = failure(text_pdf([]))

    assert (error.kind, str(error)) == ("damaged", "plan.pdf has no pages.")


CATALOG = b"<< /Type /Catalog /Pages 2 0 R >>"
CONTENT = stream(b"BT /F1 12 Tf (x) Tj ET")


@pytest.mark.parametrize("objects", [
    {1: CATALOG, 2: b"<< /Type /Pages /Kids [2 0 R] /Count 1 >>"},
    {1: CATALOG, 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", 3: b"<< /Type /Pages /Kids [2 0 R] /Count 1 >>"},
    {1: CATALOG, 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", 3: b"4 0 R", 4: b"3 0 R"},
    {1: CATALOG, 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 /Parent 2 0 R >>",
     3: b"<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>", 4: CONTENT},
    {1: CATALOG, 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
     3: b"<< /Type /Page /Parent 2 0 R /Resources 5 0 R /Contents 4 0 R >>", 4: CONTENT, 5: b"6 0 R", 6: b"5 0 R"},
], ids=["pages-kid-of-itself", "pages-cycle", "indirect-reference-cycle", "parent-cycle", "resources-reference-cycle"])
def test_a_cyclic_document_is_damaged_and_never_a_recursion_error(objects: dict[int, bytes]) -> None:
    error, _ = failure(build(objects))

    assert (error.kind, str(error)) == ("damaged", "plan.pdf cannot be read as a PDF document.")


def test_a_content_array_over_pypdfs_structure_limit_is_too_large() -> None:
    data = one_page(b"[" + b"6 0 R " * 10_001 + b"]", more={6: CONTENT})

    error, _ = failure(data)

    assert (error.kind, str(error)) == ("too_large", "plan.pdf exceeds a PDF structure or decompression limit.")


def test_a_stream_over_pypdfs_decompression_limit_is_too_large() -> None:
    data = text_pdf([["x" * 50, "y" * 50, "z" * 50]], compress=True)

    with apply_configuration(zlib_maximum_output_length=100):
        error, _ = failure(data)

    assert (error.kind, str(error)) == ("too_large", "plan.pdf exceeds a PDF structure or decompression limit.")


@pytest.mark.parametrize("filter_name, message", [
    (b"/BrotliDecode", "plan.pdf uses a PDF feature that requires an optional package."),
    (b"/NoSuchDecode", "plan.pdf uses a PDF feature that pypdf does not read."),
], ids=["optional-package", "unknown-filter"])
def test_a_stream_filter_pypdf_cannot_decode_is_unsupported(filter_name: bytes, message: str) -> None:
    error, _ = failure(one_page(stream(f"BT /F1 12 Tf ({SECRET}) Tj ET".encode(), b"/Filter %s " % filter_name)))

    assert (error.kind, str(error)) == ("unsupported", message)


DAMAGED = "plan.pdf cannot be read as a PDF document."
STRUCTURE_LIMIT = "plan.pdf exceeds a PDF structure or decompression limit."


@pytest.mark.parametrize("raised, kind, message", [
    (LimitReachedError(SECRET), "too_large", "plan.pdf exceeds a PDF structure or decompression limit."),
    (LimitReachedError(f"Detected cycle in /Parent hierarchy {SECRET}"), "damaged", DAMAGED),
    (LimitReachedError(f"Detected loop with self reference for {SECRET}"), "damaged", DAMAGED),
    # Review 1 (#670, 19.11.2026): only the messages pypdf starts so for a cycle or an impossible width range.
    (LimitReachedError(f"Detected cycle in /Pages {SECRET}"), "damaged", DAMAGED),
    (LimitReachedError(f"Detected cyclic outline {SECRET}"), "damaged", DAMAGED),
    (LimitReachedError(f"Invalid CID width range: 10..5 {SECRET}"), "damaged", DAMAGED),
    (LimitReachedError(f"Maximum loop token count {SECRET}"), "too_large", STRUCTURE_LIMIT),
    (LimitReachedError(f"Maximum cycle depth {SECRET}"), "too_large", STRUCTURE_LIMIT),
    (LimitReachedError(f"Cyclic {SECRET}"), "too_large", STRUCTURE_LIMIT),
    (LimitReachedError(f"Reached Detected cycle {SECRET}"), "too_large", STRUCTURE_LIMIT),
    (FileNotDecryptedError(SECRET), "unsupported", "plan.pdf is encrypted."),
    (WrongPasswordError(SECRET), "unsupported", "plan.pdf is encrypted."),
    (DependencyError(SECRET), "unsupported", "plan.pdf uses a PDF feature that requires an optional package."),
    (NotImplementedError(SECRET), "unsupported", "plan.pdf uses a PDF feature that pypdf does not read."),
    (PdfReadError(SECRET), "damaged", DAMAGED), (PdfStreamError(SECRET), "damaged", DAMAGED),
    (PyPdfError(SECRET), "damaged", DAMAGED), (RecursionError(SECRET), "damaged", DAMAGED),
    (zlib.error(SECRET), "damaged", DAMAGED), (EOFError(SECRET), "damaged", DAMAGED),
    (OSError(SECRET), "damaged", DAMAGED), (KeyError(SECRET), "damaged", DAMAGED),
    (IndexError(SECRET), "damaged", DAMAGED), (ValueError(SECRET), "damaged", DAMAGED),
    (UnicodeDecodeError("utf-8", SECRET.encode(), 0, 1, SECRET), "damaged", DAMAGED),
    (TypeError(SECRET), "damaged", DAMAGED), (ZeroDivisionError(SECRET), "damaged", DAMAGED),
    (OverflowError(SECRET), "damaged", DAMAGED), (struct.error(SECRET), "damaged", DAMAGED),
    (AttributeError(SECRET), "damaged", DAMAGED), (AssertionError(SECRET), "damaged", DAMAGED),
    # Review 1 (#670, 19.11.2026): any failure inside pypdf, memory included, is a ReadError.
    (MemoryError(SECRET), "too_large", "plan.pdf exceeds a PDF structure or decompression limit."),
    (RuntimeError(SECRET), "damaged", DAMAGED), (RuntimeError(f"generator raised StopIteration {SECRET}"),
                                                 "damaged", DAMAGED),
    (StopIteration(SECRET), "damaged", DAMAGED), (Exception(SECRET), "damaged", DAMAGED),
], ids=lambda value: type(value).__name__ if isinstance(value, BaseException) else None)
def test_each_pypdf_failure_is_a_read_error_that_never_quotes_it(monkeypatch: pytest.MonkeyPatch,
                                                                raised: BaseException, kind: str,
                                                                message: str) -> None:
    def fails(*args, **kwargs):
        raise raised

    monkeypatch.setattr(pdf_module, "PdfReader", fails)

    error, _ = failure(WHOLE)

    assert (error.kind, str(error)) == (kind, message)
    assert error.__cause__ is None and error.__suppress_context__


def test_a_failure_while_a_page_is_extracted_is_caught_too(monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(self, *args, **kwargs):
        raise PdfReadError(SECRET)

    monkeypatch.setattr(PageObject, "extract_text", fails)

    error, _ = failure(WHOLE)

    assert (error.kind, str(error)) == ("damaged", DAMAGED)


INSIDE = [(MemoryError(SECRET), "too_large", "plan.pdf exceeds a PDF structure or decompression limit."),
          (RuntimeError(SECRET), "damaged", DAMAGED), (Exception(SECRET), "damaged", DAMAGED)]


@pytest.mark.parametrize("raised, kind, message", INSIDE, ids=["memory", "runtime", "exception"])
def test_any_failure_while_a_page_is_extracted_is_a_read_error(monkeypatch: pytest.MonkeyPatch, raised: BaseException,
                                                               kind: str, message: str) -> None:
    def fails(self, *args, **kwargs):
        raise raised

    monkeypatch.setattr(PageObject, "extract_text", fails)

    error, _ = failure(WHOLE)

    assert (error.kind, str(error)) == (kind, message)
    assert error.__cause__ is None and error.__suppress_context__


@pytest.mark.parametrize("raised, kind, message", INSIDE, ids=["memory", "runtime", "exception"])
def test_any_failure_while_the_pages_are_listed_is_a_read_error(monkeypatch: pytest.MonkeyPatch, raised: BaseException,
                                                                kind: str, message: str) -> None:
    def fails(self):
        raise raised

    monkeypatch.setattr(PdfReader, "pages", property(fails))

    error, _ = failure(WHOLE)

    assert (error.kind, str(error)) == (kind, message)


@pytest.mark.parametrize("raised, kind, message", INSIDE, ids=["memory", "runtime", "exception"])
def test_any_failure_while_the_encryption_is_looked_up_is_a_read_error(monkeypatch: pytest.MonkeyPatch,
                                                                       raised: BaseException, kind: str,
                                                                       message: str) -> None:
    def fails(self):
        # pypdf asks itself while it opens the document; only the reader's own question fails.
        if getattr(self, "opened", False):
            raise raised
        return real_encrypted.fget(self)

    def opening(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self.opened = True

    real_encrypted, real_init = PdfReader.is_encrypted, PdfReader.__init__
    monkeypatch.setattr(PdfReader, "is_encrypted", property(fails))
    monkeypatch.setattr(PdfReader, "__init__", opening)

    error, _ = failure(WHOLE)

    assert (error.kind, str(error)) == (kind, message)


def test_a_failure_while_one_page_is_taken_from_the_list_is_a_read_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real = PdfReader.pages

    class Pages(list):
        def __getitem__(self, index):
            raise RuntimeError(SECRET)

    monkeypatch.setattr(PdfReader, "pages", property(lambda self: Pages(real.fget(self))))

    error, _ = failure(WHOLE)

    assert (error.kind, str(error)) == ("damaged", DAMAGED)


@pytest.mark.parametrize("bug", [RuntimeError("our own bug"), ValueError("our own bug")], ids=["runtime", "value"])
def test_a_failure_of_the_readers_own_code_is_never_wrapped(monkeypatch: pytest.MonkeyPatch,
                                                            bug: Exception) -> None:
    def fails(text: str) -> list[str]:
        raise bug

    monkeypatch.setattr(pdf_module, "_lines", fails)

    with pytest.raises(type(bug)) as reading:
        pieces(WHOLE)
    with pytest.raises(type(bug)) as resolving:
        resolve(WHOLE, Page(1))

    assert reading.value is bug and resolving.value is bug


# Missing %%EOF, a stream that does not inflate and a broken /Length: pypdf warns and logs about each. A wrong
# startxref pointer is logged too, and the document is still read.
NOISY = FLATE.replace(b"x\x9c", b"x\x9d").replace(b"%%EOF", b"").replace(b"/Length", b"/Length 9999 /Lnegth")
READABLE_NOISY = re.sub(rb"startxref\n(\d+)", lambda found: b"startxref\n%d" % (int(found[1]) + 3), WHOLE)


def test_pypdf_stays_silent_and_its_logger_is_restored(capsys: pytest.CaptureFixture,
                                                      caplog: pytest.LogCaptureFixture) -> None:
    root_output, own_output = io.StringIO(), io.StringIO()
    root_handler, own_handler = logging.StreamHandler(root_output), logging.StreamHandler(own_output)
    root_handler.setLevel(logging.WARNING)
    pypdf_logger = logging.getLogger("pypdf")
    saved = pypdf_logger.level, pypdf_logger.handlers[:], pypdf_logger.propagate
    logging.getLogger().addHandler(root_handler)
    pypdf_logger.setLevel(logging.DEBUG)
    pypdf_logger.handlers, pypdf_logger.propagate = [own_handler], True
    caplog.set_level(logging.DEBUG)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            error, _ = failure(NOISY)
            assert pieces(READABLE_NOISY) == [Piece(Page(1), f"{SECRET} on the first page\nand more")]
        state = pypdf_logger.level, pypdf_logger.handlers, pypdf_logger.propagate
    finally:
        logging.getLogger().removeHandler(root_handler)
        pypdf_logger.setLevel(saved[0])
        pypdf_logger.handlers, pypdf_logger.propagate = saved[1], saved[2]

    out, err = capsys.readouterr()
    assert (out, err) == ("", "")
    assert caught == []
    assert [record for record in caplog.records if record.name.startswith("pypdf")] == []
    assert root_output.getvalue() == "" and own_output.getvalue() == ""
    assert SECRET not in str(error)
    assert state == (logging.DEBUG, [own_handler], True)


# Step 6 (#670, 19.11.2026): every limit passes at its value and fails one past it, on read and on resolve.
SMALL = text_pdf([["abcd"], ["efg", "hi"]])


def test_a_document_of_exactly_max_pdf_bytes_is_read_and_one_byte_more_is_too_large() -> None:
    assert [piece.text for piece in pieces(SMALL, settings(max_pdf_bytes=len(SMALL)))] == ["abcd", "efg\nhi"]
    assert resolve(SMALL, Page(1), settings(max_pdf_bytes=len(SMALL))) == "abcd"

    error, _ = failure(SMALL, limits=settings(max_pdf_bytes=len(SMALL) - 1))

    assert (error.kind, str(error)) == ("too_large", f"plan.pdf is larger than {len(SMALL) - 1} bytes.")


def test_a_document_over_max_pdf_bytes_is_refused_before_a_byte_is_read() -> None:
    inp = CountingInput(SMALL, "plan.pdf")

    with pytest.raises(ReadError, match="larger than"):
        list(PDF.read(inp, settings(max_pdf_bytes=len(SMALL) - 1)))
    with pytest.raises(ReadError, match="larger than"):
        PDF.resolve(inp, Page(1), settings(max_pdf_bytes=len(SMALL) - 1))

    assert inp.read_bytes == 0


def test_a_document_of_exactly_max_pdf_pages_is_read_and_one_page_more_is_too_large() -> None:
    data = text_pdf([["one"], ["two"], ["three"]])

    assert [piece.locator for piece in pieces(data, settings(max_pdf_pages=3))] == [Page(1), Page(2), Page(3)]
    assert resolve(data, Page(3), settings(max_pdf_pages=3)) == "three"

    error, _ = failure(data, limits=settings(max_pdf_pages=2))

    assert (error.kind, str(error)) == ("too_large", "plan.pdf has more than 2 pages.")


def test_no_page_is_damaged_and_one_page_is_read() -> None:
    assert failure(text_pdf([]))[0].kind == "damaged"
    assert pieces(text_pdf([["only"]]), settings(max_pdf_pages=1)) == [Piece(Page(1), "only")]


def test_the_text_of_all_pages_may_reach_max_pdf_text_chars_and_one_character_more_is_too_large() -> None:
    # 4 characters on page 1 and 6 on page 2 ("efg", a line break, "hi"): 10 in all.
    assert [piece.text for piece in pieces(SMALL, settings(max_pdf_text_chars=10))] == ["abcd", "efg\nhi"]
    assert resolve(SMALL, Page(2), settings(max_pdf_text_chars=10)) == "efg\nhi"

    error, _ = failure(SMALL, limits=settings(max_pdf_text_chars=9))

    assert (error.kind, str(error)) == ("too_large", "plan.pdf has more than 9 characters of text.")


def test_the_text_limit_stops_at_the_first_page_over_it(monkeypatch: pytest.MonkeyPatch) -> None:
    extracted = []
    real = PageObject.extract_text

    def counting(self, *args, **kwargs):
        extracted.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(PageObject, "extract_text", counting)

    with pytest.raises(ReadError, match="more than 3 characters"):
        pieces(SMALL, settings(max_pdf_text_chars=3))

    assert len(extracted) == 1


def test_no_character_needs_ocr_and_one_character_is_read() -> None:
    assert failure(text_pdf([[]]))[0].kind == "unsupported"
    assert pieces(text_pdf([["x"]])) == [Piece(Page(1), "x")]


def test_a_page_of_exactly_max_chunk_chars_is_one_piece_and_one_character_more_is_cut_by_lines() -> None:
    data = text_pdf([["abcd", "efgh"]])

    assert pieces(data, settings(max_chunk_chars=9)) == [Piece(Page(1), "abcd\nefgh")]
    assert pieces(data, settings(max_chunk_chars=8)) == [Piece(PageLine(1, 1), "abcd"), Piece(PageLine(1, 2), "efgh")]


# Two pages (N = 2); page 1 has three lines (M = 3).
PLACES = text_pdf([["one", "two", "three"], ["four"]])


@pytest.mark.parametrize("locator, text", [
    (Page(0), None), (Page(1), "one\ntwo\nthree"), (Page(2), "four"), (Page(3), None),
    (PageLine(0, 1), None), (PageLine(3, 1), None), (PageLine(1, 0), None), (PageLine(1, 1), "one"),
    (PageLine(1, 3), "three"), (PageLine(1, 4), None), (PageLine(2, 1), "four"), (PageLine(2, 2), None),
    (PageLines(1, 2, 1), None), (PageLines(1, 2, 2), "two"), (PageLines(1, 1, 3), "one\ntwo\nthree"),
    (PageLines(1, 1, 4), None), (PageLines(1, 0, 1), None), (PageLines(0, 1, 1), None), (PageLines(3, 1, 1), None),
    (PageLines(1, 2, 3), "two\nthree"),
    (Row(1), None), (Line(1), None), (Lines(1, 2), None), (Member("plan.pdf", Page(1)), None),
], ids=lambda value: None if value is None or isinstance(value, str) else repr(value))
def test_resolve_finds_a_place_only_inside_the_pages_and_lines(locator, text: str | None) -> None:
    assert resolve(PLACES, locator) == text


def test_resolve_cuts_a_page_at_max_chunk_chars() -> None:
    assert resolve(PLACES, Page(1), settings(max_chunk_chars=5)) == "one\nt"
    assert resolve(PLACES, PageLines(1, 1, 3), settings(max_chunk_chars=13)) == "one\ntwo\nthree"
    assert resolve(PLACES, PageLines(1, 1, 3), settings(max_chunk_chars=12)) == "one\ntwo\nthre"


# Mutants of the boundary table (#670, 19.11.2026): each test below fails when one guard of pdf.py is changed.
def test_a_scan_with_other_pypdf_warnings_still_needs_ocr() -> None:
    # Only a decoding problem of a stream makes a document without text damaged; a wrong startxref pointer is not.
    scan = re.sub(rb"startxref\n(\d+)", lambda found: b"startxref\n%d" % (int(found[1]) + 3), text_pdf([[]]))

    error, _ = failure(scan)

    assert (error.kind, str(error)) == ("unsupported", "plan.pdf has no text layer; OCR is required.")


def test_a_cid_font_with_a_width_range_that_ends_before_it_starts_is_damaged() -> None:
    # pypdf raises LimitReachedError("Invalid CID width range: ...") for it: damage, not size (review 1, 19.11.2026).
    data = one_page(stream(b"BT /F1 12 Tf <0041> Tj ET"), more={
        5: b"<< /Type /Font /Subtype /Type0 /BaseFont /Invented /Encoding /Identity-H /DescendantFonts [6 0 R] >>",
        6: b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Invented /CIDSystemInfo << /Registry (Adobe) "
           b"/Ordering (Identity) /Supplement 0 >> /W [10 5 500] >>"})

    error, _ = failure(data)

    assert (error.kind, str(error)) == ("damaged", DAMAGED)


def test_whatever_pypdf_prints_warns_or_logs_while_reading_is_held_back(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, caplog: pytest.LogCaptureFixture) -> None:
    real = pdf_module.PdfReader

    def noisy(*args, **kwargs):
        print(SECRET)
        print(SECRET, file=sys.stderr)
        warnings.warn(SECRET, UserWarning)
        logging.getLogger("pypdf._reader").error(SECRET)
        return real(*args, **kwargs)

    monkeypatch.setattr(pdf_module, "PdfReader", noisy)
    caplog.set_level(logging.DEBUG)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = pieces(WHOLE)

    assert found == [Piece(Page(1), f"{SECRET} on the first page\nand more")]
    assert capsys.readouterr() == ("", "")
    assert caught == [] and caplog.records == []


def test_a_line_of_spaces_or_nul_characters_is_blank() -> None:
    data = text_pdf([["first", "     ", "\x00\x00", "last"]])

    assert pieces(data) == [Piece(Page(1), "first\nlast")]
    assert resolve(data, PageLine(1, 2)) == "last"


# Review 1 (#670, 19.11.2026): the standard streams, the warning filters and the pypdf logger are global, so two
# reads at once must not see each other's quiet block.
THREADS = 8


def test_concurrent_reads_keep_pypdf_silent_and_restore_streams_and_logger(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    pypdf_logger = logging.getLogger("pypdf")
    saved_logger = pypdf_logger.level, pypdf_logger.handlers[:], pypdf_logger.propagate
    saved_stdout, saved_stderr, saved_filters = sys.stdout, sys.stderr, warnings.filters[:]
    real = pdf_module.PdfReader
    documents = [(WHOLE, [Piece(Page(1), f"{SECRET} on the first page\nand more")]),
                 (READABLE_NOISY, [Piece(Page(1), f"{SECRET} on the first page\nand more")]), (b"", "damaged")]

    for _ in range(3):
        # Without a lock all the threads meet here, inside their quiet blocks; with one, the first waits in vain and
        # the others pass the broken barrier at once.
        barrier = threading.Barrier(THREADS)

        def together(*args, **kwargs):
            try:
                barrier.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass
            print(SECRET)
            print(SECRET, file=sys.stderr)
            warnings.warn(SECRET, UserWarning)
            logging.getLogger("pypdf._reader").error(SECRET)
            return real(*args, **kwargs)

        monkeypatch.setattr(pdf_module, "PdfReader", together)

        def read(index: int) -> object:
            data, _ = documents[index % len(documents)]
            try:
                return pieces(data)
            except ReadError as error:
                return error.kind

        with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as pool:
            results = list(pool.map(read, range(THREADS)))

        assert results == [documents[index % len(documents)][1] for index in range(THREADS)]
        assert sys.stdout is saved_stdout and sys.stderr is saved_stderr
        assert warnings.filters == saved_filters
        assert (pypdf_logger.level, pypdf_logger.handlers, pypdf_logger.propagate) == saved_logger
    assert capsys.readouterr() == ("", "")


# Review 2 (#670, 19.11.2026): an interrupt or an exit inside pypdf is never turned into a ReadError, and the lock,
# the standard streams, the warning filters and the pypdf logger are restored on the way out.
@pytest.mark.parametrize("raised", [KeyboardInterrupt("stop"), SystemExit(7)], ids=["interrupt", "exit"])
@pytest.mark.parametrize("where", ["open", "extract"])
def test_an_interrupt_or_exit_inside_pypdf_passes_and_everything_is_restored(
        monkeypatch: pytest.MonkeyPatch, raised: BaseException, where: str) -> None:
    pypdf_logger = logging.getLogger("pypdf")
    saved_logger = pypdf_logger.level, pypdf_logger.handlers[:], pypdf_logger.propagate
    saved_stdout, saved_stderr, saved_filters = sys.stdout, sys.stderr, warnings.filters[:]

    def fails(*args, **kwargs):
        raise raised

    with monkeypatch.context() as patch:
        if where == "open":
            patch.setattr(pdf_module, "PdfReader", fails)
        else:
            patch.setattr(PageObject, "extract_text", fails)
        with pytest.raises(type(raised)) as reading:
            pieces(WHOLE)
        with pytest.raises(type(raised)) as resolving:
            resolve(WHOLE, Page(1))

    assert reading.value is raised and resolving.value is raised
    assert not pdf_module._LOCK.locked()
    assert pdf_module._LOCK.acquire(blocking=False)
    pdf_module._LOCK.release()
    assert sys.stdout is saved_stdout and sys.stderr is saved_stderr
    assert warnings.filters == saved_filters
    assert (pypdf_logger.level, pypdf_logger.handlers, pypdf_logger.propagate) == saved_logger
    assert pieces(WHOLE) == [Piece(Page(1), f"{SECRET} on the first page\nand more")]


def test_aligned_pdf_table_extracts_and_resolves_by_page_and_table() -> None:
    from genai_skopje.locators import PageTable, PageTableRow
    from genai_skopje.readers.pdf import PdfTable, extract_pdf_tables
    from pdffixtures import positioned_pdf

    long_prose = (
        "Field measurements exclude private courtyards smaller than fifty square metres across surveyed municipalities."
    )
    data = positioned_pdf([
        [(72, 740, "Executive overview of the municipal canopy census.")],
        [
            (72, 750, "Table 1: Urban Canopy"),
            (72, 732, "Zone"), (185, 732, "Trees [1]"), (295, 732, "Area (ha)"), (415, 732, "Share (%)"),
            (72, 716, "Centar"), (185, 716, "1,250"), (295, 716, "45.2"), (415, 716, "42.5%"),
            (72, 700, "Karpos"), (185, 700, "850"), (295, 700, "30.1"), (415, 700, "28.5%"),
            (72, 684, "Gazi Baba"), (185, 684, "620"), (415, 684, "19.0%"),
            (72, 648, long_prose),
            (72, 620, "District"), (200, 620, "Status"), (340, 620, "Priority"),
            (72, 604, "Aerodrom"), (200, 604, "Active"), (340, 604, "High"),
            (72, 588, "Butel"), (200, 588, "Planned"), (340, 588, "Medium"),
        ],
        [
            (72, 740, "Code"), (180, 740, "Count"),
            (72, 724, "P1"), (180, 724, "10"),
            (72, 708, "P2"), (180, 708, "20"),
        ],
    ], compress=True)

    # PDF.read stays 100% unchanged (Page locators).
    read_locs = [p.locator for p in pieces(data)]
    assert read_locs == [Page(1), Page(2), Page(3)]

    tables = extract_pdf_tables(given(data, "plan.pdf"), DEFAULTS)
    assert tables == [
        PdfTable(
            page=2,
            table=1,
            title="Table 1: Urban Canopy",
            headers=("Zone", "Trees [1]", "Area (ha)", "Share (%)"),
            rows=(
                ("Centar", "1,250", "45.2", "42.5%"),
                ("Karpos", "850", "30.1", "28.5%"),
                ("Gazi Baba", "620", "", "19.0%"),
            ),
        ),
        PdfTable(
            page=2,
            table=2,
            title="",
            headers=("District", "Status", "Priority"),
            rows=(
                ("Aerodrom", "Active", "High"),
                ("Butel", "Planned", "Medium"),
            ),
        ),
        PdfTable(
            page=3,
            table=1,
            title="",
            headers=("Code", "Count"),
            rows=(("P1", "10"), ("P2", "20")),
        ),
    ]

    expected_t1 = (
        "Zone | Trees [1] | Area (ha) | Share (%)\n"
        "Centar | 1,250 | 45.2 | 42.5%\n"
        "Karpos | 850 | 30.1 | 28.5%\n"
        "Gazi Baba | 620 |  | 19.0%"
    )
    assert resolve(data, PageTable(2, 1)) == expected_t1
    assert resolve(data, PageTable(2, 1), settings(max_chunk_chars=24)) == expected_t1[:24]
    assert resolve(data, PageTableRow(2, 1, 1)) == "Centar | 1,250 | 45.2 | 42.5%"
    assert resolve(data, PageTableRow(2, 1, 3)) == "Gazi Baba | 620 |  | 19.0%"
    assert resolve(data, PageTableRow(2, 1, 1), settings(max_chunk_chars=14)) == "Centar | 1,250"
    assert resolve(data, PageTable(2, 2)) == (
        "District | Status | Priority\nAerodrom | Active | High\nButel | Planned | Medium"
    )
    assert resolve(data, PageTable(1, 1)) is None
    assert resolve(data, PageTable(2, 3)) is None
    assert resolve(data, PageTable(4, 1)) is None
    assert resolve(data, PageTableRow(2, 1, 4)) is None
    assert resolve(data, PageTableRow(2, 3, 1)) is None

    # Guards in extract_pdf_tables mirror _extract_pages limits and errors.
    assert extract_pdf_tables(given(text_pdf([[]]), "scan.pdf"), DEFAULTS) == []
    with pytest.raises(ReadError, match="larger than"):
        extract_pdf_tables(given(data, "plan.pdf"), settings(max_pdf_bytes=len(data) - 1))
    with pytest.raises(ReadError, match="more than 2 pages"):
        extract_pdf_tables(given(data, "plan.pdf"), settings(max_pdf_pages=2))
    with pytest.raises(ReadError, match="characters of text"):
        extract_pdf_tables(given(data, "plan.pdf"), settings(max_pdf_text_chars=10))
    with pytest.raises(ReadError, match="encrypted"):
        extract_pdf_tables(given(encrypted("pw"), "plan.pdf"), DEFAULTS)
    with pytest.raises(ReadError, match="no pages"):
        extract_pdf_tables(given(text_pdf([]), "plan.pdf"), DEFAULTS)
    with pytest.raises(ReadError, match="cannot be read"):
        extract_pdf_tables(given(FLATE.replace(b"x\x9c", b"x\x9d"), "plan.pdf"), DEFAULTS)


def test_prose_and_unaligned_pdf_lines_are_never_guessed_as_tables() -> None:
    from genai_skopje.locators import PageTable
    from genai_skopje.readers.pdf import extract_pdf_tables
    from pdffixtures import positioned_pdf

    data = positioned_pdf([
        # Page 1: Two-column prose layout (even mentioning a year inside a 4-word prose phrase).
        [
            (72, 740, "The municipal green cadastre"), (310, 740, "covers public parks and trees"),
            (72, 724, "surveyed across central zones"), (310, 724, "during the 2026 field season"),
            (72, 708, "following standard field rules"), (310, 708, "established by local agencies"),
            (72, 692, "with verified canopy metrics"), (310, 692, "recorded in regional archives"),
        ],
        # Page 2: Unaligned / bridged segments that cross vertical column gutters, plus bullet prose.
        [
            (72, 740, "Item"), (180, 740, "Count"), (300, 740, "Share"),
            (72, 724, "Bridged description crossing column two"), (300, 724, "50%"),
            (72, 708, "Oak"), (180, 708, "120"), (300, 708, "50%"),
            (72, 670, "- Bullet one: 120 trees planted along the northern boulevard."),
            (72, 654, "- Bullet two: 85 shrubs added near the riverside walkway."),
        ],
        # Page 3: Only 2 aligned rows (< 3 minimum) and a 3-row block with >60-char prose cells.
        [
            (72, 740, "Zone"), (220, 740, "Trees"),
            (72, 724, "Centar"), (220, 724, "1250"),
            (72, 680, "A"), (120, 680, "This prose cell is intentionally longer than sixty characters so it cannot be a cell"),
            (72, 664, "B"), (120, 664, "10"),
            (72, 648, "C"), (120, 648, "20"),
        ],
        # Page 4: Sparse staggered 4-band lines (< 75% populated) and >20 bands.
        [
            (40, 740, "C1"), (140, 740, "10"),
            (240, 724, "C3"), (340, 724, "20"),
            (40, 708, "C1"), (340, 708, "30"),
            *[(20 + i * 26, y, str(i)) for y in (650, 634, 618) for i in range(21)],
        ],
    ])

    assert extract_pdf_tables(given(data, "prose.pdf"), DEFAULTS) == []
    assert resolve(data, PageTable(1, 1)) is None
    assert resolve(data, PageTable(2, 1)) is None
    assert resolve(data, PageTable(3, 1)) is None


def _rows_pdf(rows: list[list[str]], *, title: str = "") -> bytes:
    from pdffixtures import positioned_pdf

    items = [(72.0, 760.0, title)] if title else []
    for number, cells in enumerate(rows):
        items.extend((72.0 + 150.0 * column, 740.0 - 16.0 * number, text) for column, text in enumerate(cells) if text)
    return positioned_pdf([items])


def test_a_pdf_first_row_without_a_decimal_number_is_the_header_as_before_round_019b() -> None:
    from genai_skopje.readers.pdf import PdfTable, extract_pdf_tables

    # "253 (42.2)" is no number: the first row holds no number that is not whole, and is the header as in b1336eb.
    # The owner accepted this for such a first row of data (decision of 25.11.2026).
    lines = [["Parks", "253 (42.2)"], ["Gardens", "4 (0.7)"], ["Squares", "12 (2.0)"], ["Forests", "330 (55.1)"]]
    assert extract_pdf_tables(given(_rows_pdf(lines), "parks.pdf"), DEFAULTS) == [PdfTable(
        page=1, table=1, title="", headers=("Parks", "253 (42.2)"),
        rows=(("Gardens", "4 (0.7)"), ("Squares", "12 (2.0)"), ("Forests", "330 (55.1)")),
    )]

    # Text over a numeric column is a header, as before, even when another header cell holds a footnote digit.
    headed = [["Zone", "Trees [1]", "Area"], ["North", "120", "4.5"], ["South", "80", "3.0"]]
    [table] = extract_pdf_tables(given(_rows_pdf(headed), "headed.pdf"), DEFAULTS)
    assert (table.headers, table.rows) == (("Zone", "Trees [1]", "Area"), (("North", "120", "4.5"), ("South", "80", "3.0")))


@pytest.mark.parametrize(("lines", "headers"), [
    # A year in a header is no number of the row: the header stays, with its year.
    ([["Municipality", "Population 2021"], ["Centar", "45412"], ["Aerodrom", "77735"], ["Karpos", "63760"]],
     ("Municipality", "Population 2021")),
    # Units with a digit stay in the header.
    ([["Park", "Area m2", "Volume m3"], ["City", "12.5", "30"], ["Lake", "3.4", "12"], ["Forest", "8.0", "41"]],
     ("Park", "Area m2", "Volume m3")),
    # Whole numbers only, such as years, make the first row the header as in b1336eb.
    ([["Indicator", "2019", "2020"], ["Parks", "10", "12"], ["Trees", "500", "520"], ["Squares", "3", "4"]],
     ("Indicator", "2019", "2020")),
    # A decimal number in the first row over a column of codes, not of numbers: the 019b rule keeps it a header.
    ([["Zone", "2.5"], ["North", "P1"], ["South", "P2"], ["East", "P3"]], ("Zone", "2.5")),
], ids=["year_in_a_header", "units", "years", "decimal_over_codes"])
def test_a_pdf_first_row_of_text_or_whole_numbers_is_the_header(lines: list[list[str]], headers: tuple) -> None:
    from genai_skopje.readers.pdf import extract_pdf_tables

    [table] = extract_pdf_tables(given(_rows_pdf(lines), "headed.pdf"), DEFAULTS)
    assert (table.headers, table.rows) == (headers, tuple(tuple(row) for row in lines[1:]))


@pytest.mark.parametrize("lines", [
    [["Parks", "253", "42.2"], ["Gardens", "4", "0.7"], ["Squares", "12", "2.0"], ["Forests", "330", "55.1"]],
    # A code over a column of codes is no header either, when the columns of numbers hold numbers in the first row.
    [["P1", "City", "12.5"], ["P2", "Lake", "3.4"], ["P3", "Forest", "8.0"]],
], ids=["decimal", "code_and_decimal"])
def test_guard_a_pdf_first_row_with_a_decimal_number_over_numbers_is_data(lines: list[list[str]]) -> None:
    from genai_skopje.readers.pdf import extract_pdf_tables

    [table] = extract_pdf_tables(given(_rows_pdf(lines), "data.pdf"), DEFAULTS)
    assert (table.headers, table.rows) == (tuple(f"col_{j + 1}" for j in range(len(lines[0]))),
                                           tuple(tuple(row) for row in lines))


def test_a_bullet_list_in_a_pdf_is_no_table() -> None:
    from genai_skopje.readers.pdf import extract_pdf_tables

    for bullet in ("•", "-", "–"):
        lines = [[bullet, "N = North,"], [bullet, "S = South,"], [bullet, "E = East,"], [bullet, "W = West."]]
        assert extract_pdf_tables(given(_rows_pdf(lines), "legend.pdf"), DEFAULTS) == [], bullet
    numbered = [["-", "North", "12"], ["-", "South", "20"], ["-", "East", "30"]]
    assert extract_pdf_tables(given(_rows_pdf(numbered), "list.pdf"), DEFAULTS) == []
    # A negative number is no bullet.
    signed = [["Delta", "Zone"], ["-12.5", "North"], ["-20.5", "South"]]
    [table] = extract_pdf_tables(given(_rows_pdf(signed), "signed.pdf"), DEFAULTS)
    assert (table.headers, table.rows) == (("Delta", "Zone"), (("-12.5", "North"), ("-20.5", "South")))


def test_the_pdf_table_thresholds_are_reader_settings() -> None:
    from genai_skopje.readers.pdf import extract_pdf_tables

    headed = [["Zone", "Trees", "Area"], ["North", "120", "4.5"], ["South", "80", "3.0"]]
    data = _rows_pdf(headed, title="Table 1: Urban Canopy")

    def found(**changes: object) -> list:
        return extract_pdf_tables(given(data, "headed.pdf"), settings(**changes))

    assert DEFAULTS.pdf_table_min_rows == 3 and len(found()) == 1
    assert found(pdf_table_min_rows=4) == []
    assert DEFAULTS.pdf_table_max_columns == 20
    assert len(found(pdf_table_max_columns=3)) == 1 and found(pdf_table_max_columns=2) == []
    assert DEFAULTS.pdf_table_max_cell_chars == 60
    assert len(found(pdf_table_max_cell_chars=5)) == 1 and found(pdf_table_max_cell_chars=4) == []
    assert DEFAULTS.pdf_table_max_title_chars == 80
    assert found(pdf_table_max_title_chars=21)[0].title == "Table 1: Urban Canopy"
    assert found(pdf_table_max_title_chars=20)[0].title == ""
    assert DEFAULTS.pdf_table_bullets == ("•", "-", "–")
    # Only a block whose every line starts with a bullet and a letter is a list: one such line keeps the table.
    assert len(found(pdf_table_bullets=("Zone",))) == 1
    assert len(found(pdf_table_bullets=("North",))) == 1
    marked = _rows_pdf([["»", "North zone"], ["»", "South zone"], ["»", "East zone"]])
    assert len(extract_pdf_tables(given(marked, "marked.pdf"), DEFAULTS)) == 1
    assert extract_pdf_tables(given(marked, "marked.pdf"), settings(pdf_table_bullets=("»",))) == []

    # A row of two of three cells is filled to 2/3: under a share of 0.75 it is no full row.
    sparse = [["Zone", "Trees", "Area"], ["North", "120", ""], ["South", "80", ""], ["East", "60", "1"]]
    sparse_data = _rows_pdf(sparse)
    assert DEFAULTS.pdf_table_min_filled_share == 0.75 and DEFAULTS.pdf_table_min_full_rows_share == 0.8
    assert extract_pdf_tables(given(sparse_data, "sparse.pdf"), DEFAULTS) == []
    assert len(extract_pdf_tables(given(sparse_data, "sparse.pdf"), settings(pdf_table_min_filled_share=0.6))) == 1
    # Two full rows of four: a share of 0.5 is met, 0.6 is not.
    assert len(extract_pdf_tables(given(sparse_data, "sparse.pdf"), settings(pdf_table_min_full_rows_share=0.5))) == 1
    assert extract_pdf_tables(given(sparse_data, "sparse.pdf"), settings(pdf_table_min_full_rows_share=0.6)) == []

    # Values of more words than pdf_table_max_value_words are no numbers or codes.
    worded = [["Zone", "Count"], ["North", "about 12 old trees"], ["South", "about 20 old trees"]]
    worded_data = _rows_pdf(worded)
    assert DEFAULTS.pdf_table_max_value_words == 3
    assert extract_pdf_tables(given(worded_data, "worded.pdf"), DEFAULTS) == []
    assert len(extract_pdf_tables(given(worded_data, "worded.pdf"), settings(pdf_table_max_value_words=4))) == 1


@pytest.mark.parametrize("lines", [
    # A lone dash in a column of numbers is a cell without data.
    [["Trees", "Area", "Share"], ["10", "1.5", "20"], ["–", "2.5", "30"], ["30", "3.5", "50"]],
    [["Trees", "Area"], ["10", "1.5"], ["-", "2.5"], ["30", "3.5"]],
    # A minus with a space before a number is a sign.
    [["Change", "Zone"], ["– 2.5", "North"], ["+ 1.5", "South"], ["– 0.5", "East"]],
], ids=["en_dash_cell", "hyphen_cell", "spaced_sign"])
def test_a_dash_before_a_number_keeps_the_pdf_table_as_before_round_019b(lines: list[list[str]]) -> None:
    from genai_skopje.readers.pdf import extract_pdf_tables

    # The tables b1336eb read from the same lines.
    [table] = extract_pdf_tables(given(_rows_pdf(lines), "dash.pdf"), DEFAULTS)
    assert (table.headers, table.rows) == (tuple(lines[0]), tuple(tuple(row) for row in lines[1:]))


def test_a_dash_under_an_empty_label_keeps_the_pdf_table() -> None:
    from pdffixtures import positioned_pdf

    from genai_skopje.readers.pdf import extract_pdf_tables

    # The empty label is a text item of its own, as in the reviewer's probe: b1336eb found one table here.
    lines = [["Zone", "Trees", "Area"], ["North", "10", "1.5"], ["", "–", "2.5"], ["East", "30", "3.5"], ["West", "40", "4.5"]]
    data = positioned_pdf([[
        (72.0 + 120.0 * column, 740.0 - 16.0 * number, text)
        for number, cells in enumerate(lines) for column, text in enumerate(cells)
    ]])
    [table] = extract_pdf_tables(given(data, "empty_label.pdf"), DEFAULTS)
    assert any("–" in row for row in table.rows)


def test_a_block_that_mixes_bullet_lines_and_other_lines_is_no_bullet_list() -> None:
    from genai_skopje.readers.pdf import extract_pdf_tables

    # The first line has no bullet: the block is a table, the dashes stay in its cells (decision of 25.11.2026).
    lines = [["Zone", "Trees"], ["– North", "12"], ["– South", "20"], ["– East", "30"]]
    [table] = extract_pdf_tables(given(_rows_pdf(lines), "list.pdf"), DEFAULTS)
    assert (table.headers, table.rows) == (tuple(lines[0]), tuple(tuple(row) for row in lines[1:]))


@pytest.mark.parametrize("lines", [
    # A lone dash is a code without data in a row that has text after it.
    [["Code", "Park", "Area"], ["P1", "City", "12.5"], ["-", "Lake", "3.4"], ["P3", "Forest", "8.0"]],
    # A sign before a number, with a unit after it.
    [["Change", "Zone"], ["+ 2.5 ha", "North"], ["– 1.5 ha", "South"], ["+ 0.5 ha", "East"]],
], ids=["dash_code", "signed_change"])
def test_a_dash_cell_or_a_sign_before_a_number_never_rejects_the_pdf_table(lines: list[list[str]]) -> None:
    from genai_skopje.readers.pdf import extract_pdf_tables

    [table] = extract_pdf_tables(given(_rows_pdf(lines), "dash.pdf"), DEFAULTS)
    assert (table.headers, table.rows) == (tuple(lines[0]), tuple(tuple(row) for row in lines[1:]))


@pytest.mark.parametrize("lines", [
    [["-", "North zone"], ["-", "South zone"], ["-", "East zone"]],
    [["- North", "12"], ["- South", "20"], ["- East", "30"]],
    [["•", "North", "12"], ["•", "South", "20"], ["•", "East", "30"]],
], ids=["dash_own_segment", "dash_in_the_cell", "dot"])
def test_guard_a_block_whose_every_line_is_a_bullet_and_text_is_no_table(lines: list[list[str]]) -> None:
    from genai_skopje.readers.pdf import extract_pdf_tables

    assert extract_pdf_tables(given(_rows_pdf(lines), "list.pdf"), DEFAULTS) == []
