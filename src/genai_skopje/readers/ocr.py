"""Text of JPEG and PNG images read by deterministic OCR, with no generative model (round 013, 23.11.2026).

The OCR runs only when `ocr_models_dir` is set, on the models pinned by `ocr_models_sha256`; it makes no model call
and uses no tokens. numpy, onnxruntime and Pillow are imported only when an image is read, never with this module.

The models, each with its licence:
- `doc_ori.onnx` (page orientation, PP-LCNet) and `textline_ori.onnx` (line orientation, PP-LCNet): PaddleOCR,
  Apache-2.0.
- `det_server.onnx` or `det_mobile.onnx` (text detection, PP-OCRv5 DB): PaddleOCR, Apache-2.0.
- `mixL.onnx` with its characters `mixL.yml` (CTC recognition of Macedonian Cyrillic and Latin): the recognizer mixL
  is fine-tuned from a public Macedonian OCR model (CC-BY-4.0) and PaddleOCR (Apache-2.0); the attribution the
  licences require is in the README.

An image is one page: a piece cited as "page 1" when its text fits in max_chunk_chars, else pieces cited as
"page 1, line N" or "page 1, lines A-B". A reader chosen for an image by its content keeps its own pieces, and the
OCR pieces follow them. Only a source's own image file is read; images inside an archive are not.

A PDF page whose text layer has fewer than ocr_min_page_text_chars characters is rendered with pypdfium2 and read by
OCR, at most ocr_max_pages of them per document in page order; lines the OCR finds take the place of the page's own.
Without a usable OCR (no models, no pin, no package, a page pdfium cannot render), or when its OCR runs out of time,
the PDF reads as without OCR; an image out of time is too_large.
"""

import contextlib
import functools
import io
import math
import threading
from collections.abc import Callable, Iterator, Sequence

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Locator, Page, PageLine, PageLines
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.ocrengine import Deadline, OcrTimeout, get_engine
from genai_skopje.readers.ocrmath import numpy
from genai_skopje.readers.ocrmath import ocr_package as package
from genai_skopje.readers.text import Packer

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
Chooser = Callable[[Input, ReaderSettings], ReaderSpec]
_POINTS_PER_INCH = 72.0
# PDFium is not thread-safe: one call into it at a time.
_PDFIUM_LOCK = threading.Lock()


def decode_image(data: bytes, name: str, settings: ReaderSettings) -> object:
    """The (h, w, 3) RGB pixels of an image; more than ocr_max_image_pixels is too_large, checked before the pixels
    are decoded."""
    pil = package("PIL.Image", "Pillow")
    np = numpy()
    try:
        with pil.open(io.BytesIO(data)) as image:
            width, height = image.size
            if width * height > settings.ocr_max_image_pixels:
                raise ReadError("too_large", f"{name} has more than {settings.ocr_max_image_pixels} pixels.")
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except ReadError:
        raise
    except pil.DecompressionBombError:
        raise ReadError("too_large", f"{name} has more pixels than Pillow opens safely.") from None
    except Exception:
        raise ReadError("damaged", f"{name} cannot be decoded as an image.") from None


@contextlib.contextmanager
def _cannot_run(name: str) -> Iterator[None]:
    """The boundary of the OCR of one source (review 4, 23.11.2026), at its two starts: an image and the scanned
    pages of a PDF. A ReadError passes as it is (a time-out, a limit, a damaged image); any other Exception, of the
    load or of the reading, is an OCR that cannot run, named by the source and the type of the error only, never by
    its message or a path. KeyboardInterrupt and SystemExit pass."""
    try:
        yield
    except ReadError:
        raise
    except Exception as error:
        raise ReadError("unsupported", f"{name}: OCR cannot run ({type(error).__name__}).") from None


def _image_lines(inp: Input, settings: ReaderSettings) -> list[str]:
    if not settings.ocr_models_dir:
        raise ReadError("unsupported", f"{inp.name} is an image; OCR is not configured.")
    with _cannot_run(inp.name):
        limit = settings.ocr_max_image_bytes
        with inp.open() as handle:
            data = handle.read(limit + 1)
        if len(data) > limit:
            raise ReadError("too_large", f"{inp.name} is larger than {limit} bytes.")
        img = decode_image(data, inp.name, settings)
        engine = get_engine(settings)
        lines = engine.read_page_lines(img, Deadline(settings.ocr_timeout_seconds, inp.name))
    if not lines:
        raise ReadError("unsupported", f"{inp.name} has no text the OCR could read.")
    return lines


def _locate(first: int, last: int) -> Locator:
    return PageLine(1, first) if first == last else PageLines(1, first, last)


def _pieces(lines: list[str], settings: ReaderSettings) -> Iterator[Piece]:
    whole = "\n".join(lines)
    if len(whole) <= settings.max_chunk_chars:
        yield Piece(Page(1), whole)
        return
    packer = Packer(settings.max_chunk_chars, _locate)
    for number, line in enumerate(lines, start=1):
        yield from packer.add(number, line)
    yield from packer.flush()


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    return _pieces(_image_lines(inp, settings), settings)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    lines = _image_lines(inp, settings)
    match locator:
        case Page(1):
            first, last = 1, len(lines)
        case PageLine(1, line):
            first = last = line
        case PageLines(1, first, last):
            pass
        case _:
            return None
    if not 1 <= first <= last <= len(lines):
        return None
    return "\n".join(lines[first - 1:last])[:settings.max_chunk_chars]


IMAGE_OCR = ReaderSpec("image", 1, _read, _resolve, None)


@functools.cache
def _with_ocr(spec: ReaderSpec) -> ReaderSpec:
    """`spec` with the OCR pieces after its own; an OCR that fails gives none, and leaves the reader's pieces."""

    def read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
        yield from spec.read(inp, settings)
        try:
            lines = _image_lines(inp, settings)
        except ReadError:
            return
        yield from _pieces(lines, settings)

    def resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
        found = spec.resolve(inp, locator, settings)
        if found is not None:
            return found
        try:
            return _resolve(inp, locator, settings)
        except ReadError:
            return None

    return ReaderSpec(spec.name, spec.version, read, resolve, spec.encoding)


def with_image_text(choose: Chooser) -> Chooser:
    """The reader choice with the text of JPEG and PNG images when OCR is configured: an image no reader reads gets
    IMAGE_OCR, and a reader chosen for an image is followed by the OCR pieces. Without OCR nothing changes."""

    @functools.wraps(choose)
    def chosen(inp: Input, settings: ReaderSettings) -> ReaderSpec:
        # Only a source's own file: archive members, which have no path, are out of scope (decision O5 of
        # 23.11.2026).
        if not settings.ocr_models_dir or inp.path is None or not inp.head(
                max(settings.sniff_bytes, len(PNG_MAGIC))).startswith((JPEG_MAGIC, PNG_MAGIC)):
            return choose(inp, settings)
        try:
            spec = choose(inp, settings)
        except ReadError as error:
            if error.kind != "unsupported":
                raise
            return IMAGE_OCR
        return _with_ocr(spec)

    return chosen


def render_scale(width: float, height: float, dpi: int, max_pixels: int) -> float:
    """The scale of a page of width x height points at `dpi`, lowered until PDFium's bitmap of ceil(width * scale) x
    ceil(height * scale) pixels holds at most `max_pixels`."""
    scale = dpi / _POINTS_PER_INCH
    while math.ceil(width * scale) * math.ceil(height * scale) > max_pixels:
        scale = min(scale * 0.99, math.sqrt(max_pixels / (width * height)))
    return scale


def _pdfium_call[T](name: str, call: Callable[[], T]) -> T:
    with _PDFIUM_LOCK:
        try:
            return call()
        except Exception:
            raise ReadError("unsupported", f"{name} cannot be rendered.") from None


def _render(document: object, index: int, settings: ReaderSettings) -> object:
    np = numpy()
    page = document[index]
    try:
        bitmap = page.render(scale=render_scale(*page.get_size(), settings.ocr_dpi, settings.ocr_max_image_pixels))
        try:
            return np.asarray(bitmap.to_pil().convert("RGB"), dtype=np.uint8)
        finally:
            bitmap.close()
    finally:
        page.close()


def _ocr_pages(inp: Input, indices: Sequence[int], settings: ReaderSettings) -> dict[int, list[str]]:
    with _cannot_run(inp.name):
        return _read_pages(inp, indices, settings)


def _read_pages(inp: Input, indices: Sequence[int], settings: ReaderSettings) -> dict[int, list[str]]:
    engine = get_engine(settings)
    pdfium = package("pypdfium2", "pypdfium2")
    # A rendered page becomes pixels through Pillow, which must load as for an image.
    package("PIL.Image", "Pillow")
    with inp.open() as handle:
        data = handle.read()
    deadline = Deadline(settings.ocr_timeout_seconds, inp.name)
    document = _pdfium_call(inp.name, lambda: pdfium.PdfDocument(data))
    try:
        found = {}
        for index in indices:
            deadline.check()
            img = _pdfium_call(inp.name, lambda: _render(document, index, settings))
            found[index] = engine.read_page_lines(img, deadline)
        return found
    finally:
        with _PDFIUM_LOCK:
            document.close()


def ocr_scanned_pages(inp: Input, pages: list[list[str]], total: int,
                      settings: ReaderSettings) -> tuple[list[list[str]], int]:
    """The pages and their characters with the OCR lines of the pages with too little text. An OCR that cannot run
    or runs out of time leaves the pages as they are; more text than max_pdf_text_chars is too_large."""
    scanned = [index for index, lines in enumerate(pages)
               if len("\n".join(lines)) < settings.ocr_min_page_text_chars][:settings.ocr_max_pages]
    if not scanned:
        return pages, total
    try:
        found = _ocr_pages(inp, scanned, settings)
    except OcrTimeout:
        # Out of time: the text layer stays and no OCR line at all, not even of the pages read in time.
        return pages, total
    except ReadError as error:
        if error.kind != "unsupported":
            raise
        return pages, total
    pages = list(pages)
    for index, lines in found.items():
        if lines:
            total += len("\n".join(lines)) - len("\n".join(pages[index]))
            pages[index] = lines
    if total > settings.max_pdf_text_chars:
        raise ReadError("too_large", f"{inp.name} has more than {settings.max_pdf_text_chars} characters of text.")
    return pages, total
