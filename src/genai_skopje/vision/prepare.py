"""The descriptions of one question, before its retrieval (round 013, 23.11.2026).

The images of a question are its JPEG and PNG sources, and the scanned pages of its PDF documents (a page whose text
layer has fewer than ocr_min_page_text_chars characters, as the PDF reader decides for its OCR), in the order of the
question's source IDs and then of the pages (decision O5 of 23.11.2026); one content is looked at once, and images
inside an archive are not looked at. An image is described when the readers give it fewer than min_ocr_chars
characters of OCR text, on its page 1 (none when the source cannot be read; the metadata pieces of the JPEG reader
do not count, 23.11.2026), or when the question holds one of describe_words, as a whole word in any case. At most
max_calls_per_question images spend a call (or a charge from the cache); the next ones are skipped with vision_limit.
With vision off every image is skipped with vision_off, and with a model that cannot see with vision_no_capability;
no call is made then. A scanned page is rendered to PNG with pypdfium2 at
render_dpi, within max_image_pixels; one that cannot be rendered is vision_damaged.
"""

import functools
import io
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from genai_skopje.budget import QuestionBudget, RunLog
from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.locators import Description, Page, PageLine, PageLines
from genai_skopje.model.server import ModelServer
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.dispatch import read_source, source_input
from genai_skopje.readers.ocr import _PDFIUM_LOCK, JPEG_MAGIC, PNG_MAGIC, _pdfium_call, package, render_scale
# The PDF reader's own reading of the text layer, without its OCR: the same pages are scanned for both.
from genai_skopje.readers.pdf import _LOCK, _call_pypdf, _pages, _quiet_pypdf
from genai_skopje.sources import source_path
from genai_skopje.vision.config import VisionSettings
from genai_skopje.vision.describe import DAMAGED, TOO_LARGE, describe_image
from genai_skopje.vision.view import View

OFF = "vision_off"
NO_CAPABILITY = "vision_no_capability"
LIMIT = "vision_limit"
_PDF_MAGIC = b"%PDF-"


@dataclass(frozen=True)
class VisionReport:
    view: View
    # The images of the question, described or not.
    images: int = 0
    # Attempts sent to the server, descriptions charged from the cache, and the generated tokens of both.
    calls: int = 0
    cached: int = 0
    tokens: int = 0
    skipped: tuple[str, ...] = ()
    resized: tuple[str, ...] = ()

    @property
    def used(self) -> int:
        """The calls of the question's budget the descriptions took."""
        return self.calls + self.cached

    def counters(self) -> dict[str, object]:
        """The counters of the answer line; none for a question without images."""
        if not self.images:
            return {}
        out: dict[str, object] = {
            "vision_calls": self.calls,
            "vision_cached": self.cached,
            "vision_tokens": self.tokens,
            "vision_skipped": list(self.skipped),
        }
        if self.resized:
            out["vision_resized"] = list(self.resized)
        return out


@dataclass(frozen=True)
class _Image:
    source: Source
    # The page of a PDF document, from 1; None for an image source.
    page: int | None


def _asks(text: str, words: Sequence[str]) -> bool:
    if not words:
        return False
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(word) for word in words) + r")(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


@functools.lru_cache(maxsize=64)
def _scanned(path: Path, name: str, sha256: str, settings: ReaderSettings) -> tuple[int, ...]:
    """The pages of a PDF document whose text layer has fewer than ocr_min_page_text_chars characters; none when the
    document cannot be read. Kept for the process by its content: every question of a run asks again."""
    inp = Input.from_path(path, name)
    if inp.size > settings.max_pdf_bytes:
        return ()
    try:
        with _LOCK, _quiet_pypdf(), inp.open() as handle:
            pages, _ = _pages(inp, _call_pypdf(inp.name, lambda: PdfReader(handle, strict=False)), settings)
    except ReadError:
        return ()
    return tuple(number for number, lines in enumerate(pages, start=1)
                 if len("\n".join(lines)) < settings.ocr_min_page_text_chars)


def _images(data_dir: Path, source: Source, settings: ReaderSettings) -> list[_Image]:
    try:
        path = source_path(data_dir, source)
        head = Input.from_path(path, source.original_file).head(len(PNG_MAGIC))
    except (DataError, OSError):
        return []
    if head.startswith((JPEG_MAGIC, PNG_MAGIC)):
        return [_Image(source, None)]
    if head.startswith(_PDF_MAGIC):
        return [_Image(source, page) for page in _scanned(path, source.original_file, source.sha256, settings)]
    return []


def _page_of(locator: object) -> int | None:
    match locator:
        case Page(page) | PageLine(page, _) | PageLines(page, _, _):
            return page
    return None


def _text_chars(data_dir: Path, source: Source, settings: ReaderSettings,
                cache_dir: Path | None) -> dict[int | None, int]:
    """The characters the readers give a source, by page; none when it cannot be read."""
    found: dict[int | None, int] = {}
    try:
        for chunk in read_source(data_dir, source, settings, cache_dir):
            page = _page_of(chunk.piece.locator)
            found[page] = found.get(page, 0) + len(chunk.piece.text)
    except (DataError, OSError):
        return {}
    return found


def _png(document: object, index: int, vision: VisionSettings) -> tuple[bytes, tuple[int, int]]:
    page = document[index]  # type: ignore[index]
    try:
        pt_w, pt_h = page.get_size()
        nat_size = (max(1, round(pt_w * vision.render_dpi / 72)), max(1, round(pt_h * vision.render_dpi / 72)))
        bitmap = page.render(scale=render_scale(pt_w, pt_h, vision.render_dpi, vision.max_image_pixels))
        try:
            buffer = io.BytesIO()
            bitmap.to_pil().save(buffer, "PNG")
            return buffer.getvalue(), nat_size
        finally:
            bitmap.close()
    finally:
        page.close()


def _pdfium() -> object:
    """pypdfium2; any failure to load it (a DLL ctypes cannot load, a broken package) is a page that cannot be
    rendered, never a crash of the run (23.11.2026). KeyboardInterrupt and SystemExit pass."""
    try:
        return package("pypdfium2", "pypdfium2")
    except ReadError:
        raise
    except Exception as error:
        raise ReadError("unsupported", f"pypdfium2 cannot be loaded ({type(error).__name__}).") from None


def _rendered(data: bytes, page: int, name: str, vision: VisionSettings) -> tuple[bytes, tuple[int, int]]:
    pdfium = _pdfium()
    document = _pdfium_call(name, lambda: pdfium.PdfDocument(data))  # type: ignore[attr-defined]
    try:
        return _pdfium_call(name, lambda: _png(document, page - 1, vision))
    finally:
        with _PDFIUM_LOCK:
            document.close()


def _image_bytes(data_dir: Path, image: _Image, settings: ReaderSettings, cache_dir: Path | None,
                 vision: VisionSettings) -> tuple[bytes | None, tuple[int, int] | None, str | None]:
    """The bytes to describe: the image source's own, or a PNG of the page; a skip code when they cannot be had."""
    try:
        inp = source_input(data_dir, image.source, settings, cache_dir)
        if image.page is None:
            # An image source has its own byte limit, not the one of the raster reader (round 019b, 25.11.2026).
            byte_cap = vision.max_source_bytes if vision.downscale_to_quota else vision.max_image_bytes
            if inp.size > byte_cap:
                return None, None, TOO_LARGE
            with inp.open() as handle:
                return handle.read(), None, None
        with inp.open() as handle:
            data = handle.read()
        png_bytes, nat_size = _rendered(data, image.page, inp.name, vision)
        return png_bytes, nat_size, None
    except (DataError, OSError):
        return None, None, DAMAGED


def _question_images(question: Question, manifest: Mapping[str, Source], data_dir: Path,
                     settings: ReaderSettings) -> list[_Image]:
    images, seen = [], set()
    for source_id in question.source_ids:
        source = manifest.get(source_id)
        for image in [] if source is None else _images(data_dir, source, settings):
            if (image.source.sha256, image.page) not in seen:
                seen.add((image.source.sha256, image.page))
                images.append(image)
    return images


def prepare_question(question: Question, manifest: Mapping[str, Source], data_dir: Path, cache_dir: Path | None,
                     reader_settings: ReaderSettings, vision_settings: VisionSettings, *, server: ModelServer,
                     budget: QuestionBudget, log: RunLog | None, capable: bool,
                     sleep: Callable[[float], None] = time.sleep) -> VisionReport:
    """The descriptions `question` admits, and what they cost; `capable` says whether the model can see."""
    empty = View({}, reader_settings.max_chunk_chars)
    images = _question_images(question, manifest, data_dir, reader_settings)
    if not images:
        return VisionReport(empty)
    if not vision_settings.enabled or not capable:
        code = OFF if not vision_settings.enabled else NO_CAPABILITY
        return VisionReport(empty, len(images), skipped=(code,) * len(images))
    asked = _asks(question.question, vision_settings.describe_words)
    texts: dict[str, dict[int | None, int]] = {}
    admitted: dict[str, list[tuple[Description, str]]] = {}
    calls = cached = tokens = spent = 0
    skipped: list[str] = []
    resized: list[str] = []
    for image in images:
        if not asked:
            source = image.source
            if source.source_id not in texts:
                texts[source.source_id] = _text_chars(data_dir, source, reader_settings, cache_dir)
            found = texts[source.source_id]
            # The OCR text of an image is all on its page 1; a JPEG's metadata pieces have no page and do not count.
            chars = found.get(1 if image.page is None else image.page, 0)
            if chars >= vision_settings.min_ocr_chars:
                continue
        if spent >= vision_settings.max_calls_per_question:
            skipped.append(LIMIT)
            continue
        data, nat_size, err_skip = _image_bytes(data_dir, image, reader_settings, cache_dir, vision_settings)
        if err_skip is not None:
            skipped.append(err_skip)
            continue
        assert data is not None
        described = describe_image(data, server=server, budget=budget, log=log, vision=vision_settings,
                                   cache_dir=cache_dir, sleep=sleep, natural_size=nat_size)
        calls, cached, tokens = calls + described.calls, cached + described.cached, tokens + described.tokens
        spent += bool(described.calls or described.cached)
        if described.text is None:
            assert described.skip is not None
            skipped.append(described.skip)
            continue
        if described.resized is not None:
            resized.append(described.resized)
        admitted.setdefault(image.source.sha256, []).append((Description(image.page), described.text))
    descriptions = {sha256: tuple(found) for sha256, found in admitted.items()}
    return VisionReport(View(descriptions, reader_settings.max_chunk_chars), len(images), calls, cached, tokens,
                        tuple(skipped), tuple(resized))
