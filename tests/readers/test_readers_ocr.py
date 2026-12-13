"""Images read by OCR (round 013, 23.11.2026): IMAGE_OCR and the image hook of the reader choice, over fake ONNX
sessions and images drawn in the tests. No real model is run."""

import importlib
import io
import math
import os
import subprocess
import sys
import zipfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import load_manifest
from genai_skopje.locators import Line, Lines, Locator, Page, PageLine, PageLines, TableHeader, TableRow
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError, cache, ocr, ocrengine
from genai_skopje.readers.dispatch import choose_reader, read_source, resolve_source
from genai_skopje.readers.jpeg import JPEG as JPEG_READER
from genai_skopje.readers.pdf import PDF
from genai_skopje.readers.tables import TABLE
from genai_skopje.retrieval import store
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.tools.config import load_tool_settings
from ocrfixtures import CHARSET_YML, Clock, FakePdfium, fake_onnxruntime, model_files, page, pin_of, roles
from pdffixtures import build, stream, text_pdf
from readerfixtures import DEFAULTS, given, settings, source_dir

RECTS = ((20, 20, 120, 40, 10), (300, 20, 380, 40, 40), (20, 120, 140, 140, 70))
TEXTS = {10: "Парцела", 40: "350", 70: "Центар", 100: "ок"}
LINES = "Парцела  350\nЦентар"


def encoded(img: np.ndarray, kind: str = "PNG") -> bytes:
    out = io.BytesIO()
    Image.fromarray(img).save(out, kind, **({"quality": 100, "subsampling": 0} if kind == "JPEG" else {}))
    return out.getvalue()


PNG = encoded(page(400, 200, *RECTS))
JPEG = encoded(page(400, 200, *RECTS), "JPEG")
BLANK_PNG = encoded(page(400, 200))
THREE_LINES = encoded(page(400, 210, *RECTS, (20, 170, 60, 190, 100)))


@pytest.fixture(autouse=True)
def no_engines() -> Iterator[None]:
    ocrengine.clear_engines()
    yield
    ocrengine.clear_engines()


@pytest.fixture
def ort(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = fake_onnxruntime(roles(TEXTS))
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return module


@pytest.fixture
def on(tmp_path: Path, ort: ModuleType) -> ReaderSettings:
    """The reader settings with OCR configured and pinned."""
    folder = model_files(tmp_path / "ocr")
    return settings(ocr_models_dir=str(folder), ocr_models_sha256=pin_of(folder))


def stored(folder: Path, data: bytes, name: str) -> Input:
    """A top-level source: read from a file, as every source of the manifest is. A member of an archive has no path
    and gets no OCR (review 1, decision O5 of 23.11.2026)."""
    (folder / "top").mkdir(exist_ok=True)
    (folder / "top" / name).write_bytes(data)
    return Input.from_path(folder / "top" / name)


def kind_of(call, *args) -> tuple[str, str]:
    with pytest.raises(ReadError) as error:
        result = call(*args)
        if isinstance(result, Iterator):
            list(result)
    return error.value.kind, str(error.value)


@pytest.mark.parametrize("data, name", [(PNG, "plan.png"), (PNG, "plan.txt")], ids=["png", "png-named-txt"])
def test_an_image_with_ocr_configured_is_read_as_one_page(on: ReaderSettings, tmp_path: Path, data: bytes,
                                                         name: str) -> None:
    spec = choose_reader(stored(tmp_path, data, name), on)

    assert spec is ocr.IMAGE_OCR and (spec.name, spec.version, spec.encoding) == ("image", 1, None)
    assert list(spec.read(given(data, name), on)) == [Piece(Page(1), LINES)]


def test_a_jpeg_with_ocr_configured_gives_its_metadata_then_its_ocr_page(on: ReaderSettings, tmp_path: Path) -> None:
    # Since the merge with round 012 a JPEG has its metadata reader; the OCR pieces follow its pieces (23.11.2026).
    spec = choose_reader(stored(tmp_path, JPEG, "plan.jpg"), on)
    metadata = list(JPEG_READER.read(given(JPEG, "plan.jpg"), on))

    assert (spec.name, spec.version, spec.encoding) == (JPEG_READER.name, JPEG_READER.version, JPEG_READER.encoding)
    assert [piece.locator for piece in metadata] == [TableHeader("image_metadata"), TableRow("image_metadata", 1)]
    assert list(spec.read(given(JPEG, "plan.jpg"), on)) == [*metadata, Piece(Page(1), LINES)]


@pytest.mark.parametrize("locator, text", [
    (Page(1), LINES), (PageLine(1, 1), "Парцела  350"), (PageLine(1, 2), "Центар"), (PageLines(1, 1, 2), LINES),
    (Page(2), None), (PageLine(1, 3), None), (PageLines(1, 2, 3), None), (PageLine(2, 1), None),
    (PageLines(2, 1, 1), None), (Line(1), None), (Lines(1, 2), None),
])
def test_an_image_resolves_its_page_and_lines(on: ReaderSettings, locator: Locator, text: str | None) -> None:
    assert ocr.IMAGE_OCR.resolve(given(PNG, "plan.png"), locator, on) == text


def test_a_longer_text_is_packed_into_line_pieces_that_resolve(on: ReaderSettings) -> None:
    narrow = replace(on, max_chunk_chars=12)

    pieces = list(ocr.IMAGE_OCR.read(given(THREE_LINES, "plan.png"), narrow))

    assert pieces == [Piece(PageLine(1, 1), "Парцела  350"), Piece(PageLines(1, 2, 3), "Центар\nок")]
    assert [ocr.IMAGE_OCR.resolve(given(THREE_LINES, "plan.png"), piece.locator, narrow)
            for piece in pieces] == [piece.text for piece in pieces]


def test_the_text_exactly_at_max_chunk_chars_is_one_page_piece(on: ReaderSettings) -> None:
    exact = replace(on, max_chunk_chars=len(LINES))

    assert list(ocr.IMAGE_OCR.read(given(PNG, "plan.png"), exact)) == [Piece(Page(1), LINES)]


# Guard tests: without OCR configured an image is refused exactly as before round 013.
def test_without_ocr_a_png_is_still_a_binary_file_no_reader_knows() -> None:
    assert kind_of(choose_reader, given(PNG, "plan.png"), DEFAULTS) == (
        "unsupported", "plan.png is a binary file of a kind no reader knows.")


def test_without_ocr_a_jpeg_is_read_by_its_metadata_reader_alone(tmp_path: Path) -> None:
    # Since the merge with round 012 (23.11.2026); before it a JPEG was unsupported.
    inp = stored(tmp_path, JPEG, "plan.jpg")

    assert choose_reader(inp, DEFAULTS) is JPEG_READER
    assert [piece.locator for piece in JPEG_READER.read(inp, DEFAULTS)] == [TableHeader("image_metadata"),
                                                                           TableRow("image_metadata", 1)]


def test_image_ocr_without_ocr_configured_is_unsupported() -> None:
    kind, message = kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), DEFAULTS)

    assert (kind, message) == ("unsupported", "plan.png is an image; OCR is not configured.")


def test_content_that_is_no_image_keeps_the_chosen_reader(on: ReaderSettings) -> None:
    assert choose_reader(given("a,b\n1,2\n", "t.csv"), on) is TABLE


def jpeg_reader(read_text: str = "Camera: X") -> ReaderSpec:
    """A stand-in for a reader of JPEG metadata: one piece at line 1."""
    return ReaderSpec("jpeg", 2, lambda inp, chosen: iter([Piece(Line(1), read_text)]),
                      lambda inp, locator, chosen: read_text if locator == Line(1) else None, None)


def test_a_reader_chosen_for_an_image_is_followed_by_the_ocr_pieces(on: ReaderSettings, tmp_path: Path) -> None:
    inner = jpeg_reader()
    chooser = ocr.with_image_text(lambda inp, chosen: inner)

    spec = chooser(stored(tmp_path, JPEG, "plan.jpg"), on)

    assert (spec.name, spec.version, spec.encoding) == ("jpeg", 2, None)
    assert list(spec.read(given(JPEG, "plan.jpg"), on)) == [Piece(Line(1), "Camera: X"), Piece(Page(1), LINES)]
    assert spec.resolve(given(JPEG, "plan.jpg"), Line(1), on) == "Camera: X"
    assert spec.resolve(given(JPEG, "plan.jpg"), PageLine(1, 2), on) == "Центар"
    assert spec.resolve(given(JPEG, "plan.jpg"), Page(3), on) is None
    assert chooser(stored(tmp_path, JPEG, "plan.jpg"), on) is spec


def test_a_failed_ocr_leaves_the_chosen_readers_own_pieces(on: ReaderSettings, tmp_path: Path) -> None:
    unpinned = replace(on, ocr_models_sha256="")
    spec = ocr.with_image_text(lambda inp, chosen: jpeg_reader())(stored(tmp_path, JPEG, "plan.jpg"), unpinned)

    assert list(spec.read(given(JPEG, "plan.jpg"), unpinned)) == [Piece(Line(1), "Camera: X")]
    assert spec.resolve(given(JPEG, "plan.jpg"), Page(1), unpinned) is None


def test_a_damaged_image_from_the_chooser_stays_damaged(on: ReaderSettings, tmp_path: Path) -> None:
    def chooser(inp: Input, chosen: ReaderSettings) -> ReaderSpec:
        raise ReadError("damaged", f"{inp.name} is a damaged JPEG.")

    assert kind_of(ocr.with_image_text(chooser), stored(tmp_path, JPEG, "plan.jpg"), on) == (
        "damaged", "plan.jpg is a damaged JPEG.")


def test_without_ocr_the_hook_leaves_the_chosen_reader(tmp_path: Path) -> None:
    inner = jpeg_reader()

    assert ocr.with_image_text(lambda inp, chosen: inner)(given(JPEG, "plan.jpg"), DEFAULTS) is inner


@pytest.mark.parametrize("data", [b"\x89PNG\r\n\x1a\n" + bytes(40), b"\xff\xd8\xff\xe0" + b"garbage" * 4, PNG[:80]],
                         ids=["png-header-only", "jpeg-garbage", "png-cut"])
def test_an_image_that_does_not_decode_is_damaged(on: ReaderSettings, data: bytes) -> None:
    assert kind_of(ocr.IMAGE_OCR.read, given(data, "bad.png"), on) == ("damaged",
                                                                      "bad.png cannot be decoded as an image.")


def test_an_image_of_exactly_ocr_max_image_bytes_is_read_and_one_more_is_too_large(on: ReaderSettings) -> None:
    exact = replace(on, ocr_max_image_bytes=len(PNG))
    under = replace(on, ocr_max_image_bytes=len(PNG) - 1)

    assert list(ocr.IMAGE_OCR.read(given(PNG, "plan.png"), exact)) == [Piece(Page(1), LINES)]
    assert kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), under) == (
        "too_large", f"plan.png is larger than {len(PNG) - 1} bytes.")


def test_an_image_of_exactly_ocr_max_image_pixels_is_read_and_one_more_is_too_large(on: ReaderSettings) -> None:
    exact = replace(on, ocr_max_image_pixels=400 * 200)
    under = replace(on, ocr_max_image_pixels=400 * 200 - 1)

    assert list(ocr.IMAGE_OCR.read(given(PNG, "plan.png"), exact)) == [Piece(Page(1), LINES)]
    assert kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), under) == (
        "too_large", f"plan.png has more than {400 * 200 - 1} pixels.")


def test_a_decompression_bomb_is_too_large(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)

    assert kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), on) == (
        "too_large", "plan.png has more pixels than Pillow opens safely.")


def test_an_image_without_text_is_unsupported(on: ReaderSettings) -> None:
    assert kind_of(ocr.IMAGE_OCR.read, given(BLANK_PNG, "blank.png"), on) == (
        "unsupported", "blank.png has no text the OCR could read.")


def test_an_image_without_pillow_is_unsupported(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "PIL.Image", None)

    assert kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), on) == ("unsupported", "Pillow is not installed.")


def test_an_image_whose_models_are_not_pinned_is_unsupported(on: ReaderSettings) -> None:
    unpinned = replace(on, ocr_models_sha256="")

    assert kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), unpinned)[0] == "unsupported"


def test_an_image_past_the_time_limit_is_too_large_with_no_text(on: ReaderSettings,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocrengine, "monotonic", Clock(0.0, 1.0, 301.0))

    assert kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), on) == (
        "too_large", "plan.png: the OCR took longer than 300 seconds.")


def test_importing_the_ocr_reader_imports_no_ocr_package() -> None:
    code = ("import sys\n"
            "import genai_skopje.readers.ocr\n"
            "print(sorted(m for m in ('numpy', 'onnxruntime', 'PIL', 'pypdfium2') if m in sys.modules))\n")
    source = Path(__file__).resolve().parents[2] / "src"

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONPATH": str(source)})

    assert done.stdout.strip() == "[]"


# Scanned PDF pages (step 10): pypdf reads the text layer, the pages with too little text are rendered and OCR'd.
TEXT = "A page with a real text layer."
SCAN = page(400, 200, *RECTS)


def pdfium(monkeypatch: pytest.MonkeyPatch, images: dict[int, np.ndarray] | None = None,
           **options: object) -> FakePdfium:
    fake = FakePdfium(images, **options)
    monkeypatch.setitem(sys.modules, "pypdfium2", fake.module)
    return fake


def test_a_mixed_pdf_ocrs_only_its_scanned_page(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = pdfium(monkeypatch, {1: SCAN})
    data = text_pdf([[TEXT], []])

    assert list(PDF.read(given(data, "plan.pdf"), on)) == [Piece(Page(1), TEXT), Piece(Page(2), LINES)]
    assert PDF.resolve(given(data, "plan.pdf"), PageLine(2, 2), on) == "Центар"
    assert [index for index, _ in fake.rendered] == [1, 1]
    assert fake.closed.count("document") == 2 and fake.closed.count("bitmap") == 2
    assert fake.closed.count("page 1") == 2


def test_a_fully_scanned_pdf_is_readable(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    pdfium(monkeypatch, {0: SCAN, 1: SCAN})

    pieces = list(PDF.read(given(text_pdf([[], []]), "scan.pdf"), on))

    assert pieces == [Piece(Page(1), LINES), Piece(Page(2), LINES)]


@pytest.mark.parametrize("text, ocred", [("x" * 15, True), ("x" * 16, False), ("ab\ncdefghijklmn", True),
                                         ("ab\ncdefghijklmno", False)],
                         ids=["15-chars", "exactly-16", "two-lines-15-chars", "two-lines-16-chars"])
def test_a_page_with_fewer_than_ocr_min_page_text_chars_is_ocred(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch,
                                                                 text: str, ocred: bool) -> None:
    fake = pdfium(monkeypatch, {0: SCAN})

    pieces = list(PDF.read(given(text_pdf([text.split("\n")]), "plan.pdf"), on))

    assert pieces == [Piece(Page(1), LINES if ocred else text)]
    assert len(fake.rendered) == int(ocred)


def test_a_short_page_the_ocr_finds_no_text_on_keeps_its_own_text(on: ReaderSettings,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    pdfium(monkeypatch)

    assert list(PDF.read(given(text_pdf([["Plan 1"]]), "plan.pdf"), on)) == [Piece(Page(1), "Plan 1")]


@pytest.mark.parametrize("limit, ocred", [(3, 3), (2, 2)], ids=["exactly", "one-past"])
def test_at_most_ocr_max_pages_are_ocred_in_page_order(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch,
                                                       limit: int, ocred: int) -> None:
    fake = pdfium(monkeypatch, {0: SCAN, 2: SCAN, 3: SCAN})

    pieces = list(PDF.read(given(text_pdf([[], [TEXT], [], []]), "scan.pdf"), replace(on, ocr_max_pages=limit)))

    assert [index for index, _ in fake.rendered] == [0, 2, 3][:ocred]
    assert [piece.locator for piece in pieces] == [Page(1), Page(2), Page(3), Page(4)][:ocred + 1]


def test_the_text_limit_counts_the_ocr_text(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    pdfium(monkeypatch, {1: SCAN})
    data = text_pdf([[TEXT], []])

    assert len(list(PDF.read(given(data, "plan.pdf"), replace(on, max_pdf_text_chars=len(TEXT) + len(LINES))))) == 2
    with pytest.raises(ReadError, match="has more than") as error:
        list(PDF.read(given(data, "plan.pdf"), replace(on, max_pdf_text_chars=len(TEXT) + len(LINES) - 1)))
    assert error.value.kind == "too_large"


def test_a_short_page_replaced_by_its_ocr_counts_only_the_ocr_text(on: ReaderSettings,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    pdfium(monkeypatch, {0: SCAN})

    pieces = list(PDF.read(given(text_pdf([["Plan 1"]]), "plan.pdf"), replace(on, max_pdf_text_chars=len(LINES))))

    assert pieces == [Piece(Page(1), LINES)]


NO_TEXT_BROKEN = text_pdf([["x" * 30]], compress=True).replace(b"x\x9c", b"x\x9d")
ONE_PAGE_BROKEN = text_pdf([["x" * 30], [TEXT]], compress=True).replace(b"x\x9c", b"x\x9d", 1)


def test_a_pdf_whose_only_text_does_not_decode_stays_damaged(on: ReaderSettings,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    fake = pdfium(monkeypatch, {0: SCAN})

    assert kind_of(PDF.read, given(NO_TEXT_BROKEN, "plan.pdf"), on) == ("damaged",
                                                                       "plan.pdf cannot be read as a PDF document.")
    assert fake.rendered == []


def test_a_pdf_with_a_decoding_problem_is_not_ocred(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = pdfium(monkeypatch, {0: SCAN})

    assert list(PDF.read(given(ONE_PAGE_BROKEN, "plan.pdf"), on)) == [Piece(Page(2), TEXT)]
    assert fake.rendered == []


# Guard tests: without OCR configured, or without what it needs, a PDF reads as before round 013.
@pytest.mark.parametrize("change", [
    {"ocr_models_dir": ""}, {"ocr_models_sha256": ""}, {"ocr_models_sha256": "ab" * 32},
], ids=["not-configured", "not-pinned", "other-pin"])
def test_without_usable_ocr_a_pdf_reads_as_before(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch,
                                                  change: dict[str, str]) -> None:
    fake = pdfium(monkeypatch, {0: SCAN, 1: SCAN})
    chosen = replace(on, **change)

    assert list(PDF.read(given(text_pdf([[TEXT], []]), "plan.pdf"), chosen)) == [Piece(Page(1), TEXT)]
    assert kind_of(PDF.read, given(text_pdf([[]]), "scan.pdf"), chosen) == (
        "unsupported", "scan.pdf has no text layer; OCR is required.")
    assert fake.rendered == []


def test_without_pypdfium2_a_pdf_reads_as_without_ocr(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)

    assert list(PDF.read(given(text_pdf([[TEXT], []]), "plan.pdf"), on)) == [Piece(Page(1), TEXT)]
    assert kind_of(PDF.read, given(text_pdf([[]]), "scan.pdf"), on)[0] == "unsupported"


def test_a_page_pdfium_cannot_render_leaves_the_pdf_as_without_ocr(on: ReaderSettings,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    fake = pdfium(monkeypatch, {1: SCAN}, fail=True)

    assert list(PDF.read(given(text_pdf([[TEXT], []]), "plan.pdf"), on)) == [Piece(Page(1), TEXT)]
    assert fake.closed == ["page 1", "document"]


def test_a_document_pdfium_cannot_open_leaves_the_pdf_as_without_ocr(on: ReaderSettings,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    fake = pdfium(monkeypatch, {1: SCAN})

    def refuse(data: bytes) -> object:
        raise RuntimeError("not a PDF to pdfium")

    fake.module.PdfDocument = refuse

    assert list(PDF.read(given(text_pdf([[TEXT], []]), "plan.pdf"), on)) == [Piece(Page(1), TEXT)]


# Review 1, D4 (approved 23.11.2026): a PDF whose OCR runs out of time keeps its text layer and gets no OCR text at all.
def test_a_mixed_pdf_past_the_time_limit_keeps_its_text_layer_without_any_ocr_line(on: ReaderSettings,
                                                                                  monkeypatch: pytest.MonkeyPatch
                                                                                  ) -> None:
    # Started at 0; page 2, its classifier and its three boxes are in time at 1, page 4 is past 300.
    fake = pdfium(monkeypatch, {1: SCAN, 3: SCAN})
    monkeypatch.setattr(ocrengine, "monotonic", Clock(0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 301.0))

    pieces = list(PDF.read(given(text_pdf([[TEXT], [], [TEXT], []]), "plan.pdf"), on))

    assert pieces == [Piece(Page(1), TEXT), Piece(Page(3), TEXT)]
    assert [index for index, _ in fake.rendered] == [1]


def test_a_scanned_pdf_past_the_time_limit_has_no_text_layer(on: ReaderSettings,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    pdfium(monkeypatch, {0: SCAN, 1: SCAN})
    monkeypatch.setattr(ocrengine, "monotonic", Clock(0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 301.0))

    assert kind_of(PDF.read, given(text_pdf([[], []]), "scan.pdf"), on) == (
        "unsupported", "scan.pdf has no text layer; OCR is required.")


def test_the_time_out_is_a_too_large_read_error_of_its_own_kind() -> None:
    with pytest.raises(ocrengine.OcrTimeout) as error:
        ocrengine.Deadline(1, "scan.pdf", Clock(0.0, 2.0)).check()

    assert isinstance(error.value, ReadError) and error.value.kind == "too_large"


def test_another_too_large_error_of_the_ocr_still_fails_the_pdf(on: ReaderSettings,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    pdfium(monkeypatch, {1: SCAN})

    def too_large(self: object, img: object, deadline: object) -> list[str]:
        raise ReadError("too_large", "plan.pdf: an OCR limit.")

    monkeypatch.setattr(ocrengine.OcrEngine, "read_page_lines", too_large)

    assert kind_of(PDF.read, given(text_pdf([[TEXT], []]), "plan.pdf"), on) == ("too_large",
                                                                                "plan.pdf: an OCR limit.")


@pytest.mark.parametrize("dpi, limit, expected", [(200, 40_000_000, 200 / 72), (72, 612 * 792, 1.0)],
                         ids=["dpi", "exactly-the-pixel-limit"])
def test_a_page_renders_at_ocr_dpi_within_the_pixel_limit(dpi: int, limit: int, expected: float) -> None:
    assert ocr.render_scale(612.0, 792.0, dpi, limit) == expected


@pytest.mark.parametrize("limit", [612 * 792 - 1, 1_000_000, 1])
def test_a_page_over_the_pixel_limit_renders_smaller(limit: int) -> None:
    scale = ocr.render_scale(612.0, 792.0, 200, limit)

    assert 0 < scale < 200 / 72
    assert math.ceil(612.0 * scale) * math.ceil(792.0 * scale) <= limit


def test_the_rendered_scale_reaches_pdfium(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = pdfium(monkeypatch, {0: SCAN}, size=(200.0, 100.0))

    list(PDF.read(given(text_pdf([[]]), "scan.pdf"), replace(on, ocr_dpi=144)))

    assert fake.rendered == [(0, 2.0)]


def test_a_real_pdfium_renders_a_scanned_page_for_the_ocr(on: ReaderSettings) -> None:
    # The real pypdfium2 and Pillow; only the ONNX sessions are fake. A grey of 10 fills a box on the page.
    drawn = stream(b"0.0392 g\n20 40 120 20 re\nf")
    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>", 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R >>", 4: drawn}

    assert list(PDF.read(given(build(objects), "scan.pdf"), on)) == [Piece(Page(1), "Парцела")]


# The cache of pieces (step 11): OCR text is kept like any other piece, by the pin of the models, not their folder.
def recognized(ort: ModuleType) -> int:
    return sum(len(session.shapes) for session in ort.created if session.model == "mixL.onnx")


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pdfium(monkeypatch, {0: SCAN})
    return source_dir(tmp_path, {"SRC_i": ("plan.png", PNG), "SRC_p": ("scan.pdf", text_pdf([[]]))})


@pytest.mark.parametrize("source_id", ["SRC_i", "SRC_p"], ids=["image", "scanned-pdf"])
def test_a_second_read_comes_from_the_cache_without_the_ocr(on: ReaderSettings, ort: ModuleType, sources: Path,
                                                            tmp_path: Path, source_id: str) -> None:
    source, cache = load_manifest(sources)[source_id], tmp_path / "cache"

    first = list(read_source(sources, source, on, cache))
    count = recognized(ort)
    second = list(read_source(sources, source, on, cache))

    assert [chunk.piece for chunk in first] == [Piece(Page(1), LINES)] and second == first
    assert count == 3 and recognized(ort) == count
    # A locator a piece carries is resolved from the cache too; any other is read again, as for every reader.
    assert resolve_source(sources, source, Page(1), on, cache) == LINES
    assert recognized(ort) == count


def test_models_moved_to_another_folder_with_the_same_pin_keep_the_cache(on: ReaderSettings, ort: ModuleType,
                                                                         sources: Path, tmp_path: Path) -> None:
    source, cache = load_manifest(sources)["SRC_i"], tmp_path / "cache"
    list(read_source(sources, source, on, cache))
    moved = model_files(tmp_path / "moved")

    assert pin_of(moved) == on.ocr_models_sha256
    list(read_source(sources, source, replace(on, ocr_models_dir=str(moved)), cache))
    assert recognized(ort) == 3


def test_other_pinned_models_read_the_source_again(on: ReaderSettings, ort: ModuleType, sources: Path,
                                                   tmp_path: Path) -> None:
    source, cache = load_manifest(sources)["SRC_i"], tmp_path / "cache"
    list(read_source(sources, source, on, cache))
    other = model_files(tmp_path / "other")
    (other / "mixL.yml").write_text(CHARSET_YML + "# another recognizer\n", encoding="utf-8", newline="\n")

    chunks = list(read_source(sources, source, replace(on, ocr_models_dir=str(other),
                                                      ocr_models_sha256=pin_of(other)), cache))

    assert [chunk.piece for chunk in chunks] == [Piece(Page(1), LINES)]
    assert recognized(ort) == 6


# Review 1, D2: a session that fails is an OCR that cannot run, never a crash of the run.
def failing(error: BaseException):
    def run(tensor: np.ndarray) -> np.ndarray:
        raise error
    return run


@pytest.fixture(params=[RuntimeError("[ONNXRuntimeError] secret content"), MemoryError("secret content")],
                ids=["runtime-error", "memory-error"])
def broken(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """The fake onnxruntime with a recognizer whose run raises; the name of the exception type."""
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime({**roles(TEXTS), "rec": failing(request.param)}))
    return type(request.param).__name__


def test_a_failing_session_makes_an_image_unsupported(on: ReaderSettings, broken: str) -> None:
    kind, message = kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), on)

    assert (kind, message) == ("unsupported", f"plan.png: OCR cannot run ({broken}).")
    assert "secret" not in message


def test_a_failing_session_leaves_a_mixed_pdf_its_text_layer(on: ReaderSettings, broken: str,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    pdfium(monkeypatch, {1: SCAN})

    assert list(PDF.read(given(text_pdf([[TEXT], []]), "plan.pdf"), on)) == [Piece(Page(1), TEXT)]


def test_a_failing_session_is_a_source_problem_of_the_index_store(on: ReaderSettings, broken: str,
                                                                  tmp_path: Path) -> None:
    data = source_dir(tmp_path, {"SRC_i": ("plan.png", PNG)})

    with IndexStore(data, on, load_retrieval_settings(), tmp_path / "cache", load_tool_settings()) as store:
        assert store.get(load_manifest(data)["SRC_i"]) == SourceProblem("SRC_i", "unsupported")


# Review 1, D5: images inside an archive are out of scope (decision O5 of 23.11.2026); only a source's own file is
# read by OCR.
def zipped(members: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return out.getvalue()


MAPS = zipped({"maps/plan.png": PNG, "maps/notes.txt": b"Plan of the park."})


def test_an_image_inside_a_zip_gets_no_ocr(on: ReaderSettings, ort: ModuleType, tmp_path: Path) -> None:
    inp = stored(tmp_path, MAPS, "maps.zip")

    with_ocr = list(choose_reader(inp, on).read(inp, on))

    assert with_ocr == list(choose_reader(inp, DEFAULTS).read(inp, DEFAULTS))
    assert all("Парцела" not in piece.text for piece in with_ocr)
    assert ort.created == []


def test_an_image_without_a_path_is_chosen_as_without_ocr(on: ReaderSettings, ort: ModuleType) -> None:
    assert kind_of(choose_reader, given(PNG, "plan.png"), on) == (
        "unsupported", "plan.png is a binary file of a kind no reader knows.")
    assert ort.created == []


def test_a_top_level_image_still_gets_ocr(on: ReaderSettings, tmp_path: Path) -> None:
    inp = stored(tmp_path, PNG, "plan.png")

    assert list(choose_reader(inp, on).read(inp, on)) == [Piece(Page(1), LINES)]


# Review 3, P3-1 (approved 23.11.2026): every failure while the OCR loads is an OCR that cannot run, and the cache
# fingerprints never fail. Real ImportError and PermissionError, as a broken DLL or a locked model file gives them.
# pypdfium2 loads pdfium.dll through ctypes: a broken DLL is an OSError, not an ImportError (review 4).
BROKEN_LOADS = [("import", "onnxruntime"), ("import", "numpy"), ("import", "PIL.Image"), ("ctypes", "pypdfium2"),
                ("read", "mixL.onnx")]
# For a PDF, a numpy that does not load proves nothing of its own: the rendering fails before any OCR, as without
# OCR (review 4); it is left out.
PDF_BROKEN_LOADS = [load for load in BROKEN_LOADS if load[1] != "numpy"]


def break_load(monkeypatch: pytest.MonkeyPatch, how: str, what: str) -> list[str]:
    """Makes importing `what` raise ImportError, or OSError as ctypes does for a DLL, or reading the model file `what`
    raise PermissionError; returns the list of attempts."""
    attempts: list[str] = []
    if how in ("import", "ctypes"):
        real_import = importlib.import_module

        def failing_import(name: str, package: str | None = None) -> ModuleType:
            if name == what:
                attempts.append(name)
                if how == "ctypes":
                    raise OSError(193, "%1 is not a valid Win32 application")
                raise ImportError(f"DLL load failed while importing {name}: the specified module could not be found")
            return real_import(name, package)

        monkeypatch.setattr(importlib, "import_module", failing_import)
    else:
        real_read = Path.read_bytes

        def failing_read(path: Path) -> bytes:
            if path.name == what:
                attempts.append(path.name)
                raise PermissionError(13, "Permission denied", str(path))
            return real_read(path)

        monkeypatch.setattr(Path, "read_bytes", failing_read)
    return attempts


@pytest.mark.parametrize("how, what", BROKEN_LOADS, ids=[what for _, what in BROKEN_LOADS])
def test_a_broken_load_makes_both_fingerprints_not_ready_once(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch,
                                                              how: str, what: str) -> None:
    retrieval, tools = load_retrieval_settings(), load_tool_settings()
    ready = cache.fingerprint(on), store.fingerprint(ocr.IMAGE_OCR, on, retrieval, tools)
    ocrengine.clear_engines()
    attempts = break_load(monkeypatch, how, what)

    broken = [(cache.fingerprint(on), store.fingerprint(ocr.IMAGE_OCR, on, retrieval, tools)) for _ in range(3)]

    assert ocrengine.ocr_ready(on) is False
    assert broken == [broken[0]] * 3 and broken[0][0] != ready[0] and broken[0][1] != ready[1]
    assert attempts == [what]


@pytest.mark.parametrize("how, what, message", [
    ("import", "onnxruntime", "onnxruntime cannot be loaded (ImportError)."),
    ("import", "numpy", "numpy cannot be loaded (ImportError)."),
    ("import", "PIL.Image", "Pillow cannot be loaded (ImportError)."),
    ("read", "mixL.onnx", "The OCR model mixL.onnx cannot be read (PermissionError)."),
], ids=["onnxruntime", "numpy", "PIL.Image", "mixL.onnx"])
def test_a_broken_load_makes_an_image_unsupported(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch, how: str,
                                                  what: str, message: str) -> None:
    break_load(monkeypatch, how, what)

    assert kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), on) == ("unsupported", message)


@pytest.mark.parametrize("how, what", PDF_BROKEN_LOADS, ids=[what for _, what in PDF_BROKEN_LOADS])
def test_a_broken_load_leaves_a_pdf_its_text_layer(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch, how: str,
                                                   what: str) -> None:
    fake = pdfium(monkeypatch, {1: SCAN})
    break_load(monkeypatch, how, what)

    assert list(PDF.read(given(text_pdf([[TEXT], []]), "plan.pdf"), on)) == [Piece(Page(1), TEXT)]
    assert fake.rendered == []


# Review 4 (approved 23.11.2026): one boundary at the start of the OCR of an image and of a scanned PDF. Any
# Exception there that is no ReadError is an OCR that cannot run, named by the source and the type only.
SECRET_PATH = r"C:\secret\models\mixL.onnx"
FAILURES = [RuntimeError(f"[ONNXRuntimeError] {SECRET_PATH}"), OSError(193, "not a valid Win32 application"),
            ValueError(f"bad value in {SECRET_PATH}"), MemoryError(), PermissionError(13, "denied", SECRET_PATH)]
FAILURE_IDS = ["runtime", "os-193", "value", "memory", "permission"]


def fail_at(monkeypatch: pytest.MonkeyPatch, place: str, error: BaseException) -> None:
    """Raises `error` when the OCR loads (the engine) or while it reads (a page)."""
    def raising(*args: object, **kwargs: object) -> object:
        raise error

    if place == "load":
        monkeypatch.setattr(ocr, "get_engine", raising)
    else:
        monkeypatch.setattr(ocrengine.OcrEngine, "read_page_lines", raising)


@pytest.mark.parametrize("place", ["load", "reading"])
@pytest.mark.parametrize("error", FAILURES, ids=FAILURE_IDS)
def test_any_failure_of_the_ocr_makes_an_image_unsupported(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch,
                                                           place: str, error: BaseException) -> None:
    fail_at(monkeypatch, place, error)

    kind, message = kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), on)

    assert (kind, message) == ("unsupported", f"plan.png: OCR cannot run ({type(error).__name__}).")
    assert kind_of(ocr.IMAGE_OCR.resolve, given(PNG, "plan.png"), Page(1), on) == (kind, message)
    assert SECRET_PATH not in message


@pytest.mark.parametrize("place", ["load", "reading"])
@pytest.mark.parametrize("error", FAILURES, ids=FAILURE_IDS)
def test_any_failure_of_the_ocr_leaves_a_mixed_pdf_its_text_layer(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch,
                                                                  place: str, error: BaseException) -> None:
    pdfium(monkeypatch, {1: SCAN})
    fail_at(monkeypatch, place, error)

    assert list(PDF.read(given(text_pdf([[TEXT], []]), "plan.pdf"), on)) == [Piece(Page(1), TEXT)]


@pytest.mark.parametrize("place", ["load", "reading"])
def test_any_failure_of_the_ocr_leaves_a_chosen_reader_its_own_pieces(on: ReaderSettings, tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch,
                                                                      place: str) -> None:
    fail_at(monkeypatch, place, RuntimeError(SECRET_PATH))
    spec = ocr.with_image_text(lambda inp, chosen: jpeg_reader())(stored(tmp_path, JPEG, "plan.jpg"), on)

    assert list(spec.read(given(JPEG, "plan.jpg"), on)) == [Piece(Line(1), "Camera: X")]
    assert spec.resolve(given(JPEG, "plan.jpg"), Page(1), on) is None


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit], ids=["ctrl-c", "exit"])
def test_an_interrupt_during_the_ocr_is_never_swallowed(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch,
                                                        stop: type[BaseException]) -> None:
    pdfium(monkeypatch, {1: SCAN})
    fail_at(monkeypatch, "reading", stop())

    with pytest.raises(stop):
        list(ocr.IMAGE_OCR.read(given(PNG, "plan.png"), on))
    with pytest.raises(stop):
        list(PDF.read(given(text_pdf([[TEXT], []]), "plan.pdf"), on))


# Guard tests: a ReadError of the OCR passes the boundary unchanged.
@pytest.mark.parametrize("error", [ocrengine.OcrTimeout("plan.png: the OCR took longer than 300 seconds."),
                                   ReadError("too_large", "plan.png: an OCR limit."),
                                   ReadError("damaged", "plan.png: damaged."),
                                   ReadError("unsupported", "plan.png: unsupported.")],
                         ids=["time-out", "too-large", "damaged", "unsupported"])
def test_a_read_error_of_the_ocr_passes_the_boundary_unchanged(on: ReaderSettings, monkeypatch: pytest.MonkeyPatch,
                                                               error: ReadError) -> None:
    fail_at(monkeypatch, "reading", error)

    assert kind_of(ocr.IMAGE_OCR.read, given(PNG, "plan.png"), on) == (error.kind, str(error))
