"""The descriptions of one question: its images in the order of its sources and pages (decision O5 of 23.11.2026),
described when the readers give them little text or when the question asks for a description, within its limit
(round 013, 23.11.2026)."""

import base64
import hashlib
import importlib
import io
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

import genai_skopje.vision.prepare as prepare_module
from genai_skopje.budget import QuestionBudget, RunLog
from genai_skopje.dataset import DataError, Question, Source, load_manifest
from genai_skopje.locators import Description, Page, PageLine, PageLines, TableHeader, TableRow
from genai_skopje.readers import Chunk, Piece
from genai_skopje.vision.prepare import VisionReport, prepare_question
from model.fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture
from packing.packingfixtures import data_folder
from pdffixtures import text_pdf
from readers.readerfixtures import DEFAULTS
from visionfixtures import DESCRIPTION, VISION, jpeg, model_server, png, vision

RED, GREEN = png(colour=(200, 0, 0)), png(colour=(0, 200, 0))
PAGE_TEXT = "The first page has a text layer long enough."


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ask(source_ids: tuple[str, ...], text: str = "How many plots are there?") -> Question:
    return Question("q1", "case", "domain", text, "", source_ids)


@pytest.fixture
def folder(tmp_path: Path) -> tuple[Path, dict[str, Source]]:
    data, _ = data_folder(tmp_path, {"SRC_r": ("red.png", RED), "SRC_g": ("green.png", GREEN),
                                     "SRC_j": ("photo.jpg", jpeg()), "SRC_t": ("notes.txt", b"Some notes.\n"),
                                     "SRC_p": ("scan.pdf", text_pdf([[PAGE_TEXT], [], ["x"]])),
                                     "SRC_d": ("text.pdf", text_pdf([[PAGE_TEXT]])),
                                     "SRC_c": ("copy.png", RED)})
    return data, load_manifest(data)


def prepare(fake: FakeServer, folder: tuple[Path, dict[str, Source]], question: Question, *,
            settings=VISION, capable: bool = True, budget: QuestionBudget | None = None, cache: Path | None = None,
            log: RunLog | None = None, readers=DEFAULTS) -> VisionReport:
    data, manifest = folder
    return prepare_question(question, manifest, data, cache, readers, settings, server=model_server(fake),
                            budget=budget or QuestionBudget("q1", max_calls=11), log=log, capable=capable,
                            sleep=lambda seconds: None)


def images_sent(fake: FakeServer) -> list[bytes]:
    return [base64.b64decode(body["messages"][0]["images"][0]) for body in fake.bodies("/api/chat")]


def test_an_image_without_text_is_described_and_admitted(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=30)))
    budget = QuestionBudget("q1", max_calls=11)

    report = prepare(fake, folder, ask(("SRC_t", "SRC_r")), budget=budget)

    assert report.view.descriptions == {sha(RED): ((Description(None), DESCRIPTION),)}
    assert report.view.max_chunk_chars == DEFAULTS.max_chunk_chars
    assert images_sent(fake) == [RED]
    assert (report.calls, report.cached, report.tokens, report.skipped, report.used) == (1, 0, 30, (), 1)
    assert report.counters() == {"vision_calls": 1, "vision_cached": 0, "vision_tokens": 30, "vision_skipped": []}
    assert (budget.calls, budget.tokens) == (1, 30)


def test_the_images_go_in_the_order_of_the_question_sources(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply(chat_body("First.")), Reply(chat_body("Second.")))

    report = prepare(fake, folder, ask(("SRC_g", "SRC_t", "SRC_r")), settings=vision(max_calls_per_question=2))

    assert images_sent(fake) == [GREEN, RED]
    assert report.view.descriptions == {sha(GREEN): ((Description(None), "First."),),
                                        sha(RED): ((Description(None), "Second."),)}


def test_past_the_limit_the_next_images_are_skipped_with_vision_limit(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))

    report = prepare(fake, folder, ask(("SRC_g", "SRC_r", "SRC_j")))

    assert images_sent(fake) == [GREEN]
    assert report.skipped == ("vision_limit", "vision_limit")
    assert list(report.view.descriptions) == [sha(GREEN)]


def test_a_limit_of_0_describes_nothing(fake: FakeServer, folder) -> None:
    report = prepare(fake, folder, ask(("SRC_r",)), settings=vision(max_calls_per_question=0))

    assert (report.skipped, report.view.descriptions) == (("vision_limit",), {})
    assert fake.bodies("/api/chat") == []


def test_the_same_image_under_two_source_ids_is_described_once(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))

    report = prepare(fake, folder, ask(("SRC_r", "SRC_c", "SRC_r")), settings=vision(max_calls_per_question=3))

    assert images_sent(fake) == [RED] and report.skipped == ()


def with_text(monkeypatch: pytest.MonkeyPatch, texts: dict[str, list[Piece]], calls: list | None = None) -> None:
    """The readers give these pieces for these sources, as if their OCR had read them."""
    def read(data_dir: Path, source: Source, settings: object, cache_dir: Path | None = None):
        if calls is not None:
            calls.append((source.source_id, cache_dir))
        return iter([Chunk(source.source_id, source.original_file, piece) for piece in texts[source.source_id]])

    monkeypatch.setattr(prepare_module, "read_source", read)


@pytest.mark.parametrize("chars, described", [(40, False), (39, True), (0, True)],
                         ids=["exactly-min-ocr-chars", "one-below", "none"])
def test_an_image_is_described_only_under_min_ocr_chars_of_text(fake: FakeServer, folder,
                                                                 monkeypatch: pytest.MonkeyPatch, chars: int,
                                                                 described: bool) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    # The characters of the OCR pieces of the image count, all on its page 1 (23.11.2026).
    half = chars // 2
    with_text(monkeypatch, {"SRC_r": [Piece(PageLine(1, 1), "a" * half), Piece(PageLine(1, 2), "b" * (chars - half))]})

    report = prepare(fake, folder, ask(("SRC_r",)))

    assert bool(report.view.descriptions) is described
    assert len(fake.bodies("/api/chat")) == described and report.skipped == ()


# After the merge with round 012 a JPEG is read by its metadata reader, with the OCR pieces after the metadata pieces
# (23.11.2026). The threshold is about the OCR text only: the text of page 1 of the image.
METADATA = [Piece(TableHeader("image_metadata"), "Make | Model | DateTime"),
            Piece(TableRow("image_metadata", 1), "Camera | X100 | 2026:11:23 10:00:00")]


def test_a_jpeg_with_metadata_and_no_ocr_text_is_described(fake: FakeServer, folder,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    assert sum(len(piece.text) for piece in METADATA) >= VISION.min_ocr_chars
    with_text(monkeypatch, {"SRC_j": METADATA})

    report = prepare(fake, folder, ask(("SRC_j",)))

    assert list(report.view.descriptions) == [folder[1]["SRC_j"].sha256]
    assert len(fake.bodies("/api/chat")) == 1


@pytest.mark.parametrize("ocr", [[Piece(Page(1), "o" * 40)],
                                 [Piece(PageLine(1, 1), "o" * 20), Piece(PageLines(1, 2, 3), "p" * 20)]],
                         ids=["page", "packed-lines"])
def test_a_jpeg_with_metadata_and_enough_ocr_text_is_not_described(fake: FakeServer, folder,
                                                                   monkeypatch: pytest.MonkeyPatch,
                                                                   ocr: list[Piece]) -> None:
    # Guard: the OCR text of page 1 alone decides.
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    with_text(monkeypatch, {"SRC_j": METADATA + ocr})

    report = prepare(fake, folder, ask(("SRC_j",)))

    assert (report.view.descriptions, fake.bodies("/api/chat")) == ({}, [])


def test_the_text_is_read_through_the_readers_with_the_cache_folder(fake: FakeServer, folder, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    with_text(monkeypatch, {"SRC_r": [Piece(Page(1), "a" * 50)], "SRC_g": [Piece(Page(1), "b" * 50)]}, calls)

    report = prepare(fake, folder, ask(("SRC_r", "SRC_g")), cache=tmp_path / "cache")

    assert calls == [("SRC_r", tmp_path / "cache"), ("SRC_g", tmp_path / "cache")]
    assert report.counters() == {"vision_calls": 0, "vision_cached": 0, "vision_tokens": 0, "vision_skipped": []}


def test_a_source_that_cannot_be_read_has_no_text(fake: FakeServer, folder, monkeypatch: pytest.MonkeyPatch) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))

    def broken(*args: object, **kwargs: object):
        yield Chunk("SRC_r", "red.png", Piece(Page(1), "a" * 100))
        raise DataError("broken")

    monkeypatch.setattr(prepare_module, "read_source", broken)

    assert prepare(fake, folder, ask(("SRC_r",))).view.descriptions == {sha(RED): ((Description(None), DESCRIPTION),)}


@pytest.mark.parametrize("text, described", [
    ("Describe the plan.", True), ("What does the MAP say?", True), ("Which areas are shown?", True),
    ("Што е прикажано? Опиши ја сликата.", True), ("Каде е МАПА?", True), ("Is it on the map-sheet?", True),
    ("Who describes it?", False), ("How many maps are there?", False), ("Is it a roadmap?", False),
    ("Што има на мапата?", False), ("How large is it?", False),
], ids=["describe", "upper-case", "shown", "cyrillic-word", "cyrillic-upper-case", "hyphen", "describes",
        "plural", "inside-a-word", "cyrillic-inflected", "none"])
def test_a_describe_word_triggers_a_description_as_a_whole_word_only(fake: FakeServer, folder,
                                                                     monkeypatch: pytest.MonkeyPatch, text: str,
                                                                     described: bool) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    with_text(monkeypatch, {"SRC_r": [Piece(Page(1), "a" * 500)]})

    report = prepare(fake, folder, ask(("SRC_r",), text))

    assert bool(report.view.descriptions) is described


def test_without_describe_words_only_the_text_decides(fake: FakeServer, folder,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    with_text(monkeypatch, {"SRC_r": [Piece(Page(1), "a" * 500)]})

    report = prepare(fake, folder, ask(("SRC_r",), "Describe the map."), settings=vision(describe_words=()))

    assert report.view.descriptions == {} and fake.bodies("/api/chat") == []


def test_vision_off_skips_every_image_without_a_call(fake: FakeServer, folder) -> None:
    budget = QuestionBudget("q1", max_calls=10)

    report = prepare(fake, folder, ask(("SRC_r", "SRC_t", "SRC_j")), settings=vision(enabled=False), budget=budget)

    assert report.skipped == ("vision_off", "vision_off")
    assert (report.view.descriptions, report.used, budget.calls) == ({}, 0, 0)
    assert fake.requests == []


@pytest.mark.parametrize("capable, skipped, calls", [(False, ("vision_no_capability",), 0), (True, (), 1)],
                         ids=["without-vision", "with-vision"])
def test_a_model_without_the_vision_capability_describes_nothing(fake: FakeServer, folder, capable: bool,
                                                                 skipped: tuple, calls: int) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))

    report = prepare(fake, folder, ask(("SRC_r",)), capable=capable)

    assert (report.skipped, len(fake.bodies("/api/chat"))) == (skipped, calls)


def test_a_question_without_images_reports_nothing(fake: FakeServer, folder) -> None:
    for settings, capable in ((VISION, True), (vision(enabled=False), True), (VISION, False)):
        report = prepare(fake, folder, ask(("SRC_t", "SRC_d", "SRC_x")), settings=settings, capable=capable)

        assert (report.counters(), report.view.descriptions, report.used) == ({}, {}, 0)
    assert fake.requests == []


def test_a_scanned_page_of_a_pdf_is_rendered_and_described_by_its_page(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))

    report = prepare(fake, folder, ask(("SRC_p",)), settings=vision(max_calls_per_question=3))

    # Page 1 has its text layer; page 3 has a text layer under ocr_min_page_text_chars, and too little text too.
    assert report.view.descriptions == {folder[1]["SRC_p"].sha256: ((Description(2), DESCRIPTION),
                                                                     (Description(3), DESCRIPTION))}
    sent = images_sent(fake)
    assert len(sent) == 2 and all(image.startswith(b"\x89PNG\r\n\x1a\n") for image in sent)
    with Image.open(io.BytesIO(sent[0])) as image:
        width, height = image.size
    # A 612 x 792 point page at 150 dpi.
    assert abs(width - 612 * 150 / 72) <= 1 and abs(height - 792 * 150 / 72) <= 1


def test_a_scanned_page_is_rendered_within_max_image_pixels(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))

    prepare(fake, folder, ask(("SRC_p",)), settings=vision(max_image_pixels=100_000))

    with Image.open(io.BytesIO(images_sent(fake)[0])) as image:
        assert image.size[0] * image.size[1] <= 100_000


def test_the_scanned_pages_follow_ocr_min_page_text_chars(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    readers = replace(DEFAULTS, ocr_min_page_text_chars=1)

    report = prepare(fake, folder, ask(("SRC_p",)), settings=vision(max_calls_per_question=3), readers=readers)

    assert [locator for locator, _ in report.view.descriptions[folder[1]["SRC_p"].sha256]] == [Description(2)]


def test_a_pdf_page_with_enough_ocr_text_is_not_described(fake: FakeServer, folder,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    with_text(monkeypatch, {"SRC_p": [Piece(Page(1), PAGE_TEXT), Piece(Page(2), "c" * 40), Piece(Page(3), "x")]})

    report = prepare(fake, folder, ask(("SRC_p",)), settings=vision(max_calls_per_question=3))

    assert [locator for locator, _ in report.view.descriptions[folder[1]["SRC_p"].sha256]] == [Description(3)]


def test_a_page_pdfium_cannot_render_is_damaged(fake: FakeServer, folder, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)

    report = prepare(fake, folder, ask(("SRC_p",)))

    # A page that cannot be rendered spends no call, so the next one is tried too.
    assert report.skipped == ("vision_damaged", "vision_damaged")
    assert fake.bodies("/api/chat") == []


def failing_pdfium(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    """Loading pypdfium2 raises `error`, as a broken DLL or package does."""
    real_import = importlib.import_module

    def failing(name: str, package: str | None = None) -> object:
        if name == "pypdfium2":
            raise error
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", failing)


@pytest.mark.parametrize("error", [RuntimeError("pdfium bindings failed"), ValueError("bad pdfium version"),
                                   OSError(193, "%1 is not a valid Win32 application")],
                         ids=["runtime", "value", "ctypes-os-error-guard"])
def test_a_pdfium_that_does_not_load_leaves_its_pages_undescribed(fake: FakeServer, folder,
                                                                  monkeypatch: pytest.MonkeyPatch,
                                                                  error: Exception) -> None:
    # Any failure to load pypdfium2 is a page that cannot be rendered, never a crash of the run (23.11.2026). The
    # OSError case is a guard: it was a damaged page already.
    failing_pdfium(monkeypatch, error)

    report = prepare(fake, folder, ask(("SRC_p",)))

    assert report.skipped == ("vision_damaged", "vision_damaged")
    assert fake.bodies("/api/chat") == []


def test_an_interrupt_while_pdfium_loads_is_never_swallowed(fake: FakeServer, folder,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    failing_pdfium(monkeypatch, KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        prepare(fake, folder, ask(("SRC_p",)))


def test_a_pdf_that_cannot_be_read_has_no_pages_to_describe(fake: FakeServer, tmp_path: Path) -> None:
    data, _ = data_folder(tmp_path, {"SRC_b": ("broken.pdf", b"%PDF-1.7\nnot a document"),
                                     "SRC_l": ("large.pdf", text_pdf([[]]))})

    report = prepare(fake, (data, load_manifest(data)), ask(("SRC_b", "SRC_l")),
                     readers=replace(DEFAULTS, max_pdf_bytes=100))

    assert (report.counters(), fake.requests) == ({}, [])


def test_a_source_whose_file_is_missing_is_ignored(fake: FakeServer, folder) -> None:
    data, manifest = folder
    (data / manifest["SRC_r"].file).unlink()

    assert prepare(fake, folder, ask(("SRC_r",))).counters() == {}


def test_an_image_whose_bytes_differ_from_the_manifest_is_damaged(fake: FakeServer, folder) -> None:
    data, manifest = folder
    changed = bytearray(RED)
    changed[-20] ^= 1
    (data / manifest["SRC_r"].file).write_bytes(bytes(changed))

    report = prepare(fake, folder, ask(("SRC_r",)))

    assert report.skipped == ("vision_damaged",) and fake.requests == []


def test_a_skip_of_the_description_is_reported_and_admits_nothing(fake: FakeServer, folder) -> None:
    report = prepare(fake, folder, ask(("SRC_r", "SRC_g")), budget=QuestionBudget.resumed("q1", 11, 0, max_calls=11),
                     settings=vision(max_calls_per_question=2))

    assert (report.skipped, report.view.descriptions) == (("vision_budget", "vision_budget"), {})
    assert report.counters()["vision_skipped"] == ["vision_budget", "vision_budget"]


def test_a_cached_description_counts_as_used(fake: FakeServer, folder, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=25)))
    prepare(fake, folder, ask(("SRC_r",)), cache=tmp_path / "cache")

    report = prepare(fake, folder, ask(("SRC_r", "SRC_g")), cache=tmp_path / "cache")

    assert (report.calls, report.cached, report.tokens, report.used) == (0, 1, 25, 1)
    assert report.skipped == ("vision_limit",)
    assert len(fake.bodies("/api/chat")) == 1


def test_a_failed_attempt_counts_against_the_limit(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply({"error": "bad"}, 400))

    report = prepare(fake, folder, ask(("SRC_r", "SRC_g")))

    assert (report.calls, report.skipped) == (1, ("vision_model_error", "vision_limit"))


def test_large_image_source_is_downscaled_and_logged_in_vision_resized(fake: FakeServer, tmp_path: Path) -> None:
    from genai_skopje.budget import check_run_log

    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=18)))
    big_jpg = jpeg(1200, 900)
    scan_pdf = text_pdf([[]])
    data, _ = data_folder(tmp_path / "d", {
        "SRC_big": ("aerial.jpg", big_jpg),
        "SRC_scan": ("map_scan.pdf", scan_pdf),
    })
    manifest = load_manifest(data)
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d" * 64, runtime_version="0.9.1", settings_hash="h", prompt_hashes={}, commit="c",
            gpu="g", platform="p")
    budget = QuestionBudget("q1", max_calls=11)

    # Note: max_image_bytes is smaller than len(big_jpg), proving _image_bytes does not truncate at max_image_bytes + 1!
    cfg = vision(max_calls_per_question=3, max_image_pixels=270_000, max_image_bytes=max(2000, len(big_jpg) - 50))
    report = prepare_question(
        ask(("SRC_big", "SRC_scan"), "Describe what is shown."),
        manifest, data, None, DEFAULTS, cfg,
        server=model_server(fake), budget=budget, log=log, capable=True, sleep=lambda s: None,
    )
    assert report.calls == 2 and report.skipped == ()
    assert len(report.resized) == 2
    assert report.resized[0] == "px_1200x900_to_600x450"
    assert report.resized[1].startswith("px_1275x1650_to_")
    counters = report.counters()
    assert counters["vision_resized"] == list(report.resized)
    log.answer(budget, status="ok", counters=counters)
    assert check_run_log(log.path) == []


def test_prepare_never_truncates_stream_into_false_vision_damaged(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=10)))
    jpg_bytes = jpeg(400, 300)
    assert len(jpg_bytes) > 600
    data, _ = data_folder(tmp_path / "nt", {"SRC_j": ("photo.jpg", jpg_bytes)})
    manifest = load_manifest(data)

    # 1. Tight max_image_bytes & max_decode_pixels below file byte size: must get vision_too_large, NEVER vision_damaged!
    r_ram = prepare_question(
        ask(("SRC_j",), "Describe photo."), manifest, data, None, DEFAULTS,
        vision(max_image_bytes=500, max_decode_pixels=100, max_image_pixels=6400),
        server=model_server(fake), budget=QuestionBudget("q1", max_calls=11), log=None, capable=True,
        sleep=lambda s: None,
    )
    assert r_ram.skipped == ("vision_too_large",)

    # 2. Tight max_image_bytes + max_decode_pixels*4 still smaller than len(jpg_bytes), yet draft() fits decoded RAM!
    r_ok = prepare_question(
        ask(("SRC_j",), "Describe photo."), manifest, data, None, DEFAULTS,
        vision(max_image_bytes=600, max_decode_pixels=500, max_image_pixels=2500),
        server=model_server(fake), budget=QuestionBudget("q2", max_calls=11), log=None, capable=True,
        sleep=lambda s: None,
    )
    # Note: 600 and 500*4=2000 were < len(jpg_bytes) (~2529), so previously it truncated to 2001 bytes -> vision_damaged!
    assert "vision_damaged" not in r_ok.skipped
    assert r_ok.calls == 1 or r_ok.skipped == ("vision_too_large",)

    # 3. A file over vision.max_source_bytes is refused immediately as vision_too_large (round 019b: no longer
    # readers.max_raster_bytes).
    r_cap = prepare_question(
        ask(("SRC_j",), "Describe photo."), manifest, data, None, DEFAULTS,
        vision(max_image_bytes=500, max_source_bytes=500),
        server=model_server(fake), budget=QuestionBudget("q3", max_calls=11), log=None, capable=True,
        sleep=lambda s: None,
    )
    assert (r_cap.calls, r_cap.skipped) == (0, ("vision_too_large",))


def test_scanned_pdf_downscaled_below_min_image_side_is_too_large(fake: FakeServer, folder) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=6)))
    report = prepare(
        fake, folder, ask(("SRC_p",)),
        settings=vision(max_calls_per_question=3, max_image_pixels=100, min_image_side=16),
    )
    assert report.calls == 0
    assert report.skipped == ("vision_too_large", "vision_too_large")
    assert fake.bodies("/api/chat") == []


def test_an_image_source_over_its_own_byte_limit_is_too_large_and_never_read(
        fake: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=10)))
    # One byte over the default of 64 MiB, far under the reader limit max_raster_bytes (round 019b).
    big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (67_108_864 - 7)
    data, _ = data_folder(tmp_path / "big", {"SRC_b": ("big.png", big)})
    manifest = load_manifest(data)
    opened: list[str] = []
    real_input = prepare_module.source_input

    def watched(*args, **kwargs):
        inp = real_input(*args, **kwargs)
        real_open = inp.open

        def opening():
            opened.append(inp.name)
            return real_open()

        inp.open = opening
        return inp

    monkeypatch.setattr(prepare_module, "source_input", watched)
    report = prepare_question(
        ask(("SRC_b",), "Describe the photo."), manifest, data, None, DEFAULTS, VISION,
        server=model_server(fake), budget=QuestionBudget("q1", max_calls=11), log=None, capable=True,
        sleep=lambda s: None,
    )
    assert (report.calls, report.skipped, opened) == (0, ("vision_too_large",), [])
    assert VISION.max_source_bytes == 67_108_864 < DEFAULTS.max_raster_bytes

    # Exactly at the limit the source is read and described.
    small = jpeg(40, 30)
    data, _ = data_folder(tmp_path / "small", {"SRC_s": ("small.jpg", small)})
    for limit, expected in ((len(small), ()), (len(small) - 1, ("vision_too_large",))):
        report = prepare_question(
            ask(("SRC_s",), "Describe the photo."), load_manifest(data), data, None, DEFAULTS,
            vision(max_source_bytes=limit),
            server=model_server(fake), budget=QuestionBudget("q1", max_calls=11), log=None, capable=True,
            sleep=lambda s: None,
        )
        assert report.skipped == expected
