"""The OCR engine (round 013, 23.11.2026): page orientation, detection, line orientation and recognition over fake
ONNX sessions, and the time limit of one source. No real model is run."""

import hashlib
import importlib
import os
import re
import subprocess
import sys
import tracemalloc
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import ReadError, cache
from genai_skopje.readers import ocrengine, ocrmath
from genai_skopje.readers.ocr import IMAGE_OCR
from genai_skopje.retrieval import store
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.readers.ocrmath import normalize_nchw, resize
from ocrfixtures import (CHARS, CHARSET_YML, Clock, FakeSession, ctc, fake_onnxruntime, model_files, page, pin_of,
                         roles, sessions, shade_of)
from readerfixtures import settings

# Three dark rectangles: two on one line far apart (a column), one below.
RECTS = ((20, 20, 120, 40, 10), (300, 20, 380, 40, 40), (20, 120, 140, 140, 70))
TEXTS = {10: "Парцела", 40: "350", 70: "Центар"}


def engine(found: dict[str, FakeSession], *, long_side: int = 1920, max_boxes: int = 1000, max_side: int = 4096,
           rec_max_width: int = 2048) -> "ocrengine.OcrEngine":
    return ocrengine.OcrEngine(found["doc_ori"], found["det"], found["textline"], found["rec"], CHARS,
                               long_side=long_side, max_boxes=max_boxes, max_side=max_side,
                               rec_max_width=rec_max_width)


def no_limit() -> "ocrengine.Deadline":
    return ocrengine.Deadline(300, "page.png", Clock(0.0))


def test_detection_crops_and_recognition_give_the_reading_lines() -> None:
    found = sessions(TEXTS)

    lines = engine(found).read_page_lines(page(400, 200, *RECTS), no_limit())

    assert lines == ["Парцела  350", "Центар"]
    assert found["doc_ori"].shapes == [(1, 3, 224, 224)]
    assert found["det"].shapes == [(1, 3, 192, 384)]
    assert len(found["rec"].shapes) == 3 and all(shape[:3] == (1, 3, 48) for shape in found["rec"].shapes)


def test_the_same_page_twice_gives_the_same_lines() -> None:
    reader, img = engine(sessions(TEXTS)), page(400, 200, *RECTS)

    assert reader.read_page_lines(img, no_limit()) == reader.read_page_lines(img.copy(), no_limit())


@pytest.mark.parametrize("angle, shape", [(0, (1, 3, 192, 384)), (1, (1, 3, 384, 192)), (2, (1, 3, 192, 384)),
                                          (3, (1, 3, 384, 192))], ids=["0", "90", "180", "270"])
def test_the_page_angle_turns_the_page_before_detection(angle: int, shape: tuple[int, ...]) -> None:
    found = sessions(TEXTS, angle=angle)

    engine(found).read_page_lines(page(400, 200, *RECTS), no_limit())

    assert found["det"].shapes == [shape]


def test_a_page_turned_by_180_reads_its_lines_in_the_turned_order() -> None:
    lines = engine(sessions(TEXTS, angle=2)).read_page_lines(page(400, 200, *RECTS), no_limit())

    assert lines == ["Центар", "350  Парцела"]


def test_the_detector_sees_the_page_with_its_long_side_at_most_long_side_in_multiples_of_32() -> None:
    found = sessions(TEXTS)

    engine(found, long_side=64).read_page_lines(page(400, 200, *RECTS), no_limit())

    assert found["det"].shapes == [(1, 3, 32, 64)]


@pytest.mark.parametrize("max_boxes, lines", [(3, ["Парцела  350", "Центар"]), (2, ["Парцела  350"]),
                                              (1, ["Парцела"])])
def test_at_most_max_boxes_are_recognized(max_boxes: int, lines: list[str]) -> None:
    assert engine(sessions(TEXTS), max_boxes=max_boxes).read_page_lines(page(400, 200, *RECTS), no_limit()) == lines


def test_an_empty_page_and_a_page_without_text_have_no_lines() -> None:
    reader = engine(sessions(TEXTS))

    assert reader.read_page_lines(np.zeros((0, 0, 3), dtype=np.uint8), no_limit()) == []
    assert reader.read_page_lines(page(400, 200), no_limit()) == []
    assert reader.read_page_lines(page(400, 200, (20, 20, 120, 40, 99)), no_limit()) == []


def oriented(upright: tuple[str, float], turned: tuple[str, float]):
    """A recognizer that tells an upright crop (its darker half on the left) from one turned by 180 degrees."""
    def run(tensor: np.ndarray) -> np.ndarray:
        dark = np.nonzero(tensor[0, 0].min(axis=0) < -0.2)[0]
        left, right = tensor[0, 0, :, dark[0]].min(), tensor[0, 0, :, dark[-1]].min()
        return ctc(*(upright if left < right else turned))
    return run


TWO_TONE = ((20, 20, 70, 40, 20), (70, 20, 120, 40, 60))


@pytest.mark.parametrize("upright, turned, text, calls", [
    (("Горе", 0.5), ("Долу", 0.9), "Долу", 2),
    (("Горе", 0.9), ("Долу", 0.5), "Горе", 2),
    (("Горе", 0.7), ("Долу", 0.7), "Горе", 2),
], ids=["turned-surer", "upright-surer", "tie-keeps-upright"])
def test_a_flip_suspect_line_takes_its_turned_reading_only_when_that_is_surer(upright: tuple[str, float],
                                                                             turned: tuple[str, float], text: str,
                                                                             calls: int) -> None:
    found = sessions({}, flipped=True)
    found["rec"] = FakeSession(oriented(upright, turned))

    assert engine(found).read_page_lines(page(200, 80, *TWO_TONE), no_limit()) == [text]
    assert len(found["rec"].shapes) == calls


def test_a_line_that_is_not_suspect_is_read_once() -> None:
    found = sessions({})
    found["rec"] = FakeSession(oriented(("Горе", 0.5), ("Долу", 0.9)))

    assert engine(found).read_page_lines(page(200, 80, *TWO_TONE), no_limit()) == ["Горе"]
    assert len(found["rec"].shapes) == 1
    assert found["textline"].shapes == [(1, 3, 80, 160)]


def test_a_line_that_is_suspect_only_below_0_8_is_read_once() -> None:
    found = sessions({})
    found["textline"] = FakeSession(lambda tensor: np.array([[0.2, 0.8]], dtype=np.float32))
    found["rec"] = FakeSession(oriented(("Горе", 0.5), ("Долу", 0.9)))

    assert engine(found).read_page_lines(page(200, 80, *TWO_TONE), no_limit()) == ["Горе"]


def test_the_time_limit_is_checked_before_each_box_and_exactly_on_it_is_in_time() -> None:
    # The deadline starts at 0; the page classifier is checked at 0.5, the three boxes at 1, 2 and exactly 10.
    deadline = ocrengine.Deadline(10, "page.png", Clock(0.0, 0.5, 1.0, 2.0, 10.0))

    assert engine(sessions(TEXTS)).read_page_lines(page(400, 200, *RECTS), deadline) == ["Парцела  350", "Центар"]


def test_past_the_time_limit_the_page_gives_no_lines_but_too_large() -> None:
    found = sessions(TEXTS)
    deadline = ocrengine.Deadline(10, "page.png", Clock(0.0, 0.5, 1.0, 2.0, 10.5))

    with pytest.raises(ReadError, match="page.png: the OCR took longer than 10 seconds") as error:
        engine(found).read_page_lines(page(400, 200, *RECTS), deadline)

    assert error.value.kind == "too_large"
    assert len(found["rec"].shapes) == 2


def test_the_deadline_uses_the_monotonic_clock_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocrengine, "monotonic", Clock(100.0, 104.0, 105.5))
    deadline = ocrengine.Deadline(5, "scan.pdf")

    deadline.check()
    with pytest.raises(ReadError, match="scan.pdf: the OCR took longer than 5 seconds"):
        deadline.check()


def test_a_box_too_small_to_crop_is_not_read() -> None:
    # A 3 x 3 mark: its unclipped box is 7 pixels high, under the 8 a line needs.
    found = sessions({10: "x"})

    assert engine(found).read_page_lines(page(384, 192, (20, 20, 23, 23, 10)), no_limit()) == []
    assert found["rec"].shapes == []


def test_the_default_clock_is_the_monotonic_clock() -> None:
    before = ocrengine.monotonic()

    ocrengine.Deadline(5, "scan.pdf").check()

    assert before <= ocrengine.monotonic()


# Loading the engine: the models folder, the pin, onnxruntime and the cache of engines.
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


def configured(folder: Path, pin: str | None = None, **changes: object) -> ReaderSettings:
    return settings(ocr_models_dir=str(folder), ocr_models_sha256=pin_of(folder) if pin is None else pin, **changes)


def test_the_pinned_models_load_as_cpu_sessions_with_the_set_threads(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")

    loaded = ocrengine.get_engine(configured(folder, ocr_threads=3, ocr_long_side=640, ocr_max_boxes=7))

    assert [session.model for session in ort.created] == ["doc_ori.onnx", "det_server.onnx", "textline_ori.onnx",
                                                         "mixL.onnx"]
    assert [loaded.doc_ori, loaded.detector, loaded.textline_ori, loaded.recognizer] == ort.created
    for session in ort.created:
        assert session.providers == ["CPUExecutionProvider"]
        assert (session.options.intra_op_num_threads, session.options.inter_op_num_threads,
                session.options.execution_mode) == (3, 1, "sequential")
    assert (loaded.chars, loaded.long_side, loaded.max_boxes) == (CHARS, 640, 7)
    assert loaded.read_page_lines(page(400, 200, *RECTS), no_limit()) == ["Парцела  350", "Центар"]


def test_the_mobile_detector_is_used_only_without_the_server_detector(tmp_path: Path, ort: ModuleType) -> None:
    mobile = model_files(tmp_path / "mobile", detector="det_mobile.onnx")
    both = model_files(tmp_path / "both")
    (both / "det_mobile.onnx").write_bytes(b"det_mobile.onnx")

    ocrengine.get_engine(configured(mobile, pin_of(mobile, "det_mobile.onnx")))
    ocrengine.get_engine(configured(both))

    assert [session.model for session in ort.created][1::4] == ["det_mobile.onnx", "det_server.onnx"]


def refused(chosen: ReaderSettings, match: str) -> ReadError:
    with pytest.raises(ReadError, match=match) as error:
        ocrengine.get_engine(chosen)
    assert error.value.kind == "unsupported"
    return error.value


def test_a_missing_models_folder_is_unsupported(tmp_path: Path, ort: ModuleType) -> None:
    refused(configured(tmp_path / "absent", "ab" * 32), "The OCR models folder .* does not exist")
    (tmp_path / "file").write_bytes(b"x")
    refused(configured(tmp_path / "file", "ab" * 32), "The OCR models folder .* does not exist")


@pytest.mark.parametrize("name", ["doc_ori.onnx", "det_server.onnx", "textline_ori.onnx", "mixL.onnx", "mixL.yml"])
def test_a_missing_model_file_is_unsupported_and_named(tmp_path: Path, ort: ModuleType, name: str) -> None:
    folder = model_files(tmp_path / "ocr")
    (folder / name).unlink()

    refused(configured(folder, "ab" * 32), f"The OCR model {re.escape(name)} is missing")
    assert ort.created == []


def test_a_model_that_is_a_folder_is_missing(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    (folder / "mixL.onnx").unlink()
    (folder / "mixL.onnx").mkdir()

    refused(configured(folder, "ab" * 32), "The OCR model mixL.onnx is missing")


def test_a_model_linked_from_outside_the_folder_is_refused(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    outside = tmp_path / "elsewhere.onnx"
    outside.write_bytes(b"mixL.onnx")
    (folder / "mixL.onnx").unlink()
    try:
        (folder / "mixL.onnx").symlink_to(outside)
    except OSError:
        pytest.skip("This machine does not allow symbolic links.")

    refused(configured(folder, "ab" * 32), "The OCR model mixL.onnx is missing")


def test_an_empty_pin_is_refused_with_the_digest_to_pin(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")

    error = refused(configured(folder, ""), "ocr_models_sha256 is not pinned")

    assert pin_of(folder) in str(error)
    assert ort.created == []


def test_a_wrong_pin_is_refused_with_the_digest_the_models_have(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    pin = pin_of(folder)
    (folder / "mixL.yml").write_text(CHARSET_YML + "# changed\n", encoding="utf-8")

    error = refused(configured(folder, pin), "The OCR models have the digest")

    assert pin_of(folder) in str(error) and pin in str(error)
    assert ort.created == []


def test_the_pin_hashes_each_file_name_with_its_digest_in_order(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    expected = hashlib.sha256("".join(
        f"{name}\0{hashlib.sha256((folder / name).read_bytes()).hexdigest()}\n"
        for name in ("doc_ori.onnx", "det_server.onnx", "textline_ori.onnx", "mixL.onnx", "mixL.yml")).encode())

    assert ocrengine.get_engine(configured(folder, expected.hexdigest())) is not None


def test_without_onnxruntime_the_ocr_is_unsupported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    refused(configured(model_files(tmp_path / "ocr")), "onnxruntime is not installed")


def test_a_pinned_charset_without_characters_is_unsupported(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr", yml="PostProcess:\n  character_dict:\n")

    refused(configured(folder), "mixL.yml has no character_dict")


@pytest.mark.skipif(importlib.util.find_spec("onnxruntime") is None,
                    reason="onnxruntime is not installed: it is optional (it bundles Eigen under MPL-2.0)")
def test_a_model_onnxruntime_cannot_load_is_unsupported(tmp_path: Path) -> None:
    # The real onnxruntime with the real session options: a stand-in file is no ONNX model.
    folder = model_files(tmp_path / "ocr")

    refused(configured(folder), "The OCR model doc_ori.onnx cannot be loaded")


def test_an_engine_is_loaded_once_per_folder_pin_threads_long_side_and_max_boxes(tmp_path: Path,
                                                                                 ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    chosen = configured(folder)

    first = ocrengine.get_engine(chosen)
    assert ocrengine.get_engine(replace(chosen, ocr_models_dir=str(folder / "x" / ".."))) is first
    assert ocrengine.get_engine(replace(chosen, max_chunk_chars=5)) is first
    assert len(ort.created) == 4
    for change in ({"ocr_threads": 2}, {"ocr_long_side": 960}, {"ocr_max_boxes": 5}):
        assert ocrengine.get_engine(replace(chosen, **change)) is not first
    assert len(ort.created) == 16


def test_a_refused_load_is_not_kept(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    refused(configured(folder, ""), "not pinned")

    assert ocrengine.get_engine(configured(folder)) is not None


def test_importing_the_ocr_modules_imports_no_ocr_package() -> None:
    code = ("import sys\n"
            "import genai_skopje.readers.ocrmath, genai_skopje.readers.ocrengine\n"
            "print(sorted(m for m in ('numpy', 'onnxruntime', 'PIL', 'pypdfium2') if m in sys.modules))\n")
    source = Path(__file__).resolve().parents[2] / "src"

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONPATH": str(source)})

    assert done.stdout.strip() == "[]"


# Review 1, D3: the page classifier sees only the 224 x 224 centre, never the whole page resized first.
def kept_input(found: dict[str, FakeSession]) -> list[np.ndarray]:
    seen: list[np.ndarray] = []
    run = found["doc_ori"].run_fn

    def keep(tensor: np.ndarray) -> object:
        seen.append(tensor.copy())
        return run(tensor)

    found["doc_ori"].run_fn = keep
    return seen


@pytest.mark.parametrize("size", [(200, 400), (531, 377), (224, 224), (300, 1000)])
def test_the_page_classifier_input_is_the_centre_of_the_page_resized_to_short_side_256(
        size: tuple[int, int]) -> None:
    # Guard: the centre as the resize of the whole page to short side 256 gave it before review 1.
    height, width = size
    img = (np.arange(height * width * 3, dtype=np.int64) * 37 % 251).astype(np.uint8).reshape(height, width, 3)
    found = sessions(TEXTS)
    seen = kept_input(found)
    scale = 256.0 / min(height, width)
    rw, rh = max(224, int(round(width * scale))), max(224, int(round(height * scale)))
    y0, x0 = (rh - 224) // 2, (rw - 224) // 2
    expected = normalize_nchw(resize(img, rw, rh)[y0:y0 + 224, x0:x0 + 224])

    engine(found).read_page_lines(img, no_limit())

    assert seen[0].tolist() == expected.tolist()


@pytest.mark.parametrize("size", [(1, 40_000), (40_000, 1)], ids=["one-row", "one-column"])
def test_a_page_of_one_pixel_by_40000_is_classified_with_small_arrays(size: tuple[int, int],
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    # Before review 1 the whole page was resized to 256 x 10,240,000 pixels (about 7.9 GB) for the classifier.
    real = ocrengine.resize

    def bounded(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
        assert new_w * new_h <= 4_000_000, f"a resize to {new_w} x {new_h}"
        return real(img, new_w, new_h)

    monkeypatch.setattr(ocrengine, "resize", bounded)
    found = sessions(TEXTS)
    tracemalloc.start()
    try:
        assert engine(found).read_page_lines(page(size[1], size[0]), no_limit()) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert found["doc_ori"].shapes == [(1, 3, 224, 224)]
    assert peak < 64 * 1024 * 1024


def test_the_time_limit_is_checked_before_the_page_classifier() -> None:
    found = sessions(TEXTS)

    with pytest.raises(ReadError, match="page.png: the OCR took longer than 10 seconds"):
        engine(found).read_page_lines(page(400, 200, *RECTS), ocrengine.Deadline(10, "page.png", Clock(0.0, 10.5)))

    assert found["doc_ori"].shapes == []


# Review 1, D1 (approved 23.11.2026): whether the OCR can run is part of both cache fingerprints, never the folder.
def test_ocr_is_ready_only_with_the_pinned_models_and_every_package(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")

    assert ocrengine.ocr_ready(configured(folder)) is True
    assert ocrengine.ocr_ready(configured(folder, "")) is False
    assert ocrengine.ocr_ready(configured(folder, "ab" * 32)) is False
    assert ocrengine.ocr_ready(configured(tmp_path / "absent", "ab" * 32)) is False


@pytest.mark.parametrize("missing", ["numpy", "PIL.Image", "pypdfium2", "onnxruntime"])
def test_ocr_is_not_ready_without_one_of_its_packages(tmp_path: Path, ort: ModuleType,
                                                     monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    folder = model_files(tmp_path / "ocr")
    monkeypatch.setitem(sys.modules, missing, None)

    assert ocrengine.ocr_ready(configured(folder)) is False


def test_ocr_is_not_ready_with_a_missing_model_file(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    pin = pin_of(folder)
    (folder / "mixL.onnx").unlink()

    assert ocrengine.ocr_ready(configured(folder, pin)) is False


def test_the_readiness_is_checked_once_per_process_per_folder_and_pin(tmp_path: Path, ort: ModuleType,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    good, broken = model_files(tmp_path / "good"), tmp_path / "broken"
    calls: list[str] = []
    real = ocrengine.get_engine

    def counted(chosen: ReaderSettings) -> object:
        calls.append(chosen.ocr_models_dir)
        return real(chosen)

    monkeypatch.setattr(ocrengine, "get_engine", counted)
    for _ in range(3):
        assert ocrengine.ocr_ready(configured(good)) is True
        assert ocrengine.ocr_ready(configured(broken, "ab" * 32)) is False
        assert ocrengine.ocr_ready(configured(good, ocr_threads=1, max_chunk_chars=7)) is True

    assert calls == [str(good), str(broken)]


def test_without_a_models_folder_ocr_is_not_ready_without_touching_the_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*args: object, **kwargs: object) -> object:
        raise AssertionError("the disk or a package was touched")

    monkeypatch.setattr(importlib, "import_module", refused)
    monkeypatch.setattr(Path, "resolve", refused)
    monkeypatch.setattr(Path, "is_dir", refused)

    assert ocrengine.ocr_ready(settings(ocr_models_dir="", ocr_models_sha256="ab" * 32)) is False


def test_reading_an_image_and_checking_the_ocr_with_the_ocr_off_never_imports_onnxruntime() -> None:
    code = ("import sys\n"
            "from genai_skopje.config import load_reader_settings\n"
            "from genai_skopje.readers import Input, ReadError, ocr, ocrengine\n"
            "chosen = load_reader_settings()\n"
            "print(ocrengine.ocr_ready(chosen))\n"
            "try:\n"
            "    list(ocr.IMAGE_OCR.read(Input.from_bytes(b'PNG', 'plan.png'), chosen))\n"
            "except ReadError as error:\n"
            "    print(error.kind)\n"
            "print('onnxruntime' in sys.modules)\n")
    source = Path(__file__).resolve().parents[2] / "src"
    environ = {key: value for key, value in os.environ.items() if key != "GENAI_SKOPJE_OCR_DIR"}

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          env={**environ, "PYTHONPATH": str(source)}, cwd=Path(__file__).resolve().parent)

    assert done.stdout.split()[-1] == "False", done.stdout


def test_the_fingerprints_without_ocr_import_no_ocr_package() -> None:
    code = ("import sys\n"
            "from genai_skopje.config import load_reader_settings\n"
            "from genai_skopje.readers import cache\n"
            "cache.fingerprint(load_reader_settings())\n"
            "print(sorted(m for m in ('numpy', 'onnxruntime', 'PIL', 'pypdfium2') if m in sys.modules))\n")
    source = Path(__file__).resolve().parents[2] / "src"
    environ = {key: value for key, value in os.environ.items() if key != "GENAI_SKOPJE_OCR_DIR"}

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          env={**environ, "PYTHONPATH": str(source)}, cwd=Path(__file__).resolve().parent)

    assert done.stdout.strip() == "[]"


def fix_folder(folder: Path) -> None:
    """Puts back the recognizer a broken folder lacks; a new process checks the folder again."""
    (folder / "mixL.onnx").write_bytes(b"mixL.onnx")
    ocrengine.clear_engines()


def test_a_broken_and_a_good_models_folder_give_other_piece_cache_files(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    chosen = configured(folder)
    (folder / "mixL.onnx").unlink()
    broken = cache.cache_file(tmp_path / "cache", "ab" * 32, IMAGE_OCR, chosen)

    fix_folder(folder)

    assert cache.cache_file(tmp_path / "cache", "ab" * 32, IMAGE_OCR, chosen) != broken


def test_a_broken_and_a_good_models_folder_give_other_index_fingerprints(tmp_path: Path, ort: ModuleType) -> None:
    folder = model_files(tmp_path / "ocr")
    chosen = configured(folder)
    retrieval, tools = load_retrieval_settings(), load_tool_settings()
    (folder / "mixL.onnx").unlink()
    broken = store.fingerprint(IMAGE_OCR, chosen, retrieval, tools)

    fix_folder(folder)

    assert store.fingerprint(IMAGE_OCR, chosen, retrieval, tools) != broken


# Review 1, P2-1 (approved 23.11.2026): one bound from the settings on every array of the engine.
def bounded_resizes(monkeypatch: pytest.MonkeyPatch, bound: int,
                    first: tuple[int, int] | None = None) -> list[tuple[int, int]]:
    """Refuses, before any memory is taken, a resize to more than `bound` pixels, and a first resize other than
    `first` when it is given, so a missing downscale fails at once (review 4); keeps the size of every resize."""
    sizes: list[tuple[int, int]] = []
    real = ocrmath.resize

    def bounded(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
        sizes.append((new_w, new_h))
        assert first is None or len(sizes) > 1 or (new_w, new_h) == first, f"a first resize to {new_w} x {new_h}"
        assert new_w * new_h <= bound, f"a resize to {new_w} x {new_h}"
        return real(img, new_w, new_h)

    monkeypatch.setattr(ocrmath, "resize", bounded)
    monkeypatch.setattr(ocrengine, "resize", bounded)
    return sizes


def banded(height: int, width: int, *, rows: bool) -> np.ndarray:
    """A white page of height x width with a dark band of 4 rows (or columns) across it, as a broadcast view that
    holds only one line of pixels."""
    if rows:
        line = np.full((height, 1, 3), 255, dtype=np.uint8)
        line[3:7] = 10
    else:
        line = np.full((1, width, 3), 255, dtype=np.uint8)
        line[:, 3:7] = 10
    return np.broadcast_to(line, (height, width, 3))


@pytest.mark.parametrize("size, rows, first", [((10, 4_000_000), True, (2048, 1)), ((4_000_000, 10), False, (1, 2048))],
                         ids=["very-wide", "very-tall"])
def test_a_huge_page_stays_within_ocr_max_side_in_every_array(tmp_path: Path, ort: ModuleType,
                                                              monkeypatch: pytest.MonkeyPatch,
                                                              size: tuple[int, int], rows: bool,
                                                              first: tuple[int, int]) -> None:
    # Above the fixed arrays of the page classifier (224 x 224 in float64), so the bound measures the page.
    max_side = 2048
    sizes = bounded_resizes(monkeypatch, max_side * max_side, first)
    loaded = ocrengine.get_engine(configured(model_files(tmp_path / "ocr"), ocr_max_side=max_side))
    tracemalloc.start()
    try:
        loaded.read_page_lines(banded(*size, rows=rows), no_limit())
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # Review 3: the first array made from the page is the page scaled down to max_side, a width of 1 kept.
    assert sizes[0] == first
    shapes = [shape for session in ort.created for shape in session.shapes]
    assert shapes and all(max(shape[2:]) <= max_side for shape in shapes)
    assert ort.created[0].shapes == [(1, 3, 224, 224)]
    assert all(max(width, height) <= max_side for width, height in sizes)
    assert peak < max_side * max_side * 3


def test_a_page_over_ocr_max_side_is_scaled_down_before_the_classifier(tmp_path: Path, ort: ModuleType,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    sizes = bounded_resizes(monkeypatch, 10**8)
    loaded = ocrengine.get_engine(configured(model_files(tmp_path / "ocr"), ocr_max_side=100))

    loaded.read_page_lines(page(400, 200, *RECTS), no_limit())

    assert sizes[0] == (100, 50)
    assert ort.created[1].shapes == [(1, 3, 64, 96)]


def test_a_page_within_ocr_max_side_is_read_as_it_is(tmp_path: Path, ort: ModuleType) -> None:
    loaded = ocrengine.get_engine(configured(model_files(tmp_path / "ocr"), ocr_max_side=400))

    assert loaded.read_page_lines(page(400, 200, *RECTS), no_limit()) == ["Парцела  350", "Центар"]
    assert ort.created[1].shapes == [(1, 3, 192, 384)]


# A text line wider than ocr_rec_max_width at height 48 is read in the fewest equal windows that fit.
def line_of(height: int, width: int, dark: int | None = None) -> np.ndarray:
    """A line of shade 10, or of shade 10 up to column `dark` and white after it."""
    img = np.full((height, width, 3), 10, dtype=np.uint8)
    if dark is not None:
        img[:, dark:] = 255
    return img


@pytest.mark.parametrize("size, shapes, text", [
    ((48, 640), [(1, 3, 48, 640)], "Парцела"),
    ((48, 641), [(1, 3, 48, 320), (1, 3, 48, 321)], "Парцела Парцела"),
    ((24, 320), [(1, 3, 48, 640)], "Парцела"),
    ((24, 321), [(1, 3, 48, 320), (1, 3, 48, 322)], "Парцела Парцела"),
    # Three windows of 641 would not fit; four of 480 and 481 do.
    ((48, 1921), [(1, 3, 48, 480)] * 3 + [(1, 3, 48, 481)], "Парцела Парцела Парцела Парцела"),
], ids=["at-the-width", "one-pixel-more", "half-height-at-the-width", "half-height-one-more", "four-windows"])
def test_a_line_is_read_in_the_fewest_windows_within_ocr_rec_max_width(tmp_path: Path, ort: ModuleType,
                                                                       size: tuple[int, int],
                                                                       shapes: list[tuple[int, ...]],
                                                                       text: str) -> None:
    loaded = ocrengine.get_engine(configured(model_files(tmp_path / "ocr"), ocr_rec_max_width=640))

    assert loaded.recognize(line_of(*size), no_limit()) == (text, pytest.approx(0.95))
    assert ort.created[3].shapes == shapes


def test_a_blank_window_adds_no_text_and_the_confidence_is_the_mean_of_the_windows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def by_shade(tensor: np.ndarray) -> np.ndarray:
        return ctc("Парцела", 0.9) if shade_of(tensor) == 10 else ctc("", 0.5)

    module = fake_onnxruntime({**roles(TEXTS), "rec": by_shade})
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    loaded = ocrengine.get_engine(configured(model_files(tmp_path / "ocr"), ocr_rec_max_width=640))

    assert loaded.recognize(line_of(48, 641, dark=320), no_limit()) == ("Парцела", pytest.approx(0.7))
    assert module.created[3].shapes == [(1, 3, 48, 320), (1, 3, 48, 321)]


def test_a_window_count_from_the_width_alone_that_does_not_fit_takes_one_more(tmp_path: Path,
                                                                              ort: ModuleType) -> None:
    # 7 x 93 is 638 wide at height 48, so two windows of 320 by width; but a window of 47 columns is 323 wide.
    loaded = ocrengine.get_engine(configured(model_files(tmp_path / "ocr"), ocr_rec_max_width=320))

    assert loaded.recognize(line_of(7, 93), no_limit())[0] == "Парцела Парцела Парцела"
    assert ort.created[3].shapes == [(1, 3, 48, 320)] * 3


def test_the_time_limit_is_checked_before_each_window_after_the_first(tmp_path: Path, ort: ModuleType) -> None:
    # Review 3: the deadline starts at 0 and is past 10 when the second window would be read.
    loaded = ocrengine.get_engine(configured(model_files(tmp_path / "ocr"), ocr_rec_max_width=640))

    with pytest.raises(ocrengine.OcrTimeout, match="line.png: the OCR took longer than 10 seconds"):
        loaded.recognize(line_of(48, 641), ocrengine.Deadline(10, "line.png", Clock(0.0, 11.0)))

    assert ort.created[3].shapes == [(1, 3, 48, 320)]


# Review 4 (approved 23.11.2026): ocr_ready cannot raise. Any Exception anywhere in the check or the load means "not
# ready", once per process; KeyboardInterrupt and SystemExit still pass.
LOAD_PLACES = ["resolve", "is_dir", "is_file", "ctypes", "import", "session"]


def inject(monkeypatch: pytest.MonkeyPatch, place: str, folder: Path, error: BaseException) -> list[str]:
    """Raises `error` at one place of the check or the load of the OCR; returns the list of times it was raised."""
    raised: list[str] = []

    def at(test, real):
        def patched(*args: object, **kwargs: object) -> object:
            if test(*args):
                raised.append(place)
                raise error
            return real(*args, **kwargs)
        return patched

    if place == "resolve":
        monkeypatch.setattr(Path, "resolve", at(lambda path, *rest: str(path) == str(folder), Path.resolve))
    elif place == "is_dir":
        monkeypatch.setattr(Path, "is_dir", at(lambda path: path == folder, Path.is_dir))
    elif place == "is_file":
        monkeypatch.setattr(Path, "is_file", at(lambda path: path.name == "det_server.onnx", Path.is_file))
    elif place in ("ctypes", "import"):
        name = "pypdfium2" if place == "ctypes" else "numpy"
        monkeypatch.setattr(importlib, "import_module", at(lambda module, *rest: module == name,
                                                           importlib.import_module))
    else:
        module = sys.modules["onnxruntime"]
        monkeypatch.setattr(module, "InferenceSession", at(lambda *args: True, module.InferenceSession))
    return raised


ERRORS = {"resolve": ValueError("embedded null character in path"),
          "is_dir": PermissionError(13, "Access is denied"), "is_file": PermissionError(13, "Access is denied"),
          "ctypes": OSError(193, "%1 is not a valid Win32 application"),
          "import": RuntimeError("module compiled against another API version"),
          "session": RuntimeError("[ONNXRuntimeError] cannot create the session")}


@pytest.mark.parametrize("place", LOAD_PLACES)
def test_any_failure_of_the_check_or_the_load_is_not_ready_once_and_never_raises(tmp_path: Path, ort: ModuleType,
                                                                                 monkeypatch: pytest.MonkeyPatch,
                                                                                 place: str) -> None:
    folder = model_files(tmp_path / "ocr")
    chosen = configured(folder)
    retrieval, tools = load_retrieval_settings(), load_tool_settings()
    ready = cache.fingerprint(chosen), store.fingerprint(IMAGE_OCR, chosen, retrieval, tools)
    ocrengine.clear_engines()
    raised = inject(monkeypatch, place, folder, ERRORS[place])
    loads: list[str] = []
    real_engine = ocrengine.get_engine
    monkeypatch.setattr(ocrengine, "get_engine", lambda settings: loads.append("load") or real_engine(settings))

    broken = [(cache.fingerprint(chosen), store.fingerprint(IMAGE_OCR, chosen, retrieval, tools)) for _ in range(3)]

    assert ocrengine.ocr_ready(chosen) is False
    assert broken == [broken[0]] * 3 and broken[0][0] != ready[0] and broken[0][1] != ready[1]
    # Resolving the folder fails before any load; every other failure is one load, kept for the process.
    assert loads == ([] if place == "resolve" else ["load"]) and raised
    assert len(raised) == (len(broken) * 2 + 1 if place == "resolve" else 1)


@pytest.mark.parametrize("place", LOAD_PLACES)
@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit], ids=["ctrl-c", "exit"])
def test_an_interrupt_during_the_check_is_never_swallowed(tmp_path: Path, ort: ModuleType,
                                                          monkeypatch: pytest.MonkeyPatch, place: str,
                                                          stop: type[BaseException]) -> None:
    folder = model_files(tmp_path / "ocr")
    inject(monkeypatch, place, folder, stop())

    with pytest.raises(stop):
        ocrengine.ocr_ready(configured(folder))
