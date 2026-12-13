"""The arithmetic of the deterministic OCR (round 013, 23.11.2026): the recognizer's character list, the CTC decoding,
the text boxes of the detector, the reading lines and the image operations. No model is run here."""

import importlib
import math
import sys

import numpy as np
import pytest

from genai_skopje.readers import ReadError
from genai_skopje.readers import ocrmath


def test_the_charset_reads_quoted_and_plain_items_after_a_blank() -> None:
    data = ("# the recognizer\n"
            "Global:\n  use_gpu: false\n"
            "PostProcess:\n"
            "  name: CTCLabelDecode\n"
            "  character_dict:\n"
            "\n"
            "    - 'О'\n"
            "    - 'It''s'\n"
            '    - "п"\n'
            '    - "\\""\n'
            '    - "\\\\"\n'
            '    - "\\t"\n'
            "    - ш\n"
            "      nested: 1\n"
            "    # a comment inside the list\n"
            "    - ''\n"
            "  other_key: 1\n"
            "    - not an item\n").encode("utf-8")

    assert ocrmath.parse_rec_charset(data) == ["<blank>", "О", "It's", "п", '"', "\\", "\t", "ш", "", " "]


def test_an_empty_item_is_a_space_and_the_space_is_not_added_twice() -> None:
    data = "character_dict:\n- a\n-\n- b\n".encode("utf-8")

    assert ocrmath.parse_rec_charset(data) == ["<blank>", "a", " ", "b"]


def test_a_quoted_space_is_kept_once() -> None:
    assert ocrmath.parse_rec_charset(b"PostProcess:\n  character_dict:\n    - ' '\n    - x\n") == ["<blank>", " ", "x"]


@pytest.mark.parametrize("data", [
    b"PostProcess:\n  character_dict:\n",
    b"PostProcess:\n  character_dict:\n  name: CTC\n",
    b"PostProcess:\n  name: CTC\n",
    b"",
    "character_dict:\n- \u0428\n".encode("cp1251"),
], ids=["empty-list", "next-key", "no-dict", "empty-file", "not-utf8"])
def test_a_charset_without_characters_is_unsupported(data: bytes) -> None:
    with pytest.raises(ReadError, match="mixL.yml") as error:
        ocrmath.parse_rec_charset(data)

    assert error.value.kind == "unsupported"


CHARS = ["<blank>", "О", "п", " ", "1"]


def steps(*indices: int, top: float = 0.9) -> list[list[float]]:
    return [[top if k == index else 0.01 for k in range(len(CHARS))] for index in indices]


def test_ctc_collapses_repeats_drops_the_blank_and_gives_the_mean_top_probability() -> None:
    probs = steps(0, 1, 1, 2, 3, 4, 0, 4)
    probs[2][1] = 0.7

    text, confidence = ocrmath.ctc_greedy_decode(probs, CHARS)

    assert text == "Оп 11"
    assert confidence == pytest.approx((0.9 * 7 + 0.7) / 8)


def test_ctc_reads_a_numpy_array_and_a_tie_goes_to_the_first_index() -> None:
    probs = np.array([[0.1, 0.8, 0.1, 0.0, 0.0], [0.1, 0.4, 0.4, 0.1, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0]],
                     dtype=np.float32)

    assert ocrmath.ctc_greedy_decode(probs, CHARS)[0] == "О"


@pytest.mark.parametrize("probs", [[], "numpy-empty"], ids=["list", "numpy"])
def test_ctc_of_an_empty_sequence_is_empty_text_with_no_confidence(probs: object) -> None:
    if probs == "numpy-empty":
        probs = np.zeros((0, len(CHARS)), dtype=np.float32)

    assert ocrmath.ctc_greedy_decode(probs, CHARS) == ("", 0.0)


def test_ctc_drops_an_index_beyond_the_charset_but_it_still_breaks_a_repeat() -> None:
    probs = [row + [0.01, 0.01] for row in steps(1, 1, 1)]
    probs[1][len(CHARS) + 1] = 0.99

    text, confidence = ocrmath.ctc_greedy_decode(probs, CHARS)

    assert text == "ОО"
    assert confidence == pytest.approx((0.9 + 0.99 + 0.9) / 3)


def test_without_numpy_the_ocr_is_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)

    with pytest.raises(ReadError, match="numpy is not installed") as error:
        ocrmath.ctc_greedy_decode(steps(1), CHARS)

    assert error.value.kind == "unsupported"


def prob_map(height: int, width: int, *regions: tuple[int, int, int, int, float], dtype=np.float32) -> np.ndarray:
    """A detector map of 0.05 with each (x0, y0, x1, y1, value) region, ends excluded, set to value."""
    grid = np.full((height, width), 0.05, dtype=dtype)
    for x0, y0, x1, y1, value in regions:
        grid[y0:y1, x0:x1] = value
    return grid


def unclipped(x0: int, y0: int, x1: int, y1: int, scale_x: float, scale_y: float, width: float,
              height: float) -> tuple[float, float, float, float]:
    rw, rh = x1 - x0, y1 - y0
    pad = rw * rh * 1.5 / (2.0 * (rw + rh))
    return (max(0.0, (x0 - pad) * scale_x), max(0.0, (y0 - pad) * scale_y), min(width, (x1 + pad) * scale_x),
            min(height, (y1 + pad) * scale_y))


def test_db_boxes_keep_a_strong_region_unclipped_and_scaled_to_the_original() -> None:
    grid = prob_map(64, 64, (12, 24, 32, 32, 0.92))

    boxes = ocrmath.extract_db_boxes(grid, 128, 256, max_boxes=10)

    assert boxes == [pytest.approx(unclipped(12, 24, 32, 32, 2.0, 4.0, 128.0, 256.0))]


def test_db_boxes_are_clamped_to_the_image() -> None:
    boxes = ocrmath.extract_db_boxes(prob_map(16, 16, (0, 0, 16, 16, 0.9)), 32, 32, max_boxes=10)

    assert boxes == [(0.0, 0.0, 32.0, 32.0)]


def test_a_pixel_exactly_on_the_threshold_is_outside_the_region() -> None:
    # 3 x 3 above it with a column of exactly 0.3 beside it: the box is the 3 x 3 alone. In float64, since 0.3 in
    # float32 is a little above 0.3.
    grid = prob_map(16, 16, (4, 4, 7, 7, 0.9), (7, 4, 8, 7, 0.3), dtype=np.float64)

    assert ocrmath.extract_db_boxes(grid, 16, 16, max_boxes=10) == [pytest.approx(unclipped(4, 4, 7, 7, 1, 1, 16, 16))]


@pytest.mark.parametrize("regions, kept", [
    ([(2, 2, 5, 5)], True), ([(2, 2, 3, 5), (2, 4, 5, 5)], False), ([(2, 2, 3, 5), (2, 4, 5, 5), (3, 3, 4, 4)], False),
    ([(2, 2, 5, 3), (2, 4, 5, 5), (2, 3, 3, 4), (4, 3, 5, 4)], False), ([(2, 2, 12, 4)], False),
], ids=["area-9", "area-5-in-3x3", "area-6-in-3x3", "ring-of-8-in-3x3", "side-2"])
def test_a_region_under_9_pixels_or_thinner_than_3_is_dropped(regions: list[tuple[int, int, int, int]],
                                                              kept: bool) -> None:
    grid = prob_map(16, 16, *[(*region, 0.9) for region in regions])

    assert len(ocrmath.extract_db_boxes(grid, 16, 16, max_boxes=10)) == int(kept)


def test_a_region_whose_mean_is_under_box_thresh_is_dropped_and_one_exactly_on_it_is_kept() -> None:
    grid = prob_map(16, 16, (2, 2, 6, 6, 0.5))

    assert len(ocrmath.extract_db_boxes(grid, 16, 16, max_boxes=10, box_thresh=0.5)) == 1
    assert ocrmath.extract_db_boxes(grid, 16, 16, max_boxes=10, box_thresh=0.5000001) == []
    assert ocrmath.extract_db_boxes(prob_map(16, 16, (2, 2, 6, 6, 0.55)), 16, 16, max_boxes=10) == []


def test_the_boxes_come_in_reading_order_and_stop_exactly_at_max_boxes() -> None:
    regions = [(2, 2, 8, 6, 0.9), (20, 2, 26, 6, 0.9), (2, 20, 8, 24, 0.9)]
    grid = prob_map(32, 32, *regions)
    expected = [pytest.approx(unclipped(x0, y0, x1, y1, 1, 1, 32, 32)) for x0, y0, x1, y1, _ in regions]

    assert ocrmath.extract_db_boxes(grid, 32, 32, max_boxes=3) == expected
    assert ocrmath.extract_db_boxes(grid, 32, 32, max_boxes=2) == expected[:2]
    assert ocrmath.extract_db_boxes(grid, 32, 32, max_boxes=1) == expected[:1]


def test_a_region_that_grows_left_of_its_first_pixel_is_one_box() -> None:
    # A T: the top bar starts at x 7, the stem below it runs from x 4 to 9.
    grid = prob_map(20, 20, (7, 6, 8, 11, 0.9), (4, 10, 10, 14, 0.9))

    assert ocrmath.extract_db_boxes(grid, 20, 20, max_boxes=10) == [pytest.approx(unclipped(4, 6, 10, 14, 1, 1, 20,
                                                                                            20))]


@pytest.mark.parametrize("grid", [[], np.zeros((0, 0), dtype=np.float32), [[0.9] * 8] * 0],
                         ids=["list", "numpy", "no-rows"])
def test_an_empty_map_has_no_boxes(grid: object) -> None:
    assert ocrmath.extract_db_boxes(grid, 10, 10, max_boxes=10) == []


def box(x0: float, y0: float, x1: float, y1: float, text: str) -> "ocrmath.OcrBox":
    return ocrmath.OcrBox(x0=x0, y0=y0, x1=x1, y1=y1, text=text, conf=0.9)


def test_lines_read_top_to_bottom_and_left_to_right_with_a_double_space_for_a_column() -> None:
    lines = ocrmath.group_ocr_lines([
        box(200.0, 10.0, 260.0, 30.0, "350 m2"),
        box(90.0, 61.0, 150.0, 81.0, "Центар"),
        box(20.0, 11.0, 100.0, 31.0, " Парцела 1 "),
        box(20.0, 60.0, 80.0, 80.0, "Општина"),
    ])

    assert lines == ["Парцела 1  350 m2", "Општина Центар"]


@pytest.mark.parametrize("gap, separator", [(40.0, "  "), (39.9, " ")], ids=["exactly-2-heights", "just-under"])
def test_a_gap_of_two_line_heights_or_more_is_a_column(gap: float, separator: str) -> None:
    lines = ocrmath.group_ocr_lines([box(0.0, 0.0, 50.0, 20.0, "a"), box(50.0 + gap, 0.0, 120.0 + gap, 20.0, "b")])

    assert lines == [f"a{separator}b"]


@pytest.mark.parametrize("shift, count", [(9.9, 1), (10.0, 2)], ids=["under-half-a-height", "half-a-height"])
def test_boxes_join_a_line_when_their_centres_are_under_half_a_height_apart(shift: float, count: int) -> None:
    lines = ocrmath.group_ocr_lines([box(0.0, 0.0, 50.0, 20.0, "a"), box(60.0, shift, 110.0, 20.0 + shift, "b")])

    assert len(lines) == count


def test_blank_texts_are_dropped_and_no_box_gives_no_line() -> None:
    assert ocrmath.group_ocr_lines([box(0.0, 0.0, 10.0, 10.0, "  "), box(0.0, 40.0, 10.0, 50.0, "x")]) == ["x"]
    assert ocrmath.group_ocr_lines([box(0.0, 0.0, 10.0, 10.0, "")]) == []
    assert ocrmath.group_ocr_lines([]) == []


# The nested-list image operations of experiment E29 (21.11.2026), the reference the numpy operations must equal.
MEAN_RGB, STD_RGB = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def e29_resize(img: list, new_w: int, new_h: int) -> list:
    h, w = len(img), len(img[0])
    x_map = [min(w - 1, int(x * w / new_w)) for x in range(new_w)]
    return [[img[min(h - 1, int(y * h / new_h))][sx] for sx in x_map] for y in range(new_h)]


def e29_rotate(img: list, angle: int) -> list:
    h, w = len(img), len(img[0])
    if angle == 90:
        return [[img[y][w - 1 - x] for y in range(h)] for x in range(w)]
    if angle == 180:
        return [[row[w - 1 - x] for x in range(w)] for row in reversed(img)]
    return [[img[h - 1 - y][x] for y in range(h)] for x in range(w)]


def e29_norm(img: list, bgr: bool) -> list:
    order = (2, 1, 0) if bgr else (0, 1, 2)
    return [[[((px[ci] / 255.0) - MEAN_RGB[plane]) / STD_RGB[plane] for px in row] for row in img]
            for plane, ci in enumerate(order)]


def e29_rec(crop: list) -> list:
    h, w = len(crop), len(crop[0])
    target_w = max(320, math.ceil(48.0 * w / float(h)))
    rw = min(target_w, max(1, math.ceil(48.0 * w / float(h))))
    resized = e29_resize(crop, rw, 48)
    return [[[((resized[y][x][ci] / 255.0 - 0.5) / 0.5) if x < rw else 0.0 for x in range(target_w)]
             for y in range(48)] for ci in (2, 1, 0)]


def image(height: int, width: int) -> np.ndarray:
    values = (np.arange(height * width * 3, dtype=np.int64) * 37 % 251).astype(np.uint8)
    return values.reshape(height, width, 3)


@pytest.mark.parametrize("size, new", [((7, 5), (3, 11)), ((4, 9), (9, 4)), ((10, 10), (4, 4)), ((3, 2), (320, 48))])
def test_the_resize_is_the_nearest_neighbour_mapping_of_e29(size: tuple[int, int], new: tuple[int, int]) -> None:
    img = image(*size)

    resized = ocrmath.resize(img, *new)

    assert resized.shape == (new[1], new[0], 3)
    assert resized.tolist() == e29_resize(img.tolist(), *new)


def test_a_resize_to_the_same_size_is_the_image_itself() -> None:
    img = image(4, 6)

    assert ocrmath.resize(img, 6, 4) is img


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_the_rotations_turn_as_e29(angle: int) -> None:
    img = image(3, 5)

    assert ocrmath.rotate(img, angle).tolist() == e29_rotate(img.tolist(), angle)


def test_a_rotation_of_0_is_the_image_itself_and_90_is_counter_clockwise() -> None:
    img = np.array([[[1, 1, 1], [2, 2, 2]]], dtype=np.uint8)

    assert ocrmath.rotate(img, 0) is img
    assert ocrmath.rotate(img, 90)[:, 0, 0].tolist() == [2, 1]


def test_a_crop_takes_the_whole_pixels_around_the_box() -> None:
    img = image(20, 30)

    cropped = ocrmath.crop(img, 2.5, 3.2, 25.1, 12.0)

    assert cropped.tolist() == img[3:12, 2:26].tolist()


def test_a_crop_is_clamped_to_the_image() -> None:
    img = image(20, 30)

    assert ocrmath.crop(img, -4.0, -3.0, 40.0, 50.0).tolist() == img.tolist()


@pytest.mark.parametrize("box", [(0.0, 0.0, 1.0, 10.0), (0.0, 0.0, 10.0, 1.0), (0.0, 0.0, 30.0, 7.0)],
                         ids=["1-wide", "1-high", "7-high"])
def test_a_crop_too_small_to_read_is_none(box: tuple[float, float, float, float]) -> None:
    assert ocrmath.crop(image(20, 30), *box) is None


def test_a_crop_exactly_8_high_and_2_wide_is_kept() -> None:
    assert ocrmath.crop(image(20, 30), 0.0, 0.0, 30.0, 8.0).shape == (8, 30, 3)
    assert ocrmath.crop(image(20, 30), 0.0, 0.0, 6.0, 9.0).shape == (9, 6, 3)


@pytest.mark.parametrize("box, turned", [((0.0, 0.0, 8.0, 13.0), True), ((0.0, 0.0, 8.0, 12.0), False)],
                         ids=["above-1.5", "exactly-1.5"])
def test_a_crop_more_than_one_and_a_half_times_taller_than_wide_is_turned(box: tuple[float, ...], turned: bool) -> None:
    img = image(20, 30)
    part = img[:int(box[3]), :int(box[2])]

    cropped = ocrmath.crop(img, *box)

    assert cropped.tolist() == (e29_rotate(part.tolist(), 90) if turned else part.tolist())


@pytest.mark.parametrize("bgr", [False, True], ids=["rgb", "bgr"])
def test_the_normalisation_gives_nchw_float32_as_e29(bgr: bool) -> None:
    img = image(5, 7)

    tensor = ocrmath.normalize_nchw(img, bgr=bgr)

    assert (tensor.dtype, tensor.shape) == (np.float32, (1, 3, 5, 7))
    assert tensor[0].tolist() == np.asarray(e29_norm(img.tolist(), bgr), dtype=np.float32).tolist()


@pytest.mark.parametrize("size, width", [((10, 20), 320), ((10, 100), 480), ((48, 320), 320), ((48, 321), 321)],
                         ids=["padded", "wide", "exactly-320", "one-past-320"])
def test_the_recognizer_input_is_48_high_bgr_and_padded_to_at_least_320(size: tuple[int, int], width: int) -> None:
    crop = image(*size)

    tensor = ocrmath.prep_rec(crop, max_width=8192)

    assert (tensor.dtype, tensor.shape) == (np.float32, (1, 3, 48, width))
    assert tensor[0].tolist() == np.asarray(e29_rec(crop.tolist()), dtype=np.float32).tolist()


@pytest.mark.parametrize("max_width, width", [(640, 640), (100, 320), (8192, 1000)],
                         ids=["at-the-bound", "under-the-minimum", "within"])
def test_the_recognizer_input_is_never_wider_than_its_bound(max_width: int, width: int) -> None:
    # Review 1, P2-1: a crop of 48 x 1000 is squeezed to the bound, never wider than max(320, max_width).
    assert ocrmath.prep_rec(image(48, 1000), max_width=max_width).shape == (1, 3, 48, width)


# Review 4, R3: the reader of images for the model's vision uses the same door; its messages name no purpose.
@pytest.mark.parametrize("error, message", [
    (ModuleNotFoundError("No module named 'PIL'"), "Pillow is not installed."),
    (ImportError("DLL load failed while importing _imaging"), "Pillow cannot be loaded (ImportError)."),
], ids=["missing", "not-loading"])
def test_a_package_that_does_not_import_has_a_message_without_a_purpose(monkeypatch: pytest.MonkeyPatch,
                                                                      error: ImportError, message: str) -> None:
    def failing(name: str, package: str | None = None) -> object:
        raise error

    monkeypatch.setattr(importlib, "import_module", failing)

    with pytest.raises(ReadError) as raised:
        ocrmath.ocr_package("PIL.Image", "Pillow")

    assert (raised.value.kind, str(raised.value)) == ("unsupported", message)
    assert "OCR" not in str(raised.value)


def test_a_page_pdfium_cannot_render_has_a_message_without_a_purpose() -> None:
    from genai_skopje.readers.ocr import _pdfium_call

    def failing() -> object:
        raise RuntimeError("pdfium could not render the page")

    with pytest.raises(ReadError) as raised:
        _pdfium_call("plan.pdf", failing)

    assert (raised.value.kind, str(raised.value)) == ("unsupported", "plan.pdf cannot be rendered.")
