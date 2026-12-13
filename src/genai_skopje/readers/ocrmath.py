"""The arithmetic of the deterministic OCR (round 013, 23.11.2026), with no model in it: the recognizer's character
list, the CTC decoding, the text boxes of the detector's probability map, the reading lines and the image operations.

numpy is imported only when a function needs it, never when this module is imported.
"""

import importlib
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType

from genai_skopje.readers import ReadError

DICT_FILE = "mixL.yml"
BLANK = "<blank>"
_ESCAPES = {'"': '"', "\\": "\\", "t": "\t", "n": "\n"}


@dataclass(frozen=True)
class OcrBox:
    """A recognized text box in page pixels, with the recognizer's confidence."""
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    conf: float


@dataclass
class _Row:
    centre: float
    height: float
    boxes: list[OcrBox]


def _unquoted(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] == "'":
        return raw[1:-1].replace("''", "'")
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        out, index, end = [], 1, len(raw) - 1
        while index < end:
            if raw[index] == "\\" and index + 1 < end:
                out.append(_ESCAPES.get(raw[index + 1], raw[index + 1]))
                index += 2
            else:
                out.append(raw[index])
                index += 1
        return "".join(out)
    return raw


def parse_rec_charset(data: bytes) -> list[str]:
    """The `character_dict` of `mixL.yml`, read without PyYAML: `<blank>` first, an empty item is a space, and a space
    is added at the end when the list has none."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ReadError("unsupported", f"The OCR dictionary {DICT_FILE} is not UTF-8 text.") from None
    chars: list[str] = []
    base_indent = None
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if base_indent is None:
            if stripped.startswith("character_dict:"):
                base_indent = indent
            continue
        if not stripped.startswith("-"):
            if indent <= base_indent:
                break
            continue
        value = stripped[1:].strip()
        chars.append(_unquoted(value) if value else " ")
    if not chars:
        raise ReadError("unsupported", f"The OCR dictionary {DICT_FILE} has no character_dict.")
    return [BLANK, *chars, *([] if " " in chars else [" "])]


def ocr_package(name: str, what: str) -> ModuleType:
    """A package imported when it is first needed, by the OCR and by the readers for the model's vision. A package
    that is missing, or one whose import fails with an ImportError (a broken extension, a DLL Python cannot load),
    is unsupported; the message names the package and no purpose (review 3, P3-1, and review 4, 23.11.2026). Any
    other failure, such as the OSError of a DLL that ctypes cannot load, passes to the caller's boundary: the start
    of the OCR of a source, ocr_ready, or the rendering for vision."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        raise ReadError("unsupported", f"{what} is not installed.") from None
    except ImportError as error:
        raise ReadError("unsupported", f"{what} cannot be loaded ({type(error).__name__}).") from None


def numpy() -> ModuleType:
    """numpy, imported when the OCR first needs it; without it the OCR is unsupported."""
    return ocr_package("numpy", "numpy")


def ctc_greedy_decode(seq_probs: object, chars: Sequence[str]) -> tuple[str, float]:
    """The text of a (steps, classes) probability sequence: the best class of each step, repeats collapsed and the
    blank (index 0) dropped; a class beyond `chars` gives no character. With the mean best probability."""
    np = numpy()
    probs = np.asarray(seq_probs, dtype=np.float64)
    if probs.shape[0] == 0:
        return "", 0.0
    best = probs.argmax(axis=1)
    pieces, previous = [], -1
    for index in best.tolist():
        if index != previous and index != 0:
            pieces.append(chars[index] if index < len(chars) else "")
        previous = index
    return "".join(pieces), float(probs.max(axis=1).mean())


Box = tuple[float, float, float, float]


def extract_db_boxes(prob_2d: object, orig_w: int, orig_h: int, *, max_boxes: int, thresh: float = 0.3,
                     box_thresh: float = 0.6, unclip: float = 1.5) -> list[Box]:
    """The text boxes (x0, y0, x1, y1) of a DB probability map, in the order their first pixel is met row by row:
    4-connected pixels above `thresh`, at least 9 of them and 3 wide and high, with a mean of at least `box_thresh`;
    each widened by the unclip pad and scaled to (orig_w, orig_h). At most `max_boxes` of them."""
    np = numpy()
    grid = np.asarray(prob_2d, dtype=np.float64)
    if grid.ndim != 2 or grid.size == 0:
        return []
    nh, nw = grid.shape
    above = (grid > thresh).tolist()
    seen = bytearray(nh * nw)
    scale_x, scale_y = orig_w / float(nw), orig_h / float(nh)
    boxes: list[Box] = []
    for y0, x0 in zip(*(axis.tolist() for axis in np.nonzero(grid > thresh))):
        if seen[y0 * nw + x0]:
            continue
        seen[y0 * nw + x0] = 1
        queue = deque([(x0, y0)])
        xs, ys = [], []
        min_x = max_x = x0
        max_y = y0
        while queue:
            cx, cy = queue.popleft()
            xs.append(cx)
            ys.append(cy)
            min_x, max_x, max_y = min(min_x, cx), max(max_x, cx), max(max_y, cy)
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if 0 <= nx < nw and 0 <= ny < nh and above[ny][nx] and not seen[ny * nw + nx]:
                    seen[ny * nw + nx] = 1
                    queue.append((nx, ny))
        rw, rh = float(max_x - min_x + 1), float(max_y - y0 + 1)
        if len(xs) < 9 or min(rw, rh) < 3.0 or float(grid[ys, xs].sum()) / len(xs) < box_thresh:
            continue
        pad = rw * rh * unclip / (2.0 * (rw + rh))
        boxes.append((max(0.0, (min_x - pad) * scale_x), max(0.0, (y0 - pad) * scale_y),
                      min(float(orig_w), (max_x + 1 + pad) * scale_x), min(float(orig_h), (max_y + 1 + pad) * scale_y)))
        if len(boxes) >= max_boxes:
            break
    return boxes


def _centre(item: OcrBox) -> float:
    return (item.y0 + item.y1) * 0.5


def group_ocr_lines(items: Sequence[OcrBox]) -> list[str]:
    """The reading lines of recognized boxes, top to bottom and left to right. A box joins a line when its centre is
    less than half the smaller height from the line's; a gap of two line heights or more is a column, kept as two
    spaces. Blank texts are dropped."""
    rows: list[_Row] = []
    for item in sorted((item for item in items if item.text.strip()), key=_centre):
        centre, height = _centre(item), max(1.0, item.y1 - item.y0)
        row = next((row for row in rows if abs(row.centre - centre) < 0.5 * min(row.height, height)), None)
        if row is None:
            rows.append(_Row(centre, height, [item]))
            continue
        row.boxes.append(item)
        row.centre = sum(_centre(b) for b in row.boxes) / len(row.boxes)
    lines = []
    for row in sorted(rows, key=lambda row: row.centre):
        ordered = sorted(row.boxes, key=lambda b: b.x0)
        parts = [ordered[0].text.strip()]
        for previous, current in zip(ordered, ordered[1:]):
            parts.append(("  " if current.x0 - previous.x1 >= 2.0 * row.height else " ") + current.text.strip())
        lines.append("".join(parts))
    return lines


# The page and line classifiers' normalisation, in plane order (PP-LCNet and PP-OCRv5 DB).
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
REC_HEIGHT = 48
REC_MIN_WIDTH = 320


def resize(img: object, new_w: int, new_h: int) -> object:
    """Nearest-neighbour resize of an (h, w, 3) image: column x takes min(w - 1, int(x * w / new_w)), rows alike."""
    h, w = img.shape[:2]
    if (w, h) == (new_w, new_h):
        return img
    return resized_window(img, new_w, new_h, 0, 0, new_w, new_h)


def resized_window(img: object, new_w: int, new_h: int, x0: int, y0: int, width: int, height: int) -> object:
    """The window (x0, y0, width, height) of the image resized to (new_w, new_h) as `resize` maps it, computed
    without resizing the rest: a page of 1 x 40,000 pixels never becomes 256 x 10,240,000 (review 1, 23.11.2026)."""
    np = numpy()
    h, w = img.shape[:2]
    x_map = [min(w - 1, int(x * w / new_w)) for x in range(x0, x0 + width)]
    y_map = [min(h - 1, int(y * h / new_h)) for y in range(y0, y0 + height)]
    return img[np.ix_(y_map, x_map)]


def rotate(img: object, angle: int) -> object:
    """The image turned by 90 (counter-clockwise), 180 or 270 degrees; any other angle leaves it as it is."""
    turns = {90: 1, 180: 2, 270: 3}.get(angle)
    return img if turns is None else numpy().rot90(img, turns)


def crop(img: object, x0: float, y0: float, x1: float, y1: float) -> object | None:
    """The whole pixels around a box, clamped to the image; None when under 2 pixels wide or high, or under 8 high
    after a crop more than 1.5 times taller than wide is turned to lie."""
    h, w = img.shape[:2]
    ix0, iy0 = max(0, math.floor(x0)), max(0, math.floor(y0))
    ix1, iy1 = min(w, math.ceil(x1)), min(h, math.ceil(y1))
    cw, ch = ix1 - ix0, iy1 - iy0
    if cw < 2 or ch < 2:
        return None
    part = img[iy0:iy1, ix0:ix1]
    if ch > 1.5 * cw:
        part = rotate(part, 90)
    return part if part.shape[0] >= 8 else None


def normalize_nchw(img: object, *, bgr: bool = False) -> object:
    """A (1, 3, h, w) float32 tensor: each plane (R, G, B, or B, G, R) as (v / 255 - mean) / std of its place."""
    np = numpy()
    planes = img[:, :, (2, 1, 0) if bgr else (0, 1, 2)].astype(np.float64) / 255.0
    planes = (planes - np.array(_MEAN)) / np.array(_STD)
    return planes.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def prep_rec(crop_img: object, *, max_width: int) -> object:
    """The recognizer's (1, 3, 48, W) float32 BGR input: the crop resized to 48 high in proportion, values as
    (v / 255 - 0.5) / 0.5, and padded with 0 to W = at least 320. W is never above max(320, max_width): a wider crop
    is squeezed to it, so the caller splits a long line first (review 1, P2-1, 23.11.2026)."""
    np = numpy()
    h, w = crop_img.shape[:2]
    rw = min(max(1, math.ceil(REC_HEIGHT * w / float(h))), max(REC_MIN_WIDTH, max_width))
    target_w = max(REC_MIN_WIDTH, rw)
    resized = resize(crop_img, rw, REC_HEIGHT)[:, :, (2, 1, 0)].astype(np.float64)
    tensor = np.zeros((1, 3, REC_HEIGHT, target_w), dtype=np.float64)
    tensor[0, :, :, :rw] = ((resized / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
    return tensor.astype(np.float32)
