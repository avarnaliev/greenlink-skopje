"""The deterministic OCR engine (round 013, 23.11.2026): four ONNX sessions, no generative model, and the time limit
of one source.

A page is turned upright by the page classifier, its text boxes come from the DB detector, each box is cropped,
checked by the line classifier and read by the CTC recognizer; a line the classifier suspects to be upside down is
read turned by 180 degrees too, and that reading is taken only when the recognizer is surer of it. The boxes then
make the reading lines.

The settings bound every array (review 1, P2-1, 23.11.2026): a page with a side longer than ocr_max_side is scaled
down to it first, and a line wider than ocr_rec_max_width at the recognizer's height is read in equal windows. A
time-out is an OcrTimeout; any other failure is caught where the OCR of a source starts, in readers.ocr. ocr_ready,
which never raises, tells the cache fingerprints whether the OCR can run at all.
"""

import hashlib
import math
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import ReadError
from genai_skopje.readers.ocrmath import (DICT_FILE, REC_HEIGHT, OcrBox, crop, ctc_greedy_decode, extract_db_boxes,
                                          group_ocr_lines, normalize_nchw, numpy, ocr_package, parse_rec_charset,
                                          prep_rec, resize, resized_window, rotate)

DOC_ORI = "doc_ori.onnx"
DET_SERVER = "det_server.onnx"
DET_MOBILE = "det_mobile.onnx"
TEXTLINE_ORI = "textline_ori.onnx"
RECOGNIZER = "mixL.onnx"
_PROVIDERS = ["CPUExecutionProvider"]
_LOCK = threading.Lock()
_ENGINES: dict[tuple[str, str, int, int, int, int, int], "OcrEngine"] = {}
# Whether the OCR can run, per resolved models folder and pin; a failure is kept too (review 1, D1, 23.11.2026).
_READY: dict[tuple[str, str], bool] = {}
_READY_LOCK = threading.Lock()
_RUNTIME_PACKAGES = (("numpy", "numpy"), ("PIL.Image", "Pillow"), ("pypdfium2", "pypdfium2"))

_ANGLES = (0, 90, 180, 270)
_PAGE_SIDE = 224
_PAGE_SHORT_SIDE = 256.0
_DET_STRIDE = 32
_LINE_SIZE = (160, 80)
_FLIP_MIN = 0.8


def monotonic() -> float:
    return time.monotonic()


class OcrTimeout(ReadError):
    """The OCR of a source took longer than ocr_timeout_seconds: too_large, told apart from the other limits so a PDF
    can keep its text layer (review 1, D4, 23.11.2026)."""

    def __init__(self, message: str) -> None:
        super().__init__("too_large", message)


class Deadline:
    """The end of the OCR time of one source, on an injectable monotonic clock."""

    def __init__(self, seconds: int, name: str, clock: Callable[[], float] | None = None) -> None:
        self.seconds, self.name = seconds, name
        self._clock = clock or monotonic
        self._end = self._clock() + seconds

    def check(self) -> None:
        if self._clock() > self._end:
            raise OcrTimeout(f"{self.name}: the OCR took longer than {self.seconds} seconds.")


class OcrEngine:
    """The OCR of one page image (h, w, 3) RGB uint8 over the page classifier, the detector, the line classifier and
    the recognizer with its characters (review 1, P2-1, and review 3, 23.11.2026). The page and its crops have no
    side longer than max_side; the model inputs have these sides:
    - page classifier: 224 x 224, cut from the page without resizing the rest;
    - detector: each side the page's side scaled to at most long_side and rounded to a multiple of 32, so at least
      32 and at most min(max_side, long_side) + 16;
    - line classifier: 160 x 80;
    - recognizer: 48 high and from 320 to max(320, rec_max_width) wide.
    So a max_side below 224 still gives the fixed 224 x 224 and 48 x 320 inputs."""

    def __init__(self, doc_ori: object, detector: object, textline_ori: object, recognizer: object,
                 chars: Sequence[str], *, long_side: int, max_boxes: int, max_side: int, rec_max_width: int) -> None:
        self.doc_ori, self.detector, self.textline_ori, self.recognizer = doc_ori, detector, textline_ori, recognizer
        self.chars, self.long_side, self.max_boxes = list(chars), long_side, max_boxes
        self.max_side, self.rec_max_width = max_side, rec_max_width

    @staticmethod
    def _run(session: object, tensor: object) -> object:
        """The first output of a session. A session that fails is caught at the start of the OCR of the source, in
        readers.ocr (review 4, 23.11.2026)."""
        np = numpy()
        name = session.get_inputs()[0].name
        return np.asarray(session.run(None, {name: tensor})[0], dtype=np.float32)

    def page_angle(self, img: object, deadline: Deadline) -> int:
        """The angle of the page from the 224 x 224 centre of the page resized to short side 256; only the centre is
        computed."""
        deadline.check()
        h, w = img.shape[:2]
        scale = _PAGE_SHORT_SIDE / min(h, w)
        rw, rh = max(_PAGE_SIDE, int(round(w * scale))), max(_PAGE_SIDE, int(round(h * scale)))
        y0, x0 = (rh - _PAGE_SIDE) // 2, (rw - _PAGE_SIDE) // 2
        centre = resized_window(img, rw, rh, x0, y0, _PAGE_SIDE, _PAGE_SIDE)
        probs = self._run(self.doc_ori, normalize_nchw(centre))[0][:len(_ANGLES)]
        return _ANGLES[int(probs.argmax())]

    def detect_boxes(self, img: object) -> list[tuple[float, float, float, float]]:
        h, w = img.shape[:2]
        ratio = min(1.0, self.long_side / float(max(h, w)))
        nh = max(_DET_STRIDE, int(round(h * ratio / _DET_STRIDE)) * _DET_STRIDE)
        nw = max(_DET_STRIDE, int(round(w * ratio / _DET_STRIDE)) * _DET_STRIDE)
        out = self._run(self.detector, normalize_nchw(resize(img, nw, nh), bgr=True))
        return extract_db_boxes(out[0][0], w, h, max_boxes=self.max_boxes)

    def is_line_suspect_flipped(self, line: object) -> bool:
        probs = self._run(self.textline_ori, normalize_nchw(resize(line, *_LINE_SIZE)))[0]
        return len(probs) >= 2 and probs[1] > probs[0] and probs[1] > _FLIP_MIN

    def recognize(self, line: object, deadline: Deadline) -> tuple[str, float]:
        """The text of a line and its confidence. A line wider than rec_max_width at height 48 is cut into the fewest
        equal windows whose width fits; their texts are joined by a space, the blank ones left out, and the
        confidence is the mean of the windows. The deadline is checked before each window after the first."""
        h, w = line.shape[:2]
        windows = max(1, math.ceil(math.ceil(REC_HEIGHT * w / h) / self.rec_max_width))
        while math.ceil(REC_HEIGHT * math.ceil(w / windows) / h) > self.rec_max_width:
            windows += 1
        texts, confidence = [], 0.0
        for index in range(windows):
            if index:
                deadline.check()
            window = line[:, index * w // windows:(index + 1) * w // windows]
            tensor = prep_rec(window, max_width=self.rec_max_width)
            text, conf = ctc_greedy_decode(self._run(self.recognizer, tensor)[0], self.chars)
            texts.append(text.strip())
            confidence += conf
        return " ".join(text for text in texts if text), confidence / windows

    def read_page_lines(self, img: object, deadline: Deadline) -> list[str]:
        """The reading lines of a page; a page with a side longer than max_side is first scaled down to it, before
        any other array is made. The deadline is checked before the page classifier and before each box."""
        if img.size == 0:
            return []
        h, w = img.shape[:2]
        if max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
            img = resize(img, max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        angle = self.page_angle(img, deadline)
        img = rotate(img, angle)
        found: list[OcrBox] = []
        for x0, y0, x1, y1 in self.detect_boxes(img):
            deadline.check()
            line = crop(img, x0, y0, x1, y1)
            if line is None:
                continue
            suspect = self.is_line_suspect_flipped(line)
            text, conf = self.recognize(line, deadline)
            if suspect:
                turned_text, turned_conf = self.recognize(rotate(line, 180), deadline)
                if turned_conf > conf:
                    text, conf = turned_text, turned_conf
            if cleaned := text.replace("\x00", "").strip():
                found.append(OcrBox(x0, y0, x1, y1, cleaned, conf))
        return group_ocr_lines(found)


def clear_engines() -> None:
    with _LOCK:
        _ENGINES.clear()
    with _READY_LOCK:
        _READY.clear()


def ocr_ready(settings: ReaderSettings) -> bool:
    """Whether the OCR can run: the folder, the five pinned models, onnxruntime, numpy, Pillow and pypdfium2. Checked
    once per process for a folder and pin, and part of the cache fingerprints instead of the folder itself, so a read
    without OCR is never served once the OCR works. Without a models folder it is False at once: no disk, no import.

    It never raises (review 4, 23.11.2026): any Exception of the check or the load, of whatever type (a DLL that
    ctypes cannot load, a folder that cannot be listed), is "not ready". A folder that cannot even be resolved is not
    ready at once and is not kept, since nothing was loaded. KeyboardInterrupt and SystemExit pass."""
    if not settings.ocr_models_dir:
        return False
    try:
        key = (str(Path(settings.ocr_models_dir).expanduser().resolve()), settings.ocr_models_sha256)
    except Exception:
        return False
    with _READY_LOCK:
        if (ready := _READY.get(key)) is None:
            try:
                get_engine(settings)
                for name, what in _RUNTIME_PACKAGES:
                    ocr_package(name, what)
                ready = True
            except Exception:
                ready = False
            ready = _READY[key] = ready
        return ready


def get_engine(settings: ReaderSettings) -> OcrEngine:
    """The engine of the configured models, loaded once per folder, pin, threads, long side and box limit. A missing
    folder, model or package, an empty pin or another one is a ReadError of kind unsupported, never kept."""
    folder = Path(settings.ocr_models_dir).expanduser().resolve()
    key = (str(folder), settings.ocr_models_sha256, settings.ocr_threads, settings.ocr_long_side,
           settings.ocr_max_boxes, settings.ocr_max_side, settings.ocr_rec_max_width)
    with _LOCK:
        if (engine := _ENGINES.get(key)) is None:
            engine = _ENGINES[key] = _load(folder, settings)
        return engine


def models_digest(files: Sequence[tuple[str, bytes]]) -> str:
    """The pin of the models: SHA256 over `<name>\0<SHA256 of the file in hex>\n` of each file, in order."""
    digest = hashlib.sha256()
    for name, data in files:
        digest.update(f"{name}\0{hashlib.sha256(data).hexdigest()}\n".encode("utf-8"))
    return digest.hexdigest()


def _model_bytes(folder: Path, name: str) -> bytes:
    path = folder / name
    try:
        # Only a file of the folder itself: a link that leads elsewhere is refused.
        if not path.is_file() or path.resolve().parent != folder:
            raise ReadError("unsupported", f"The OCR model {name} is missing in the OCR models folder.")
        return path.read_bytes()
    except OSError as error:
        # A locked or unreadable file: named by the model and the error type, never by its path.
        raise ReadError("unsupported", f"The OCR model {name} cannot be read ({type(error).__name__}).") from None


def _load(folder: Path, settings: ReaderSettings) -> OcrEngine:
    if not folder.is_dir():
        raise ReadError("unsupported", f"The OCR models folder {folder} does not exist.")
    detector = DET_SERVER if (folder / DET_SERVER).is_file() or not (folder / DET_MOBILE).is_file() else DET_MOBILE
    names = (DOC_ORI, detector, TEXTLINE_ORI, RECOGNIZER, DICT_FILE)
    files = {name: _model_bytes(folder, name) for name in names}
    digest = models_digest([(name, files[name]) for name in names])
    if not settings.ocr_models_sha256:
        raise ReadError("unsupported", f"[readers] ocr_models_sha256 is not pinned; the OCR models in the folder have "
                                       f"the digest {digest}.")
    if digest != settings.ocr_models_sha256:
        raise ReadError("unsupported", f"The OCR models have the digest {digest}, not the pinned "
                                       f"{settings.ocr_models_sha256}.")
    ort = ocr_package("onnxruntime", "onnxruntime")
    chars = parse_rec_charset(files[DICT_FILE])
    sessions = [_session(ort, name, files[name], settings.ocr_threads) for name in names[:4]]
    return OcrEngine(*sessions, chars, long_side=settings.ocr_long_side, max_boxes=settings.ocr_max_boxes,
                     max_side=settings.ocr_max_side, rec_max_width=settings.ocr_rec_max_width)


def _session(ort: object, name: str, model: bytes, threads: int) -> object:
    """A CPU session of the pinned bytes themselves, so the file cannot change between the pin and the load."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    try:
        return ort.InferenceSession(model, sess_options=options, providers=_PROVIDERS)
    except Exception:
        raise ReadError("unsupported", f"The OCR model {name} cannot be loaded.") from None
