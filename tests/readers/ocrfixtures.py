"""Fakes for the OCR tests (round 013, 23.11.2026): ONNX sessions that compute their answer from their input, pages
painted in numpy, and a models folder of stand-in files. No real model is ever loaded or run.

A page is white with dark rectangles; the fake detector marks every dark pixel as text, and the fake recognizer reads
the darkest shade of its crop and gives the text the test assigned to that shade.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

LETTERS = ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:-"
           "АБВГДЃЕЖЗЅИЈКЛЉМНЊОПРСТЌУФХЦЧЏШабвгдѓежзѕијклљмнњопрстќуфхцчџш")
CHARSET_YML = "PostProcess:\n  character_dict:\n" + "".join(f"    - '{c}'\n" for c in LETTERS)
CHARS = ["<blank>", *LETTERS, " "]
MODEL_NAMES = ("doc_ori.onnx", "det_server.onnx", "textline_ori.onnx", "mixL.onnx")
Run = Callable[[np.ndarray], object]


class FakeSession:
    """An ONNX session whose single output is `run(input)`; it keeps the shape of every input it was given."""

    def __init__(self, run: Run) -> None:
        self.run_fn = run
        self.shapes: list[tuple[int, ...]] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="x")]

    def run(self, outputs: object, feed: dict[str, np.ndarray]) -> list[object]:
        assert outputs is None and list(feed) == ["x"]
        self.shapes.append(feed["x"].shape)
        return [self.run_fn(feed["x"])]


def page(width: int, height: int, *rects: tuple[int, int, int, int, int]) -> np.ndarray:
    """A white (height, width, 3) page with each (x0, y0, x1, y1, shade) rectangle painted in that grey."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    for x0, y0, x1, y1, shade in rects:
        img[y0:y1, x0:x1] = shade
    return img


def doc_angle(index: int = 0) -> Run:
    """The page classifier answering class `index` of (0, 90, 180, 270)."""
    return lambda tensor: np.eye(4, dtype=np.float32)[index][np.newaxis]


def det_dark(tensor: np.ndarray) -> np.ndarray:
    """The detector map: 0.95 on every pixel darker than mid grey of the BGR input normalised for PP-OCRv5 DB."""
    blue = tensor[0, 0] * 0.229 + 0.485
    return ((blue < 0.5).astype(np.float32) * 0.95)[np.newaxis, np.newaxis]


def textline(flipped: bool = False) -> Run:
    return lambda tensor: np.array([[0.1, 0.9]] if flipped else [[0.9, 0.1]], dtype=np.float32)


def ctc(text: str, conf: float = 0.95) -> np.ndarray:
    """A (1, steps, classes) recognizer output that decodes to `text` with confidence `conf`."""
    steps = []
    for character in text:
        steps += [CHARS.index(character), 0]
    probs = np.full((max(1, len(steps)), len(CHARS)), (1.0 - conf) / len(CHARS), dtype=np.float32)
    for step, index in enumerate(steps or [0]):
        probs[step, index] = conf
    return probs[np.newaxis]


def shade_of(tensor: np.ndarray) -> int:
    """The darkest grey of a recognizer input, normalised as (v / 255 - 0.5) / 0.5."""
    return int(round((float(tensor[0, 0].min()) * 0.5 + 0.5) * 255))


def rec_by_shade(texts: dict[int, str], conf: float = 0.95) -> Run:
    """The text of the nearest assigned shade within 8 greys, so a JPEG's small changes still read."""
    def run(tensor: np.ndarray) -> np.ndarray:
        shade = shade_of(tensor)
        near = [key for key in sorted(texts, key=lambda key: abs(key - shade)) if abs(key - shade) <= 8]
        return ctc(texts[near[0]] if near else "", conf)
    return run


def sessions(texts: dict[int, str], *, angle: int = 0, flipped: bool = False) -> dict[str, FakeSession]:
    return {"doc_ori": FakeSession(doc_angle(angle)), "det": FakeSession(det_dark),
            "textline": FakeSession(textline(flipped)), "rec": FakeSession(rec_by_shade(texts))}


def model_files(folder: Path, detector: str = "det_server.onnx", yml: str = CHARSET_YML) -> Path:
    """A models folder of stand-in files: each .onnx file holds its own name, which the fake onnxruntime reads."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("doc_ori.onnx", detector, "textline_ori.onnx", "mixL.onnx"):
        (folder / name).write_bytes(name.encode("ascii"))
    (folder / "mixL.yml").write_text(yml, encoding="utf-8", newline="\n")
    return folder


def pin_of(folder: Path, detector: str = "det_server.onnx") -> str:
    """The pin of a models folder, computed here independently of the code under test."""
    digest = hashlib.sha256()
    for name in ("doc_ori.onnx", detector, "textline_ori.onnx", "mixL.onnx", "mixL.yml"):
        digest.update(f"{name}\0{hashlib.sha256((folder / name).read_bytes()).hexdigest()}\n".encode("utf-8"))
    return digest.hexdigest()


class Clock:
    """A monotonic clock that gives the listed times, then stays at the last one."""

    def __init__(self, *times: float) -> None:
        self.times = list(times)

    def __call__(self) -> float:
        return self.times.pop(0) if len(self.times) > 1 else self.times[0]


ROLE_OF = {"doc_ori.onnx": "doc_ori", "det_server.onnx": "det", "det_mobile.onnx": "det",
           "textline_ori.onnx": "textline", "mixL.onnx": "rec"}


class SessionOptions:
    """Holds whatever options the code sets."""


def fake_onnxruntime(roles: dict[str, Run]) -> ModuleType:
    """An onnxruntime whose InferenceSession reads the stand-in model's name from its bytes and answers as that
    role; `created` lists every session with its model, options and providers."""
    module = ModuleType("onnxruntime")
    module.created = []
    module.SessionOptions = SessionOptions
    module.ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL="sequential", ORT_PARALLEL="parallel")

    def inference_session(model: bytes, sess_options: object = None, providers: object = None) -> FakeSession:
        name = model.decode("ascii")
        session = FakeSession(roles[ROLE_OF[name]])
        session.model, session.options, session.providers = name, sess_options, providers
        module.created.append(session)
        return session

    module.InferenceSession = inference_session
    return module


def roles(texts: dict[int, str], *, angle: int = 0, flipped: bool = False) -> dict[str, Run]:
    return {name: session.run_fn for name, session in sessions(texts, angle=angle, flipped=flipped).items()}


class FakePdfium:
    """A pypdfium2 whose documents render page index i as `images[i]`, a white page when absent; it records every
    page rendered with its scale and every object closed. With `fail` a render raises."""

    def __init__(self, images: dict[int, np.ndarray] | None = None, size: tuple[float, float] = (612.0, 792.0),
                 fail: bool = False) -> None:
        self.images, self.size, self.fail = images or {}, size, fail
        self.rendered: list[tuple[int, float]] = []
        self.closed: list[str] = []
        self.module = ModuleType("pypdfium2")
        self.module.PdfDocument = lambda data: _FakeDocument(self, data)


class _FakeDocument:
    def __init__(self, owner: FakePdfium, data: bytes) -> None:
        assert data.startswith(b"%PDF-")
        self.owner = owner

    def __getitem__(self, index: int) -> "_FakePage":
        return _FakePage(self.owner, index)

    def close(self) -> None:
        self.owner.closed.append("document")


class _FakePage:
    def __init__(self, owner: FakePdfium, index: int) -> None:
        self.owner, self.index = owner, index

    def get_size(self) -> tuple[float, float]:
        return self.owner.size

    def render(self, scale: float) -> "_FakeBitmap":
        if self.owner.fail:
            raise RuntimeError("pdfium could not render the page")
        self.owner.rendered.append((self.index, scale))
        return _FakeBitmap(self.owner, self.owner.images.get(self.index, page(100, 100)))

    def close(self) -> None:
        self.owner.closed.append(f"page {self.index}")


class _FakeBitmap:
    def __init__(self, owner: FakePdfium, img: np.ndarray) -> None:
        self.owner, self.img = owner, img

    def to_pil(self) -> object:
        from PIL import Image
        return Image.fromarray(self.img)

    def close(self) -> None:
        self.owner.closed.append("bitmap")
