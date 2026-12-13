"""Helpers for the vision tests (round 013, 23.11.2026): images made with Pillow inside the tests, the vision and
model settings, and a fake model server. No source, question or answer of the challenge is used."""

import io
from dataclasses import replace

from PIL import Image

from genai_skopje.model.config import load_model_settings
from genai_skopje.model.server import ModelServer
from genai_skopje.vision.config import VisionSettings, load_vision_settings
from model.fakeserver import FakeServer

VISION = load_vision_settings()
DESCRIPTION = "A map with two green areas and a blue line between them."


def png(width: int = 64, height: int = 32, colour: tuple[int, int, int] = (20, 140, 40)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, "PNG")
    return buffer.getvalue()


def jpeg(width: int = 48, height: int = 48, colour: tuple[int, int, int] = (200, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, "JPEG")
    return buffer.getvalue()


def vision(**changes: object) -> VisionSettings:
    return replace(VISION, **changes)


def model_server(fake: FakeServer, **overrides: object) -> ModelServer:
    return ModelServer(load_model_settings(None, {"endpoint": fake.url, "name": "m:2b", "digest": "d" * 64,
                                                  "retry_wait_seconds": 0} | overrides))
