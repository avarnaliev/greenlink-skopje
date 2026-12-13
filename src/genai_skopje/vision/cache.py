"""The cache of image descriptions (round 013, 23.11.2026): <cache_dir>/vision/<SHA256 of the image>/<key16>.json,
with the text of the description, the tokens it generated and its done_reason. The key is the SHA256 of what shapes
a description: the prompt, the cap of its tokens, and the model with the options of its call. A file that is damaged
or of another shape is a miss and is written again; without a cache folder nothing is kept. A file is written to a
temporary one that then replaces it whole; a write that fails leaves nothing behind and raises nothing, since the
description is used anyway."""

import contextlib
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from genai_skopje.model.config import ModelSettings
from genai_skopje.vision.config import VisionSettings

CACHE_FOLDER = "vision"
_KEY_CHARS = 16


@dataclass(frozen=True)
class Stored:
    text: str
    generated: int
    done_reason: str


def description_key(vision: VisionSettings, model: ModelSettings) -> str:
    """The SHA256 of what shapes a description; a description is always asked without thinking."""
    shaping = {"prompt_sha256": vision.prompt_sha256, "max_tokens_per_call": vision.max_tokens_per_call,
               "model": model.name, "digest": model.digest, "temperature": model.temperature, "seed": model.seed,
               "num_ctx": model.num_ctx, "think": False}
    return hashlib.sha256(json.dumps(shaping, sort_keys=True).encode("utf-8")).hexdigest()


def _path(cache_dir: Path, image_sha256: str, key: str) -> Path:
    return cache_dir / CACHE_FOLDER / image_sha256 / f"{key[:_KEY_CHARS]}.json"


def load_description(cache_dir: Path | None, image_sha256: str, key: str, max_generated: int) -> Stored | None:
    """The stored description, or None when there is none of a usable shape with at most `max_generated` tokens."""
    if cache_dir is None:
        return None
    try:
        entry = json.loads(_path(cache_dir, image_sha256, key).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(entry, dict):
        return None
    text, generated, done_reason = entry.get("text"), entry.get("generated"), entry.get("done_reason")
    if not isinstance(text, str) or not text.strip() or not isinstance(done_reason, str):
        return None
    if isinstance(generated, bool) or not isinstance(generated, int) or not 0 <= generated <= max_generated:
        return None
    return Stored(text, generated, done_reason)


def store_description(cache_dir: Path | None, image_sha256: str, key: str, stored: Stored) -> None:
    if cache_dir is None:
        return
    path = _path(cache_dir, image_sha256, key)
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=path.stem + "-", suffix=".tmp", dir=path.parent)
        temporary = Path(name)
        with os.fdopen(handle, "wb") as file:
            file.write(json.dumps(asdict(stored), ensure_ascii=False).encode("utf-8"))
        os.replace(temporary, path)
        temporary = None
    except OSError:
        return
    finally:
        if temporary is not None:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)
