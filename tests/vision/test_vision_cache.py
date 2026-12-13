"""The cache of image descriptions: one JSON file per image and key, written whole or not at all (round 013,
23.11.2026)."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.model.config import load_model_settings
from genai_skopje.vision import cache as vision_cache
from genai_skopje.vision.cache import Stored, description_key, load_description, store_description
from genai_skopje.vision.config import load_vision_settings

IMAGE = "a" * 64
MODEL = load_model_settings(None, {"name": "m:2b", "digest": "d" * 64})
VISION = load_vision_settings()
# A key of the right shape; the key of the settings is tested at the end.
KEY = "c" * 64
STORED = Stored("A map with two green areas.", 37, "stop")


def path_of(cache: Path, key: str = KEY) -> Path:
    return cache / "vision" / IMAGE / f"{key[:16]}.json"


def test_a_stored_description_is_found_again(tmp_path: Path) -> None:
    store_description(tmp_path, IMAGE, KEY, STORED)

    assert load_description(tmp_path, IMAGE, KEY, 512) == STORED
    assert json.loads(path_of(tmp_path).read_text(encoding="utf-8")) == {
        "text": STORED.text, "generated": 37, "done_reason": "stop"}
    assert [p.name for p in path_of(tmp_path).parent.iterdir()] == [path_of(tmp_path).name]


def test_a_description_cut_at_its_cap_is_kept_with_its_done_reason(tmp_path: Path) -> None:
    cut = Stored("A plan of", 512, "length")
    store_description(tmp_path, IMAGE, KEY, cut)

    assert load_description(tmp_path, IMAGE, KEY, 512) == cut


def test_cyrillic_text_round_trips(tmp_path: Path) -> None:
    stored = Stored("Мапа со зелени површини.", 12, "stop")
    store_description(tmp_path, IMAGE, KEY, stored)

    assert load_description(tmp_path, IMAGE, KEY, 512) == stored


def test_nothing_stored_is_a_miss(tmp_path: Path) -> None:
    assert load_description(tmp_path, IMAGE, KEY, 512) is None
    store_description(tmp_path, IMAGE, KEY, STORED)
    assert load_description(tmp_path, "b" * 64, KEY, 512) is None
    assert load_description(tmp_path, IMAGE, "e" * 64, 512) is None


def test_without_a_cache_folder_nothing_is_kept(tmp_path: Path) -> None:
    store_description(None, IMAGE, KEY, STORED)

    assert load_description(None, IMAGE, KEY, 512) is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("raw", [
    b"{not json", b"\xff\xfe", b"[1, 2]", b'{"text": "A map.", "generated": 3}',
    b'{"text": 3, "generated": 3, "done_reason": "stop"}',
    b'{"text": "A map.", "generated": true, "done_reason": "stop"}',
    b'{"text": "A map.", "generated": -1, "done_reason": "stop"}',
    b'{"text": "A map.", "generated": 2.5, "done_reason": "stop"}',
    b'{"text": "A map.", "generated": 513, "done_reason": "stop"}',
    b'{"text": "A map.", "generated": 3, "done_reason": null}',
    b'{"text": "  ", "generated": 3, "done_reason": "stop"}',
], ids=["not-json", "not-utf-8", "list", "missing-field", "text-number", "generated-bool", "generated-negative",
        "generated-float", "over-the-cap", "done-reason-null", "blank-text"])
def test_a_damaged_or_wrong_shaped_file_is_a_miss_and_is_replaced(tmp_path: Path, raw: bytes) -> None:
    path = path_of(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)

    assert load_description(tmp_path, IMAGE, KEY, 512) is None
    store_description(tmp_path, IMAGE, KEY, STORED)
    assert load_description(tmp_path, IMAGE, KEY, 512) == STORED


def test_a_generated_count_exactly_at_the_cap_is_kept(tmp_path: Path) -> None:
    store_description(tmp_path, IMAGE, KEY, Stored("A map.", 512, "length"))

    assert load_description(tmp_path, IMAGE, KEY, 512) == Stored("A map.", 512, "length")
    assert load_description(tmp_path, IMAGE, KEY, 511) is None


def test_a_folder_in_place_of_the_file_is_a_miss(tmp_path: Path) -> None:
    path_of(tmp_path).mkdir(parents=True)

    assert load_description(tmp_path, IMAGE, KEY, 512) is None


def test_a_failed_write_leaves_nothing_behind_and_raises_nothing(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(source: object, target: object) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(vision_cache.os, "replace", refuse)

    store_description(tmp_path, IMAGE, KEY, STORED)

    assert list(path_of(tmp_path).parent.iterdir()) == []


def test_a_cache_folder_that_cannot_be_made_raises_nothing(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_bytes(b"x")

    store_description(blocked, IMAGE, KEY, STORED)

    assert load_description(blocked, IMAGE, KEY, 512) is None


def test_a_failed_write_keeps_the_previous_description(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_description(tmp_path, IMAGE, KEY, STORED)
    real = os.replace

    def refuse(source: object, target: object) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(vision_cache.os, "replace", refuse)
    store_description(tmp_path, IMAGE, KEY, Stored("Another.", 3, "stop"))
    monkeypatch.setattr(vision_cache.os, "replace", real)

    assert load_description(tmp_path, IMAGE, KEY, 512) == STORED
    assert len(list(path_of(tmp_path).parent.iterdir())) == 1


@pytest.mark.parametrize("vision, model", [
    ({"prompt_sha256": "f" * 64}, {}), ({"max_tokens_per_call": 256}, {}), ({}, {"name": "m:1b"}),
    ({}, {"digest": "e" * 64}), ({}, {"temperature": 0.5}), ({}, {"seed": 7}), ({}, {"num_ctx": 8192}),
], ids=["prompt", "cap", "model-name", "model-digest", "temperature", "seed", "num-ctx"])
def test_the_key_changes_with_what_shapes_the_description(vision: dict, model: dict) -> None:
    assert description_key(replace(VISION, **vision), replace(MODEL, **model)) != description_key(VISION, MODEL)


@pytest.mark.parametrize("vision, model", [
    ({"reserve_tokens": 100}, {}), ({"min_ocr_chars": 1}, {}), ({"describe_words": ()}, {}),
    ({"max_calls_per_question": 3}, {}), ({}, {"endpoint": "http://127.0.0.1:9"}), ({}, {"think": True}),
    ({}, {"per_call_max_tokens": 2048}),
], ids=["reserve", "min-ocr", "words", "calls", "endpoint", "think-setting", "per-call-cap"])
def test_the_key_stays_with_what_does_not_shape_it(vision: dict, model: dict) -> None:
    # A description is always asked without thinking and with its own cap.
    assert description_key(replace(VISION, **vision), replace(MODEL, **model)) == description_key(VISION, MODEL)


def test_the_key_is_sha256_hexadecimal() -> None:
    key = description_key(VISION, MODEL)

    assert len(key) == 64 and set(key) <= set("0123456789abcdef")
