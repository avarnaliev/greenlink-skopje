"""The text of a feed decodes as it was written (30.11.2026): UTF-8 with and without a byte order mark and the
single-byte encodings, as a zip member and as a loose file; the names keep their letters, never the replacement
character. Invented names."""

import codecs
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question
from genai_skopje.gtfs.load import find_feed
from gtfs.minifeed import TEXTS, loose_manifest, write_source, zip_bytes, zip_manifest  # noqa: F401

READERS = load_reader_settings()
RETRIEVAL = load_run_settings(None).retrieval
NAMES = "Weißstraße Köln, Café Östra"
STOPS = ("stop_id,stop_name,stop_lat,stop_lon\nS1,Weißstraße Köln,41.0,21.0\nS2,Café Östra,41.1,21.1\n")


def feed_with(tmp_path: Path, stops: bytes, as_zip: bool):
    if as_zip:
        import io
        import zipfile
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as package:
            for stem, text in TEXTS.items():
                package.writestr(f"{stem}.txt", stops if stem == "stops" else text)
        manifest = {"SZ": write_source(tmp_path, "SZ", "enc.zip", buffer.getvalue())}
    else:
        manifest = loose_manifest(tmp_path)
        manifest["SL6"] = write_source(tmp_path, "SL6", "stops.txt", stops)
        # The loose group has one file of each stem: drop the plain stops of the mini feed.
        manifest = {key: value for key, value in manifest.items() if key == "SL6" or value.original_file != "stops.txt"}
    question = Question("q1", "c1", "transit", "x", "", tuple(manifest))
    loaded = find_feed(question, manifest, tmp_path, READERS, RETRIEVAL, [], max_file_bytes=10**7, max_rows=1000)
    return [row["stop_name"] for row in loaded.feed.rows("stops")]


@pytest.mark.parametrize("as_zip", [True, False])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "latin-1"])
def test_the_names_keep_their_letters_in_every_encoding(tmp_path: Path, encoding: str, as_zip: bool) -> None:
    names = feed_with(tmp_path, STOPS.encode(encoding), as_zip)

    assert names == ["Weißstraße Köln", "Café Östra"]
    assert not any("�" in name for name in names) and not any(name.startswith("﻿") for name in names)


def test_a_column_name_with_a_byte_order_mark_is_still_found(tmp_path: Path) -> None:
    raw = codecs.BOM_UTF8 + STOPS.encode("utf-8")
    assert feed_with(tmp_path, raw, True)[0] == "Weißstraße Köln"
