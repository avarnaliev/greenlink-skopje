"""The text of an image on its way to the SQL agent's document passages, after the merge of rounds 012 and 013 with
round 010b (23.11.2026): its OCR text and its admitted vision description, for a PNG (read by IMAGE_OCR alone) and
for a JPEG (read by the metadata reader of round 012, with the OCR pieces after its pieces). The SQL turn sees what
search_document_passages finds, so that is what these tests ask. Fake ONNX sessions; no real model.
"""

from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import Description
from genai_skopje.packing import SourceAlias, load_packing_settings
from genai_skopje.readers import ocrengine
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.sql.documents import DocumentSearchResult, format_document_passages, search_document_passages
from genai_skopje.sql.store import SqlStore
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.vision.view import View, admitted
from readers.ocrfixtures import fake_onnxruntime, model_files, page, pin_of, roles

# Dark marks the fake recognizer reads by their shade: the PNG reads "Парцела 350 Центар", the JPEG "Парцела 351
# Карпош", so the search never takes one passage for a repeat of the other.
PNG_RECTS = ((20, 20, 120, 40, 10), (300, 20, 380, 40, 40), (20, 120, 140, 140, 70))
JPEG_RECTS = ((20, 20, 120, 40, 10), (300, 20, 380, 40, 55), (20, 120, 140, 140, 100))
TEXTS = {10: "Парцела", 40: "350", 55: "351", 70: "Центар", 100: "Карпош"}
DESCRIPTION = "A cadastral sketch with a red boundary stamp."
QUESTION = "Which parcel does the cadastral sketch show in Центар or in Карпош?"


def encoded(kind: str, rects: tuple[tuple[int, int, int, int, int], ...]) -> bytes:
    out = io.BytesIO()
    options = {"quality": 100, "subsampling": 0} if kind == "JPEG" else {}
    Image.fromarray(page(400, 200, *rects)).save(out, kind, **options)
    return out.getvalue()


def source(data_dir: Path, name: str, raw: bytes, source_id: str) -> Source:
    path = data_dir / "sources" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return Source(source_id, f"sources/{name}", "test", name, "pub", "CC0", len(raw),
                  hashlib.sha256(raw).hexdigest())


@pytest.fixture(autouse=True)
def no_engines() -> Iterator[None]:
    ocrengine.clear_engines()
    yield
    ocrengine.clear_engines()


def passages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[DocumentSearchResult, str, dict]:
    """(the document passages, their text in the SQL turn, the SQL descriptors) of a PNG and a JPEG of the same page,
    each with an admitted description, as the SQL agent searches them."""
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime(roles(TEXTS)))
    folder = model_files(tmp_path / "ocr")
    readers = replace(load_reader_settings(), ocr_models_dir=str(folder), ocr_models_sha256=pin_of(folder))
    tools, retrieval, packing = load_tool_settings(), load_retrieval_settings(), load_packing_settings()
    data_dir = tmp_path / "data"
    png = source(data_dir, "plan.png", encoded("PNG", PNG_RECTS), "SRC_p")
    jpeg = source(data_dir, "plan.jpg", encoded("JPEG", JPEG_RECTS), "SRC_j")
    sources = {"SRC_p": png, "SRC_j": jpeg}
    aliases = (SourceAlias("S1", "SRC_p", "plan.png", "image", None, ()),
               SourceAlias("S2", "SRC_j", "plan.jpg", "jpeg", None, ()))
    view = View({png.sha256: ((Description(None), DESCRIPTION),), jpeg.sha256: ((Description(None), DESCRIPTION),)},
                readers.max_chunk_chars)
    with IndexStore(data_dir, readers, retrieval, tmp_path / "index", tools) as index_store, \
            SqlStore(data_dir, readers, tools, None) as sql_store, admitted(view):
        materialized = {source_id: sql_store.materialize(found) for source_id, found in sources.items()}
        found = search_document_passages(QUESTION, aliases, materialized, sources, index_store, packing,
                                         guide_ids=set())
    return found, format_document_passages(found.passages, packing, max_tokens=1200), materialized


def texts_of(found: DocumentSearchResult, source_id: str) -> list[tuple[Description | None, str]]:
    """(the description locator or None, the text on one line) of each passage of one source."""
    return [(p.locator if isinstance(p.locator, Description) else None, " ".join(p.text.split()))
            for p in found.passages if p.source_id == source_id]


def test_the_ocr_text_and_the_description_of_a_png_and_a_jpeg_are_document_passages(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A JPEG is a table and a document (the owner's decision of 23.11.2026): its metadata table for SQL, and its OCR
    # text and description as document passages, as for a PNG.
    found, shown, materialized = passages(tmp_path, monkeypatch)

    # The PNG has no table: it is a document source, and its OCR text and description are passages.
    assert (materialized["SRC_p"].tables, materialized["SRC_p"].has_documents) == ((), False)
    png = texts_of(found, "SRC_p")
    assert any(locator is None and "Парцела 350 Центар" in text for locator, text in png)
    assert any(locator == Description(None) and DESCRIPTION in text for locator, text in png)
    # The JPEG keeps its metadata table and is a document too.
    assert [table.name for table in materialized["SRC_j"].tables] == ["image_metadata"]
    assert materialized["SRC_j"].has_documents is True
    jpeg = texts_of(found, "SRC_j")
    assert any(locator is None and "Парцела 351 Карпош" in text for locator, text in jpeg)
    assert any(locator == Description(None) and DESCRIPTION in text for locator, text in jpeg)
    # The SQL turn shows each description with its file and locator.
    assert "plan.png, description" in shown and "plan.jpg, description" in shown
    assert found.problems == ()


def test_a_zip_of_a_table_and_a_photo_stays_a_pure_table(tmp_path: Path) -> None:
    # Images inside an archive get neither OCR nor a description (decision O5 of 23.11.2026): a JPEG member is a
    # table only, so the archive gives no document passage and no companion text.
    readers, tools = load_reader_settings(), load_tool_settings()
    retrieval, packing = load_retrieval_settings(), load_packing_settings()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as members:
        members.writestr("trees.csv", "id,species,height_m\n1,Tilia,12\n")
        members.writestr("photo.jpg", encoded("JPEG", PNG_RECTS))
    data_dir = tmp_path / "data"
    pack = source(data_dir, "pack.zip", archive.getvalue(), "SRC_z")
    aliases = (SourceAlias("S1", "SRC_z", "pack.zip", "zip", None, ()),)
    with IndexStore(data_dir, readers, retrieval, tmp_path / "index", tools) as index_store, \
            SqlStore(data_dir, readers, tools, None) as sql_store:
        materialized = {"SRC_z": sql_store.materialize(pack)}
        found = search_document_passages("Which species is 12 m tall?", aliases, materialized, {"SRC_z": pack},
                                         index_store, packing, guide_ids=set())

    assert materialized["SRC_z"].tables and materialized["SRC_z"].has_documents is False
    assert (found.passages, found.problems, found.companion_texts) == ((), (), {})
