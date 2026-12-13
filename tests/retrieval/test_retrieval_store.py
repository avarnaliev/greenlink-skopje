"""The indexes of the sources: kept in the cache folder by the source's SHA256 and a fingerprint of everything that
shapes them, built once and reused; a temporary index when the cache cannot be used (package V1 plan,
15.11.2026)."""

import os
import sqlite3
from dataclasses import fields, replace
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import load_manifest
from genai_skopje.locators import Line
from genai_skopje.readers import Chunk, Piece
from genai_skopje.readers.xlsx import XLSX
from genai_skopje.readers import dispatch
from genai_skopje.retrieval import index as index_module
from genai_skopje.retrieval import read, store as store_module
from genai_skopje.retrieval.index import INDEX_VERSION, Index
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.tools.config import ToolSettings, load_tool_settings
from retrievalfixtures import DEFAULTS, data_folder

READERS = load_reader_settings()
TOOLS = load_tool_settings()
CSV = b"reference,species\nTPO453,Oak\nTPO454,Ash\n"


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return data_folder(tmp_path, {"SRC_a": ("trees.csv", CSV), "SRC_b": ("copy.csv", CSV),
                                  "SRC_c": ("trees.csv", b"reference\nX1\n"),
                                  "SRC_p": ("plan.tif", b"II*\x00" + bytes(8)),
                                  "SRC_j": ("broken.json", b'{"a": ')})


def opened(data: Path, cache: Path | None, readers=READERS, settings=DEFAULTS,
           tools=TOOLS) -> tuple[IndexStore, dict]:
    return IndexStore(data, readers, settings, cache, tools), load_manifest(data)


def files(cache: Path) -> list[Path]:
    return sorted(cache.rglob("*.sqlite"))


def test_an_index_is_built_once_and_reused(data: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    store, sources = opened(data, cache)
    first = store.get(sources["SRC_a"])

    assert isinstance(first, Index) and first.pieces == 3 and first.reader == "table"
    assert store.get(sources["SRC_a"]) is first and store.builds == 1
    path = cache / "retrieval" / sources["SRC_a"].sha256
    assert [p.name for p in files(cache)] == [f"index-v{INDEX_VERSION}-{first.fingerprint[:16]}.sqlite"]
    assert files(cache)[0].parent == path
    store.close()

    again, sources = opened(data, cache)
    assert again.get(sources["SRC_a"]).pieces == 3 and again.builds == 0
    again.close()


def test_a_reused_index_is_not_hashed_again_but_its_file_must_still_be_there(data: Path, tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        store.get(load_manifest(data)["SRC_a"])

    def no_hash(*args: object) -> None:
        raise AssertionError("hashed again")

    monkeypatch.setattr(dispatch, "verify_sha256", no_hash)
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        assert isinstance(store.get(load_manifest(data)["SRC_a"]), Index)

    (data / "sources" / "SRC_a__trees.csv").write_bytes(CSV + b"TPO455,Elm\n")
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        assert store.get(load_manifest(data)["SRC_a"]) == SourceProblem("SRC_a", "source")
    (data / "sources" / "SRC_a__trees.csv").unlink()
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        assert store.get(load_manifest(data)["SRC_a"]) == SourceProblem("SRC_a", "source")


def test_two_source_ids_with_the_same_sha256_share_one_index(data: Path, tmp_path: Path) -> None:
    with IndexStore(data, READERS, DEFAULTS, tmp_path / "cache", TOOLS) as store:
        sources = load_manifest(data)
        assert store.get(sources["SRC_a"]) is store.get(sources["SRC_b"])
        assert store.builds == 1


def test_the_same_file_name_with_other_content_gets_its_own_index(data: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        sources = load_manifest(data)
        assert store.get(sources["SRC_a"]).pieces == 3 and store.get(sources["SRC_c"]).pieces == 2
        assert store.builds == 2
    assert len(files(cache)) == 2


@pytest.mark.parametrize("readers, settings, new", [
    (replace(READERS, max_chunk_chars=500), DEFAULTS, True),
    (READERS, replace(DEFAULTS, value_max_chars=10), True),
    (READERS, replace(DEFAULTS, full_index_max_pieces=1), True),
    (replace(READERS, hash_block_bytes=4096), DEFAULTS, False),
    (READERS, replace(DEFAULTS, top_k=3), False),
], ids=["reader-limit", "value-limit", "large-limit", "hash-block", "top-k"])
def test_a_setting_that_shapes_the_index_makes_a_new_one(data: Path, tmp_path: Path, readers, settings,
                                                         new: bool) -> None:
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        first = store.get(load_manifest(data)["SRC_a"]).path

    with IndexStore(data, readers, settings, cache, TOOLS) as store:
        second = store.get(load_manifest(data)["SRC_a"]).path
        assert store.builds == int(new)
    # The new index replaces the older one of the same content (owner's decision of 15.11.2026).
    assert (first != second) is new and files(cache) == [second]


def damage(path: Path, how: str) -> None:
    if how == "garbage":
        path.write_bytes(b"not a database at all, just bytes" * 10)
        return
    with sqlite3.connect(path) as connection:
        if how == "no-meta":
            connection.execute("DROP TABLE meta")
        elif how == "incomplete":
            connection.execute("UPDATE meta SET value = '0' WHERE key = 'complete'")
        else:
            connection.execute("UPDATE meta SET value = '0' WHERE key = 'index_version'")
    connection.close()


@pytest.mark.parametrize("how", ["garbage", "no-meta", "incomplete", "other-version"])
def test_a_damaged_index_is_deleted_and_built_again(data: Path, tmp_path: Path, how: str) -> None:
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        store.get(load_manifest(data)["SRC_a"])
    damage(files(cache)[0], how)

    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        index = store.get(load_manifest(data)["SRC_a"])
        assert index.pieces == 3 and store.builds == 1
        assert index.path == files(cache)[0]


def test_a_locked_index_gives_a_temporary_one_that_still_answers(data: Path, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    replace_file = os.replace

    def locked(source: Path, target: Path) -> None:
        if Path(target).is_relative_to(cache):
            raise PermissionError("in use")
        replace_file(source, target)

    monkeypatch.setattr(index_module.os, "replace", locked)
    store = IndexStore(data, READERS, DEFAULTS, cache, TOOLS)
    index = store.get(load_manifest(data)["SRC_a"])

    # Piece 1 is the header.
    assert index.value_pieces("tpo453") == [("reference", 2)]
    assert not index.path.is_relative_to(cache) and files(cache) == []
    temporary = index.path.parent
    store.close()
    assert not temporary.exists()


def test_a_damaged_index_that_cannot_be_deleted_gives_a_temporary_one(data: Path, tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        store.get(load_manifest(data)["SRC_a"])
    damage(files(cache)[0], "garbage")
    unlink = Path.unlink

    def locked(self: Path, missing_ok: bool = False) -> None:
        if self.suffix == ".sqlite" and self.is_relative_to(cache):
            raise PermissionError("in use")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked)
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        index = store.get(load_manifest(data)["SRC_a"])
        assert index.pieces == 3 and not index.path.is_relative_to(cache)


def test_an_unwritable_cache_gives_a_temporary_index(data: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.write_text("a file, not a folder", encoding="utf-8")

    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        assert store.get(load_manifest(data)["SRC_a"]).pieces == 3


def test_without_a_cache_the_temporary_folder_goes_on_close(data: Path) -> None:
    store = IndexStore(data, READERS, DEFAULTS, None, TOOLS)
    index = store.get(load_manifest(data)["SRC_a"])
    folder = index.path.parent

    assert folder.is_dir()
    store.close()
    assert not folder.exists()
    store.close()


def test_a_store_that_built_nothing_closes(data: Path) -> None:
    IndexStore(data, READERS, DEFAULTS, None, TOOLS).close()


def test_a_sha256_that_is_not_64_hex_digits_is_never_a_path(data: Path, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    source = replace(load_manifest(data)["SRC_a"], sha256="../../outside")
    monkeypatch.setattr(read, "read_source", lambda data_dir, source, settings: iter(
        [Chunk(source.source_id, source.original_file, Piece(Line(1), "x"))]))

    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        index = store.get(source)
        assert index.pieces == 1 and not index.path.is_relative_to(cache)
    assert not cache.exists() and not (tmp_path / "outside").exists()


@pytest.mark.parametrize("source_id, kind", [("SRC_p", "damaged"), ("SRC_j", "damaged")])
def test_an_unreadable_source_is_a_problem_not_an_exception(data: Path, tmp_path: Path, source_id: str,
                                                            kind: str) -> None:
    with IndexStore(data, READERS, DEFAULTS, tmp_path / "cache", TOOLS) as store:
        assert store.get(load_manifest(data)[source_id]) == SourceProblem(source_id, kind)
    assert files(tmp_path / "cache") == []


def test_a_source_that_does_not_match_its_manifest_is_a_source_problem(data: Path, tmp_path: Path) -> None:
    sources = load_manifest(data)
    (data / "sources" / "SRC_a__trees.csv").write_bytes(CSV.replace(b"Oak", b"Elm"))

    with IndexStore(data, READERS, DEFAULTS, tmp_path / "cache", TOOLS) as store:
        assert store.get(sources["SRC_a"]) == SourceProblem("SRC_a", "source")


def test_a_problem_is_remembered_in_the_process(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    reader_of = store_module.reader_of
    monkeypatch.setattr(store_module, "reader_of", lambda d, s, r: calls.append(s.source_id) or reader_of(d, s, r))

    with IndexStore(data, READERS, DEFAULTS, tmp_path / "cache", TOOLS) as store:
        sources = load_manifest(data)
        assert store.get(sources["SRC_p"]) == store.get(sources["SRC_p"]) == SourceProblem("SRC_p", "damaged")
    assert calls == ["SRC_p"]


def test_an_error_reading_the_source_falls_back_once_then_is_a_source_problem(
        data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(data_dir, source, settings):
        raise OSError("the disk went away")
        yield

    monkeypatch.setattr(read, "read_source", failing)
    with IndexStore(data, READERS, DEFAULTS, tmp_path / "cache", TOOLS) as store:
        assert store.get(load_manifest(data)["SRC_a"]) == SourceProblem("SRC_a", "source")


def test_a_crash_of_a_reader_is_not_swallowed(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(data_dir, source, settings):
        raise RuntimeError("a bug")
        yield

    monkeypatch.setattr(read, "read_source", failing)
    with (IndexStore(data, READERS, DEFAULTS, tmp_path / "cache", TOOLS) as store,
          pytest.raises(RuntimeError, match="a bug")):
        store.get(load_manifest(data)["SRC_a"])
    assert files(tmp_path / "cache") == []


# read.py: the readers' own cache of pieces is passed on only to a read_source that takes it.

def test_a_read_source_that_takes_a_cache_dir_gets_it(data: Path, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def with_cache(data_dir, source, settings, cache_dir=None):
        seen.append(cache_dir)
        return iter([Chunk(source.source_id, source.original_file, Piece(Line(1), "x"))])

    monkeypatch.setattr(read, "read_source", with_cache)
    source = load_manifest(data)["SRC_a"]

    assert list(read.source_pieces(data, source, READERS, tmp_path / "c")) == [Piece(Line(1), "x")]
    assert seen == [tmp_path / "c"]


def test_the_read_source_of_this_package_is_called_without_a_cache_dir(data: Path, tmp_path: Path) -> None:
    pieces = list(read.source_pieces(data, load_manifest(data)["SRC_a"], READERS, tmp_path / "c"))

    assert [piece.text for piece in pieces] == ["reference; species", "reference: TPO453\nspecies: Oak",
                                                "reference: TPO454\nspecies: Ash"]


def test_the_reader_is_chosen_from_the_head_of_the_file(data: Path) -> None:
    assert read.reader_of(data, load_manifest(data)["SRC_a"], READERS).name == "table"


def test_the_store_counts_the_time_of_each_build(data: Path, tmp_path: Path) -> None:
    with IndexStore(data, READERS, DEFAULTS, tmp_path / "cache", TOOLS) as store:
        store.get(load_manifest(data)["SRC_a"])
        store.get(load_manifest(data)["SRC_b"])
        assert len(store.build_seconds) == 1 and store.build_seconds[0] >= 0


# Review round 1 and the owner's decision of 15.11.2026.

def test_the_code_fingerprint_covers_read_py_and_reader_subpackages(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    names = {path.relative_to(store_module._PACKAGE).as_posix() for path in store_module.code_files()}
    assert {"retrieval/read.py", "retrieval/index.py", "retrieval/query.py", "locators.py", "sheets.py",
            "packing/workbook.py", "packing/shapes.py", "tools/catalogue.py", "tools/contract.py",
            "readers/dispatch.py"} <= names

    tree = tmp_path / "package"
    (tree / "readers" / "later").mkdir(parents=True)
    (tree / "readers" / "later" / "workbook.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(store_module, "_PACKAGE", tree)
    assert [p.relative_to(tree).as_posix() for p in store_module.code_files()] == ["readers/later/workbook.py"]


def test_a_new_build_deletes_the_older_indexes_of_the_same_content_only(data: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        store.get(load_manifest(data)["SRC_a"])
        store.get(load_manifest(data)["SRC_c"])
    folder = cache / "retrieval" / load_manifest(data)["SRC_a"].sha256
    # The index of the other content is in its own folder.
    other = [p for p in files(cache) if p.parent != folder]
    older = folder / "index-v1-0123456789abcdef.sqlite"
    older.write_bytes(b"an index of version 1")
    kept = [folder / "notes.txt", folder / "index-v1.sqlite.bak",
            cache / "retrieval" / "index-v1-0000000000000000.sqlite", cache / "index-v1-0000000000000000.sqlite"]
    for path in kept:
        path.write_bytes(b"x")

    with IndexStore(data, replace(READERS, max_chunk_chars=500), DEFAULTS, cache, TOOLS) as store:
        index = store.get(load_manifest(data)["SRC_a"])
        assert store.builds == 1

    assert [p.name for p in folder.glob("index-v*-*.sqlite")] == [index.path.name]
    assert all(path.exists() for path in kept + other) and len(other) == 1


def test_an_older_index_that_is_in_use_is_left_alone(data: Path, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        store.get(load_manifest(data)["SRC_a"])
    folder = files(cache)[0].parent
    locked, older = folder / "index-v1-1111111111111111.sqlite", folder / "index-v1-2222222222222222.sqlite"
    locked.write_bytes(b"x")
    older.write_bytes(b"x")
    unlink = Path.unlink

    def in_use(self: Path, missing_ok: bool = False) -> None:
        if self == locked:
            raise PermissionError("in use")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", in_use)
    with IndexStore(data, replace(READERS, max_chunk_chars=500), DEFAULTS, cache, TOOLS) as store:
        assert store.get(load_manifest(data)["SRC_a"]).pieces == 3

    assert locked.exists() and not older.exists()


def test_a_temporary_index_deletes_nothing_in_the_cache(data: Path, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, DEFAULTS, cache, TOOLS) as store:
        store.get(load_manifest(data)["SRC_a"])
    before = files(cache)
    replace_file = os.replace

    def locked(source: Path, target: Path) -> None:
        if Path(target).is_relative_to(cache):
            raise PermissionError("in use")
        replace_file(source, target)

    monkeypatch.setattr(index_module.os, "replace", locked)
    with IndexStore(data, replace(READERS, max_chunk_chars=500), DEFAULTS, cache, TOOLS) as store:
        assert not store.get(load_manifest(data)["SRC_a"]).path.is_relative_to(cache)

    assert files(cache) == before


def test_a_json_source_with_a_lone_surrogate_is_indexed(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_s": ("odd.json", b'[{"ref": "P1", "note": "bad \\ud800 text"}]')})

    with IndexStore(data, READERS, DEFAULTS, None, TOOLS) as store:
        index = store.get(load_manifest(data)["SRC_s"])
        assert isinstance(index, Index) and "bad � text" in index.piece(1).text


@pytest.mark.parametrize("content, array", [
    (b'[{"a": 1}, {"a": 2}]', ()),
    (b'[[{"a": 1}], 3]', ("0",)),
    (b'{"x": [1, 2], "y": {"z": [{"a": 1}]}}', ("y", "z")),
    (b'{"x": [{"a": 1}], "y": [{"a": 2}]}', None),
    (b'{"x": [{"a": [{"b": 1}]}]}', ("x",)),
    (b'{"x": 1}', None),
], ids=["top", "nested-list", "deep", "two", "inner-belongs-to-record", "none"])
def test_the_one_array_of_records_of_a_json_source(tmp_path: Path, content: bytes, array) -> None:
    data = data_folder(tmp_path, {"SRC_r": ("r.json", content)})

    assert read.record_array(data, load_manifest(data)["SRC_r"], READERS) == array


def test_a_json_source_that_cannot_be_read_has_no_array_of_records(data: Path) -> None:
    with IndexStore(data, READERS, DEFAULTS, None, TOOLS) as store:
        assert store.record_array(load_manifest(data)["SRC_j"]) is None
        assert store.record_array(load_manifest(data)["SRC_j"]) is None


def test_an_index_open_in_the_same_store_is_not_deleted_by_a_sibling(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    # The same bytes read as a table and as markdown: one SHA256 folder, two fingerprints (review round 2).
    data = data_folder(tmp_path, {"SRC_t": ("t.csv", CSV), "SRC_m": ("t.md", CSV)})
    tried: list[Path] = []
    unlink = Path.unlink

    def watched(self: Path, missing_ok: bool = False) -> None:
        tried.append(self)
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", watched)
    with IndexStore(data, READERS, DEFAULTS, tmp_path / "cache", TOOLS) as store:
        table = store.get(load_manifest(data)["SRC_t"])
        text = store.get(load_manifest(data)["SRC_m"])
        assert (table.reader, text.reader, table.path.parent) == ("table", "markdown", text.path.parent)
        assert table.path not in tried and table.path.exists()
        assert table.value_pieces("tpo453") == [("reference", 2)]


def test_tool_settings_are_mandatory_and_cover_catalogue_settings_subset(data: Path, tmp_path: Path) -> None:
    assert not hasattr(store_module, "_DEFAULT_TOOLS")
    with pytest.raises(TypeError):
        IndexStore(data, READERS, DEFAULTS, tmp_path / "cache")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        store_module.fingerprint(XLSX, READERS, DEFAULTS)  # type: ignore[call-arg]
    non_cached = {"plan_max_steps", "plan_max_id_chars", "plan_max_text_chars", "plan_max_decimals",
                  "plan_max_answer_steps", "error_max_closest", "scalar_max_values", "table_max_values",
                  "table_max_keys", "error_wanted_chars", "geometry_max_items", "geometry_max_vertices",
                  "chars_per_token", "token_margin", "catalogue_max_tokens", "catalogue_min_note_words"}
    assert set(store_module._CATALOGUE_SETTINGS) == {f.name for f in fields(ToolSettings)} - non_cached


@pytest.mark.parametrize("name", store_module._CATALOGUE_SETTINGS)
def test_each_catalogue_setting_changes_index_fingerprint(name: str) -> None:
    base = store_module.fingerprint(XLSX, READERS, DEFAULTS, TOOLS)
    current = getattr(TOOLS, name)
    changed_val = round(current - 0.1, 2) if isinstance(current, float) else current + 1
    changed = store_module.fingerprint(XLSX, READERS, DEFAULTS, replace(TOOLS, **{name: changed_val}))
    assert changed != base


def test_the_ocr_models_folder_is_not_in_the_index_fingerprint_but_their_pin_is() -> None:
    # Round 013, 23.11.2026: the pin names the models, the folder only where they lie.
    base = store_module.fingerprint(XLSX, READERS, DEFAULTS, TOOLS)

    assert store_module.fingerprint(XLSX, replace(READERS, ocr_models_dir="elsewhere"), DEFAULTS, TOOLS) == base
    assert store_module.fingerprint(XLSX, replace(READERS, ocr_models_sha256="ab" * 32), DEFAULTS, TOOLS) != base
