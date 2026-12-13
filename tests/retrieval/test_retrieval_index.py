"""The full index of one source: its pieces, the words of their text, their field values and their ID tokens, in
one SQLite file written under a temporary name and moved into place when complete (package V1 plan, 15.11.2026)."""

import sqlite3
import zlib
from collections.abc import Iterator
from pathlib import Path

import pytest

from genai_skopje.locators import Feature, Key, Line, Lines, Pointer, Row, Section
from genai_skopje.readers import Piece
from genai_skopje.retrieval.index import INDEX_VERSION, ColumnStats, IndexDamaged, build_index, open_index
from genai_skopje.retrieval.query import fts_match
from genai_skopje.tools.catalogue import WorkbookCatalogue, encode_workbook_catalogue
from genai_skopje.tools.contract import SheetCatalogue
from retrievalfixtures import DEFAULTS, settings

PIECES = [
    Piece(Row(1), "reference: TPO453\nspecies: Oak", (("reference", "TPO453"), ("species", "Oak"))),
    Piece(Feature(2), "id: 7\narea: 12.5", (("id", 7), ("area", 12.5), ("protected", True), ("note", None))),
    Piece(Lines(3, 5), "The status of 1/T6 is approved.\nSee Шума."),
    Piece(Section("Intro", 1, 2), "Ordinary words only."),
    Piece(Pointer(("a", "b/c")), "a/b~1c: x"),
]


def built(tmp_path: Path, pieces: list[Piece], **changes: object):
    path = tmp_path / "index.sqlite"
    build_index(iter(pieces), path, settings(**changes) if changes else DEFAULTS, fingerprint="fp", reader="table")
    return open_index(path, "fp")


def test_pieces_come_back_with_their_locator_text_and_typed_fields(tmp_path: Path) -> None:
    index = built(tmp_path, PIECES)

    assert [index.piece(n) for n in range(1, len(PIECES) + 1)] == PIECES
    assert (index.pieces, index.skipped, index.full, index.reader, index.fingerprint) == (5, 0, True, "table", "fp")
    index.close()


def test_a_word_is_found_by_bm25(tmp_path: Path) -> None:
    index = built(tmp_path, PIECES)

    assert index.bm25(fts_match(["ordinary"]), 10) == [4]
    assert index.bm25(fts_match(["шума"]), 10) == [3]
    assert index.bm25(None, 10) == []
    index.close()


def test_values_are_looked_up_case_blind_with_their_field(tmp_path: Path) -> None:
    index = built(tmp_path, PIECES)

    assert index.value_pieces("tpo453") == [("reference", 1)]
    assert index.value_pieces("oak") == [("species", 1)]
    assert index.value_pieces("7") == [("id", 2)]
    assert index.value_pieces("true") == [("protected", 2)]
    assert index.value_pieces("null") == [] and index.value_pieces("") == []
    assert index.value_count("tpo453") == 1 and index.value_count("absent") == 0
    index.close()


def test_id_tokens_of_a_text_piece_are_found(tmp_path: Path) -> None:
    index = built(tmp_path, PIECES)

    assert index.id_pieces("1/t6") == [3]
    assert index.id_pieces("tpo453") == [1]
    assert index.id_pieces("absent9") == []
    assert index.phrase("1/t6") == [3]
    index.close()


def test_an_empty_source_makes_a_valid_empty_index(tmp_path: Path) -> None:
    index = built(tmp_path, [])

    assert (index.pieces, index.full) == (0, True)
    assert index.bm25(fts_match(["word"]), 10) == [] and index.value_pieces("x") == [] and index.id_pieces("1") == []
    assert index.columns() == ()
    index.close()


@pytest.mark.parametrize("extra, found", [(0, True), (1, False)])
def test_a_value_up_to_value_max_chars_is_looked_up(tmp_path: Path, extra: int, found: bool) -> None:
    value = "v" * (10 + extra)

    index = built(tmp_path, [Piece(Row(1), "x", (("long", value),))], value_max_chars=10)

    assert index.value_pieces(value) == ([("long", 1)] if found else [])
    index.close()


def test_a_piece_whose_locator_cannot_be_written_is_skipped_and_counted(tmp_path: Path) -> None:
    pieces = [Piece(Key("/x", "1"), "skipped"), Piece(Line(1), "kept"), Piece(Key("a", "b|c"), "skipped too")]

    index = built(tmp_path, pieces)

    assert (index.pieces, index.skipped) == (1, 2)
    assert index.piece(1) == Piece(Line(1), "kept")
    index.close()


def test_the_meta_is_written_last_and_says_complete(tmp_path: Path) -> None:
    index = built(tmp_path, PIECES)
    index.close()

    with sqlite3.connect(tmp_path / "index.sqlite") as connection:
        meta = dict(connection.execute("SELECT key, value FROM meta"))
    assert meta == {"index_version": str(INDEX_VERSION), "fingerprint": "fp", "reader": "table", "full": "1",
                    "pieces": "5", "skipped": "0", "text_chars": str(sum(len(p.text) for p in PIECES)),
                    "complete": "1"}


def test_an_error_while_building_leaves_no_file(tmp_path: Path) -> None:
    def failing() -> Iterator[Piece]:
        yield PIECES[0]
        raise RuntimeError("the reader broke")

    with pytest.raises(RuntimeError, match="the reader broke"):
        build_index(failing(), tmp_path / "index.sqlite", DEFAULTS)

    assert list(tmp_path.iterdir()) == []


def test_an_existing_index_is_replaced_whole(tmp_path: Path) -> None:
    built(tmp_path, PIECES).close()

    index = built(tmp_path, PIECES[:1])

    assert index.pieces == 1
    index.close()


# The source map and the large mode (step 4 of the package V1 plan, 15.11.2026).

def rows(columns: dict[str, list[object]]) -> list[Piece]:
    count = len(next(iter(columns.values())))
    return [Piece(Row(n + 1), " ".join(f"{name} {values[n]}" for name, values in columns.items()),
                  tuple((name, values[n]) for name, values in columns.items())) for n in range(count)]


def stats(tmp_path: Path, columns: dict[str, list[object]], **changes: object) -> dict:
    index = built(tmp_path, rows(columns), **changes)
    found = {item.name: item for item in index.columns()}
    index.close()
    return found


@pytest.mark.parametrize("count, full", [(3, True), (4, False)])
def test_a_source_over_full_index_max_pieces_is_large(tmp_path: Path, count: int, full: bool) -> None:
    index = built(tmp_path, rows({"n": list(range(count))}), full_index_max_pieces=3)

    assert (index.full, index.pieces) == (full, count)
    index.close()


@pytest.mark.parametrize("distinct, key_like", [(95, True), (94, False)])
def test_a_column_is_key_like_from_key_min_distinct_share(tmp_path: Path, distinct: int, key_like: bool) -> None:
    values = [f"K{n}" for n in range(distinct)] + ["K0"] * (100 - distinct)

    column = stats(tmp_path, {"reference": values})["reference"]

    assert (column.non_empty, column.distinct, column.key_like) == (100, distinct, key_like)


def test_empty_values_are_not_counted(tmp_path: Path) -> None:
    column = stats(tmp_path, {"reference": ["A1", "", "A2", None, "  ", "A3"]})["reference"]

    assert (column.non_empty, column.distinct, column.key_like) == (3, 3, True)


def test_distinct_decimals_are_measurements_not_keys(tmp_path: Path) -> None:
    found = stats(tmp_path, {"area": [n + 0.5 for n in range(10)], "id": list(range(10)),
                             "half": [n + 0.5 if n % 2 else n for n in range(10)],
                             "comma": [f"{n},25" for n in range(10)]})

    assert (found["area"].key_like, found["id"].key_like, found["half"].key_like, found["comma"].key_like) == (
        False, True, True, False)


@pytest.mark.parametrize("distinct, categorical", [(50, True), (51, False)])
def test_a_column_is_categorical_up_to_categorical_max_distinct(tmp_path: Path, distinct: int,
                                                                categorical: bool) -> None:
    column = stats(tmp_path, {"zone": [f"Z{n % distinct}" for n in range(200)]})["zone"]

    assert (column.distinct, column.categorical, column.key_like) == (distinct, categorical, False)


def test_an_all_empty_column_is_in_the_map(tmp_path: Path) -> None:
    found = stats(tmp_path, {"name": ["a", "b"], "empty": ["", None]})

    assert found["empty"] == ColumnStats("empty", 0, 0, False, False)
    assert list(found) == ["name", "empty"]


def test_a_long_value_counts_as_non_empty_but_not_as_distinct(tmp_path: Path) -> None:
    column = stats(tmp_path, {"text": ["x" * 20, "y" * 20, "z"]}, value_max_chars=10)["text"]

    assert (column.non_empty, column.distinct) == (3, 1)


def test_a_large_source_keeps_only_key_like_and_categorical_values(tmp_path: Path) -> None:
    columns = {"reference": [f"TPO{n}" for n in range(200)], "zone": [f"Z{n % 3}" for n in range(200)],
               "remark": [f"word{n % 120} common" for n in range(200)]}
    index = built(tmp_path, rows(columns), full_index_max_pieces=100)

    assert not index.full
    assert index.value_pieces("tpo42") == [("reference", 43)]
    assert len(index.value_pieces("z1")) == 67
    assert index.value_pieces("word5 common") == []
    assert index.bm25(fts_match(["common"]), 10) == [] and index.phrase("tpo42") == []
    assert index.id_pieces("tpo42") == []
    assert {c.name: c.key_like for c in index.columns()} == {"reference": True, "zone": False, "remark": False}
    index.close()


# Review round 1 and the owner's decision of 15.11.2026: lone surrogates, a smaller large index.

def test_the_index_version_is_raised_so_older_indexes_are_built_again() -> None:
    # Version 3: stores the workbook catalogue and notes (#683, 19.11.2026).
    assert INDEX_VERSION == 3


def test_a_catalogue_blob_round_trips_and_corrupt_catalogue_is_damaged(tmp_path: Path) -> None:
    wb = WorkbookCatalogue((SheetCatalogue("S", "", 1, ()),))
    path = tmp_path / "cat.sqlite"
    build_index(iter(PIECES), path, DEFAULTS, fingerprint="fp", reader="xlsx",
                catalogue=encode_workbook_catalogue(wb))
    index = open_index(path, "fp")
    assert index.catalogue() == wb
    index.close()

    no_cat = tmp_path / "plain.sqlite"
    build_index(iter(PIECES), no_cat, DEFAULTS, fingerprint="fp", reader="table")
    plain = open_index(no_cat, "fp")
    assert plain.catalogue() is None
    plain.close()

    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE catalogue SET data = ?", (zlib.compress(b"{}"),))
    conn.close()
    with pytest.raises(IndexDamaged):
        open_index(path, "fp")


def test_a_lone_surrogate_is_replaced_and_a_locator_with_one_is_skipped(tmp_path: Path) -> None:
    pieces = [Piece(Row(1), "a\ud800b TPO1", (("name\udc00", "x\ud800"),)), Piece(Pointer(("k\ud800",)), "lost")]

    index = built(tmp_path, pieces)

    assert (index.pieces, index.skipped) == (1, 1)
    assert index.piece(1).text == "a�b TPO1"
    assert index.value_pieces("x�") == [("name�", 1)]
    index.close()


def large_rows() -> list[Piece]:
    return rows({"reference": [f"TPO{n}" for n in range(400)],
                 "remark": [f"word{n % 150} common text of some length {'x' * 40}" for n in range(400)]})


def test_a_large_index_keeps_compressed_text_without_fields(tmp_path: Path) -> None:
    pieces = large_rows()
    index = built(tmp_path, pieces, full_index_max_pieces=100)

    assert [index.piece(n).text for n in (1, 101, 400)] == [pieces[n - 1].text for n in (1, 101, 400)]
    assert index.piece(101).fields == () and index.piece(101).locator == Row(101)
    assert [text for _, text in index.texts()] == [piece.text for piece in pieces]
    assert index.text_chars() == sum(len(piece.text) for piece in pieces)
    assert index.field_value(101, "reference") == "TPO100"
    index.close()
    connection = sqlite3.connect(tmp_path / "index.sqlite")
    assert connection.execute("SELECT typeof(text), fields_json FROM pieces WHERE id IN (1, 101)").fetchall() == [
        ("blob", ""), ("blob", "")]
    connection.close()


def test_a_large_index_has_no_free_pages_left(tmp_path: Path) -> None:
    built(tmp_path, large_rows(), full_index_max_pieces=100).close()

    connection = sqlite3.connect(tmp_path / "index.sqlite")
    assert connection.execute("PRAGMA freelist_count").fetchone()[0] == 0
    connection.close()


def test_a_full_index_gives_the_raw_value_of_a_field(tmp_path: Path) -> None:
    index = built(tmp_path, [Piece(Row(1), "x", (("reference", " TPO1 "), ("n", 7)))])

    assert (index.field_value(1, "reference"), index.field_value(1, "n"), index.field_value(1, "x")) == (
        " TPO1 ", "7", None)
    index.close()
