import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from devfixtures import make_data
from devset import SpecError, run_recipe
from genai_skopje.dataset import DataError, load_manifest


def gpkg_bytes(tmp: Path, references: list[str | int | None], kind: str = "text",
               features: tuple[str, ...] = ("trees",)) -> bytes:
    """A small GeoPackage: the table trees, and gpkg_contents naming `features` as its feature tables."""
    path = tmp / f"built-{kind}-{len(features)}.gpkg"
    with closing(sqlite3.connect(path)) as db:
        db.execute(f"create table trees (fid integer primary key, reference {kind})")
        db.executemany("insert into trees (reference) values (?)", [(r,) for r in references])
        db.execute("create table gpkg_contents (table_name text primary key, data_type text)")
        db.executemany("insert into gpkg_contents values (?, 'features')", [(t,) for t in features])
        db.execute("insert into gpkg_contents values ('metadata', 'attributes')")
        db.commit()
    return path.read_bytes()


def geojson_bytes(references: list[str]) -> bytes:
    features = [{"type": "Feature", "geometry": None, "properties": {"reference": r}} for r in references]
    return json.dumps({"type": "FeatureCollection", "features": features}).encode()


SOURCES = ("SRC_c1", "SRC_c2", "SRC_g", "SRC_p", "SRC_n", "SRC_i", "SRC_e")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return make_data(tmp_path, {"SRC_c1": ("equal.csv", b"reference,name\nA,x\nB,y\n"),
                                "SRC_c2": ("messy.csv", b"reference,name\nA,x\nB,y\nB,z\n,w\n"),
                                "SRC_g": ("zones.geojson", geojson_bytes(["B", "A"])),
                                "SRC_p": ("trees.gpkg", gpkg_bytes(tmp_path, ["A", "C", None])),
                                "SRC_n": ("numbers.csv", b"reference\n1\n2\n"),
                                "SRC_i": ("ints.gpkg", gpkg_bytes(tmp_path, [1, 2], "integer")),
                                "SRC_e": ("empty.csv", b"reference,name\n,x\n,y\n")})


def compare(data: Path, a: str, b: str, key_a: str = "reference", key_b: str = "reference"):
    params = {"a": {"source": a, "key": key_a}, "b": {"source": b, "key": key_b}}
    return run_recipe("set", params, data, load_manifest(data), SOURCES, None)


def test_equal_sets(data: Path) -> None:
    outcome = compare(data, "SRC_c1", "SRC_g")

    assert outcome.values == {"count_a": 2, "count_b": 2, "nulls_a": 0, "nulls_b": 0,
                              "only_a": "none", "only_b": "none", "n_only_a": 0, "n_only_b": 0,
                              "duplicates_a": "none", "duplicates_b": "none", "n_duplicates_a": 0, "n_duplicates_b": 0}
    assert outcome.kind == "set"
    assert outcome.evidence == ("equal.csv, reference column", "zones.geojson, properties.reference column")


def test_a_difference_is_reported_both_ways(data: Path) -> None:
    outcome = compare(data, "SRC_c1", "SRC_p", key_b="trees.reference")

    assert (outcome.values["only_a"], outcome.values["only_b"]) == ("B", "C")
    assert (outcome.values["n_only_a"], outcome.values["n_only_b"]) == (1, 1)
    assert outcome.evidence == ("equal.csv, reference column", "trees.gpkg, trees.reference column")


def test_a_duplicate_is_reported(data: Path) -> None:
    outcome = compare(data, "SRC_c2", "SRC_c1")

    assert (outcome.values["duplicates_a"], outcome.values["n_duplicates_a"]) == ("B", 1)
    assert outcome.values["duplicates_b"] == "none"
    assert outcome.values["count_a"] == 4


def test_null_keys_are_counted_and_left_out_of_the_sets(data: Path) -> None:
    outcome = compare(data, "SRC_c2", "SRC_p", key_b="trees.reference")

    assert (outcome.values["nulls_a"], outcome.values["nulls_b"]) == (1, 1)
    assert (outcome.values["only_a"], outcome.values["only_b"]) == ("B", "C")


def test_keys_of_different_types_are_an_error(data: Path) -> None:
    # Review, 15.11.2026: CSV text "1" and a GeoPackage integer 1 never match and would differ silently.
    with pytest.raises(DataError, match="the keys are str in numbers.csv but int in ints.gpkg"):
        compare(data, "SRC_n", "SRC_i", key_b="trees.reference")


@pytest.mark.parametrize("source, key, message", [
    ("SRC_c1", "ref", "equal.csv has no column ref"),
    ("SRC_g", "ref", "zones.geojson has no column properties.ref"),
    ("SRC_p", "trees.ref", "trees.gpkg has no column trees.ref"),
    ("SRC_p", "plots.reference", "trees.gpkg has no column plots.reference"),
    ("SRC_p", "reference", "trees.gpkg has no column reference"),
], ids=["csv", "geojson", "gpkg-column", "gpkg-table", "gpkg-without-table"])
def test_a_missing_key_column_is_an_error(data: Path, source: str, key: str, message: str) -> None:
    with pytest.raises(DataError, match=message):
        compare(data, "SRC_c1", source, key_b=key)


@pytest.mark.parametrize("original, content, message", [
    ("broken.gpkg", b"SQLite format 3\x00 but nothing else", "broken.gpkg cannot be read as a GeoPackage"),
    ("latin.csv", "reference\nCaf\xe9\n".encode("latin-1"), "latin.csv is not UTF-8 text"),
], ids=["damaged-gpkg", "not-utf8-csv"])
def test_a_damaged_key_file_is_a_data_error(tmp_path: Path, original: str, content: bytes, message: str) -> None:
    # Review, 15.11.2026: these crashed with a traceback and exit 1 instead of "Error: ..." and exit 2.
    data = make_data(tmp_path, {"SRC_c1": ("equal.csv", b"reference\nA\n"), "SRC_d": (original, content)})
    params = {"a": {"source": "SRC_c1", "key": "reference"}, "b": {"source": "SRC_d", "key": "trees.reference"
                                                                                      if original.endswith(".gpkg")
                                                                                      else "reference"}}
    with pytest.raises(DataError, match=message):
        run_recipe("set", params, data, load_manifest(data), ("SRC_c1", "SRC_d"), None)


def test_star_names_the_only_feature_table(data: Path) -> None:
    # Review, 15.11.2026: a table name can be a brand name, so the spec says "*" and the file names the table.
    outcome = compare(data, "SRC_c1", "SRC_p", key_b="*.reference")

    assert (outcome.values["only_a"], outcome.values["only_b"]) == ("B", "C")
    assert outcome.evidence == ("equal.csv, reference column", "trees.gpkg, *.reference column")


@pytest.mark.parametrize("features, message", [(("trees", "zones"), "2 feature tables"), ((), "0 feature tables")],
                         ids=["two", "none"])
def test_star_needs_exactly_one_feature_table(tmp_path: Path, features: tuple[str, ...], message: str) -> None:
    data = make_data(tmp_path, {"SRC_c1": ("equal.csv", b"reference\nA\n"),
                                "SRC_p": ("trees.gpkg", gpkg_bytes(tmp_path, ["A"], features=features))})
    params = {"a": {"source": "SRC_c1", "key": "reference"}, "b": {"source": "SRC_p", "key": "*.reference"}}

    with pytest.raises(DataError, match=rf"trees.gpkg has {message}; \* needs exactly one"):
        run_recipe("set", params, data, load_manifest(data), ("SRC_c1", "SRC_p"), None)


def test_a_side_without_keys_is_named_clearly(data: Path) -> None:
    # Review, 15.11.2026: this said "the keys are str in equal.csv but  in empty.csv".
    with pytest.raises(DataError, match="empty.csv has no keys in reference"):
        compare(data, "SRC_c1", "SRC_e")


def test_notes_without_a_source_are_a_spec_error(data: Path) -> None:
    # Review, 15.11.2026: a set recipe has its sources on its sides, so a note must name one (was KeyError: None).
    params = {"a": {"source": "SRC_c1", "key": "reference"}, "b": {"source": "SRC_g", "key": "reference"},
              "notes": [1]}

    with pytest.raises(SpecError, match="note 1 needs a source"):
        run_recipe("set", params, data, load_manifest(data), SOURCES, None)
