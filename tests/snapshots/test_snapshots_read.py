"""The readers of the snapshots family: CSV text, GeoJSON collections, wide tables, the conventions of the documents and
the layout of a group of snapshots, on invented data."""

from decimal import Decimal
import csv
import hashlib
from pathlib import Path

import pytest

from snapshots.snapfixtures import FILES, build, question
from genai_skopje.dataset import Source
from genai_skopje.snapshots import read as snap_read
from genai_skopje.snapshots.read import (Doc, Table, as_wide, conventions, denominators, header_unit, layout_of,
                                         load_sources, parse_num, read_csv_text, significant_words, unit_tokens,
                                         year_of)


def test_a_csv_text_drops_the_byte_order_mark_and_empty_lines_and_pads_short_rows() -> None:
    header, rows = read_csv_text('\ufeffName,Size,Note\n\n"Pier, East",5\n  Gate  ,7,x\n')
    assert header == ("Name", "Size", "Note")
    assert rows == [("Pier, East", "5", ""), ("Gate", "7", "x")]


def test_a_number_is_read_after_spaces_are_stripped_and_a_blank_is_no_number() -> None:
    assert parse_num("1 234") == Decimal(1234)
    assert parse_num("1,234.5") == Decimal("1234.5")
    assert parse_num("-3") == Decimal(-3)
    assert parse_num("") is None
    assert parse_num("   ") is None
    assert parse_num("12a") is None


def test_the_year_is_a_four_digit_year_of_the_original_file_name() -> None:
    assert year_of("grid-2031.csv") == 2031
    assert year_of("grid-1999.geojson") == 1999
    assert year_of("grid-1899.csv") is None
    assert year_of("grid-20311.csv") is None
    assert year_of("grid.csv") is None


def test_files_of_every_shape_are_loaded_and_other_files_are_left_out(tmp_path: Path) -> None:
    sources = build(tmp_path, FILES | {"J": ("meta.json", "{}")})
    loaded = load_sources(question("q", tuple(sources)), sources, tmp_path)
    assert sorted(t.source_id for t in loaded.tables) == ["G33", "GA", "GB", "S31", "S33", "S35"]
    assert sorted(w.source_id for w in loaded.wides) == ["W", "X"]
    assert sorted(g.source_id for g in loaded.geos) == ["G33", "GA", "GB"]
    assert sorted(d.source_id for d in loaded.docs) == ["D", "D2"]


def test_a_geojson_collection_gives_its_properties_as_rows_and_its_geometry_counts(tmp_path: Path) -> None:
    sources = build(tmp_path, FILES)
    loaded = load_sources(question("q", ("G33", "GA")), sources, tmp_path)
    table = next(t for t in loaded.tables if t.source_id == "G33")
    assert table.fmt == "geojson" and table.year == 2033 and len(table.rows) == 4
    assert table.cell(0, "Lighting MWh/m2/yr") == "777"
    info = {g.source_id: g for g in loaded.geos}
    assert (info["GA"].features, info["GA"].geometries, info["GA"].has_crs) == (3, 2, True)
    assert (info["G33"].features, info["G33"].geometries, info["G33"].has_crs) == (4, 0, False)


def test_a_file_that_does_not_match_its_hash_is_left_out(tmp_path: Path) -> None:
    sources = build(tmp_path, FILES)
    (tmp_path / sources["S31"].file).write_bytes(b"x" * sources["S31"].bytes)
    loaded = load_sources(question("q", ("S31", "S33")), sources, tmp_path)
    assert [t.source_id for t in loaded.tables] == ["S33"]
    assert loaded.unreadable == ["S31"]


def test_a_wide_table_has_year_headers_labels_and_may_have_a_totals_row() -> None:
    header, rows = read_csv_text(",2031,2033\nJan,10,20\nFeb,30,\nTotals,40,\n")
    wide = as_wide("W", header, rows)
    assert wide is not None and wide.years == [2031, 2033] and wide.totals_row == 2


def test_a_table_is_not_wide_with_one_year_a_numeric_label_or_a_text_cell() -> None:
    assert as_wide("W", *_read(",2031,name\nJan,1,x\nFeb,2,y\n")) is None
    assert as_wide("W", *_read(",2031,2033\n1,1,2\nFeb,2,3\n")) is None
    assert as_wide("W", *_read(",2031,2033\nJan,1,abc\nFeb,2,3\n")) is None
    assert as_wide("W", *_read("2031,2033,2035\nJan,1,2\nFeb,2,3\n")) is None


def _read(text: str):
    return read_csv_text(text)


def test_the_documents_give_the_epoch_and_the_decimals() -> None:
    doc = Doc("D", ("# Rules", "", "Serial dates count days from 1904-01-01, which is day zero.",
                    "Report values to three decimals."))
    found = conventions([doc])
    assert (found.epoch.isoformat(), found.epoch_ref, found.decimals, found.decimals_ref) ==            ("1904-01-01", ("D", 3), 3, ("D", 4))


def test_the_epoch_may_be_a_date_plus_a_count_of_days_or_the_days_since_a_date() -> None:
    plus = conventions([Doc("D", ("The origin is 1970-01-01 plus the serial in days.",))])
    since = conventions([Doc("D", ("A serial is the number of days since 1960-03-01.",))])
    assert (plus.epoch.isoformat(), since.epoch.isoformat()) == ("1970-01-01", "1960-03-01")


def test_the_decimals_may_be_a_digit_and_default_to_two_and_a_date_without_days_is_no_epoch() -> None:
    assert conventions([Doc("D", ("Use 4 decimals.",))]).decimals == 4
    plain = conventions([Doc("D", ("Names are exact. The file was made on 2020-01-05.",))])
    assert (plain.decimals, plain.epoch) == (2, None)


def test_the_layout_names_the_name_column_by_the_longest_text_and_finds_the_roles(tmp_path: Path) -> None:
    tables = [Table("a", 2031, "csv", ("Code", "Place", "Tag", "Floor m²", "Use kWh/m²/yr"),
                    (("1", "North Depot", "ab", "10", "5"), ("2", "Harbour Hall", "cd", "20", "6"))),
              Table("b", 2033, "csv", ("Code", "Place", "Tag", "Floor m²", "Use kWh/m²/yr"),
                    (("1", "North Depot", "ef", "10", "7"), ("3", "Mill Court", "gh", "30", ""))) ]
    layout = layout_of(tables)
    assert layout is not None
    assert (layout.name, layout.id_col, layout.area, layout.per_area) == ("Place", "Code", "Floor m²", ("Use kWh/m²/yr",))
    assert "Use kWh/m²/yr" in layout.numeric and "Tag" not in layout.numeric


def test_a_table_with_a_repeated_or_empty_name_has_no_name_column() -> None:
    repeated = [Table("a", 2031, "csv", ("Code", "Place"), (("1", "North Depot"), ("2", "North Depot"))),
                Table("b", 2033, "csv", ("Code", "Place"), (("1", "North Depot"), ("2", "Mill Court")))]
    assert layout_of(repeated) is None
    empty = [Table("a", 2031, "csv", ("Code", "Place"), (("1", "North Depot"), ("2", ""))),
             Table("b", 2033, "csv", ("Code", "Place"), (("1", "North Depot"), ("2", "Mill Court")))]
    assert layout_of(empty) is None


def test_the_unit_of_a_header_is_its_rate_or_area_token_and_the_words_leave_the_units_out() -> None:
    assert header_unit("Fuel MWh/m2/yr") == "MWh/m2/yr"
    assert header_unit("Plan area m2") == "m2"
    assert header_unit("Band") == ""
    assert significant_words("Fuel MWh/m2/yr") == {"fuel"}
    assert significant_words("Carbon gCO2e score") == {"carbon", "score"}
    assert significant_words("Ref") == frozenset()
    assert significant_words("ID") == frozenset()


def test_unit_like_tokens_are_known_units_tokens_of_letters_and_digits_and_rates() -> None:
    assert unit_tokens("Fuel MWh/m2/yr") == ["MWh/m2/yr"]
    assert unit_tokens("Carbon gCO2e score") == ["gCO2e"]
    assert unit_tokens("Plan area m2") == ["m2"]
    assert unit_tokens("Weight kg") == ["kg"]
    assert unit_tokens("Band") == []
    assert unit_tokens("2031") == []


def test_the_denominators_of_a_header_are_the_parts_after_the_slash() -> None:
    assert denominators("Fuel MWh/m2/yr") == ["/m2/yr"]
    assert denominators("Carbon gCO2e score") == []


def test_the_epoch_may_follow_counting_from_or_starting_at() -> None:
    counting = conventions([Doc("D", ("Serials are days, counting from 1950-06-01.",))])
    starting = conventions([Doc("D", ("Day numbers run starting at 1980-02-01.",))])
    assert (counting.epoch.isoformat(), starting.epoch.isoformat()) == ("1950-06-01", "1980-02-01")


def test_a_per_area_column_is_one_whose_header_has_a_denominator_that_is_an_area_unit() -> None:
    header = ("Ref", "Site", "Plan area m2", "Use kWh/ha/yr", "Use kWh/yr", "Cost EUR/km2")
    tables = [Table("a", 2031, "csv", header, (("1", "North Depot", "10", "5", "7", "1"),
                                                ("2", "Harbour Hall", "20", "6", "8", "2"))),
              Table("b", 2033, "csv", header, (("1", "North Depot", "10", "7", "9", "3"),
                                                ("3", "Mill Court", "30", "8", "9", "4")))]
    assert layout_of(tables).per_area == ("Use kWh/ha/yr", "Cost EUR/km2")


def test_overlong_csv_cell_returns_empty_instead_of_raising_csv_error() -> None:
    overlong = "a,b\n1," + ("x" * (csv.field_size_limit() + 10)) + "\n"
    assert read_csv_text(overlong) == ((), [])


def test_deeply_nested_truncated_empty_and_bad_utf8_files_are_skipped_without_raising(tmp_path: Path) -> None:
    nested = '{"a":' * 2000 + '1' + '}' * 2000
    files = {"N": ("deep-2031.geojson", nested), "T": ("cut-2033.geojson", '{"type":"FeatureCollection","features":['),
             "E": ("empty-2031.csv", ""), "O": ("over-2033.csv", "a,b\n1," + "z" * (csv.field_size_limit() + 5) + "\n")}
    sources = build(tmp_path, files)
    bad_bytes = b"\xff\xfe\x80\x81"
    bad_name = "sources/B__bad-2035.csv"
    (tmp_path / bad_name).write_bytes(bad_bytes)
    sources["B"] = Source("B", bad_name, "Test", "bad-2035.csv", "p", "l", len(bad_bytes),
                          hashlib.sha256(bad_bytes).hexdigest())
    loaded = load_sources(question("q", tuple(sources)), sources, tmp_path)
    assert loaded.tables == [] and loaded.wides == [] and loaded.geos == [] and loaded.truncated is False
    assert set(loaded.unreadable) == {"N", "T", "E", "O", "B"}


def test_overlong_digit_number_returns_none_from_parse_num() -> None:
    assert parse_num("9" * 80) is None
    assert parse_num("-" + "1" * 80 + ".5") is None
    assert parse_num("9" * 28) == Decimal("9" * 28)


def test_csv_over_row_limit_is_flagged_truncated_and_returns_no_partial_table(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snap_read, "MAX_ROWS", 3)
    at_limit = ",2031,2033\nMon,1,2\nTue,3,4\nWed,5,6\n"
    over_limit = at_limit + "Thu,7,8\n"
    assert len(read_csv_text(at_limit)[1]) == 3
    assert read_csv_text(over_limit) == ((), [])
    sources = build(tmp_path, {"W": ("wide.csv", over_limit)})
    loaded = load_sources(question("q", ("W",)), sources, tmp_path)
    assert loaded.truncated is True and loaded.wides == [] and loaded.tables == []
