"""The reader and the schema of the inventory family: what is a data file, and the role of each column."""

import json
from pathlib import Path

import pytest

from genai_skopje.inventory.schema import (CODE, KEY, NUMBER, OTHER, TEXT, build_inventory, is_blank, name_tokens,
                                           read_records)
from invfixtures import inventory, records

MANY = [{"Item": f"A{n}", "Size": n * 1.5} for n in range(30)]


def write(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "data.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_an_array_of_flat_records_is_read(tmp_path: Path) -> None:
    assert read_records(write(tmp_path, MANY), 10_000_000, 20) == MANY


def test_the_least_number_of_records_is_a_boundary(tmp_path: Path) -> None:
    assert read_records(write(tmp_path, MANY[:20]), 10_000_000, 20) == MANY[:20]
    assert read_records(write(tmp_path, MANY[:19]), 10_000_000, 20) is None


@pytest.mark.parametrize("document", [
    {"result": {"records": MANY}},
    {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"Item": n}} for n in range(30)]},
    [{"Item": n, "Tags": ["a"]} for n in range(30)],
    [{"Item": n, "Inner": {"a": 1}} for n in range(30)],
    [{"Item": n, "Flag": True} for n in range(30)],
    [{"Item": n} for n in range(29)] + [{"Other": 1}],
    [{"Item": n} for n in range(29)] + [5],
    [1, 2, 3] * 10,
])
def test_a_file_that_is_not_an_array_of_flat_records_with_one_key_set_is_refused(tmp_path: Path, document) -> None:
    assert read_records(write(tmp_path, document), 10_000_000, 20) is None


def test_a_file_over_the_byte_limit_a_missing_file_and_broken_json_are_refused(tmp_path: Path) -> None:
    path = write(tmp_path, MANY)
    assert read_records(path, path.stat().st_size, 20) == MANY
    assert read_records(path, path.stat().st_size - 1, 20) is None
    assert read_records(tmp_path / "none.json", 1000, 20) is None
    path.write_text("[{", encoding="utf-8")
    assert read_records(path, 1000, 20) is None


def test_the_role_of_each_column_is_read_from_its_values() -> None:
    roles = {column.name: column.role for column in inventory().columns}
    assert roles == {"Asset_no": KEY, "Ref_code": KEY, "Kind": TEXT, "Ward": TEXT, "Hgt_m": NUMBER, "Wid_m": NUMBER,
                     "Band": CODE, "Cond": TEXT, "Memo": TEXT, "_row": KEY}


def test_a_name_with_an_underscore_is_internal_and_the_key_columns_rank_by_name() -> None:
    inv = inventory()
    assert [column.name for column in inv.columns if column.internal] == ["_row"]
    assert inv.keys() == ["Asset_no", "Ref_code", "_row"]


def test_the_code_limit_is_a_boundary() -> None:
    rows = [{"Item": f"A{n}", "Grade": n % 5} for n in range(30)]
    assert build_inventory(rows, 5, ()).role("Grade") == CODE
    assert build_inventory(rows, 4, ()).role("Grade") == NUMBER


def test_all_distinct_whole_numbers_and_strings_are_keys_but_decimals_and_nulls_are_not() -> None:
    rows = [{"A": n, "B": f"x{n}", "C": n + 0.5, "D": n if n else None, "E": None} for n in range(30)]
    inv = build_inventory(rows, 12, ())
    assert [inv.role(name) for name in "ABCDE"] == [KEY, KEY, NUMBER, NUMBER, OTHER]


def test_a_mixed_column_has_no_role() -> None:
    rows = [{"A": n if n % 2 else str(n), "B": n} for n in range(30)]
    assert build_inventory(rows, 12, ()).role("A") == OTHER


def test_blank_means_empty_after_ordinary_spaces_and_a_null_or_other_space_is_not_blank() -> None:
    assert [is_blank(value, " ") for value in ("", "   ", " x ", None, " ", "\t", 0)] == [
        True, True, False, False, False, False, False]


def test_name_tokens_split_at_underscores_and_case_changes() -> None:
    assert name_tokens("Asset_no") == ["asset", "no"]
    assert name_tokens("recordRef2") == ["record", "ref2"]
    assert name_tokens("_row") == ["row"]


def test_the_records_of_the_invented_inventory_are_24_and_hold_a_null_a_blank_and_a_no_break_space() -> None:
    rows = records()
    assert len(rows) == 24
    assert [row["Cond"] for row in rows if row["Cond"] in (None, "", "   ", " ")] == [
        "", "   ", None, " ", None, ""]
