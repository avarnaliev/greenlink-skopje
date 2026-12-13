import pytest

from genai_skopje.dataset import DataError
from genai_skopje.linked.table import Table, TableSet
from tablefixtures import small_set


def test_csv_text_is_read_with_lower_case_names_and_stripped_values():
    table = Table.from_csv_text("Event", "﻿Ev_Key , Kind\n 1 , a b \n\n2,\n")
    assert table.name == "event"
    assert table.columns == {"ev_key": ["1", "2"], "kind": ["a b", ""]}
    assert table.n_rows == 2


@pytest.mark.parametrize("text, delimiter", [("a;b\n1;2\n", None), ("a\tb\n1\t2\n", None), ("a|b\n1|2\n", None),
                                              ("a;b\n1;2\n", ";")])
def test_the_delimiter_is_found_or_given(text, delimiter):
    assert Table.from_csv_text("t", text, delimiter).columns == {"a": ["1"], "b": ["2"]}


def test_short_rows_are_padded_and_repeated_or_empty_names_handled():
    table = Table.from_csv_text("t", "a,a,,b\n1,2,3\n")
    assert table.columns == {"a": ["1"], "a_2": ["2"], "b": [""]}


def test_empty_text_gives_an_empty_table():
    assert Table.from_csv_text("t", "").n_rows == 0


def test_a_csv_path_names_the_table_by_its_stem(tmp_path):
    path = tmp_path / "Crew.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    assert Table.from_csv_path(path).name == "crew"
    assert Table.from_csv_path(path, "other").name == "other"


def test_columns_of_different_length_are_a_programmer_error():
    with pytest.raises(ValueError):
        Table("t", {"a": ["1"], "b": []})


def test_canonical_numbers_and_keys():
    event = small_set().tables["event"]
    assert event.canon("kind")[7] == "2"  # "02"
    assert event.canon("nope") is None
    assert event.numbers("prob")[3] is None and event.numbers("prob")[5] is None  # "n/a" and empty
    assert event.numbers("prob")[0] == 0.5
    assert event.numbers("nope") is None
    assert event.keys(("EV_KEY",))[0] == ("1",)
    assert event.keys(("ev_key", "nope")) is None


def test_inf_and_nan_are_not_numbers():
    assert Table("t", {"a": ["inf", "nan", "1e2"]}).numbers("a") == [None, None, 100.0]


def test_index_maps_keys_to_ascending_rows_and_skips_empty_parts():
    members = small_set().tables["member"]
    index = members.index(("ev_key", "sub_no"))
    assert index[("1", "1")] == [0, 1, 19]
    assert ("1", "2") not in index
    assert members.index(("ev_key", "sub_no")) is index  # cached
    assert members.index(("nope",)) is None
    gaps = Table("t", {"a": ["1", "", "1"], "b": ["x", "y", ""]})
    assert gaps.index(("a", "b")) == {("1", "x"): [0]}
    assert gaps.keys(("a", "b")) == [("1", "x"), None, None]


def test_table_set_lookups_ignore_case_and_miss_quietly():
    ts = small_set()
    assert ts.table("EVENT") is ts.tables["event"]
    assert ts.table("none") is None
    assert ts.code_map("Member", "GRP")["2"] == "Right"
    assert ts.code_map("member", "none") is None
    assert ts.missing_codes("member", "age") == frozenset({"999"})
    assert TableSet({}).missing_codes("a", "b") == frozenset()


@pytest.mark.parametrize("encoding", ["cp1252", "utf-16", "utf-8-sig"])
def test_a_csv_path_in_another_encoding_is_read(tmp_path, encoding):
    path = tmp_path / "t.csv"
    path.write_bytes("a;b\n1;café\n".encode(encoding))
    assert Table.from_csv_path(path).columns == {"a": ["1"], "b": ["café"]}


def test_a_damaged_or_missing_csv_path_raises_data_error_with_the_file_name(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"a,b\n1,2\n" * 5 + b"\xff\xfe\x00\x81\n")
    with pytest.raises(DataError, match="bad.csv"):
        Table.from_csv_path(bad)
    huge = tmp_path / "huge.csv"
    huge.write_text("a\n" + "x" * 200_000 + "\n", encoding="utf-8")
    with pytest.raises(DataError, match="huge.csv"):
        Table.from_csv_path(huge)
    with pytest.raises(DataError, match="missing.csv"):
        Table.from_csv_path(tmp_path / "missing.csv")


def test_key_counts_count_rows_per_key_and_skip_empty_parts():
    gaps = Table("t", {"a": ["1", "", "1", "2"], "b": ["x", "y", "x", ""]})
    assert dict(gaps.key_counts(("a",))) == {("1",): 2, ("2",): 1}
    assert dict(gaps.key_counts(("a", "b"))) == {("1", "x"): 2}
    assert gaps.key_counts(("nope",)) is None
