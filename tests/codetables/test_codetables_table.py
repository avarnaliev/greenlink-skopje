from pathlib import Path

import pytest

from genai_skopje.codetables import table as tbl
from genai_skopje.codetables.table import (Encoding, TableError, decimal_comma, key_count, key_overlap,
                                        open_table, pair_count, parse_number, read_rows, rows_where, unique_names)

BIG = 10_000_000


@pytest.fixture(autouse=True)
def fresh_memory():
    tbl.clear_memory()
    yield
    tbl.clear_memory()


def write(path: Path, text: str, encoding: str = "utf-8", newline: str = "\n") -> Path:
    path.write_bytes(text.replace("\n", newline).encode(encoding))
    return path


def open_(path: Path, **kwargs):
    return open_table(path, "SRC_x", path.name, max_bytes=BIG, **kwargs)


BENCHES = (
    "KIND,SEAT_NO,WIDTH_CM,DISTRICT_NO,DISTRICT,EAST_M,NORTH_M,LAT,LON\n"
    "wood,007,120,1,Riverside,100.5,200.5,41.1,21.1\n"
    "wood,7,120,1,Riverside,,,,\n"
    "steel,8,0,2,Old Mill,101,201,41.2,\n"
    "steel,8,-5,2,Old Mill,102,,,21.3\n"
    "stone,9,  711 ,3,Hilltop,103,203,41.3,21.4\n"
)


# ------------------------------------------------------------------------------------------------- numbers


@pytest.mark.parametrize("raw, expected", [
    ("12", 12.0), ("-3.5", -3.5), ("11,00", 11.0), ("  711", 711.0), ("1 234,5", 1234.5), ("1,234.5", 1234.5),
    ("1.234,5", 1234.5), ("1,234,567", 1234567.0), ("+4", 4.0), (".5", 0.5), ("007", 7.0),
    ("1 234", 1234.0),
])
def test_parse_number_accepts(raw, expected):
    assert parse_number(raw) == expected


@pytest.mark.parametrize("raw", ["", "  ", "abc", "12a", "1 2", "1,2,3.4,5", "nan", "inf", "--1", "1.2.3,4", "-"])
def test_parse_number_rejects(raw):
    assert parse_number(raw) is None


def test_decimal_comma():
    assert decimal_comma("11,00")
    assert decimal_comma("1.234,5")
    assert decimal_comma(" 3,5 ")
    assert not decimal_comma("1,234.5")
    assert not decimal_comma("1,234,567")
    assert not decimal_comma("12")
    assert not decimal_comma("a,b")
    assert not decimal_comma("")


# ----------------------------------------------------------------------------------------------- encodings


def test_utf8_file_with_sample_word(tmp_path):
    path = write(tmp_path / "a.csv", "NAME,N\nCafé Terrace,1\n")
    table = open_(path)
    assert table.encoding == Encoding("utf-8", True, None, "Café")
    assert table.delimiter == ","


def test_ascii_file_has_no_sample_word(tmp_path):
    table = open_(write(tmp_path / "a.csv", BENCHES))
    assert table.encoding == Encoding("utf-8", True, None, "")


def test_bom_file(tmp_path):
    path = write(tmp_path / "a.csv", "﻿KIND,SEAT_NO\nwood,1\n", "utf-8")
    table = open_(path)
    assert table.encoding.name == "utf-8-sig"
    assert table.encoding.utf8_ok
    assert table.header == ("KIND", "SEAT_NO")


def test_cp1252_file_falls_back(tmp_path):
    path = write(tmp_path / "a.csv", "KIND,DISTRICT\nwood,Zürich Bank\nsteel,Old Mill\n", "cp1252")
    table = open_(path)
    assert table.encoding.name == "cp1252"
    assert not table.encoding.utf8_ok
    assert table.encoding.first_bad_offset == len("KIND,DISTRICT\nwood,Z")
    assert table.encoding.sample_word == "Zürich"
    assert table.profiles["DISTRICT"].values[0][0] == "Zürich Bank"


def test_bad_offset_across_chunk_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(tbl, "_CHUNK", 7)
    path = write(tmp_path / "a.csv", "KIND,X\nwood,éèà café\n", "cp1252")
    assert open_(path).encoding.first_bad_offset == len("KIND,X\nwood,")


def test_utf8_multibyte_split_by_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(tbl, "_CHUNK", 3)
    path = write(tmp_path / "a.csv", "KIND,X\nwood,éèà café\n")
    table = open_(path)
    assert table.encoding.utf8_ok
    assert table.encoding.sample_word == "éèà"


def test_no_encoding_decodes(tmp_path):
    path = tmp_path / "a.csv"
    path.write_bytes(b"A,B\n\x81,\xff\n")
    with pytest.raises(TableError) as error:
        open_(path)
    assert error.value.code == "encoding"
    assert open_(path, fallback_encodings=("latin-1",)).encoding.name == "latin-1"
    assert open_(path, fallback_encodings=("no-such-codec", "latin-1")).encoding.name == "latin-1"


def test_semicolon_and_other_delimiters(tmp_path):
    semi = open_(write(tmp_path / "s.csv", 'KIND;NOTE;N\nwood;"a, b";1\n'))
    assert semi.delimiter == ";"
    assert semi.header == ("KIND", "NOTE", "N")
    assert semi.profiles["NOTE"].first_value == "a, b"
    assert open_(write(tmp_path / "t.csv", "A\tB\n1\t2\n")).delimiter == "\t"
    assert open_(write(tmp_path / "p.csv", "A|B\n1|2\n")).delimiter == "|"
    assert open_(write(tmp_path / "o.csv", "ONLY\n1\n")).delimiter == ","
    assert tbl.sniff_delimiter('"A;B",C\n') == ","


# ---------------------------------------------------------------------------------------------- profiles


def test_profile_counts(tmp_path):
    table = open_(write(tmp_path / "b.csv", BENCHES))
    assert table.header == ("KIND", "SEAT_NO", "WIDTH_CM", "DISTRICT_NO", "DISTRICT", "EAST_M", "NORTH_M", "LAT",
                            "LON")
    assert table.rows == 5
    kind = table.profiles["KIND"]
    assert (kind.blank, kind.distinct, kind.numeric, kind.non_numeric) == (0, 3, 0, 5, )
    assert kind.values == (("wood", 2), ("steel", 2), ("stone", 1))
    assert kind.first_value == "wood"
    width = table.profiles["WIDTH_CM"]
    assert (width.numeric, width.zero, width.negative, width.positive) == (5, 1, 1, 3)
    assert (width.min, width.max) == (-5.0, 711.0)
    assert table.profiles["SEAT_NO"].values == (("8", 2), ("007", 1), ("7", 1), ("9", 1))
    north = table.profiles["NORTH_M"]
    assert (north.blank, north.numeric) == (2, 3)
    lon = table.profiles["LON"]
    assert (lon.blank, lon.distinct) == (2, 3)


def test_profile_decimal_commas_and_numbers_mixed(tmp_path):
    text = "SIZE;NOTE\n11,00;a\n12,5;b\n3;c\nn/a;d\n1 000,5;\n"
    table = open_(write(tmp_path / "d.csv", text))
    size = table.profiles["SIZE"]
    assert (size.numeric, size.non_numeric, size.decimal_comma) == (4, 1, 3)
    assert (size.min, size.max) == (3.0, 1000.5)
    assert table.profiles["NOTE"].blank == 1


def test_ragged_rows_count_missing_as_blank(tmp_path):
    table = open_(write(tmp_path / "r.csv", "A,B,C\n1,2,3\n4\n5,6,7,8,9\n\n  ,  ,  \n"))
    assert table.rows == 4
    assert table.profiles["B"].blank == 2
    assert table.profiles["C"].blank == 2
    assert table.profiles["A"].blank == 1
    assert pair_count(table, "A", "B").both == 2


def test_quoted_newline_is_one_record(tmp_path):
    table = open_(write(tmp_path / "q.csv", 'A,NOTE\n1,"first\nsecond"\n2,plain\n', newline="\r\n"))
    assert table.rows == 2
    assert table.profiles["NOTE"].values[0][0] == "first\r\nsecond"
    assert [row["_row"] for row in read_rows(table, 10)] == ["1", "2"]


def test_distinct_cap(tmp_path):
    lines = "\n".join(f"v{i},{i}" for i in range(12))
    table = open_(write(tmp_path / "c.csv", "ID,N\n" + lines + "\nv1,x\n"), distinct_cap=5)
    ident = table.profiles["ID"]
    assert ident.distinct is None
    assert ident.values == ()
    assert ident.non_numeric == 13
    number = table.profiles["N"]
    assert (number.distinct, number.numeric, number.non_numeric, number.zero, number.positive) == (None, 12, 1, 1, 11)
    assert number.first_value == "0"
    assert (number.min, number.max) == (0.0, 11.0)


def test_duplicate_header_names_get_suffix(tmp_path):
    table = open_(write(tmp_path / "h.csv", "A, B ,A,A\n1,2,3,4\n"))
    assert table.header == ("A", "B", "A", "A")
    assert list(table.profiles) == ["A", "B", "A#2", "A#3"]
    assert table.profiles["A#2"].first_value == "3"
    assert unique_names(table.header) == ("A", "B", "A#2", "A#3")
    assert key_count(table, ["A#3"]).distinct == 1


def test_errors(tmp_path):
    path = write(tmp_path / "b.csv", BENCHES)
    with pytest.raises(TableError) as error:
        open_table(path, "S", "b.csv", max_bytes=10)
    assert error.value.code == "too_large"
    for text in ("", "\n\n", " , \n1,2\n"):
        with pytest.raises(TableError) as error:
            open_(write(tmp_path / "e.csv", text))
        assert error.value.code == "no_header"
    with pytest.raises(TableError) as error:
        open_(tmp_path / "missing.csv")
    assert error.value.code == "unreadable"
    table = open_(path)
    with pytest.raises(TableError) as error:
        key_count(table, ["NOPE"])
    assert error.value.code == "no_column"


def test_header_only_file(tmp_path):
    table = open_(write(tmp_path / "h.csv", "A,B\n"))
    assert table.rows == 0
    assert table.profiles["A"].distinct == 0
    assert table.profiles["A"].min is None
    assert table.profiles["A"].first_value is None


def test_table_fields(tmp_path):
    path = write(tmp_path / "b.csv", BENCHES)
    table = open_table(path, "SRC_9", "benches.csv", max_bytes=BIG)
    assert (table.source_id, table.file, table.path) == ("SRC_9", "benches.csv", path)


# ------------------------------------------------------------------------------------------------- cache


def test_disk_cache_is_read_by_a_second_open(tmp_path, monkeypatch):
    path = write(tmp_path / "b.csv", BENCHES)
    cache = tmp_path / "cache"
    first = open_(path, cache_dir=cache)
    assert len(list(cache.glob("*.json"))) == 1
    tbl.clear_memory()

    def boom(*args, **kwargs):
        raise AssertionError("scanned again")

    monkeypatch.setattr(tbl, "_scan", boom)
    second = open_table(path, "OTHER", "other.csv", max_bytes=BIG, cache_dir=cache)
    assert second.profiles == first.profiles
    assert second.encoding == first.encoding
    assert (second.source_id, second.file) == ("OTHER", "other.csv")


def test_memory_cache_without_cache_dir(tmp_path, monkeypatch):
    path = write(tmp_path / "b.csv", BENCHES)
    first = open_(path)
    monkeypatch.setattr(tbl, "_scan", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scanned again")))
    assert open_(path).profiles == first.profiles


def test_changed_file_is_read_again(tmp_path):
    path = write(tmp_path / "b.csv", BENCHES)
    cache = tmp_path / "cache"
    assert open_(path, cache_dir=cache).rows == 5
    write(path, BENCHES + "wood,10,1,1,Riverside,1,1,1,1\n")
    assert open_(path, cache_dir=cache).rows == 6
    assert len(list(cache.glob("*.json"))) == 2


def test_parameters_are_part_of_the_cache_key(tmp_path):
    path = write(tmp_path / "b.csv", BENCHES)
    assert open_(path, distinct_cap=2).profiles["KIND"].distinct is None
    assert open_(path).profiles["KIND"].distinct == 3


def test_broken_cache_file_is_ignored(tmp_path):
    path = write(tmp_path / "b.csv", BENCHES)
    cache = tmp_path / "cache"
    open_(path, cache_dir=cache)
    tbl.clear_memory()
    for file in cache.glob("*.json"):
        file.write_text("{not json", encoding="utf-8")
    assert open_(path, cache_dir=cache).rows == 5


# ------------------------------------------------------------------------------------ streaming functions


def test_key_count(tmp_path):
    table = open_(write(tmp_path / "b.csv", BENCHES))
    assert key_count(table, ["SEAT_NO"]) == tbl.KeyCount(rows=5, distinct=4, repeated_keys=1, extra_rows=1,
                                                         rows_with_blank=0)
    pair = key_count(table, ["KIND", "SEAT_NO"])
    assert (pair.distinct, pair.repeated_keys, pair.extra_rows) == (4, 1, 1)
    blank = key_count(table, ["EAST_M", "NORTH_M"])
    assert blank.rows_with_blank == 2
    assert blank.distinct == 5
    assert key_count(table, ["SEAT_NO"]) is key_count(table, ["SEAT_NO"])


def test_memo_sees_a_changed_file(tmp_path):
    path = write(tmp_path / "b.csv", "K\n1\n2\n")
    table = open_(path)
    assert key_count(table, ["K"]).rows == 2
    write(path, "K\n1\n2\n3\n")
    assert key_count(table, ["K"]).rows == 3


def test_pair_count(tmp_path):
    table = open_(write(tmp_path / "b.csv", BENCHES))
    assert pair_count(table, "LAT", "LON") == tbl.PairCount(both=2, only_a=1, only_b=1, neither=1)
    assert pair_count(table, "EAST_M", "NORTH_M") == tbl.PairCount(both=3, only_a=1, only_b=0, neither=1)


def test_rows_where(tmp_path):
    table = open_(write(tmp_path / "b.csv", BENCHES))
    assert rows_where(table, "DISTRICT", ["Riverside", " Old Mill ", "Nowhere"]) == {
        "Riverside": 2, " Old Mill ": 2, "Nowhere": 0}
    assert rows_where(table, "DISTRICT", ["RIVERSIDE"]) == {"RIVERSIDE": 0}
    assert rows_where(table, "DISTRICT", ["RIVERSIDE", "hilltop"], fold=str.casefold) == {"RIVERSIDE": 2,
                                                                                         "hilltop": 1}
    assert rows_where(table, "KIND", []) == {}


def test_rows_where_fold_accents(tmp_path):
    table = open_(write(tmp_path / "a.csv", "PLACE\nCrème Row\ncreme row\n", "cp1252"))
    fold = lambda text: text.replace("è", "e").casefold()  # noqa: E731
    assert rows_where(table, "PLACE", ["Creme Row"], fold=fold) == {"Creme Row": 2}


def test_key_overlap(tmp_path):
    left = open_(write(tmp_path / "l.csv", "ID,KIND\n007,a\n7,b\n8,c\n8,d\n,e\n9,f\n"))
    right = open_(write(tmp_path / "r.csv", "REF;X\n7;1\n8;2\n10;3\n10;4\n;5\n", ))
    default = key_overlap(left, ["ID"], right, ["REF"])
    assert default == tbl.Overlap(left_rows=5, left_distinct=4, right_rows=4, right_distinct=3, both=2,
                                  only_left=2, only_right=1)
    numeric = key_overlap(left, ["ID"], right, ["REF"], numeric_ids=True)
    assert (numeric.left_distinct, numeric.both, numeric.only_left, numeric.only_right) == (3, 2, 1, 1)
    with pytest.raises(TableError) as error:
        key_overlap(left, ["ID", "KIND"], right, ["REF"])
    assert error.value.code == "columns"


def test_key_overlap_two_columns(tmp_path):
    left = open_(write(tmp_path / "l.csv", "A,B\nx,1\nx,2\ny,1\n"))
    right = open_(write(tmp_path / "r.csv", "C,D\nx,1\ny,2\n"))
    result = key_overlap(left, ["A", "B"], right, ["C", "D"])
    assert (result.both, result.only_left, result.only_right) == (1, 2, 1)


def test_name_words():
    assert tbl.name_words("DistrictNo_east m") == {"district", "no", "east", "m"}
    assert tbl.name_words("WIDTH_CM") == {"width", "cm"}


def test_read_rows(tmp_path):
    table = open_(write(tmp_path / "b.csv", BENCHES))
    rows = read_rows(table, 10)
    assert len(rows) == 5
    assert rows[0]["_row"] == "1"
    assert rows[0]["SEAT_NO"] == "007"
    assert rows[1]["LAT"] == ""
    assert rows[4]["WIDTH_CM"] == "711"
    rows[0]["KIND"] = "changed"
    assert read_rows(table, 10)[0]["KIND"] == "wood"
    with pytest.raises(TableError) as error:
        read_rows(table, 4)
    assert error.value.code == "too_many_rows"


def test_read_rows_ragged_and_duplicate_names(tmp_path):
    table = open_(write(tmp_path / "x.csv", "A,A,B\n1,2\n3,4,5,6\n"))
    assert read_rows(table, 5) == [{"A": "1", "A#2": "2", "B": "", "_row": "1"},
                                   {"A": "3", "A#2": "4", "B": "5", "_row": "2"}]


def test_truncated_utf8_at_the_end_falls_back(tmp_path):
    path = tmp_path / "t.csv"
    path.write_bytes(b"A,B\n1,x\xc3")
    table = open_(path)
    assert not table.encoding.utf8_ok
    assert table.encoding.first_bad_offset == len(b"A,B\n1,x")


def test_unwritable_cache_dir_is_not_fatal(tmp_path):
    path = write(tmp_path / "b.csv", BENCHES)
    blocker = write(tmp_path / "blocker", "x")
    assert open_(path, cache_dir=blocker / "cache").rows == 5


def test_memo_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(tbl, "_MEMO_LIMIT", 2)
    table = open_(write(tmp_path / "b.csv", BENCHES))
    for column in ("KIND", "SEAT_NO", "DISTRICT"):
        key_count(table, [column])
    assert len(tbl._MEMO) == 2


def test_word_finder_across_tiny_chunks_and_capped_sample_word(tmp_path, monkeypatch):
    monkeypatch.setattr(tbl, "_CHUNK", 4)
    long_word = "alpha" * 10 + "é" + "beta" * 5
    path = write(tmp_path / "w.csv", f"A,B\n1,{long_word}\n")
    assert open_(path).encoding.sample_word == long_word[:tbl._SAMPLE_WORD_MAX]
    end_word = write(tmp_path / "e.csv", "A,B\n1,café")
    assert open_(end_word).encoding.sample_word == "café"
