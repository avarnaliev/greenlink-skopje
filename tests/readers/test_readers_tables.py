import csv

import pytest

from genai_skopje.locators import Column, Header, Key, Line, Row
from genai_skopje.readers import ReadError
from genai_skopje.readers.tables import TABLE
from readerfixtures import DEFAULTS, CountingInput, given, settings


def pieces(data: bytes | str, name: str = "trees.csv", **changes: object) -> list:
    return list(TABLE.read(given(data, name), settings(**changes)))


def test_a_table_gives_its_header_then_a_piece_per_row_with_fields() -> None:
    header, first, second = pieces("name,height,note\nOak,12,\nElm,9,old\n")

    assert (header.locator, header.text) == (Header(), "name; height; note")
    assert (first.locator, first.text, first.fields) == (Row(1), "name: Oak\nheight: 12",
                                                        (("name", "Oak"), ("height", "12"), ("note", "")))
    assert (second.locator, second.fields[2]) == (Row(2), ("note", "old"))


def test_blank_lines_are_not_rows() -> None:
    assert [p.locator for p in pieces("name;height\n\nOak;12\n   \n\nElm;9\n")] == [Header(), Row(1), Row(2)]


def test_a_row_whose_fields_are_all_empty_is_not_a_row() -> None:
    # Like a blank line it holds nothing to cite, so it gets no piece and no number: "row N" is the N-th data row
    # that holds a value (review, 15.11.2026).
    item = given("a,b\n1,2\n,\n , \n3,4\n", "t.csv")

    assert [(p.locator, p.text) for p in TABLE.read(item, DEFAULTS)] == [
        (Header(), "a; b"), (Row(1), "a: 1\nb: 2"), (Row(2), "a: 3\nb: 4")]
    assert TABLE.resolve(item, Row(2), DEFAULTS) == "a: 3\nb: 4"
    assert TABLE.resolve(item, Row(3), DEFAULTS) is None


def test_extra_fields_are_named_by_their_column_and_missing_ones_are_absent() -> None:
    _, long, short = pieces("a,b\n1,2,3,4\n5\n")

    assert long.fields == (("a", "1"), ("b", "2"), ("column 3", "3"), ("column 4", "4"))
    assert short.fields == (("a", "5"),)


def test_a_repeated_or_empty_header_name_gets_a_distinct_name() -> None:
    header, row = pieces("name,name,,name\n1,2,3,4\n")

    assert header.text == "name; name (2); column 3; name (3)"
    assert [name for name, _ in row.fields] == ["name", "name (2)", "column 3", "name (3)"]


def test_a_long_row_is_split_into_pieces_of_the_same_row() -> None:
    _, *rows = pieces("note\n" + "x" * 25 + "\n", max_chunk_chars=10)

    assert [(p.locator, p.text) for p in rows] == [(Row(1), "note: xxxx"), (Row(1), "x" * 10), (Row(1), "x" * 10),
                                                   (Row(1), "x")]
    assert rows[0].fields == (("note", "x" * 25),) and rows[1].fields == ()


def test_a_nul_character_makes_the_table_damaged() -> None:
    with pytest.raises(ReadError, match="trees.csv has a NUL character in row 1") as error:
        pieces(b"a,b\n1,\x002\n")

    assert error.value.kind == "damaged"


def test_a_field_over_the_limit_is_damaged_and_the_csv_limit_is_restored() -> None:
    before = csv.field_size_limit()

    with pytest.raises(ReadError, match="trees.csv cannot be read as a table: field larger than field limit") as error:
        pieces("a,b\n1," + "x" * 21 + "\n", max_csv_field_chars=20)

    assert error.value.kind == "damaged"
    assert csv.field_size_limit() == before
    assert pieces("a,b\n1," + "x" * 20 + "\n", max_csv_field_chars=20)[1].fields[1] == ("b", "x" * 20)


def test_an_invalid_byte_late_in_a_table_is_an_encoding_error() -> None:
    with pytest.raises(ReadError) as error:
        pieces(b"a,b\n" + b"1,2\n" * 20000 + b"3,\xff\n")

    assert error.value.kind == "encoding"


def test_an_empty_file_has_no_pieces() -> None:
    assert pieces("") == []


def test_the_first_record_of_a_large_gtfs_file_comes_after_at_most_two_sniff_windows() -> None:
    rows = "".join(f"trip{i},08:{i % 60:02}:00,08:{i % 60:02}:30,stop{i},{i}\n" for i in range(40000))
    header = "trip_id,arrival_time,departure_time,stop_id,stop_sequence"
    item = CountingInput(f"{header}\n{rows}".encode(), "stop_times.txt")
    read = TABLE.read(item, DEFAULTS)

    assert next(read).locator == Header()
    assert next(read).fields[0] == ("trip_id", "trip0")
    assert item.size > 10 * DEFAULTS.sniff_bytes
    assert item.read_bytes <= 2 * DEFAULTS.sniff_bytes


@pytest.mark.parametrize("locator, text", [
    (Header(), "reference; made"), (Row(2), "reference: TPO2\nmade: 2019"), (Row(3), None),
    (Key("reference", "TPO2"), "reference: TPO2\nmade: 2019"), (Key("reference", "TPO9"), None),
    (Key("height", "1"), None), (Column("made"), "made"), (Column("height"), None), (Line(1), None)],
    ids=["header", "row", "row-out-of-range", "key", "key-absent", "key-unknown-field", "column", "column-absent",
         "other-form"])
def test_resolve_finds_a_header_row_key_or_column(locator: object, text: str | None) -> None:
    assert TABLE.resolve(given("reference,made\nTPO1,2018\nTPO2,2019\n", "tpo.csv"), locator, DEFAULTS) == text
