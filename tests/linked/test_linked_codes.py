import pytest

from genai_skopje.gtfs.facts import UNITS
from genai_skopje.linked.codes import LINKED_TOPICS, LINKED_UNITS, canonical_code, column_of


@pytest.mark.parametrize("raw, expected", [
    ("1", "1"), ("01", "1"), ("001", "1"), (" 1 ", "1"), ("1.0", "1"), ("1.000", "1"), ("+1", "1"), ("-01", "-1"),
    ("0", "0"), ("00", "0"), ("-0", "0"), ("10", "10"), ("100.0", "100"),
    (1, "1"), (0, "0"), (-3, "-3"), (1.0, "1"), (7.0, "7"), (-2.0, "-2"),
])
def test_integer_valued_numbers_become_plain_integers(raw, expected):
    assert canonical_code(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("1.5", "1.5"), ("1.50", "1.50"), (1.5, "1.5"), (0.1, "0.1"), ("A", "A"), ("a1", "a1"), (" ab c ", "ab c"),
    ("1e0", "1e0"), ("1.", "1."), ("", ""), ("   ", ""), ("-", "-"), ("1 2", "1 2"), ("\u0661", "\u0661"),
])
def test_other_text_keeps_its_stripped_form(raw, expected):
    assert canonical_code(raw) == expected


def test_none_is_empty():
    assert canonical_code(None) == ""


def test_table_code_and_codebook_code_meet():
    assert canonical_code("03") == canonical_code(3) == canonical_code("3.0") == "3"


def test_column_of_ignores_case_and_surrounding_blanks():
    columns = {"sub_no": ["1", "2"], "kind": ["a", "b"]}
    assert column_of(columns, " Sub_No ") == ["1", "2"]
    assert column_of(columns, "KIND") == ["a", "b"]


def test_column_of_missing_is_none():
    assert column_of({"kind": ["a"]}, "age") is None
    assert column_of({}, "kind") is None
    assert column_of({"kind": ["a"]}, "") is None


def test_column_of_finds_a_column_whose_key_is_not_normalised():
    assert column_of({" Kind ": ["a"]}, "kind") == ["a"]


def test_the_shared_names_are_unique_and_the_units_extend_the_gtfs_units():
    assert len(set(LINKED_TOPICS)) == len(LINKED_TOPICS) and len(set(LINKED_UNITS)) == len(LINKED_UNITS)
    assert {"codebook", "term", "link", "count", "date"} <= set(LINKED_TOPICS)
    # The units a fact of this family may carry beyond the GTFS ones; the others must be GTFS units.
    assert set(LINKED_UNITS) - set(UNITS) == {"share", "sum", "years"}
