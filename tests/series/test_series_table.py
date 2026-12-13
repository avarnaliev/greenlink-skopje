import pytest

from genai_skopje.series.table import Column, Row, Table, century_of, period_key


def test_long_label():
    assert period_key("2031/2032") == (2031, 2032)


def test_long_label_with_dash_and_spaces():
    assert period_key(" 2031 - 2032 ") == (2031, 2032)


def test_short_label_defaults_to_2000():
    assert period_key("31/32") == (2031, 2032)


def test_short_label_uses_given_century():
    assert period_key("31/32", 1900) == (1931, 1932)


def test_short_label_across_a_century_boundary():
    assert period_key("99/00", 1800) == (1899, 1900)


def test_mixed_long_and_short_label():
    assert period_key("2031/32") == (2031, 2032)


@pytest.mark.parametrize("text", ["Total", "", "20311", "203", "2031/2033", "31/33", "2031/20", "a/b", "12345/12346"])
def test_non_labels_and_non_consecutive_pairs_are_none(text):
    assert period_key(text) is None


def test_century_of_takes_first_long_label():
    assert century_of(["31/32", "1931/1932", "2031/2032"]) == 1900


def test_century_of_default():
    assert century_of(["31/32", "Total"]) == 2000


def test_century_of_makes_short_labels_match_long_ones():
    labels = ["1931/1932", "32/33"]
    assert period_key(labels[1], century_of(labels)) == (1932, 1933)


def test_types_are_frozen():
    col = Column(1, "B", "Widget output (MWh) shipped", False, "MWh")
    with pytest.raises(AttributeError):
        col.title = "x"
    row = Row("2031/2032", 2, (None, 1.0))
    table = Table("k", ("alpha",), "S", (col,), (row,), "A1:B2", 2)
    assert table.rows[0].values[1] == 1.0


@pytest.mark.parametrize("text,key", [("2031", (2031, 2031)), (" 2045 ", (2045, 2045))])
def test_a_plain_calendar_year_is_its_own_key(text, key):
    assert period_key(text) == key
