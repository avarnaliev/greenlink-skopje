"""The facts of the wide table of the snapshots family (a label column and a column per year, a row of totals, a blank
cell), on invented data."""

from pathlib import Path

import pytest

from snapshots.snapfixtures import FILES, recognize

WIDE_IDS = ("W", "D2")


def facts(rec, kind: str, part: str | None = None) -> list[str]:
    return [fact.sentence for fact in rec.facts_for(kind, part or rec.question.question, None, 8)]


@pytest.fixture
def wide(tmp_path: Path):
    def make(text: str, ids: tuple[str, ...] = WIDE_IDS):
        return recognize(tmp_path, text, ids)[0]
    return make


def test_column_gives_populated_blank_sum_the_totals_row_by_its_label_and_their_difference(wide) -> None:
    found = facts(wide("Totals for 2031 and 2033."), "wide_column")
    assert found[0] == ("Column 2031: 4 of 4 rows hold a value, sum of the cells with a value 140; blank rows: none; "
                        "the row labelled 'Total': 140; difference of 0 (sum minus the row labelled 'Total').")
    assert found[1] == ("Column 2033: 3 of 4 rows hold a value, sum of the cells with a value 160; blank rows: Tue; "
                        "the row labelled 'Total': 150; difference of +10 (sum minus the row labelled 'Total').")


def test_column_leaves_the_row_of_totals_out_of_the_count_and_the_sum(wide) -> None:
    found = facts(wide("Fill count of 2033?"), "wide_column")
    assert found[1] == "Column 2033 has 3 populated cells and 1 blank cells (the row labelled 'Total' is not counted)."


def test_column_without_a_year_takes_every_year_column(wide) -> None:
    found = facts(wide("Fill count per column?"), "wide_column")
    assert [text.split(":")[0] for text in found[:2]] == ["Column 2031", "Column 2033"]


def test_column_without_a_row_of_totals_says_so(tmp_path: Path) -> None:
    plain = FILES | {"W": ("weekly.csv", ",2031,2033\nMon,10,20\nTue,30,\n")}
    rec = recognize(tmp_path, "Fill count of 2033?", WIDE_IDS, plain)[0]
    assert facts(rec, "wide_column")[0] == ("Column 2033: 1 of 2 rows hold a value, sum of the cells with a value 20; blank "
                                       "rows: Tue; a row of totals: there is no row whose label starts with 'total'.")


def test_peak_names_every_row_of_a_tie_and_never_the_row_of_totals(wide) -> None:
    found = facts(wide("Largest entry per column, 2031 and 2033."), "wide_column")
    assert found == ["In column 2031, the highest populated cell (the row labelled 'Total' left out) is in the row "
                     "Wed, Thu (tied), with the value 50.",
                     "In column 2033, the highest populated cell (the row labelled 'Total' left out) is in the row "
                     "Wed, Thu (tied), with the value 70."]


def test_peak_lowest_is_the_other_end_and_skips_the_blank_cell(wide) -> None:
    found = facts(wide("Smallest entry in 2033."), "wide_column")
    assert found == ["In column 2033, the lowest populated cell (the row labelled 'Total' left out) is in the row Mon, "
                     "with the value 20."]


def test_range_sums_the_rows_between_two_labels_and_the_change_is_exactly_zero(wide) -> None:
    found = facts(wide("Mon through Wed in 2031 and 2033."), "wide_column")
    assert found == ["Column 2031: the sum of the rows Mon to Wed is 90, from 3 populated cells.",
                     "Column 2033: the sum of the rows Mon to Wed is 90, from 2 populated cells (1 blank).",
                     "Percentage change of that sum from column 2031 to column 2033: 0.00% of the earlier column."]


def test_range_joined_by_to_gives_the_change_from_the_earlier_column(wide) -> None:
    found = facts(wide("Wed to Thu for 2033 and 2031."), "wide_column")
    assert found[0] == "Column 2033: the sum of the rows Wed to Thu is 140, from 2 populated cells."
    assert found[-1] == "Percentage change of that sum from column 2031 to column 2033: +40.00% of the earlier column."


def test_a_range_is_summed_in_the_table_that_holds_its_labels(wide) -> None:
    found = facts(wide("Alpha through Gamma for 2031 and 2033.", ("W", "X", "D2")), "wide_column")
    assert found[0] == "Column 2031: the sum of the rows Alpha to Gamma is 9, from 3 populated cells."
    assert found[-1] == "Percentage change of that sum from column 2031 to column 2033: +33.33% of the earlier column."


def test_blank_lists_the_rows_with_an_empty_cell_of_the_year_column(wide) -> None:
    found = facts(wide("Blank cells in 2033?"), "blank")
    assert found == ["Column 2033 has 1 blank cells (an empty cell is not zero), in the rows: Tue."]


def test_units_of_a_wide_table_come_from_its_headers(wide) -> None:
    found = facts(wide("Units of the 2033 numbers?"), "column_meaning")
    assert found[0] == 'The header "2033" holds no unit-like token (no measurement unit, no letters-and-digits token, no "/").'
    assert found[1] == 'The header "(empty)" holds no unit-like token (no measurement unit, no letters-and-digits token, no "/").'


def test_requested_year_column_comes_first_even_when_another_year_is_mentioned_earlier(wide) -> None:
    # A background sentence names 2031, while the question asks about the 2033 column.
    rec1 = wide("Notes mention 2031 as a baseline. Check the 2033 column total.")
    got1 = rec1.facts_for("wide_column", rec1.question.question, None, 5)
    assert got1[0].sentence.startswith("Column 2033:")
    assert "160" in got1[0].keys and "3" in got1[0].keys
    # Without the word "column", a year in the question sentence comes before a year in a declarative prefix.
    rec2 = wide("Records started in 2031. What is the 2033 sum?")
    got2 = rec2.facts_for("wide_column", rec2.question.question, None, 5)
    assert got2[0].sentence.startswith("Column 2033:")
    # A year explicitly named as a column still leads over a comparison year in a later question sentence.
    rec3 = wide("The 2033 column has gaps. How many rows are blank compared with 2031?")
    got3 = rec3.facts_for("wide_column", rec3.question.question, None, 5)
    assert got3[0].sentence.startswith("Column 2033:")


def test_wide_table_facts_populate_literal_keys_up_to_four(wide) -> None:
    cases = [
        ("wide_column", "Fill count of 2033?", ("160", "3")),
        ("wide_column", "Smallest entry in 2033.", ("Mon", "20")),
        ("wide_column", "Mon through Wed in 2031 and 2033.", ("90",)),
        ("blank", "Blank cells in 2033?", ("1", "Tue")),
        ("column_meaning", "Before a conversion, which unit applies to 2033?", ("no unit-like token",)),
    ]
    for kind, text, expected_subset in cases:
        rec = wide(text)
        got = rec.facts_for(kind, text, None, 5)
        assert got and got[0].keys, (kind, text)
        for item in got:
            assert len(item.keys) <= 4
            assert all(key in item.sentence for key in item.keys)
        for expected in expected_subset:
            assert expected in got[0].keys, (kind, expected, got[0].keys)


def test_wide_column_and_blank_keys_include_first_and_last_blank_row_labels(tmp_path: Path) -> None:
    gapped = FILES | {"W": ("weekly.csv", ",2031,2033\nMon,10,20\nTue,20,\nWed,30,\nThu,40,\nFri,50,\nTotal,150,\n")}
    rec = recognize(tmp_path, "How many rows are populated and which are blank in 2033?", WIDE_IDS, gapped)[0]
    col_fact = rec.facts_for("wide_column", rec.question.question, None, 5)[0]
    assert col_fact.keys == ("20", "1", "Tue", "Fri")
    blank_fact = rec.facts_for("blank", rec.question.question, None, 5)[0]
    assert blank_fact.keys == ("4", "Tue", "Wed", "Fri")
