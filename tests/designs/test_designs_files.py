"""The files kind: the workbook against its CSV copy, joined by the feature settings."""

from pathlib import Path

from genai_skopje.designs.files_facts import differs, join
from genai_skopje.designs.load import find_design
from genai_skopje.designs.provider import DesignsProvider
from genai_skopje.designs.words import words
from designs.designsfixtures import (csv_text, design_sources, facts, question, recognize, sentences, settings, workbook,
                                     write)

OVERVIEW = ("Comparing sheet Runs of Test_Runs.xlsx (10 rows) with Test_Runs.csv (10 rows), joined by the 4 feature "
            "variables F1, F2, F3, F4: 10 distinct settings in the first and 10 in the second, 0 duplicate rows in the "
            "first and 0 in the second, 10 settings in both; cells with any gap, per target: R1: 0, "
            "R2: 1.")


def test_the_cells_that_differ_between_the_files(tmp_path: Path) -> None:
    for text in ("Do the workbook and the CSV copy differ, and in which cells?",
                 "Are the two files identical, and which target values disagree?"):
        _, rec = recognize(tmp_path, text)
        assert rec.sure_kinds(text)[0] == "files"
        found = facts(rec, "files", text)
        assert found[0].sentence == OVERVIEW
        assert found[0].keys == ("10", "R1: 0", "R2: 1")
        assert found[1].sentence == ("Target R2 (Purity Score): cells with any gap between sheet Runs of "
                                     "Test_Runs.xlsx and Test_Runs.csv: 1 of 10 settings (row 8 9.5 against CSV data "
                                     "record 6 (file line 7) 9.505); the first differs by -0.005.")
        assert found[1].keys == ("1", "8", "9.5", "9.505")
        assert len(found) == 2


def test_the_stored_value_of_a_named_cell_and_the_matching_copy_row(tmp_path: Path) -> None:
    text = "In the workbook, what does cell F8 hold, and what does the CSV copy hold for the same setting?"
    _, rec = recognize(tmp_path, text)
    first = facts(rec, "files", text)[0]
    assert first.sentence == ("In sheet Runs of Test_Runs.xlsx the cell F8 (row 8, R2 (Purity Score)) holds 9.5; the row of "
                              "Test_Runs.csv with the same setting of the feature variables is CSV data record 6 (file line 7) and holds "
                              "9.505; they are 0.005 apart (the workbook value is lower).")
    assert first.keys == ("F8", "9.5", "9.505", "0.005")
    assert [ref.field.split("\x1f")[0] for ref in first.refs] == ["cell", ""]
    assert first.refs[0].field.endswith("\x1fF8")
    assert first.refs[1].row == 6


def test_a_row_and_a_variable_name_a_cell_and_the_native_precision_is_kept(tmp_path: Path) -> None:
    text = "For row 5, what is the yield rate in the workbook, and what does the CSV hold? Round to four decimals."
    _, rec = recognize(tmp_path, text)
    first = facts(rec, "files", text)[0]
    # the workbook cell is stored as 2.4049999999999998 and shows 2.405; four decimals asked, three in the operands
    assert first.keys == ("E5", "2.405", "2.405", "0.0000")
    assert "holds 2.405" in first.sentence
    assert first.sentence.endswith("they are 0.0000 apart (they are equal).")


def test_a_difference_keeps_the_decimals_of_the_more_precise_operand(tmp_path: Path) -> None:
    text = "Compare cell F8 with the CSV copy, rounding to one decimal."
    _, rec = recognize(tmp_path, text)
    assert facts(rec, "files", text)[0].keys == ("F8", "9.5", "9.505", "0.005")


def test_a_tolerance_leaves_out_the_small_differences(tmp_path: Path) -> None:
    text = "Which cells differ between the files by more than 0.005?"
    _, rec = recognize(tmp_path, text)
    found = facts(rec, "files", text)
    # the difference is exactly the tolerance, so it is not more than it
    assert found[0].sentence.endswith("cells with a gap above 0.005, per target: R1: 0, R2: 0.")
    assert len(found) == 1
    loose = "Which cells differ between the files by more than 0.004?"
    _, again = recognize(tmp_path, loose)
    assert facts(again, "files", loose)[0].keys == ("10", "R1: 0", "R2: 1")


def test_duplicates_and_settings_missing_from_the_copy(tmp_path: Path) -> None:
    rows = [[0, 1, 5, 7, 1.5, 2.5], [0, 1, 5, 7, 1.6, 2.5], [10, 1, 5, 7, 1.5, 2.5], [20, 1, 5, 7, 1.5, 2.5]]
    other = [[0, 1, 5, 7, 1.5, 2.5], [10, 1, 5, 7, 1.5, 2.5], [10, 2, 5, 7, 1.5, 2.5]]
    sources = design_sources(tmp_path, book=False, extra=False)
    sources["D3"] = write(tmp_path, "D3", "Test_First.csv", csv_text(rows, plain=True).encode())
    sources["D5"] = write(tmp_path, "D5", "Test_Second.csv", csv_text(other, plain=True).encode())
    text = "Are there duplicates, and do the two files match?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    found = facts(rec, "files", text)
    assert found[0].sentence == (
        "Comparing Test_First.csv (4 rows) with Test_Second.csv (3 rows), joined by the 4 feature variables F1, F2, F3, F4: "
        "3 distinct settings in the first and 3 in the second, 1 duplicate row in the first and 0 in the second, 2 settings "
        "in both; cells with any gap, per target: R1: 0, R2: 0.")
    assert found[0].keys == ("2", "R1: 0", "R2: 0")


def test_a_named_cell_whose_setting_is_not_in_the_copy_and_a_cell_outside_the_table(tmp_path: Path) -> None:
    rows = [[0, 1, 5, 7, 1.5, 2.5], [20, 2, 5, 7, 1.5, 2.5]]
    sources = design_sources(tmp_path, copy=False, extra=False)
    sources["D3"] = write(tmp_path, "D3", "Test_Runs.csv", csv_text(rows[:1], plain=True).encode())
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", workbook(rows, raw=False))
    text = "What do the workbook cell E4 and the copy say? And cell E99 and cell H4, differing?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    found = sentences(rec, "files", text)
    assert found[0] == ("In sheet Runs of Test_Runs.xlsx the cell E4 (row 4, R1 (Yield Rate)) holds 1.5; no row of "
                        "Test_Runs.csv has the same setting of the 4 feature variables.")
    assert not any("E99" in item for item in found)
    assert not any("H4" in item for item in found)


def test_a_blank_against_a_value_is_a_difference(tmp_path: Path) -> None:
    assert differs(None, 1.0, 0.0)
    assert differs(1.0, None, 0.5)
    assert not differs(None, None, 0.0)
    assert differs(1.0, 1.1, 0.0)
    assert not differs(1.0, 1.0, 0.0)
    assert not differs(1.0, 1.5, 0.5)
    assert differs(1.0, 1.6, 0.5)
    sources = design_sources(tmp_path, extra=False)
    design = find_design(question(sources), sources, tmp_path, settings().readers, words())
    assert join(design, design.primary, design.copies[0], 0.0).matched == 10
    csv_only = {"D1": sources["D1"], "D3": sources["D3"]}
    one = find_design(question(csv_only), csv_only, tmp_path, settings().readers, words())
    assert join(design, one.primary, one.primary, 0.0).differences == ()
    no_features = {"D1": sources["D1"], "D3": write(tmp_path, "D3", "Only.csv", b"R1,R2\n1,2\n")}
    bare = find_design(question(no_features), no_features, tmp_path, settings().readers, words())
    assert join(design, design.primary, bare.primary, 0.0) is None
    blank = {"D1": sources["D1"], "D3": write(tmp_path, "D3", "Blank.csv", b"F1,F2,F3,F4,R1,R2\n0,1,5,7,,2.5\n")}
    gap = find_design(question(blank), blank, tmp_path, settings().readers, words())
    assert [item.second_text for item in join(design, one.primary, gap.primary, 0.0).differences][:1] == ["blank"]


def test_a_single_file_has_nothing_to_compare(tmp_path: Path) -> None:
    text = "Do the files differ?"
    _, rec = recognize(tmp_path, text, copy=False)
    assert facts(rec, "files", text) == []
    assert "files" not in rec.sure_kinds(text)
    _, rec = recognize(tmp_path, text, book=False)
    assert facts(rec, "files", text) == []


def test_a_named_cell_against_a_blank_has_no_distance(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    sources["D3"] = write(tmp_path, "D3", "Test_Runs.csv", b"F1,F2,F3,F4,R1,R2\n0,1,5,7,,2.5\n")
    text = "What do the workbook cell E3 and the CSV copy hold?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    first = facts(rec, "files", text)[0]
    assert first.sentence.endswith("is CSV data record 1 (file line 2) and holds blank.")
    assert first.keys == ("E3", "2.5", "blank")
