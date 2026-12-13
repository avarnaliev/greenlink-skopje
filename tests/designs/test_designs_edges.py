"""The corners of the readers, the number formats, the row helpers and the facts: shapes of input that the main tests of the
invented design do not reach."""

import io
import zipfile
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from genai_skopje.designs import render, rows
from genai_skopje.designs.entities import mentions
from genai_skopje.designs.kinds import KINDS
from genai_skopje.designs.load import find_design
from genai_skopje.designs.provider import DesignsProvider
from genai_skopje.designs.words import words
from genai_skopje.families.provider import NotRecognized
from designs.designsfixtures import (design_rows, design_sources, facts, js, question, recognize, runs_cells, settings,
                                     write, xlsx_bytes)

import pytest

W = words()
CATALOGUE = {"variables": [{"name": "A1", "role": "Feature", "description": "Pressure at P2"},
                           {"name": "P2", "role": "Feature", "description": "Probe Two"},
                           {"name": "T", "role": "Target", "description": "Output"}],
             "row_total": None, "has_gaps": True, "is_open": False, "notes": ["A long note about the pressure that is surely longer than eighty characters "
                                              "so that it is kept as a text of the catalogue."]}


def csv_design(tmp_path: Path, text: str = "A1,P2,T\n1,2,3\n"):
    sources = {"D1": write(tmp_path, "D1", "V.json", js(CATALOGUE)), "D2": write(tmp_path, "D2", "V.csv", text.encode())}
    return sources, DesignsProvider().recognize(question(sources), sources, tmp_path, [], settings())


def test_a_description_that_contains_another_name_and_the_texts_in_a_list(tmp_path: Path) -> None:
    _, rec = csv_design(tmp_path)
    assert mentions(rec.design, "the pressure at P2 is high", W).variables == ("A1",)
    assert mentions(rec.design, "P2 alone", W).variables == ("P2",)
    assert [item.pointer for item in rec.design.catalogue.texts] == [("notes", "0")]
    assert [item.pointer for item in rec.design.catalogue.fields] == [("row_total",), ("has_gaps",), ("is_open",)]
    text = "What is the row count?"
    found = facts(rec, "catalogue", text)
    assert found[0].sentence == "The data-set field row_total of the catalogue is not given."
    assert facts(rec, "catalogue", "Are there gaps?")[0].sentence == "The data-set field has_gaps of the catalogue is yes."
    assert facts(rec, "catalogue", "Is it open?")[0].keys == ("no",)


def test_expressions_with_odd_brackets_and_repeated_variables(tmp_path: Path) -> None:
    _, rec = recognize(tmp_path)
    design = rec.design

    def identities(text):
        return [item.expression.text for item in mentions(design, text, W).identities]

    assert identities("F4 = F3 + 2) and") == ["x0+2"]
    assert identities("F4 = F3 + round(") == ["x0"]
    assert identities("F4 = F3 + F3") == ["x0+x0"]
    assert mentions(design, "(1 + 2) = F1 and 3 = F2", W).identities == ()
    found = mentions(design, "the panel angle = F2 + 1", W)
    assert found.definitions == ()
    assert found.identities == ()
    twice = mentions(design, "R1 with F1 = 20, and later F1 = 0", W)
    assert [(item.variable, item.first, item.second) for item in twice.pairs] == [("F1", 20.0, 0.0)]


def test_a_named_row_that_the_table_does_not_have_or_that_is_named_twice(tmp_path: Path) -> None:
    text = "In the workbook, what does cell E5 hold in row 5 for the yield rate, and what for row 99 and the yield rate?"
    _, rec = recognize(tmp_path, text)
    found = facts(rec, "files", text)
    named = [item for item in found if item.name == "files named cell"]
    assert [item.keys[0] for item in named] == ["E5"]


def test_a_copy_without_the_feature_variables_cannot_be_joined(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, extra=False)
    sources["D3"] = write(tmp_path, "D3", "Test_Runs.csv", b"R1,R2\n1,2\n")
    text = "Do the files differ?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    assert facts(rec, "files", text) == []


def test_a_header_that_is_not_text_does_not_qualify(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    cells = {(2, 1): 5.0, (2, 2): "R1", (3, 1): 1.0, (3, 2): 2.0}
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes([("Runs", cells, None)]))
    with pytest.raises(NotRecognized) as error:
        find_design(question(sources), sources, tmp_path, settings().readers, W)
    assert error.value.code == "no_design_table"


def _patched(data: bytes, old: str, new: str) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(out, "w") as target:
        for item in source.namelist():
            target.writestr(item, source.read(item).decode().replace(old, new).encode())
    return out.getvalue()


def test_an_unreadable_declared_extent_and_styled_cells_without_a_reference(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    book = _patched(xlsx_bytes([("Runs", runs_cells(design_rows(), raw=False), "A1:J40")]), 'ref="A1:J40"', 'ref="oops"')
    book = _patched(book, '<c r="G2" s="1"/>', '<c s="1"/>')
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", book)
    design = find_design(question(sources), sources, tmp_path, settings().readers, W)
    layout = design.sheets[0]
    assert (layout.dimension, layout.dimension_text) == (None, "oops")
    text = "What is the extent of the sheet?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    assert facts(rec, "layout", text)[0].sentence.startswith("Sheet Runs declares the extent oops;")


def test_too_many_formatted_cells_make_the_workbook_too_big(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    spare = {(row, 1): None for row in range(1, 101)}
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes(
        [("Runs", runs_cells(design_rows(), raw=False), "A1:J40"), ("Spare", spare, None)]))
    small = replace(W, max_cells=70)
    with pytest.raises(NotRecognized) as error:
        find_design(question(sources), sources, tmp_path, settings().readers, small)
    assert error.value.code == "too_big"
    assert find_design(question(sources), sources, tmp_path, settings().readers, replace(W, max_cells=200)).primary.sheet == "Runs"


def test_a_json_over_the_reader_limit_and_a_source_of_another_kind(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, extra=False)
    readers = replace(settings().readers, max_json_bytes=10)
    with pytest.raises(NotRecognized) as error:
        find_design(question(sources), sources, tmp_path, readers, W)
    assert error.value.code == "too_big"
    sources["D5"] = write(tmp_path, "D5", "Picture.pdf", b"%PDF-1.4")
    assert find_design(question(sources), sources, tmp_path, settings().readers, W).catalogue.key == "D1"


def test_when_two_sheets_are_named_the_longest_name_is_the_one(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    sheets = [("Alt", runs_cells(design_rows(), raw=False), None), ("Alt Two", runs_cells(design_rows()[:3], raw=False), None)]
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes(sheets))
    context = "Use the sheet Alt Two."
    design = find_design(question(sources, context=context), sources, tmp_path, settings().readers, W)
    assert design.primary.sheet == "Alt Two"


def test_a_variable_with_no_value_has_no_distinct_values_and_no_pairs(tmp_path: Path) -> None:
    _, rec = csv_design(tmp_path, "A1,P2,T\n,1,2\n,2,3\n")
    for text in ("How many distinct values does A1 take?", "Does A1 = 1 occur only with P2 = 1?"):
        found = [item.name for item in facts(rec, "structure", text)]
        assert "structure distinct A1" not in found
        assert not any(item.startswith("structure pair A1") for item in found)
    assert "structure distinct P2" in [item.name for item in facts(rec, "structure", "How many distinct values does P2 take?")]


def test_a_blank_line_of_the_guide_is_no_sentence(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, extra=False)
    sources["D4"] = write(tmp_path, "D4", "Test_Guide.txt", b"First rule here.\n\n   \nSecond rule there.\n")
    text = "What is the second rule?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    found = facts(rec, "guide_notes", text)
    assert found[0].sentence.endswith("line 4) says: Second rule there.")
    assert [(item.refs[0].row) for item in found if "line" in item.refs[0].field] == [4, 1]


def test_the_menu_is_the_provider_s_kinds(tmp_path: Path) -> None:
    _, rec = recognize(tmp_path)
    assert tuple(rec.kinds()) == KINDS


def test_number_formats() -> None:
    assert render.fixed(2.5, 3) == "2.500"
    assert render.fixed(-0.0004, 2) == "0.00"
    assert render.fixed(Decimal("2.345"), 2) == "2.35"
    assert render.percent(0.125, 1) == "12.5%"
    assert render.percent(1, 0) == "100%"
    assert render.decimals_of("2.405") == 3
    assert render.decimals_of("2,40") == 2
    assert render.decimals_of("1e-3") == 3
    assert render.decimals_of("12") == 0
    assert render.decimals_of("1E+3") == 0
    assert render.decimals_of("abc") == 0
    assert render.difference("9.5", "9.505", None) == "-0.005"
    assert render.difference("9.5", "9.5", 4) == "0.0000"
    assert render.difference("2,5", "2.25", None) == "0.25"
    assert render.difference("x", "1", None) == ""
    assert render.native(2.4049999999999998) == "2.405"
    assert render.native(3.0) == "3"
    assert render.listing(["a", "b", "c"], 3) == "a, b, c"
    assert render.listing(["a", "b", "c"], 2) == "a, b and 1 more"
    assert render.plural(1, "row") == "1 row"
    assert render.plural(2, "row") == "2 rows"
    assert render.plural(2, "box", "boxes") == "2 boxes"
    assert render.span_text([7, 8, 9, 12, 14, 15], str) == "7 to 9, 12, 14 to 15"
    assert render.span_text([], str) == ""
    assert render.span_text([3, 5], str) == "3, 5"


def test_row_helpers(tmp_path: Path) -> None:
    _, rec = recognize(tmp_path)
    table = rec.design.primary
    row = table.rows[0]
    assert rows.value_of(table, row, "F1") == 0.0
    assert rows.value_of(table, row, "nope") is None
    assert rows.text_of(table, row, "R1") == "2.5"
    assert rows.text_of(table, row, "nope") == ""
    assert rows.distinct(table, table.rows, "nope") == []
    assert rows.distinct(table, table.rows, "F2") == [1.0, 2.0]
    comparators = mentions(rec.design, "F1 at least 10 and F3 = 5", W)
    both = [*comparators.comparators, *comparators.conditions]
    assert [item.number for item in rows.select(table, both)] == [7, 9, 11]
    assert len(rows.select(table)) == 10
    assert rows.meets(table, row, comparators.conditions[0]) is True
    assert rows.meets(table, row, replace(comparators.conditions[0], variable="nope")) is False
    groups = rows.group_by(table, table.rows, ["F2"])
    assert sorted(groups) == [(1.0,), (2.0,)]
    assert len(groups[(1.0,)]) == 6
