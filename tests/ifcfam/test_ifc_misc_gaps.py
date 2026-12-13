"""Unusual input of the smaller parts of the IFC family (K11, 1.12.2026): the STEP reader, plane geometry, the
workbook, the mentions, the menu and the provider. Invented data, a few lines each."""

from dataclasses import replace
from pathlib import Path

import pytest
from ifcfixtures import CONTEXT, recognize, setup
from ifcmini import FOOTER, HEADER, METRES, model_of, storey_line, write_workbook

from genai_skopje.answering.config import load_run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.ifcfam.book import Book, BookRow, Requirement, read_book
from genai_skopje.ifcfam.entities import Rules, extract_mentions
from genai_skopje.ifcfam.geometry import frame_of, polygons_distance, segment_distance, union_area
from genai_skopje.ifcfam.menu import _book_has_number, facts_of_kind
from genai_skopje.ifcfam.provider import IfcProvider, _workbook_terms
from genai_skopje.ifcfam.step import StepError, parse_step

_CFG = load_run_settings().answering
_NEUTRAL = "Tell me about this model."


# ---------------------------------------------------------------- the STEP reader

def test_a_text_without_a_data_section_is_not_a_model() -> None:
    with pytest.raises(StepError, match="no DATA section"):
        parse_step("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n")


def test_comments_are_left_out_of_the_data() -> None:
    text = HEADER + "/* a note; #9=IFCWALL() */\n#1=IFCLABELHOLDER('a'); /* another */\n" + FOOTER
    assert list(parse_step(text).entities) == [1]


def test_a_file_description_that_cannot_be_read_or_is_missing_gives_no_texts() -> None:
    broken = "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(@);\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
    assert parse_step(broken + "#1=IFCLABELHOLDER('a');\n" + FOOTER).description == ()
    absent = "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
    assert parse_step(absent + "#1=IFCLABELHOLDER('a');\n" + FOOTER).description == ()
    assert parse_step(HEADER + "#1=IFCLABELHOLDER('a');\n" + FOOTER).description == ("View A",)


# ---------------------------------------------------------------- plane geometry

def test_an_axis_of_zero_length_is_refused() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        frame_of((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), None)


def test_a_repeated_point_adds_no_edge_and_a_hair_thin_slab_adds_no_area() -> None:
    repeated = ((0.0, 0.0), (2.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))
    assert union_area([(repeated,)]) == pytest.approx(4.0)
    hair = ((0.0, 0.0), (2.0, 0.0), (2.00000000001, 2.0), (0.0, 2.0))
    assert union_area([(hair,)]) == pytest.approx(4.0)


def test_crossing_shapes_have_no_distance_and_an_empty_shape_has_none_to_measure() -> None:
    bar = ((0.0, 4.0), (10.0, 4.0), (10.0, 6.0), (0.0, 6.0))
    post = ((4.0, 0.0), (6.0, 0.0), (6.0, 10.0), (4.0, 10.0))
    assert polygons_distance([(bar,)], [(post,)]) == 0.0
    assert segment_distance(((0.0, 0.0), (2.0, 2.0)), ((0.0, 2.0), (2.0, 0.0))) == 0.0
    with pytest.raises(ValueError, match="no edges"):
        polygons_distance([], [(bar,)])


# ---------------------------------------------------------------- the workbook

def test_a_requirement_without_the_asked_header_has_an_empty_field() -> None:
    row = Requirement("S", 2, "Room_Area", "A", (("Note", "x"),))
    assert row.field("limit") == "" and row.field("note") == "x"


def test_a_row_of_a_requirement_without_a_header_row_above_has_no_fields() -> None:
    book = Book((BookRow("S", 1, (("A", "Room_Area"), ("B", "15"))),))
    [req] = book.requirements(["Room_Area"])
    assert req.fields == () and book.sheets() == ["S"]
    assert Book((BookRow("S", 1, ()), BookRow("T", 1, ()), BookRow("S", 2, ()))).sheets() == ["S", "T"]


def test_cells_of_only_white_space_are_not_read(tmp_path: Path) -> None:
    path = tmp_path / "reqs.xlsx"
    write_workbook(path, [["Property", "Type"], ["   ", "   "], ["Room_Area", " "], ["Room_Use", "IfcLabel"]])
    book = read_book(path, load_run_settings().readers)
    assert [(row.row, row.cells) for row in book.rows] == [
        (1, (("A", "Property"), ("B", "Type"))), (3, (("A", "Room_Area"),)), (4, (("A", "Room_Use"), ("B", "IfcLabel")))]


# ---------------------------------------------------------------- the mentions

def test_a_storey_without_a_name_is_not_mentioned() -> None:
    model = model_of(*METRES, storey_line(30, None, 0.0), storey_line(31, "Lv", 0.0))
    found = extract_mentions("The storey Lv, and the other one.", model, (), Rules(), _CFG, None)
    assert found.storeys == (31,) and found.flats == ()


# ---------------------------------------------------------------- the menu

def _rec(tmp_path: Path, question: str = _NEUTRAL):
    _, sources, settings = setup(tmp_path)
    return recognize(tmp_path, sources, settings, question)


def test_a_number_is_a_workbook_value_only_when_a_field_holds_it(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _book_has_number(rec.model, rec.book, [15.0])
    assert not _book_has_number(rec.model, rec.book, [99.0])
    assert not _book_has_number(rec.model, rec.book, [])
    assert not _book_has_number(rec.model, None, [15.0])


def test_with_a_number_that_the_workbook_does_not_hold_the_natural_order_stays(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    names = [f.name for f in rec.facts_for("requirements", "Workbook entry 99 for lobby 901.", lambda *a, **k: None, 8)]
    assert names[0] != "workbook example value and recorded value of 901"


def test_every_fact_for_every_space_of_a_rate_stays_with_the_charge_rule(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    names = [f.name for f in rec.facts_for("plan_geometry", "Charge €5 per m² on rooms A-1 and A-2.", lambda *a, **k: None, 8)]
    assert names[:2] == ["charge at rate for A-1", "charge at rate for A-2"]


def test_a_kind_the_menu_does_not_know_gives_no_facts(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert rec.facts_for("nothing", "Room A-1.", lambda *a, **k: None, 8) == []
    assert facts_of_kind(rec.model, rec.book, rec.found, rec.rules, _CFG, "nothing", "Room A-1.", 8) == []


def test_the_fallback_list_takes_the_kinds_of_the_question_or_the_inventory_and_the_schema(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    fallback = rec.facts(lambda *a, **k: None)
    assert {fact.topic for fact in fallback} == {"inventory", "model_info"}
    sure = _rec(tmp_path, "Count the flagged ones.")
    assert {fact.topic for fact in sure.facts(lambda *a, **k: None)} == {"flags", "inventory"}


# ---------------------------------------------------------------- the provider

def _question(ids: tuple[str, ...]) -> Question:
    return Question("SYN-1", "syn-case", "buildings", _NEUTRAL, CONTEXT, ids)


def _source(sid: str, file: str) -> Source:
    return Source(sid, file, "test", file, "Org", "MIT", 100, "0" * 64)


def test_workbook_terms_leave_out_a_long_value(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    book = Book((BookRow("S", 1, (("A", "Property"), ("B", "Note"))),
                 BookRow("S", 2, (("A", "Room_Area"), ("B", "x" * 41))),
                 BookRow("S", 3, (("A", "Room_Use"), ("B", "x" * 40)))))
    assert _workbook_terms(rec.model, book) == ("Room_Area", "Room_Use", "x" * 40)
    assert _workbook_terms(rec.model, None) == ()


def test_a_question_without_an_ifc_source_is_not_for_this_family(tmp_path: Path) -> None:
    _, sources, settings = setup(tmp_path)
    assert IfcProvider().recognize(_question(("SRC_XLS",)), sources, tmp_path, (), settings) is None
    assert IfcProvider().recognize(_question(("GONE",)), sources, tmp_path, (), settings) is None


def test_only_the_first_ifc_source_counts_and_other_files_are_passed_over(tmp_path: Path) -> None:
    _, sources, settings = setup(tmp_path)
    sources = {**sources, "SRC_TXT": _source("SRC_TXT", "sources/notes.txt"),
               "SRC_IFC2": _source("SRC_IFC2", "sources/SRC_IFC__other.ifc")}
    rec = IfcProvider().recognize(_question(("GONE", "SRC_TXT", "SRC_IFC", "SRC_IFC2")), sources, tmp_path, (), settings)
    assert rec is not None and rec.ifc_source.source_id == "SRC_IFC"


def test_a_model_without_spaces_and_storeys_is_empty(tmp_path: Path) -> None:
    _, sources, settings = setup(tmp_path)
    path = tmp_path / "sources" / "SRC_IFC__model.ifc"
    path.write_text(HEADER + "#1=IFCPROJECT('a',$,'P',$,$,$,$,$,$);\n" + FOOTER, encoding="utf-8")
    with pytest.raises(NotRecognized) as raised:
        IfcProvider().recognize(_question(("SRC_IFC",)), sources, tmp_path, (), settings)
    assert raised.value.code == "ifc_empty"


def test_a_fact_is_located_in_the_model_or_the_workbook_and_nowhere_else(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert rec.locate(RowRef("ifc", 60, "Body")) == (rec.ifc_source, "entity #60")
    assert rec.locate(RowRef("ifc", None, "header")) == (rec.ifc_source, "header")
    assert rec.locate(RowRef("book", 2, "Bldg_Room")) == (rec.book_source, "Bldg_Room row 2")
    assert rec.locate(RowRef("book", 2, "A|B")) is None
    assert rec.locate(RowRef("book", None, "Bldg_Room")) is None
    assert rec.locate(RowRef("book", 2, "")) is None
    assert rec.locate(RowRef("gtfs", 2, "x")) is None
    alone = recognize(tmp_path, *setup(tmp_path)[1:], _NEUTRAL, with_book=False)
    assert alone.locate(RowRef("book", 2, "Bldg_Room")) is None


def test_the_settings_of_the_run_can_change_the_note_of_an_unreadable_workbook(tmp_path: Path) -> None:
    _, sources, settings = setup(tmp_path)
    (tmp_path / "sources" / "SRC_XLS__reqs.xlsx").write_bytes(b"not a workbook")
    settings = replace(settings, answering=replace(settings.answering, ifc_book_unreadable_note="Workbook lost."))
    rec = IfcProvider().recognize(_question(("SRC_IFC", "SRC_XLS")), sources, tmp_path, (), settings)
    assert rec.notes.endswith("Workbook lost.") and rec.book is None
