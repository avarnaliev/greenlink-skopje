"""The rules of the Context of the IFC family (decimal mark, area label, decimals), the holes of a face, and the exact
limits of the reader (K11, 1.12.2026). Invented data."""

from dataclasses import replace
from pathlib import Path

import pytest
from ifcfixtures import recognize, setup
from ifcmini import FOOTER, HEADER, METRES, brep, model_of, rect, space_line

from genai_skopje.answering.config import load_run_settings
from genai_skopje.dataset import Question
from genai_skopje.families.provider import NotRecognized
from genai_skopje.ifcfam.entities import Mentions, Rules, read_rules
from genai_skopje.ifcfam.facts import footprint_facts
from genai_skopje.ifcfam.geometry import ring_area
from genai_skopje.ifcfam.provider import IfcProvider
from genai_skopje.ifcfam.step import StepError, parse_step


def _model_with_labels(tmp_path: Path):
    _, sources, settings = setup(tmp_path)
    return recognize(tmp_path, sources, settings, "Tell me about this model.").model


# ---------------------------------------------------------------- the decimal mark of a valid area label

def test_a_decimal_comma_context_accepts_only_a_comma(tmp_path: Path) -> None:
    model, cfg = _model_with_labels(tmp_path), load_run_settings().answering
    rules = read_rules("Area labels follow the decimal-comma habit.", model, cfg)
    assert rules.mark == ","
    assert rules.valid_label("12,5") == 12.5
    assert rules.valid_label(" 12,5 ") == 12.5
    assert rules.valid_label("12.5") is None
    assert rules.valid_label("12") is None
    assert rules.valid_label("12-5") is None


def test_a_decimal_point_context_accepts_only_a_point(tmp_path: Path) -> None:
    model, cfg = _model_with_labels(tmp_path), load_run_settings().answering
    rules = read_rules("Area labels follow the decimal-point habit.", model, cfg)
    assert rules.mark == "."
    assert rules.valid_label("12.5") == 12.5
    assert rules.valid_label("12,5") is None
    assert rules.valid_label("12") is None
    assert rules.valid_label("12-5") is None


def test_a_context_without_a_mark_accepts_both_but_never_a_dash(tmp_path: Path) -> None:
    model, cfg = _model_with_labels(tmp_path), load_run_settings().answering
    rules = read_rules("Plain notes only.", model, cfg)
    assert rules.mark == ""
    assert rules.valid_label("12,5") == 12.5
    assert rules.valid_label("12.5") == 12.5
    assert rules.valid_label("12") == 12.0
    assert rules.valid_label("12-5") is None
    assert rules.valid_label("12,5,1") is None
    assert rules.valid_label(12.5) is None


def test_the_mark_is_named_for_the_sentences() -> None:
    assert Rules(mark=",").mark_text() == "decimal-comma"
    assert Rules(mark=".").mark_text() == "decimal-point"
    assert Rules().mark_text() == "decimal"


def test_the_decimals_of_a_result_come_from_a_number_or_a_number_word(tmp_path: Path) -> None:
    model, cfg = _model_with_labels(tmp_path), load_run_settings().answering
    assert read_rules("Give 3 decimals.", model, cfg).decimals == 3
    assert read_rules("Report six decimals.", model, cfg).decimals == 6
    assert read_rules("Use many decimals.", model, cfg).decimals == 2
    assert read_rules("Nothing about rounding.", model, cfg).decimals == 2


def test_the_area_label_is_named_by_a_word_before_it_or_found_by_its_values(tmp_path: Path) -> None:
    model, cfg = _model_with_labels(tmp_path), load_run_settings().answering
    named = read_rules("The surface text is kept in Bldg_Room.Room_Use.", model, cfg)
    assert named.area == ("Bldg_Room", "Room_Use")
    likely = read_rules("No property is named here.", model, cfg)
    assert likely.area == ("Bldg_Room", "Room_Area")
    assert likely.flat is None


def test_a_model_without_decimal_values_has_no_area_label() -> None:
    model = model_of(*METRES, "#10=IFCBUILDINGSTOREY('g',$,'Lv',$,$,$,$,$,.ELEMENT.,0.);")
    assert read_rules("Nothing here.", model, load_run_settings().answering).area is None


# ---------------------------------------------------------------- a hole of a face

@pytest.mark.parametrize("hole_first", [True, False])
def test_a_hole_is_taken_off_the_footprint_whatever_the_order_of_the_bounds(hole_first: bool) -> None:
    hole, outer = ("inner", rect(2.0, 1.0, 4.0, 2.0)), ("outer", rect(0.0, 0.0, 6.0, 4.0))
    lines, shape = brep(100, [[hole, outer] if hole_first else [outer, hole]])
    model = model_of(*METRES, *lines, space_line(50, "H-1", f"#{shape}"))
    # the outer bound comes first, the hole after it
    [(first, second)] = model.spaces[50].footprint
    assert abs(ring_area(first)) == 24.0 and abs(ring_area(second)) == 2.0
    facts = footprint_facts(model, Mentions(spaces=(50,)), Rules())
    sentences = {fact.name: fact.sentence for fact in facts}
    # 6 × 4 − 2 × 1 = 22.00 m²; the bounding rectangle stays 24.00 m²
    assert sentences["footprint area and area label of H-1"] == "Footprint of space H-1: 22.00 m²."
    assert "24.00 m²; footprint 22.00 m²" in sentences["bounding rectangle area of H-1"]


# ---------------------------------------------------------------- the exact limits

def _provider_world(tmp_path: Path, **answering):
    _, sources, settings = setup(tmp_path)
    return sources, replace(settings, answering=replace(settings.answering, **answering))


def _recognize(tmp_path: Path, sources, settings, ids=("SRC_IFC",)):
    q = Question("SYN-1", "syn-case", "buildings", "Tell me about this model.", "Context.", ids)
    return IfcProvider().recognize(q, sources, tmp_path, (), settings)


def test_a_file_exactly_at_the_size_limit_is_read_and_one_byte_over_is_too_large(tmp_path: Path) -> None:
    sources, settings = _provider_world(tmp_path)
    size = (tmp_path / "sources" / "SRC_IFC__model.ifc").stat().st_size
    at_limit = replace(settings, answering=replace(settings.answering, ifc_max_file_bytes=size))
    assert _recognize(tmp_path, sources, at_limit) is not None
    over = replace(settings, answering=replace(settings.answering, ifc_max_file_bytes=size - 1))
    with pytest.raises(NotRecognized) as raised:
        _recognize(tmp_path, sources, over)
    assert raised.value.code == "ifc_too_large"


def test_a_workbook_over_the_size_limit_is_left_out_without_a_note(tmp_path: Path) -> None:
    sources, settings = _provider_world(tmp_path)
    ifc = tmp_path / "sources" / "SRC_IFC__model.ifc"
    book = tmp_path / "sources" / "SRC_XLS__reqs.xlsx"
    book.write_bytes(book.read_bytes() + b"\0" * ifc.stat().st_size)
    limited = replace(settings, answering=replace(settings.answering, ifc_max_file_bytes=ifc.stat().st_size))
    rec = _recognize(tmp_path, sources, limited, ("SRC_IFC", "SRC_XLS"))
    assert rec.book is None and limited.answering.ifc_book_unreadable_note not in rec.notes


def test_a_missing_workbook_is_left_out_without_a_note(tmp_path: Path) -> None:
    sources, settings = _provider_world(tmp_path)
    (tmp_path / "sources" / "SRC_XLS__reqs.xlsx").unlink()
    rec = _recognize(tmp_path, sources, settings, ("SRC_IFC", "SRC_XLS"))
    assert rec.book is None and settings.answering.ifc_book_unreadable_note not in rec.notes


def test_the_reader_limit_of_a_number_is_exact() -> None:
    text = HEADER + "#1=IFCLABELHOLDER(1234567);\n" + FOOTER
    assert len(parse_step(text, "m", max_token_chars=7).entities) == 1
    with pytest.raises(StepError, match="longer than 6"):
        parse_step(text, "m", max_token_chars=6)
