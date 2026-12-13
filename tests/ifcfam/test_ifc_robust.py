"""Damaged and unusual input of the IFC family (K11, 1.12.2026): a file that is missing, too large, empty or not STEP,
the limits of the STEP reader, a workbook that cannot be read, Body items the reader does not compute, conversion
based units, name separators, placeholder values, and the noise in the lists. Invented data."""

from dataclasses import replace
from pathlib import Path

import pytest
from ifcfixtures import CONTEXT, recognize, setup

from genai_skopje.dataset import Question
from genai_skopje.families.provider import NotRecognized
from genai_skopje.ifcfam.facts import _no_geometry_fact, _space_label
from genai_skopje.ifcfam.model import IfcModel, Space
from genai_skopje.ifcfam.provider import IfcProvider
from genai_skopje.ifcfam.step import StepError, parse_step

_NEUTRAL = "Tell me about this model."
_HEADER = "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC2X3'));\nENDSEC;\nDATA;\n"
_FOOTER = "ENDSEC;\nEND-ISO-10303-21;\n"


def _ifc_path(tmp_path: Path) -> Path:
    return tmp_path / "sources" / "SRC_IFC__model.ifc"


def _world(tmp_path: Path, answering: dict | None = None, readers: dict | None = None):
    """The invented files written once, their sources and the settings with the changes."""
    _, sources, settings = setup(tmp_path)
    return sources, replace(settings, answering=replace(settings.answering, **(answering or {})),
                            readers=replace(settings.readers, **(readers or {})))


def _try(tmp_path: Path, sources, settings, ids=("SRC_IFC",)):
    q = Question("SYN-1", "syn-case", "buildings", _NEUTRAL, CONTEXT, ids)
    return IfcProvider().recognize(q, sources, tmp_path, (), settings)


def _code(tmp_path: Path, sources, settings) -> str:
    with pytest.raises(NotRecognized) as raised:
        _try(tmp_path, sources, settings)
    return raised.value.code


def _rec(tmp_path: Path, **answering):
    _, sources, settings = setup(tmp_path)
    settings = replace(settings, answering=replace(settings.answering, **answering))
    return recognize(tmp_path, sources, settings, _NEUTRAL)


def _facts(rec, kind: str, part: str):
    return rec.facts_for(kind, part, lambda *a, **k: None, 30)


# ---------------------------------------------------------------- the file

def test_a_missing_file_is_not_recognized(tmp_path: Path) -> None:
    sources, settings = _world(tmp_path)
    _ifc_path(tmp_path).unlink()
    assert _code(tmp_path, sources, settings) == "ifc_missing"


def test_a_file_over_the_size_limit_is_too_large(tmp_path: Path) -> None:
    sources, settings = _world(tmp_path, {"ifc_max_file_bytes": 10})
    assert _code(tmp_path, sources, settings) == "ifc_too_large"


def test_a_file_of_zero_bytes_is_empty(tmp_path: Path) -> None:
    sources, settings = _world(tmp_path)
    _ifc_path(tmp_path).write_bytes(b"")
    assert _code(tmp_path, sources, settings) == "ifc_empty"


@pytest.mark.parametrize("content", [
    "this is a plain text file\n",
    _HEADER + "#1=IFCPROJECT('a',$,'P',$,$,$,$,$,(#2);\n" + _FOOTER,
    _HEADER + "#1=IFCPROJECT('a',$,'P',$,$,$,$,$,@);\n" + _FOOTER,
    _HEADER + "#1=IFCPROJECT('unclosed);\n" + _FOOTER,
    _HEADER + "no entities here\n" + _FOOTER,
])
def test_a_file_that_is_not_readable_step_is_unreadable(tmp_path: Path, content: str) -> None:
    sources, settings = _world(tmp_path)
    _ifc_path(tmp_path).write_text(content, encoding="utf-8")
    assert _code(tmp_path, sources, settings) == "ifc_unreadable"


def test_a_model_that_cannot_be_built_is_unreadable(tmp_path: Path) -> None:
    sources, settings = _world(tmp_path)
    _ifc_path(tmp_path).write_text(_HEADER + "#1=IFCPROJECT('a');\n#2=IFCSPACE('a');\n" + _FOOTER, encoding="utf-8")
    assert _code(tmp_path, sources, settings) == "ifc_unreadable"


def test_too_many_entities_make_the_file_unreadable(tmp_path: Path) -> None:
    sources, settings = _world(tmp_path, readers={"max_ifc_entities": 5})
    assert _code(tmp_path, sources, settings) == "ifc_unreadable"
    assert _try(tmp_path, *_world(tmp_path)) is not None


def test_a_too_long_token_makes_the_file_unreadable(tmp_path: Path) -> None:
    sources, settings = _world(tmp_path, readers={"max_ifc_token_chars": 8})
    assert _code(tmp_path, sources, settings) == "ifc_unreadable"


def test_parse_step_limits_are_exact() -> None:
    text = _HEADER + "#1=IFCLABELHOLDER('abcd',12345);\n#2=IFCLABELHOLDER('x',1);\n" + _FOOTER
    assert len(parse_step(text, "m", max_entities=2, max_token_chars=6).entities) == 2
    with pytest.raises(StepError, match="more than 1 entities"):
        parse_step(text, "m", max_entities=1)
    with pytest.raises(StepError, match="longer than 5"):
        parse_step(text, "m", max_token_chars=5)
    assert len(parse_step(text, "m").entities) == 2


# ---------------------------------------------------------------- the workbook

def test_a_workbook_that_cannot_be_read_is_left_out_with_a_note(tmp_path: Path) -> None:
    sources, settings = _world(tmp_path)
    (tmp_path / "sources" / "SRC_XLS__reqs.xlsx").write_bytes(b"this is not a zip archive")
    rec = _try(tmp_path, sources, settings, ("SRC_IFC", "SRC_XLS"))
    assert rec is not None and rec.book is None
    assert settings.answering.ifc_book_unreadable_note in rec.notes
    assert _facts(rec, "inventory", "Count the spaces.")


def test_a_readable_workbook_adds_no_note(tmp_path: Path) -> None:
    sources, settings = _world(tmp_path)
    rec = _try(tmp_path, sources, settings, ("SRC_IFC", "SRC_XLS"))
    assert rec.book is not None
    assert settings.answering.ifc_book_unreadable_note not in rec.notes


# ---------------------------------------------------------------- Body items the reader does not compute

def _with_extruded(tmp_path: Path) -> None:
    path = _ifc_path(tmp_path)
    text = path.read_text(encoding="utf-8")
    extra = ("#400=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,1000.,2000.);\n"
             "#401=IFCEXTRUDEDAREASOLID(#400,$,$,2800.);\n"
             "#402=IFCSHAPEREPRESENTATION(#20,'Body','SweptSolid',(#401));\n"
             "#403=IFCPRODUCTDEFINITIONSHAPE($,$,(#402));\n"
             "#60=IFCSPACE('0010',$,'A-1',$,$,#44,#403,'CLINIC ROOM',.ELEMENT.,.INTERNAL.,$);\n")
    start = text.index("#60=")
    end = text.index("\n", start) + 1
    path.write_text(text[:start] + extra + text[end:], encoding="utf-8")


def test_a_space_with_an_unsupported_body_says_so(tmp_path: Path) -> None:
    _, sources, settings = setup(tmp_path)
    _with_extruded(tmp_path)
    rec = recognize(tmp_path, sources, settings, _NEUTRAL)
    space = next(sp for sp in rec.model.spaces.values() if sp.name == "A-1")
    assert space.unsupported == ("IfcExtrudedAreaSolid",) and not space.faces
    expected = ("Body of space A-1 (CLINIC ROOM): IfcExtrudedAreaSolid — not computed by this reader; "
                "no footprint or Z values")
    for kind, part in (("plan_geometry", "Footprint area of room A-1."),
                       ("vertical", "Z range of room A-1.")):
        [fact] = [f for f in _facts(rec, kind, part) if f.value is None]
        assert fact.sentence == expected
    sep = [f for f in _facts(rec, "plan_geometry","Room A-1 and room A-2, distance between.")]
    assert [f.sentence for f in sep] == [expected]


def test_a_space_with_too_many_faces_has_no_geometry(tmp_path: Path) -> None:
    rec = _rec(tmp_path, ifc_max_space_faces=1)
    space = next(sp for sp in rec.model.spaces.values() if sp.name == "A-1")
    assert not space.faces and (space.not_computed, space.over_limit) == ("faces", 1)
    [fact] = [f for f in _facts(rec, "plan_geometry","Footprint area of room A-1.") if f.value is None]
    assert fact.sentence == ("Body of space A-1 (CLINIC ROOM): more than 1 faces — not computed; "
                             "no footprint or Z values")


def test_the_face_limit_is_exact(tmp_path: Path) -> None:
    rec = _rec(tmp_path, ifc_max_space_faces=2)
    assert all(sp.faces and sp.not_computed == "" for sp in rec.model.spaces.values())


@pytest.mark.parametrize(("reason", "unsupported", "expected"), [
    ("faces", (), "more than 7 faces — not computed; no area"),
    ("work", (), "reading its geometry took more than 7 steps — not computed; no area"),
    ("model work", (), "the geometry budget of the model was used up — not computed; no area"),
    ("work", ("IfcExtrudedAreaSolid", "IfcSweptDiskSolid"),
     "reading its geometry took more than 7 steps — not computed; also IfcExtrudedAreaSolid, IfcSweptDiskSolid, "
     "not computed by this reader; no area"),
    ("", ("IfcExtrudedAreaSolid",), "IfcExtrudedAreaSolid — not computed by this reader; no area")])
def test_the_sentence_names_the_real_reason_and_the_unsupported_types(
        reason: str, unsupported: tuple[str, ...], expected: str) -> None:
    space = Space(5, "Z-1", "", None, {}, unsupported=unsupported, not_computed=reason, over_limit=7)
    fact = _no_geometry_fact("plan_geometry", space, "area")
    assert fact is not None and fact.sentence == f"Body of {_space_label(space)}: {expected}"


def test_a_space_with_geometry_or_with_no_reason_has_no_such_fact() -> None:
    assert _no_geometry_fact("plan_geometry", Space(5, "Z-1", "", None, {}), "area") is None
    with_faces = Space(5, "Z-1", "", None, {}, faces=[(((0.0, 0.0, 0.0),),)], not_computed="work", over_limit=1)
    assert _no_geometry_fact("plan_geometry", with_faces, "area") is None


# ---------------------------------------------------------------- conversion based units

def _units_model(unit_lines: str) -> IfcModel:
    text = (_HEADER + unit_lines + "#9=IFCUNITASSIGNMENT((#8));\n"
            "#10=IFCPROJECT('p',$,'N',$,$,$,$,$,#9);\n" + _FOOTER)
    return IfcModel(parse_step(text))


def test_a_foot_defined_in_metres(tmp_path: Path) -> None:
    model = _units_model("#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
                         "#2=IFCMEASUREWITHUNIT(IFCRATIOMEASURE(0.3048),#1);\n"
                         "#3=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);\n"
                         "#8=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'foot',#2);\n")
    assert model.length_factor() == pytest.approx(0.3048)
    assert model.units["LENGTHUNIT"].text == "foot"


def test_an_inch_defined_in_millimetres() -> None:
    model = _units_model("#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);\n"
                         "#2=IFCMEASUREWITHUNIT(IFCRATIOMEASURE(25.4),#1);\n"
                         "#3=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);\n"
                         "#8=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'inch',#2);\n")
    assert model.length_factor() == pytest.approx(0.0254)


def test_a_unit_defined_by_another_conversion_unit() -> None:
    model = _units_model("#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
                         "#2=IFCMEASUREWITHUNIT(IFCRATIOMEASURE(0.0254),#1);\n"
                         "#3=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);\n"
                         "#4=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'inch',#2);\n"
                         "#5=IFCMEASUREWITHUNIT(IFCRATIOMEASURE(12.),#4);\n"
                         "#8=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'foot',#5);\n")
    assert model.length_factor() == pytest.approx(0.3048)


def test_a_conversion_unit_without_its_component_keeps_the_value() -> None:
    model = _units_model("#2=IFCMEASUREWITHUNIT(IFCRATIOMEASURE(2.),$);\n"
                         "#3=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);\n"
                         "#8=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'twice',#2);\n")
    assert model.length_factor() == pytest.approx(2.0)


# ---------------------------------------------------------------- name separators and placeholders

def _flat_text(rec, part: str = "List members of flat label S7.") -> str:
    [fact] = [f for f in _facts(rec, "flat_spaces", part) if f.name.startswith("members of flat label")]
    return fact.sentence


def test_the_prefix_separator_comes_from_the_data(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    for space, name in zip(rec.model.spaces.values(), ("S7.1", "S7.2", "901")):
        space.name = name
    assert _flat_text(rec).endswith('names without the prefix "S7.": 901')


def test_the_most_used_separator_wins(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    for space, name in zip(rec.model.spaces.values(), ("S7-1", "S7.2", "S7.3")):
        space.name = name
    assert _flat_text(rec).endswith('names without the prefix "S7.": S7-1')


def test_no_prefix_part_when_no_name_starts_with_the_label(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert "prefix" not in _flat_text(rec)


def _inventory(rec, part: str = "Count the distinct flat labels.") -> str:
    [fact] = [f for f in _facts(rec, "inventory", part) if f.name.startswith("space count and distinct")]
    return fact.sentence


def test_an_n_a_placeholder_is_found_in_the_data(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    spaces = list(rec.model.spaces.values())
    spaces[0].psets["Bldg_Room"]["Room_Suite"] = "n/a"
    text = _inventory(rec)
    assert 'other than "n/a": 1' in text and 'spaces with "n/a": 1' in text


def test_a_quoted_placeholder_is_the_only_one_counted(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    spaces = list(rec.model.spaces.values())
    spaces[0].psets["Bldg_Room"]["Room_Suite"] = "n/a"
    spaces[1].psets["Bldg_Room"]["Room_Suite"] = "-"
    text = _inventory(rec, 'Count the distinct flat labels, leaving out "-".')
    assert 'other than "-": 2' in text and 'spaces with "-": 1' in text


def test_without_any_placeholder_the_sentence_names_none(tmp_path: Path) -> None:
    text = _inventory(_rec(tmp_path))
    assert "other than" not in text and "distinct non-empty values of Bldg_Room.Room_Suite: 1;" in text


# ---------------------------------------------------------------- the noise in the lists

def test_a_part_that_asks_for_one_does_not_get_the_others(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    names = [f.name for f in _facts(rec, "plan_geometry","Rectangle overstatement of room A-1.")]
    assert names == ["bounding rectangle area of A-1"]


def test_the_first_fact_stays_when_no_word_is_shared(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    names = [f.name for f in _facts(rec, "plan_geometry","Tell me about room A-1.")]
    assert len(names) == 1


def test_the_rate_rule_keeps_its_fact_without_shared_words(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    names = [f.name for f in _facts(rec, "plan_geometry","A rate of €15 per m² on room A-1, with a €200 allowance.")]
    assert names[0] == "charge at rate for A-1"


def test_vertical_keeps_the_fact_of_a_named_space(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    names = [f.name for f in _facts(rec, "vertical", "Span of room A-1 and storey RoofDeck.")]
    assert "z range of A-1" in names and "storey elevation and world placement of RoofDeck" in names
