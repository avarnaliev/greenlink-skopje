"""The provider: the flag and the registry, the menu, the sure kinds, the places of the facts (`locate` for every kind of
reference) and the run hash."""

import re
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import (FAMILY_FLAGS, PROVIDER_PREFIXES, load_answering_settings, load_run_settings)
from genai_skopje.budget import settings_hash
from genai_skopje.designs.kinds import DISPATCH, GUIDE_KIND, KINDS
from genai_skopje.designs.provider import NOTES, DesignsProvider
from genai_skopje.designs.words import WordsError, parse_words, words
from genai_skopje.families.provider import NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.locators import (Cell, Header, Line, Pointer, Row, SheetRow, format_locator, parse_locator)
from genai_skopje.readers.dispatch import resolve_source
from designs.designsfixtures import (design_rows, design_sources, facts, question, recognize, runs_cells, settings,
                                     write, xlsx_bytes)

SEP = "\x1f"


def test_the_flag_is_off_by_default_and_the_provider_comes_before_tables() -> None:
    answering = load_answering_settings(None)
    assert answering.family_designs is False
    assert "family_designs" in FAMILY_FLAGS
    assert PROVIDER_PREFIXES["family_designs"] == "designs_"
    names = [item.name for item in providers()]
    assert names.index("designs") < names.index("tables")
    assert not any(item.enabled(answering) for item in providers())
    assert DesignsProvider().enabled(replace(answering, family_designs=True))


def test_the_words_are_not_settings_of_the_run() -> None:
    assert not {name for name in vars(load_answering_settings(None)) if name.startswith("designs_")}


def test_with_the_flag_off_the_run_hash_is_the_base_hash_and_on_it_changes() -> None:
    base = load_run_settings(None)
    without = {name: value for name, value in asdict(base.answering).items()
               if not name.startswith(("family_", *PROVIDER_PREFIXES.values())) and not name.startswith("sql_audit_notes")}
    expected = settings_hash({"model": base.model, "answering": without, "packing": base.packing,
                              "retrieval": base.retrieval, "readers": base.readers, "tools": base.tools,
                              "prompts": base.prompt_hashes({}), "vision": base.vision})
    assert base.run_hash({}) == expected
    on = replace(base, answering=replace(base.answering, family_designs=True))
    assert on.run_hash({}) != base.run_hash({})
    explicit = replace(base, answering=replace(base.answering, family_designs=False))
    assert explicit.run_hash({}) == base.run_hash({})


def test_the_words_file_is_checked() -> None:
    text = (Path(__file__).parents[2] / "src/genai_skopje/designs/words.toml").read_text(encoding="utf-8")
    assert parse_words(text) == words()
    for bad in (text + "extra = 1\n", text.replace("list_limit = 40", ""), text.replace("list_limit = 40", 'list_limit = "x"'),
                text.replace("list_limit = 40", "list_limit = true"), text.replace('"sheet", "worksheet"', '"Sheet", "worksheet"', 1),
                text.replace("list_limit = 40", "list_limit = -1")):
        with pytest.raises(WordsError):
            parse_words(bad)


def test_a_question_without_a_design_is_not_recognized(tmp_path: Path) -> None:
    sources = design_sources(tmp_path)
    with pytest.raises(NotRecognized) as error:
        DesignsProvider().recognize(question(sources, ids=("D4",)), sources, tmp_path, [], settings())
    assert error.value.code == "no_catalogue"


def test_the_guides_the_caller_gives_are_not_read_only_the_questions_sources_are(tmp_path: Path) -> None:
    from genai_skopje.retrieval.guides import Guide
    sources = design_sources(tmp_path)
    other = write(tmp_path, "G9", "Elsewhere_Guide.txt", b"Special rare words zebra.\n")
    sources["G9"] = other
    rec = DesignsProvider().recognize(question(sources, ids=("D1", "D2", "D3", "D4")), sources, tmp_path,
                                      [Guide("G9", other.original_file, True, ())], settings())
    assert [item.key for item in rec.design.documents] == ["D4"]


def test_the_notes_hold_no_data_value() -> None:
    assert not re.search(r"\b(F1|R1|Runs|Test)\b", NOTES)
    assert "program" in NOTES


def test_the_menu_has_nine_kinds_each_with_a_function_and_no_data_name() -> None:
    ids = [item.id for item in KINDS]
    assert ids == ["layout", "files", "catalogue", "structure", "compare", "extremes", "arithmetic", "ranking", GUIDE_KIND]
    assert set(DISPATCH) == set(ids)
    assert all(re.fullmatch(r"[a-z][a-z0-9_]{0,31}", item) for item in ids)
    assert not any(re.search(r"\b(F[0-9]|R[0-9])\b", item.description) for item in KINDS)
    assert GUIDE_KIND == ids[-1]


QUESTIONS = {
    "layout": ["Name the tab with the table and count its samples.", "How far does the formatting reach below the table?"],
    "files": ["Do the workbook and the CSV copy differ?", "Which target cells disagree between the two files?"],
    "catalogue": ["What are the units of R1?", "How many instances does the catalogue count?"],
    "structure": ["Report how often each F1 level appears.", "F1 and F2 combinations: which are possible, and which exist?"],
    "compare": ["Report R1 for F1 from 0 to 10.", "Set F3 = 5, put F1 = 0 against 10, then compare R2."],
    "extremes": ["What is the smallest R1 across the F2 settings?", "Across the F2 settings, where does the yield rate peak?"],
    "arithmetic": ["For row 5, express R1 as a share of R2.", "Check whether F4 = F3 + 3 x F2 for every row."],
    "ranking": ["Rows meeting R2 ≤ 7.5: name the best one by R1.", "Keep R1 at most 3 and R2 below 9; list the rows."],
}


@pytest.mark.parametrize("kind", list(QUESTIONS))
def test_every_kind_is_sure_for_two_different_wordings(tmp_path: Path, kind: str) -> None:
    for text in QUESTIONS[kind]:
        _, rec = recognize(tmp_path, text)
        sure = rec.sure_kinds(text)
        assert kind in sure, text
        assert sure[-1] == GUIDE_KIND


def test_the_weighted_score_makes_ranking_sure_and_a_plain_question_has_only_the_guide(tmp_path: Path) -> None:
    text = "Where do rows 5 and 8 tie under the score aR1 + (1 − a)R2?"
    _, rec = recognize(tmp_path, text)
    assert "ranking" in rec.sure_kinds(text)
    plain = "Tell me about the runs."
    _, rec = recognize(tmp_path, plain)
    assert rec.sure_kinds(plain) == [GUIDE_KIND]


def test_a_follow_up_part_takes_the_kinds_of_the_part_before(tmp_path: Path) -> None:
    text = "Do the workbook and the CSV copy differ? And in which rows?"
    _, rec = recognize(tmp_path, text)
    first, second = rec.parts
    assert rec.sure_kinds(first)[0] == "files"
    assert rec.sure_kinds(second)[0] == "files"
    assert rec.sure_kinds(second)[-1] == GUIDE_KIND
    # a part that is not one of the question's parts, or the first part, keeps its own
    assert rec.sure_kinds("Anything at all?") == [GUIDE_KIND]
    lone = "Tell me about the runs? And what else?"
    _, rec = recognize(tmp_path, lone)
    assert rec.sure_kinds(rec.parts[1]) == [GUIDE_KIND]


def test_the_analysis_kinds_are_registered_and_give_a_list(tmp_path: Path) -> None:
    text = "Report R1 for F1 from 0 to 10."
    _, rec = recognize(tmp_path, text)
    for kind in ("compare", "extremes", "arithmetic", "ranking"):
        assert isinstance(rec.facts_for(kind, text, None, 5), list)
    assert rec.facts_for("bogus", text, None, 5) == []


def test_a_fact_without_a_place_is_about_the_header_and_the_places_are_cut(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx",
                          xlsx_bytes([("Runs", runs_cells(design_rows(), raw=False), "A1:J40"), ("Spare", {}, None)]))
    text = "Which sheets of the workbook have no values?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    other = [item for item in facts(rec, "layout", text) if item.name == "layout other sheets"][0]
    assert other.refs == (RowRef("D2", 2, f"row{SEP}Runs"),)
    assert rec.design.sheets[1].value_rows == ()
    rec.w = replace(rec.w, refs_per_fact=1)
    assert all(len(item.refs) == 1 for item in facts(rec, "layout", text))


def test_the_one_sheet_path_gives_the_facts_of_the_sure_kinds(tmp_path: Path) -> None:
    text = "Do the workbook and the CSV copy differ? How many distinct values does F1 take?"
    _, rec = recognize(tmp_path, text)
    found = rec.facts(None)
    assert found[0].name == "files overview"
    assert "structure distinct F1" in [item.name for item in found]


def test_locate_gives_the_source_and_the_locator_of_every_kind_of_place(tmp_path: Path) -> None:
    sources, rec = recognize(tmp_path)
    book, csv, catalogue, guide = (sources[key] for key in ("D2", "D3", "D1", "D4"))
    assert rec.locate(RowRef("D2", None, f"cell{SEP}Runs{SEP}E5")) == (book, "sheet Runs, cell E5")
    assert rec.locate(RowRef("D2", 8, f"row{SEP}Runs")) == (book, "Runs row 8")
    assert rec.locate(RowRef("D3", 4)) == (csv, "row 4")
    assert rec.locate(RowRef("D3", None)) == (csv, "header")
    assert rec.locate(RowRef("D1", None, f"ptr{SEP}payload{SEP}variables{SEP}4")) == (catalogue, "/payload/variables/4")
    assert rec.locate(RowRef("D1", None, "ptr")) == (catalogue, "top level")
    assert rec.locate(RowRef("D1")) == (catalogue, "top level")
    assert rec.locate(RowRef("D4", 3, "line")) == (guide, "line 3")
    for text, expected in (("sheet Runs, cell E5", Cell("Runs", "E5")), ("Runs row 8", SheetRow("Runs", 8)),
                           ("row 4", Row(4)), ("header", Header()), ("/payload/variables/4", Pointer(("payload", "variables", "4"))),
                           ("line 3", Line(3))):
        assert parse_locator(text) == expected
        assert format_locator(expected) == text


def test_locate_gives_none_for_a_place_it_cannot_cite(tmp_path: Path) -> None:
    _, rec = recognize(tmp_path)
    assert rec.locate(RowRef("nowhere", 3)) is None
    assert rec.locate(RowRef("D2", 3)) is None
    assert rec.locate(RowRef("D2", None, f"cell{SEP}Runs")) is None
    assert rec.locate(RowRef("D2", None, f"row{SEP}Runs")) is None
    assert rec.locate(RowRef("D4", None, "line")) is None
    assert rec.locate(RowRef("D2", 3, f"row{SEP}Bad\nSheet")) is None
    assert rec.locate(RowRef("D3", 0)) is None


ASKED = ["Name the tab with the table and count its samples. How many cells in G3:J6 are blank? Where does the formatting stop below the table?",
         "Do the workbook and the CSV copy differ? What does cell F8 hold in both?",
         "What are the units of R1? How many instances does the catalogue count?",
         "Report how often each F1 level appears. Take all inputs apart from F2 as the grouping key and count the groups that reach every F2 level.",
         "What does the guide say about the cells below the data?"]


@pytest.mark.parametrize("text", ASKED)
def test_every_place_of_every_fact_resolves_in_its_source(tmp_path: Path, text: str) -> None:
    sources, rec = recognize(tmp_path, text)
    readers = settings().readers
    seen = 0
    for part in rec.parts:
        for kind in rec.sure_kinds(part):
            for item in rec.facts_for(kind, part, None, 30):
                assert item.refs
                assert len(item.keys) <= 4
                for key in item.keys:
                    assert key in item.sentence, key
                for ref in item.refs:
                    found = rec.locate(ref)
                    assert found is not None, ref
                    source, locator = found
                    shown = resolve_source(tmp_path, source, parse_locator(locator), readers)
                    assert shown is not None, (ref, locator)
                    assert shown.strip(), (ref, locator)
                    seen += 1
    assert seen >= 2
