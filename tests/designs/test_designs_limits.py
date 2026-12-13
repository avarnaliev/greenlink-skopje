"""Limits exactly at their value: equal passes, one more is refused (or cut)."""

from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.designs.entities import make_part, mentions
from genai_skopje.designs.layout_facts import layout
from genai_skopje.designs.load import find_design, read_catalogue
from genai_skopje.designs.structure_facts import structure
from genai_skopje.designs.words import words
from genai_skopje.families.provider import NotRecognized
from designs.designsfixtures import catalogue, design_sources, question, recognize, settings

W = words()


def design_of(sources, tmp_path: Path, w):
    return find_design(question(sources), sources, tmp_path, settings().readers, w)


def test_a_csv_is_capped_by_its_cells_like_a_workbook(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, book=False, extra=False)
    # the header and ten rows of six columns
    assert len(design_of(sources, tmp_path, replace(W, max_cells=66)).primary.rows) == 10
    with pytest.raises(NotRecognized) as error:
        design_of(sources, tmp_path, replace(W, max_cells=65))
    assert error.value.code == "too_big"


def test_the_file_size_limit_passes_a_file_of_exactly_that_size(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, book=False, guide=False, extra=False)
    biggest = max(item.bytes for item in sources.values())
    assert len(design_of(sources, tmp_path, replace(W, max_file_bytes=biggest)).primary.rows) == 10
    with pytest.raises(NotRecognized) as error:
        design_of(sources, tmp_path, replace(W, max_file_bytes=biggest - 1))
    assert error.value.code == "too_big"


def test_the_variable_limit_keeps_exactly_that_many_variables() -> None:
    assert len(read_catalogue("S", catalogue(), replace(W, max_variables=8)).variables) == 8
    assert len(read_catalogue("S", catalogue(), replace(W, max_variables=7)).variables) == 7


def test_the_catalogue_is_found_down_to_its_depth() -> None:
    nested = {"a": {"b": {"variables": catalogue(False)}}}
    assert read_catalogue("S", nested, replace(W, catalogue_depth=3)) is not None
    assert read_catalogue("S", nested, replace(W, catalogue_depth=2)) is None


def test_the_row_references_are_cut_at_their_limit(tmp_path: Path) -> None:
    _, rec = recognize(tmp_path)
    for text in ("rows 1, 2, 3, 4", "rows 1 to 4"):
        assert mentions(rec.design, text, replace(W, max_row_refs=4)).rows == (1, 2, 3, 4)
        assert mentions(rec.design, text, replace(W, max_row_refs=3)).rows == (1, 2, 3)


def test_the_pairs_of_variables_and_the_named_ranges_are_cut_at_max_pairs(tmp_path: Path) -> None:
    text = "For each F1 value, how many F2 and F3 values occur per value?"
    _, rec = recognize(tmp_path, text)
    for limit, expected in ((6, 6), (5, 5)):
        small = replace(W, max_pairs=limit)
        part = make_part(rec.design, text, mentions(rec.design, text, small), small)
        found = [item for item in structure(rec.design, part, small) if item.name.startswith("structure pair")]
        assert len(found) == expected
    ranges = "How many cells are blank in G3:J6 and in B3:C5?"
    for limit, expected in ((2, 2), (1, 1)):
        small = replace(W, max_pairs=limit)
        part = make_part(rec.design, ranges, mentions(rec.design, ranges, small), small)
        found = [item for item in layout(rec.design, part, small) if item.name == "layout blank cells"]
        assert len(found) == expected


def test_the_listed_variables_are_cut_at_max_listed_variables(tmp_path: Path) -> None:
    text = "List the distinct values of F1, F2 and F3."
    _, rec = recognize(tmp_path, text)
    for limit in (3, 2):
        small = replace(W, max_listed_variables=limit)
        part = make_part(rec.design, text, mentions(rec.design, text, small), small)
        found = [item for item in structure(rec.design, part, small) if item.name.startswith("structure distinct")]
        assert len(found) == limit


def test_a_description_is_a_phrase_up_to_description_max_words(tmp_path: Path) -> None:
    data = {"variables": [{"name": "A", "role": "Feature", "description": "Red Blue Green"},
                          {"name": "B", "role": "Feature", "description": "Red Blue Gold"},
                          {"name": "T", "role": "Target", "description": "Output"}]}
    from designs.designsfixtures import js, write
    sources = {"D1": write(tmp_path, "D1", "V.json", js(data)), "D2": write(tmp_path, "D2", "V.csv", b"A,B,T\n1,2,3\n")}
    found = design_of(sources, tmp_path, W)
    from genai_skopje.designs.entities import variable_spans
    text = "the red blue green setting"
    assert [(item.name, item.end - item.start) for item in variable_spans(found.catalogue, text, replace(W, description_max_words=3))] == [("A", 14)]
    assert [(item.name, item.end - item.start) for item in variable_spans(found.catalogue, text, replace(W, description_max_words=2))] == [("A", 5)]


GUIDE = ("Zebra stripes are drawn first. Zebra stripes fade later. Zebra stripes repeat often. Zebra stripes end soon. "
         "Zebra stripes come back.\n")


def guide_rec(tmp_path: Path, text: str, guide: str = GUIDE):
    from designs.designsfixtures import write
    from genai_skopje.designs.provider import DesignsProvider
    sources = design_sources(tmp_path, guide=False, extra=False)
    sources["D4"] = write(tmp_path, "D4", "Notes_Guide.txt", guide.encode())
    return DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())


def test_the_guide_sentences_are_cut_at_guide_sentences(tmp_path: Path) -> None:
    from genai_skopje.designs.guide_facts import guide_notes
    text = "Tell about the zebra stripes."
    rec = guide_rec(tmp_path, text)
    part = rec._part(text)
    for limit in (5, 4):
        assert len(guide_notes(rec.design, part, replace(W, guide_sentences=limit))) == limit


def test_a_sentence_of_exactly_the_character_limit_is_not_cut(tmp_path: Path) -> None:
    from genai_skopje.designs.guide_facts import guide_notes
    sentence = "Zebra stripes " + "x" * 16
    assert len(sentence) == 30
    text = "Tell about the zebra stripes."
    rec = guide_rec(tmp_path, text, sentence + "\n")
    part = rec._part(text)
    assert guide_notes(rec.design, part, replace(W, guide_sentence_chars=30))[0].sentence.endswith(sentence)
    assert guide_notes(rec.design, part, replace(W, guide_sentence_chars=29))[0].sentence.endswith("Zebra stripes...")


def test_a_part_with_exactly_guide_own_words_does_not_take_the_questions_words(tmp_path: Path) -> None:
    from genai_skopje.designs.entities import make_part
    from genai_skopje.designs.guide_facts import guide_notes
    rec = guide_rec(tmp_path, "x", "Zebra giraffe lion roam. Elephant stands tall.\n")
    part = make_part(rec.design, "Zebra giraffe lion?", mentions(rec.design, "Zebra giraffe lion?", W), W, None, "Elephant?")
    assert [item.sentence.endswith("tall.") for item in guide_notes(rec.design, part, replace(W, guide_own_words=3))] == [False]
    both = guide_notes(rec.design, part, replace(W, guide_own_words=4))
    assert [item.sentence.endswith("tall.") for item in both] == [False, True]


def test_a_catalogue_text_of_exactly_the_minimum_length_is_kept() -> None:
    items = [{"name": "A", "role": "Target"}]
    body = {"variables": items, "note": "n" * 20}
    assert [item.pointer for item in read_catalogue("S", body, replace(W, guide_text_min_chars=20)).texts] == [("note",)]
    assert read_catalogue("S", body, replace(W, guide_text_min_chars=21)).texts == ()


def test_a_listing_is_dropped_at_exactly_the_listing_share() -> None:
    from genai_skopje.designs.guide_facts import _lists_variables
    listed = {"alpha", "beta", "gamma"}
    text = "alpha beta gamma tells more"  # 3 of 5 words are listed: 60 percent
    assert _lists_variables(text, listed, replace(W, guide_listing_percent=60)) is True
    assert _lists_variables(text, listed, replace(W, guide_listing_percent=61)) is False


def test_the_places_of_a_fact_are_cut_at_refs_per_fact(tmp_path: Path) -> None:
    text = "Name the tab with the table and count its samples."
    _, rec = recognize(tmp_path, text)
    assert len(rec.facts_for("layout", text, None, 1)[0].refs) == 3
    for limit in (3, 2):
        rec.w = replace(rec.w, refs_per_fact=limit)
        assert len(rec.facts_for("layout", text, None, 1)[0].refs) == limit
