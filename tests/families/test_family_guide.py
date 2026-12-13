"""Skeleton v2, third round (30.11.2026): the sentences of the reading guide that fit a part are in its sheet under their
own labels (G1, ...), and can be cited; one part, one answer: a sentence that came before or that answers another part
is left out of the join."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from answering.answerfixtures import chat, question as make_question, run_settings
from genai_skopje.families.by_part import guide_lines, rebuild_part_sheets
from genai_skopje.families.provider import GUIDE_ONLY
from genai_skopje.packing import Label
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import (FACTS, MenuProvider, MenuRecognized, fact, kinds_reply, part_reply,  # noqa: F401
                               prompts_sent, setup)

AREA = "How many hectares is the area? What are the departure times of the trip?"
SENTENCE = "Areas are given in hectares."


def test_the_sheet_of_a_part_holds_the_guide_sentences_that_share_words_with_it(setup) -> None:
    _, _, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                        chat(part_reply("12.", "F1")), chat(part_reply("At 06:10.", "F2")), text=AREA)
    first, second = (part["sheet"].splitlines() for part in trace[0]["parts"])
    # The passage of the notes that shares "hectares" is a candidate too, after the better guide sentence.
    assert first == ["F1 trips on the date is 12.", f"G1 Guide: {SENTENCE}",
                     "E1 Guide: The meadow park covers 12.5 hectares."]
    assert not any(line.startswith("G") for line in second)
    assert f"G1 Guide: {SENTENCE}" in prompts_sent(setup)[1]


def test_a_cited_guide_sentence_gives_a_line_of_evidence_and_its_label_never_stays_in_the_text(setup) -> None:
    answer, _, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                         chat(part_reply("12 hectares (G1).", "F1", "G1", "G9")), chat(part_reply("At 06:10.", "F2")),
                         text=AREA)
    assert "G1" not in answer.text
    lines = [item.split(" | ") for item in answer.evidence]
    assert [item[2] for item in lines if "ReadingGuide" in item[1]] == [SENTENCE]


def test_a_part_that_needs_only_the_guide_cites_the_guide(setup) -> None:
    answer, _, _ = setup(MenuProvider(), chat(kinds_reply((1, [GUIDE_ONLY]), (2, ["times"]))),
                         chat(part_reply("In hectares.", "G1")), chat(part_reply("At 06:10.", "F1")), text=AREA)
    assert [item.split(" | ")[2] for item in answer.evidence if "ReadingGuide" in item] == [SENTENCE]


def test_the_sentences_are_ranked_by_shared_words_one_for_each_section_and_cut() -> None:
    answering = run_settings().answering
    labels = {"G1": Label("G1", "S", "g.txt", None, "Areas are in hectares. Speed is in km per hour. Areas of parks."),
              "G2": Label("G2", "S", "g.txt", None, "Parks have an area and a name in hectares of land."),
              "E1": Label("E1", "S", "g.txt", None, "Area area area.")}
    found = guide_lines("What is the area in hectares?", SimpleNamespace(labels=labels), answering)
    # A tie is settled by the order of the sections.
    assert found == [("G1", "Areas are in hectares."), ("G2", "Parks have an area and a name in hectares of land.")]
    assert guide_lines("area hectares", SimpleNamespace(labels=labels), replace(answering, family_guide_sentences=1)
                       ) == found[:1]
    assert guide_lines("area hectares", SimpleNamespace(labels=labels),
                       replace(answering, family_guide_sentence_chars=10))[0] == ("G1", "Areas are")
    assert guide_lines("zzz", SimpleNamespace(labels=labels), answering) == []
    assert guide_lines("area", SimpleNamespace(labels={}), answering) == []
    assert guide_lines("area", None, answering) == []


def test_the_rebuilt_sheet_holds_the_same_guide_lines() -> None:
    labels = {"G1": Label("G1", "S", "g.txt", None, SENTENCE)}
    recognized = MenuRecognized({}, FACTS, None)
    sheets = rebuild_part_sheets(recognized, make_question(text="How many hectares is the area?"), [["count"]],
                                 run_settings(), lambda *args: None, SimpleNamespace(labels=labels))
    assert sheets == [f"F1 trips on the date is 12.\nG1 Guide: {SENTENCE}"]


def test_the_system_prompt_of_a_part_holds_the_rules_of_the_third_round() -> None:
    from genai_skopje.answering.prompts import load_prompts
    text = load_prompts().texts["family_part_system"]
    assert "The reading guide and the Context come before general knowledge" in text
    assert "never convert to AM/PM" in text
    assert "Answer only the current part; do not answer the other parts." in text
    assert "G1" in text


# One part, one answer.

def test_a_sentence_that_came_before_is_left_out_of_the_join(setup) -> None:
    answer, _, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                         chat(part_reply("There are 12 trips. All times are local.", "F1")),
                         chat(part_reply("all times are local! At 06:10.", "F2")))
    assert answer.text == "There are 12 trips. All times are local. At 06:10."


def test_a_sentence_with_the_main_fact_of_another_part_is_left_out_unless_it_is_a_fact_of_its_own_part(setup) -> None:
    answer, _, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                         chat(part_reply("There are 12 trips.", "F1")),
                         chat(part_reply("Also 12 trips run. At 06:10.", "F2")))
    assert answer.text == "There are 12 trips. At 06:10."


def test_a_sentence_with_a_value_that_is_also_a_fact_of_its_own_part_stays(setup) -> None:
    facts = {"count": [fact("trips", 12)], "times": [fact("first", "06:10"), fact("count", 12)]}
    answer, _, _ = setup(MenuProvider(facts), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                         chat(part_reply("There are 12 trips.", "F1")),
                         chat(part_reply("Also 12 trips run. At 06:10.", "F2")))
    assert answer.text == "There are 12 trips. Also 12 trips run. At 06:10."


def test_a_part_never_loses_its_whole_answer_to_the_join(setup) -> None:
    answer, _, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                         chat(part_reply("There are 12 trips.", "F1")), chat(part_reply("12 trips.", "F2")))
    assert answer.text == "There are 12 trips. 12 trips."


# The third and fourth rounds: the sentences of the whole guide, by their words.

def _guide(*texts: str) -> SimpleNamespace:
    return SimpleNamespace(labels={f"G{number}": Label(f"G{number}", "S", "g.txt", None, text)
                                   for number, text in enumerate(texts, 1)})


def test_the_two_best_sentences_of_the_whole_guide_are_taken_not_one_for_each_section() -> None:
    answering = run_settings().answering
    packed = _guide("Locations may be of several types, each on a level; Levels are numbered by their index.",
                    "Each level has a name.")
    found = guide_lines("What is the level index?", packed, answering)
    assert found == [("G1", "Levels are numbered by their index."), ("G2", "Each level has a name.")]


def test_the_sentences_end_at_a_semicolon_and_a_tie_goes_to_the_shorter() -> None:
    answering = run_settings().answering
    packed = _guide("A level is a floor of a station; a level index orders the floors.")
    assert guide_lines("level", packed, replace(answering, family_guide_sentences=1)) == [
        ("G1", "A level is a floor of a station")]


@pytest.mark.parametrize("part, sentence", [
    ("Which indices are used?", "The index is a number."), ("What is the vertex?", "The vertices are points."),
    ("Which child?", "The children are listed."), ("How many stories?", "A story is a floor."),
    ("Which boxes?", "A box is a unit."), ("Which buses?", "The bus is a vehicle.")])
def test_plurals_and_irregular_plurals_are_brought_to_one_form(part, sentence) -> None:
    found = guide_lines(part, _guide(sentence, "Nothing here."), run_settings().answering)
    assert found == [("G1", sentence)]


def test_the_irregular_forms_are_a_setting() -> None:
    answering = replace(run_settings().answering, family_irregular_plurals=())
    assert guide_lines("Which indices?", _guide("The index is a number."), answering) == []


def test_the_facts_of_the_kinds_come_by_turns_in_the_rebuilt_sheet_and_the_limit_cuts_the_last() -> None:
    facts = {"count": [fact("a", 1), fact("b", 2), fact("c", 3)], "times": [fact("x", 7), fact("y", 8)]}
    recognized = MenuRecognized({}, facts, None)
    sheets = rebuild_part_sheets(recognized, make_question(text="A?"), [["count", "times"]], run_settings(),
                                 lambda *args: None)
    assert sheets[0].splitlines() == ["F1 a is 1.", "F2 x is 7.", "F3 b is 2.", "F4 y is 8.", "F5 c is 3."]
    sheets = rebuild_part_sheets(recognized, make_question(text="A?"), [["count", "times"]],
                                 run_settings(family_part_facts=3), lambda *args: None)
    assert sheets[0].splitlines() == ["F1 a is 1.", "F2 x is 7.", "F3 b is 2."]


# Round 4: the other text passages of the question are candidates too, and a part of the guide only has its evidence.

POND = "How much water does the pond hold? What are the departure times of the trip?"
POND_SENTENCE = "The pond holds 3,400 cubic metres of water."


def test_the_text_passages_of_the_documents_are_candidates_with_the_guides_first_and_rows_and_cells_are_not() -> None:
    from genai_skopje.locators import Cell, Line, SheetRow
    answering = run_settings().answering
    labels = {"E1": Label("E1", "S", "n.txt", Line(3), "The pond holds water."),
              "E2": Label("E2", "S", "b.xlsx", SheetRow("Spend", 2), "pond water pond water"),
              "E3": Label("E3", "S", "b.xlsx", Cell("Spend", "B2"), "pond water"),
              "E3:B2": Label("E3:B2", "S", "b.xlsx", Cell("Spend", "B2"), "pond water"),
              "G1": Label("G1", "S", "g.txt", None, "The pond is a body of water.")}
    found = guide_lines("How much water is in the pond?", SimpleNamespace(labels=labels), answering)
    # The same score: the shorter sentence first.
    assert found == [("E1", "The pond holds water."), ("G1", "The pond is a body of water.")]
    # An equal score and length: the guide comes first.
    tie = {"E1": Label("E1", "S", "n.txt", Line(1), "Pond water."), "G1": Label("G1", "S", "g.txt", None, "Pond water!")}
    assert [label for label, _ in guide_lines("pond water", SimpleNamespace(labels=tie), answering)] == ["G1", "E1"]


def test_a_part_of_the_guide_only_without_a_named_label_gets_the_best_sentence_as_evidence(setup) -> None:
    answer, _, trace = setup(MenuProvider(), chat(kinds_reply((1, [GUIDE_ONLY]), (2, ["times"]))),
                             chat(part_reply("It holds 3,400 cubic metres.")), chat(part_reply("At 06:10.", "F1")),
                             text=POND)
    assert POND_SENTENCE in trace[0]["parts"][0]["sheet"]
    assert POND_SENTENCE in [item.split(" | ")[2] for item in answer.evidence if "notes.txt" in item]
    assert "E1" in trace[0]["cited"]


def test_a_named_label_of_a_document_gives_the_evidence_of_its_passage_and_never_stays_in_the_text(setup) -> None:
    answer, _, _ = setup(MenuProvider(), chat(kinds_reply((1, [GUIDE_ONLY]), (2, ["times"]))),
                         chat(part_reply("It holds 3,400 cubic metres (E1).", "E1", "E7")),
                         chat(part_reply("At 06:10.", "F1")), text=POND)
    assert "E1" not in answer.text
    assert POND_SENTENCE in [item.split(" | ")[2] for item in answer.evidence if "notes.txt" in item]


def test_a_part_with_facts_and_a_sentence_of_a_document_and_no_label_named_keeps_the_fact_fallback(setup) -> None:
    answer, _, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                             chat(part_reply("The pond holds water, as the files say.")),
                             chat(part_reply("At 06:10.", "F2")), text="How much water does the pond hold and "
                             "how many trips run on the date? What are the departure times of the trip?")
    assert trace[0]["cited"][:1] == ["F1"]
    assert any("trips on the date" in item for item in answer.evidence)
