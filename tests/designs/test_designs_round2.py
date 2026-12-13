"""Round 2: structure only for settings, a sheet word next to a row or cell is a reference, a variable named by one distinctive
word of its description, the reverse fact with such a name, literal layout keys, and the guide ranked by word roots."""

from pathlib import Path

import pytest

from genai_skopje.designs.entities import mentions
from genai_skopje.designs.guide_facts import root
from genai_skopje.designs.kinds import GUIDE_KIND
from genai_skopje.designs.load import find_design
from genai_skopje.designs.provider import DesignsProvider
from genai_skopje.designs.words import words
from designs.designsfixtures import design_sources, facts, js, question, recognize, settings, write

W = words()
CATALOGUE = {"variables": [{"name": "A", "role": "Feature", "description": "Panel Angle"},
                           {"name": "B", "role": "Feature", "description": "Panel Spacing"},
                           {"name": "C", "role": "Feature", "description": "Flap Tilt"},
                           {"name": "T", "role": "Target", "description": "Yield Rate"}]}


def small(tmp_path: Path, guide: bytes | None = None):
    sources = {"D1": write(tmp_path, "D1", "V.json", js(CATALOGUE)),
               "D2": write(tmp_path, "D2", "V.csv", b"A,B,C,T\n1,1,1,5\n1,2,1,6\n2,1,2,7\n2,2,2,8\n")}
    if guide is not None:
        sources["D3"] = write(tmp_path, "D3", "Notes_Guide.txt", guide)
    return sources, find_design(question(sources), sources, tmp_path, settings().readers, W)


def test_a_variable_is_named_by_one_word_of_its_description_that_no_other_has(tmp_path: Path) -> None:
    _, design = small(tmp_path)
    assert mentions(design, "Is the spacing setting varied?", W).variables == ("B",)
    assert mentions(design, "Does the tilt-bar setting matter?", W).variables == ("C",)
    assert mentions(design, "How is the Panel used?", W).variables == ()
    assert mentions(design, "the yields and the panel spacing", W).variables == ("T", "B")
    assert mentions(design, "The angle of it", W).variables == ("A",)


def test_a_response_named_does_not_make_structure_sure_and_the_analysis_kinds_come_first(tmp_path: Path) -> None:
    for text in ("Which F1 value is present when R1 is smallest?", "Which value of the panel angle is represented where the yield rate is lowest?"):
        _, rec = recognize(tmp_path, text)
        sure = rec.sure_kinds(text)
        assert sure.index("extremes") < sure.index("structure")
    for text in ("How many distinct R1 and R2 pairs are present?", "Which distinct yield rate and purity score values are present?"):
        _, rec = recognize(tmp_path, text)
        assert "structure" not in rec.sure_kinds(text)
        assert facts(rec, "structure", text) == []
    text = "Tally the pairs of R1 with F3 that appear."
    _, rec = recognize(tmp_path, text)
    assert [item.name for item in facts(rec, "structure", text)] == ["structure distinct F3"]


def test_a_sheet_word_next_to_a_row_or_a_cell_is_a_reference_not_layout(tmp_path: Path) -> None:
    for text in ("What is F1 in worksheet row 14?", "In worksheet rows 14 and 17, what is F1?", "What does worksheet cell D9 hold?",
                 "What is in workbook row 3 of the sheet row list?"):
        _, rec = recognize(tmp_path, text)
        assert "layout" not in rec.sure_kinds(text), text
    for text in ("Which worksheet holds the data?", "What range do the data cover on the sheet, and is anything blank?"):
        _, rec = recognize(tmp_path, text)
        assert "layout" in rec.sure_kinds(text), text


def test_the_reverse_clause_is_first_when_one_of_two_variables_is_named_by_a_description_word(tmp_path: Path) -> None:
    sources, design = small(tmp_path)
    for text, expected in (("Can the spacing vary while A stays fixed?", "A values that occur with more than one B value: 2 of 2; "),
                           ("Keeping A held constant, can the spacing vary?", "B values that occur with more than one A value: 2 of 2; ")):
        rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
        assert facts(rec, "structure", text)[0].sentence.startswith(expected)


def test_the_blank_count_key_is_the_literal_of_the_sentence(tmp_path: Path) -> None:
    for text in ("How many cells are blank in G3:J6?", "Count the blank cells within B3:C5."):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "layout", text)[0]
        total = first.keys[1]
        assert f"{total} cells are blank" in first.sentence
        assert total.split(" of ")[1].isdigit()


def test_word_roots_join_the_forms_of_one_word() -> None:
    assert {root(word) for word in ("simulate", "simulates", "simulated", "simulating", "simulation", "simulations")} == {"simulat"}
    assert root("varies") == "vary"
    assert root("vary") == "vary"
    assert root("runs") == "run"
    assert root("go") == "go"


@pytest.mark.parametrize("text", ["When was it simulated?", "Does the model simulate stable behaviour?"])
def test_the_guide_is_ranked_by_word_roots(tmp_path: Path, text: str) -> None:
    sources, design = small(tmp_path, b"The simulation was stable. Other notes concern wiring only.\n")
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    found = facts(rec, GUIDE_KIND, text)
    assert found[0].sentence == "The reading material (Notes_Guide.txt, line 1) says: The simulation was stable."


@pytest.mark.parametrize("second", ["Count the combinations of the two that appear in the table; at which F3 does the spacing take 5?",
                                    "Give the pairs found in the runs, and where does the spacing equal 5?"])
def test_a_follow_up_about_pairs_takes_the_settings_of_the_earlier_parts(tmp_path: Path, second: str) -> None:
    text = f"Look at F3 and F4 together? {second}"
    _, rec = recognize(tmp_path, text)
    follow_up = rec.parts[1]
    first = facts(rec, "structure", follow_up)[0]
    assert first.sentence.startswith("F3 and F4 occur in 2 distinct pairs of the 4 possible")
    assert first.keys == ("2", "4")


@pytest.mark.parametrize("text", ["How should the total of the yield be interpreted?", "What does the total yield mean, read how?"])
def test_a_line_that_only_lists_the_variables_is_not_a_guide_note(tmp_path: Path, text: str) -> None:
    guide = (b"F1=Panel Angle;F2=Panel Spacing;R1=Yield Rate;R2=Yield Rate\n"
             b"Read the total yield as a sum over the runs, never as an average.\n")
    sources, design = small(tmp_path, guide)
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    sentences = [item.sentence for item in facts(rec, GUIDE_KIND, text)]
    assert sentences[0] == "The reading material (Notes_Guide.txt, line 2) says: Read the total yield as a sum over the runs, never as an average."
    assert not any("F1=Panel" in item for item in sentences)
