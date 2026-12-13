"""The catalogue kind and the guide kind."""

from pathlib import Path

from genai_skopje.designs.provider import DesignsProvider
from designs.designsfixtures import design_sources, facts, question, recognize, sentences, settings, write


def test_a_variable_named_by_its_name_or_by_its_description(tmp_path: Path) -> None:
    for text in ("What does R1 stand for, and what are its units?", "In which units is the yield rate given?"):
        _, rec = recognize(tmp_path, text)
        assert rec.sure_kinds(text)[0] == "catalogue"
        first = facts(rec, "catalogue", text)[0]
        assert first.sentence == ("R1 stands for Yield Rate: its role is Target, its type is Real, its units are kg "
                                  "and its missing values are no.")
        assert first.keys == ("Target", "Real", "kg", "no")
        assert first.refs[0].field == "ptr\x1fpayload\x1fvariables\x1f4"


def test_units_and_missing_values_that_are_not_given(tmp_path: Path) -> None:
    for text in ("Are there missing values in the fin depth, and what is its role?", "What is the type and unit of F2?"):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "catalogue", text)[0]
        assert first.sentence == ("F2 stands for Fin Depth: its role is Feature, its type is Whole, its units are not "
                                  "given and its missing values are no.")
        assert first.keys == ("Feature", "Whole", "not given", "no")
    _, rec = recognize(tmp_path, "Does the purity score have missing values?")
    assert facts(rec, "catalogue", "Does the purity score have missing values?")[0].keys == ("Target", "Real", "not given", "yes")


def test_a_variable_without_a_description_type_or_missing_values(tmp_path: Path) -> None:
    sources = {"D1": write(tmp_path, "D1", "V.json", b'{"variables": [{"name": "A1", "role": "Feature"}, '
                                                      b'{"name": "T", "role": "Target"}]}'),
               "D2": write(tmp_path, "D2", "V.csv", b"A1,T\n1,2\n")}
    text = "What is the role of A1?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    first = facts(rec, "catalogue", text)[0]
    assert first.sentence == "A1: its role is Feature, its type is not given, its units are not given and its missing values are not given."
    assert [item.name for item in facts(rec, "catalogue", text)] == ["catalogue variable A1"]


def test_the_fields_of_the_data_set_the_part_asks_about(tmp_path: Path) -> None:
    for text, name, value in (("What is the row count of the data set?", "row_total", "10"),
                              ("What is the input total?", "input_total", "4"),
                              ("Are gaps present in the data set?", "gaps_present", "no")):
        _, rec = recognize(tmp_path, text)
        found = facts(rec, "catalogue", text)
        assert found[0].sentence == f"The data-set field {name} of the catalogue is {value}."
        assert found[0].keys == (value,)
        assert found[0].refs[0].field == f"ptr\x1fpayload\x1f{name}"


def test_the_counts_of_variables_by_role(tmp_path: Path) -> None:
    for text in ("How many variables does the catalogue list?", "What is the total number of variables by role?"):
        _, rec = recognize(tmp_path, text)
        found = facts(rec, "catalogue", text)
        counts = [item for item in found if item.name == "catalogue role counts"][0]
        assert counts.sentence == ("The catalogue lists 8 variables: 4 with the role Feature, 2 with the role Target and 2 "
                                   "with another role.")
        assert counts.keys == ("8", "4", "2")


def test_a_catalogue_at_the_top_level_has_no_fields(tmp_path: Path) -> None:
    text = "What is the row count?"
    _, rec = recognize(tmp_path, text, wrapped=False)
    found = facts(rec, "catalogue", text)
    assert [item.name for item in found] == ["catalogue role counts"]
    assert found[0].refs[0].field == "ptr"


def test_the_sentences_of_the_guide_that_share_the_rarest_words_with_the_part(tmp_path: Path) -> None:
    for text in ("What does the guide say about the cells below the data?", "Are cells below the data meaningful?"):
        _, rec = recognize(tmp_path, text)
        found = facts(rec, "guide_notes", text)
        assert found[0].sentence == ("The reading material (Test_Guide.txt, line 3) says: Cells below the data are formatting "
                                     "only and carry no meaning.")
        assert (found[0].refs[0].file, found[0].refs[0].row, found[0].refs[0].field) == ("D4", 3, "line")
        assert found[0].keys == ()


def test_the_guide_reads_the_long_text_of_the_catalogue_too(tmp_path: Path) -> None:
    text = "Which settings does this study vary in its grid?"
    _, rec = recognize(tmp_path, text)
    found = facts(rec, "guide_notes", text)
    assert found[0].sentence.startswith("The reading material (the catalogue) says: The runs form a partial grid")
    assert found[0].refs[0].field == "ptr\x1fpayload\x1fabstract"
    assert len(found) <= 4


def test_a_tie_keeps_the_document_order_and_a_part_without_shared_words_has_no_note(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, extra=False)
    sources["D4"] = write(tmp_path, "D4", "Test_Guide.txt", ("Alpha is here. Beta is there.\n" + "word " * 100 + "gamma.\n").encode())
    text = "Tell me about alpha and beta."
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    found = [item.sentence for item in facts(rec, "guide_notes", text)]
    assert found[0].endswith("Alpha is here.")
    assert found[1].endswith("Beta is there.")
    long = facts(rec, "guide_notes", "gamma delta epsilon")[0].sentence
    assert long.endswith("...")
    assert len(long) < 400
    assert facts(rec, "guide_notes", "zzz yyy xxx") == []
    _, bare = recognize(tmp_path, "x", guide=False)
    assert [item.name for item in facts(bare, "guide_notes", "study panel")] == ["guide sentence"]
    nothing = design_sources(tmp_path, guide=False, extra=False)
    nothing["D1"] = write(tmp_path, "D1", "Test_Variables.json", b'{"variables": [{"name": "F1", "role": "Feature"}, '
                                                                 b'{"name": "R1", "role": "Target"}]}')
    nothing["D3"] = write(tmp_path, "D3", "Test_Runs.csv", b"F1,R1\n1,2\n")
    del nothing["D2"]
    empty = DesignsProvider().recognize(question(nothing), nothing, tmp_path, [], settings())
    assert facts(empty, "guide_notes", "anything") == []
    assert "guide_notes" not in empty.sure_kinds("anything")


def test_a_follow_up_part_with_few_words_is_ranked_by_the_words_of_the_whole_question(tmp_path: Path) -> None:
    for text in ("Which settings does this study vary in its grid? Is that so, really?",
                 "Which settings does this study vary in its grid? And then?"):
        _, rec = recognize(tmp_path, text)
        follow_up = rec.parts[1]
        found = facts(rec, "guide_notes", follow_up)
        assert found[0].sentence.startswith("The reading material (the catalogue) says: The runs form a partial grid")
    lone = "Is that so, really?"
    _, rec = recognize(tmp_path, lone)
    assert facts(rec, "guide_notes", lone) == []


def test_several_variables_named_for_the_same_field_get_one_first_fact(tmp_path: Path) -> None:
    for text in ("What are the units of R1 and R2?", "In which units are the yield rate and the purity score given?"):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "catalogue", text)[0]
        assert first.sentence == ("R1 (Yield Rate): units kg; R2 (Purity Score): units not given in the catalogue (null).")
        assert first.keys == ("not given", "Yield Rate", "Purity Score")
    text = "What is the role of F1 and F2 and F3?"
    _, rec = recognize(tmp_path, text)
    assert facts(rec, "catalogue", text)[0].sentence == (
        "F1 (Panel Angle), F2 (Fin Depth), F3 (Spacing Ratio): role Feature.")
    text = "What are the role and the units of R1 and R2?"
    _, rec = recognize(tmp_path, text)
    assert facts(rec, "catalogue", text)[0].name == "catalogue variable R1"
    text = "Describe F1 and F2."
    _, rec = recognize(tmp_path, text)
    assert facts(rec, "catalogue", text)[0].sentence == "F1 (Panel Angle): description Panel Angle; F2 (Fin Depth): description Fin Depth."


def test_the_guide_kind_is_a_reserve_kind_only_when_there_is_a_guide(tmp_path: Path) -> None:
    text = "What does the guide say about the cells below the data?"
    _, rec = recognize(tmp_path, text)
    assert "guide_notes" in rec.sure_kinds(text)
    assert rec.reserve_kinds(text) == ["guide_notes"]
    nothing = design_sources(tmp_path, guide=False, extra=False)
    nothing["D1"] = write(tmp_path, "D1", "Test_Variables.json", b'{"variables": [{"name": "F1", "role": "Feature"}, '
                                                                 b'{"name": "R1", "role": "Target"}]}')
    nothing["D3"] = write(tmp_path, "D3", "Test_Runs.csv", b"F1,R1\n1,2\n")
    del nothing["D2"]
    empty = DesignsProvider().recognize(question(nothing), nothing, tmp_path, [], settings())
    assert "guide_notes" not in empty.sure_kinds(text) and empty.reserve_kinds(text) == []
