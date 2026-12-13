"""The menu of the family `geocat`: eight kinds, the kinds the program is sure of for a part (decided by the entities and
by general words for the quantity), the parts that ask for a judgement (found by grammar), and the facts of the whole
question."""

import pytest

from genai_skopje.geocat.menu import KINDS, _interpretive, facts_of_kind, sure_kinds_of
from geocatfixtures import PROJECTED, recognized

WHOLE = "How many records does the ledger file hold? Could I call that a census?"


@pytest.fixture
def rec(tmp_path):
    return recognized(tmp_path, WHOLE)


def sure(rec, part: str, whole: str | None = None) -> list[str]:
    return sure_kinds_of(rec.world, part, whole or part)


# --- the menu ----------------------------------------------------------------------------------------------------

def test_the_menu_is_eight_kinds_with_plain_descriptions() -> None:
    assert [k.id for k in KINDS] == ["overview", "record_counts", "id_keys", "distance", "shapes", "record_lookup",
                                     "catalogue", "doc"]
    assert len({k.id for k in KINDS}) == 8
    assert all(k.description.endswith(".") and "QX" not in k.description for k in KINDS)


def test_every_kind_of_the_menu_gives_facts_or_nothing_and_never_fails(rec) -> None:
    for kind in KINDS:
        found = facts_of_kind(rec.world, WHOLE, kind.id, "Count the ledger file.", 8)
        assert isinstance(found, list)
    assert facts_of_kind(rec.world, WHOLE, "no_such_kind", "x", 8) == []


# --- parts that ask for a judgement are found by grammar -------------------------------------------------------

@pytest.mark.parametrize("part", [
    "Is the ledger meant to cover everything?",
    "Count the rows. Does that make them trees?",
    "Which rows lack a year, and should we drop them?",
    "Compare row_no 1 across the files: could these be the same tree?",
    "I used the ledger today; have the positions changed since then?",
    "What is the total, and would a new row change it?",
    "Why do the counts differ?",
    "Explain the gap between the two files.",
    "May I say the points were measured, or might they be estimated?",
    "Count the rows; must we exclude any?",
])
def test_a_part_that_starts_a_sentence_or_clause_with_an_auxiliary_and_a_subject_is_interpretive(part) -> None:
    assert _interpretive(part)


@pytest.mark.parametrize("part", [
    "How many records are within 20 m of QX-110?",
    "Which ledger rows are on Example Lane 7, and tally the ones lacking a year.",
    "Give the count that remains, plus the number we dropped.",
    "Which tree is the nearest to QX-110?",
    "How many records are there in the ledger file?",
    "List what has been planted since 2000.",
])
def test_a_part_that_only_asks_for_a_number_is_not_interpretive(part) -> None:
    assert not _interpretive(part)


def test_the_grammar_needs_a_subject_after_the_auxiliary() -> None:
    assert not _interpretive("Do.")
    assert _interpretive("Do rows exist?")


def test_no_verb_of_a_question_makes_a_part_interpretive_by_itself() -> None:
    for verb in ("describe", "label", "report", "use", "treat", "justify", "substitute", "mix", "safely"):
        assert not _interpretive(f"Please {verb} the ledger file.")


# --- the kinds the program is sure of ------------------------------------------------------------------------------

def test_counting_files_by_name(rec) -> None:
    assert sure(rec, "How many records does the census file hold?") == ["overview"]


def test_a_value_and_a_quantity_word_give_record_counts(rec) -> None:
    assert sure(rec, "How many ledger rows are on Example Lane 7?") == ["record_counts"]


def test_a_radius_and_an_id_give_distance(rec) -> None:
    assert sure(rec, "How many ledger records are within 20 m of QX-110?") == ["distance"]


def test_an_area_word_and_ids_in_a_drawing_give_shapes(rec) -> None:
    assert sure(rec, "Which of QX-101 and QX-103 has the larger area?") == ["shapes"]


def test_a_prefix_and_a_field_give_id_keys(rec) -> None:
    assert sure(rec, "Strip REG_ from the census ids and compare with tree_no in the ledger.") == ["id_keys"]


def test_a_field_and_a_number_give_record_lookup(rec) -> None:
    assert sure(rec, "Look at row_no 3 in each file.") == ["record_lookup"]


def test_a_year_word_alone_gives_the_catalogue(rec) -> None:
    assert sure(rec, "Which years deserve a note?") == ["catalogue"]


@pytest.mark.parametrize("part", [
    "Would a reviewer accept the ledger positions for fieldwork scheduled from 2031 on?",
    "Have the ledger coordinates been updated since 2020?",
])
def test_a_non_count_time_question_does_not_trigger_year_threshold_record_counts(rec, part: str) -> None:
    kinds = sure(rec, part)
    assert "record_counts" not in kinds
    assert kinds == ["doc", "catalogue"]


@pytest.mark.parametrize("part", [
    "Count the ledger entries from 2000 onwards.",
    "Which ledger rows have plant_year since 2000?",
])
def test_a_year_threshold_with_count_or_year_field_triggers_record_counts(rec, part: str) -> None:
    assert sure(rec, part) == ["record_counts"]


def test_a_judgement_gets_the_documents_after_the_computed_kinds(rec) -> None:
    assert sure(rec, "How many ledger rows are on Example Lane 7, and can I call them street trees?") == [
        "record_counts", "doc", "catalogue"]


def test_a_judgement_with_no_entity_of_its_own_gets_the_documents_only(rec) -> None:
    whole = "How many ledger rows are on Example Lane 7? Could I call them complete?"
    assert sure(rec, "Could I call them complete?", whole) == ["doc", "catalogue"]


def test_a_part_that_names_nothing_gets_no_kind(rec) -> None:
    assert sure(rec, "What is the weather like?") == []


def test_overview_gives_way_to_a_more_specific_kind(rec) -> None:
    assert sure(rec, "How many ledger rows are on Example Lane 7?") == ["record_counts"]
    assert sure(rec, "What is the total of the ledger file for Example Lane 7?") == ["record_counts", "overview"]


def test_an_id_with_a_distance_word_is_a_distance_not_a_lookup(rec) -> None:
    assert "record_lookup" not in sure(rec, "Which ledger record is nearest to QX-110?")


def test_an_id_alone_is_a_lookup(rec) -> None:
    assert sure(rec, "What is recorded for QX-101?") == ["record_lookup"]


def test_a_part_without_its_own_entities_inherits_those_of_the_whole_question(rec) -> None:
    whole = "For QX-101, how tall is the Stem part? What does that say about the other numbers on record?"
    assert sure(rec, "What does that say about the other numbers on record?", whole) == ["record_lookup"]


def test_no_planar_kind_without_a_verified_projected_crs(tmp_path) -> None:
    bare = recognized(tmp_path, WHOLE, context="Nothing about a system.")
    assert sure(bare, "How many ledger records are within 20 m of QX-110?") == ["overview"]
    assert sure(bare, "Which ledger record is nearest to QX-110?") == []
    assert sure(bare, "Which of QX-101 and QX-103 has the larger area?") == []
    assert sure(bare, "What is the total number of records in the ledger file?") == ["overview"]


def test_the_projected_crs_is_read_from_the_context_text(tmp_path) -> None:
    rec_ = recognized(tmp_path, WHOLE, context=f"Use {PROJECTED} metres.")
    assert sure(rec_, "How many ledger records are within 20 m of QX-110?") == ["distance"]


# --- the facts of the whole question -----------------------------------------------------------------------------

def test_the_facts_of_the_whole_question_use_the_sure_kinds(tmp_path) -> None:
    rec_ = recognized(tmp_path, "How many records does the ledger file hold?")
    found = rec_.facts(None)
    assert found[0].topic == "overview" and found[0].value == 30


def test_the_facts_of_a_question_with_no_sure_kind_come_from_the_general_kinds(tmp_path) -> None:
    rec_ = recognized(tmp_path, "Tell me about the ledger file.")
    assert rec_.facts(None)[0].topic == "overview"


def test_every_kind_populates_valid_literal_fact_keys(tmp_path) -> None:
    prompts = {
        "overview": "How many records does the ledger file hold?",
        "record_counts": "How many ledger rows are on Example Lane 7?",
        "id_keys": "How do the census ids split by prefix REG_ and LID_?",
        "distance": "How many ledger records lie within 25 m of QX-101?",
        "shapes": "Which of QX-101 and QX-103 has the largest polygon area?",
        "record_lookup": "What is the Z span of QX-101 in the parts file?",
        "catalogue": "What is the update interval of the ledger listing?",
        "doc": "Which sentence mentions pelorix about the ledger?",
    }
    for kind, question in prompts.items():
        rec_ = recognized(tmp_path / kind, question)
        found = facts_of_kind(rec_.world, question, kind, question, 5)
        assert found, kind
        if kind != "doc":
            assert found[0].keys, f"{kind} main fact missing keys"
        for item in found:
            assert len(item.keys) <= 4, (kind, item.keys)
            for key in item.keys:
                assert key in item.sentence, (kind, key, item.sentence)
