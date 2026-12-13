"""Review 2 of the program's periods (exp/p4, 29.11.2026): a year is sure only in a whitelist of forms; a number after
"than", "at", "on" or a comparative is no year; a part is sure only of its own piece with no other part's words in it;
a range is old and new of a change only after "from"/"between" or with a change word; a snake_case "_id" column is an
identifier. Invented questions only."""

import pytest

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_periods import (AGREE, KEPT, PROGRAM, apply_periods, decide_periods,
                                                    read_expressions)
from genai_skopje.answering.understanding import Filter, Part, Understanding

LEXICON = load_lexicon()
SETTINGS = load_answering_settings()
WORDS = SETTINGS.expected_answer_part_words
YEARS = (SETTINGS.program_periods_min_year, SETTINGS.program_periods_max_year)


def _settle(question: str, *parts: Part) -> tuple[list[str], list[str], Understanding]:
    reading = Understanding(parts, "count")
    decisions = decide_periods(reading, question, "", LEXICON, part_words=WORDS, years=YEARS)
    fixed, _ = apply_periods(reading, decisions, LEXICON, ())
    return [item.decision for item in decisions], [item.reason for item in decisions], fixed


@pytest.mark.parametrize("question", [
    "Which trees are older than 1950?",
    "Which buses are newer than 2010?",
    "Which parcels have a value greater than 2000?",
    "Which parks are larger than 2000?",
    "Which shop is at 2019 Partizanska Street?",
    "Which shop is on 2019 Ilindenska?",
])
def test_a_number_after_than_at_on_or_a_comparative_is_no_year(question: str) -> None:
    assert read_expressions(question, LEXICON, years=YEARS) == ()


def test_guard_an_open_word_that_ends_in_than_still_opens_its_year() -> None:
    found = read_expressions("How many benches were painted earlier than 2015?", LEXICON, years=YEARS)

    assert [(item.text, item.bound) for item in found] == [("earlier than 2015", "end_exclusive")]


@pytest.mark.parametrize("question", [
    "Which district has a population of 2000 people?",
    "Which school is for 2000 children?",
    "Which projects got grants of 2000 euro?",
])
def test_a_year_followed_by_a_noun_is_never_sure(question: str) -> None:
    decisions, reasons, fixed = _settle(question, Part("COUNT", "places", "place"))

    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and fixed.parts[0].filters == ()


# Strict years (the owner's decision of 30.11.2026): before a preposition or a clause word a year is no longer sure; it
# only agrees with the model's own year.
def test_a_year_before_a_preposition_or_a_clause_word_only_agrees_with_the_model_s_year() -> None:
    for question in ("How many permits were issued in 2019 in Centar?",
                     "How many permits were there in 2019 when the plan changed?"):
        year = Filter("year", "2019")
        decisions, reasons, fixed = _settle(question, Part("COUNT", "permits", "permit"))
        agreed, _, kept = _settle(question, Part("COUNT", "permits", "permit", filters=(year,)))
        assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and fixed.parts[0].filters == ()
        assert agreed == [AGREE] and kept.parts[0].filters == (year,)


@pytest.mark.parametrize(("question", "first", "second"), [
    ("How many trees were planted in 2015, and how many trees were cut in 2019?",
     Part("COUNT", "trees cut", "tree"), Part("COUNT", "trees planted", "tree")),
    ("How many benches on the street were painted in 2015, and how many lamps on the street were fixed in 2019?",
     Part("COUNT", "lamps", "street"), Part("COUNT", "benches", "street")),
])
def test_a_piece_with_another_part_s_words_is_never_sure_for_a_reordered_part(question: str, first: Part,
                                                                               second: Part) -> None:
    decisions, reasons, fixed = _settle(question, first, second)

    assert (decisions, reasons) == ([KEPT, KEPT], ["shared", "shared"]) and fixed.parts == (first, second)


def test_a_range_without_from_or_between_or_a_change_word_is_no_sure_old_and_new() -> None:
    decisions, reasons, fixed = _settle("What was the difference in trees in 2015 to 2019?",
                                        Part("CHANGE", "trees", "tree"))

    assert (decisions, reasons) == ([KEPT], ["change_order"]) and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


def test_a_snake_case_id_column_is_an_identifier() -> None:
    permit = Filter("permit_id", "2019")

    decisions, _, fixed = _settle("How many trips ran in 2019?", Part("COUNT", "trips", "trip", filters=(permit,)))

    assert decisions == [PROGRAM] and fixed.parts[0].filters == (permit, Filter("year", "2019"))
