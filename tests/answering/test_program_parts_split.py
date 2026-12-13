"""Phase 2 of the program's parts (experiment of 29.11.2026), without any model: the parts of the answer, one for each
element it must state, with the answer type of each, as 1 to 3 candidate splits, the most certain first. Invented
questions only, general English structures."""

import pytest

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_parts import PartWords, split_candidates

LEXICON = load_lexicon()
WORDS = PartWords.from_settings(load_answering_settings())


def _split(question: str, context: str = "", most: int = 3):
    return split_candidates(question, context, LEXICON, WORDS, most)


def _types(split) -> list[str]:
    return [part.answer_type for part in split.parts]


def test_a_question_of_one_clause_is_one_certain_part() -> None:
    found = _split("How many benches are in the riverside park?")

    assert found.certain and len(found.splits) == 1
    assert _types(found.splits[0]) == ["count"]
    assert found.splits[0].parts[0].span == "How many benches are in the riverside park?"


def test_a_superlative_pair_with_their_values_is_four_parts_entity_then_value() -> None:
    found = _split("Which ward has the highest share of solar roofs and which the lowest, and what are the shares?")

    assert found.certain and len(found.splits) == 1
    parts = found.splits[0].parts
    assert _types(found.splits[0]) == ["text", "percentage", "text", "percentage"]
    assert [part.hint for part in parts] == ["MAX", "MAX", "MIN", "MIN"]


def test_a_superlative_pair_in_one_clause_is_two_entities() -> None:
    found = _split("Which wards have the highest and the lowest number of bus stops?")

    assert found.certain
    assert _types(found.splits[0]) == ["text", "text"]
    assert [part.hint for part in found.splits[0].parts] == ["MAX", "MIN"]


def test_a_pair_then_a_plural_pronoun_inherits_the_type_of_the_measure() -> None:
    found = _split("Which depots have the largest and the smallest proportion of electric buses, and what are they?")

    assert _types(found.splits[0]) == ["text", "percentage", "text", "percentage"]


def test_which_x_and_what_y_is_two_parts() -> None:
    found = _split("Which depot has the most buses, and what is the average age of its fleet?")

    assert found.certain
    assert _types(found.splits[0]) == ["text", "decimal"]
    assert [part.hint for part in found.splits[0].parts] == ["MAX", "MAX"]


def test_how_many_and_what_share_of_them_is_two_parts() -> None:
    found = _split("How many permits were issued in 2021, and what share of them were for schools?")

    assert found.certain
    assert _types(found.splits[0]) == ["count", "percentage"]
    assert [part.hint for part in found.splits[0].parts] == ["", ""]


def test_a_yes_no_question_with_a_request_for_the_value_is_two_parts() -> None:
    found = _split("Did the library budget exceed 2 million? Give the amount.")

    assert found.certain
    assert _types(found.splits[0]) == ["yes_no", "decimal"]
    assert found.splits[0].parts[1].span == "Give the amount."


def test_a_yes_no_question_and_by_how_much_is_two_parts() -> None:
    found = _split("Is the north lake deeper than the south lake, and by how much?")

    assert _types(found.splits[0]) == ["yes_no", "decimal"]


def test_an_entity_and_its_value_is_two_parts() -> None:
    found = _split("Name the bridge with the largest span and its length.")

    assert found.certain
    assert _types(found.splits[0]) == ["text", "decimal"]
    assert [part.span for part in found.splits[0].parts] == ["Name the bridge with the largest span", "its length."]


def test_a_list_and_their_values_is_two_candidates_the_split_first() -> None:
    found = _split("List the playgrounds in the old town and their areas.")

    assert not found.certain
    assert [_types(split) for split in found.splits] == [["list", "list"], ["list"]]


def test_a_request_of_the_same_type_after_a_question_is_two_candidates_merged_first() -> None:
    found = _split("How many kiosks are open? Give the count.")

    assert not found.certain
    assert [_types(split) for split in found.splits] == [["count"], ["count", "count"]]
    assert found.splits[0].parts[0].span == "How many kiosks are open? Give the count."


def test_a_request_of_another_type_after_a_question_is_two_candidates_split_first() -> None:
    found = _split("How many kiosks are open? Give the share of them in the centre.")

    assert [_types(split) for split in found.splits] == [["count", "percentage"], ["count"]]


def test_both_values_after_a_yes_no_question_are_two_values() -> None:
    found = _split("Is the east car park larger than the west car park? Give both areas.")

    assert found.certain
    assert [_types(split) for split in found.splits] == [["yes_no", "decimal", "decimal"]]


def test_the_decimals_asked_go_only_to_a_number_that_is_not_a_count() -> None:
    found = _split("How many trees were planted, and what percentage of them are oaks?",
                   "Round percentages to 1 decimal place.")

    assert [(part.answer_type, part.decimals) for part in found.splits[0].parts] == [("count", None),
                                                                                    ("percentage", 1)]


def test_no_decimals_when_none_are_asked() -> None:
    found = _split("What percentage of the trees are oaks?")

    assert [(part.answer_type, part.decimals) for part in found.splits[0].parts] == [("percentage", None)]


def test_a_part_of_unknown_shape_is_never_certain() -> None:
    found = _split("Tell me about the tram line.")

    assert not found.certain
    assert len(found.splits) == 1 and not found.splits[0].parts[0].typed


def test_a_first_piece_without_a_question_word_goes_with_the_next() -> None:
    found = _split("In the old town, how many fountains work?")

    assert found.certain
    assert [part.span for part in found.splits[0].parts] == ["In the old town, how many fountains work?"]


def test_a_later_piece_of_unknown_shape_after_a_possessive_may_be_a_part_or_not() -> None:
    found = _split("How many parks are in the ward and their names?")

    assert not found.certain
    assert [_types(split) for split in found.splits] == [["count", "text"], ["count"]]
    assert found.splits[1].parts[0].span == "How many parks are in the ward and their names?"


@pytest.mark.parametrize("most", [1, 2])
def test_no_more_candidates_than_the_setting(most: int) -> None:
    found = _split("List the playgrounds in the old town and their areas.", most=most)

    assert len(found.splits) == most and not found.certain


def test_an_empty_question_is_no_split() -> None:
    found = _split("   ")

    assert found.splits == () and not found.certain


def test_a_yes_no_question_and_a_question_for_a_value_of_unknown_shape_is_two_parts() -> None:
    found = _split("Is the number of trees above 500 and what is the exact number?")

    assert found.certain
    assert _types(found.splits[0]) == ["yes_no", "decimal"]


def test_a_later_question_of_unknown_shape_may_be_a_part_or_not() -> None:
    found = _split("When was the bridge opened and what is its length?")

    assert not found.certain
    assert [_types(split) for split in found.splits] == [["date", "decimal"], ["date"]]


def test_a_request_after_a_condition_is_a_part_of_its_own() -> None:
    found = _split("Does the river cross the ward? If yes, name the bridge.")

    assert found.certain
    assert [(part.span, part.answer_type) for part in found.splits[0].parts] == [
        ("Does the river cross the ward", "yes_no"), ("name the bridge.", "text")]


def test_a_question_after_a_condition_is_a_part_of_its_own() -> None:
    found = _split("Was the fountain repaired in 2020? If so, how many jets were replaced?")

    assert [(part.span, part.answer_type) for part in found.splits[0].parts] == [
        ("Was the fountain repaired in 2020", "yes_no"), ("how many jets were replaced?", "count")]


def test_a_superlative_pair_of_numbers_is_two_numbers() -> None:
    found = _split("What are the highest and the lowest shares of cyclists?")

    assert found.certain
    assert [(part.answer_type, part.hint) for part in found.splits[0].parts] == [("percentage", "MAX"),
                                                                                ("percentage", "MIN")]


def test_values_that_refer_back_to_counted_entities_are_counts() -> None:
    found = _split("Which wards have the highest and the lowest number of bus stops, and what are they?")

    assert _types(found.splits[0]) == ["text", "count", "text", "count"]


def test_a_word_that_only_starts_like_a_percent_word_is_no_percentage() -> None:
    # Review 1 of phases 2-3: "shared" is no "share".
    assert _types(_split("What is the total length of shared paths?").splits[0]) == ["decimal"]


def test_the_plural_of_a_percent_word_is_a_percentage() -> None:
    assert _types(_split("Which wards are above 10 percent, and what are their shares?").splits[0])[-1] == "percentage"


def test_the_most_common_thing_is_a_name_not_a_number() -> None:
    # Review 1 of phases 2-3: "most common" asks which, not a maximum value.
    found = _split("What is the most common tree species in the park?")

    assert _types(found.splits[0]) == ["text"]


# Review 1 of phases 2-3: a split is certain only when every boundary is strong evidence; a weak one goes to the
# model's choice with both readings among the candidates.
@pytest.mark.parametrize(("question", "first", "other"), [
    ("What are the name and the area of the largest park?", 2, 1),
    ("What are the area and the perimeter of the lake?", 2, 1),
    ("What is the total number of trees and the average age?", 2, 1),
    ("What are the areas of parks A and B, respectively?", 2, 1),
    ("What is the difference between the highest and the lowest rent?", 1, 2),
    ("How many parks that have a fountain and which are open at night are in the centre?", 1, 2),
    ("What is the total area of the parks which have benches and which are lit?", 1, 2),
    ("What is the area of the lake, and is it larger than 5 hectares?", 2, 1),
    ("Which school has the most pupils and the one with the fewest?", 2, 1),
])
def test_a_weak_boundary_is_never_certain_and_both_readings_are_offered(question: str, first: int,
                                                                        other: int) -> None:
    found = _split(question)

    assert not found.certain
    assert len(found.splits[0].parts) == first
    assert other in [len(split.parts) for split in found.splits[1:]]


def test_a_yes_no_after_a_value_is_offered_as_its_own_part() -> None:
    found = _split("What is the area of the lake, and is it larger than 5 hectares?")

    assert _types(found.splits[0]) == ["decimal", "yes_no"]


def test_the_one_with_the_fewest_is_the_lowest_entity() -> None:
    found = _split("Which school has the most pupils and the one with the fewest?")

    assert [(part.answer_type, part.hint) for part in found.splits[0].parts] == [("text", "MAX"), ("text", "MIN")]


def test_fewest_is_a_minimum_for_the_program_but_the_package_lexicon_stays() -> None:
    from genai_skopje.answering.program_parts import ProgramPart, program_lexicon, propose_ops

    assert propose_ops(ProgramPart("Which school has the fewest pupils?", "text"),
                       program_lexicon(LEXICON, WORDS)) == ("MIN",)
    assert "fewest" not in LEXICON.phrases["ops"]["MIN"]


def test_guard_a_directly_coordinated_superlative_pair_stays_certain() -> None:
    # Guard test: "the highest and the lowest" side by side is strong evidence.
    assert _split("Which wards have the highest and the lowest number of bus stops?").certain


# Phase 2 rules of 30.11.2026, step 1: where a part starts. Invented questions, general structures.
@pytest.mark.parametrize(("question", "types"), [
    ("How many trees are in the park, and for how many of them was a permit issued?", ["count", "count"]),
    ("How many schools opened in 2020, and in how many of them is there a library?", ["count", "count"]),
    ("Which depot has the most buses, and by what share was its fleet renewed?", ["text", "percentage"]),
    ("How many ferries run every day, and on which pier does the first one dock?", ["count", "decimal"]),
])
def test_and_with_a_preposition_before_a_question_word_starts_a_part(question: str, types: list[str]) -> None:
    found = _split(question)

    assert _types(found.splits[0]) == types


def test_and_with_a_preposition_before_a_question_word_is_a_strong_cut() -> None:
    found = _split("How many trees are in the park, and for how many of them was a permit issued?")

    assert found.certain and len(found.splits[0].parts) == 2


def test_guard_and_with_a_preposition_before_a_noun_is_no_cut() -> None:
    # Guard test: "and in the old town" is no question.
    found = _split("How many benches are in the park and in the old town?")

    assert _types(found.splits[0]) == ["count"]


@pytest.mark.parametrize("adjective", ["high", "large", "long", "far", "old", "deep", "wide", "tall"])
def test_how_and_a_measure_adjective_is_a_question_for_a_value(adjective: str) -> None:
    found = _split(f"How {adjective} is the old bridge?")

    assert found.certain
    assert [(part.answer_type, part.typed) for part in found.splits[0].parts] == [("decimal", True)]


def test_how_and_a_measure_adjective_after_and_starts_a_part() -> None:
    found = _split("What is the name of the tallest tower, and how deep is its well?")

    assert _types(found.splits[0]) == ["text", "decimal"]


@pytest.mark.parametrize(("question", "types"), [
    ("How many parks does the city own, when did it buy the first one?", ["count", "date"]),
    ("How many parks does the city own, where do its visitors come from?", ["count", "decimal"]),
    ("How many parks does the city own, which park is the oldest?", ["count", "text"]),
])
def test_a_comma_before_an_inverted_question_starts_a_part(question: str, types: list[str]) -> None:
    found = _split(question)

    assert _types(found.splits[0]) == types


@pytest.mark.parametrize("question", [
    "How many parks have a lake, which is fenced?",
    "How many parks are in the district, in which the lake lies?",
    "How many parks opened in a year, when the budget was high?",
    "How many parks are in the city, where benches are free?",
    "How many parks are in the city, which were built by the council?",
])
def test_guard_a_relative_clause_after_a_comma_is_no_part(question: str) -> None:
    # Guard test: the relative clause stays in its part.
    assert _types(_split(question).splits[0]) == ["count"]


# Step 2a (30.11.2026): "thousands separator" is a format, not a scale.
def test_a_thousands_separator_in_the_context_leaves_a_count_a_count() -> None:
    found = _split("How many trees stand in the old park?", "Numbers are written with a thousands separator.")

    assert [(part.answer_type, part.typed) for part in found.splits[0].parts] == [("count", True)]


# Guard tests: they pass from the start and keep the scales as they are.
@pytest.mark.parametrize("context", ["Values are in thousands.", "Values are in thousands, with a thousands separator.",
                                     "Amounts are shown in millions."])
def test_a_scale_in_the_context_is_still_no_count(context: str) -> None:
    found = _split("How many trees stand in the old park?", context)

    assert found.splits[0].parts[0].answer_type != "count"


# Step 2b (30.11.2026): "which X ... most/highest/lowest/least" asks for an entity, whatever it is the most of.
@pytest.mark.parametrize(("question", "hint"), [
    ("In which ward were the most trees planted?", "MAX"),
    ("In which ward is the share of solar roofs highest?", "MAX"),
    ("What district has the highest average income?", "MAX"),
])
def test_which_x_with_a_superlative_is_an_entity_not_a_number(question: str, hint: str) -> None:
    found = _split(question)

    assert [(part.answer_type, part.hint) for part in found.splits[0].parts] == [("text", hint)]


@pytest.mark.parametrize(("question", "hint"), [
    ("In 2019, which borough had the least rainfall?", "MIN"),
    ("Which stop recorded the lowest number of boardings in 2022?", "MIN"),
])
def test_guard_which_x_with_a_superlative_that_was_an_entity_already(question: str, hint: str) -> None:
    # Guard test: these two passed before the rule, and keep passing.
    assert [(part.answer_type, part.hint) for part in _split(question).splits[0].parts] == [("text", hint)]


@pytest.mark.parametrize("question", [
    "What area does the largest park cover?",
    "What total area do the three largest parks cover?",
    "What length did the longest bridge have in 2020?",
])
def test_what_x_that_a_superlative_noun_does_or_did_is_a_value_not_an_entity(question: str) -> None:
    assert [(part.answer_type, part.typed) for part in _split(question).splits[0].parts] == [("decimal", True)]


@pytest.mark.parametrize(("question", "answer_type"), [
    ("What is the highest rent?", "decimal"),
    ("How many parks are in the ward which has the most benches?", "count"),
    ("What share of the trees stands in the district with the most parks?", "percentage"),
])
def test_guard_a_superlative_without_a_which_x_entity_keeps_its_type(question: str, answer_type: str) -> None:
    # Guard test: a value, a relative clause or a share is not the entity asked for.
    assert _types(_split(question).splits[0]) == [answer_type]


# Step 2c (30.11.2026): a change in percentage points is a decimal, not a percentage.
@pytest.mark.parametrize("question", [
    "Give the change in percentage points.",
    "What was the change in the share of cyclists, in percentage points, between 2010 and 2020?",
    "By how many percentage-points did the share of cyclists rise?",
])
def test_percentage_points_are_a_decimal_not_a_percentage(question: str) -> None:
    found = _split(question)

    assert [(part.answer_type, part.typed) for part in found.splits[0].parts] == [("decimal", True)]


def test_percentage_points_take_the_decimals_asked() -> None:
    found = _split("Give the change in percentage points, to 1 decimal place.")

    assert [(part.answer_type, part.decimals) for part in found.splits[0].parts] == [("decimal", 1)]


@pytest.mark.parametrize(("question", "answer_type"), [
    ("Did the share of cyclists rise by more than 2 percentage points?", "yes_no"),
    ("What percentage of the trips are made by bike?", "percentage"),
    ("What share of the trips are made by bike?", "percentage"),
])
def test_guard_a_yes_no_with_percentage_points_and_a_percentage_keep_their_types(question: str,
                                                                                 answer_type: str) -> None:
    # Guard test: only the value asked in percentage points changes its type.
    assert _types(_split(question).splits[0]) == [answer_type]


# Step 2d (30.11.2026): "how many <unit of time>" before "have/has/was/were/are" counts them; before "does ... take"
# or "last" it asks for a duration.
@pytest.mark.parametrize("question", [
    "How many days have the pumps been out of order?",
    "How many hours were the gates closed in May?",
    "How many minutes in July 2020 have no readings in the sensor file?",
    "How many years are covered by the budget file?",
    "How many weeks has the market been open this year?",
])
def test_how_many_units_of_time_before_a_verb_of_state_is_a_count(question: str) -> None:
    found = _split(question)

    assert [(part.answer_type, part.typed) for part in found.splits[0].parts] == [("count", True)]


@pytest.mark.parametrize("question", [
    "How many minutes does the tram trip take?",
    "How many hours does the ferry ride last?",
    "How many days did the repair take, and how many trams were out of service?",
])
def test_guard_how_many_units_of_time_before_take_or_last_stays_a_duration(question: str) -> None:
    # Guard test: a duration is a value, not a count.
    assert _types(_split(question).splits[0])[0] == "decimal"


def test_a_duration_then_a_count_of_things_is_two_parts_decimal_then_count() -> None:
    found = _split("How many days did the repair take, and how many trams were out of service?")

    assert _types(found.splits[0]) == ["decimal", "count"]


# Step 3 (30.11.2026): a yes/no question that does not start the question: after an introductory phrase with a comma,
# or in a new sentence after "?" or ".".
@pytest.mark.parametrize("question", [
    "Despite the closure of the north gate, were visitors to the garden more numerous in 2021 than in 2019?",
    "In the annual park file, is the lake larger than the pond?",
    "According to the 2020 survey, did the bus fleet grow?",
])
def test_a_yes_no_after_an_introductory_phrase_is_a_yes_no(question: str) -> None:
    found = _split(question)

    assert [(part.answer_type, part.typed) for part in found.splits[0].parts] == [("yes_no", True)]


def test_a_yes_no_in_a_new_sentence_after_a_question_is_a_part() -> None:
    found = _split("How many benches are in the park? Is the north lake deeper than the south lake?")

    assert found.certain
    assert _types(found.splits[0]) == ["count", "yes_no"]


def test_a_yes_no_in_a_new_sentence_after_a_stop_is_a_part() -> None:
    found = _split("Give the area of the old park. Was it larger than the new park in 2020?")

    assert _types(found.splits[0]) == ["decimal", "yes_no"]


@pytest.mark.parametrize(("question", "types"), [
    ("In Centar, how many benches are there?", ["count"]),
    ("How many trees are in the park, are any of them oaks?", ["count", "yes_no"]),
])
def test_guard_an_introductory_phrase_before_a_question_word_is_no_yes_no(question: str, types: list[str]) -> None:
    # Guard test: only an auxiliary right after the introductory phrase makes the yes/no.
    assert _types(_split(question).splits[0])[0] == types[0]


# Step 4 (30.11.2026): a statement (a sentence that ends with a stop, holds no question word and no request anywhere,
# and is not the last sentence) gives no part; it is context for the next piece (review 1).
@pytest.mark.parametrize(("question", "types"), [
    ("Compute the total area of parks. How many trees are there?", ["decimal", "count"]),
    ("Calculate the total area of parks in Centar, and how many trees are there.", ["decimal", "count"]),
    ("In 2020, how many parks were there, and what was their total area.", ["count", "decimal"]),
    ("The survey asked which parks people like. How many parks are open?", ["text", "count"]),
    ("Find the largest park. How many benches does it have?", ["decimal", "count"]),
])
def test_a_sentence_with_a_question_word_or_a_request_inside_is_no_statement(question: str,
                                                                              types: list[str]) -> None:
    assert _types(_split(question).splits[0]) == types


@pytest.mark.parametrize("question", [
    "The park file lists every bench in the old town. How many benches are there?",
    "The council keeps the register of fountains. The register is complete. How many fountains are there?",
])
def test_guard_a_plain_statement_gives_no_part(question: str) -> None:
    # Guard test: it passes from the start.
    assert _types(_split(question).splits[0]) == ["count"]


def test_guard_a_statement_after_the_question_stays_with_it() -> None:
    # Guard test: it passes from the start.
    found = _split("How many benches are in the park? The survey covers every park in the old town.")

    assert _types(found.splits[0]) == ["count"]


def test_guard_a_statement_that_ends_with_a_question_mark_is_still_a_part() -> None:
    # Guard test: it passes from the start.
    found = _split("The file shows the budget. It was written in which year? How many parks are open?")

    assert len(found.splits[0].parts) == 2
    assert found.splits[0].parts[-1].answer_type == "count"


@pytest.mark.parametrize("question", [
    "The park file lists every bench. Give the number of benches.",
    "The park file lists every bench. Is the north lake deeper than the south lake?",
])
def test_guard_a_request_or_a_yes_no_after_a_statement_is_still_a_part(question: str) -> None:
    # Guard test: a request and an auxiliary are never a statement.
    found = _split(question)

    assert len(found.splits[0].parts) == 1


# Step 5 (30.11.2026): "both" is two values; "each" after a yes/no comparison of two things is two values.
@pytest.mark.parametrize("question", [
    "Is the east car park larger than the west car park? Give both areas.",
    "Is the east car park larger than the west car park? What is the area of each?",
    "Did the north ward have more trees than the south ward? Give the number of trees in each.",
])
def test_both_or_each_after_a_yes_no_comparison_is_two_values(question: str) -> None:
    found = _split(question)

    assert found.certain
    assert _types(found.splits[0])[:1] == ["yes_no"] and len(found.splits[0].parts) == 3


def test_both_values_of_a_request_are_two_values_for_certain() -> None:
    found = _split("Give both percentages of cyclists for 2020.")

    assert found.certain
    assert _types(found.splits[0]) == ["percentage", "percentage"]


def test_both_after_two_entities_is_one_value_for_each_not_two_more() -> None:
    found = _split("Which park has the most benches and which the fewest, and what are both areas?")

    assert _types(found.splits[0]) == ["text", "decimal", "text", "decimal"]


@pytest.mark.parametrize(("question", "types"), [
    ("Is the park open at night? Give the number of benches in each section.", ["yes_no", "count"]),
    ("How many trees are in each park?", ["count"]),
])
def test_guard_each_without_a_yes_no_comparison_is_one_value(question: str, types: list[str]) -> None:
    # Guard test: "each" alone is no second value.
    assert _types(_split(question).splits[0]) == types


# Step 6 (30.11.2026): the decimals of a part are those the Context or the question gives for its magnitude (a
# percentage, a unit, a kind of value); a part with no magnitude of its own keeps the largest of them.
def _decimals(question: str, context: str) -> list[tuple[str, int | None]]:
    return [(part.answer_type, part.decimals) for part in _split(question, context).splits[0].parts]


@pytest.mark.parametrize(("context", "expected"), [
    ("Report energy in kWh to 2 decimals, percentages to 1.", [("decimal", 2), ("percentage", 1)]),
    ("Report energy in kWh to two decimals and the share as a whole number.", [("decimal", 2), ("percentage", 0)]),
    ("Percentages with no decimals; energy to three decimal places.", [("decimal", 3), ("percentage", 0)]),
    ("Energy to the nearest tenth. Shares to two decimals.", [("decimal", 1), ("percentage", 2)]),
])
def test_each_part_takes_the_decimals_of_its_magnitude(context: str, expected: list[tuple[str, int | None]]) -> None:
    assert _decimals("How much energy did the pump use in March, and what share of the yearly energy is that?",
                     context) == expected


def test_whole_and_a_unit_is_zero_decimals_for_the_part_of_that_unit() -> None:
    assert _decimals("What is the area of the pond, and what is the average age of its oaks?",
                     "Report areas in whole square metres, and ages to one decimal.") == [("decimal", 0),
                                                                                           ("decimal", 1)]


def test_a_lone_decimals_sentence_is_for_every_number() -> None:
    assert _decimals("What is the average age of the trees, and what share of them are oaks?",
                     "Two decimals.") == [("decimal", 2), ("percentage", 2)]


def test_the_question_may_give_the_decimals_of_one_part() -> None:
    assert _decimals("How much energy was used in kWh to 2 decimals, and what share of it was used at night, "
                     "to 1 decimal?", "") == [("decimal", 2), ("percentage", 1)]


def test_an_instruction_that_names_no_part_acts_as_a_general_one() -> None:
    # Refined on 30.11.2026 (session decision within rule 6): "energy in kWh" matches no part of this question, so it
    # is a general instruction; the road takes its three decimals, the share its own one.
    assert _decimals("What is the length of the road, and what share of it is paved?",
                     "Report energy in kWh to three decimals and shares to one decimal.") == [("decimal", 3),
                                                                                              ("percentage", 1)]


def test_an_instruction_that_names_another_part_never_applies_to_a_part() -> None:
    assert _decimals("What is the length of the road, and what is the average age of its oaks?",
                     "Report ages to one decimal.") == [("decimal", None), ("decimal", 1)]


def test_an_instruction_that_names_another_part_leaves_an_unmatched_one_to_the_general_rule() -> None:
    assert _decimals("What is the length of the road, and what is the average age of its oaks?",
                     "Report ages to one decimal and energy in kWh to three decimals.") == [("decimal", 3),
                                                                                           ("decimal", 1)]


def test_an_instruction_about_percentages_gives_no_decimals_to_an_area() -> None:
    assert _decimals("What is the area of the park?", "Report percentages to one decimal.") == [("decimal", None)]


def test_an_instruction_for_every_number_applies_to_a_part_with_no_magnitude_of_its_own() -> None:
    assert _decimals("What is the length of the road?",
                     "Report energy in kWh to three decimals. Two decimals otherwise.") == [("decimal", 2)]


def test_a_unit_that_is_in_no_part_is_a_general_instruction() -> None:
    # Changed on 30.11.2026: the old expectation was ("decimal", None).
    assert _decimals("What is the length of the road?", "Report areas in whole hectares.") == [("decimal", 0)]


def test_a_count_takes_no_decimals_whatever_the_context_gives() -> None:
    assert _decimals("How many trees are in the park, and what share of them are oaks?",
                     "Report the count as a whole number and the share to one decimal.") == [("count", None),
                                                                                             ("percentage", 1)]


def test_both_of_its_values_after_one_entity_is_two_values() -> None:
    found = _split("Which park has the most benches, and what are both of its areas?")

    assert _types(found.splits[0]) == ["text", "decimal", "decimal"]


def test_without_the_words_of_the_new_cuts_nothing_is_cut_there() -> None:
    from dataclasses import replace

    bare = replace(WORDS, and_prepositions=(), comma_do=(), comma_noun=(), measure_questions=())
    found = split_candidates("How many parks does the city own, when did it buy the first one?", "", LEXICON, bare, 3)

    assert _types(found.splits[0]) == ["count"]
