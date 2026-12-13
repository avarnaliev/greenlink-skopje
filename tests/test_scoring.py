import os
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje import scoring
from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import Question, TrainExample, load_manifest, load_train
from genai_skopje.scoring import (
    Number, ScoringSettings, Text, Verdict, answer_elements, element_correctness, evidence_support,
    load_scoring_settings, score_dev, score_question,
)
from genai_skopje.submission import Answer


# Elements taken from a reference answer

def test_numbers_keep_their_shown_decimals_and_drop_thousands_separators() -> None:
    assert answer_elements("Total rose by 2,345.67 MWh, or 4.21%.") == [Number(2345.67, 2), Number(4.21, 2)]


def test_numbers_inside_codes_are_not_elements() -> None:
    assert answer_elements("TPO900 took 12 days.") == [Number(12.0, 0)]


@pytest.mark.parametrize("reference, verdict", [("No. The workbook says [z].", "no"), ("Yes, both match 12.", "yes")])
def test_a_leading_yes_or_no_is_an_element(reference: str, verdict: str) -> None:
    assert answer_elements(reference)[0] == Verdict(verdict)


def test_an_answer_without_numbers_or_verdict_is_one_text_element() -> None:
    assert answer_elements("The reference sets match exactly.") == [Text("The reference sets match exactly.")]


# Fair mode: numbers and codes the question already gives are not answer elements (package P1, 17.11.2026)

def values(elements: list) -> list[tuple[float, int]]:
    return [(e.value, e.decimals) for e in elements]


def test_numbers_the_question_gives_are_not_elements() -> None:
    elements = answer_elements("It changed by -40.5, from 120.25 in 2011 to 79.75 in 2016.",
                               "How did the count change between 2011 and 2016?", fair=True)

    assert values(elements) == [(-40.5, 1), (120.25, 2), (79.75, 2)]


@pytest.mark.parametrize("reference, asked, expected", [
    ("Zone 1912/A1 covers 3.48 ha.", "What area does zone 1912/A1 cover?", [(3.48, 2)]),
    ("Zone Z-12 has 12 trees.", "How many trees has zone z-12?", [(12.0, 0)]),
    ("Zone Z12 has 12 trees.", "How many trees has zone Z12?", [(12.0, 0)]),
    ("Zone Z-14 has 12 trees.", "How many trees has zone Z-12?", [(14.0, 0), (12.0, 0)]),
], ids=["code-with-number", "code-only-masks-itself", "code-without-number", "other-code-stays"])
def test_a_code_of_the_question_is_masked_but_a_number_like_its_digits_stays(
        reference: str, asked: str, expected: list[tuple[float, int]]) -> None:
    assert values(answer_elements(reference, asked, fair=True)) == expected


@pytest.mark.parametrize("span", ["2011-2016", "2011/2016", "2011\N{EN DASH}2016"], ids=["hyphen", "slash", "en-dash"])
def test_a_span_of_years_in_the_question_is_two_numbers_not_a_code(span: str) -> None:
    # The owner's decision of 17.11.2026 (review round 1): a code holds a letter. The en dash is a guard.
    elements = answer_elements("It rose by 12 from 2011 to 2016.", f"How did it change over {span}?", fair=True)

    assert values(elements) == [(12.0, 0)]


def test_a_note_number_in_the_question_is_not_an_element() -> None:
    assert values(answer_elements("Per note 3, it is 7 km.", "What does [note 3] say?", fair=True)) == [(7.0, 0)]


def test_the_same_value_with_a_thousands_separator_is_the_question_s() -> None:
    assert values(answer_elements("Of 1234 trees, 56 are old.", "Of the 1,234 trees, how many?", fair=True)) == [
        (56.0, 0)]


def test_a_value_that_only_starts_like_the_question_s_number_stays() -> None:
    assert values(answer_elements("It was 2016.5 in 2016.", "What was it in 2016?", fair=True)) == [(2016.5, 1)]


def test_when_every_number_is_the_question_s_the_numbers_stay() -> None:
    # The owner's decision of 17.11.2026 (review round 1): the numbers stay instead of one text element.
    assert values(answer_elements("Both 2011 and 2016 match.", "Do 2011 and 2016 match?", fair=True)) == [
        (2011.0, 0), (2016.0, 0)]


@pytest.mark.parametrize("asked, reference, prediction, expected", [
    ("Which year, 2011 or 2016, had more trees?", "2016 had more trees.", "2016.", 1.0),
    ("Which year, 2011 or 2016, had more trees?", "2016 had more trees.", "2011 had more trees.", 0.0),
    ("Of the 12 parks, how many have more than 3 playgrounds?", "3 parks.", "5 parks.", 0.0),
], ids=["right-year", "wrong-year", "wrong-count"])
def test_a_number_chosen_from_the_question_is_still_judged(asked: str, reference: str, prediction: str,
                                                           expected: float) -> None:
    assert score_question(reference, (), Answer(prediction, ()), asked, fair=True) == expected


def test_with_a_verdict_the_numbers_of_the_question_still_go() -> None:
    # Guard for the rule of review round 1: only the fallback to text is replaced; a verdict is an element already.
    assert answer_elements("Yes, 2016 had more.", "Did 2016 have more than 2011?", fair=True) == [Verdict("yes")]


B_ASKED = "How many trees on parcel 1234/5?"
B_REFERENCE = "Parcel 1234/5 has 5 trees."


@pytest.mark.parametrize("asked, reference, prediction, expected", [
    ("How many trees were planted on 23/06/2026?", "6 trees were planted.", "On 23/06/2026, 9 trees were planted.",
     0.0),
    (B_ASKED, B_REFERENCE, "Parcel 1234/5 has 7 trees.", 0.0),
    (B_ASKED, B_REFERENCE, "5 trees.", 1.0),
    (B_ASKED, B_REFERENCE, "Parcel 1234/5 (see 1234/5) has 7 trees.", 0.0),
    ("How many trees in zone 3-5?", "Zone 3-5 has 5 trees.", "Zone 3-5 has 7 trees.", 0.0),
    ("How many trees in zone 3\N{EN DASH}5?", "Zone 3\N{EN DASH}5 has 5 trees.", "Zone 3\N{EN DASH}5 has 7 trees.",
     0.0),
    ("How many trees were planted on 23/06/2026?", "6 trees were planted.", "6 trees were planted.", 1.0),
], ids=["date-wrong", "parcel-wrong", "parcel-right-without-the-token", "same-token-twice", "hyphen", "en-dash",
        "guard-date-right"])
def test_a_number_token_of_the_question_is_masked_in_the_answer_and_the_prediction(
        asked: str, reference: str, prediction: str, expected: float) -> None:
    # The owner's decision of 17.11.2026 (review round 2): a whole token of digits and separators that the question
    # holds is masked as a code; its numbers stay numbers of the question.
    assert score_question(reference, (), Answer(prediction, ()), asked, fair=True) == expected


@pytest.mark.parametrize("reference, asked, expected", [
    ("On 23/06/2026, 6 trees were planted.", "How many trees were planted?",
     [(23.0, 0), (6.0, 0), (2026.0, 0), (6.0, 0)]),
    ("13.2 is larger.", "Which is larger, 12.5 or 13.2?", [(13.2, 1)]),
], ids=["token-not-in-the-question", "a-decimal-is-not-a-token"])
def test_a_number_token_is_masked_only_when_the_question_holds_it(
        reference: str, asked: str, expected: list[tuple[float, int]]) -> None:
    # Guards of review round 2: nothing else is masked.
    assert values(answer_elements(reference, asked, fair=True)) == expected


def test_the_separators_of_a_number_token_come_from_the_settings() -> None:
    settings = tuned(number_token_separators=("/",))

    assert score_question("Zone 3-5 has 5 trees.", (), Answer("Zone 3-5 has 7 trees.", ()),
                          "How many trees in zone 3-5?", fair=True, settings=settings) == 1.0


def test_without_the_question_fair_mode_takes_the_old_elements() -> None:
    # Guard: an empty `asked` leaves nothing to drop.
    reference = "Yes, it is 2,345.67 MWh or 4.21% of 12."

    assert answer_elements(reference, "", fair=True) == answer_elements(reference)


@pytest.mark.parametrize("reference, asked, expected", [
    ("It fell by 7.5 ha to 40 ha.", "Is the change -7.5 ha?", [(40.0, 0)]),
    ("The change was -7.5 ha, to 40 ha.", "Did it fall by 7.5 ha?", [(40.0, 0)]),
    ("The change was -7.5 ha, to 40 ha.", "Is the change 7.5 ha?", [(-7.5, 1), (40.0, 0)]),
], ids=["signed-by-word-in-the-answer", "signed-by-word-in-the-question", "guard-only-the-sign-is-new"])
def test_a_value_the_question_gives_is_matched_by_its_signed_value_too(
        reference: str, asked: str, expected: list[tuple[float, int]]) -> None:
    # Review round 1 (17.11.2026).
    assert values(answer_elements(reference, asked, fair=True)) == expected


@pytest.mark.parametrize("code", ["A12", "Z-12"])
def test_a_code_of_the_question_is_masked_in_the_prediction_too(code: str) -> None:
    # Review round 1 (17.11.2026): the reference was masked and the prediction not, so the sign word was out of reach.
    text = f"It decreased in {code} by 7.5 ha."

    assert score_question(text, (), Answer(text, ()), f"How did the canopy of zone {code} change?", fair=True) == 1.0


def test_the_digits_of_a_masked_code_in_the_prediction_are_not_a_number() -> None:
    prediction = Answer("Zone Z-12 has 15 trees.", ())

    assert score_question("Zone Z-12 has 12 trees.", (), prediction, "How many trees has zone Z-12?", fair=True) == 0.0


# Correctness of one element

@pytest.mark.parametrize("prediction, expected", [
    ("about 3.4812 ha", 1.0), ("3.48 ha", 1.0), ("3.5 ha", 0.0), ("no number", 0.0), ("2345.67 MWh", 0.0),
])
def test_a_number_counts_when_it_rounds_to_the_shown_value(prediction: str, expected: float) -> None:
    assert element_correctness(Number(3.48, 2), prediction) == expected


@pytest.mark.parametrize("fair", [False, True], ids=["v1", "fair"])
def test_a_difference_of_exactly_the_tolerance_is_not_a_match(fair: bool) -> None:
    # Review round 1 (17.11.2026): kills the mutant `< 1e-9` -> `<= 1e-9` of _rounds_to.
    [element] = answer_elements("It is 0.000000001 ha.", fair=fair)

    assert element_correctness(element, "It is 0 ha.", fair=fair) == 0.0


def test_a_thousands_separator_in_the_prediction_is_read() -> None:
    assert element_correctness(Number(2345.67, 2), "rose by 2,345.67 MWh") == 1.0


@pytest.mark.parametrize("prediction, expected", [("No, it does not.", 1.0), ("Yes.", 0.0), ("Unclear.", 0.0)])
def test_a_verdict_must_lead_the_prediction(prediction: str, expected: float) -> None:
    assert element_correctness(Verdict("no"), prediction) == expected


def test_an_unknown_element_type_is_an_error() -> None:
    with pytest.raises(TypeError, match="element"):
        element_correctness("3.48", "3.48")  # type: ignore[arg-type]


@pytest.mark.parametrize("prediction, expected", [
    ("The reference sets match exactly.", 1.0), ("The sets match.", 0.5), ("Something else entirely.", 0.0),
])
def test_text_is_judged_by_word_overlap(prediction: str, expected: float) -> None:
    assert element_correctness(Text("The reference sets match exactly."), prediction) == expected


@pytest.mark.parametrize("prediction, expected", [("alpha beta gamma delta", 1.0), ("alpha beta", 0.5)],
                         ids=["exactly-0.8", "exactly-0.4"])
@pytest.mark.parametrize("fair", [False, True], ids=["v1", "fair"])
def test_an_overlap_exactly_on_a_threshold_takes_that_credit(prediction: str, expected: float, fair: bool) -> None:
    # Review round 1: kills `>=` -> `>` of the thresholds, moved into _correctness with the prediction read once.
    assert element_correctness(Text("alpha beta gamma delta epsilon"), prediction, fair=fair) == expected


# Fair mode: the sign of a change, explicit or by a word (package P1, 17.11.2026)

DOWN, UP = Number(-7.5, 1, True), Number(7.5, 1, True)


@pytest.mark.parametrize("element, prediction", [
    (DOWN, "It fell by 7.5 ha."),
    (UP, "It rose by 7.5 ha."),
    (DOWN, "It changed by \N{MINUS SIGN}7.5 ha."),
    (DOWN, "It is 7.5 lower."),
    (UP, "It is 7.5 higher"),
    (UP, "It changed by +7.5 ha."),
    (DOWN, "It decreased by -7.5 ha."),
    (DOWN, "It rose by -7.5 ha."),
    (DOWN, "It decreased by about 7.5 ha."),
    (DOWN, "Fell by 7.5 ha."),
], ids=["fell", "rose", "u2212", "lower-after", "higher-at-the-end", "plus", "explicit-with-word", "explicit-wins",
        "word-three-back", "word-first-of-the-text"])
def test_a_sign_word_or_mark_reads_as_a_signed_number(element: Number, prediction: str) -> None:
    assert answer_elements(prediction, fair=True) == [element]
    assert element_correctness(element, prediction, fair=True) == 1.0


@pytest.mark.parametrize("prediction, expected", [
    ("It is 7.5 ha.", 0.5), ("It rose by 7.5 ha.", 0.0), ("It rose by 7.5 ha, or 7.5 in all.", 0.5),
], ids=["magnitude-only", "opposite-sign", "best-of-both"])
def test_a_signed_reference_gives_part_credit_for_the_magnitude_and_none_for_the_opposite_sign(
        prediction: str, expected: float) -> None:
    assert element_correctness(DOWN, prediction, fair=True) == expected


def tuned(**changes: object) -> ScoringSettings:
    return replace(load_scoring_settings(), **changes)


def test_the_credit_for_a_magnitude_comes_from_the_settings() -> None:
    settings = tuned(magnitude_only_credit=0.25)

    assert element_correctness(DOWN, "It is 7.5 ha.", fair=True, settings=settings) == 0.25


@pytest.mark.parametrize("reference, expected", [
    ("It decreased by 131.37 trees.", [Number(-131.37, 2, True)]),
    ("It changed by +7.5 ha.", [Number(7.5, 1, True)]),
    ("It fell by 7.5, from 120.25 to 112.75.", [Number(-7.5, 1, True), Number(120.25, 2), Number(112.75, 2)]),
    ("It dropped 7.5 to 112.75.", [Number(-7.5, 1, True), Number(112.75, 2)]),
    ("It decreased in all by 7.5 ha.", [Number(7.5, 1)]),
    ("It fell sharply. 7.5 ha remain.", [Number(7.5, 1)]),
    ("It was 7.5, lower than before.", [Number(7.5, 1)]),
], ids=["word", "plus", "neutral-after-a-comma", "neutral-after-a-number", "word-four-back", "full-stop",
        "comma-before-lower"])
def test_a_reference_number_takes_the_sign_of_a_nearby_word(reference: str, expected: list[Number]) -> None:
    assert answer_elements(reference, fair=True) == expected


def test_the_sign_words_come_from_the_settings() -> None:
    settings = tuned(decrease_words=("shrank",), increase_words=("grew",))

    assert answer_elements("It shrank by 7.5 and fell by 2.", fair=True, settings=settings) == [
        Number(-7.5, 1, True), Number(2.0, 0)]


@pytest.mark.parametrize("text, expected", [
    ("Buildings up to 12 storeys.", Number(12.0, 0)),
    ("Heights lower than 5 m.", Number(5.0, 0)),
    ("The lower 3 floors.", Number(3.0, 0)),
    ("Higher than 12 m.", Number(12.0, 0)),
    # No stop word here, so only the hyphen keeps "rise" from signing 12 (review round 2).
    ("A high-rise with 12 floors.", Number(12.0, 0)),
    ("It was reduced to 12 m.", Number(12.0, 0)),
    ("It fell to 12 ha.", Number(12.0, 0)),
    ("It is lower by 3 m.", Number(-3.0, 0, True)),
    # The owner's decision of 17.11.2026 (review round 2): "of" stops the search here too.
    ("A decrease of 7.5 ha.", Number(7.5, 1)),
], ids=["up-to", "lower-than", "lower-before-without-by", "higher-than", "hyphenated-word", "reduced-to", "fell-to",
        "lower-by", "decrease-of-stays-unsigned"])
def test_to_than_from_of_stop_the_sign_and_lower_before_a_number_needs_by(text: str, expected: Number) -> None:
    # The owner's decision of 17.11.2026 (review round 1). "lower by 3" is a guard: it was signed before too.
    assert answer_elements(text, fair=True) == [expected]


def test_the_stop_comparative_and_link_words_come_from_the_settings() -> None:
    settings = tuned(sign_stop_words=("of",), comparative_words=("lower",), comparative_link_words=("about",))

    assert answer_elements("It rose to 12, 7.5 higher, lower about 3 and lower by 4.", fair=True,
                           settings=settings) == [Number(12.0, 0, True), Number(7.5, 1), Number(-3.0, 0, True),
                                                  Number(4.0, 0)]


@pytest.mark.parametrize("prediction, expected", [("It fell to 120.25 ha.", 1.0), ("It is -120.25 ha.", 0.0)],
                         ids=["word-ignored", "explicit-sign-counts"])
def test_an_unsigned_reference_compares_by_the_written_value(prediction: str, expected: float) -> None:
    # Guard: an unsigned reference compares the value as written, as before.
    assert element_correctness(Number(120.25, 2), prediction, fair=True) == expected


def test_the_old_mode_ignores_sign_words() -> None:
    # Guard: v1 keeps today's numbers.
    assert element_correctness(Number(-131.37, 2), "It decreased by 131.37 trees.") == 0.0


# Fair mode: a yes or no is a verdict only when punctuation or the end follows it (package P1, 17.11.2026)

def test_a_leading_no_inside_a_sentence_is_not_a_verdict() -> None:
    reference = "No figure is shown in the plan."

    assert answer_elements(reference, fair=True) == [Text(reference)]


@pytest.mark.parametrize("reference, verdict", [
    ("No.", "no"), ("No", "no"), ("No, the plan shows it.", "no"), ("Yes \N{EM DASH} both match.", "yes"),
    ("Yes\N{EN DASH}both match.", "yes"), ("yes, both match.", "yes"), ("YES: both match.", "yes"),
])
def test_a_yes_or_no_before_punctuation_or_the_end_is_a_verdict(reference: str, verdict: str) -> None:
    # Guard: the old rule gives these verdicts too; the new one must keep them.
    assert answer_elements(reference, fair=True)[0] == Verdict(verdict)


@pytest.mark.parametrize("prediction, expected", [
    ("No figure is shown.", 0.0), ("No, the plan shows it.", 1.0), ("no; it does not.", 1.0),
], ids=["no-in-a-sentence", "no-comma", "lower-case"])
def test_a_predicted_verdict_needs_punctuation_or_the_end_too(prediction: str, expected: float) -> None:
    assert element_correctness(Verdict("no"), prediction, fair=True) == expected


@pytest.mark.parametrize("prediction", [
    "No (none listed).", "No?", "No\N{HORIZONTAL ELLIPSIS}", "No)", "No/none", "No\N{HYPHEN}x",
    "No\N{NON-BREAKING HYPHEN}x", "No\N{HORIZONTAL BAR}x",
    "No\nThe area is 7.",
], ids=["paren", "question", "ellipsis", "close-paren", "slash", "u2010", "u2011", "u2015", "newline"])
def test_more_punctuation_or_a_new_line_after_the_verdict_keeps_it(prediction: str) -> None:
    # Review round 1 (17.11.2026).
    assert element_correctness(Verdict("no"), prediction, fair=True) == 1.0


def test_a_verdict_before_a_parenthesis_is_an_element_of_the_reference() -> None:
    assert score_question("No (none are listed).", (), Answer("Yes, none are listed.", ()), fair=True) == 0.0


def test_the_old_mode_still_reads_a_leading_no_as_a_verdict() -> None:
    # Guard: v1 keeps today's numbers.
    assert element_correctness(Verdict("no"), "No figure is shown.") == 1.0


# Evidence support

REF = ("bus01.ods, sheet BUS01a, cell H23", "bus01.ods, sheet BUS01a, cell T23")


def test_evidence_naming_the_file_and_the_cells_is_complete() -> None:
    predicted = ("SRC_1 | bus01.ods, sheet BUS01a, cells H23 and T23 | totals",)

    assert evidence_support(REF, predicted) == 1.0


def test_evidence_naming_only_the_file_is_partial() -> None:
    assert evidence_support(REF, ("SRC_1 | bus01.ods, sheet BUS02 | totals",)) == 0.5


def test_evidence_missing_the_file_scores_nothing() -> None:
    assert evidence_support(REF, ("SRC_1 | other.ods, cell H23 | totals",)) == 0.0


def test_a_digit_inside_the_source_id_does_not_count_as_a_locator() -> None:
    # "note 1" was satisfied by the 1 in the hexadecimal source ID (review, 15.11.2026).
    predicted = ("SRC_a40a7b1f7c87 | bus03.ods, sheet BUS03a_km, cell E29 | km",)

    assert evidence_support(("bus03.ods, Notes, note 1",), predicted) == 0.5


def test_a_cell_matches_only_as_a_whole_token() -> None:
    assert evidence_support(("x.xlsx, sheet S, cell Z9",), ("SRC_1 | x.xlsx, sheet S, cell Z91 | v",)) == 0.5


@pytest.mark.parametrize("predicted, expected", [
    (("SRC_1 | tpo-trees.csv, reference column | refs",), 0.5),
    (("SRC_1 | tpo-trees.csv, reference column | refs", "SRC_2 | trees.gpkg, layer | refs"), 1.0),
])
def test_every_file_in_a_reference_item_must_be_cited(predicted: tuple[str, ...], expected: float) -> None:
    reference = ("tpo-trees.csv, reference column; trees.gpkg, protected_trees.reference",)

    assert evidence_support(reference, predicted) == expected


@pytest.mark.parametrize("second, predicted, expected", [
    ("zones-2026-06-23.geojson, properties.reference=1912/A1",
     ("SRC_1 | tpo-trees.csv, reference column | r", "SRC_2 | zones-2026-06-23.geojson, reference=1912/A1 | z"), 1.0),
    ("graph.sqlite, table edges", ("SRC_1 | tpo-trees.csv, reference column | r",), 0.5),
])
def test_longer_file_extensions_count_as_files(second: str, predicted: tuple[str, ...], expected: float) -> None:
    # .geojson (7) and .sqlite (6) were not seen as file names after ';' (second review, 15.11.2026).
    assert evidence_support((f"tpo-trees.csv, reference column; {second}",), predicted) == expected


def test_digits_in_the_source_id_or_claim_are_not_locators() -> None:
    # Guard for the locator-part rule: without it "1" in SRC_1 or in the claim satisfies "note 1".
    predicted = ("SRC_1 | bus03.ods, sheet BUS03a | from note 1",)

    assert evidence_support(("bus03.ods, Notes, note 1",), predicted) == 0.5


def test_a_follow_up_part_without_a_file_name_belongs_to_the_previous_file() -> None:
    reference = ("bus04ii.ods, BUS04aii row 3 and cells C26:D26; Notes, note 4",)
    predicted = ("SRC_1 | bus04ii.ods, BUS04aii row 3, cells C26:D26, note 4 | no split",)

    assert evidence_support(reference, predicted) == 1.0


def test_a_reference_without_evidence_needs_none() -> None:
    assert evidence_support((), ()) == 1.0


# One question and the whole dev set

def test_a_correct_supported_answer_scores_one() -> None:
    prediction = Answer("It is 3.48 ha.", ("SRC_1 | zones.geojson, reference=1912/A1 | area",))

    assert score_question("It is 3.48 hectares.", ("zones.geojson, properties.reference=1912/A1",), prediction) == 1.0


def test_a_correct_answer_without_evidence_scores_point_eight() -> None:
    assert score_question("It is 3.48 hectares.", ("zones.geojson, reference=1912/A1",), Answer("3.48", ())) == 0.8


def test_half_the_elements_right_scores_half() -> None:
    reference = "London 82.85%, rest of England 87.60%."

    assert score_question(reference, (), Answer("London 82.85%, rest 90.00%.", ())) == 0.5


def _example(qid: str, case: str, domain: str, answer: str) -> TrainExample:
    return TrainExample(Question(qid, case, domain, "q?", "", ("SRC_1",)), answer, ())


def test_the_dev_score_averages_cases_then_domains_then_overall() -> None:
    examples = [
        _example("a1", "c1", "transport", "It is 1."),
        _example("a2", "c1", "transport", "It is 2."),
        _example("a3", "c2", "transport", "It is 3."),
        _example("b1", "c3", "urban_greenery", "It is 4."),
    ]
    predictions = {"a1": Answer("1", ()), "a2": Answer("9", ()), "a3": Answer("3", ()), "b1": Answer("4", ())}

    score = score_dev(examples, predictions)

    assert score.per_question == {"a1": 1.0, "a2": 0.0, "a3": 1.0, "b1": 1.0}
    assert score.by_domain == {"transport": 0.75, "urban_greenery": 1.0}
    assert score.overall == 0.875


def test_a_missing_prediction_scores_zero() -> None:
    score = score_dev([_example("a1", "c1", "transport", "It is 1.")], {})

    assert score.per_question == {"a1": 0.0}
    assert score.overall == 0.0


def test_a_fair_question_score_leaves_out_what_was_asked_and_reads_the_sign() -> None:
    prediction = Answer("It fell by 40.5.", ())

    assert score_question("It changed by -40.5 between 2011 and 2016.", (), prediction,
                          "How did it change between 2011 and 2016?", fair=True) == 1.0


def test_a_large_prediction_is_read_once_per_question_not_once_per_element(monkeypatch: pytest.MonkeyPatch) -> None:
    # Review round 1 (17.11.2026): a call count, not wall time.
    reads: list[str] = []
    original = scoring._signed_numbers

    def counting(text: str, settings: ScoringSettings) -> list:
        reads.append(text)
        return original(text, settings)

    monkeypatch.setattr(scoring, "_signed_numbers", counting)
    reference = " ".join(f"Part {n} is {n}.5 ha." for n in range(1, 41))
    prediction = " ".join(f"Part {n} is {n}.5 ha." for n in range(1, 2001))

    assert score_question(reference, (), Answer(prediction, ()), "Which parts?", fair=True) == 1.0
    assert reads.count(prediction) == 1


def test_the_fair_dev_score_takes_the_question_and_its_context() -> None:
    question = Question("a1", "c1", "transport", "How many in zone 4?", "Use the years 2011 and 2016.", ("SRC_1",))
    example = TrainExample(question, "Zone 4 had 7 in 2011 and 9 in 2016.", ())
    predictions = {"a1": Answer("7 and then 9", ())}

    assert score_dev([example], predictions, fair=True).per_question == {"a1": 1.0}
    assert score_dev([example], predictions).per_question == {"a1": 0.4}


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
@pytest.mark.parametrize("fair", [False, True], ids=["v1", "fair"])
def test_the_train_references_score_full_marks_against_themselves(fair: bool) -> None:
    # Guard for v1; for fair mode, a reference read the same way on both sides must still score 1.
    data = Path(os.environ[ENV_VAR])
    examples = load_train(data, load_manifest(data))
    predictions = {e.question.id: Answer(e.answer, tuple(f"SRC_x | {item} | claim" for item in e.evidence))
                   for e in examples}

    assert score_dev(examples, predictions, fair=fair).overall == 1.0
