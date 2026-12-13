"""The deterministic checks of an answer (package A, 25.11.2026): the problems of an answer (hard ones that are surely
wrong, soft ones that break the Context), and the dates of a question in exact form. A bare Yes or No is no problem
(decision of 25.11.2026). No model is called; every question and answer here is invented."""

import pytest

from genai_skopje.answering.checks import answer_problems, asked_decimals, date_notes, problem_reasons
from genai_skopje.sql.documents import extract_numbers_from_text
from genai_skopje.sql.multipart import ContextConventions, extract_context_conventions


def hard(question: str, answer: str, context: str = "") -> tuple[str, ...]:
    """The problems of an answer with the soft checks off."""
    return answer_problems(question, context, answer, ContextConventions(), (), soft=False)


@pytest.mark.parametrize("answer", ["", "   ", ".", " ... ", "-", "?!", "\"\""])
def test_an_empty_answer_or_only_punctuation_is_empty(answer: str) -> None:
    assert hard("How many stops are there?", answer) == ("empty",)


@pytest.mark.parametrize("answer", [
    "SELECT COUNT(*) FROM stops",
    "select sum(trees) as total from parks where district = 'North'",
    "The answer is SELECT name, area FROM parks ORDER BY area DESC LIMIT 1.",
    "WITH totals AS (SELECT district, SUM(trees) AS n FROM parks GROUP BY district) SELECT * FROM totals",
    "with t as (select 1) select * from t",
])
def test_sql_text_in_the_answer_is_sql_text(answer: str) -> None:
    assert hard("How many trees are there?", answer) == ("sql_text",)


@pytest.mark.parametrize("answer", [
    "The selected parks cover 12.5 hectares.",
    "Residents can select one of three options from the list.",
    "The district with the most trees, as of 2024, is North.",
    "42 permits were selected from 120 applications.",
])
def test_ordinary_sentences_with_select_or_with_are_not_sql_text(answer: str) -> None:
    assert hard("How many trees are there?", answer) == ()


def test_a_bare_no_to_how_many_gives_no_bare_yes_no() -> None:
    assert "bare_yes_no" not in soft("How many trees are in the park?", "No")


def test_a_bare_no_to_a_macedonian_question_opening_with_when_gives_no_problem() -> None:
    assert soft("Кога се издава дозвола, дали се бара мислење?", "Не") == ()


@pytest.mark.parametrize("question, context", [
    ("How many permits were issued in 2024?", ""),
    ("Which district has the most trees?", ""),
    ("When was the park registered?", ""),
    ("Колку дрвја има во паркот?", ""),
    ("Is the park protected?", ""),
    ("Which answer fits: the plot is in the zone.", "Reply yes or no."),
    ("", ""),
])
@pytest.mark.parametrize("answer", ["Yes", "No.", " Yes. ", "\"No\"", "Yes or No", "yes/no", "Да", "Не.", "Да или не"])
def test_a_bare_yes_or_no_gets_no_problem_code_whatever_the_question(question: str, context: str,
                                                                    answer: str) -> None:
    # The bare Yes/No check is dropped (decision of 25.11.2026): neither the hard nor the soft checks flag it.
    assert hard(question, answer, context) == ()
    assert soft(question, answer, context) == ()


@pytest.mark.parametrize("question, answer, context, codes", [
    ("How many trees are in the park?", " ... ", "", ("empty",)),
    ("How many trees are in the park?", "SELECT COUNT(*) FROM trees", "", ("sql_text",)),
    ("What is the mean area of a park?", "The mean is 5.731 hectares.", "Round to 2 decimals.",
     ("decimals_exceeded",)),
    ("What share of the stops is accessible?", "The share is 140%.", "", ("share_out_of_range",)),
    ("How many trees are in the park?", "12.5", "", ("count_not_integer",)),
    ("How many permits were issued in 2024?", "2024", "", ("year_as_value",)),
])
def test_guard_the_other_checks_still_fire_on_their_own_inputs(question: str, answer: str, context: str,
                                                              codes: tuple[str, ...]) -> None:
    # Guard test: these checks are not touched by dropping the bare Yes/No check.
    assert soft(question, answer, context) == codes


def soft(question: str, answer: str, context: str = "", decimals: int | None = None) -> tuple[str, ...]:
    """The problems of an answer with the soft checks on; the numbers of the question as the agent reads them."""
    return answer_problems(question, context, answer, ContextConventions(decimals=decimals),
                           numbers_of(question, context), soft=True)


def numbers_of(question: str, context: str) -> tuple[tuple[float, int, bool], ...]:
    return tuple((value, places, pct) for _, value, places, pct in extract_numbers_from_text(f"{question}\n{context}"))


@pytest.mark.parametrize("answer, codes", [
    ("The mean is 5.73 hectares.", ()),
    ("The mean is 5.731 hectares.", ("decimals_exceeded",)),
    ("The mean is 5.7 hectares.", ()),
    ("The mean is 1,250.73 hectares.", ()),
    ("The mean is 1,250.731 hectares.", ("decimals_exceeded",)),
])
def test_more_decimals_than_the_context_asks_for_are_flagged(answer: str, codes: tuple[str, ...]) -> None:
    assert soft("What is the mean area of a park?", answer, "Round to 2 decimals.", 2) == codes


def test_decimals_are_not_checked_when_the_context_asks_for_none() -> None:
    assert soft("What is the mean area of a park?", "The mean is 5.73129 hectares.") == ()


@pytest.mark.parametrize("answer", [
    "In 2024 the mean was 5 hectares.",
    "Zone 3.125 has a mean of 5 hectares.",
    "Line ZN-04.125 has a mean of 5 hectares.",
    "On 2024-12-08 the mean was 5 hectares.",
    "On 8.12.2024 the mean was 5 hectares.",
    "At 10:30 the mean was 5 hectares.",
])
def test_years_numbers_of_the_question_ids_and_dates_are_not_decimals(answer: str) -> None:
    assert soft("What is the mean area in zone 3.125?", answer, "Round to 0 decimals.", 0) == ()


@pytest.mark.parametrize("answer, codes", [
    ("The number of stops changed by -3.", ()),
    ("The number of stops changed by +3.", ()),
    ("The number of stops changed by −3.", ()),
    ("The number of stops fell by 3.", ()),
    ("The number of stops increased by 3.", ()),
    ("The number of stops changed by 3.", ("missing_sign",)),
    ("The number of stops did not change: 0.", ()),
    ("The number of stops did not change.", ()),
])
def test_a_change_asked_with_its_sign_needs_a_sign_or_a_direction(answer: str, codes: tuple[str, ...]) -> None:
    assert soft("What is the change in the number of stops?", answer, "Give the change with its sign.") == codes


@pytest.mark.parametrize("context", ["Report a signed difference.", "Give the change with the sign."])
def test_the_sign_is_asked_in_more_than_one_wording(context: str) -> None:
    assert soft("What is the change in stops?", "The change is 3.", context) == ("missing_sign",)


def test_no_sign_is_needed_when_the_context_does_not_ask_for_it() -> None:
    assert soft("What is the change in stops?", "The change is 3.") == ()


@pytest.mark.parametrize("answer, codes", [
    ("The share is 100%.", ()),
    ("The share is 100.1%.", ("share_out_of_range",)),
    ("The share is 0 %.", ()),
    ("The share is -1%.", ("share_out_of_range",)),
    ("The share is 45.5 percent.", ()),
    ("The share is 140 percent.", ("share_out_of_range",)),
    ("The share is 140 stops.", ()),
])
def test_a_share_in_percent_is_between_0_and_100(answer: str, codes: tuple[str, ...]) -> None:
    assert soft("What share of the stops is accessible?", answer) == codes


@pytest.mark.parametrize("question", ["What percentage of the parks have a pond?",
                                      "What proportion of parks have a pond?"])
def test_percentage_and_proportion_of_are_shares(question: str) -> None:
    assert soft(question, "It is 120%.") == ("share_out_of_range",)


def test_a_percentage_change_may_be_above_100() -> None:
    assert soft("By what percentage did the number of stops grow?", "It grew by 120%.") == ()


@pytest.mark.parametrize("answer, codes", [
    ("There are 42 permits.", ()),
    ("There are 0 permits.", ()),
    ("There are -1 permits.", ("count_not_integer",)),
    ("There are 42.5 permits.", ("count_not_integer",)),
    ("In 2024, 42 permits were issued.", ()),
    ("In zone 3 there were 42 permits.", ()),
    ("No permits were issued.", ()),
])
def test_a_count_is_a_whole_number_of_0_or_more(answer: str, codes: tuple[str, ...]) -> None:
    assert soft("How many permits were issued in zone 3?", answer) == codes


@pytest.mark.parametrize("question", ["How many hectares does the park cover?",
                                      "How many trees per hectare are there on average?",
                                      "How many times larger is the north park?"])
def test_a_measure_an_average_or_a_ratio_is_no_count(question: str) -> None:
    assert soft(question, "It is 12.5.") == ()


@pytest.mark.parametrize("question, answer, codes", [
    ("How many permits were issued in 2024?", "2024", ("year_as_value",)),
    ("How many permits were issued in 2024?", "In 2024.", ("year_as_value",)),
    ("How many permits were issued in 2024?", "42 permits were issued in 2024.", ()),
    ("How many permits were issued in 2024?", "2023", ()),
    ("Which year had the most permits, 2023 or 2024?", "2024", ()),
    ("When was the park opened, in 1999 or 2001?", "2001", ()),
    ("In what year, 2023 or 2024, were more permits issued?", "2024", ()),
])
def test_a_year_of_the_question_is_no_value(question: str, answer: str, codes: tuple[str, ...]) -> None:
    assert soft(question, answer) == codes


def test_hard_problems_come_before_soft_ones() -> None:
    assert soft("How many permits were there?", "SELECT COUNT(*) FROM permits -- 4.5") == (
        "sql_text", "count_not_integer")


@pytest.mark.parametrize("question, answer, context, decimals", [
    ("What is the mean area of a park?", "The mean is 5.731 hectares.", "Round to 2 decimals.", 2),
    ("What is the change in stops?", "The change is 3.", "Give the change with its sign.", None),
    ("What share of the stops is accessible?", "The share is 100.1%.", "", None),
    ("How many permits were issued?", "There are 42.5 permits.", "", None),
    ("How many permits were issued in 2024?", "2024", "", None),
])
def test_guard_without_soft_checks_no_soft_code_is_given(question: str, answer: str, context: str,
                                                         decimals: int | None) -> None:
    assert answer_problems(question, context, answer, ContextConventions(decimals=decimals),
                           numbers_of(question, context), soft=False) == ()


@pytest.mark.parametrize("answer, codes", [("SELECT name FROM parks", ("sql_text",)),
                                           ("Residents select trees from the nursery.", ())])
def test_one_bare_column_is_sql_text_only_in_capitals(answer: str, codes: tuple[str, ...]) -> None:
    assert hard("Which park is largest?", answer) == codes


@pytest.mark.parametrize("text", ["Tuesday 8 December 2026", "Tuesday, 8 December 2026", "8 December 2026",
                                  "8th December 2026", "December 8, 2026", "Tuesday, December 8, 2026", "Dec 8, 2026",
                                  "2026-12-08"])
def test_each_form_of_a_date_gives_its_exact_form(text: str) -> None:
    assert date_notes(f"Which buses run on {text}?", "") == "Dates in exact form:\n- 2026-12-08 = 20261208, Tuesday"


def test_the_dates_of_the_question_and_the_context_are_listed_once_each_in_order() -> None:
    notes = date_notes("Which stops are served on Sunday 31 December 2023 and on 1 January 2024?",
                       "Use the timetable valid from 2023-12-31.")

    assert notes == ("Dates in exact form:\n- 2023-12-31 = 20231231, Sunday\n- 2024-01-01 = 20240101, Monday")


def test_a_named_weekday_that_does_not_match_the_date_is_stated() -> None:
    assert date_notes("Which buses run on Monday 8 December 2026?", "") == (
        "Dates in exact form:\n- 2026-12-08 = 20261208, Tuesday (the text says Monday)")


@pytest.mark.parametrize("text", ["30 February 2026", "2026-02-30", "February 30, 2026", "2026-13-01"])
def test_an_impossible_date_is_skipped(text: str) -> None:
    assert date_notes(f"Which buses run on {text}?", "") == ""


def test_a_leap_day_is_a_date() -> None:
    assert date_notes("Which buses ran on 29 February 2024?", "") == (
        "Dates in exact form:\n- 2024-02-29 = 20240229, Thursday")


@pytest.mark.parametrize("question, context", [("How many stops are there?", ""), ("", ""),
                                               ("Which line runs in December?", "Counted in 2026."),
                                               ("How many trips in 8 December?", "")])
def test_a_text_without_a_full_date_gives_no_note(question: str, context: str) -> None:
    assert date_notes(question, context) == ""


def test_a_wrong_weekday_at_any_mention_of_a_date_is_kept() -> None:
    assert date_notes("Which buses run on 2026-12-08?", "That is Monday 8 December 2026; see 8 December 2026.") == (
        "Dates in exact form:\n- 2026-12-08 = 20261208, Tuesday (the text says Monday)")


@pytest.mark.parametrize("code, words", [
    ("empty", "the answer is empty"),
    ("sql_text", "SQL code"),
    ("decimals_exceeded", "more decimals than the 2 the Context asks for"),
    ("missing_sign", "asks for the sign"),
    ("share_out_of_range", "below 0 % or above 100 %"),
    ("count_not_integer", "not a whole number"),
    ("year_as_value", "a year from the question"),
])
def test_each_problem_has_its_exact_reason(code: str, words: str) -> None:
    assert words in problem_reasons((code,), ContextConventions(decimals=2))


def test_the_reasons_of_several_problems_are_joined_once_each() -> None:
    reasons = problem_reasons(("sql_text", "count_not_integer", "sql_text"), ContextConventions())

    assert reasons.count("SQL code") == 1 and "; " in reasons and "not a whole number" in reasons


@pytest.mark.parametrize("question, answer", [
    ("What does [x] mean in the table for Q1 2026?", "Symbol [x] means no data for Q1 2026."),
    ("Which district was planted in 2024?", "The north district, in 2024."),
])
def test_a_year_is_no_wrong_value_when_the_question_asks_for_no_number(question: str, answer: str) -> None:
    assert soft(question, answer) == ()


@pytest.mark.parametrize("question", ["How much was spent in 2024?", "What was the total spent in 2024?",
                                      "What is the number of permits in 2024?"])
def test_a_year_of_the_question_is_no_value_of_a_number_asked_for(question: str) -> None:
    assert soft(question, "In 2024.") == ("year_as_value",)


@pytest.mark.parametrize("question, answer", [
    ("How many fewer trips ran on Sunday than on Monday?", "There were -12 trips."),
    ("How many more trees were planted in 2024 than in 2023?", "-120"),
    ("How many trees less than planned were planted?", "-3.5"),
    ("How many million euros were spent?", "12.5 million euros were spent."),
    ("How many visitors came, in thousands?", "About 12.5 thousand visitors."),
    ("How many FTE work in the parks department?", "12.5 FTE."),
    ("How many trees are in Centar?", "Centar has 1.234 trees."),
    ("How many trees are in Centar?", "Centar has 1,234 trees."),
])
def test_a_difference_a_scale_a_unit_or_a_thousands_separator_is_no_wrong_count(question: str, answer: str) -> None:
    assert soft(question, answer) == ()


@pytest.mark.parametrize("question, answer", [
    ("By how much did the share of accessible stops change, in %?", "It changed by -2.5%."),
    ("What was the percentage of the target reached?", "112%"),
    ("What share of the planned budget was spent?", "It was 104%."),
    ("What is the difference in the share of parks with a pond?", "-3%"),
])
def test_a_change_of_a_share_or_a_share_of_a_target_may_leave_0_to_100(question: str, answer: str) -> None:
    assert soft(question, answer) == ()


@pytest.mark.parametrize("answer", ["The number of stops is 3 lower.", "There are 3 fewer stops.", "It went down by 3.",
                                    "There are 3 more stops.", "It went up by 3.", "It is 3 higher.",
                                    "A reduction of 3 stops.", "3 less than before."])
def test_more_words_give_the_direction_of_a_change(answer: str) -> None:
    assert soft("What is the change in the number of stops?", answer, "Give the change with its sign.") == ()


@pytest.mark.parametrize("answer", [
    "They select sites (mostly parks) from the city list.",
    "Select the option with the most trees: Centar (1,234 trees) from the 2023 register.",
    "Residents select trees from parks.",
    "Planners select, among others, oaks from the nursery.",
])
def test_prose_with_select_and_from_is_not_sql_text(answer: str) -> None:
    assert hard("Which option has the most trees?", answer) == ()


@pytest.mark.parametrize("answer", ["select park from parks", "The query was:\nSELECT park\nFROM parks;",
                                    "Run SELECT DISTINCT zone FROM permits WHERE year = 2024 to see it.",
                                    "It is SELECT MAX(trees) FROM parks."])
def test_sql_at_the_start_of_a_line_or_in_sql_shape_is_sql_text(answer: str) -> None:
    assert hard("Which option has the most trees?", answer) == ("sql_text",)


@pytest.mark.parametrize("text", ["2026-12-12T10:00", "2026-12-12T10:00:00Z", "2026-12-12 10:00"])
def test_an_iso_date_with_a_time_is_a_date(text: str) -> None:
    assert date_notes(f"Which buses run at {text}?", "") == "Dates in exact form:\n- 2026-12-12 = 20261212, Saturday"


def test_an_iso_like_number_with_more_digits_is_no_date() -> None:
    assert date_notes("Which code is 2026-12-123?", "") == ""


def _dates(count: int) -> str:
    return " ".join(f"2026-01-{day:02d}" for day in range(1, count + 1))


def test_the_note_lists_at_most_its_lines_and_says_how_many_more() -> None:
    at_limit = date_notes(_dates(3), "", max_lines=3).splitlines()
    above = date_notes(_dates(4), "", max_lines=3).splitlines()

    assert len(at_limit) == 4 and at_limit[-1] == "- 2026-01-03 = 20260103, Saturday"
    assert above[:4] == at_limit and above[4:] == ["- (1 more date in the text)"]


@pytest.mark.parametrize("text, decimals", [
    ("Give the result to two decimals.", 2),
    ("Report it with two decimal places.", 2),
    ("The value, rounded to one decimal.", 1),
    ("Round to the nearest tenth.", 1),
    ("Round to the nearest hundredth.", 2),
    ("Round to the nearest whole number.", 0),
    ("Give it to 2 d.p.", 2),
    ("Give the count as a whole number.", 0),
    ("Use no decimals.", 0),
    ("Round to 3 decimal places.", 3),
    ("Give the mean (2 d.p.).", 2),
])
def test_the_rounding_asked_is_read_in_words_and_digits(text: str, decimals: int) -> None:
    assert asked_decimals(text) == decimals


@pytest.mark.parametrize("text", ["The decimal separator is a comma.", "The table has two decimal columns.",
                                  "A whole number of parks is listed.", ""])
def test_a_sentence_with_decimal_that_is_no_instruction_gives_no_limit(text: str) -> None:
    assert asked_decimals(text) is None


@pytest.mark.parametrize("answer, codes", [("The mean is 5.73 hectares.", ()),
                                           ("The mean is 5.731 hectares.", ("decimals_exceeded",))])
def test_the_rounding_asked_in_words_in_the_question_is_checked(answer: str, codes: tuple[str, ...]) -> None:
    assert soft("What is the mean area of a park, to two decimals?", answer) == codes


@pytest.mark.parametrize("answer, codes", [("The mean is 5.7 hectares.", ()),
                                           ("The mean is 5.73 hectares.", ("decimals_exceeded",))])
def test_the_rounding_asked_in_words_in_the_context_is_checked(answer: str, codes: tuple[str, ...]) -> None:
    assert soft("What is the mean area of a park?", answer, "Round to the nearest tenth.") == codes


@pytest.mark.parametrize("answer, codes", [("The mean is 5.73 hectares.", ()),
                                           ("The mean is 5.731 hectares.", ("decimals_exceeded",))])
def test_the_largest_limit_of_the_question_and_the_context_counts(answer: str, codes: tuple[str, ...]) -> None:
    # Review 2 (25.11.2026): the largest limit found, no longer the Context's first.
    assert soft("What is the mean area of a park, to two decimals?", answer, "Give it as a whole number.") == codes


@pytest.mark.parametrize("text", [
    "Use the full-precision cell values (shown to 1 decimal in the sheet); round the change to two decimals.",
    "Do not use the figures shown with no decimals; round the change to two decimals.",
])
def test_the_largest_rounding_of_a_text_is_its_limit(text: str) -> None:
    assert asked_decimals(text) == 2


def test_a_decimal_separator_sentence_sets_no_limit_on_an_answer() -> None:
    assert soft("What is the mean area?", "The mean is 5.731 hectares.", "The decimal separator is a comma.") == ()


def test_the_reason_names_the_decimals_read_in_words() -> None:
    reasons = problem_reasons(("decimals_exceeded",), ContextConventions(), "What is the mean, to two decimals?", "")

    assert "more decimals than the 2 the Context asks for" in reasons


@pytest.mark.parametrize("text, decimals", [("Give the result to two decimals.", None),
                                            ("Round to the nearest tenth.", 1), ("Round to 2 decimal places.", 2),
                                            ("The decimal separator is a comma.", None)])
def test_guard_the_shared_conventions_reader_is_unchanged(text: str, decimals: int | None) -> None:
    # Guard test: package A reads rounding words only in checks.py; extract_context_conventions stays as in ef14f02.
    assert extract_context_conventions(text).decimals == decimals


@pytest.mark.parametrize("answer, codes", [
    ("The area is 1235 m2 (0.1235 km2).", ()),
    ("3 of a total of 12.5 hectares are wooded.", ()),
    ("4 out of 7.25 hectares are wooded.", ()),
    ("The total is 6, up from 4.12 last year.", ()),
    ("The area is 5.7 m2 (6 when rounded).", ("decimals_exceeded",)),
    ("In 2024 the area was 5.7 m2.", ("decimals_exceeded",)),
])
def test_only_the_main_number_of_the_answer_is_checked_for_decimals(answer: str, codes: tuple[str, ...]) -> None:
    assert soft("What is the area of the park?", answer, "Round to the nearest whole number.") == codes


@pytest.mark.parametrize("question", ["How many trees changed between 2019 and 2024?",
                                      "What is the difference: how many trees were cut in 2024 compared with 2019?",
                                      "How many trees differ between the two registers?"])
def test_a_count_of_a_change_or_difference_may_be_negative(question: str) -> None:
    assert soft(question, "-120") == ()


@pytest.mark.parametrize("question, answer", [
    ("What is the wooded area?", "Out of 7.25 hectares, 4 are wooded."),
    ("What is the area of zone 3?", "Zone 3 (0.1235 km2) is the largest."),
])
def test_a_total_or_a_conversion_in_brackets_is_never_the_main_number(question: str, answer: str) -> None:
    assert soft(question, answer, "Round to the nearest whole number.") == ()


@pytest.mark.parametrize("answer", ["12.5", "-3"])
def test_different_is_no_word_of_a_change_and_the_count_must_be_whole(answer: str) -> None:
    assert "count_not_integer" in soft("How many different tree species grow in the park?", answer)


def test_a_change_or_difference_word_in_the_context_does_not_free_a_count() -> None:
    assert "count_not_integer" in soft("How many trees grow in the park?", "12.5",
                                       "Counts differ between the 2023 and 2024 editions; use 2024.")


@pytest.mark.parametrize("context", ["Trees with a trunk of less than 10 cm are not counted.",
                                     "See the annex for more details.",
                                     "Plots with fewer than 5 trees are left out."])
def test_more_fewer_or_less_in_the_context_does_not_free_a_count(context: str) -> None:
    assert "count_not_integer" in soft("How many trees grow in the park?", "12.5", context)


@pytest.mark.parametrize("question", ["How many more trees were planted in 2024 than in 2023?",
                                      "How many fewer trees grow in the north park?",
                                      "How many trees less than planned were planted?"])
def test_guard_more_fewer_or_less_in_the_question_frees_a_count(question: str) -> None:
    # Guard test: these words in the question free the count, as before.
    assert "count_not_integer" not in soft(question, "-3")


@pytest.mark.parametrize("context", ["Counts are given in thousands.", "Staff is counted in FTE.", "In hundreds."])
def test_guard_a_scale_or_unit_word_in_the_context_still_frees_a_count(context: str) -> None:
    # Guard test: scale and unit words stay read in the question and the Context.
    assert "count_not_integer" not in soft("How many trees grow in the park?", "12.5", context)


@pytest.mark.parametrize("question", ["How many trees changed between 2019 and 2024?",
                                      "How many trees change each year?",
                                      "How many changes were made to the tree register?",
                                      "How many trees are changing species records?",
                                      "How many differences are there between the registers?",
                                      "How many trees differs between the registers?",
                                      "How many trees differed between the registers?"])
def test_guard_a_count_of_a_change_or_difference_in_the_question_may_be_negative(question: str) -> None:
    # Guard test: each form of the narrow change/difference words frees the count, as before.
    assert "count_not_integer" not in soft(question, "-4")


def test_differing_in_the_question_is_a_change_word() -> None:
    assert "count_not_integer" not in soft("How many trees are differing between registers?", "-4")


@pytest.mark.parametrize("question", ["How many different tree species grow in the park?",
                                      "How many trees are counted differently in the registers?"])
def test_guard_different_and_differently_are_no_change_words(question: str) -> None:
    # Guard test: "different" and "differently" do not free the count, as before.
    assert "count_not_integer" in soft(question, "-4")


# Package B2 (27.11.2026), step 4: a share of exactly 100 % or 0 % is marked share_whole_or_none, a soft code; the
# answer is only marked, never changed. Invented questions on parks, permits and lines.

SHARE_WORDS = ("share", "percentage", "proportion", "percent of", "per cent of")
UNBOUNDED_WORDS = ("change", "difference", "growth", "increase", "decrease", "rise", "fall", "target", "budget",
                   "percentage point", "percentage points", "grow", "grew", "rose", "fell")


def share_codes(question: str, answer: str, numbers: tuple = (), context: str = "",
                words: object = "default") -> tuple[str, ...]:
    from genai_skopje.answering.checks import ShareWords

    found = ShareWords(SHARE_WORDS, UNBOUNDED_WORDS) if words == "default" else words
    return answer_problems(question, context, answer, ContextConventions(), numbers, True, share_words=found)


@pytest.mark.parametrize("answer", ["100 % of the parks have benches.", "It is 0.00%.", "0 per cent of the parks.",
                                    "The share is 100 percent."])
def test_a_share_of_exactly_100_or_0_percent_is_marked(answer: str) -> None:
    assert share_codes("What share of the parks have benches?", answer) == ("share_whole_or_none",)


def test_a_share_of_points_is_a_share_of_a_whole() -> None:
    assert share_codes("What is the share of the points won by the home team?", "The home team won 100.00%.") == (
        "share_whole_or_none",)


def test_a_share_of_a_change_in_any_form_is_not_marked() -> None:
    for question in ("By what percentage did the permits grow?", "By what percentage have the permits increased?",
                     "What share of the budget was spent on parks?", "By how many percentage points did it change?"):
        assert share_codes(question, "It is 0 %.") == (), question


@pytest.mark.parametrize("question, answer, numbers", [
    ("What share of the parks have benches?", "66.67 % of the parks have benches.", ()),
    ("What share of the parks have benches?", "66,67% of the parks have benches.", ()),
    ("How many parks have benches?", "All of them: 100 %.", ()),
    ("What share of the parks have 100% tree cover?", "The share is 100 %.", ((100.0, 0, True),)),
    ("Is the share of parks with benches above 50%?", "No, it is 0 %.", ((50.0, 0, True),)),
    ("What shared bike lanes run to 100 % of the stops?", "100 %.", ()),
])
def test_guard_a_share_that_is_no_whole_or_none_is_not_marked(question: str, answer: str, numbers: tuple) -> None:
    # Guard test: below 100 and above 0, no share word as a whole word, a percentage the question gives, a yes/no.
    assert share_codes(question, answer, numbers) == ()


def test_guard_without_the_share_words_nothing_is_marked() -> None:
    # Guard test: share_words = None is the switch off.
    assert share_codes("What share of the parks have benches?", "100 % of them.", words=None) == ()
    assert answer_problems("What share of the parks have benches?", "", "100 % of them.", ContextConventions(), (),
                           True) == ()


def test_share_whole_or_none_is_a_soft_code() -> None:
    from genai_skopje.answering.checks import is_soft_only

    assert is_soft_only(share_codes("What share of the parks have benches?", "100 %."))


# Package B2, step 5: the reason of share_whole_or_none for the repair.

SHARE_REASON = ("the share came out as exactly 100 % or 0 %: the condition may be in both the numerator and the "
                "denominator, or the division may be integer division, so keep the condition only in the numerator "
                "and multiply by 100.0, and if the share really is 100 % or 0 %, give it again and say why")


def test_the_reason_of_a_share_of_100_or_0_says_where_the_condition_goes() -> None:
    assert problem_reasons(["share_whole_or_none"], ContextConventions()) == SHARE_REASON
    assert problem_reasons(["share_out_of_range", "share_whole_or_none"], ContextConventions()) == (
        f"a share in percent is below 0 % or above 100 %; {SHARE_REASON}")


def test_guard_the_other_reasons_stay_as_they_were() -> None:
    # Guard test: the reasons of package A and B, word for word.
    before = {"empty": "the answer is empty",
              "sql_text": "the answer is SQL code instead of the result in plain words",
              "missing_sign": "the question or its Context asks for the sign, but no number has a + or - sign and no "
                              "word gives the direction",
              "share_out_of_range": "a share in percent is below 0 % or above 100 %",
              "count_not_integer": "the question asks how many, but the count is negative or not a whole number",
              "year_as_value": "the only number is a year from the question, not the value asked for",
              "type_mismatch": "the question asks for a percentage, but the answer has no number",
              "number_not_from_sql": "the main number of the answer is in no SQL result: compute this number in SQL "
                                     "and quote it"}
    for code, reason in before.items():
        assert problem_reasons([code], ContextConventions()) == reason, code
    assert problem_reasons(["decimals_exceeded"], ContextConventions(), context="Round to 1 decimal.") == (
        "a number has more decimals than the 1 the Context asks for")


# Package B2, step 6: a bare 0, 0.0 or 1.0 right after a share word in the same sentence is a share of none or all.

@pytest.mark.parametrize("answer", ["The share of all permits is 0.", "The permits of Centar have a proportion 1.0.",
                                    "Their share: 0.00, as no permit was issued there.", "Share 1.00"])
def test_a_bare_0_or_1_0_after_a_share_word_is_marked(answer: str) -> None:
    assert share_codes("What share of the permits were issued in Centar?", answer) == ("share_whole_or_none",)


@pytest.mark.parametrize("answer, numbers", [
    ("The share of all permits is 0.45.", ()),
    ("The share of all permits is 1.", ()),
    ("There were 0 permits in Centar. The share cannot be given.", ()),
    ("0 permits in Centar, so the share is small.", ()),
    ("The share in 2020 was 1.5 per thousand, and 0 later.", ()),
    ("The share is 0.0, as the Context allows.", ((0.0, 0, False), (1.0, 0, False))),
])
def test_guard_other_bare_numbers_are_not_marked(answer: str, numbers: tuple) -> None:
    # Guard test: a share between 0 and 1, a bare 1, a 0 before the share word or in another sentence, a number of
    # the question or its Context.
    assert share_codes("What share of the permits were issued in Centar?", answer, numbers) == ()


# Package B2, the approach after review 3 (decision of 27.11.2026): a percentage marks the share only when every
# percentage of the answer, but those the question or its Context gives, is 0 or 100; one other percentage anywhere in
# the answer leaves it unmarked, a bare 0, 0.0 or 1.0 after a share word included.

@pytest.mark.parametrize("answer", ["100 % of the parks have benches.",
                                    "The share is 100 %; 100 % were surveyed.",
                                    "The share against a target of 100 % is 0 %.",
                                    "The target was met: the share is 100 %.",
                                    "Against a target of 100 %, none is known.",
                                    "100 % have trees. The share with benches is not known.",
                                    "Only 0 % is the share of parks with benches."])
def test_a_share_whose_percentages_are_all_0_or_100_is_marked(answer: str) -> None:
    assert share_codes("What share of the parks have benches?", answer) == ("share_whole_or_none",)


@pytest.mark.parametrize("answer", ["The share is 40 % and 100 % of the parks have trees.",
                                    "Parks with benches have a 40 % share, compared with 100 % for trees.",
                                    "The share is 100 %, against a target of 40 %.",
                                    "The share is 100 % compared with a target of 80 %.",
                                    "Of 3 parks in Centar, the share with benches is 0 %; 40 % have trees.",
                                    "The share is 0.0, and 40 % of the parks have trees.",
                                    "40 % of the parks have benches; 100 % have trees.",
                                    "40 %, against a target of 100 %.",
                                    "3 parks, which is 100 % of the district; 40 % have benches.",
                                    "The percentage is 40 % (100 % of records checked).",
                                    "40 percent of the parks have benches, and 100 % have trees.",
                                    "100 % of the parks have benches, 99.99 % of them in Centar."])
def test_one_percentage_that_is_not_0_or_100_leaves_the_share_unmarked(answer: str) -> None:
    assert share_codes("What share of the parks have benches?", answer) == ()


@pytest.mark.parametrize("answer, codes", [
    ("100 % of the parks with over 40 % tree cover have benches.", ("share_whole_or_none",)),
    ("35 % of the parks with over 40 % tree cover have benches.", ()),
])
def test_guard_a_percentage_the_question_gives_is_left_out(answer: str, codes: tuple) -> None:
    # Guard test: a percentage the question or its Context gives is no percentage of the answer, as from the start.
    assert share_codes("What share of the parks with over 40 % tree cover have benches?", answer,
                       ((40.0, 0, True),)) == codes


# Review 1 of package B2, fix 4: a share with a decimal comma ("0,00 %", "0,0") is read as a number too.

@pytest.mark.parametrize("answer", ["0,00 % of the parks have benches.", "The share is 100,0 %.",
                                    "The share of the parks is 0,0.", "Their proportion: 1,00."])
def test_a_share_of_100_or_0_with_a_decimal_comma_is_marked(answer: str) -> None:
    assert share_codes("What share of the parks have benches?", answer) == ("share_whole_or_none",)


@pytest.mark.parametrize("answer", ["0,45 % of the parks have benches.", "The share of the parks is 0,45.",
                                    "The share of the parks is 1,000."])
def test_guard_a_decimal_comma_of_no_whole_or_none_and_comma_thousands_are_not_marked(answer: str) -> None:
    # Guard test: a share between 0 and 1 or 0 and 100 %, and three digits after a comma, which are thousands.
    assert share_codes("What share of the parks have benches?", answer) == ()


# Review 1 of package B2, fix 4: the words of the settings: "shares" is a share word, and "differ" and
# "percentage-points" are words of a share that may pass 0 to 100 %.

def settings_share_codes(question: str, answer: str) -> tuple[str, ...]:
    from genai_skopje.answering.checks import ShareWords
    from genai_skopje.answering.config import load_answering_settings

    settings = load_answering_settings()
    words = ShareWords(settings.answer_check_share_words, settings.answer_check_share_unbounded_words)
    return answer_problems(question, "", answer, ContextConventions(), (), True, share_words=words)


def test_shares_is_a_share_word() -> None:
    assert settings_share_codes("What are the shares of the parks with benches in Centar and Aerodrom?",
                                "The shares are 100 % and 0 %.") == ("share_whole_or_none",)


@pytest.mark.parametrize("question", ["What share of the parks gained benches, in percentage-points?",
                                      "How does the share of parks with benches differ between Centar and Aerodrom?",
                                      "By how much has the share of parks with benches differed since 2020?"])
def test_differ_and_percentage_points_with_a_hyphen_are_unbounded(question: str) -> None:
    assert settings_share_codes(question, "It is 0 %.") == ()


# decimal_instructions (30.11.2026): every rounding instruction with the words said about it.
@pytest.mark.parametrize(("text", "expected"), [
    ("Report energy in kWh to 2 decimals, percentages to 1.", [(2, "Report energy in kWh"), (1, "percentages")]),
    ("Report areas in whole square metres.", [(0, "Report areas in square metres")]),
    ("Report the area, and the ride in whole minutes.", [(0, "the ride in minutes")]),
    ("Two decimals.", [(2, "")]),
    ("Give the count. Three decimals for the share.", [(3, "")]),
    ("Report counts with no decimals; shares to two decimal places.", [(0, "Report counts with"), (2, "shares")]),
    ("Round it to a whole number.", [(0, "Round it")]),
    ("Use years from 1 to 2.", []),
    ("Values refer to the whole city.", []),
    ("Take the whole year 2020, to two decimals.", [(2, "Take the whole year 2020")]),
    ("Round to two decimals, scores range from 1 to 5.", [(2, "Round")]),
    ("Round to two decimals, scores are 1 to 5 points.", [(2, "Round")]),
    ("Nothing is asked here.", []),
])
def test_decimal_instructions_give_the_decimals_and_their_scope(text: str, expected: list[tuple[int, str]]) -> None:
    from genai_skopje.answering.checks import decimal_instructions

    assert [(found.decimals, found.scope) for found in decimal_instructions(text)] == expected
