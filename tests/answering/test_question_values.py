"""What the program reads from a question for the SQL prompt (package B, 25.11.2026): its dates in ISO, its numbers
without thousands separators, its quoted text and a yes/no mark, never guessed; the type of answer it expects; and
the checks of a number not from SQL and of a give-up while SQL returned rows. Invented questions."""

from genai_skopje.answering.checks import (COUNT_NOT_INTEGER, GAVE_UP_WITH_ROWS, TYPE_MISMATCH, answer_problems,
                                           gave_up_with_rows, number_not_from_sql,
                                           problem_reasons)
from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.question_values import expected_answer, question_values
from genai_skopje.sql.multipart import ContextConventions

LINE = "Values in the question: "


# Step 1b: the values of the question.

def test_a_date_with_a_first_part_above_12_is_day_first() -> None:
    assert question_values("How many permits were issued after 13/2/2008?") == f"{LINE}13/2/2008 = 2008-02-13"


def test_a_date_with_a_second_part_above_12_is_month_first() -> None:
    assert question_values("How many permits were issued after 2/13/2008?") == f"{LINE}2/13/2008 = 2008-02-13"


def test_an_ambiguous_date_follows_the_order_of_the_source() -> None:
    text = question_values("How many permits were issued after 1.2.2008?", date_orders=frozenset({"dmy"}))

    assert text == f"{LINE}1.2.2008 = 2008-02-01 (day-first, as the dates of the source)"


def test_an_ambiguous_date_follows_the_order_the_context_states() -> None:
    month = question_values("Permits issued after 1/2/2008?", "Dates are written MM/DD/YYYY.")
    day = question_values("Permits issued after 1/2/2008?", "Dates are day-first.")

    assert month == f"{LINE}1/2/2008 = 2008-01-02 (month-first, as the Context says)"
    assert day == f"{LINE}1/2/2008 = 2008-02-01 (day-first, as the Context says)"


def test_the_source_order_goes_before_the_context() -> None:
    text = question_values("Permits issued after 1/2/2008?", "Dates are MM/DD/YYYY.", date_orders=frozenset({"dmy"}))

    assert text == f"{LINE}1/2/2008 = 2008-02-01 (day-first, as the dates of the source)"


def test_an_ambiguous_date_without_a_convention_shows_both_readings() -> None:
    both = f"{LINE}1-2-2008 = 2008-02-01 (day-first) or 2008-01-02 (month-first)"

    assert question_values("Permits issued after 1-2-2008?") == both
    assert question_values("Permits issued after 1-2-2008?", date_orders=frozenset({"dmy", "mdy"})) == both
    assert question_values("Permits issued after 1-2-2008?", "Dates are DD/MM/YYYY or MM/DD/YYYY.") == both


def test_an_impossible_date_is_left_out() -> None:
    assert question_values("Permits issued after 31/2/2008?") == ""
    assert question_values("Permits issued after 0/5/2008?") == ""


def test_a_number_with_dot_thousands_is_read_when_the_context_says_so() -> None:
    text = question_values("Which parcels are larger than 2.862 m²?", "Numbers use a dot as thousands separator.")

    assert text == f"{LINE}2.862 = 2862"


def test_an_ambiguous_number_without_a_convention_shows_both_readings() -> None:
    assert question_values("Which parcels are larger than 2.862 m²?") == (
        f"{LINE}2.862 = 2862 (dot thousands) or 2.862 (decimal point)")
    assert question_values("Which parcels are larger than 12,345 m²?") == (
        f"{LINE}12,345 = 12345 (comma thousands) or 12.345 (decimal comma)")


def test_a_decimal_point_context_keeps_the_number_as_written() -> None:
    assert question_values("Which parcels are larger than 2.862 m²?", "The decimal point is a dot.") == ""


def test_unambiguous_separators_are_removed() -> None:
    text = question_values("Is 1,234,567 more than 1.234.567,5 or 3,5 or 1,234.5 or 42?")

    assert text == f"{LINE}1,234,567 = 1234567; 1.234.567,5 = 1234567.5; 3,5 = 3.5; 1,234.5 = 1234.5; yes/no question"


def test_quoted_text_is_kept_as_written() -> None:
    text = question_values("How many trees has the park's \"Gradski Park\" and 'Karpos 2' or „Центар“?")

    assert text == f'{LINE}"Gradski Park"; "Karpos 2"; "Центар"'


def test_a_yes_no_question_is_marked() -> None:
    for text in ("Is the park larger than 2 ha?", "Check whether the park is open.", "Дали паркот е отворен?",
                 "Were more permits issued in Centar?"):
        assert question_values(text) == f"{LINE}yes/no question"


def test_a_question_with_nothing_to_read_gives_no_line() -> None:
    assert question_values("How many permits were issued in 2008 for 42 parcels?") == ""
    assert question_values("") == ""


def test_a_date_is_not_read_as_numbers() -> None:
    assert question_values("Permits after 13.02.2008?") == f"{LINE}13.02.2008 = 2008-02-13"


# Step 1c: the type of answer the question expects.

def _expected(question: str, context: str = "") -> str:
    found = expected_answer(question, context)
    return "" if found is None else found.line


def test_a_count_is_expected_from_how_many_and_number_of() -> None:
    assert _expected("How many permits were issued in Centar?") == "Expected answer: integer count"
    assert _expected("What is the number of permits in Centar?") == "Expected answer: integer count"


def test_a_measure_or_a_rate_is_no_count() -> None:
    assert _expected("How many hectares does the park cover?") == ""
    assert _expected("What is the average number of trees per park?", "Round to 2 decimals.") == (
        "Expected answer: decimal value with 2 decimals")


def test_a_percentage_is_expected_with_the_decimals_asked() -> None:
    assert _expected("What percentage of permits were issued in Centar?") == "Expected answer: percentage"
    assert _expected("What share of the permits is in Centar, in %?", "Round to one decimal.") == (
        "Expected answer: percentage with 1 decimal")
    assert _expected("What share of the permits is in Centar?", "Give it in percent with 2 decimals.") == (
        "Expected answer: percentage with 2 decimals")


def test_a_decimal_value_is_expected_when_decimals_are_asked() -> None:
    assert _expected("What is the total area of the parks?", "Round to 2 decimals.") == (
        "Expected answer: decimal value with 2 decimals")


def test_a_date_is_expected_from_when_and_what_date() -> None:
    assert _expected("When was the first permit issued?") == "Expected answer: date"
    assert _expected("On what date was the first permit issued?") == "Expected answer: date"


def test_a_yes_no_is_expected_with_the_values_it_asks_for() -> None:
    # Review 1 (25.11.2026): a yes/no answer always comes with the values that support it.
    assert _expected("Is the park larger than 2 ha?") == "Expected answer: yes/no, with the values that support it"
    assert _expected("Were more permits issued in Centar than in Aerodrom? Give both counts.") == (
        "Expected answer: yes/no, with the values that support it, plus both counts")
    assert _expected("Is the share above 20%? Give the area.") == (
        "Expected answer: yes/no, with the values that support it, plus the area")


def test_a_request_or_a_month_is_no_yes_no_question() -> None:
    assert _expected("Can you give the number of permits?") == "Expected answer: integer count"
    assert _expected("May 2020 permits: how many were issued?") == "Expected answer: integer count"
    assert question_values("Could you list the parks of Centar?") == ""
    assert question_values("Can a permit be issued in Aerodrom?") == f"{LINE}yes/no question"


def test_a_name_or_a_list_is_expected_from_which() -> None:
    assert _expected("Which district has the highest percentage of permits?") == "Expected answer: text/name"
    assert _expected("What is the name of the largest park?") == "Expected answer: text/name"
    assert _expected("Which districts have more than 2 permits?") == "Expected answer: list"
    assert _expected("List the parks of Centar.") == "Expected answer: list"


def test_an_unknown_shape_gives_no_line() -> None:
    assert _expected("Describe the parks of Centar.") == ""
    assert _expected("") == ""


def test_the_check_takes_a_fraction_for_an_expected_count_as_a_problem() -> None:
    question = "What is the number of permits in Centar?"
    found = expected_answer(question, "")
    assert found is not None

    assert answer_problems(question, "", "There are 2.5 permits.", ContextConventions(), [], True,
                           expected=found.kind) == (COUNT_NOT_INTEGER,)
    assert answer_problems(question, "", "There are 2 permits.", ContextConventions(), [], True,
                           expected=found.kind) == ()


def test_the_check_takes_a_percentage_without_a_number_as_a_type_mismatch() -> None:
    question = "What percentage of permits were issued in Centar?"
    found = expected_answer(question, "")
    assert found is not None

    assert answer_problems(question, "", "Most of them were.", ContextConventions(), [], True,
                           expected=found.kind) == (TYPE_MISMATCH,)
    assert answer_problems(question, "", "About 40 % were.", ContextConventions(), [], True,
                           expected=found.kind) == ()
    assert "asks for a percentage, but the answer has no number" in problem_reasons([TYPE_MISMATCH],
                                                                                     ContextConventions())


def test_guard_without_an_expected_type_the_check_is_as_before() -> None:
    # Guard test: "number of" is no "how many", so the base check finds nothing here.
    assert answer_problems("What is the number of permits in Centar?", "", "There are 2.5 permits.",
                           ContextConventions(), [], True) == ()


# Step 5: the main number of an answer must come from SQL.

def test_a_number_computed_in_text_is_not_from_sql() -> None:
    assert number_not_from_sql("The total area is 160 m².", [], [(120.0, 0, False), (40.0, 0, False)], 2)


def test_a_number_from_sql_as_given_or_rounded_is_from_sql() -> None:
    sql = [(160.0, 0, False), (66.666667, 6, False)]
    for answer in ("The total area is 160 m².", "It is 66.67 %.", "It is 66.7 %.", "It is 67 %.", "It is 160.0."):
        assert not number_not_from_sql(answer, [], sql, 1)
    assert number_not_from_sql("It is 66.6 %.", [], sql, 1)


def test_a_percentage_of_a_sql_ratio_is_from_sql() -> None:
    assert not number_not_from_sql("66.67 % of the permits.", [], [(0.6666667, 6, False)], 1)


def test_a_number_of_the_question_or_a_year_is_never_the_main_number() -> None:
    assert not number_not_from_sql("More than 2 permits, in 2008.", [(2.0, 0, False)], [(5.0, 0, False)], 1)
    assert not number_not_from_sql("No permit was issued.", [], [(5.0, 0, False)], 1)


def test_no_sql_rows_means_no_check() -> None:
    assert not number_not_from_sql("The total area is 160 m².", [], [], 0)


# Step 6: no give-up while SQL returned rows.

PHRASES = ("cannot", "no data", "not available")


def test_a_give_up_with_rows_is_found() -> None:
    assert gave_up_with_rows("The data is NOT available.", PHRASES, [], 2)
    assert gave_up_with_rows("There is no data for 2008.", PHRASES, [], 2)


def test_a_give_up_without_rows_is_not_found() -> None:
    assert not gave_up_with_rows("The data is not available.", PHRASES, [], 0)


def test_an_answer_with_a_number_is_no_give_up() -> None:
    assert not gave_up_with_rows("It cannot be summed, but the areas are 120 m² and 40 m².", PHRASES, [], 2)
    assert not gave_up_with_rows("The park is cannotable.", PHRASES, [], 2)


def test_a_number_of_the_question_alone_is_still_a_give_up() -> None:
    assert gave_up_with_rows("The 3 parks cannot be compared.", PHRASES, [(3.0, 0, False)], 2)


def test_the_reason_says_how_many_rows_sql_returned() -> None:
    assert problem_reasons([GAVE_UP_WITH_ROWS], ContextConventions(), sql_rows=7) == (
        "SQL returned 7 rows; answer from them or say which part is missing")


# Review 1 (25.11.2026), fix 2: a Yes or No answer is never a give-up.

GIVE_UP = ("cannot", "no data", "insufficient")


def test_an_answer_that_starts_with_yes_or_no_is_no_give_up() -> None:
    for answer in ("No, such a permit cannot be issued in Aerodrom.", "No. The green area is insufficient.",
                   "Yes: it cannot exceed the limit.", "Не, дозвола cannot be issued.", "Да. Insufficient."):
        assert not gave_up_with_rows(answer, GIVE_UP, [], 2)


def test_an_expected_yes_no_answer_is_no_give_up() -> None:
    assert not gave_up_with_rows("Such a permit cannot be issued.", GIVE_UP, [], 2, yes_no=True)
    assert gave_up_with_rows("Such a permit cannot be issued.", GIVE_UP, [], 2)


def test_guard_no_data_is_still_a_give_up() -> None:
    # Guard test: "No" as a word of a give-up phrase is no answer No.
    assert gave_up_with_rows("No data is available for Aerodrom.", GIVE_UP, [], 2)


# Review 1, fix 5: a percentage is expected only when the question asks for one.

def test_a_percent_in_a_condition_asks_for_no_percentage() -> None:
    assert _expected("How many parks have a tree cover above 50%?") == "Expected answer: integer count"
    assert _expected("What is the total area of parks with more than 30 percent tree cover?") == ""


def test_a_percentage_asked_in_words_is_expected() -> None:
    for question in ("What proportion of the parks have benches?",
                     "Give the share of permits in Centar as a percentage.",
                     "How large is the tree cover of Centar in percent?", "By what percentage did the permits grow?"):
        assert _expected(question) == "Expected answer: percentage", question


# Review 1, fix 6: "number of" a measure is no count.

def test_a_number_of_a_measure_is_no_count() -> None:
    for question, answer in (("What is the number of square metres of green area?", "1234.5 m²."),
                             ("What is the total number of kilometres of bike lanes?", "12.5 km.")):
        found = expected_answer(question, "")
        kind = "" if found is None else found.kind
        assert kind != "count", question
        assert answer_problems(question, "", answer, ContextConventions(), [], True, expected=kind) == ()


# Review 1, fix 7: a percentage equal to a number of the question is still a number.

def test_a_percentage_equal_to_a_number_of_the_question_is_no_type_mismatch() -> None:
    question = "What percentage of permits exceed 50% site coverage?"
    found = expected_answer(question, "")
    assert found is not None and found.kind == "percentage"

    assert TYPE_MISMATCH not in answer_problems(question, "", "50%.", ContextConventions(), [(50.0, 0, True)], True,
                                                expected=found.kind)


# Review 2 (25.11.2026), fix A1: "number of" never wins over an asked percentage; only "how many" goes first.

def test_an_asked_percentage_of_a_number_of_things_is_a_percentage() -> None:
    for question in ("What percentage of the total number of permits were approved?",
                     "What proportion of the number of parks have benches?",
                     "Calculate the percentage of the number of permits issued in Centar."):
        found = expected_answer(question, "")
        assert found is not None and found.kind == "percentage", question
        assert COUNT_NOT_INTEGER not in answer_problems(question, "", "45.5", ContextConventions(), [], True,
                                                        expected=found.kind)


# Review 2 (25.11.2026), fix A3: a bold Yes or a Yes with a dash is a Yes too.

def test_a_bold_yes_or_a_yes_with_a_dash_is_no_give_up() -> None:
    for answer in ("**Yes**, it cannot be split further.", "Yes – it cannot be split further.",
                   "No - the green area is insufficient.", "**No.** Insufficient."):
        assert not gave_up_with_rows(answer, GIVE_UP, [], 2), answer


# Owner, 25.11.2026: the checks guessed from the question text can be hints only.

def test_without_question_types_the_question_guesses_find_nothing() -> None:
    conventions = ContextConventions()
    assert answer_problems("How many permits were issued?", "", "12.5 permits.", conventions, [], True,
                           expected="count", question_types=False) == ()
    assert answer_problems("What percentage of permits were issued?", "", "Most.", conventions, [], True,
                           expected="percentage", question_types=False) == ()


def test_without_question_types_the_data_checks_stay() -> None:
    # The decimals of the Context and a share out of 0 to 100 come from the numbers, not from a guess.
    conventions = ContextConventions()
    assert answer_problems("What share of the permits is in Centar?", "Round to 1 decimal.", "It is 140.25 %.",
                           conventions, [], True, question_types=False) == ("decimals_exceeded", "share_out_of_range")


# Package B2 (27.11.2026), step 2: with `parts`, the line names every part a question asks for, in order; the kind
# the checks read is that of the whole question (review 1 of package B2). Since the approach after review 3 (decision
# of 27.11.2026) a part starts only at a question word of `part_words`, after "and", ";", a stop or a comma; a request
# ("Give", "Report", "State") never starts one. Invented questions on permits, parks and lines.

PART_WORDS = ("what", "which", "who", "whose", "when", "where", "how many", "how much", "by how much",
              "to what extent")


def _parts(question: str, context: str = "", words: tuple[str, ...] = PART_WORDS) -> str:
    found = expected_answer(question, context, parts=True, part_words=words)
    return "" if found is None else found.line


def test_a_second_question_word_after_and_adds_its_type() -> None:
    question = "How many permits were issued in Centar and what percentage of all permits is that?"
    found = expected_answer(question, "Round to 2 decimals.", parts=True, part_words=PART_WORDS)

    assert found is not None and found.kind == "count"
    assert found.line == "Expected answer: integer count; percentage with 2 decimals"
    assert _parts("Which bus line has the most stops, and how many stops does it have?") == (
        "Expected answer: text/name; integer count")
    assert _parts("How many permits were issued in Aerodrom and when was the first one issued?") == (
        "Expected answer: integer count; date")
    assert _parts("How many parks are there and what share of them have benches?") == (
        "Expected answer: integer count; percentage")


def test_a_second_question_after_a_comma_a_semicolon_or_a_stop_adds_its_type() -> None:
    assert _parts("How many parks are in Aerodrom, what share of them have benches?") == (
        "Expected answer: integer count; percentage")
    assert _parts("How many parks have benches; what proportion of all parks is that?") == (
        "Expected answer: integer count; percentage")
    assert _parts("Which park is the oldest? How many trees does it have?") == (
        "Expected answer: text/name; integer count")


def test_every_question_word_of_the_setting_starts_a_part() -> None:
    # "by how much" and "to what extent" start a part too.
    assert _parts("How many permits were issued in Centar, and by how much did they grow?", "Round to 1 decimal.") == (
        "Expected answer: integer count; decimal value with 1 decimal")
    assert _parts("Which park is the largest, and to what extent is it green in percent?") == (
        "Expected answer: text/name; percentage")


# Review 4 of package B2 (decision of 27.11.2026): an auxiliary ("is", "does") is no question word of the setting, so a
# yes/no clause after the question makes no part of its own; the line is that of the whole question.
AUXILIARY_CLAUSES = [
    ("How many parks are there, and is the number of trees above 1000?", "Expected answer: integer count"),
    ("What is the share of public parks? Is it above the number of private ones?", "Expected answer: percentage"),
    ("How many trees does the park have? Does it have more trees than in 1990, and by what percentage?",
     "Expected answer: percentage"),
]


def test_an_auxiliary_of_the_default_settings_never_starts_a_part() -> None:
    words = load_answering_settings().expected_answer_part_words
    for question, line in AUXILIARY_CLAUSES:
        assert _parts(question, words=words) == line, question
        assert expected_answer(question, "", parts=True, part_words=words) == expected_answer(question, ""), question


def test_only_the_question_words_of_the_setting_start_a_part() -> None:
    words = ("which",)
    assert _parts("How many parks are there and which is the oldest?", words=words) == (
        "Expected answer: integer count; text/name")
    assert _parts("How many parks are there and what share of them have benches?", words=words) == (
        "Expected answer: integer count")
    # A relative "which" after a bare comma stays in its part.
    assert _parts("How many parks are there, which is the oldest?", words=words) == "Expected answer: integer count"
    assert _parts("How many parks are there and what share of them have benches?", words=()) == (
        "Expected answer: integer count")


# Review 4 of package B2 (decision of 27.11.2026): a first piece of no known shape that starts with no question word
# ("In Centar,", "For 2020,") is no part and never drops the line; the parts start after it.
LEADING_PHRASES = [
    ("In Centar, how many parks are there and what share of them have benches?",
     "Expected answer: integer count; percentage"),
    ("For 2020, how many permits were issued, and what percentage were approved?",
     "Expected answer: integer count; percentage"),
]


def test_the_text_before_the_first_question_word_is_no_part() -> None:
    for question, line in LEADING_PHRASES:
        assert _parts(question) == line, question
    # A leading phrase before a question of one part leaves its line as it is.
    question = "Between 2010 and 2020, how many permits were issued?"
    assert expected_answer(question, "", parts=True, part_words=PART_WORDS) == expected_answer(question, "")


# Review 5 of package B2 (decision of 27.11.2026): only a first piece with no question word at all is no part; one
# with a question word inside ("In which ...", "In Centar, which ...") keeps the type of the whole question, so that
# no part is lost.
QUESTION_WORD_INSIDE = [
    "In which district were the most permits issued, how many were there, and what share were approved?",
    "In Centar, which park is the oldest, how many trees does it have, and what percentage are oaks?",
    "Of all parks, which is the oldest, how many trees does it have, and what share are oaks?",
]


def test_a_first_piece_with_a_question_word_inside_keeps_the_whole_question() -> None:
    for question in QUESTION_WORD_INSIDE:
        found = expected_answer(question, "", parts=True, part_words=PART_WORDS)
        assert found is not None and found.line != "Expected answer: integer count; percentage", question
        assert found == expected_answer(question, ""), question


def test_guard_a_first_part_of_a_known_shape_or_at_a_question_word_stays() -> None:
    # Guard test: a first piece of a known shape stays a part, and one of no known shape that starts with a question
    # word leaves the question of one type, as before review 4.
    assert _parts("List the parks of Centar and which is the oldest?") == "Expected answer: list; text/name"
    question = "What is the state of the park, and how many trees does it have?"
    assert expected_answer(question, "", parts=True, part_words=PART_WORDS) == expected_answer(question, "")


# A known limit kept on purpose (decision of 2026-11-27): a question word anywhere in the first piece, a relative
# "where", "when", "which" or "whose" included, keeps the type of the whole question, as with parts off; never a
# false part.
RELATIVE_CLAUSE_FIRST = [
    "For the parks where benches were installed, how many are there, and what share have lights?",
    "In 2020, when the new rules applied, how many permits were issued and what share were approved?",
    "For parks which have benches, how many are there and what percentage have lights?",
    "Among permits whose applicant is a company, how many were approved and what share were rejected?",
]


def test_guard_a_relative_clause_in_the_first_piece_keeps_the_whole_question() -> None:
    # Guard test: the behaviour of review 5 kept as a known limit; it passed before it was written.
    for question in RELATIVE_CLAUSE_FIRST:
        found = expected_answer(question, "", parts=True, part_words=PART_WORDS)
        assert found is not None and (found.kind, found.line) == ("count", "Expected answer: integer count"), question
        assert found == expected_answer(question, ""), question


REQUESTS = ["Which park is the oldest? Give the count.",
            "What percentage of parks are in Centar? Give the percentage rounded to 2 decimals.",
            "Which district issued the most permits? Give the permit count.",
            "Which tram line is the longest and state the number of its stops.",
            "How many parks have benches? Report the percentage of all parks.",
            "Which district has the most parks? Give the number of parks with decimal coordinates.",
            "Which park is the oldest? Give the exact number of its trees.",
            "What percentage of the parks are in Centar? Give the total area rounded to 1 decimal.",
            "What share of the parks have benches? Give the tree count only.",
            "Which park is the largest? Give the exact figure and the year.",
            "How many permits were issued in Centar? Give the number.",
            "Which park is the oldest? List the trees and provide the count."]


def test_a_request_never_makes_a_part() -> None:
    assert _parts("Which park is the oldest? Give the count.") == "Expected answer: text/name"
    assert _parts("What percentage of parks are in Centar? Give the percentage rounded to 2 decimals.") == (
        "Expected answer: percentage with 2 decimals")
    for question in REQUESTS:
        assert expected_answer(question, "", parts=True, part_words=PART_WORDS) == expected_answer(question, ""), (
            question)


def test_guard_without_parts_the_line_has_one_type() -> None:
    # Guard test: parts = False, the default, gives the line of package B.
    assert _expected("How many permits were issued in Centar and what percentage of all permits is that?") == (
        "Expected answer: integer count")
    assert _expected("Which district issued the most permits? Give the permit count.") == "Expected answer: text/name"


ONE_PART = ["How many permits were issued in Centar?", "What is the number of permits in Centar?",
            "How many hectares does the park cover?", "What percentage of permits were issued in Centar?",
            "When was the first permit issued?", "Is the park larger than 2 ha?",
            "Were more permits issued in Centar than in Aerodrom? Give both counts.",
            "Is the share above 20%? Give the area.", "Which district has the highest percentage of permits?",
            "Which districts have more than 2 permits?", "List the parks of Centar.", "Describe the parks of Centar.",
            "How many permits were issued in Centar and Aerodrom?",
            "Between 2010 and 2020, how many permits were issued?",
            "How many parks, which have benches, are in Centar?",
            "How many permits were issued in 2020, when the rule changed?",
            "How many permits were issued in Centar, where the new park is?",
            "How many permits were issued? Give the answer as a whole number.",
            "What share of the lines are electric? Give the result with 2 decimals.",
            "How many parks are there and what is their state?", ""]


def test_guard_a_question_of_one_part_has_the_same_line_with_parts() -> None:
    # Guard test: a question that asks for one thing, a yes/no with its requests ("Give both counts") included, gets
    # the same line and kind with and without parts.
    for question in ONE_PART:
        assert expected_answer(question, "", parts=True, part_words=PART_WORDS) == expected_answer(question, ""), (
            question)
        assert expected_answer(question, "Round to 1 decimal.", parts=True, part_words=PART_WORDS) == (
            expected_answer(question, "Round to 1 decimal.")), question


# Review 1 of package B2 (27.11.2026), fix 3: with parts only the line names every part; the kind the checks read is
# that of the whole question, as without parts.

AREA_AND_SHARE = "What is the total area in hectares, and what percentage of it is green? Round to 2 decimals."


def test_with_parts_the_kind_is_that_of_the_whole_question() -> None:
    with_parts = expected_answer(AREA_AND_SHARE, "", parts=True, part_words=PART_WORDS)
    without = expected_answer(AREA_AND_SHARE, "")
    assert with_parts is not None and without is not None

    assert with_parts.line == "Expected answer: decimal value with 2 decimals; percentage with 2 decimals"
    assert with_parts.kind == without.kind == "percentage"
    for found in (with_parts, without):
        assert answer_problems(AREA_AND_SHARE, "", "It was measured in 2020.", ContextConventions(), [], True,
                               expected=found.kind) == (TYPE_MISMATCH,)


def test_with_parts_a_whole_question_of_no_known_kind_has_no_kind() -> None:
    # "per" makes the whole question no count, as without parts, while its first part is one.
    question = "How many permits were issued in Centar, and which of them was the largest per area?"
    found = expected_answer(question, "", parts=True, part_words=PART_WORDS)

    assert expected_answer(question, "") is None
    assert found is not None and found.kind == "" and found.line == "Expected answer: integer count; text/name"
