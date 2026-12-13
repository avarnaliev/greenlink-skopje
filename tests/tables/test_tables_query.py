"""Reading what a part of a question names, on the invented tables of tests/tables/queryfixtures.py; the questions are
invented in neutral words."""

from datetime import date

from tables.queryfixtures import context, depot_context, shop_context

from genai_skopje.tables.base import Tables
from genai_skopje.tables.glossary import build_glossary
from genai_skopje.tables.query import read_query, stem, type_words
from genai_skopje.tables.typedbase import TypedContext


def read(part: str, question: str | None = None, extra: str = "", ctx=None):
    return read_query(part, question or part, extra, ctx or context())


def test_single_dates_in_many_formats_part_first_then_the_rest():
    q = read("What happened on 3 February 2025?",
             "What happened on 3 February 2025? And on March 9, 2025 or 2025-02-05?")
    assert q.dates == (date(2025, 2, 3), date(2025, 3, 9), date(2025, 2, 5))
    assert read("Nothing here?", "Nothing here? Look at 2025-02-05.").dates == (date(2025, 2, 5),)


def test_a_date_range_in_each_notation_and_its_end_points_are_not_single_dates():
    for text in ("from 3-7 February 2025", "from 3 to 7 February 2025", "between 3 and 7 February 2025",
                 "from 3–7 February 2025", "between 3 February 2025 and 7 February 2025",
                 "from 2025-02-03 to 2025-02-07", "between 2025-02-03 and 2025-02-07"):
        q = read(f"How many pears were sold {text}?")
        assert q.date_ranges == ((date(2025, 2, 3), date(2025, 2, 7)),), text
        assert q.dates == (), text
    across = read("From 28 January to 3 February 2025, how many pears?")
    assert across.date_ranges == ((date(2025, 1, 28), date(2025, 2, 3)),)
    assert read("from 7 to 3 February 2025").date_ranges == ((date(2025, 2, 3), date(2025, 2, 7)),)


def test_an_impossible_date_is_dropped():
    q = read("Look at 31 February 2025 and 1 to 40 March 2025.")
    assert q.dates == () and q.date_ranges == ()


def test_years_alone_but_not_inside_dates_or_before_a_counting_noun():
    q = read("Compare 2023 with 2024 on 3 February 2025 and the 2000 rows.")
    assert q.years == (2023, 2024)
    assert read("Total in 2022?", "Total in 2022? And in 2021.").years == (2022, 2021)
    assert read("Which month in 2024?").years == (2024,)


def test_numbers_as_written_outside_dates_and_stated_counts_with_separators():
    q = read("The note says 48,213 records and 250 rows, 12 days, 3.5 units on 3 February 2025 in 2025.")
    assert [raw for raw, _ in q.numbers] == ["48,213", "250", "12", "3.5", "2025"]
    assert dict(q.numbers)["48,213"] == 48213.0
    assert q.stated_counts == (48213, 250)


def test_a_count_with_a_counting_noun_is_a_stated_count_not_a_year():
    assert read("The file holds 2000 rows.").stated_counts == (2000,)
    assert read("In 2024 it held 2,500 rows.").stated_counts == (2500,)


def test_decimals_from_digits_words_the_context_or_the_default():
    assert read("Round to 3 decimals.").decimals == 3
    assert read("Give it to six decimal places.").decimals == 6
    assert read("A plain question?", extra="Answer with 1 decimal place.").decimals == 1
    assert read("Round to 4 decimals.", extra="Use 1 decimal.").decimals == 4
    assert read("A plain question?").decimals == 2
    assert read("Use seventeen decimals.").decimals == 2


def test_columns_named_exactly_whole_words_case_insensitive_and_underscore_as_space():
    q = read("Is the Entry Date a key? Compare PEARS with apples, not pearsonal values.")
    assert q.columns == ("entry_date", "pears", "apples")
    assert read("Does a pear count?").columns == ()
    assert read("What is seq?").columns == ("seq",)


def test_a_one_letter_column_is_named_only_in_quotes():
    one = TypedContext(Tables.from_csv_texts({"t": "entry_date,a,b\n2025-02-01,1,2\n2025-02-02,3,4\n"}))
    assert read_query("Is a day short?", "x", "", one).columns == ()
    assert read_query("Is `a` the sum?", "x", "", one).columns == ("a",)


def test_measures_are_the_named_numeric_columns():
    q = read("What is the mean of apples and fruit on 3 February 2025?")
    assert q.measures == ("apples", "fruit")
    # a flag or a date is no measure even when named
    assert read("Is rain linked to entry_date?").measures == ()


def test_measures_by_the_glossary_with_plural_and_the_sum_column_first_for_total():
    q = read("What is the total of the fruits sold in all?")
    # "sold" is in the descriptions of three columns of eight, so it selects none of them
    assert q.measures == ("fruit",)
    assert read("How many fruits were sold?").measures[0] == "fruit"
    assert read("How many pears were sold, on average?").measures[0] == "pears"


def test_the_glossary_is_empty_when_there_are_no_documents():
    assert read("How many fruits were sold?", ctx=context(())).measures == ()


def test_flags_named_or_described_by_a_word_of_the_part():
    assert read("What is the mean when the rain flag is set?").flags == ("rain",)
    assert read("Compare the days when it rained.").flags == ("rain",)
    assert read("Compare the pears.").flags == ()


def test_codes_and_labels_follow_a_column_name_or_a_description_word():
    q = read("How many rows have category 4, and what is the mean for interval 2?")
    assert q.codes == (("tier", "4"),) and q.labels == ("2",)
    named = read("Take tier 3 and bin 1 and bin = 2.")
    assert named.codes == (("tier", "3"),) and named.labels == ("1", "2")
    assert read("Take tier 3 and category 3.").codes == (("tier", "3"),)
    # a number after a date or a year is no code
    assert read("On 3 February 2025 in category X?").codes == ()


def test_first_and_last_row_of_a_table_by_stem_or_by_a_word_of_the_key():
    q = read("What is the first ledger record?")
    assert (q.row_position, q.row_table) == ("first", "ledger")
    q = read("Which is the last interval stored?")
    assert (q.row_position, q.row_table) == ("last", "stalls")
    assert read("The first stalls row.").row_table == "stalls"
    none = read("The first thing we saw was fine.")
    assert (none.row_position, none.row_table) == (None, None)


def test_extreme_words_from_the_toml():
    assert read("Which day had the highest fruit?").extreme == "max"
    assert read("Which day had the fewest pears?").extreme == "min"
    assert read("Peak or lowest?").extreme == "max"
    assert read("Which day was it?").extreme is None


def test_coefficients_and_a_flat_amount_per_date():
    q = read("Pay 2.50 dollars per pear and 1.5 per apples, plus 10 for each qualifying day from 3 to 5 February 2025.")
    assert q.coefficients == ((2.5, "pears"), (1.5, "apples"))
    assert q.flat_per_date == 10.0
    assert q.date_ranges == ((date(2025, 2, 3), date(2025, 2, 5)),)
    assert q.stated_counts == ()


def test_a_flat_amount_with_a_currency_sign_and_a_separator_and_no_coefficient():
    q = read("A fee of $1,200 per date applies.")
    assert q.flat_per_date == 1200.0 and q.coefficients == ()
    assert read("We pay 5 per widget.").coefficients == ()
    assert read("We pay 5 per widget.").flat_per_date is None


def test_a_coefficient_word_names_a_column_by_a_word_of_its_description():
    assert read("Costs 3 per fruit sold.").coefficients == ((3.0, "fruit"),)


def test_words_are_the_lower_case_words_of_the_part_and_the_text_is_kept():
    q = read("What is the Mean of Pears?", extra="the context")
    assert q.words == frozenset({"what", "is", "the", "mean", "of", "pears"})
    assert q.text == "What is the Mean of Pears?" and q.context == "the context"


def test_an_empty_part_gives_an_empty_query():
    q = read("", "")
    assert (q.dates, q.columns, q.measures, q.codes, q.flags, q.extreme) == ((), (), (), (), (), None)


def test_a_code_or_a_label_named_twice_is_listed_once():
    q = read("Take tier 3, then tier 3 again, bin 1 and bin 1.")
    assert q.codes == (("tier", "3"),) and q.labels == ("1",)


def test_a_table_without_a_date_key_and_blank_cells_still_gives_the_sum_column():
    documents = (("d.txt", "x: widget part\ny: widget part\nz: widget total\n"),)
    built = Tables.from_csv_texts({"items": "x,y,z\n1,2,3\n,5,5\n4,,4\n2,2,4\n"})
    ctx = TypedContext(built, documents, glossary=build_glossary(documents, ["x", "y", "z"]))
    q = read_query("What are the total widgets of the first items row?", "x", "", ctx)
    assert q.measures[0] == "z" and set(q.measures) == {"x", "y", "z"}
    assert (q.row_position, q.row_table) == ("first", "items")


def test_stem_and_the_toml_words():
    assert (stem("Rows"), stem("categories"), stem("glass"), stem("is")) == ("row", "category", "glass", "is")
    assert "highest" in type_words()["query"]["max_words"]


def test_a_word_that_describes_several_columns_gives_the_first_one_only():
    assert read("How many rows where sold 5?").codes == (("apples", "5"),)


def shop(part: str, question: str | None = None, extra: str = ""):
    return read_query(part, question or part, extra, shop_context())


def test_two_words_name_a_one_word_column_joined_singular_or_plural():
    q = shop("How many work flags are set on the busiest day?")
    assert q.columns == ("workflag",) and q.flags == ("workflag",)
    assert shop("What is the mean of Walk Ins?").columns == ("walkins",)
    assert shop("Mean of the sky class on a day?").columns == ("skyclass",)
    assert shop("Is a work flagged day busy?").columns == ()


def test_a_word_of_a_table_name_or_in_many_descriptions_does_not_select_a_measure():
    assert shop("What was the first hourly record?").measures == ()
    assert shop("How many customers came?").measures == ()
    assert shop("What is the traffic?").measures == ()
    assert shop("How many were reported online?").measures == ("online",)


def test_a_code_after_a_two_word_name_or_the_start_of_a_column_name():
    assert shop("How many rows have sky class 3?").codes == (("skyclass", "3"),)
    assert shop("How many rows have sky class 9?").codes == ()
    assert shop("On days with wind 4, how many came?").codes == (("windforce", "4"),)
    assert shop("On days with wind 9, how many came?").codes == ()
    assert shop("On days with windy 4, how many came?").codes == ()


def test_first_and_last_row_with_a_table_adjective():
    q = shop("What is the first hourly record?")
    assert (q.row_position, q.row_table) == ("first", "grid")
    q = shop("What is the last daily entry?")
    assert (q.row_position, q.row_table) == ("last", "traffic")
    assert shop("The first daily newspaper.").row_table is None
    assert shop("The first monthly record.").row_table is None


def test_a_named_holiday_with_a_year_is_a_date():
    q = shop("How many customers came on Boxing Day 2030?")
    assert q.dates == (date(2030, 12, 26),) and q.years == ()
    assert shop("On New Year\u2019s Day in 2031 and Christmas Eve of 2029?").dates == (date(2031, 1, 1), date(2029, 12, 24))
    assert shop("How many came on Boxing Day?").dates == ()
    assert shop("In 2030 on Independence Day.").dates == (date(2030, 7, 4),)


def test_the_measure_of_a_share_is_the_total_not_the_numerator():
    q = shop("What share of walkins comes on the busiest day?")
    assert q.measures == ("total",) and "walkins" in q.columns
    assert shop("What proportion of the online customers came on the busiest day?").measures == ("total",)
    assert shop("What share of walkins is there in online?").measures == ("online",)
    # no numeric column right after the share word: the part is read as usual
    assert shop("What share of the days is busy, by work flag?").measures == ()
    assert shop("What share of work flags is set?").measures == ()


def test_decimals_may_be_asked_in_another_part_of_the_question():
    assert shop("How many customers?", "Round to 3 decimals. How many customers?").decimals == 3
    assert shop("Round to 4 decimals.", "Use 1 decimal. Round to 4 decimals.").decimals == 4


def depot(part: str):
    return read_query(part, part, "", depot_context())


def test_a_word_that_starts_another_columns_name_does_not_select_a_flag():
    q = depot("On days with wind 4, how many pallets came?")
    assert q.flags == () and q.codes == (("windforce", "4"),)
    # the flag is still found by a word of its own description and by its name
    assert depot("Were wind gusts above the limit?").flags == ("gustflag",)
    assert depot("How many pallets on days with the gust flag set?").flags == ("gustflag",)


def test_a_column_start_before_a_code_word_and_a_number_gives_the_code():
    assert depot("How many pallets on days of wind level 4?").codes == (("windforce", "4"),)
    assert depot("How many pallets on days of wind category 2?").codes == (("windforce", "2"),)
    assert depot("How many pallets on days of wind level 9?").codes == ()
    assert depot("How many pallets on days of storm level 4?").codes == ()


def test_the_numerator_of_a_share_classed_as_a_word_and_its_total_measure():
    q = shop("What share of the total traffic classed as online came on the busiest day?")
    assert "online" in q.columns and q.measures == ("total",)
    q = shop("What share classed as online came on the busiest day?")
    assert "online" in q.columns and q.measures == ("total",)
    q = depot("What share of the goods counted as crates came on the busiest day?")
    assert "crates" in q.columns and q.measures == ("volume",)
    # a word that names no column leaves the part as it was
    assert shop("What share of the days classed as busy came on the busiest day?").measures == ()
