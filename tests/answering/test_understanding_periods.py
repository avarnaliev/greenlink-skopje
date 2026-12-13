"""The periods the model writes, read by the program with the words of the lexicon (package D1, 25.11.2026; the owner's
addition of 25.11.2026): read_period gives the first and last day of the one period of a text. "in", "during", "for"
and "of" before a month with its year give the whole month, leap years included; a year, a calendar year and a quarter
give their whole span; "between ... and" and "from ... to" are ranges with both ends included; an exact day stays one
day. A text with no period, or with more than one, gives None, and so does a text with any other word outside its one
period (the owner's decision of 26.11.2026, "1, whole text or nothing"; review 9 of D1), or with an open word before
it (the owner's decision of 27.11.2026; review 11 of D1). The program reads no period of the question any more (the
owner's decision of 26.11.2026, "remove them"; review 6 of D1). Invented texts."""

import time
from importlib import resources

import pytest

from genai_skopje.answering.lexicon import find_phrases, load_lexicon, parse_lexicon
from genai_skopje.answering.periods import is_open, read_period

LEXICON = load_lexicon()


def _read(text: str) -> tuple[str, str] | None:
    found = read_period(text, LEXICON)
    return None if found is None else (found[0].isoformat(), found[1].isoformat())


@pytest.mark.parametrize("word", ["in", "during", "for", "of", "In", "DURING"])
def test_a_word_of_within_before_a_month_and_its_year_gives_the_whole_month(word: str) -> None:
    assert _read(f"{word} February 2008") == ("2008-02-01", "2008-02-29")


@pytest.mark.parametrize(("year", "last"), [("2008", "29"), ("2009", "28"), ("2000", "29"), ("1900", "28")])
def test_february_has_its_days_in_a_leap_year_and_in_a_common_year(year: str, last: str) -> None:
    assert _read(f"in February {year}") == (f"{year}-02-01", f"{year}-02-{last}")


@pytest.mark.parametrize(("text", "span"), [("in Sept. 2010", ("2010-09-01", "2010-09-30")),
                                            ("Dec 2011", ("2011-12-01", "2011-12-31"))])
def test_a_short_month_name_and_a_month_without_a_word_before_it_are_months_too(text: str,
                                                                               span: tuple[str, str]) -> None:
    assert _read(text) == span


@pytest.mark.parametrize("text", ["in 2000", "in calendar year 2000", "during the year 2000", "during year 2000",
                                  "of calendar year 2000"])
def test_a_year_and_a_calendar_year_give_the_whole_year(text: str) -> None:
    assert _read(text) == ("2000-01-01", "2000-12-31")


@pytest.mark.parametrize(("text", "span"), [
    ("in Q1 2015", ("2015-01-01", "2015-03-31")),
    ("in the first quarter of 2015", ("2015-01-01", "2015-03-31")),
    ("in the second quarter of 2015", ("2015-04-01", "2015-06-30")),
    ("in Q3 2015", ("2015-07-01", "2015-09-30")),
    ("in the fourth quarter of 2016", ("2016-10-01", "2016-12-31")),
    ("Q2 of 2020", ("2020-04-01", "2020-06-30")),
    ("Q3 2026", ("2026-07-01", "2026-09-30")),
])
def test_a_quarter_gives_its_three_months(text: str, span: tuple[str, str]) -> None:
    assert _read(text) == span


@pytest.mark.parametrize("text", ["between March and May 2010", "from March to May 2010",
                                  "from March 2010 to May 2010"])
def test_a_range_of_months_includes_both_months(text: str) -> None:
    assert _read(text) == ("2010-03-01", "2010-05-31")


def test_a_range_of_months_across_years_and_a_range_of_years_include_both_ends() -> None:
    assert _read("from November 2009 to February 2010") == ("2009-11-01", "2010-02-28")
    assert _read("between 2015 and 2019") == ("2015-01-01", "2019-12-31")
    assert _read("from 2015 to 2019") == ("2015-01-01", "2019-12-31")


def test_a_range_that_runs_backwards_is_no_period() -> None:
    assert _read("from 2019 to 2015") is None
    assert _read("from May to March 2010") is None


def test_guard_an_exact_day_stays_one_day() -> None:
    # Guard test: a day with its month and year is one day, never its month.
    assert _read("on 1 February 2008") == ("2008-02-01", "2008-02-01")
    assert _read("February 1, 2008") == ("2008-02-01", "2008-02-01")
    assert _read("2008-02-01") == ("2008-02-01", "2008-02-01")
    assert _read("on 1st February 2008") == ("2008-02-01", "2008-02-01")


def test_an_impossible_day_is_no_period() -> None:
    assert _read("on 30 February 2008") is None
    assert _read("2008-02-30") is None


def test_a_plain_number_or_a_word_like_a_month_is_no_period() -> None:
    assert _read("How many of the 2008 permits may be renewed?") is None
    assert _read("Area of park 2008?") is None


@pytest.mark.parametrize(("text", "found"), [
    ("February 2008", ("2008-02-01", "2008-02-29")),
    ("2008", ("2008-01-01", "2008-12-31")),
    ("Q2 2015", ("2015-04-01", "2015-06-30")),
    ("2008-02-01", ("2008-02-01", "2008-02-01")),
    ("1 February 2008", ("2008-02-01", "2008-02-01")),
    ("13/2/2008", ("2008-02-13", "2008-02-13")),
    ("2/13/2008", ("2008-02-13", "2008-02-13")),
    ("between 2015 and 2019", ("2015-01-01", "2019-12-31")),
])
def test_a_bound_the_model_wrote_is_read_into_its_span(text: str, found: tuple[str, str]) -> None:
    assert _read(text) == found


@pytest.mark.parametrize("text", ["1/2/2008", "soon", "", "February", "in February", "31/2/2008",
                                  "Permits in February 2008 and the March 2009 ones?"])
def test_a_bound_that_cannot_be_read_surely_is_none(text: str) -> None:
    # A month without its year, and two periods in one text, cannot be read surely.
    assert read_period(text, LEXICON) is None


def test_the_phrases_are_found_longest_first_as_whole_words() -> None:
    text = "At most how many non-residential permits, other than the top ones, mostly in Q1 in square metres?"

    assert [(table, name, text[start:end]) for table, name, start, end in find_phrases(LEXICON, text)] == [
        ("comparators", "<=", "At most"), ("ops", "COUNT", "how many"), ("polarity", "exclude", "non-"),
        ("polarity", "exclude", "other than"), ("periods", "neutral", "the"), ("ops", "MAX", "top"),
        ("periods", "within", "in"),
        ("quarters", "1", "Q1"), ("periods", "within", "in"), ("units", "m²", "square metres")]


@pytest.mark.parametrize("text", ["from 1 March 2010 to 5 May 2010", "between 1 March 2010 and 5 May 2010",
                                  "from March 1, 2010 to May 5, 2010"])
def test_a_range_of_days_includes_both_days(text: str) -> None:
    assert _read(text) == ("2010-03-01", "2010-05-05")


# Review 1 of D1 (26.11.2026) read a period after "since", "after", "before", "until", "by" or "from ... onwards" as
# the period it names, and review 10 (27.11.2026) as a bound whose comparator goes its way. Review 11 (27.11.2026)
# found that both include or leave out the wrong end ("after 2015" with >= let 2015 in, "since 2015" with > left it
# out) and that "until" and "by" may take their end in or not, so the owner decided on 27.11.2026: an open text of the
# model is never read; it stays exactly as written.

@pytest.mark.parametrize("text", [
    "since January 2015", "after March 2010", "before 2015", "until March 2020", "by Q1 2015", "since 1 March 2010",
    "from January 2015 onwards", "from 2015 onward", "since 2015", "from 2015 onwards", "after 2015", "until 2019",
    "by 2019", "BEFORE the first quarter of 2016", "Until  Q2 2020", "since the first quarter of 2015",
    "after 2008-02-01", "before 30 June 2012",
])
def test_a_text_with_an_open_word_is_never_read(text: str) -> None:
    assert read_period(text, LEXICON) is None


@pytest.mark.parametrize(("text", "span"), [
    ("2015", ("2015-01-01", "2015-12-31")),
    ("13/2/2008", ("2008-02-13", "2008-02-13")),
    ("in 2015", ("2015-01-01", "2015-12-31")),
    ("on 1 February 2008", ("2008-02-01", "2008-02-01")),
    ("between 2015 and 2019", ("2015-01-01", "2019-12-31")),
    ("from June to August 2026", ("2026-06-01", "2026-08-31")),
])
def test_guard_a_period_without_an_open_word_is_read(text: str, span: tuple[str, str]) -> None:
    # Guard test: it passed from the start.
    assert _read(text) == span


@pytest.mark.parametrize("text", [
    "until between 2015 and 2019", "before from June to August 2026", "since between March and May 2010",
    "after from 1 March 2010 to 5 May 2010", "by 1-15 March 2010", "until July to September 2026",
    "from June–August 2026 onwards", "from 1-15 March 2010 onwards",
])
def test_an_open_word_before_a_range_is_never_read(text: str) -> None:
    # A range has two ends, so an open word before it names no one bound (review 10 of D1).
    assert read_period(text, LEXICON) is None


# Review 12 of D1 (27.11.2026): an open text was told by a second path of its own that missed the forms read_period
# reads alone, so "since 13/2/2008" was no open text and its date was lost on the other side of a bound. One path now:
# a text is open when it is one open word, or "from ... onwards", around a rest that read_period reads.

@pytest.mark.parametrize("text", ["since 13/2/2008", "before 13/2/2008", "until 2/13/2008", "after 13.2.2008",
                                  "from 13/2/2008 onwards", "by 2/13/2008"])
def test_an_open_word_around_a_date_in_numbers_read_period_reads_is_an_open_text(text: str) -> None:
    assert is_open(text, LEXICON) is True


@pytest.mark.parametrize("text", ["before 2015", "since 1 February 2008", "from 2015 onwards", "after 2008-02-01",
                                  "until between 2015 and 2019", "BEFORE the first quarter of 2016", "by Q1 2015"])
def test_guard_an_open_word_around_a_period_read_period_reads_is_an_open_text(text: str) -> None:
    # Guard test: it passed from the start.
    assert is_open(text, LEXICON) is True


@pytest.mark.parametrize("text", ["since 1/7/2007", "before 1/2/2008", "since the first half of 2019",
                                  "since since 2015", "from 2015", "February 2008 onwards", "2015", "in 2015",
                                  "13/2/2008", "managed by the city", "since", "",
                                  "the park after 2015 and before 2019"])
def test_guard_a_text_whose_rest_read_period_does_not_read_is_no_open_text(text: str) -> None:
    # Guard test: it passed from the start; a date that cannot be read surely ("1/7/2007") leaves no open text.
    assert is_open(text, LEXICON) is False


# Review 13 of D1 (27.11.2026): "from ... onwards" was told by a pattern whose time grew with the cube of a run of
# spaces between its words ("from", 1200 spaces and "2015" took 18.7 s). The text is now split once, without
# backtracking: a long run of spaces or new lines is told as quickly, and the same way, as one space.

@pytest.mark.parametrize("space", [" ", "\n", " \n\t"])
@pytest.mark.parametrize("run", [600, 5000])
@pytest.mark.parametrize("words", [("from", "2015"), ("from", "onwards"), ("from", "2015", "onwards"),
                                   ("from", "13/2/2008", "onward")])
def test_a_long_run_of_spaces_in_from_onwards_is_told_quickly_and_as_with_one_space(words: tuple[str, ...],
                                                                                     run: int, space: str) -> None:
    text = (space * run).join(words)

    start = time.perf_counter()
    found = is_open(text, LEXICON)
    took = time.perf_counter() - start

    assert (found, took < 0.2) == (is_open(" ".join(words), LEXICON), True)


def test_guard_from_a_year_without_to_or_onwards_is_no_period() -> None:
    # Guard test: it passed from the start (review 2 of D1, 26.11.2026); "from 2015" alone is neither a range nor an
    # open bound.
    assert _read("from 2015") is None


# Review 1 of D1 (26.11.2026): a fiscal, financial, school or academic year is no calendar year. A year written as a
# span is never a year of four digits; "fiscal" and the like are no words that may stand outside a period, so a text
# with one is never one period as a whole (review 10 of D1).

@pytest.mark.parametrize("text", ["in fiscal year 2019/20", "for 2019/20", "in 2019/2020", "in fiscal year 2019",
                                  "in the financial year 2019", "in school year 2018", "in 2019–20", "in 2019-20",
                                  "in 2019-2020", "in fiscal year 2019-20"])
def test_a_year_of_another_kind_is_no_calendar_year(text: str) -> None:
    assert _read(text) is None


def test_guard_a_year_without_another_kind_is_a_calendar_year() -> None:
    # Guard test: "in 2019" stays the calendar year when nothing says otherwise.
    assert _read("in 2019") == ("2019-01-01", "2019-12-31")


def test_for_a_year_is_the_year_and_a_budget_year_has_a_word_outside_its_period() -> None:
    # "for 2019" is the calendar year; "budget year 2019" and "the budget for 2019" have a word outside their period,
    # so they are no period (reviews 9 and 10 of D1).
    assert _read("for 2019") == ("2019-01-01", "2019-12-31")
    assert _read("budget year 2019") is None
    assert _read("the budget for 2019") is None


# Review 1 of D1 (26.11.2026): a range of days that shares its month and year.

@pytest.mark.parametrize("text", ["from 1 to 15 March 2010", "between 1 and 15 March 2010", "1-15 March 2010",
                                  "1–15 March 2010", "1st - 15th of March 2010",
                                  "between March 1 and March 15, 2010", "from March 1 to 15, 2010"])
def test_a_range_of_days_in_one_month_includes_both_days(text: str) -> None:
    assert _read(text) == ("2010-03-01", "2010-03-15")


def test_two_days_joined_by_and_without_a_range_word_are_no_period() -> None:
    # "on March 1 and March 15, 2010" names two days, not a range, so it cannot be read surely.
    assert _read("on March 1 and March 15, 2010") is None


def test_a_range_of_days_in_one_month_that_runs_backwards_is_no_period() -> None:
    assert _read("15-1 March 2010") is None


# Review 4 of D1 (26.11.2026): a range of months is read whole, with or without a word before it.

@pytest.mark.parametrize(("text", "span"), [
    ("July to September 2026", ("2026-07-01", "2026-09-30")),
    ("June to August 2026", ("2026-06-01", "2026-08-31")),
    ("June–August 2026", ("2026-06-01", "2026-08-31")),
    ("June - August 2026", ("2026-06-01", "2026-08-31")),
    ("November 2025 to February 2026", ("2025-11-01", "2026-02-28")),
    ("during June–August 2026", ("2026-06-01", "2026-08-31")),
])
def test_a_range_of_months_without_a_word_before_it_is_read_whole(text: str, span: tuple[str, str]) -> None:
    assert _read(text) == span


def test_a_range_of_months_without_a_word_before_it_that_runs_backwards_is_no_period() -> None:
    assert _read("September to July 2026") is None


@pytest.mark.parametrize("text", ["from June to August 2026", "between June and August 2026"])
def test_guard_a_range_with_its_words_stays_a_range(text: str) -> None:
    # Guard test: it passed from the start.
    assert _read(text) == ("2026-06-01", "2026-08-31")


@pytest.mark.parametrize("text", ["in June and August 2026", "June and August 2026"])
def test_and_without_between_joins_two_months_so_the_text_is_no_period(text: str) -> None:
    # "June" has no year of its own and is never a range with "August 2026": two months cannot be read surely.
    assert _read(text) is None


@pytest.mark.parametrize("text", ["June, July and August 2026", "March or April 2020", "in Q2 and in March 2020",
                                  "in 2015 and 2017", "on 30 February 2008 and in March 2009"])
def test_a_month_quarter_or_year_beside_a_read_period_makes_the_text_no_period(text: str) -> None:
    # More than one sign of a month or period, read or not, cannot be read surely.
    assert _read(text) is None


@pytest.mark.parametrize(("text", "span"), [("August 2026", ("2026-08-01", "2026-08-31")),
                                            ("from June to August 2026", ("2026-06-01", "2026-08-31")),
                                            ("between June and August 2026", ("2026-06-01", "2026-08-31"))])
def test_guard_one_period_alone_stays_read(text: str, span: tuple[str, str]) -> None:
    # Guard test: it passed from the start.
    assert _read(text) == span


# The owner's decision of 26.11.2026 ("1, whole text or nothing"; review 9 of D1): a text is read only when the whole of
# it is one period. Outside the period it may hold only words of "neutral" or "within" and punctuation, and one open
# word right before it ("since", "from ... onwards") leaves it unread too (review 11 of D1); any other word leaves the
# text unread, never read in part.

@pytest.mark.parametrize("text", [
    "the first half of 2015", "end of 2019", "the end of 2019", "the first week of 2020", "week 12 of 2020",
    "half of 2019", "day 3 of 2020", "Park Zena Borec in 2019", "mid-March 2020", "late in 2019",
    "How many permits were issued in February 2008?", "February 2008 or later", "on or after 1 March 2020",
])
def test_a_text_with_another_word_outside_its_period_is_no_period(text: str) -> None:
    assert _read(text) is None


@pytest.mark.parametrize("text", ["from January 2015", "from 1 March 2010", "after 2015 onwards",
                                  "February 2008 onwards", "since since 2015", "until since 2015"])
def test_an_open_word_out_of_its_place_is_another_word(text: str) -> None:
    # "from" opens a bound only with "onwards" after the period, and "onwards" only after "from"; one open word only.
    assert _read(text) is None


@pytest.mark.parametrize(("text", "span"), [
    ("in the first quarter of 2015", ("2015-01-01", "2015-03-31")),
    ("on 1 February 2008", ("2008-02-01", "2008-02-01")),
    ("(February 2008)", ("2008-02-01", "2008-02-29")),
    ("in February 2008.", ("2008-02-01", "2008-02-29")),
    ("Feb. 2008", ("2008-02-01", "2008-02-29")),
    ("Dec 2019", ("2019-12-01", "2019-12-31")),
])
def test_guard_neutral_words_and_punctuation_around_a_period_leave_it_read(text: str, span: tuple[str, str]) -> None:
    # Guard test: it passed from the start ("in the" and "on" were dropped before; now they are words of "within" and
    # "neutral").
    assert _read(text) == span


@pytest.mark.parametrize("text", ["Parks that may open in 2026", "may open on 1 June 2026", "trees may be cut by 2026"])
def test_guard_may_as_a_verb_is_never_read_as_a_month(text: str) -> None:
    # Guard test: it passed from the start; "may" outside the period was already a second sign of a month.
    assert _read(text) is None


def test_the_neutral_words_are_those_of_the_lexicon() -> None:
    # A lexicon whose only neutral word is "on" leaves "the" a word outside the period.
    package = resources.files("genai_skopje.answering").joinpath("lexicon.toml").read_text(encoding="utf-8")
    onwards = 'onwards = ["onwards", "onward"]'
    lexicon = parse_lexicon(package.replace(onwards, f'{onwards}\nneutral = ["on"]', 1)
                            .replace('neutral = ["on", "the"]\n', "", 1), "lexicon.toml")

    assert read_period("in the first quarter of 2015", lexicon) is None
    assert read_period("on 1 February 2008", lexicon) is not None
