"""The program checks the model's reading (package D1, 25.11.2026), without a model. It never replaces a period (the
owner's decision of 26.11.2026, "Yes, only mark", review 3) and gives no note on a period from the words of the
question (the owner's decision of 26.11.2026, "remove them", review 6): the model's period goes to ISO, a closed
period with an open comparator becomes the model's own bound date, and one that cannot be read, or an open text of the
model ("before 2015"; review 11), stays as written and is only marked. Dates go to ISO, a value that is
one number loses its thousands separators, units take the data's spelling, and a part computed from other parts gets
its dependencies. The op and include or exclude are never changed either, only marked and noted with what the question
says. Each change is a mark. Invented questions, among them the cases of the quick test of 25.11.2026 in other
words."""

from dataclasses import replace

import pytest

from genai_skopje.answering.correction import correct_understanding
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.understanding import EXCLUDE, INCLUDE, Compare, Filter, Part, Period, Understanding

LEXICON = load_lexicon()


def _one(*filters: Filter, op: str = "COUNT") -> Understanding:
    return Understanding((Part(op, "permits", "permit", filters=filters),), "count")


def _fix(reading: Understanding, question: str) -> tuple[Understanding, tuple[str, ...]]:
    return correct_understanding(reading, question, LEXICON)


def _period(reading: Understanding) -> Period | None:
    return reading.parts[0].filters[0].period


# The owner's decision of 26.11.2026 ("remove them", review 6 of D1): four reviews in a row found notes on a period of
# the question that claimed more than the program had read ("after the end of 2019", "in 2019 or later", "except in
# 2015", "the following year", "on or after"), so the program gives none. The reading stays as the model wrote it.

@pytest.mark.parametrize(("question", "read"), [
    ("How many trees were planted in 2021?", ("2020-01-01", "2020-12-31")),
    ("How many trees were planted in March 2021?", ("2021-04-01", "2021-04-30")),
    ("How many permits were issued after the end of 2019?", ("2020-01-01", "2020-12-31")),
    ("How many trees were planted in 2019 or later?", ("2020-01-01", "2020-12-31")),
    ("How many trees were planted except in 2015?", ("2016-01-01", "2016-12-31")),
    ("How many trees were planted in 2015, and how many the following year?", ("2016-01-01", "2016-12-31")),
    ("How many permits were issued before 2015?", ("2015-01-01", "2015-12-31")),
    ("How many permits were issued after 2013?", ("2013-01-01", "2013-12-31")),
    ("How many trees before 0001?", ("0002-01-01", "0002-12-31")),
    ("How many permits were issued on 15 March 2020?", ("2020-04-01", "2020-04-30")),
    ("How many permits were issued in 2020, and how many in March 2020?", ("2019-03-05", "2019-03-05")),
    ("How many permits were issued in February 2008 or in March 2009?", ("2010-05-01", "2010-05-31")),
    ("How many permits were issued in mid-March 2020?", ("2021-04-01", "2021-04-30")),
    ("How many permits were still open at the end of 2019?", ("2021-04-01", "2021-04-30")),
    ("How many permits were issued in the first quarter of 2015?", ("2016-02-01", "2016-02-01")),
    ("How many trees were planted during the year 2015?", ("2016-02-01", "2016-02-01")),
    ("How many trees were planted in 2015 and 2017?", ("2017-01-01", "2017-12-31")),
    ("How many trees were planted in 2016 and 2017?", ("2017-01-01", "2017-12-31")),
    ("How many trees were planted in March 2016 through 2018?", ("2018-01-01", "2018-12-31")),
    ("How many trees were planted in 2014 and in 2016–2018?", ("2016-01-01", "2018-12-31")),
    ("How many trees were planted in Q2 and in March 2020?", ("2019-04-01", "2019-06-30")),
    ("How many trees were planted on 1/4/2020 and in March 2020?", ("2020-01-04", "2020-01-04")),
    ("How many trees were planted in June 2020, and how many from May?", ("2020-05-01", "2020-05-31")),
    ("How many trees were planted in FY2019 and in March 2020?", ("2018-07-01", "2019-06-30")),
    ("How many permits were issued in February?", ("2007-03-01", "2007-03-01")),
])
def test_a_question_with_a_period_gives_no_note_on_the_reading(question: str, read: tuple[str, str]) -> None:
    reading = _one(Filter("issued", period=Period(*read)))

    assert _fix(reading, question) == (reading, ())


@pytest.mark.parametrize(("question", "read"), [
    ("How many permits were issued in February 2008?", ("2008-02-01", "2008-02-01")),
    ("How many trees were planted in 2020, and how many in April 2020?", ("2020-04-05", "2020-04-05")),
    ("How many trees were planted late in 2019?", ("2019-10-01", "2019-12-31")),
    ("How many trees were planted in May 2021, and how many in the same period in 2020?",
     ("2020-05-01", "2020-05-31")),
    ("How many trees were planted the day before 1 March 2020?", ("2020-02-29", "2020-02-29")),
    ("How many trees were planted 30 days after 1 March 2020?", ("2020-03-31", "2020-03-31")),
    ("How many permits were issued in 2020, and how many in March 2020?", ("2020-03-01", "2020-03-31")),
    ("How many permits were issued in 2020, and how many in March 2020?", ("2020-01-01", "2020-12-31")),
    ("How many permits were issued on 15 March 2020?", ("2020-03-15", "2020-03-15")),
    ("How many permits were issued in 2019?", ("2019-01-01", "2019-06-30")),
    ("How many trees were planted in the first six months of 2019?", ("2019-01-01", "2019-06-30")),
    ("How many permits were still open at the end of 2019?", ("2019-12-31", "2019-12-31")),
    ("How many permits were issued in late March 2020?", ("2020-03-20", "2020-03-31")),
    ("How many permits were issued in mid-March 2020?", ("2020-03-10", "2020-03-20")),
    ("How many permits were issued in the last week of March 2020?", ("2020-03-25", "2020-03-31")),
    ("How many trees were cut in the same quarter of 2019?", ("2019-04-01", "2019-06-30")),
    ("How many permits were open at the end of the year 2019?", ("2019-12-31", "2019-12-31")),
    ("How many permits were valid as of March 2020?", ("2020-03-01", "2020-03-01")),
    ("How many trees were watered from early July to September 2026?", ("2026-07-10", "2026-09-30")),
    ("How many trees were watered in 2020, and how many at the end of 2019?", ("2019-12-31", "2019-12-31")),
    ("How many trees after 9999?", ("0001-01-01", "9999-12-31")),
    ("How many trees before 0001?", ("0001-01-01", "9999-12-31")),
    ("How many permits were issued before 2015?", ("2014-01-01", "2014-12-31")),
    ("How many permits were issued after 2013?", ("2014-01-01", "2014-12-31")),
    ("How many permits were issued since January 2015?", ("2015-01-01", "2015-01-31")),
    ("How many permits were issued on 1 February 2008?", ("2008-02-01", "2008-02-01")),
    ("How many permits were issued from 1 March 2010 to 5 May 2010?", ("2010-03-01", "2010-05-05")),
    ("How many permits were issued after the fire?", ("2008-01-01", "2009-12-31")),
])
def test_guard_a_reading_in_iso_stays_silent_whatever_the_question_says(question: str, read: tuple[str, str]) -> None:
    # Guard test: it passed from the start; these readings were silent before the notes were removed too.
    reading = _one(Filter("issued", period=Period(*read)))

    assert _fix(reading, question) == (reading, ())


def test_a_month_in_words_becomes_its_iso_span() -> None:
    reading = _one(Filter("issued", period=Period("February 2008", "February 2008")))

    fixed, marks = _fix(reading, "How many permits were issued during February 2008?")

    assert _period(fixed) == Period("2008-02-01", "2008-02-29")
    assert marks == ("period_iso",)


@pytest.mark.parametrize(("question", "read", "iso"), [
    ("How many permits were issued for February 2008?", ("2008", "2008"), ("2008-01-01", "2008-12-31")),
    ("How many permits were issued between 2015 and 2019?", ("2015", "2015"), ("2015-01-01", "2015-12-31")),
    ("How many permits were issued in February 2008 and in March 2008?", ("February 2008", "March 2008"),
     ("2008-02-01", "2008-03-31")),
    ("How many permits were issued after the fire?", ("2008", "2009"), ("2008-01-01", "2009-12-31")),
])
def test_a_reading_is_put_in_iso_and_silent(question: str, read: tuple[str, str], iso: tuple[str, str]) -> None:
    fixed, marks = _fix(_one(Filter("issued", period=Period(*read), comparator="between")), question)

    assert (_period(fixed), fixed.parts[0].notes, marks) == (Period(*iso), (), ("period_iso",))


def test_a_wrong_reading_in_words_is_put_in_iso_without_a_note() -> None:
    fixed, marks = _fix(_one(Filter("issued", period=Period("2020", "2020"))), "How many permits were issued in 2021?")

    assert (_period(fixed), fixed.parts[0].notes, marks) == (Period("2020-01-01", "2020-12-31"), (), ("period_iso",))


@pytest.mark.parametrize("question", ["How many permits were issued between March 1 and March 15, 2010?",
                                      "How many permits were issued 1-15 March 2010?"])
def test_a_range_of_days_in_one_month_is_kept_whole(question: str) -> None:
    reading = _one(Filter("issued", period=Period("March 1, 2010", "March 15, 2010")))

    fixed, _ = _fix(reading, question)

    assert _period(fixed) == Period("2010-03-01", "2010-03-15")


# A reading that cannot be read stays as the model wrote it and is only marked period_unread, for the log; the model
# never sees the mark.

@pytest.mark.parametrize(("question", "read"), [
    ("How many permits were issued in Q1 2015?", ("the second month", "the second month")),
    ("How many permits were issued after the fire?", ("soon", "later")),
    ("How many permits were issued in February?", ("February", "February")),
])
def test_a_reading_that_cannot_be_read_is_kept_and_only_marked(question: str, read: tuple[str, str]) -> None:
    reading = _one(Filter("issued", period=Period(*read)))

    assert _fix(reading, question) == (reading, ("period_unread",))


def test_a_value_that_is_a_period_becomes_one() -> None:
    reading = _one(Filter("issued", "February 2008"))

    fixed, marks = _fix(reading, "How many permits were issued in February 2008?")

    assert fixed.parts[0].filters[0] == Filter("issued", period=Period("2008-02-01", "2008-02-29"))
    assert marks == ("value_period",)


@pytest.mark.parametrize("value", ["June and August 2026", "June, July and August 2026", "March or April 2020"])
def test_a_value_with_more_than_one_month_stays_as_the_model_wrote_it(value: str) -> None:
    # Two or more months cannot be read surely: no value_period, no ISO, and the value is untouched.
    reading = _one(Filter("issued", value))

    assert _fix(reading, "How many permits were issued then?") == (reading, ())


# The owner's decision of 26.11.2026 ("1, whole text or nothing"; review 9 of D1): the program puts the model's text in
# ISO only when the whole text is one period. A text with any other word stays exactly as the model wrote it: no
# value_period, no period_iso, no period_bound, and the name in it is never lost.

@pytest.mark.parametrize(("name", "value"), [
    ("issued", "the first half of 2015"), ("issued", "end of 2019"), ("issued", "the first week of 2020"),
    ("issued", "week 12 of 2020"), ("issued", "half of 2019"), ("issued", "day 3 of 2020"),
    ("park", "Park Zena Borec in 2019"),
])
def test_a_value_with_a_word_outside_its_period_stays_as_the_model_wrote_it(name: str, value: str) -> None:
    reading = _one(Filter(name, value))

    assert _fix(reading, "How many permits were issued then?") == (reading, ())


@pytest.mark.parametrize("value", ["may open in 2026", "Parks that may close by 2026"])
def test_guard_may_as_a_verb_in_a_value_stays_as_the_model_wrote_it(value: str) -> None:
    # Guard test: it passed from the start; "may" was already a second sign of a month.
    reading = _one(Filter("status", value))

    assert _fix(reading, "Which parks may open?") == (reading, ())


@pytest.mark.parametrize("comparator", ["=", ">=", "<"])
@pytest.mark.parametrize("value", ["managed by the city", "built before the war", "open since spring",
                                   "the park after 2015 and before 2019"])
def test_guard_a_value_with_an_open_word_but_no_one_period_stays_without_a_mark(value: str, comparator: str) -> None:
    # Guard test: it passed from the start; a text with an open word that is not one period as a whole is no open
    # period of the model, so it gets no mark of a period.
    reading = _one(Filter("status", value, comparator=comparator))

    assert _fix(reading, "Which parks are there?") == (reading, ())


@pytest.mark.parametrize("written", ["the first half of 2015", "end of 2019", "week 12 of 2020", "day 3 of 2020"])
def test_a_period_with_a_word_outside_it_is_kept_and_only_marked(written: str) -> None:
    reading = _one(Filter("issued", period=Period(written, written)))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize("comparator", [">=", ">", "<", "<="])
def test_an_open_bound_with_a_word_outside_its_period_is_kept_and_only_marked(comparator: str) -> None:
    reading = _one(Filter("issued", period=Period("end of 2019", "end of 2019"), comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize(("value", "period"), [
    ("in the first quarter of 2015", Period("2015-01-01", "2015-03-31")),
    ("from June to August 2026", Period("2026-06-01", "2026-08-31")),
    ("between 2015 and 2019", Period("2015-01-01", "2019-12-31")),
    ("February 2008", Period("2008-02-01", "2008-02-29")),
])
def test_guard_a_value_that_is_one_period_with_neutral_words_becomes_its_period(value: str, period: Period) -> None:
    # Guard test: it passed from the start.
    fixed, marks = _fix(_one(Filter("issued", value)), "How many permits were issued then?")

    assert (fixed.parts[0].filters[0], marks) == (Filter("issued", period=period), ("value_period",))


@pytest.mark.parametrize(("value", "plain", "mark"), [
    ("13 February 2008", "2008-02-13", "date_iso"),
    ("2/13/2008", "2008-02-13", "date_iso"),
    ("1,234,567", "1234567", "number_plain"),
    ("1.234.567", "1234567", "number_plain"),
    ("500 square metres", "500 m²", "unit"),
    ("2,500,000 sq m", "2500000 m²", "number_plain"),
    ("1,234.5", "1234.5", "number_plain"),
    ("1.234,5", "1234.5", "number_plain"),
])
def test_a_value_is_put_in_exact_form(value: str, plain: str, mark: str) -> None:
    fixed, marks = _fix(_one(Filter("area", value, comparator=">")), "How many permits are larger than that?")

    assert fixed.parts[0].filters[0] == Filter("area", plain, comparator=">")
    assert mark in marks


@pytest.mark.parametrize("value", ["1/2/2008", "2.862", "Centar", "12", "12,34,567", "2008", "2008-02-13"])
def test_guard_a_value_that_may_be_read_two_ways_or_is_plain_stays(value: str) -> None:
    # Guard test: an ambiguous date or number, a name and a plain number are left as written.
    reading = _one(Filter("area", value))

    assert _fix(reading, "How many permits are there?") == (reading, ())


# A day the model wrote as a value, not as a period, stays a value, in ISO when it can be read surely, and gets no note
# on a period of the question (review 6 of D1); one that cannot be read surely ("1/7/2007") is left without a mark.

@pytest.mark.parametrize(("question", "value", "comparator", "written", "marks"), [
    ("How many trees were planted in 2009?", "2008-01-01", "=", "2008-01-01", ()),
    ("How many trees were planted in July 2007?", "August 1, 2007", "=", "2007-08-01", ("date_iso",)),
    ("How many trees were planted after March 2010?", "2010-03-01", "<", "2010-03-01", ()),
    ("How many trees were planted in July 2007?", "1/7/2007", "=", "1/7/2007", ()),
    ("How many trees were planted after March 2010?", "1/3/2010", ">", "1/3/2010", ()),
    ("How many trees were planted in 2015 and 2017?", "2017-01-01", "=", "2017-01-01", ()),
    ("How many trees were planted in 2015 and 2017?", "2017-01-01", ">=", "2017-01-01", ()),
])
def test_a_day_written_as_a_value_stays_a_value_without_a_note(question: str, value: str, comparator: str,
                                                               written: str, marks: tuple[str, ...]) -> None:
    fixed, found = _fix(_one(Filter("planted", value, comparator=comparator)), question)

    assert (fixed.parts[0], found) == (Part("COUNT", "permits", "permit", filters=(
        Filter("planted", written, comparator=comparator),)), marks)


@pytest.mark.parametrize(("question", "value", "comparator", "marks"), [
    ("How many trees were planted in 2009?", "2009-01-01", "=", ()),
    ("How many trees were planted in July 2007?", "July 1, 2007", "=", ("date_iso",)),
    ("How many trees were planted after March 2010?", "2010-03-01", ">=", ()),
    ("How many trees were planted at the end of 2009?", "2009-12-31", "=", ()),
    ("How many trees were planted on 1 July 2007?", "2007-07-01", "=", ()),
    ("How many trees were planted after March 2010?", "2010-03-31", ">", ()),
    ("How many trees were planted in Centar?", "1/7/2007", "=", ()),
])
def test_guard_a_day_written_as_a_value_the_question_holds_gets_no_note(question: str, value: str, comparator: str,
                                                                        marks: tuple[str, ...]) -> None:
    # Guard test: it passed from the start.
    fixed, found = _fix(_one(Filter("planted", value, comparator=comparator)), question)

    assert (fixed.parts[0].notes, found) == ((), marks)


# Review 1 of D1 (26.11.2026): an open period is a bound with its comparator, the model's own date, never one month.

@pytest.mark.parametrize(("question", "read", "comparator", "bound"), [
    ("How many trees were planted after 2019?", Period("2000", "2019"), "<", "2019-01-01"),
    ("How many trees were planted after March 2010?", Period("2000", "2010-03-31"), "<=", "2010-03-31"),
])
def test_an_open_reading_becomes_its_own_bound_without_a_note(question: str, read: Period, comparator: str,
                                                              bound: str) -> None:
    fixed, marks = _fix(_one(Filter("issued", period=read, comparator=comparator)), question)

    assert (fixed.parts[0], marks) == (Part("COUNT", "permits", "permit", filters=(
        Filter("issued", bound, comparator=comparator),)), ("period_bound",))


@pytest.mark.parametrize(("question", "read", "comparator", "bound"), [
    ("How many permits were issued since January 2015?", Period("January 2015", "December 2020"), ">=",
     "2015-01-01"),
    ("How many permits were issued until March 2020?", Period("2000-01-01", "2020-03-31"), "<=", "2020-03-31"),
    ("How many permits were issued before 2015?", Period("2000", "2015"), "<", "2015-01-01"),
    ("How many trees were planted until May 2012?", Period("2000", "2012-05-01"), "<", "2012-05-01"),
    ("How many trees were planted before 2015?", Period("2000", "2014-12-31"), "<=", "2014-12-31"),
    ("How many trees after 9999?", Period("9999", "9999"), ">", "9999-12-31"),
])
def test_guard_an_open_period_stays_a_bound_with_its_comparator(question: str, read: Period, comparator: str,
                                                                bound: str) -> None:
    # Guard test: it passed from the start.
    fixed, marks = _fix(_one(Filter("issue date", period=read, comparator=comparator)), question)

    assert (fixed.parts[0].filters[0], fixed.parts[0].notes, marks) == (
        Filter("issue date", bound, comparator=comparator), (), ("period_bound",))


@pytest.mark.parametrize(("read", "comparator", "bound"), [
    (Period("2000", "May 2012"), "<=", "2012-05-31"), (Period("2000", "May 2012"), "<", "2012-05-01"),
])
def test_an_open_period_without_one_in_the_question_takes_the_model_s_own_bound(read: Period, comparator: str,
                                                                               bound: str) -> None:
    fixed, _ = _fix(_one(Filter("issued", period=read, comparator=comparator)), "How many permits?")

    assert fixed.parts[0].filters[0] == Filter("issued", bound, comparator=comparator)


@pytest.mark.parametrize(("question", "written", "comparator"), [
    ("How many permits were issued lately?", "long ago", ">="),
    ("How many trees were planted after March 2010?", "2010-03", ">"),
    ("How many trees were planted after March 2010?", "last spring", ">"),
    ("How many trees were planted after March 2010?", "", ">"),
    ("How many trees were planted after the end of March 2010?", "2010-03", ">"),
])
def test_an_open_bound_that_cannot_be_read_is_kept_and_only_marked(question: str, written: str,
                                                                   comparator: str) -> None:
    reading = _one(Filter("planted", period=Period(written, "today"), comparator=comparator))

    assert _fix(reading, question) == (reading, ("period_unread",))


# Review 10 of D1 (27.11.2026), the owner's decision of 26.11.2026 ("1, whole text or nothing"): a text with an open
# word ("before 2015", "since 1 February 2008") is a bound, never a period. Review 11 (27.11.2026): it is never read
# as a bound either, so it stays exactly as the model wrote it whatever its comparator, marked period_unread.

@pytest.mark.parametrize("comparator", ["=", "between", ">=", ">", "<", "<="])
@pytest.mark.parametrize("value", ["before 2015", "since 2015", "by 2019", "from 2015 onwards",
                                   "after February 2008", "until Q2 2020", "since March 2011"])
def test_an_open_value_is_never_a_period_and_is_only_marked(value: str, comparator: str) -> None:
    # Review 11 of D1: an open text of the model stays exactly as written as a value too, marked period_unread.
    reading = _one(Filter("issued", value, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize("comparator", ["=", ">=", ">", "<", "<=", "between"])
@pytest.mark.parametrize("value", ["since 1 February 2008", "before 30 June 2012", "after 2008-02-01"])
def test_an_open_value_that_names_a_day_is_never_put_in_iso(value: str, comparator: str) -> None:
    reading = _one(Filter("issued", value, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize("comparator", ["=", "between", ">=", ">", "<", "<="])
@pytest.mark.parametrize("value", ["since 13/2/2008", "before 13/2/2008", "from 2/13/2008 onwards"])
def test_an_open_value_with_a_date_in_numbers_is_kept_and_only_marked(value: str, comparator: str) -> None:
    # Review 12 of D1 (27.11.2026): a date in numbers after an open word makes an open text too.
    reading = _one(Filter("issued", value, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize("comparator", ["=", "between", ">=", ">", "<", "<="])
def test_guard_an_open_word_before_a_date_that_cannot_be_read_surely_stays_without_a_mark(comparator: str) -> None:
    # Guard test: it passed from the start; "1/7/2007" cannot be read surely, so the text is no open text either.
    reading = _one(Filter("issued", "since 1/7/2007", comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ())


@pytest.mark.parametrize(("value", "plain"), [("13 February 2008", "2008-02-13"), ("13/2/2008", "2008-02-13")])
def test_guard_a_day_alone_is_still_put_in_iso(value: str, plain: str) -> None:
    # Guard test: it passed from the start.
    fixed, marks = _fix(_one(Filter("issued", value)), "How many permits were issued then?")

    assert (fixed.parts[0].filters[0], marks) == (Filter("issued", plain), ("date_iso",))


@pytest.mark.parametrize(("read", "comparator"), [
    (Period("after 2015", "before 2019"), "between"), (Period("after 2015", "before 2019"), "="),
    (Period("before 2015", "before 2015"), "="), (Period("since 2015", "2019"), "between"),
    (Period("2015", "until 2019"), "="), (Period("since January 2015", "since January 2015"), "="),
])
def test_an_open_text_in_a_closed_period_is_kept_and_only_marked(read: Period, comparator: str) -> None:
    reading = _one(Filter("issued", period=read, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize(("read", "comparator"), [
    (Period("before 2015", "today"), ">="), (Period("by 2019", "today"), ">"),
    (Period("2000", "since 2015"), "<"), (Period("2000", "after March 2010"), "<="),
    (Period("2000", "from 2015 onwards"), "<"), (Period("until Q2 2020", "today"), ">="),
])
def test_an_open_bound_whose_word_goes_against_its_comparator_is_kept_and_only_marked(read: Period,
                                                                                     comparator: str) -> None:
    reading = _one(Filter("issued", period=read, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize("comparator", ["=", "between", ">=", ">", "<", "<="])
@pytest.mark.parametrize("written", ["until between 2015 and 2019", "before from June to August 2026",
                                     "since 1-15 March 2010"])
def test_an_open_word_before_a_range_is_never_read(written: str, comparator: str) -> None:
    value, period = _one(Filter("issued", written, comparator=comparator)), Period(written, written)
    reading = _one(Filter("issued", period=period, comparator=comparator))

    assert _fix(value, "How many permits were issued then?") == (value, ("period_unread",))
    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


# Review 11 of D1 (27.11.2026): an open word that goes the same way as its comparator still took the wrong end
# ("after 2015" with >= let 2015 in, "before 2015" with <= let 2015 in, "since 2015" and "from 2015 onwards" with >
# left 2015 out), and "until" and "by" may take their end in or not. The owner's decision of 27.11.2026: an open text
# of the model is never read, whatever its comparator; it stays exactly as written and is only marked.

@pytest.mark.parametrize(("read", "comparator"), [
    (Period("after 2015", "today"), ">="), (Period("after 2015", "today"), ">"),
    (Period("since 2015", "today"), ">="), (Period("since 2015", "today"), ">"),
    (Period("from 2015 onwards", "today"), ">="), (Period("from 2015 onwards", "today"), ">"),
    (Period("after March 2010", "today"), ">"), (Period("since 1 February 2008", "today"), ">="),
    (Period("2000", "before 2015"), "<"), (Period("2000", "before 2015"), "<="),
    (Period("2000", "until 2019"), "<"), (Period("2000", "until 2019"), "<="),
    (Period("2000", "by 2019"), "<"), (Period("2000", "by 2019"), "<="),
    (Period("2000", "until Q2 2020"), "<="), (Period("2000", "before 30 June 2012"), "<"),
])
def test_an_open_bound_whose_word_goes_with_its_comparator_is_kept_and_only_marked(read: Period,
                                                                                   comparator: str) -> None:
    reading = _one(Filter("issued", period=read, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize(("read", "comparator"), [
    (Period("2015", "before 2019"), ">="), (Period("2015", "since 2019"), ">"),
    (Period("2015", "from 2019 onwards"), ">="), (Period("2015", "until between 2018 and 2019"), ">"),
    (Period("since 2015", "2019"), "<="), (Period("after 2015", "2019"), "<"),
    (Period("by 2015", "2019"), "<="), (Period("before from June to August 2015", "2019"), "<"),
])
def test_an_open_text_on_the_other_side_of_a_bound_keeps_it_as_written(read: Period, comparator: str) -> None:
    # The model's open text is never dropped either, even on the side the comparator does not take.
    reading = _one(Filter("issued", period=read, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize(("read", "comparator", "bound"), [
    (Period("2015", "2015"), ">=", "2015-01-01"), (Period("2015", "2015"), ">", "2015-12-31"),
    (Period("2015", "2015"), "<", "2015-01-01"), (Period("2015", "2015"), "<=", "2015-12-31"),
    (Period("2000", "Q2 2020"), "<=", "2020-06-30"),
])
def test_guard_a_closed_period_with_an_open_comparator_becomes_its_bound(read: Period, comparator: str,
                                                                         bound: str) -> None:
    # Guard test: it passed from the start; a closed text on the side the comparator takes gives its bound.
    fixed, marks = _fix(_one(Filter("issued", period=read, comparator=comparator)), "How many permits?")

    assert (fixed.parts[0].filters[0], marks) == (Filter("issued", bound, comparator=comparator), ("period_bound",))


# Review 12 of D1 (27.11.2026): a bound took its date from one side of the model's period and dropped the other side
# when it was an open text ("since 13/2/2008"), a date that cannot be read surely ("1/7/2007") or any other text ("the
# first half of 2019", "managed by 2019", "today", "the end of time"). A bound is read now only when every side the
# model wrote is one period read_period reads; an empty side names no bound there. Otherwise the whole filter stays as
# written, only marked.

@pytest.mark.parametrize(("read", "comparator"), [
    (Period("2015", "since 13/2/2008"), ">="), (Period("2015", "since 13/2/2008"), ">"),
    (Period("before 13/2/2008", "2019"), "<="), (Period("before 13/2/2008", "2019"), "<"),
    (Period("since 1/7/2007", "2019"), "<="), (Period("2015", "1/7/2007"), ">="),
    (Period("2015", "the first half of 2019"), ">="), (Period("2015", "managed by 2019"), ">="),
    (Period("the end of 2014", "2019"), "<"), (Period("between 2015 and 2019", "the end of time"), ">"),
])
def test_a_bound_with_a_side_that_is_no_read_period_is_kept_whole_and_only_marked(read: Period,
                                                                                   comparator: str) -> None:
    reading = _one(Filter("issued", period=read, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


# Review 13 of D1 (27.11.2026): a bound whose two sides are read periods but run backwards (from 2019 to 2015) took
# its date from one side and dropped the other ("2019" to "2015" with >= became >= 2019-01-01). Such a period is no
# period, as a closed one is not, so the whole filter stays as written, only marked.

@pytest.mark.parametrize("comparator", [">=", ">", "<", "<="])
@pytest.mark.parametrize("read", [Period("2019", "2015"), Period("2016-01-01", "2015"),
                                  Period("March 2015", "February 2015"), Period("in 2019", "Q1 2015")])
def test_a_bound_whose_read_sides_run_backwards_is_kept_whole_and_only_marked(read: Period, comparator: str) -> None:
    reading = _one(Filter("issued", period=read, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize(("read", "comparator", "bound"), [
    (Period("2015", "2019"), ">=", "2015-01-01"), (Period("2015", "2019"), "<=", "2019-12-31"),
    (Period("2015", "2015"), ">", "2015-12-31"), (Period("2015", "2015"), "<", "2015-01-01"),
    (Period("2015-12-31", "2015"), ">=", "2015-12-31"), (Period("2015", "2015-01-01"), "<=", "2015-01-01"),
])
def test_guard_a_bound_whose_read_sides_do_not_run_backwards_becomes_its_bound(read: Period, comparator: str,
                                                                               bound: str) -> None:
    # Guard test: it passed from the start; a side that ends on the day the other starts runs no way backwards.
    fixed, marks = _fix(_one(Filter("issued", period=read, comparator=comparator)), "How many permits?")

    assert (fixed.parts[0].filters[0], marks) == (Filter("issued", bound, comparator=comparator), ("period_bound",))


# The decision of 27.11.2026: the model often writes the period "2020-01-01" to "today" with >= (from 2020 to this
# day). A side that is as a whole one word of [periods] open_end ("today", "present") names no bound there, as an
# empty side does; it is no read period.

@pytest.mark.parametrize(("read", "comparator", "bound"), [
    (Period("2020-01-01", "today"), ">=", "2020-01-01"), (Period("2012-06-01", "today"), ">=", "2012-06-01"),
    (Period("2015-12-31", "today"), ">", "2015-12-31"), (Period("January 2015", "present"), ">=", "2015-01-01"),
    (Period("April 2010", "today"), ">", "2010-04-30"), (Period("2019-06-01", "today"), ">=", "2019-06-01"),
    (Period("March 2010", "today"), ">=", "2010-03-01"), (Period("March 2010", "today"), ">", "2010-03-31"),
    (Period("February 2008", "today"), ">=", "2008-02-01"), (Period("2015", " Now "), ">=", "2015-01-01"),
    (Period("2015", "The Present"), ">", "2015-12-31"), (Period("2015", "to date"), ">=", "2015-01-01"),
    (Period("2015", "ONGOING"), ">=", "2015-01-01"), (Period("today", "May 2012"), "<", "2012-05-01"),
])
def test_a_bound_whose_other_side_is_an_open_end_word_becomes_its_bound(read: Period, comparator: str,
                                                                        bound: str) -> None:
    fixed, marks = _fix(_one(Filter("issued", period=read, comparator=comparator)), "How many permits?")

    assert (fixed.parts[0].filters[0], marks) == (Filter("issued", bound, comparator=comparator), ("period_bound",))


@pytest.mark.parametrize(("read", "comparator"), [
    (Period("", "now"), ">="), (Period("", "now"), "<="), (Period("now", "today"), ">="),
    (Period("2015", "today"), "<="), (Period("2015", "today"), "<"),
    (Period("2020-01-01", "the end of time"), ">="), (Period("2020-01-01", "the first half of 2019"), ">="),
    (Period("2020-01-01", "since 13/2/2008"), ">="), (Period("2020-01-01", "until today"), ">="),
    (Period("2020-01-01", "today 2020"), ">="), (Period("2020-01-01", "up to the present"), ">="),
])
def test_guard_a_bound_with_no_read_side_or_with_more_than_an_open_end_word_is_kept_and_only_marked(
        read: Period, comparator: str) -> None:
    # Guard test: it passed from the start. An open_end word on the side the comparator takes names no bound, and a
    # side with any other word around it is no such word.
    reading = _one(Filter("issued", period=read, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ("period_unread",))


@pytest.mark.parametrize("comparator", ["=", "between", ">=", ">", "<", "<="])
@pytest.mark.parametrize("value", ["today", "present", "to date"])
def test_guard_an_open_end_word_as_a_value_stays_as_written(value: str, comparator: str) -> None:
    # Guard test: it passed from the start; open_end is read only on a side of a period.
    reading = _one(Filter("issued", value, comparator=comparator))

    assert _fix(reading, "How many permits were issued then?") == (reading, ())


@pytest.mark.parametrize(("read", "comparator", "bound"), [
    (Period("in 2015", "in 2019"), ">=", "2015-01-01"), (Period("in 2015", "in 2019"), "<=", "2019-12-31"),
    (Period("2015", ""), ">=", "2015-01-01"), (Period("", "2019"), "<=", "2019-12-31"),
    (Period("", "May 2012"), "<", "2012-05-01"), (Period("2015", ""), ">", "2015-12-31"),
])
def test_guard_a_bound_whose_every_side_is_read_or_empty_becomes_its_bound(read: Period, comparator: str,
                                                                           bound: str) -> None:
    # Guard test: it passed from the start.
    fixed, marks = _fix(_one(Filter("issued", period=read, comparator=comparator)), "How many permits?")

    assert (fixed.parts[0].filters[0], marks) == (Filter("issued", bound, comparator=comparator), ("period_bound",))


def test_guard_a_closed_period_of_two_read_sides_is_put_in_iso() -> None:
    # Guard test: it passed from the start.
    fixed, marks = _fix(_one(Filter("issued", period=Period("in 2015", "in 2019"))), "How many permits?")

    assert (fixed.parts[0].filters[0], marks) == (Filter("issued", period=Period("2015-01-01", "2019-12-31")),
                                                  ("period_iso",))


@pytest.mark.parametrize("question", ["What was the budget in fiscal year 2019/20?",
                                      "What was the budget in fiscal year 2019?", "What was the budget in 2019?"])
def test_a_fiscal_year_keeps_the_model_s_reading(question: str) -> None:
    reading = _one(Filter("fiscal year", period=Period("2019-07-01", "2020-06-30")))

    assert _fix(reading, question) == (reading, ())


# The owner's decision of 26.11.2026 ("Yes, only mark"): "how many" and [ops_any] stay as they are next to a period.

def test_guard_how_many_and_ops_any_are_kept_next_to_a_period_of_the_question() -> None:
    # Guard test: it passed from the start; "how many" marks no op, and another op phrase still does.
    period = Filter("planted", period=Period("2021-01-01", "2021-12-31"))
    total, area = _one(period, op="AVG"), _one(period, op="SUM")

    fixed, marks = _fix(total, "How many trees were planted in total in 2021?")

    assert (fixed.parts[0].notes, marks) == (("the question says: total",), ("op_mismatch",))
    assert _fix(area, "How many square metres of parks were planted in 2021?") == (area, ())
    assert LEXICON.op_any == {"how many": ("COUNT", "SUM", "CHANGE", "SHARE")}


# The owner's decision of 26.11.2026 ("Yes, only mark"): the program never changes the model's op; it marks the
# mismatch and tells the model what the question says.

def test_an_op_the_question_contradicts_is_kept_marked_and_noted() -> None:
    reading = _one(op="SUM")

    fixed, marks = _fix(reading, "What is the average area of the permits?")

    assert fixed.parts[0] == replace(reading.parts[0], notes=("the question says: average",))
    assert marks == ("op_mismatch",)


def test_an_op_the_question_contradicts_with_two_ops_is_noted_with_both() -> None:
    fixed, marks = _fix(_one(op="COUNT"), "What is the average of the total area of the permits?")

    assert (fixed.parts[0].op, fixed.parts[0].notes) == ("COUNT", ("the question says: average, total",))
    assert marks == ("op_mismatch",)


# Review 5 of D1 (26.11.2026): "how many" asks for a count, a sum, a change or a share, so it never marks an op and a
# part with one of those ops is never marked where it stands; it stays in [ops] for the prompt.

@pytest.mark.parametrize(("question", "parts"), [
    ("How many square metres of green area are in Centar?", (Part("SUM", "area", "green area"),)),
    ("How many hectares of parks does Karpos have?", (Part("SUM", "area", "park"),)),
    ("How many more permits were issued in 2020 than in 2019?",
     (Part("COUNT", "permits", "permits"), Part("COUNT", "permits", "permits"),
      Part("CHANGE", "permits", "difference", old="2", new="1", depends_on=(1, 2)))),
    ("How many fewer trees were planted in Butel than in Centar?", (Part("CHANGE", "trees", "tree"),)),
    ("How many days passed between the first and the last permit?", (Part("CHANGE", "days", "permits"),)),
    ("How many times larger is the park area of Centar than that of Butel?", (Part("SHARE", "area", "park"),)),
    ("How many percent of the permits were issued in Centar?", (Part("SHARE", "permits", "permit"),)),
])
def test_how_many_never_sets_an_op_against_the_reading(question: str, parts: tuple[Part, ...]) -> None:
    reading = Understanding(parts, "count")

    assert _fix(reading, question) == (reading, ())


def test_a_part_with_an_op_how_many_may_name_is_never_marked_next_to_another_op_phrase() -> None:
    reading = _one(op="SUM")

    assert _fix(reading, "How many square metres does the average park have?") == (reading, ())


def test_how_many_is_left_out_of_the_note_of_another_op() -> None:
    fixed, marks = _fix(_one(op="AVG"), "How many trees were planted in total?")

    assert (fixed.parts[0].notes, marks) == (("the question says: total",), ("op_mismatch",))


def test_guard_an_op_without_phrases_or_one_the_question_names_stays() -> None:
    # Guard test: VALUE has no phrase, and COUNT is named ("number of" next to "total").
    value = _one(op="VALUE")
    count = _one(op="COUNT")

    assert _fix(value, "What is the average area of the permits?") == (value, ())
    assert _fix(count, "What is the total number of permits?") == (count, ())
    assert _fix(count, "Which permit came first?") == (count, ())


# Review 4 of D1 (26.11.2026): an op phrase counts only where it names one single op: never right after a word such as
# "by" ("by how many ... exceed" is a difference), nor with a word of a ratio after it in its clause ("average
# speed", "trees per park").

@pytest.mark.parametrize(("question", "op"), [
    ("By how many square metres did the parks of Aerodrom exceed those of Butel?", "CHANGE"),
    ("By how many trees did the planting in 2021 exceed the felling?", "SUM"),
    ("What was the average speed of the street sweepers in Centar?", "SUM"),
    ("What is the average planting rate of the city nurseries?", "SUM"),
    ("What is the average tree density of the parks in Karpos?", "SUM"),
    ("What is the average number of benches per park?", "SUM"),
    ("How many benches per park are there in Centar?", "AVG"),
])
def test_an_op_phrase_that_names_no_single_op_is_never_set_against_the_reading(question: str, op: str) -> None:
    reading = _one(op=op)

    assert _fix(reading, question) == (reading, ())


def test_guard_a_ratio_word_in_another_clause_leaves_the_op_phrase_counted() -> None:
    # Guard test: it passed from the start; "density" belongs to the next clause.
    reading = _one(op="SUM")

    fixed, marks = _fix(reading, "What is the average area of the parks, and what is their density?")

    assert (fixed.parts[0].notes, marks) == (("the question says: average",), ("op_mismatch",))


def test_a_share_gets_its_parts_as_dependencies() -> None:
    reading = Understanding((
        Part("COUNT", "permits", "permits in Centar", filters=(Filter("district", "Centar"),)),
        Part("COUNT", "permits", "all permits"),
        Part("SHARE", "permits", "permit", part="Permits in Centar", whole="(2)"),
    ), "percentage", 2)

    fixed, marks = _fix(reading, "What share of all permits is in Centar, and how many are there in each?")

    assert fixed.parts[2].depends_on == (1, 2)
    assert fixed.parts[:2] == reading.parts[:2]
    assert marks == ("depends_added",)


def test_a_change_and_a_comparison_get_theirs_and_a_part_named_by_number_keeps_its_op() -> None:
    reading = Understanding((
        Part("SUM", "area", "parks 2015"), Part("SUM", "area", "parks 2019"),
        Part("CHANGE", "area", "parks", old="part 1", new="#2"),
        Part("COMPARE", "area", "parks", compare=Compare("3", ">", "100"), depends_on=(3,)),
    ), "yes_no")

    fixed, marks = _fix(reading, "Did the total area of parks change by more than 100 between 2015 and 2019?")

    assert [part.depends_on for part in fixed.parts] == [(), (), (1, 2), (3,)]
    assert [part.op for part in fixed.parts] == ["SUM", "SUM", "CHANGE", "COMPARE"]
    assert marks == ("depends_added",)


def test_guard_a_reference_to_no_other_part_adds_nothing() -> None:
    # Guard test: a share of a text that names no part, or that names itself, keeps its dependencies.
    reading = Understanding((Part("COUNT", "permits", "permit"),
                             Part("SHARE", "permits", "permit", part="Centar", whole="2")), "percentage")

    assert _fix(reading, "How many permits are there, and what share of them is in Centar?") == (reading, ())


def test_an_op_of_a_reading_with_several_final_parts_is_only_marked() -> None:
    reading = Understanding((Part("COUNT", "permits", "permit"),
                             Part("SHARE", "permits", "permit", part="Centar")), "percentage")

    fixed, marks = _fix(reading, "What share of the permits is in Centar?")

    assert [part.op for part in fixed.parts] == ["COUNT", "SHARE"]
    assert fixed.parts[0].notes == ("the question says: share",)
    assert marks == ("op_mismatch",)


# The owner's decision of 26.11.2026 ("Yes, only mark"): include or exclude stays as the model read it.

def test_an_included_value_after_an_exclude_phrase_is_kept_marked_and_noted() -> None:
    reading = _one(Filter("condition", "damaged"), Filter("district", "Centar"))

    fixed, marks = _fix(reading, "How many trees in Centar are there, excluding damaged trees?")

    assert fixed.parts[0].filters == reading.parts[0].filters
    assert fixed.parts[0].notes == ("the question says: excluding damaged",)
    assert marks == ("polarity_mismatch",)


def test_an_included_value_after_non_is_kept_and_noted() -> None:
    reading = _one(Filter("use", "residential buildings"))

    fixed, marks = _fix(reading, "How many NON-Residential  buildings got a permit?")

    assert fixed.parts[0].filters[0].polarity == INCLUDE
    assert fixed.parts[0].notes == ("the question says: NON-Residential  buildings",)
    assert marks == ("polarity_mismatch",)


def test_a_value_the_reading_has_both_ways_is_not_marked() -> None:
    reading = Understanding((Part("COUNT", "permits", "permits", filters=(Filter("use", "residential"),)),
                             Part("COUNT", "permits", "permits",
                                  filters=(Filter("use", "residential", polarity=EXCLUDE),))), "list")

    assert _fix(reading, "How many residential and how many non-residential permits were issued?") == (reading, ())


def test_guard_a_value_that_holds_its_exclude_phrase_stays_included() -> None:
    # Guard test: the model wrote "non-residential" itself; binding finds it in the data.
    reading = _one(Filter("use", "non-residential"))

    fixed, marks = _fix(reading, "How many non-residential buildings got a permit?")

    assert fixed.parts[0].filters[0].polarity == INCLUDE
    assert marks == ()


@pytest.mark.parametrize("value", ["100,200,300", "070.123.456", "1,234,567 and 2,345,678", "codes 1,234,567"])
def test_a_value_that_is_not_one_number_keeps_its_separators(value: str) -> None:
    # Review 1 of D1 (26.11.2026): a list, a code with a leading zero or text around a number stays as written.
    reading = _one(Filter("code", value))

    assert _fix(reading, "How many permits have these codes?") == (reading, ())
