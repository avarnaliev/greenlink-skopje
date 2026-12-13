"""The menu of the articles family on invented papers: the three kinds, their first facts and keys, the sure kinds."""

from dataclasses import replace

import pytest
from inventedpaper import make_paper, menu_of, open_invented, row, table

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.articles import cells as cells_module
from genai_skopje.articles import quantities as quantities_module
from genai_skopje.articles.cells import Ask, named_rows, named_tables, printed
from genai_skopje.articles.menu import KINDS, NOTES, ArticleMenu
from genai_skopje.articles.paper import Cell
from genai_skopje.articles.words import Words, bare, has_phrase, is_year, printed_numbers
from genai_skopje.families.by_part import part_facts
from genai_skopje.gtfs.facts import RowRef

D = "–"  # the dash of a printed range


@pytest.fixture(scope="module")
def menu(tmp_path_factory):
    return menu_of(open_invented(tmp_path_factory.mktemp("paper")))


def facts(menu, kind, part, limit=10):
    return menu.facts_for(kind, part, None, limit)


def first(menu, kind, part):
    found = facts(menu, kind, part)
    assert found, f"no {kind} fact"
    return found[0]


WORDS = Words.of(load_answering_settings())


# ------------------------------------------------------------------------------------------------ the menu itself

def test_the_menu_has_three_kinds_and_no_reranking(menu):
    assert [kind.id for kind in menu.kinds()] == ["cells", "figures", "passage"] == [kind.id for kind in KINDS]
    assert menu.rerank_by_words is False
    assert menu.notes == NOTES and "physical pages" in NOTES and "computed by the program" in NOTES
    assert facts(menu, "unknown", "any part") == []


def test_sure_kinds_in_the_order_of_the_sheet(menu):
    # a row is named in two tables and no column is: no sure cells, and nothing else is sure either
    assert menu.sure_kinds("What is reported for Upper Ardle?") == []
    # a row and a whole label of a column of one table
    assert menu.sure_kinds("What is the roach value of Upper Ardle?") == ["cells"]
    # a row and a header word no other column has
    assert menu.sure_kinds("What is the pass time of Upper Ardle?") == ["cells"]
    # a derived value is no column: a limit and a row without a column of the table are not sure
    assert menu.sure_kinds("Is Upper Ardle above 25 percent?") == []
    # the part names minutes, the table of Upper Ardle that has a column named carries a percent only
    assert menu.sure_kinds("How many minutes for Upper Ardle in grayling?") == []
    # a count and its whole, with the sentence that prints both
    assert menu.sure_kinds("How many of 27 out of 300 weirs?") == ["figures", "passage"]
    assert menu.sure_kinds("How many of 36 out of 240?") == ["figures"]
    assert menu.sure_kinds("Who wrote the paper?") == []
    # A year and a label are no number asked about.
    assert menu.sure_kinds("What happened in 2031 according to Table 2?") == []


def test_the_facts_of_a_kind_are_made_once_and_cut_to_the_limit(menu):
    part = "List the roach values of Upper Ardle and Mill Reach."
    assert facts(menu, "cells", part, 1) == facts(menu, "cells", part)[:1]
    assert len(facts(menu, "cells", part)) == 2
    assert facts(menu, "cells", part) is not facts(menu, "cells", part)  # a copy of the cut, from one computation
    # the sure kinds are made once too, and given as a copy
    assert menu.sure_kinds(part) == ["cells"] and menu.sure_kinds(part) is not menu.sure_kinds(part)


def test_the_first_fact_of_the_sheet_is_the_first_fact_of_the_first_sure_kind(menu):
    part = "List the roach values of Upper Ardle and Mill Reach."
    sheet = part_facts(menu, part, menu.sure_kinds(part), None, load_answering_settings())
    assert sheet[0] == facts(menu, "cells", part)[0]
    part = "Is 21 consistent with 6.0% and 15.0%?"
    sheet = part_facts(menu, part, menu.sure_kinds(part), None, load_answering_settings())
    assert sheet[0] == facts(menu, "figures", part)[0]
    assert menu.sure_kinds(part) == ["figures", "passage"]


def test_the_one_sheet_path_takes_the_sure_kinds_of_every_part(tmp_path):
    paper = open_invented(tmp_path)
    question = "What are the autumn landings of Staithe? Is 21 consistent with 6.0% and 15.0%?"
    built = ArticleMenu(paper, question, replace(load_answering_settings(), articles_min_words=1, articles_passage_join=0),
                        paper.source)
    sheet = built.facts(None)
    assert sheet[0].sentence.startswith("Table 3 (column Autumn landings, p. 4): Staithe 7.5.")
    assert any(fact.sentence.startswith("21 fits both") for fact in sheet)
    # a question without text has no part and no fact
    assert ArticleMenu(paper, "", load_answering_settings(), paper.source).facts(None) == []


def test_locate_gives_the_source_and_the_page_only_for_its_own_refs(menu):
    source = menu.source
    assert menu.locate(RowRef(source.source_id, None, "page 3")) == (source, "page 3")
    assert menu.locate(RowRef("SRC_other", None, "page 3")) is None
    assert menu.locate(RowRef(source.source_id, None, "")) is None
    assert menu.locate(RowRef(source.source_id, None, "no such place")) is None
    assert menu.locate(RowRef(source.source_id, None, "page 0")) is None


# ------------------------------------------------------------------------------------------------ cells

def test_cells_take_the_column_whose_whole_label_the_part_writes(menu):
    fact = first(menu, "cells", "List the roach values of Upper Ardle and Mill Reach.")
    assert fact.sentence == (
        f"Table 1 (column Roach, p. 2): Upper Ardle 23.4 [19.6{D}27.3]; Mill Reach 33.0 [29.1{D}37.2].")
    assert fact.keys == ("23.4", "33.0")
    # Table 2 names Upper Ardle too but has no column the part names: it is left out
    assert [(ref.file, ref.field) for ref in fact.refs] == [("SRC_x", "page 2")]


def test_cells_take_the_column_whose_header_has_a_word_no_other_column_has(menu):
    found = facts(menu, "cells", "What is the figure for Cobble Hythe in autumn?")
    assert found[0].sentence == "Table 3 (column Autumn landings, p. 4): Cobble Hythe 6.5."
    assert found[0].keys == ("6.5",)
    # a word two columns of the table share (landings) names none of them
    assert facts(menu, "cells", "What are the landings of Cobble Hythe?") == []


def test_cells_then_the_table_with_all_columns(menu):
    found = facts(menu, "cells", "List the roach values of Upper Ardle and Mill Reach.")
    assert [fact.sentence for fact in found[1:]] == [
        f"Table 1 (p. 2): Upper Ardle: Roach 23.4 [19.6{D}27.3]; Grayling 41.0. "
        f"Mill Reach: Roach 33.0 [29.1{D}37.2]; Grayling 22.5."]
    assert [fact.keys for fact in found[1:]] == [("23.4", "41.0", "33.0", "22.5")]
    assert [[ref.field for ref in fact.refs] for fact in found[1:]] == [["page 2"]]


def test_cells_with_no_named_row_have_no_fact(menu):
    assert facts(menu, "cells", "What did the survey find about the pike?") == []
    # a row label inside a longer word is not named
    assert facts(menu, "cells", "What about Staithes and Ashbys in autumn?") == []


def test_cells_with_a_row_but_no_named_column_have_no_fact(menu):
    # Upper Ardle is a row of two tables, and no column is named
    assert facts(menu, "cells", "What is reported for Upper Ardle?") == []
    assert facts(menu, "cells", "What is reported for Ashby?") == []


def test_cells_complement_of_a_share_with_the_ranges_swapped(menu):
    fact = first(menu, "cells", "Which part of Mill Reach and Lowest Moor is outside the roach share?")
    assert fact.sentence == (
        f"Table 1 (column Roach, p. 2): Mill Reach 33.0 [29.1{D}37.2]; Lowest Moor 16.4 [12.3{D}20.8]; "
        f"100 minus: Mill Reach 67.0 [62.8{D}70.9]; Lowest Moor 83.6 [79.2{D}87.7].")
    assert fact.keys == ("67.0", "83.6")


def test_cells_order_of_the_values_and_of_the_complement(menu):
    part = "Which of Mill Reach and Lowest Moor has the highest roach share?"
    assert first(menu, "cells", part).sentence == (
        f"Table 1 (column Roach, p. 2): Mill Reach 33.0 [29.1{D}37.2]; Lowest Moor 16.4 [12.3{D}20.8]; "
        "order from highest: Mill Reach 33.0, Lowest Moor 16.4.")
    assert first(menu, "cells", part).keys == ("Mill Reach", "Lowest Moor")
    low = first(menu, "cells", "Which of Mill Reach and Lowest Moor has the lowest roach share?")
    assert low.sentence.endswith("order from lowest: Lowest Moor 16.4, Mill Reach 33.0.")
    both = first(menu, "cells", "Which of Mill Reach and Lowest Moor has the highest share outside roach?")
    assert both.sentence.endswith(f"100 minus: Mill Reach 67.0 [62.8{D}70.9]; Lowest Moor 83.6 [79.2{D}87.7]; "
                                  "order from highest: Lowest Moor 83.6, Mill Reach 67.0.")
    assert both.keys == ("67.0", "83.6")


def test_cells_threshold_with_the_value_and_both_bounds(menu):
    fact = first(menu, "cells", "Does Mill Reach reach at least 31 roach?")
    assert fact.sentence == (f"Table 1 (column Roach, p. 2): Mill Reach 33.0 [29.1{D}37.2]; against at least 31: "
                             "Mill Reach: value 33.0 meets, low 29.1 does not meet, high 37.2 meets.")
    assert fact.keys == ("29.1", "37.2")


@pytest.mark.parametrize("limit, verdicts", [
    ("at least 33.0", "value 33.0 meets, low 29.1 does not meet, high 37.2 meets"),
    ("at most 33.0", "value 33.0 meets, low 29.1 meets, high 37.2 does not meet"),
    ("less than 33.0", "value 33.0 does not meet, low 29.1 meets, high 37.2 does not meet"),
    ("more than 33.0", "value 33.0 does not meet, low 29.1 does not meet, high 37.2 meets"),
    ("above 37.2", "value 33.0 does not meet, low 29.1 does not meet, high 37.2 does not meet"),
])
def test_cells_threshold_at_the_boundary(menu, limit, verdicts):
    fact = first(menu, "cells", f"Is the roach share of Mill Reach {limit}?")
    assert fact.sentence.endswith(f"against {limit}: Mill Reach: {verdicts}.")


def test_cells_threshold_on_the_complement_when_it_is_asked(menu):
    fact = first(menu, "cells", "Is the share of Mill Reach outside roach less than 70?")
    assert fact.sentence.endswith(
        f"100 minus: Mill Reach 67.0 [62.8{D}70.9]; against less than 70: "
        "Mill Reach: value 67.0 meets, low 62.8 meets, high 70.9 does not meet.")
    assert fact.keys == ("67.0", "62.8", "70.9")


def test_cells_threshold_on_values_without_a_range_has_the_value_only(menu):
    fact = first(menu, "cells", "Is the autumn figure of Staithe at least 7?")
    assert fact.sentence == ("Table 3 (column Autumn landings, p. 4): Staithe 7.5; against at least 7: "
                             "Staithe: value 7.5 meets.")
    assert fact.keys == ("7.5",)


def test_cells_threshold_of_a_label_number_is_no_threshold(menu):
    fact = first(menu, "cells", "Is Mill Reach under round 7 of roach?")
    assert "against" not in fact.sentence


def test_cells_threshold_with_a_unit_the_column_does_not_carry_is_left_out(menu):
    # the part names minutes and the share table carries a percent only: it is not the table of the part
    assert facts(menu, "cells", "Is the roach share of Mill Reach within 12 minutes?") == []
    # the table carries minutes and metres; a limit in metres is no limit of the column of minutes
    both = first(menu, "cells", "Is the pass time of Hawk Weir at most 15 minutes and above 5 m?")
    assert both.sentence.count("against") == 1 and "against at most 15 minutes" in both.sentence
    # a limit in the unit of the column is compared with the values
    time = first(menu, "cells", "Is the pass time of Hawk Weir at most 15 minutes?")
    assert time.sentence.endswith("against at most 15 minutes: Hawk Weir: value 12.6 meets, low 11.2 meets, high 14.1 meets.")
    percent = first(menu, "cells", "Is the roach share of Mill Reach at most 40 percent?")
    assert percent.sentence.endswith("against at most 40 percent: Mill Reach: value 33.0 meets, low 29.1 meets, "
                                     "high 37.2 meets.")


def test_cells_without_a_range_and_with_text_cells():
    paper = make_paper(tables=[table(1, 5, ["Rate (%)", "Note"], [row("Hightown", "7.25%", "n/a"), row("Quay Wharf", "12", "x")])])
    found = facts(menu_of(paper), "cells", "What is the rate at Hightown and at Quay Wharf, outside?")
    assert found[0].sentence == ("Table 1 (column Rate (%), p. 5): Hightown 7.25%; Quay Wharf 12; "
                                 "100 minus: Hightown 92.75%; Quay Wharf 88.")
    assert facts(menu_of(paper), "cells", "What is the note for Hightown?")[0].sentence == (
        "Table 1 (column Note, p. 5): Hightown n/a.")
    # a column of words has no key
    assert facts(menu_of(paper), "cells", "What is the note for Hightown?")[0].keys == ()
    assert printed("A", Cell("27.5%[19.6-30.9]", 27.5, 19.6, 30.9)).text == f"27.5% [19.6{D}30.9]"
    assert printed("A", Cell("-22.5 [-25.3, -19.6]", -22.5, -25.3, -19.6)).text == f"-22.5 [-25.3{D}-19.6]"
    assert printed("A", Cell("8.0 (6.5, 8.8)", 8.0, 6.5, 8.8)).text == f"8.0 [6.5{D}8.8]"
    assert printed("A", Cell("12 (4.5)", 12.0, None, None)).text == "12"
    assert printed("A", Cell("1,234", 1234.0, None, None)).text == "1,234"
    assert printed("A", Cell("−2.5", -2.5, None, None)).text == "-2.5"
    assert printed("A", Cell("n/a", None, None, None)).value is None


def test_cells_complement_needs_values_of_a_share():
    paper = make_paper(tables=[table(2, 3, ["Count"], [row("Hightown", "120"), row("Quay Wharf", "36")])])
    found = facts(menu_of(paper), "cells", "What is the count at Hightown and Quay Wharf outside?")
    assert found[0].sentence == "Table 2 (column Count, p. 3): Hightown 120; Quay Wharf 36."
    # a range that leaves 0..100 is no share either
    paper = make_paper(tables=[table(2, 3, ["Count"], [row("Hightown", "97[88-106]"), row("Quay Wharf", "36")])])
    assert "100 minus" not in facts(menu_of(paper), "cells", "Count at Hightown and Quay Wharf outside?")[0].sentence
    # and a text cell among the values is no share
    paper = make_paper(tables=[table(2, 3, ["Count"], [row("Hightown", "n/a"), row("Quay Wharf", "36")])])
    assert "100 minus" not in facts(menu_of(paper), "cells", "Count at Hightown and Quay Wharf outside?")[0].sentence


def test_cells_label_that_is_only_general_words_or_short_is_no_row_name():
    rows = [row("Total", "10"), row("All", "11"), row("Ab", "12"), row("Hightown", "13"), row("All sites", "14")]
    paper = make_paper(tables=[table(1, 2, ["Value"], rows)])
    assert [r.label for r in named_rows(paper.tables[0], "The total of all at Ab and Hightown", WORDS)] == ["Hightown"]
    # a label with a word of its own beside a general one is a name
    assert [r.label for r in named_rows(paper.tables[0], "The total of all sites", WORDS)] == ["All sites"]
    assert named_rows(paper.tables[0], "Which total?", WORDS) == ()


def test_cells_two_tables_that_both_match_give_no_fact():
    first_table = table(1, 2, ["Value"], [row("Hightown", "1"), row("Quay Wharf", "2")])
    second_table = table(2, 3, ["Value"], [row("Hightown", "3"), row("Quay Wharf", "4"), row("Oak Hall", "5")])
    third_table = table(3, 4, ["Other"], [row("Hightown", "6")])
    part = "the value at hightown, quay wharf and oak hall?"
    assert facts(menu_of(make_paper(tables=[first_table, second_table, third_table])), "cells", part) == []
    # with one of the two left, the one table gives its fact, and only that table
    found = facts(menu_of(make_paper(tables=[first_table, third_table])), "cells", part)
    assert [fact.sentence[:7] for fact in found] == ["Table 1", "Table 1"]
    assert found[0].sentence == "Table 1 (column Value, p. 2): Hightown 1; Quay Wharf 2."
    # a column only one of them has leaves one
    only = facts(menu_of(make_paper(tables=[first_table, second_table, third_table])), "cells", "The other at Hightown?")
    assert [fact.sentence for fact in only][0] == "Table 3 (column Other, p. 4): Hightown 6."
    assert [item.table.number for item in named_tables(make_paper(tables=[third_table, first_table]),
                                                       "Hightown", WORDS)] == [3, 1]


def test_cells_sentence_is_bounded_and_keeps_the_first_rows():
    rows = [row(f"Hightown{chr(97 + i)}", f"{i + 1}.5") for i in range(6)]
    paper = make_paper(tables=[table(1, 2, ["Value"], rows)])
    part = "Values at " + ", ".join(r.label for r in rows) + "?"
    full = facts(menu_of(paper), "cells", part)[0]
    assert full.sentence.count(";") == 5 and len(full.keys) == 4
    small = facts(menu_of(paper, articles_cells_chars=90), "cells", part)
    assert small[0].sentence == ("Table 1 (column Value, p. 2): Hightowna 1.5; Hightownb 2.5; Hightownc 3.5; "
                                 "Hightownd 4.5.")
    assert small[0].keys == ("1.5", "2.5", "3.5", "4.5")
    assert all(len(fact.sentence) <= 90 for fact in small)
    # a table fact is cut to its first rows too
    assert small[1].sentence == ("Table 1 (p. 2): Hightowna: Value 1.5. Hightownb: Value 2.5. "
                                 "Hightownc: Value 3.5.")
    # nothing fits even with one row: no fact
    assert facts(menu_of(paper, articles_cells_chars=30), "cells", part) == []


def test_cells_a_table_without_a_number_and_a_row_with_fewer_cells_than_the_column():
    paper = make_paper(tables=[table(None, 7, ["Value", ""], [row("Hightown", "1.5", "2.5")])])
    found = facts(menu_of(paper), "cells", "What is the value at Hightown?")
    assert found[0].sentence == "The table on page 7 (column Value, p. 7): Hightown 1.5."
    # a column without a label has a place name in the table fact only; it cannot be named
    assert found[1].sentence == "The table on page 7 (p. 7): Hightown: Value 1.5; column 2 2.5."
    # a row with fewer cells than the column asked is left out of that column: no value, no fact
    paper = make_paper(tables=[table(1, 7, ["Value", "Other"], [row("Hightown", "1.5")])])
    assert facts(menu_of(paper), "cells", "Other at Hightown?") == []


def test_cells_a_column_named_only_by_a_sentence_of_the_paper_gives_no_fact():
    sentences = [("The Gamma column holds the yearly harvest of every plot.", 2),
                 ("The Delta column holds the number of visitors.", 2)]
    paper = make_paper(sentences, [table(1, 3, ["Gamma", "Delta"], [row("Hightown", "1.5", "2.5")])])
    menu = menu_of(paper)
    # the sentence links "harvest" to Gamma, but the part names no column of the table
    assert facts(menu, "cells", "What was the harvest at Hightown?") == []
    assert menu.sure_kinds("What was the harvest at Hightown?") == []
    # the column named by its label is found, with no help from a sentence
    assert facts(menu, "cells", "What was the gamma at Hightown?")[0].sentence == (
        "Table 1 (column Gamma, p. 3): Hightown 1.5.")


def test_cells_a_header_word_two_columns_share_or_a_repeated_label_names_no_column():
    paper = make_paper(tables=[table(1, 3, ["Silt share", "Sand share"], [row("Hightown", "1.5", "2.5")])])
    menu = menu_of(paper)
    assert facts(menu, "cells", "What is the share at Hightown?") == []
    assert facts(menu, "cells", "What is the share by silt at Hightown?")[0].sentence == (
        "Table 1 (column Silt share, p. 3): Hightown 1.5.")
    twice = make_paper(tables=[table(1, 3, ["Value", "Value"], [row("Hightown", "1.5", "2.5")])])
    assert facts(menu_of(twice), "cells", "What is the value at Hightown?") == []
    # a label that holds another is the one named: both labels are written, the longer wins
    nested = make_paper(tables=[table(1, 3, ["Catch", "Catch weight"], [row("Hightown", "1.5", "2.5")])])
    assert facts(menu_of(nested), "cells", "What is the catch weight at Hightown?")[0].sentence == (
        "Table 1 (column Catch weight, p. 3): Hightown 2.5.")


def test_cells_the_order_is_over_the_rows_the_part_names_only():
    rows = [row("Hand-line", "9.4"), row("Hand", "6.2"), row("Spear", "5.9"), row("Spear fishing", "7.6")]
    paper = make_paper(tables=[table(1, 2, ["Catch weight"], rows)])
    menu = menu_of(paper)
    # "hand" inside the hyphenated "hand-line" is no mention of the row "Hand"
    found = facts(menu, "cells", "Which catch weight is the lowest for hand-line anglers and the spear row?")
    assert found[0].sentence == ("Table 1 (column Catch weight, p. 2): Hand-line 9.4; Spear 5.9; "
                                 "order from lowest: Spear 5.9, Hand-line 9.4.")
    assert [r.label for r in named_rows(paper.tables[0], "hand-line", WORDS)] == ["Hand-line"]
    # a row whose only mention lies inside the mention of a longer row label is not named either
    assert [r.label for r in named_rows(paper.tables[0], "the spear fishing row", WORDS)] == ["Spear fishing"]
    # but it is when it stands alone as well
    assert [r.label for r in named_rows(paper.tables[0], "the spear fishing row and the spear row", WORDS)] == [
        "Spear", "Spear fishing"]


def test_the_ask_of_a_part_reads_the_complement_order_and_the_thresholds_it_gives():
    ask = Ask.of("Which is lowest, outside, at least 12 and under 7 minutes? Also round 9.", WORDS)
    assert (ask.complement, ask.order, ask.low_first) == (True, True, True)
    assert [(t.op, t.value) for t in ask.thresholds] == [("min", 12.0), ("lt", 7.0)]
    plain = Ask.of("Which one?", WORDS)
    assert (plain.complement, plain.order, plain.low_first, plain.thresholds) == (False, False, False, ())
    assert cells_module.TOPIC == "articles"


# ------------------------------------------------------------------------------------------------ figures

def sentences_paper(*texts, page=1):
    return make_paper([(text, page) for text in texts])


def test_figures_a_count_that_fits_every_printed_percent(menu):
    fact = first(menu, "figures", "Is 21 consistent with 6.0% and 15.0%?")
    assert fact.sentence == "21 fits both: 21/350 = 6.0%, 21/140 = 15.0%."
    assert fact.keys == ("21", "350", "140")
    assert [(ref.file, ref.field) for ref in fact.refs] == [("SRC_x", "page 1")]


def test_figures_no_count_fits():
    paper = make_paper([("Of the 60 members, 10.0% left.", 2), ("Of the 70 guests, 17.1% left.", 3)])
    fact = first(menu_of(paper), "figures", "Do 10.0% and 17.1% fit one count?")
    assert fact.sentence == "No count fits 10.0%, 17.1% over the whole numbers 60, 70 of the text."
    assert fact.keys == ("No count",)
    assert [ref.field for ref in fact.refs] == ["page 2", "page 3"]


def test_figures_consistent_counts_need_two_printed_percents_and_enough_wholes():
    paper = make_paper([("Of the 300 members, 7.0% left.", 2), ("Of the 120 guests, 17.5% left.", 3)])
    assert facts(menu_of(paper), "figures", "Is 7.0% right?") == []

    def consistent(made, part):
        return [fact for fact in facts(made, "figures", part) if fact.name == "a count that fits the printed percents"]
    # a percent the paper does not print
    assert consistent(menu_of(paper), "Do 7.0% and 40.0% fit one count?") == []
    # more percents than articles_consistent_max_percents
    assert consistent(menu_of(paper, articles_consistent_max_percents=1), "Do 7.0% and 17.5% fit one count?") == []
    # too few wholes: the sentences print percents but one whole number only
    thin = make_paper([("Of the 300 members, 7.0% left and 17.5% stayed.", 2)])
    assert consistent(menu_of(thin), "Do 7.0% and 17.5% fit?") == []
    # a whole must reach articles_min_whole and not be a year; a repeated percent counts once
    small = make_paper([("Of the 9 members, 7.0% left.", 2), ("Of the 2031 guests, 17.5% left.", 3)])
    assert consistent(menu_of(small), "Do 7.0% and 17.5% fit?") == []
    assert consistent(menu_of(paper), "Do 7.0% and 17.5% and 7.0% fit?")[0].sentence.startswith("21 fits both")
    assert facts(menu_of(paper), "figures", "Do 7.0% and 40.0% fit one count?") == []


def test_figures_consistent_counts_list_the_first_solutions_and_say_all_for_three(monkeypatch):
    paper = make_paper([("Of the 300 members, 7.0% left.", 2), ("Of the 120 guests, 17.5% left.", 3),
                        ("Of the 50 others, 50.0% left.", 3)])
    seen = {}

    def fake(percents, wholes, max_count):
        seen["call"] = ([p.text for p in percents], list(wholes), max_count)
        return [(10, (300.0, 120.0, 50.0)), (11, (300.0, 120.0, 50.0)), (12, (300.0, 120.0, 50.0)),
                (13, (300.0, 120.0, 50.0))]
    monkeypatch.setattr(quantities_module.figures, "consistent_counts", fake)
    fact = first(menu_of(paper), "figures", "Do 7.0%, 17.5% and 50.0% fit one count?")
    assert seen["call"] == (["7.0%", "17.5%", "50.0%"], [300.0, 120.0, 50.0], 300)
    assert fact.sentence == ("10 fits all: 10/300 = 7.0%, 10/120 = 17.5%, 10/50 = 50.0%; "
                             "11 fits all: 11/300 = 7.0%, 11/120 = 17.5%, 11/50 = 50.0%; "
                             "12 fits all: 12/300 = 7.0%, 12/120 = 17.5%, 12/50 = 50.0%.")
    assert fact.keys == ("10", "300", "120", "50")
    one = first(menu_of(paper, articles_consistent_show=1), "figures", "Do 7.0%, 17.5% and 50.0% fit one count?")
    assert one.sentence.count("fits all") == 1
    capped = first(menu_of(paper, articles_consistent_max_count=7), "figures", "Do 7.0%, 17.5% and 50.0% fit?")
    assert seen["call"][2] == 7 and capped.keys[0] == "10"


def test_figures_the_share_of_a_count_in_its_whole(menu):
    fact = first(menu, "figures", "How many of 27 out of 300 weirs?")
    assert fact.sentence == "27 of 300 is 9.00%."
    assert fact.keys == ("9.00", "27", "300")
    assert [ref.field for ref in fact.refs] == ["page 1"]
    with_percent = first(menu, "figures", "Is 27 of 300 weirs the 12% that was printed?")
    assert with_percent.sentence == "27 of 300 is 9.00%; the printed 12% would be about 36 of 300."
    assert with_percent.keys == ("9.00", "27", "300", "36")


def test_figures_pairs_of_counts_must_be_close_ordered_and_whole():
    paper = make_paper([("Some text.", 1)])
    found = lambda part: facts(menu_of(paper), "figures", part)  # noqa: E731
    assert found("What is 12 of 48 trips?")[0].sentence == "12 of 48 is 25.00%."
    assert found("What is 12 out of 48 trips?")[0].sentence == "12 of 48 is 25.00%."
    assert found("What is 12 hours of 48?") == []      # a number with a unit is no count
    assert found("What is the share between 12 and 48 sites?") == []     # no "of" between the numbers
    assert found("What is 12 of 48 people?") == []                         # a number with a unit is no count
    assert found("What is 48 of 12?") == []                       # the count must be below the whole
    assert found("What is 12; and 48 of them?") == []             # punctuation between
    assert found("What is 12 and so on and so forth for 48?") == []    # too many words between
    assert found("What is 12.5 of 48?") == []                     # a decimal is no count
    two = found("Is 5 of 20, and 6 of 24?")
    assert [fact.sentence for fact in two] == ["5 of 20 is 25.00%.", "6 of 24 is 25.00%."]
    assert len(found("Is 5 of 20, and 6 of 24, and 7 of 70?")) == 2   # articles_pair_facts


def test_figures_a_printed_count_with_its_percent_next_to_a_whole_the_part_names(menu):
    fact = first(menu, "figures", "Which share do the 300 weirs show?")
    assert fact.sentence == ("27 of 300 is 9.00%; the printed 11.0% would be about 33 of 300 "
                             "(the count is printed in p. 1, \"Gaps were found in 27 (11.0%) of the ...\").")
    assert fact.keys == ("9.00", "27", "300", "33")
    same = make_paper([("Gaps were found in 36 (15.0%) of the 240 weirs surveyed.", 2)])
    assert first(menu_of(same), "figures", "Which share do the 240 weirs show?").keys == ("15.00", "36", "240")
    paper = make_paper([("The 50 people in the town included 12 (28.0%) who left.", 4), ("Nothing here.", 4)])
    found = facts(menu_of(paper), "figures", "What became of the 50 people?")
    assert found[0].sentence == ("12 of 50 is 24.00%; the printed 28.0% would be about 14 of 50 "
                                 "(the count is printed in p. 4, \"The 50 people in the town included 12 ...\").")
    assert found[0].keys == ("24.00", "12", "50", "14")
    assert [ref.field for ref in found[0].refs] == ["page 4"]
    # a count above the whole, or no whole in the sentence, gives nothing
    assert facts(menu_of(paper), "figures", "What became of the 10 people?") == []
    above = make_paper([("The 50 people included 80 (28.0%) of them.", 4)])
    assert facts(menu_of(above), "figures", "What became of the 50 people?") == []


def test_figures_a_quantity_against_a_requirement(menu):
    fact = first(menu, "figures", "A clearing of 18 minutes against the requirement?")
    assert fact.sentence == ("18 minutes against \"within 12 minutes\" "
                             "(p. 1, \"Each fish pass must be cleared within 12 ...\"): does not meet.")
    assert fact.keys == ("12",)
    assert [ref.field for ref in fact.refs] == ["page 1"]
    # the boundary: equal to the limit meets a maximum and a minimum
    assert first(menu, "figures", "A clearing of 12 minutes against the requirement?").sentence.endswith(": meets.")
    assert first(menu, "figures", "A clearing of 12.5 minutes against the requirement?"
                 ).sentence.endswith(": does not meet.")
    sign = "A horn blast of {} seconds against the requirement?"
    assert first(menu, "figures", sign.format(40)).sentence.endswith(": meets.")
    assert first(menu, "figures", sign.format(39.9)).sentence.endswith(": does not meet.")
    assert first(menu, "figures", sign.format(40)).keys == ("40",)


def test_figures_a_requirement_needs_the_unit_and_a_shared_word_and_takes_the_best_sentence(menu):
    # another unit, no limit of kilometres
    assert facts(menu, "figures", "A clearing of 18 km against the requirement?") == []
    # no word shared with the limit sentences
    assert facts(menu, "figures", "A distance of 18 minutes?") == []
    paper = make_paper([("A tour must take at most 3 hours.", 2), ("A long guided tour must take at most 5 hours.", 3)])
    fact = first(menu_of(paper), "figures", "A long guided tour of 4 hours?")
    assert fact.sentence == ("4 hours against \"at most 5 hours\" "
                             "(p. 3, \"A long guided tour must take at most ...\"): meets.")
    assert fact.keys == ("5",)
    # the clause of the part around the quantity decides, not the whole part
    clause = first(menu_of(paper), "figures", "A short walk, a long guided tour of 4 hours?")
    assert clause.sentence.startswith("4 hours against \"at most 5 hours\"")
    assert first(menu_of(paper), "figures", "A tour of 4 hours; a guide?").sentence.startswith(
        "4 hours against \"at most 3 hours\"")


def test_figures_a_requirement_in_a_table_row_and_in_an_html_text():
    paper = make_paper(tables=[table(1, 6, ["Rule"], [row("Q-7 Mooring limit: within 20 minutes", "x")])])
    fact = first(menu_of(paper), "figures", "A mooring trip of 25 minutes against the limit?")
    assert fact.sentence == ("25 minutes against \"within 20 minutes\" "
                             "(Q-7, p. 6, \"Q-7 Mooring limit: within 20 minutes x\"): does not meet.")
    assert [ref.field for ref in fact.refs] == ["page 6"]
    html = make_paper([("A trip must take at most 35 minutes.", 0)])
    fact = first(menu_of(html), "figures", "A trip of 25 minutes?")
    assert fact.sentence == "25 minutes against \"at most 35 minutes\" (\"A trip must take at most 35 minutes.\"): meets."
    assert fact.refs == ()
    # a row without a code and a sentence without a word of requirement are no limit
    plain = make_paper([("A trip took at most 35 minutes in the survey.", 1)],
                       [table(1, 6, ["Rule"], [row("Mooring limit: within 20 minutes", "x")])])
    assert facts(menu_of(plain), "figures", "A mooring trip of 25 minutes against the limit?") == []


def test_figures_one_percent_the_paper_prints_and_its_complement():
    menu = menu_of(make_paper([("About 35% of the trips were by bike.", 3)]))
    fact = facts(menu, "figures", "What is 100 minus 35%?")[0]
    assert fact.sentence == "100 minus 35% is 65%." and fact.keys == ("65",)
    assert [ref.field for ref in fact.refs] == ["page 3"]
    # a percent the paper never prints, and that is in no computation, gives no fact ("a 95% interval")
    assert facts(menu, "figures", "What is 100 minus 95%?") == []
    # no complement asked
    assert facts(menu, "figures", "Is 35% good?") == []
    assert facts(menu, "figures", "What is outside the 130%?") == []


def test_figures_no_sum_of_shares_is_made():
    menu = menu_of(make_paper([("Cyclists made 10.5% of trips in the first year.", 2),
                               ("Cyclists made 18.0% of trips in the last year.", 3)]))
    for part in ("What is the sum of 30.5% and 45%?", "Do the 30.5% and 45% add up to a lot?",
                 "What is the total of 10.5% and 18.0%?", "What do cyclist trips add up to?",
                 "What is the sum of 130% and 45%?", "What is the difference of 35% and 45%?"):
        assert facts(menu, "figures", part) == [], part
        assert "figures" not in menu.sure_kinds(part), part
    assert menu.sure_kinds("What do cyclist trips add up to?") == []
    # the part holds a number but nothing is computed: no fact
    assert facts(menu_of(make_paper([("It was 8.8 minutes. It was 12.0 minutes.", 1)])), "figures", "Is 7 ok?") == []


def test_figures_without_a_number_nothing(menu):
    assert facts(menu, "figures", "How different are the clearing times?") == []
    assert facts(menu, "figures", "What are the clearing times?") == []


def test_figures_numbers_of_a_part_exclude_years_labels_and_numbers_before_minus():
    numbers = printed_numbers("In 2031, see Table 2 on page 5: 100 minus 10.5%, at 7 minutes and 1,200 people; "
                              "round 3 of the 2.5 km survey, ranges 4-6 and 2031 people.", WORDS)
    assert [number.text for number in numbers] == ["10.5%", "7 minutes", "1,200 people", "2.5 km", "4-6", "2031 people"]
    assert [bare(number) for number in numbers] == ["10.5", "7", "1,200", "2.5", "4", "2031"]
    assert [is_year(number, WORDS) for number in numbers] == [False] * 6
    assert has_phrase("They add up.", ["add up"]) and has_phrase("The differences", ["difference"])
    assert not has_phrase("They add the numbers up.", ["add up"])
    assert not has_phrase("Nothing.", [])
    assert not has_phrase("Nothing.", [""]) and not has_phrase("Nothing.", ["is"])


def test_a_paper_built_without_pages_has_no_refs_for_page_zero_sentences():
    paper = make_paper([("Of the 300 members, 7.0% left.", 0), ("Of the 120 guests, 17.5% left.", 0)])
    fact = first(menu_of(paper), "figures", "Is 21 consistent with 7.0% and 17.5%?")
    assert fact.sentence == "21 fits both: 21/300 = 7.0%, 21/120 = 17.5%." and fact.refs == ()


# ------------------------------------------------------------------------------------------------ passage

def test_passage_sentences_with_the_numbers_of_the_part_come_first(menu):
    part = "Was a weir older than 85 years drained during the survey?"
    found = facts(menu, "passage", part)
    assert found[0].sentence == "p. 1: No weir older than 85 years was drained during the survey period."
    # a passage is there to be read: no fact of it has keys, and the first one is not added to an answer on its own
    assert all(fact.keys == () for fact in found)
    assert len(found) >= 3 and len({fact.sentence for fact in found}) == len(found)
    assert [ref.field for ref in found[0].refs] == ["page 1"]
    assert menu.sure_kinds(part) == ["passage"]


def test_passage_without_a_number_of_the_part_is_no_sure_kind_and_has_no_keys(menu):
    part = "What did the logbooks list about a pike?"
    found = facts(menu, "passage", part)
    assert found[0].sentence == "p. 1: Of the 350 logbooks returned, 6.0% listed a pike."
    assert found and all(fact.keys == () for fact in found)
    assert menu.sure_kinds(part) == []
    # a number the best sentence does not hold: not sure either (the year is no number, 17 is in no sentence)
    assert menu.sure_kinds("Did the logbooks of 2029 list 17 pikes?") == []
    assert all(fact.keys == () for fact in facts(menu, "passage", "Did the logbooks of 2029 list 17 pikes?"))
    # the number only as a part of a longer one is no match: 15 is not 15.0
    assert menu.sure_kinds("Did 15 logbooks list a pike?") == []


def test_no_passage_fact_has_keys_whatever_the_sentence_says():
    paper = make_paper([("The pool was never opened on 15 days.", 3), ("The pool opened 14 days of 17.", 3),
                        ("The pool did not open on 16 days.", 3), ("It doesn’t open on 18 days.", 4),
                        ("The pool is open.", 3)])
    menu = menu_of(paper, articles_passage_sentences=5)
    for part in ("Was the pool opened on 15 days?", "Did the pool open on 16 days?", "Does it open on 18 days?",
                 "When did the pool open 14 days of 17?", "When did the pool open?"):
        found = facts(menu, "passage", part)
        assert found and all(fact.keys == () for fact in found), part
    # the sure ones are sure all the same: the first fact is their best sentence alone
    assert "passage" in menu.sure_kinds("Was the pool opened on 15 days?")
    assert facts(menu, "passage", "Was the pool opened on 15 days?")[0].sentence == (
        "p. 3: The pool was never opened on 15 days.")


def test_passage_with_several_numbers_takes_each_when_no_sentence_holds_all():
    paper = make_paper([("It cost 25 pounds.", 1), ("It took 40 hours.", 2), ("Nothing more.", 2)])
    found = facts(menu_of(paper), "passage", "Did it cost 25 pounds and take 40 hours?")
    assert [fact.sentence for fact in found][:2] == ["p. 1: It cost 25 pounds.", "p. 2: It took 40 hours."]
    both = make_paper([("It cost 25 pounds and took 40 hours.", 1), ("It cost 25 pounds.", 2)])
    found = facts(menu_of(both), "passage", "Did it cost 25 pounds and take 40 hours?")
    assert found[0].sentence == "p. 1: It cost 25 pounds and took 40 hours."
    assert found[0].keys == ()


def test_passage_of_an_html_text_has_no_page_and_no_ref():
    paper = make_paper([("The pool opened 14 days of the week.", 0)])
    found = facts(menu_of(paper), "passage", "When did the pool open 14 days?")
    assert found[0].sentence == "The pool opened 14 days of the week." and found[0].refs == ()
    assert found[0].keys == ()


def test_passage_is_cut_to_the_setting_and_repeats_no_sentence():
    paper = make_paper([(f"The pool opened on day {i}. It was warm.", 1) for i in range(1, 7)])
    found = facts(menu_of(paper, articles_passage_sentences=2), "passage", "When did the pool open on day 3?")
    assert len(found) == 2
    assert len({fact.sentence for fact in found}) == 2


def test_the_words_of_the_menu_come_from_the_settings():
    words = Words.of(replace(load_answering_settings(), articles_complement_words=("elsewhere",),
                            articles_threshold_gap=1))
    assert words.complement == ("elsewhere",) and words.threshold_gap == 1
    assert dict(words.thresholds)["min"][0] == "at least"
