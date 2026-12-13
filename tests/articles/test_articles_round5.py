"""Round 5 rules of the articles family: the choice among cited papers, share columns, codes of rows, boundaries of the
settings, exact decimals. Invented papers only."""

from decimal import Decimal

from inventedpaper import make_paper, menu_of, row, table
from test_articles_paper import layout_pdf, prose
from test_articles_provider import code_of, recognize

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.articles import figures
from genai_skopje.articles.cells import named_rows, split_code
from genai_skopje.articles.figures import Number
from genai_skopje.articles.quantities import quote
from genai_skopje.articles.words import Words, printed_numbers

CONTEXT = "See Brant et al. (2031) and Lowe et al. (2032) for the method."


def front_pdf(*lines):
    # the sentence of the invented papers that a question with a printed number can be answered from
    return layout_pdf([[*prose(*lines, "Of the 350 logbooks returned, 6.0% listed a pike.")]])


def facts(menu, kind, part):
    return menu.facts_for(kind, part, None, 20)


def words_with(**settings):
    return Words.of(load_answering_settings().__class__(**{**load_answering_settings().__dict__, **settings}))


# ------------------------------------------------------------------------------------------------ R3 the cited paper

def test_the_paper_that_matches_most_of_the_citations_wins_then_the_pdf_then_the_order(tmp_path):
    one = ("one.pdf", front_pdf("Ada Brant. Lichen on walls, 2031."))
    two = ("two.pdf", front_pdf("Ada Brant and Una Lowe. Lichen on walls, 2031 and 2032."))
    other = ("three.pdf", front_pdf("Una Lowe. Moss on roofs, 2032."))
    html = ("four.html", b"<p>Ada Brant and Una Lowe. Moss on roofs, 2031 and 2032.</p>")
    items = {"SRC_a": one, "SRC_b": two, "SRC_c": other, "SRC_h": html}
    assert recognize(tmp_path, items, ["SRC_a", "SRC_b"], ctx=CONTEXT).source.source_id == "SRC_b"
    # a tie: the PDF before the HTML, whatever the order of the question
    assert recognize(tmp_path, items, ["SRC_h", "SRC_b"], ctx=CONTEXT).source.source_id == "SRC_b"
    # a tie of two PDFs: the first of the question
    items["SRC_d"] = ("five.pdf", front_pdf("Ada Brant and Una Lowe. Moss on roofs, 2031 and 2032."))
    assert recognize(tmp_path, items, ["SRC_d", "SRC_b"], ctx=CONTEXT).source.source_id == "SRC_d"
    assert recognize(tmp_path, items, ["SRC_c", "SRC_a"], ctx=CONTEXT).source.source_id == "SRC_c"


def test_the_surname_must_stand_in_the_author_block_of_the_front_page(tmp_path):
    items = {"SRC_a": ("a.pdf", front_pdf("Title of the work", "Una Lowe", "Abstract",
                                          "Thanks to Brant for the data of 2031."))}
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], ctx="See Brant et al. (2031).")) == "no_cited_paper"
    assert recognize(tmp_path, items, ["SRC_a"], ctx="See Lowe et al. (2031).").source.source_id == "SRC_a"
    # the block of a front page without a heading is its first author_chars characters
    plain = {"SRC_a": ("a.pdf", front_pdf("Una Lowe wrote this in 2031 and thanks Brant"))}
    assert recognize(tmp_path, plain, ["SRC_a"], ctx="See Brant et al. (2031).", articles_author_chars=5000
                     ).source.source_id == "SRC_a"
    assert code_of(lambda: recognize(tmp_path, plain, ["SRC_a"], ctx="See Brant et al. (2031).",
                                     articles_author_chars=40)) == "no_cited_paper"


# ------------------------------------------------------------------------------------------------ R4 share columns

def test_a_complement_only_for_values_marked_as_a_share():
    def sentence(caption, header, cell):
        paper = make_paper(tables=[table(1, 2, [header], [row("Hightown", cell)], caption)])
        return facts(menu_of(paper), "cells", f"What is the {header} outside Hightown?")[0].sentence

    for caption, header, cell in (("Landings", "Count", "40"),):
        assert "100 minus" not in sentence(caption, header, cell)             # within 0..100, no mark
    for caption, header, cell in (("Landings", "Percent of landings", "40"), ("Landings in percent", "Count", "40"),
                                  ("Landings", "Count (%)", "40"), ("Landings", "Count", "40%")):
        assert "100 minus: Hightown 60" in sentence(caption, header, cell), (caption, header, cell)
    # the words of share in the caption or the header; a unit there excludes it
    for caption, header in (("The proportion of landings by net", "Count"), ("Landings", "Share"),
                            ("Landings", "Fraction"), ("Landings", "Per cent"), ("Landings", "Percentage")):
        assert "100 minus: Hightown 60" in sentence(caption, header, "40"), (caption, header)
    for caption, header in (("Share of landings in minutes", "Count"), ("Share of landings (min)", "Count"),
                            ("Share of landings (metres)", "Count"), ("Share of landings in Minutes", "Count"),
                            ("Landings", "Share (metres)"), ("Landings", "Share in hours")):
        assert "100 minus" not in sentence(caption, header, "40"), (caption, header)
    # a unit attached to a number is a condition of the values, not their unit
    for caption in ("The proportion of catches within 3-day windows", "The proportion of catches within 3 days of a flood",
                    "Share of orchards within 2 km of a river", "Share of orchards within 500 m of a river",
                    "Share of weirs in 40 m of a lock", "Share of loans longer than 107 days",
                    "Share of the minutes of lock use"):
        assert "100 minus: Hightown 60" in sentence(caption, "Count", "40"), caption
    assert "share" in load_answering_settings().articles_share_words
    # marked, but above 100: no complement
    big = make_paper(tables=[table(1, 2, ["Count (%)"], [row("Hightown", "140")])])
    assert "100 minus" not in facts(menu_of(big), "cells", "What is the count outside Hightown?")[0].sentence
    # a percent of the part is a percent: its complement of a printed one
    printed = make_paper([("About 35% of the trips were by bike.", 3)])
    assert facts(menu_of(printed), "figures", "What is 100 minus 35%?")[0].sentence == "100 minus 35% is 65%."


# ------------------------------------------------------------------------------------------------ R5 codes of rows

def test_a_code_has_a_dot_a_hyphen_or_a_letter_and_a_plain_number_is_none():
    assert split_code("Q-7 Dock") == ("Q-7", "Dock")
    assert split_code("LT.2.1 Dock count") == ("LT.2.1", "Dock count")
    assert split_code("B12 Dock") == ("B12", "Dock")
    assert split_code("1.2.1 Dock") == ("1.2.1", "Dock")
    assert split_code("7 Dock") == ("", "7 Dock")
    assert split_code("XY Dock") == ("", "XY Dock")
    assert split_code("Q-7") == ("", "Q-7")
    assert split_code("  Q-7   Dock ") == ("Q-7", "Dock")


def test_a_plain_digit_of_the_part_never_names_a_row():
    found = table(1, 2, ["Value"], [row("3 Hall", "5"), row("Q-7 Dock", "6"), row("B12 Pier", "7"), row("1.2 Lock", "8")])
    words = Words.of(load_answering_settings())

    def named(part):
        return [r.label for r in named_rows(found, part, words)]
    assert named("a trip within 3 minutes") == []
    assert named("the 3 hall") == ["3 Hall"]
    assert named("what is q-7?") == ["Q-7 Dock"] and named("what is the dock?") == ["Q-7 Dock"]
    assert named("what is b12?") == ["B12 Pier"] and named("what is b123?") == []
    assert named("version 12 of the plan") == []
    assert named("the value 1.2") == ["1.2 Lock"] and named("the value 1.25") == []


# ------------------------------------------------------------------------------------------------ R7 thresholds

def test_bare_min_and_max_are_no_threshold_phrases():
    cfg = load_answering_settings()
    for name in ("min", "max"):
        assert name not in cfg.articles_threshold_min_words + cfg.articles_threshold_max_words
    assert {"must", "should", "shall", "required", "need to", "has to"} <= set(cfg.articles_normative_words)


def test_the_normative_words_are_a_setting():
    paper = make_paper([("A plant bench ought to reach at least 1.43 metres deep.", 1)])
    assert facts(menu_of(paper), "figures", "A plant bench of 1.16 m?") == []
    assert facts(menu_of(paper, articles_normative_words=("ought to",)), "figures", "A plant bench of 1.16 m?")


# ------------------------------------------------------------------------------------------------ R8 boundaries

def test_the_years_of_a_part_are_between_year_first_and_year_last():
    text = "In 1899, 1900, 2100 and 2101 the dock was used."
    assert [n.text for n in printed_numbers(text, words_with())] == ["1899", "2101"]
    assert [n.text for n in printed_numbers(text, words_with(articles_year_first=1899))] == ["2101"]
    assert [n.text for n in printed_numbers(text, words_with(articles_year_last=2101))] == ["1899"]


def test_a_row_label_names_a_row_from_row_min_chars_on():
    found = table(1, 2, ["Value"], [row("Qua", "1"), row("Qu", "2")])
    words = Words.of(load_answering_settings())
    assert [r.label for r in named_rows(found, "the Qua and Qu rows", words)] == ["Qua"]
    assert [r.label for r in named_rows(found, "the Qua and Qu rows", words_with(articles_row_min_chars=2))] == [
        "Qua", "Qu"]
    assert named_rows(found, "the Qua and Qu rows", words_with(articles_row_min_chars=4)) == ()


def test_a_quote_is_cut_after_quote_words_words():
    assert quote("one two three four five six seven eight", 8) == "one two three four five six seven eight"
    assert quote("one two three four five six seven eight nine", 8) == "one two three four five six seven eight ..."
    assert quote("one two three", 2) == "one two ..." and quote("one two", 2) == "one two"


def test_the_words_between_a_count_and_its_whole_are_at_most_pair_gap():
    menu = menu_of(make_paper([("Some text.", 1)]))
    for gap in (3, 8):
        inside = f"5 {' '.join(['w'] * (gap - 1))} 10.5% of 40 in all"
        outside = f"5 {' '.join(['w'] * gap)} 10.5% of 40 in all"
        assert facts(menu_of(make_paper([("Some text.", 1)]), articles_pair_gap=gap), "figures", inside), gap
        assert facts(menu_of(make_paper([("Some text.", 1)]), articles_pair_gap=gap), "figures", outside) == [], gap
    assert facts(menu, "figures", "5 w w of 40 in all")[0].sentence == "5 of 40 is 12.50%."
    assert facts(menu, "figures", "5 w w w of 40 in all") == []      # without a percent between: threshold_gap (3)


def test_pair_facts_is_the_most_pairs_of_a_part():
    menu = menu_of(make_paper([("Some text.", 1)]))
    part = "Is 5 of 20, and 6 of 24, and 7 of 70?"
    assert len(facts(menu, "figures", part)) == 2
    assert len(facts(menu_of(make_paper([("Some text.", 1)]), articles_pair_facts=3), "figures", part)) == 3
    assert len(facts(menu_of(make_paper([("Some text.", 1)]), articles_pair_facts=1), "figures", part)) == 1


def test_a_whole_is_a_whole_number_of_at_least_min_whole():
    paper = make_paper([("Of the 10 members, 20.0% left.", 1), ("Of the 20 guests, 10.0% left.", 1)])
    part = "Do 20.0% and 10.0% fit?"
    assert facts(menu_of(paper), "figures", part)[0].sentence == "2 fits both: 2/10 = 20.0%, 2/20 = 10.0%."
    assert facts(menu_of(paper, articles_min_whole=11), "figures", part) == []
    assert facts(menu_of(paper, articles_min_whole=10), "figures", part)


# ------------------------------------------------------------------------------------------------ R10 R11 decimals

def test_the_decimal_stays_a_decimal_from_the_value_to_the_text():
    assert figures.fmt(Decimal("0.1234567890123456789"), 19) == "0.1234567890123456789"
    assert figures.fmt(Decimal("0.125"), 2) == "0.13" and figures.fmt(Decimal("-0.001"), 2) == "0.00"
    assert figures.share(1, 3) == "33.33" and figures.share(2, 3) == "66.67"
    one = Number(33.3333, "33.3333%", 4, True, None, 0, 0, None, None)
    assert figures.complement(one).text == "66.6667%"
    assert figures.complement(Number(0.3, "0.3%", 1, True, None, 0, 0, None, None)).text == "99.7%"


def test_implied_count_is_the_nearest_integer_and_does_not_check_it():
    at = Number(12.5, "10.5%", 1, True, None, 0, 0, None, None)
    assert figures.implied_count(at, 34) == 4                  # 4.25 rounds to 4, and 4/34 prints as 11.8%
    assert figures.fmt(Decimal(4) / Decimal(34) * 100, 1) == "11.8"
    assert figures.implied_count(at, 40) == 5 and figures.implied_count(at, 4) == 1 and figures.implied_count(at, 2) == 0
    assert "nearest" in (figures.implied_count.__doc__ or "")
