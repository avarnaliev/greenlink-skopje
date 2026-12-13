"""Round 3 rules of the articles family: sentences joined in a passage, captions and short lines out,
dates, derivational stems, when cells are sure, columns by sentence and by year, requirement tables,
a unit printed after a bracketed range, and requirement sources. Invented papers only."""

from inventedpaper import make_paper, menu_of, row, table
from test_articles_paper import layout_pdf, line, make_source, prose

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.articles import passages
from genai_skopje.articles.figures import numbers_in
from genai_skopje.articles.paper import PaperLimits, open_paper
from genai_skopje.articles.passage import candidate_sentences
from genai_skopje.articles.words import Words

WORDS = Words.of(load_answering_settings())


def facts(menu, kind, part, limit=20):
    return menu.facts_for(kind, part, None, limit)


def sentences_of(menu, part, **settings):
    return [fact.sentence for fact in facts(menu, "passage", part)]


# ------------------------------------------------------------------------------------------------ P1 joins

def test_the_first_passage_fact_joins_the_next_best_sentences_that_add_a_number_or_a_word():
    paper = make_paper([("Respondents who cycle daily numbered 40 in the first group.", 1),
                        ("Another 25 respondents cycled daily in the second group.", 2),
                        ("A further 15 respondents cycled daily in the third group.", 2),
                        ("Respondents cycled daily too.", 3), ("The weather was fine in the park.", 3)])
    part = "How many respondents cycle daily?"
    found = facts(menu_of(paper, articles_passage_join=2), "passage", part)
    assert found[0].sentence == ("p. 1: Respondents who cycle daily numbered 40 in the first group. "
                                 "p. 2: Another 25 respondents cycled daily in the second group. "
                                 "A further 15 respondents cycled daily in the third group.")
    assert found[0].keys == ()      # no number in the part: the passage is no sure kind and has no keys
    sure = facts(menu_of(paper, articles_passage_join=2), "passage", "How many of the 40 people cycle daily?")
    # a sure first fact is the best sentence alone; the joined sentences follow without keys
    assert sure[0].keys == () and sure[0].sentence == "p. 1: Respondents who cycle daily numbered 40 in the first group."
    assert sure[1].keys == () and sure[1].sentence == found[0].sentence
    assert menu_of(paper).sure_kinds("How many of the 40 people cycle daily?")[-1] == "passage"
    assert [ref.field for ref in found[0].refs] == ["page 1", "page 2"]
    # the later facts are single sentences that were not joined
    assert [fact.sentence for fact in found[1:]] == ["p. 3: Respondents cycled daily too."]
    # one extra sentence only; none; and the character limit
    assert facts(menu_of(paper, articles_passage_join=1), "passage", part)[0].sentence.lower().count("respondents") == 2
    assert [f.sentence for f in facts(menu_of(paper, articles_passage_join=1), "passage", part)][1:3] == [
        "p. 2: A further 15 respondents cycled daily in the third group.", "p. 3: Respondents cycled daily too."]
    alone = facts(menu_of(paper, articles_passage_join=0), "passage", part)
    assert alone[0].sentence == "p. 1: Respondents who cycle daily numbered 40 in the first group."
    assert len(alone) == 4
    short = facts(menu_of(paper, articles_passage_join=2, articles_join_chars=80), "passage", part)
    assert short[0].sentence == "p. 1: Respondents who cycle daily numbered 40 in the first group."
    # the sheet length is the setting
    assert len(facts(menu_of(paper, articles_passage_join=0, articles_passage_sentences=2), "passage", part)) == 2


def test_a_sentence_with_nothing_new_is_not_joined():
    paper = make_paper([("The pool opens at 7 on weekdays.", 1), ("The pool opens at 7 on weekdays too.", 1)])
    found = facts(menu_of(paper, articles_passage_join=2), "passage", "When does the pool open?")
    assert found[0].sentence == "p. 1: The pool opens at 7 on weekdays."
    assert [f.sentence for f in found] == ["p. 1: The pool opens at 7 on weekdays.",
                                           "p. 1: The pool opens at 7 on weekdays too."]


# ------------------------------------------------------------------------------------------------ P2 captions and short lines

def test_captions_and_short_lines_without_a_digit_are_no_candidates():
    paper = make_paper(
        [("Figure 3. Map of the area.", 1), ("Fig. 2 depicts the area of the park.", 1), ("Table 2.", 1),
         ("Results for the stop.", 2), ("One two three four five six.", 2), ("One two three four five.", 2),
         ("Gap of 5 cm.", 2), ("Figures are given below for the stop.", 2), ("Supplementary 4 is long enough here.", 3)],
        [table(2, 2, ["Value"], [row("Hightown", "1")], "Results for the stop")])
    kept = [s.text for s in candidate_sentences(paper, WORDS)]
    assert kept == ["One two three four five six.", "Gap of 5 cm.", "Figures are given below for the stop."]
    # the minimum is a setting: words.min_words
    loose = Words.of(load_answering_settings().__class__(**{**load_answering_settings().__dict__,
                                                          "articles_min_words": 5}))
    assert "One two three four five." in [s.text for s in candidate_sentences(paper, loose)]


def test_a_lower_b_takes_the_length_out_of_the_ranking():
    short = make_paper([("kerb gap here", 1), ("The kerb gap is one thing of many things in this long text.", 1)]
                       ).sentences
    flat = passages.best_sentences("kerb gap", short, (), 5, b=0.0)
    assert [s.text for s, _ in flat][0].startswith("kerb gap here")     # equal scores keep the order
    assert flat[0][1] == flat[1][1]
    steep = passages.best_sentences("kerb gap", short, (), 5, b=1.0)
    assert steep[0][0].text == "kerb gap here" and steep[0][1] > steep[1][1]
    assert load_answering_settings().articles_bm25_b == 0.3


# ------------------------------------------------------------------------------------------------ P3 P4 P5

def test_a_part_that_asks_a_date_boosts_sentences_with_a_month_or_a_year():
    paper = make_paper([("The survey team carried out the survey, and the survey team did it well.", 1),
                        ("The survey was done in March by a team.", 2),
                        ("The survey team worked in 2044 as well.", 3)])
    part = "When was the survey carried out by the team?"
    assert sentences_of(menu_of(paper, articles_date_boost=0.0), part)[0].startswith("p. 1")
    boosted = sentences_of(menu_of(paper, articles_date_boost=100.0), part)
    assert {boosted[0][:4], boosted[1][:4]} == {"p. 2", "p. 3"}
    # no word of date in the part: no boost
    assert sentences_of(menu_of(paper, articles_date_boost=100.0), "Was the survey hard for the team?")[0].startswith(
        "p. 1")


def test_derivational_suffixes_are_cut_from_the_stems():
    for words in (["fish", "fishable", "fishability"], ["migrate", "migration", "migrations"],
                  ["manage", "management"], ["moor", "mooring", "moorings"], ["bright", "brightness"]):
        assert len({passages.words(word, ())[0] for word in words}) == 1, words
    # a stem keeps at least four letters
    assert passages.words("city equity unity", ()) == ["city", "equity", "unity"]
    assert passages.words("stability", ()) == ["stabil"]
    assert passages.words("capacity", ()) == ["capac"]


# ------------------------------------------------------------------------------------------------ C cells

def columned(columns, cells, caption="", rows=None):
    return make_paper(tables=[table(1, 2, columns, rows or [row("Hightown", *cells)], caption)])


def test_cells_are_sure_only_when_a_row_and_a_column_are_named():
    paper = columned(["Net mesh small", "Net mesh large"], ["1.5", "2.5"])
    menu = menu_of(paper)
    assert menu.sure_kinds("What is Hightown in net mesh large?") == ["cells"]       # a whole label
    assert menu.sure_kinds("What is Hightown?") == []                                # all columns, nothing named
    assert menu.sure_kinds("What is Hightown outside?") == []                        # a complement is no column
    assert menu.sure_kinds("Which is the highest at Hightown?") == []                # an order is no column
    year = columned(["Year", "Note"], ["2044", "open"], rows=[row("Hightown", "2044", "open")])
    assert menu_of(year).sure_kinds("What was Hightown in 2044?") == []              # a year names no column
    assert menu_of(year).sure_kinds("What was the year of Hightown?") == ["cells"]   # a header word does


def test_a_unit_the_table_does_not_carry_makes_cells_not_sure():
    paper = columned(["Share (%)"], ["30.5"], "Shares of trips")
    menu = menu_of(paper)
    assert menu.sure_kinds("What is the share outside Hightown in percent?")[0] == "cells"
    assert menu.sure_kinds("What is the share at Hightown in %?")[0] == "cells"
    assert "cells" not in menu.sure_kinds("What is the share at Hightown in minutes?")
    assert "cells" not in menu.sure_kinds("How many hours is the share at Hightown?")
    # the unit is in the caption, or a short form of it in a column
    timed = columned(["Time (min)"], ["30.5"], "Walking trips")
    assert menu_of(timed).sure_kinds("What is the time at Hightown in minutes?")[0] == "cells"
    assert menu_of(columned(["Value"], ["3"], "Trips in minutes")).sure_kinds(
        "What is the value outside Hightown in minutes?")[0] == "cells"


def test_a_sentence_of_the_paper_chooses_no_column_and_a_year_names_one_only_as_a_label():
    labels = [f"Sample {n}" for n in range(1, 8)]
    sentences = [("In this text we regard sample 7 as the cheapest option for anglers.", 3),
                 ("Sample 1 to sample 6 are the other options.", 3)]
    paper = make_paper(sentences, [table(1, 4, labels, [row("Hightown", *[f"{n}.5" for n in range(1, 8)])])])
    menu = menu_of(paper)
    assert facts(menu, "cells", "What is the cheapest value at Hightown?") == []
    assert menu.sure_kinds("What is the cheapest value at Hightown?") == []
    found = facts(menu, "cells", "What is the value at Hightown for sample 7?")
    assert found[0].sentence == "Table 1 (column Sample 7, p. 4): Hightown 7.5." and found[0].keys == ("7.5",)
    # a column labelled with a year is named by that label
    dated = columned(["Note", "2044", "2045"], ["open", "5", "6"])
    assert facts(menu_of(dated), "cells", "What was at Hightown in 2044?")[0].sentence == (
        "Table 1 (column 2044, p. 2): Hightown 5.")
    # a year no column carries names none
    assert facts(menu_of(dated), "cells", "What was at Hightown in 2043?") == []


def test_a_requirement_table_splits_its_rows_at_each_id_and_its_text_is_no_sentence(tmp_path):
    pages = [[*prose("The harbour rules follow here in plain words for the reader."),
              line((40, "Table 1. Requirements for berths.")),
              line((40, "Requirement"), (330, "Value")),
              line((40, "LT.2 Minimum berth width for"), (330, "8.6 m")),
              line((40, "small boats and canoes")),
              line((40, "Q-7 Maximum gap between"), (330, "0.4 m")),
              line((40, "the pier and the hull")),
              line((40, "LT.5 The minimum clear width of the lock gate"), (330, "8.6 m")),
              *prose("Text after the table goes on in words.")]]
    paper = open_paper(make_source(tmp_path, "r.pdf", layout_pdf(pages)), tmp_path, PaperLimits(), None)
    assert [(r.label, [c.text for c in r.cells]) for r in paper.tables[0].rows] == [
        ("LT.2 Minimum berth width for small boats and canoes", ["8.6 m"]),
        ("Q-7 Maximum gap between the pier and the hull", ["0.4 m"]),
        ("LT.5 The minimum clear width of the lock gate", ["8.6 m"])]
    joined = " ".join(s.text for s in paper.sentences)
    for leak in ("canoes", "hull", "clear width", "LT.2", "Q-7"):
        assert leak not in joined
    assert "The harbour rules follow here" in joined and "Text after the table" in joined
    # a table with one id only is not split by ids
    one = [[line((40, "Table 1. Things.")), line((40, "Name"), (330, "Value")), line((40, "LT.9 Cleat"), (330, "1.5 m")),
            line((40, "Other"), (330, "2.5 m")), line((40, "Third"), (330, "3.5 m"))]]
    rows = open_paper(make_source(tmp_path, "o.pdf", layout_pdf(one)), tmp_path, PaperLimits(), None).tables[0].rows
    assert [r.label for r in rows] == ["LT.9 Cleat", "Other", "Third"]


# ------------------------------------------------------------------------------------------------ D figures

def test_a_unit_printed_after_a_bracketed_range_belongs_to_the_number():
    found = numbers_in("It took 12.5 [10.2–14.9] minutes and 9 (7-11) hours or 5 [1-2] percent.",
                       ("minutes", "hours", "percent"), ("percent",))
    assert [(n.text, n.unit, n.percent, n.low, n.high) for n in found] == [
        ("12.5 [10.2–14.9] minutes", "minutes", False, 10.2, 14.9), ("9 (7-11) hours", "hours", False, 7.0, 11.0),
        ("5 [1-2] percent", None, True, 1.0, 2.0)]
    assert found[0].value == 12.5 and found[0].end == len("It took 12.5 [10.2–14.9] minutes")
    # no unit after the range: none
    assert numbers_in("It took 12.5 [10.2–14.9] and more.", ("minutes",))[0].unit is None


def requirement_paper():
    return make_paper([("A vessel moored over 40 metres from the pier is not counted.", 1),
                       ("The mooring line must reach at least 4.7 metres long.", 2),
                       ("Figure 4. Fender spacing must reach at least 6 metres.", 3)],
                      [table(1, 6, ["Rule"], [row("LT.2 Berth width at least", "8.6 m")])])


def test_each_quantity_goes_to_the_source_its_clause_names():
    menu = menu_of(requirement_paper())
    fact = facts(menu, "figures", "A mooring line is 3.6 m long and the berth width is 8.1 m.")[0]
    assert fact.sentence == (
        "3.6 m against \"at least 4.7 metres\" (p. 2, \"The mooring line must reach at least 4.7 ...\"): "
        "does not meet; 8.1 m against \"at least 8.6 m\" (LT.2, p. 6, \"LT.2 Berth width at least 8.6 m\"): "
        "does not meet.")
    assert fact.keys == ("4.7", "8.6") and [ref.field for ref in fact.refs] == ["page 2", "page 6"]
    # a descriptive sentence and a figure caption are no requirement
    assert "40 metres" not in fact.sentence and "6 metres" not in fact.sentence
    assert facts(menu_of(make_paper([("Figure 4. Fender spacing must reach at least 6 metres.", 3)])), "figures",
                 "A fender spacing of 5 m?") == []


def test_a_requirement_serves_one_quantity_and_a_second_quantity_gets_no_comparison():
    part = "A mooring line is 3.6 m long and another mooring line is 7.6 m long."
    paper = make_paper([("The mooring line must reach at least 4.7 metres long.", 2)])
    fact = facts(menu_of(paper), "figures", part)[0]
    assert fact.sentence == (
        "3.6 m against \"at least 4.7 metres\" (p. 2, \"The mooring line must reach at least 4.7 ...\"): does not meet.")
    # a second requirement that shares a word takes the second quantity
    both = make_paper([("The mooring line must reach at least 4.7 metres long.", 2),
                       ("A mooring chain must reach at least 7.4 metres long.", 3)])
    fact = facts(menu_of(both), "figures", part)[0]
    assert fact.sentence.count("against") == 2 and fact.sentence.count("at least 4.7 metres") == 1
    assert fact.sentence.count("at least 7.4 metres") == 1
    assert fact.sentence.index("3.6 m against \"at least 4.7") < fact.sentence.index("7.6 m against \"at least 7.4")
    # a limit with no word shared with the part is no limit
    loose = make_paper([("A vessel moored over 40 metres from the pier is not counted.", 1)])
    assert facts(menu_of(loose), "figures", "A vessel that is 50 m from the pier?") == []


def test_min_is_a_unit_only_directly_after_a_number():
    # "min" before a number is the abbreviation of minimum: a word of the part and of the row, no unit
    only = make_paper(tables=[table(1, 2, ["Rule"], [row("H-9 Min at least", "13.7 kg")])])
    found = facts(menu_of(only), "figures", "A min 11.2 kg?")
    assert found[0].sentence == (
        "11.2 kg against \"at least 13.7 kg\" (H-9, p. 2, \"H-9 Min at least 13.7 kg\"): does not meet.")
    # directly after a number it is the unit of minutes and no word: the leading "min" decides between two rows
    rows = [row("R-4 Hatch at most", "20 min"), row("R-3 Min hatch at most", "9 min")]
    paper = make_paper(tables=[table(1, 2, ["Rule"], rows)])
    found = facts(menu_of(paper), "figures", "A min hatch of 12 min?")
    assert "R-3" in found[0].sentence and "R-4" not in found[0].sentence
    assert found[0].sentence.startswith("12 min against \"at most 9 min\"")
    # with no leading "min" the first row of equal words stays the one
    assert "R-4" in facts(menu_of(paper), "figures", "A hatch of 12 min?")[0].sentence


def test_a_table_of_words_with_letter_codes_still_splits_at_its_key_column(tmp_path):
    pages = [[line((40, "Table 1. Opening of sites.")), line((40, "Code"), (120, "Text")),
              line((40, "K.Z.R"), (120, "Open on weekdays and")), line((120, "on holidays")),
              line((40, "N.B.F"), (120, "Open all day")), line((40, "P.C.G"), (120, "Closed in winter"))]]
    rows = open_paper(make_source(tmp_path, "k.pdf", layout_pdf(pages)), tmp_path, PaperLimits(), None).tables[0].rows
    assert [(r.label, [c.text for c in r.cells]) for r in rows] == [
        ("K.Z.R", ["Open on weekdays and on holidays"]), ("N.B.F", ["Open all day"]),
        ("P.C.G", ["Closed in winter"])]
