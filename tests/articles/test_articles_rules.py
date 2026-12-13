"""The general rules of the articles family added after the first measurement: end matter, tokens, the question beside the
part, column and table choice, codes of rows, wholes on the next page, shares with quoted percents, requirements with unit
aliases, and the figures a part asks. Invented papers only."""

from dataclasses import replace

from inventedpaper import make_paper, menu_of, row, table
from test_articles_paper import layout_pdf, make_source, prose

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.articles import passages
from genai_skopje.articles.cells import named_rows, named_tables
from genai_skopje.articles.paper import PaperLimits, open_paper
from genai_skopje.articles.words import Words

WORDS = Words.of(load_answering_settings())


def facts(menu, kind, part, limit=20):
    return menu.facts_for(kind, part, None, limit)


def open_pages(tmp_path, pages, name="a.pdf", **limits):
    return open_paper(make_source(tmp_path, name, layout_pdf(pages)), tmp_path, PaperLimits(**limits), None)


# ------------------------------------------------------------------------------------------------ A1 end matter

def test_the_references_and_what_follows_are_cut_and_reference_like_sentences_dropped(tmp_path):
    pages = [[*prose("Published: 12 January 2030", "Visitors rose in the third year.",
                     "The text is at https://example.org/data and goes on.",
                     "A second trial gave 4 results (doi 10.1234/abcd.5678).", "Visitors rose again."),
              ],
             [*prose("Some more text of the paper is here.", "It ends here.", "References",
                     "Moreau A, Duval B, et al. A title of a work. J Test 2042;71:312-9.", "Another entry.")],
             [*prose("Supplement text after the references.")]]
    paper = open_pages(tmp_path, pages, end_headings=("references",))
    texts = [item.text for item in paper.sentences]
    assert texts[:2] == ["Published: 12 January 2030", "Visitors rose in the third year."]
    assert "Visitors rose again." in texts and "It ends here." in texts
    assert all("example.org" not in t and "10.1234" not in t for t in texts)
    assert not any(t in ("References", "Another entry.", "Supplement text after the references.") for t in texts)
    assert not any("312" in t for t in texts)
    # the front line is kept although the running footer starts with the same word and date
    assert "Published: 12 January 2030" in texts


def test_a_heading_in_the_first_third_is_no_end_and_numbered_headings_count(tmp_path):
    pages = [[*prose("References", "A first sentence about things.", "A second one.", "A third.", "A fourth.",
                     "A fifth.", "7. References", "Entry one.")]]
    texts = [item.text for item in open_pages(tmp_path, pages, end_headings=("references",)).sentences]
    assert "References" in texts and "A fifth." in texts and "Entry one." not in texts
    assert "7. References" not in texts
    # without the heading in the limits nothing is cut
    kept = [item.text for item in open_pages(tmp_path, pages, name="b.pdf", end_headings=()).sentences]
    assert any("Entry one." in text for text in kept)


def test_reference_patterns_in_an_html_text(tmp_path):
    html = (b"<main><p>First point is made here. Second point is made here. Third point is made here.</p>"
            b"<p>Fourth point. See www.example.org for more. PMID 123456 is cited.</p><h2>Bibliography</h2>"
            b"<p>Entry.</p></main>")
    paper = open_paper(make_source(tmp_path, "a.html", html), tmp_path,
                       PaperLimits(end_headings=("references", "bibliography")), None)
    assert [item.text for item in paper.sentences] == [
        "First point is made here.", "Second point is made here.", "Third point is made here.", "Fourth point.",
        "See for more."]


# ------------------------------------------------------------------------------------------------ B tokens and ranking

def test_hyphenated_words_keep_their_parts_and_the_joined_form_and_number_words_are_digits():
    words = passages.words("A reed-pool route, two-day trip", (), ())
    assert words[:6] == ["a", "reed", "pool", "rout", "two", "day"] and "reedpool" in words and "twoday" in words
    numbers = load_answering_settings().articles_number_words
    assert passages.words("two day", (), numbers) == passages.words("2-day", (), numbers)[:2] == ["2", "day"]
    assert passages.words("Seven boats", (), numbers) == ["7", "boat"]
    assert passages.words("two day", (), ()) == ["two", "day"]
    assert passages.words("reed-pool", ("reedpool",), ()) == ["reed", "pool"]
    assert WORDS.toks("reed-pool TWO day") == ["reed", "pool", "2", "day", "reedpool"]
    # a token longer than the bound is no word, a joined word neither
    assert passages.words("short averyveryverylongtoken tiny-averyveryverylongtoken", (), (), 10) == ["short", "tiny"]


def test_the_rest_of_the_question_adds_to_the_part_by_its_weight():
    sentences = [make_paper([("Wood logs burn well.", 1), ("Stone walls stand firm.", 2)]).sentences][0]
    only_part = passages.best_sentences("Are those logs?", sentences, (), 5)
    assert [s.text for s, _ in only_part] == ["Wood logs burn well."]
    both = passages.best_sentences("Are those logs?", sentences, (), 5, "Which walls are stone?", 0.3)
    assert [s.text for s, _ in both] == ["Wood logs burn well.", "Stone walls stand firm."]
    assert both[0][1] > both[1][1] > 0
    # a weight of 0 ignores the rest; words the part has are not counted twice
    assert passages.best_sentences("Are those logs?", sentences, (), 5, "Which walls?", 0.0) == only_part
    same = passages.best_sentences("Are those logs?", sentences, (), 5, "logs logs", 0.9)
    assert same == only_part
    # no words at all in the part, but in the question
    assert [s.text for s, _ in passages.best_sentences("Why?", sentences, ("why",), 5, "stone", 0.5)] == [
        "Stone walls stand firm."]


def test_a_later_part_finds_the_sentences_of_the_whole_question():
    paper = make_paper([("The ramp is steep at the east gate.", 1), ("The lift is wide.", 2)])
    question = "Where is the ramp? Are those wide?"
    settings = replace(load_answering_settings(), articles_min_words=1, articles_passage_join=0)
    menu = type(menu_of(paper))(paper, question, settings, paper.source)
    found = [fact.sentence for fact in menu.facts_for("passage", "Are those wide?", None, 5)]
    assert found == ["p. 2: The lift is wide.", "p. 1: The ramp is steep at the east gate."]
    alone = menu_of(paper)
    assert [fact.sentence for fact in alone.facts_for("passage", "Are those wide?", None, 5)] == [
        "p. 2: The lift is wide."]


def test_a_part_that_asks_a_quantity_prefers_sentences_with_a_digit():
    paper = make_paper([("Pool open, pool open.", 1), ("The pool opens at 7.", 2)])

    def order(part, **settings):
        return [f.sentence for f in facts(menu_of(paper, **settings), "passage", part)]
    assert order("When is the pool open?", articles_digit_boost=0.0)[0] == "p. 1: Pool open, pool open."
    assert order("When is the pool open?", articles_digit_boost=100.0)[0] == "p. 2: The pool opens at 7."
    # no word of quantity in the part: no boost
    assert order("Is the pool open?", articles_digit_boost=100.0)[0] == "p. 1: Pool open, pool open."


def test_the_passage_gives_up_to_the_limit_asked():
    paper = make_paper([(f"The pool opened on day {i}.", 1) for i in range(1, 12)])
    menu = menu_of(paper)
    assert len(menu.facts_for("passage", "When did the pool open?", None, 5)) == 5
    assert len(menu.facts_for("passage", "When did the pool open?", None, 16)) == 8
    assert len(menu_of(paper, articles_passage_sentences=10).facts_for("passage", "pool open", None, 16)) == 10


# ------------------------------------------------------------------------------------------------ C cells

def test_a_column_whose_whole_label_the_part_writes_wins_with_hyphens_and_spaces():
    columns = ["Net mesh small", "Net mesh large", "Rod day trips"]
    paper = make_paper(tables=[table(1, 3, columns, [row("Hightown", "1.5", "2.5", "3.5")])])
    menu = menu_of(paper)
    assert facts(menu, "cells", "What is Hightown for net-mesh-large?")[0].sentence == (
        "Table 1 (column Net mesh large, p. 3): Hightown 2.5.")
    assert facts(menu, "cells", "What is Hightown for Rod Day Trips?")[0].sentence == (
        "Table 1 (column Rod day trips, p. 3): Hightown 3.5.")
    # the columns of one table that are all asked, in the order of the table
    assert facts(menu, "cells", "Hightown in rod day trips and net mesh small?")[0].sentence == (
        "Table 1 (column Net mesh small, p. 3): Hightown 1.5. Table 1 (column Rod day trips, p. 3): Hightown 3.5.")
    # only a part of the label is no whole label, and the words every column has name no column
    assert facts(menu, "cells", "What is Hightown for net mesh?") == []


def test_header_words_ignore_numbers_and_words_every_column_has():
    columns = ["Lure size 1", "Lure size 2", "Lure size 3"]
    paper = make_paper(tables=[table(1, 3, columns, [row("Hightown", "1.5", "2.5", "3.5")])])
    menu = menu_of(paper)
    # "2-day" gives the number 2 and "size" is a word every column has: no column is named by them
    assert facts(menu, "cells", "What is the size at Hightown within 2-day?") == []
    # a word of one header only discriminates
    paper = make_paper(tables=[table(1, 3, ["Weir angling", "Boat angling"], [row("Hightown", "1.5", "2.5")])])
    assert facts(menu_of(paper), "cells", "What is the angling by weir at Hightown?")[0].sentence == (
        "Table 1 (column Weir angling, p. 3): Hightown 1.5.")


def test_two_tables_with_the_named_row_and_column_give_no_fact_and_the_caption_does_not_choose():
    boats = table(1, 2, ["Value"], [row("Hightown", "1")], "Boat counts by district")
    nets = table(2, 3, ["Value"], [row("Hightown", "2")], "Net counts by district")
    paper = make_paper(tables=[boats, nets])
    menu = menu_of(paper)
    assert facts(menu, "cells", "What are the net counts value at Hightown?") == []
    assert menu.sure_kinds("What are the net counts value at Hightown?") == []
    # a column only one of them has makes the table
    other = table(2, 3, ["Weight"], [row("Hightown", "2")], "Net counts by district")
    found = facts(menu_of(make_paper(tables=[boats, other])), "cells", "What is the weight at Hightown?")
    assert found[0].sentence == "Table 2 (column Weight, p. 3): Hightown 2."
    # the tables with a named row are listed in the order of the paper, with their rows
    assert [item.table.number for item in named_tables(paper, "Hightown", WORDS)] == [1, 2]
    wide = table(3, 4, ["Value"], [row("Hightown", "3"), row("Quay Wharf", "4")], "Other")
    assert [len(item.rows) for item in named_tables(make_paper(tables=[boats, wide]), "Hightown and Quay Wharf",
                                                    WORDS)] == [1, 2]


def test_rows_with_a_leading_code_are_named_by_their_text_and_by_their_code():
    rows = [row("1.2.1 Hall Count", "5"), row("XY.4 Roof area", "6"), row("S.1", "7"), row("2.10 Annex", "8")]
    found = table(1, 2, ["Value"], rows)

    def named(part):
        return [r.label for r in named_rows(found, part, WORDS)]
    assert named("the hall count?") == ["1.2.1 Hall Count"]
    assert named("what is 1.2.1?") == ["1.2.1 Hall Count"]
    assert named("what is 1.2.10?") == []
    assert named("what is 1.2.1.") == ["1.2.1 Hall Count"]
    assert named("the roof area, or xy.4, or s.1") == ["XY.4 Roof area", "S.1"]
    assert named("the code 2.1 is not there") == []
    assert named("annex 2.10") == ["2.10 Annex"]
    # a code is not matched inside a longer token
    assert named("the pxy.4 thing") == []


def test_cells_that_are_not_numbers_are_printed_and_empty_ones_are_not():
    paper = make_paper(tables=[table(1, 2, ["Year", "Note", "Blank"], [row("Hightown", "2044", "open", "")])])
    found = facts(menu_of(paper), "cells", "What are the year and the note at Hightown?")
    assert found[0].sentence == ("Table 1 (column Year, p. 2): Hightown 2044. Table 1 (column Note, p. 2): "
                                 "Hightown open.")
    assert found[1].sentence == "Table 1 (p. 2): Hightown: Year 2044; Note open."


def test_a_part_that_says_not_or_without_gets_no_complement():
    paper = make_paper(tables=[table(1, 2, ["Share (%)"], [row("Hightown", "30.5")])])
    menu = menu_of(paper)
    for part in ("Do not take the share at Hightown as final.", "The share without Hightown?"):
        assert "100 minus" not in facts(menu, "cells", part)[0].sentence
    assert "100 minus: Hightown 69.5" in facts(menu, "cells", "The share outside Hightown?")[0].sentence
    # words that are no complement: "excluding" made a complement over every row of a part
    for part in ("The share remaining beside Hightown?", "The share excluding Hightown?"):
        assert "100 minus" not in facts(menu, "cells", part)[0].sentence
    assert "100 minus: Hightown 69.5" in facts(menu, "cells", "What is 100 minus the share at Hightown?")[0].sentence


# ------------------------------------------------------------------------------------------------ D figures

def window_paper(fillers, whole_page=2):
    sentences = [("Of the respondents 7.0% agreed.", 2), ("Among older ones 17.5% agreed.", 2)]
    sentences += [(f"Filler {chr(97 + n % 26)}{chr(97 + n // 26)} stands here.", 2) for n in range(fillers)]
    return make_paper(sentences + [("There were 300 respondents and 120 older ones.", whole_page),
                                   ("Far away there were 5000 things.", 6)])


def test_wholes_come_from_the_sentences_of_the_page_of_the_percents():
    part = "Do 7.0% and 17.5% fit one count?"
    for fillers in (0, 1, 30):                 # however far on the page
        found = facts(menu_of(window_paper(fillers)), "figures", part)[0]
        assert found.sentence == "21 fits both: 21/300 = 7.0%, 21/120 = 17.5%."
        assert found.keys == ("21", "300", "120")
    # the next page is another page
    assert [f for f in facts(menu_of(window_paper(0, whole_page=3)), "figures", part) if "fits" in f.sentence] == []
    # an HTML text has one page: the sentences of the text
    html = make_paper([("Of the respondents 7.0% agreed.", 0), ("Among older ones 17.5% agreed.", 0),
                       ("There were 300 respondents and 120 older ones.", 0)])
    assert facts(menu_of(html), "figures", part)[0].sentence.startswith("21 fits both")
    # a whole that stands only in the part is used too
    only = [("Of the respondents 7.0% agreed.", 2), ("Among older ones 17.5% agreed.", 2)]
    assert facts(menu_of(make_paper(only)), "figures", "Of 300 and 120 people, do 7.0% and 17.5% fit one count?")[
        0].sentence == "21 fits both: 21/300 = 7.0%, 21/120 = 17.5%."


def test_the_consistency_of_percents_is_tried_only_for_a_word_of_consistency():
    paper = window_paper(1)
    assert facts(menu_of(paper), "figures", "What about 7.0% and 17.5%?") == []
    for word in ("consistent", "fit", "fits", "match", "matches"):
        found = facts(menu_of(paper), "figures", f"Are 7.0% and 17.5% {word}?")
        assert found and found[0].sentence.startswith("21 fits both"), word
    assert facts(menu_of(paper, articles_consistent_words=("agree",)), "figures",
                 "Do 7.0% and 17.5% agree?")[0].sentence.startswith("21 fits both")
    assert facts(menu_of(paper, articles_consistent_words=("agree",)), "figures", "Do 7.0% and 17.5% fit?") == []


def test_the_wholes_tried_are_limited_by_their_settings(monkeypatch):
    from genai_skopje.articles import quantities as quantities_module
    seen = []

    def fake(percents, wholes, max_count):
        seen.append(list(wholes))
        return []
    monkeypatch.setattr(quantities_module.figures, "consistent_counts", fake)
    paper = make_paper([("Of the 20 members, 7.0% left. Others were 31, 41, 51, 61, 71, 81, 91.", 1),
                        ("Of the 25 guests, 17.5% left and 50.0% stayed.", 1)])
    two = "Do 7.0% and 17.5% fit?"
    three = "Do 7.0%, 17.5% and 50.0% fit?"
    for limit in (3, 4):
        facts(menu_of(paper, articles_wholes_max=limit), "figures", two)
        assert len(seen[-1]) == limit
        facts(menu_of(paper, articles_wholes_many=limit), "figures", three)
        assert len(seen[-1]) == limit
    assert seen[-1] == [20.0, 31.0, 41.0, 51.0]


def test_a_count_with_a_quoted_percent_of_a_total_gets_its_share_and_the_implied_count():
    menu = menu_of(make_paper([("Some text.", 1)]))
    for quote in ("“10.5%”", '"10.5%"', "10.5%"):
        fact = facts(menu, "figures", f"Of 4 items, {quote} of the 40 total were red?")[0]
        assert fact.sentence == "4 of 40 is 10.00%; the printed 10.5% would be about 4 of 40."
        assert fact.keys == ("10.00", "4", "40")
    # a percent between the counts allows more words; without one the gap is the short one
    assert facts(menu, "figures", "Of 5 items that were all red and shiny, of the 40 total?") == []
    far = "Of 4 items that were red, the 10.5% of the 40 total?"
    assert facts(menu, "figures", far)[0].sentence.startswith("4 of 40 is 10.00%")


def test_requirements_with_unit_aliases_in_one_fact_with_the_requirement_id():
    paper = make_paper([("Each plant bench must reach at least 1.43 metres deep.", 4),
                        ("A watering round must take at most 12 minutes.", 5)],
                       [table(1, 6, ["Rule"], [row("Z-4 Gap between pots, at most.", "0.47 m")])])
    menu = menu_of(paper)
    one = facts(menu, "figures", "The plant bench is 1.16 m deep.")[0]
    assert one.sentence == ("1.16 m against \"at least 1.43 metres\" (p. 4, \"Each plant bench must reach at least 1.43 "
                            "...\"): does not meet.")
    assert one.keys == ("1.43",)
    two = facts(menu, "figures", "The plant bench is 1.77 m deep and a watering round takes 15 minutes.")
    assert len(two) == 1
    assert two[0].sentence == (
        "1.77 m against \"at least 1.43 metres\" (p. 4, \"Each plant bench must reach at least 1.43 ...\"): meets; "
        "15 minutes against \"at most 12 minutes\" (p. 5, \"A watering round must take at most 12 ...\"): does not meet.")
    assert two[0].keys == ("1.43", "12") and [ref.field for ref in two[0].refs] == ["page 4", "page 5"]
    row_fact = facts(menu, "figures", "The gap between pots is 0.58 m.")[0]
    assert row_fact.sentence == ("0.58 m against \"at most 0.47 m\" (Z-4, p. 6, "
                                 "\"Z-4 Gap between pots, at most 0.47 m\"): does not meet.")
    assert row_fact.keys == ("0.47",)
    assert [ref.field for ref in row_fact.refs] == ["page 6"]
    # the unit must be the same one: a length in km is not checked against metres
    assert facts(menu, "figures", "The plant bench is 1.77 km deep.") == []
    assert Words.of(load_answering_settings()).canon("Meters") == "m" and WORDS.canon(None) == ""


def test_a_limit_comes_from_a_normative_sentence_or_a_coded_row_only():
    for word in ("must", "should", "shall", "is required to", "need to", "has to"):
        paper = make_paper([(f"A plant bench {word} reach at least 1.43 metres deep.", 1)])
        assert facts(menu_of(paper), "figures", "A plant bench of 1.16 m?")[0].sentence.endswith("does not meet."), word
    # what was observed is no limit, and "min" in a header is a unit, not a threshold
    seen = make_paper([("Fewer than 10 minutes were observed for a plant bench of 0.5 m.", 1)],
                      [table(1, 2, ["Time"], [row("Q-7 Mean time (min)", "13.5"), row("Z-1 Bench depth", "1.43 m")])])
    assert facts(menu_of(seen), "figures", "A plant bench of 1.16 m and a time of 14 minutes?") == []
    # a coded row with a limit phrase is one
    coded = make_paper(tables=[table(1, 2, ["Time"], [row("Q-7 Time at most", "13.5 minutes")])])
    assert facts(menu_of(coded), "figures", "A time of 16 minutes?")[0].sentence.endswith("does not meet.")


# ------------------------------------------------------------------------------------------------ E sure kinds

def test_sure_kinds_figures_only_when_a_figure_is_computed():
    paper = make_paper([("Of 10.5% said yes in the third wave.", 1), ("A ramp must be at most 3 m long.", 1)])
    menu = menu_of(paper)
    assert menu.sure_kinds("What happened in 2031?") == []
    assert menu.sure_kinds("What is a 95% interval?") == []
    # a number of the part that the best sentence holds: the passage is sure, no figure is computed
    assert menu.sure_kinds("What about 10.5% of them?") == ["passage"]
    assert menu.sure_kinds("Is a ramp of 2 m fine?") == ["figures"]
    assert menu.sure_kinds("Did 5 of the 40 say yes?") == ["figures"]
    for part in ("Is it longer than the other?", "Do the shares add up?", "What is the total?", "Who wrote it?"):
        assert menu.sure_kinds(part) == [], part


def test_front_page_fields_are_sentences_of_their_own_and_links_are_cut_out(tmp_path):
    pages = [[*prose("Received: 3 March 2031", "Accepted: 19 June 2031", "Published: 8 July 2031",
                     "Citation: Stone P (2031) Lichen on walls. Quarterly Notes 4(2): z771. https://doi.org/10.9999/q.771",
                     "See https://example.org/a.", "Copyright: 2031 Stone. Data are at https://doi.org/10.9999/d.2.",
                     "More at https://example.org/b.")]]
    texts = [item.text for item in open_pages(tmp_path, pages).sentences]
    assert texts[1:8] == ["Received: 3 March 2031", "Accepted: 19 June 2031", "Published: 8 July 2031",
                          "Citation: Stone P (2031) Lichen on walls.", "Quarterly Notes 4(2): z771. See",
                          "Copyright: 2031 Stone.", "Data are at"]
    # a sentence with fewer than three words left once its link is cut out is dropped
    assert not any(text.startswith("More at") for text in texts)
