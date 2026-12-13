"""Round 6 rules of the articles family: no fact rather than a wrong one (a question with no sure fact is not recognised),
a linear time on very long words and labels, and very long numbers. Invented papers only."""

import time
from decimal import Decimal

import pytest
from inventedpaper import make_paper, menu_of, open_invented, row, table
from test_articles_provider import pdf_bytes, question, settings, sources_of

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.articles import figures, passages
from genai_skopje.articles import words as words_module
from genai_skopje.articles.cells import Ask
from genai_skopje.articles.figures import Number, numbers_in, thresholds_in
from genai_skopje.articles.paper import Sentence
from genai_skopje.articles.menu import ArticleMenu
from genai_skopje.articles.provider import ArticlesProvider
from genai_skopje.articles.words import Words, printed_numbers
from genai_skopje.families.provider import NotRecognized

WORDS = Words.of(load_answering_settings())
LONG = 200_000


def facts(menu, kind, part):
    return menu.facts_for(kind, part, None, 20)


# ------------------------------------------------------------------------------------------------ the decline

def test_a_question_none_of_whose_parts_has_a_sure_fact_is_not_recognised(tmp_path):
    items = {"SRC_a": ("paper.pdf", pdf_bytes())}
    sources = sources_of(tmp_path, **items)
    provider = ArticlesProvider()

    def codes(text):
        try:
            provider.recognize(question(["SRC_a"], text=text), sources, tmp_path, (), settings())
        except NotRecognized as refused:
            return refused.code
        return "ok"
    # a row named in two tables and no column: no fact, and no number for the passage
    assert codes("What is reported for Upper Ardle?") == "no_sure_facts"
    assert codes("Who wrote it?") == "no_sure_facts"
    # a number that no sentence prints and no computation uses
    assert codes("Did 17 anglers fish at Upper Ardle?") == "no_sure_facts"
    # one part with a sure fact is enough, whatever the others are
    assert codes("What is the roach value of Upper Ardle?") == "ok"
    assert codes("Who wrote it? What did the 6.0% of logbooks show?") == "ok"


def test_the_decline_looks_at_every_part_of_the_question(tmp_path):
    sources = sources_of(tmp_path, SRC_a=("paper.pdf", pdf_bytes()))
    built = ArticlesProvider().recognize(
        question(["SRC_a"], text="Who wrote it? How many of 27 out of 300 weirs?"), sources, tmp_path, (), settings())
    assert isinstance(built, ArticleMenu)
    assert built.sure_kinds("How many of 27 out of 300 weirs?") == ["figures", "passage"]


# ------------------------------------------------------------------------------------------------ cells facts

def test_the_table_fact_is_left_out_when_it_does_not_fit_the_characters_of_a_sentence():
    columns = ["Value", "Another very long column header of this table"]
    paper = make_paper(tables=[table(1, 2, columns, [row("Hightown", "1.5", "2.5")])])
    part = "What is the value at Hightown?"
    assert len(facts(menu_of(paper), "cells", part)) == 2
    short = facts(menu_of(paper, articles_cells_chars=70), "cells", part)
    assert [fact.sentence for fact in short] == ["Table 1 (column Value, p. 2): Hightown 1.5."]


def test_the_words_of_an_order_or_a_complement_in_a_row_name_are_no_ask():
    paper = make_paper(tables=[table(1, 2, ["Share (%)"], [row("Lowest Moor", "30.5"), row("Mill Reach", "40.0")])])
    menu = menu_of(paper)
    found = facts(menu, "cells", "What is the share at Lowest Moor and Mill Reach?")[0].sentence
    assert "order" not in found and "100 minus" not in found
    # the same words outside a row name are
    assert "order from lowest" in facts(menu, "cells", "What is the lowest share at Lowest Moor and Mill Reach?")[0].sentence
    named_in_the_complement = make_paper(tables=[table(1, 2, ["Share (%)"], [row("Excluding Fen", "30.5")])])
    assert "100 minus" not in facts(menu_of(named_in_the_complement), "cells", "What is the share at Excluding Fen?")[
        0].sentence


# ------------------------------------------------------------------------------------------------ linear time

SMALL = 20_000
KINDS = ("cells", "figures", "passage")
ASKED = "What is the catch outside Hightown? Of the 350 logbooks, did 4 of 12 weirs show a pike? Is it at least 3 m?"


def seconds(call, make=lambda: None, repeat: int = 3) -> float:
    """The best of `repeat` timed runs of call(what make() built), the caches of the texts empty before each run."""
    best = float("inf")
    for _ in range(repeat):
        passages._words.cache_clear()
        words_module._printed.cache_clear()
        target = make()
        start = time.perf_counter()
        call(target) if target is not None else call()
        best = min(best, time.perf_counter() - start)
    return best


def assert_linear(step, text_of):
    """step(text) takes at 200 KB less than 15 times what it takes at 20 KB (linear is about 10 times, quadratic about 100
    times), and less than 5 s: a scaling check, which load on the machine does not upset."""
    small_text, large_text = text_of(SMALL), text_of(LONG)
    small = seconds(step, lambda: small_text)
    large = seconds(step, lambda: large_text)
    assert large < 5 and large < 15 * max(small, 0.02), (small, large)


def long_paper(text):
    """The text is a sentence, a column header, a cell and a caption of the paper."""
    return make_paper([(f"{text} the pike swims in the weir.", 1), ("Each site must reach at least 3 m wide.", 2)],
                      [table(1, 2, [text, "Catch"], [row(text, "1", text), row("Hightown", "3", "4")], text)])


def steps():
    """What is done with a text: it is read as numbers, and it is in the paper."""
    found = [lambda t: numbers_in(t, WORDS.units, WORDS.percent, WORDS.max_number_chars), lambda t: printed_numbers(t, WORDS),
             lambda t: passages.words(t, (), (), 64)]
    for kind in KINDS:
        found.append(lambda t, k=kind: menu_of(long_paper(t)).facts_for(k, ASKED, None, 5))
    return found + [lambda t: menu_of(long_paper(t)).sure_kinds(ASKED)]


def part_steps():
    """The text is the end of the part of a question, asked of a paper with a table (so that the columns are looked for)."""
    weights = make_paper([("Some text.", 1)], [table(1, 2, ["Weight (kg)", "Catch"], [row("Hightown", "30.5", "2")])])
    found = [lambda t, k=kind: menu_of(weights).facts_for(k, "What is the weight at Hightown? " + t, None, 5) for kind in KINDS]
    return found + [lambda t: menu_of(weights).sure_kinds("What is the weight at Hightown? " + t)]


def assert_part_linear(step, text_of):
    """Two sizes below the cut of a part (4,000 and 16,000 characters): 4 times the text takes under 8 times the time."""
    small_text, large_text = text_of(4000), text_of(16000)
    small = seconds(step, lambda: small_text)
    large = seconds(step, lambda: large_text)
    assert small < 0.5 and large < 5 and large < 8 * max(small, 0.02), (small, large)


TEXTS = {
    "hyphens": "ab-", "letters": "a", "letters and digits": "a1", "words": "ab ", "decimals": "12.5 ", "pairs": "12 of 40 ",
    "brackets": "[1-2] ", "limits": "at least 3 m ", "intervals": "(95% CI 1.2, 3.4) ", "parentheses": "(", "in": "in ",
    "percent": "5% ", "dashes": "5 - ", "to": "5 to ", "semicolons": "(1; ", "range": "[3 ",
}


def repeated(name: str):
    return lambda n: (TEXTS[name] * (n // len(TEXTS[name]) + 1))[:n]


@pytest.mark.parametrize("name", sorted(TEXTS))
def test_200_kilobytes_of_every_shape_take_linear_time_as_a_part_a_sentence_a_cell_and_a_caption(name):
    for step in steps():
        assert_linear(step, repeated(name))
    for step in part_steps():
        assert_part_linear(step, repeated(name))


@pytest.mark.parametrize("name, text_of", [
    ("spaces after a number", lambda n: "1" + " " * n + "x"),
    ("spaces inside an interval", lambda n: "5 [1" + " " * n + "- 2]"),
    ("spaces and percents", lambda n: "5 [1" + " %" * (n // 2)),
    ("spaces before an interval", lambda n: "5" + " " * n + "[1-2]"),
    ("letters", lambda n: "a" * n), ("letters and a trailing hyphen", lambda n: "a" * n + "-"),
    ("opening parentheses", lambda n: "(" * n), ("opening parentheses and words", lambda n: "(in " * (n // 4)),
])
def test_200_kilobytes_with_spaces_letters_and_parentheses_take_linear_time(name, text_of):
    for step in steps():
        assert_linear(step, text_of)
    for step in part_steps():
        assert_part_linear(step, text_of)
    # the three that took seconds: a part of letters, an interval after spaces, a caption of parentheses
    paper = make_paper(tables=[table(1, 2, ["Weight (kg)", "Catch"], [row("Hightown", "30.5", "2")], "(" * LONG)])
    assert_linear(lambda t: menu_of(make_paper(tables=[table(1, 2, ["Weight (kg)"], [row("Hightown", "30.5")], t)])
                                    ).facts_for("cells", "What is the weight outside Hightown?", None, 5),
                  lambda n: "(" * n + " in " * 50)
    assert facts(menu_of(paper), "cells", "What is the weight at Hightown?")[0].sentence.startswith("Table 1 (column Weight")


def test_a_token_longer_than_the_bound_is_no_word():
    assert WORDS.max_token_chars == 64
    word = "a" * 65
    assert WORDS.toks(f"pike {word} weir") == ["pike", "weir"]
    assert WORDS.toks(f"pike {'a' * 64} weir") == ["pike", "a" * 64, "weir"]
    # a hyphenated word whose joined form is longer than the bound has no joined form
    assert passages.words("ab-cd", (), (), 4) == ["ab", "cd"] and passages.words("ab-cd", (), (), 5) == [
        "ab", "cd", "abcd"]


# ------------------------------------------------------------------------------------------------ long numbers

def test_a_number_is_read_up_to_the_bound_and_skipped_one_character_over():
    at = "1" * 40
    over = "1" * 41
    assert [n.value for n in numbers_in(f"x {at} y", (), (), 40)] == [float(at)]
    assert numbers_in(f"x {over} y", (), (), 40) == []
    # with a comma and a decimal part the whole token counts
    assert numbers_in("x " + "1" * 38 + ".5 y", (), (), 40)[0].decimals == 1 and numbers_in(
        "x " + "1" * 39 + ".5 y", (), (), 40) == []
    # the end of a range and the ends of an interval are numbers of their own
    assert numbers_in(f"x 5 - {at} y", (), (), 40)[0].high == float(at)
    assert numbers_in(f"x 5 - {over} y", (), (), 40)[0].high is None
    assert numbers_in(f"x 5 [1 - {at}] y", (), (), 40)[0].high == float(at)
    assert numbers_in(f"x 5 [{over} - 7] y", (), (), 40)[0].high is None
    assert numbers_in(f"x 5 [1 - {over}] y", (), (), 40)[0].high is None
    # no bound given: a number that is no finite float is skipped, a long one that is finite is read
    assert numbers_in("x " + "9" * 400 + " y", ()) == []
    assert numbers_in("x " + "9" * 300 + " y", ())[0].value == float("9" * 300)
    # the thresholds read the same way
    words = {"min": ("at least",)}
    assert thresholds_in(f"at least {at}", words, (), 3, 40)[0].value == float(at)
    assert thresholds_in(f"at least {over}", words, (), 3, 40) == []


def test_a_long_number_of_a_part_is_a_number_up_to_the_bound_and_never_raises():
    at = "1" + "0" * 39
    over = "1" + "0" * 40
    assert [n.text for n in printed_numbers(f"Is 12 of {at}?", WORDS)] == ["12", at]
    assert [n.text for n in printed_numbers(f"Is 12 of {over}?", WORDS)] == ["12"]
    menu = menu_of(make_paper([("Some text.", 1)]))
    assert facts(menu, "figures", f"What is 12 of {at}?")[0].sentence.startswith("12 of ")
    assert facts(menu, "figures", f"What is 12 of {over}?") == []
    for size in (300, 320, 400, 5000):
        huge = "9" * size
        for part in (f"What is 12 of {huge}?", f"What is {huge}% outside?", f"Is 25 consistent with {huge}% and 12.5%?",
                     f"A time of {huge} minutes?", f"Is it at least {huge}?"):
            assert menu.sure_kinds(part) in ([], ["passage"]), part
            for kind in ("cells", "figures", "passage"):
                menu.facts_for(kind, part, None, 5)


def test_the_decimal_path_rounds_a_number_at_the_bound_and_a_number_over_it_has_no_value():
    at = "12." + "3" * 37
    over = "12." + "3" * 38
    assert len(at) == 40 and len(over) == 41
    for cell, shown in ((at, True), (over, False)):
        paper = make_paper(tables=[table(1, 2, ["Share (%)"], [row("Hightown", cell)])])
        found = facts(menu_of(paper), "cells", "What is the share outside Hightown?")
        assert found[0].sentence.startswith(f"Table 1 (column Share (%), p. 2): Hightown {cell}")
        assert ("100 minus: Hightown 87.66666666666667" in found[0].sentence) is shown
    # the figures themselves: a share of a count in a whole of 40 characters, and the sentence "N (P%) of the W"
    menu = menu_of(make_paper([("Of the 300 weirs, 27 (" + "1" * 40 + "%) had gaps.", 1)]))
    assert facts(menu, "figures", "Which share do the 300 weirs show?")[0].sentence.startswith(
        "27 of 300 is 9.00%; the printed " + "1" * 40 + "% would be about 300 of 300")
    one = menu_of(make_paper([("Of the 300 weirs, " + "1" * 41 + " (11.0%) had gaps.", 1),
                              ("Of the 300 weirs, 27 (" + "1" * 41 + "%) had gaps.", 1)]))
    assert facts(one, "figures", "Which share do the 300 weirs show?") == []
    # a table cell too long to be a number is printed as it is, and is no value
    long_cell = make_paper(tables=[table(1, 2, ["Value"], [row("Hightown", "1" * 41), row("Quay Wharf", "2")])])
    assert "100 minus" not in facts(menu_of(long_cell), "cells", "What is the value outside Hightown and Quay Wharf?")[
        0].sentence


def test_rounding_never_overflows_the_precision_of_the_decimals():
    huge = Decimal("1" * 300 + "." + "5" * 20)
    assert figures.fmt(huge, 2).startswith("1" * 300) and figures.fmt(float("1e300"), 3).endswith(".000")
    assert figures.share(1, 3) == "33.33"
    assert figures.implied_count(Number(12.5, "12.5%", 1, True, None, 0, 0, None, None), 1e300) > 10 ** 298
    assert figures.complement(Number(12.5, "12.5%", 1, True, None, 0, 0, None, None)).text == "87.5%"


def test_the_setting_of_the_bound_is_read_from_the_settings():
    cfg = load_answering_settings()
    assert cfg.articles_max_number_chars == 40 and WORDS.max_number_chars == 40
    smaller = Words.of(type(cfg)(**{**cfg.__dict__, "articles_max_number_chars": 5}))
    assert [n.text for n in printed_numbers("Is 12345 or 123456 right?", smaller)] == ["12345"]


# ------------------------------------------------------------------------------------------------ passage keys

def test_a_citation_or_a_longer_number_in_the_best_sentence_does_not_make_the_passage_sure():
    paper = make_paper([("Pike counts on the weirs are described in earlier work [8].", 1),
                        ("The catch of the second season was 80.5 fish per net.", 2)])
    menu = menu_of(paper)
    for part in ("What is the catch of pike on weir 8?", "How many fish per net were 80 in the second season?"):
        found = facts(menu, "passage", part)
        assert found and all(fact.keys == () for fact in found), part
        assert menu.sure_kinds(part) == [], part


def test_a_sure_passage_is_its_best_sentence_alone_and_has_no_keys_nor_the_sentences_joined_to_it():
    paper = make_paper([("The nets of 40 anglers were checked in May.", 1),
                        ("Another 25 anglers checked nets in June.", 1)])
    found = facts(menu_of(paper, articles_passage_join=2), "passage", "How many of the 40 people checked nets?")
    assert found[0].sentence == "p. 1: The nets of 40 anglers were checked in May."      # nothing joined to it
    assert found[0].keys == ()
    assert found[1].sentence == "p. 1: The nets of 40 anglers were checked in May. Another 25 anglers checked nets in June."
    assert all(fact.keys == () for fact in found[1:])
    # a sentence that only repeats the number of the part has no keys either
    repeat = menu_of(make_paper([("Of 15 days, 12.5% were lost.", 1)]))
    assert "passage" in repeat.sure_kinds("What about 12.5%?")
    assert all(fact.keys == () for fact in facts(repeat, "passage", "What about 12.5%?"))
    # without a number of the part the first fact is the joined group, as before
    plain = facts(menu_of(paper, articles_passage_join=2), "passage", "How many anglers checked nets in May?")
    assert plain[0].sentence == found[1].sentence and plain[0].keys == ()


def test_a_sentence_that_prints_the_number_comes_before_one_that_holds_it_as_a_citation():
    paper = make_paper([("Earlier work [18] studied pike in the weirs.", 1), ("In 18 days pike were seen in May.", 2)])
    menu = menu_of(paper)
    found = facts(menu, "passage", "Were pike seen in 18 days?")
    assert found[0].sentence == "p. 2: In 18 days pike were seen in May." and found[0].keys == ()
    assert [fact.keys for fact in found[1:]] == [()]
    assert "passage" in menu.sure_kinds("Were pike seen in 18 days?")


def test_a_whole_number_of_the_part_makes_a_passage_sure_only_with_a_cue_and_from_the_bound():
    paper = make_paper([("Images of the Skiff 8 were taken on 4 May and 9 June, with 0.55 cover, 12.5% loss, 10 days of "
                         "rain, 1,200 fish and site 25.", 1)])
    menu = menu_of(paper)
    assert WORDS.passage_min_integer == 10
    # a label number, a small number with a unit, and a bare whole number of 10 or more are no cue of quantity
    for part in ("What was seen on Skiff 8?", "What about 9 June?", "What about 9 days?", "What about site 25?",
                 "What about the 10 nets?"):
        assert menu.sure_kinds(part) == [], part
        assert all(fact.keys == () for fact in facts(menu, "passage", part))
    # a decimal, a percent, and a whole number of 10 or more with a unit, a thousands separator or "N of M"
    for part in ("What was the cover of 0.55?", "What was the loss of 12.5%?", "What about the 10 days?",
                 "What about 1,200 fish?", "What about 10 of 12 nets?", "Was it 10 out of 12?"):
        assert "passage" in menu.sure_kinds(part), part
    # the bound is a setting
    low = menu_of(paper, articles_passage_min_integer=8)
    assert "passage" in low.sure_kinds("What was seen in 8 days?")
    assert "passage" not in menu.sure_kinds("What was seen in 8 days?")


# ------------------------------------------------------------------------------------------------ number-heavy text

def test_a_citation_bracket_stays_a_range_only_after_a_number_or_a_unit():
    units = ("m", "minutes")

    def ends(text):
        return [(n.low, n.high) for n in numbers_in(text, units)]
    assert ends("It took 5 [1-2] and 9 m [3-4] and 3 minutes [5-6]") == [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
    # after a word that only ends in a unit, or after a word, the bracket is a citation and no number
    assert ends("The tomm [1-2] and x [7-8] and [9-10]") == []
    # whitespace between the number and the bracket does not matter, and does not cost time
    assert ends("5" + " " * 300 + "[1-2]") == [(1.0, 2.0)]
    assert ends("x" + " " * 300 + "[1-2]") == [] and ends("m" + " " * 300 + "[1-2]") == [(1.0, 2.0)]
    assert numbers_in("5 [1-2]", ())[0].high == 2.0
    # the bracket after a unit counts at any distance from the start of the text
    assert ends("a" * 500 + " 9 minutes [3-4]") == [(3.0, 4.0)]
    assert numbers_in("x [1-2]", ()) == [] and numbers_in("x 7 [1-2]", ("",))[0].high == 2.0


# ------------------------------------------------------------------------------------------------ columns and orders

def test_a_column_label_inside_a_hyphenated_word_names_no_column():
    paper = make_paper(tables=[table(1, 2, ["Mesh", "Weight"], [row("Hightown", "1.4", "2.2")])])
    menu = menu_of(paper)
    found = facts(menu, "cells", "What is the weight at Hightown for fine-mesh nets?")
    assert found[0].sentence == "Table 1 (column Weight, p. 2): Hightown 2.2."
    assert facts(menu, "cells", "What is Hightown for coarse-mesh nets?") == []
    assert facts(menu, "cells", "What is the mesh at Hightown?")[0].sentence == "Table 1 (column Mesh, p. 2): Hightown 1.4."
    # a header word too: "mesh" of "fine-mesh" is no word of the part
    classes = make_paper(tables=[table(1, 2, ["Mesh class", "Weight class"], [row("Hightown", "1.4", "2.2")])])
    assert facts(menu_of(classes), "cells", "What is Hightown for fine-mesh nets?") == []
    assert facts(menu_of(classes), "cells", "What is Hightown for mesh nets?")[0].sentence.startswith(
        "Table 1 (column Mesh class")
    # a hyphenated label is found in its own hyphenated form and with spaces
    run = make_paper(tables=[table(1, 2, ["Spawn-run count", "Other"], [row("Hightown", "1.4", "2.2")])])
    for part in ("What is the spawn-run count at Hightown?", "What is the spawn run count at Hightown?"):
        assert facts(menu_of(run), "cells", part)[0].sentence == "Table 1 (column Spawn-run count, p. 2): Hightown 1.4."
    assert facts(menu_of(run), "cells", "What is Hightown by pre-spawn-run?") == []


def test_a_limit_phrase_is_no_order_word_and_the_first_end_named_starts_the_order(tmp_path):
    menu = menu_of(open_invented(tmp_path))
    first = lambda _menu, kind, part: _menu.facts_for(kind, part, None, 5)[0]      # noqa: E731
    for limit in ("at least 31", "at most 31", "a minimum of 31", "up to 40"):
        fact = first(menu, "cells", f"Is the roach share of Mill Reach {limit}?")
        assert "order from" not in fact.sentence and "against" in fact.sentence, limit
    assert Ask.of("at least 3 and at most 5, the highest first", WORDS).order is True
    pair = "of Mill Reach and Lowest Moor by roach share"
    assert first(menu, "cells", f"Which {pair}, from highest to lowest?").sentence.endswith(
        "order from highest: Mill Reach 33.0, Lowest Moor 16.4.")
    assert first(menu, "cells", f"Which {pair}, from lowest to highest?").sentence.endswith(
        "order from lowest: Lowest Moor 16.4, Mill Reach 33.0.")
    assert first(menu, "cells", f"Which {pair} is the lowest?").sentence.endswith("order from lowest: Lowest Moor 16.4, Mill Reach 33.0.")
    assert first(menu, "cells", f"Rank {pair}.").sentence.endswith("order from highest: Mill Reach 33.0, Lowest Moor 16.4.")


def test_the_number_of_quantities_and_the_length_of_a_sentence_are_settings():
    part = "A mooring line is 3.0 m long and another mooring line is 3.6 m long."
    paper = make_paper([("The mooring line must reach at least 3.4 metres long.", 2),
                        ("A mooring chain must reach at least 3.2 metres long.", 3)])
    assert facts(menu_of(paper), "figures", part)[0].sentence.count("against") == 2
    assert facts(menu_of(paper, articles_max_quantities=1), "figures", part)[0].sentence.count("against") == 1
    # a text longer than the setting is no sentence: it is no limit and no passage
    assert facts(menu_of(paper, articles_max_sentence_chars=20), "figures", part) == []
    assert facts(menu_of(paper, articles_max_sentence_chars=20), "passage", "What about the mooring line?") == []
    assert WORDS.max_quantities == 12 and WORDS.max_sentence_chars == 20000
    # a part longer than the setting is cut
    assert menu_of(paper, articles_max_sentence_chars=60).sure_kinds(part + " x" * 100) == ["figures"]


def test_the_direction_of_an_order_is_decided_by_the_high_and_low_words_only():
    paper = make_paper(tables=[table(1, 2, ["Value"], [row("Alpha", "2.5"), row("Beta", "1.5"), row("Gamma", "3.5")])])
    menu = menu_of(paper)

    def order(part):
        return facts(menu, "cells", part)[0].sentence.split("order from ")[-1]
    names = "of Alpha, Beta and Gamma by value"
    assert order(f"Order {names} from lowest to highest.") == "lowest: Beta 1.5, Alpha 2.5, Gamma 3.5."
    assert order(f"Rank {names} from lowest to highest.") == "lowest: Beta 1.5, Alpha 2.5, Gamma 3.5."
    assert order(f"Order {names} from highest to lowest.") == "highest: Gamma 3.5, Alpha 2.5, Beta 1.5."
    assert order(f"Order {names}, ascending.") == "lowest: Beta 1.5, Alpha 2.5, Gamma 3.5."
    assert order(f"Order {names}, descending.") == "highest: Gamma 3.5, Alpha 2.5, Beta 1.5."
    # a neutral word alone asks an order and keeps the default, highest first
    assert order(f"Order {names}.") == "highest: Gamma 3.5, Alpha 2.5, Beta 1.5."
    assert order(f"Ranked {names}.") == "highest: Gamma 3.5, Alpha 2.5, Beta 1.5."
    assert "order from" not in facts(menu, "cells", f"What is the value {names}?")[0].sentence
    cfg = load_answering_settings()
    assert "order" in cfg.articles_order_words and "highest" in cfg.articles_order_high_words


# ------------------------------------------------------------------------------------------------ the layout and the plan

def test_a_long_line_of_digits_in_a_table_region_takes_linear_time(tmp_path):
    from test_articles_paper import layout_pdf, line, make_source
    from genai_skopje.articles.paper import PaperLimits, open_paper

    def parse(digits, number=0):
        pages = [[line((40, "Table 1. Counts of nets.")), line((40, "Site"), (200, "Count")),
                  line((40, "Hightown"), (200, "5")), line((40, "Quay"), (200, "6")), line((40, "Oak"), (200, "7")),
                  line((40, digits))]]
        return open_paper(make_source(tmp_path, f"d{number}.pdf", layout_pdf(pages)), tmp_path, PaperLimits(), None)
    # (a name per size: the files of the sources are kept by their names)
    sizes = iter(range(10 ** 6))
    assert_linear(lambda n: parse(n, next(sizes)), lambda n: "1" * n)
    assert parse("12").tables[0].rows[0].label == "Hightown"


def test_a_closing_bracket_after_a_run_of_digits_is_found_only_within_the_bound():
    from genai_skopje.articles.paper import _CLOSER
    assert _CLOSER.search("30.9]") and _CLOSER.search("x 1" * 3 + "2,345.6 %]")
    assert _CLOSER.search("1" * 40 + "]") and _CLOSER.search("1" * 41 + "]")      # the last 40 digits close it
    assert _CLOSER.fullmatch("1" * 41 + "]") and _CLOSER.fullmatch("1" * 42 + "]") is None and _CLOSER.search("a]") is None


def test_the_passage_is_ranked_once_for_the_sure_kinds_and_the_facts(monkeypatch):
    from genai_skopje.articles import menu as menu_module
    paper = make_paper([("Of the 12.5% of days, the pool was open.", 1), ("The pool opens in May.", 2)])
    calls = []
    real = menu_module.plan_passage
    monkeypatch.setattr(menu_module, "plan_passage", lambda *args: calls.append(args) or real(*args))
    menu = menu_of(paper)
    part = "What about the 12.5% of days?"
    assert "passage" in menu.sure_kinds(part) and facts(menu, "passage", part)
    assert len(calls) == 1


def test_a_passage_with_no_sentences_to_give_is_not_sure():
    paper = make_paper([("Of the 12.5% of days, the pool was open.", 1)])
    part = "What about the 12.5% of days?"
    assert "passage" in menu_of(paper).sure_kinds(part)
    none = menu_of(paper, articles_passage_sentences=0)
    assert none.sure_kinds(part) == [] and facts(none, "passage", part) == []
