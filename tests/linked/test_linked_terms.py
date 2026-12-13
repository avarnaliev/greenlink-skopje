"""Matching words to codebook labels (F03, step 1): synthetic codebook, generic invented names."""

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.codebook import codebook_from_rows
from genai_skopje.linked.terms import TermMatch, TermSettings, match_terms, term_facts

ROWS = {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["loan", "kind", "1", "Novel"]),
    (3, ["loan", "kind", "2", "Essay or article"]),
    (4, ["loan", "kind", "3", "Poetry"]),
    (5, ["loan", "kind", "4", "Essay"]),
    (6, ["book", "shelf", "1", "Dictionary"]),
    (7, ["book", "shelf", "2", "Rare book in the vault"]),
    (8, ["", "dow", "1", "Monday"]),
    (9, ["book", "shelf", "9", "Not known"]),
    (10, ["loan", "return_state", "1", "X"]),
    (11, ["loan", "return_state", "2", ""]),
]}
BOOK = codebook_from_rows("codes", ROWS)


def pairs(matches):
    return [(m.field, m.code, m.kind) for m in matches]


def test_exact_label_is_the_whole_text_ignoring_case_and_punctuation():
    matches = match_terms("  POETRY! ", BOOK)
    assert pairs(matches) == [("kind", "3", "exact")]
    assert matches[0].table == "loan" and matches[0].label == "Poetry"
    assert matches[0].score == 3.01
    assert matches[0].refs == (RowRef("codes:codes", 4, ""),)


def test_label_as_whole_words_inside_the_text_is_a_phrase_and_longer_labels_come_first():
    matches = match_terms("How many loans were an essay or article last year?", BOOK)
    assert pairs(matches) == [("kind", "2", "phrase"), ("kind", "4", "phrase")]
    assert [m.score for m in matches] == [2.03, 2.01]


def test_a_word_inside_a_longer_word_is_not_a_phrase():
    assert match_terms("Novelty and poetries", BOOK) == []
    assert match_terms("the mondays", BOOK) == []


def test_content_words_of_the_label_in_any_order_are_a_subset_match():
    matches = match_terms("a rare book? no, the book is in the vault", BOOK)
    assert pairs(matches) == [("shelf", "2", "subset")]
    matches = match_terms("vault rare book", BOOK)
    assert pairs(matches) == [("shelf", "2", "subset")]
    assert matches[0].score == 1.05


def test_subset_needs_every_content_word_and_stop_words_alone_do_not_count():
    assert match_terms("the rare book", BOOK) == []
    assert match_terms("a vault", BOOK) == []


def test_most_content_words_first_then_better_kind_then_the_shorter_label():
    text = "dictionary vault rare book essay poetry"
    ordered = match_terms(text, BOOK)
    # "Rare book in the vault" covers 3 content words, the others one each (phrase kind, equal words).
    assert pairs(ordered) == [("shelf", "2", "subset"), ("shelf", "1", "phrase"), ("kind", "3", "phrase"),
                              ("kind", "4", "phrase")]


def test_a_label_of_stop_words_only_covers_nothing_and_the_label_with_the_same_words_comes_first():
    book = codebook_from_rows("c", {"c": [
        (1, ["Table", "Field", "Code", "Label"]),
        (2, ["t", "f", "1", "Other"]), (3, ["t", "f", "2", "Alpha Beta Gamma"]), (4, ["t", "f", "3", "Other Alpha"])]})
    ordered = match_terms("other alpha beta gamma", book)
    assert [m.code for m in ordered] == ["2", "3", "1"]


def test_on_a_tie_of_covered_words_the_shorter_label_wins_whatever_the_kind_rank_is_equal():
    book = codebook_from_rows("c", {"c": [
        (1, ["Table", "Field", "Code", "Label"]),
        (2, ["t", "f", "1", "Red or car"]), (3, ["t", "f", "2", "Red car"]), (4, ["t", "f", "3", "Red or the car"])]})
    ordered = match_terms("car red", book)
    assert [m.code for m in ordered] == ["2", "1", "3"]
    assert [m.code for m in match_terms("a b", codebook_from_rows("c", {"c": [
        (1, ["Table", "Field", "Code", "Label"]), (2, ["t", "f", "1", "A B"]), (3, ["t", "f", "2", "A B or C"])]}))] == ["1"]


def test_tables_given_filter_entries_and_expand_entries_for_every_table():
    text = "monday poetry dictionary"
    only_loan = match_terms(text, BOOK, ["Loan"])
    assert sorted((m.table, m.field, m.code) for m in only_loan) == [("loan", "dow", "1"), ("loan", "kind", "3")]
    both = match_terms("monday", BOOK, ["loan", "reader"])
    assert [(m.table, m.field) for m in both] == [("loan", "dow"), ("reader", "dow")]
    assert [(m.table, m.field) for m in match_terms("monday", BOOK)] == [("", "dow")]


def test_table_name_that_contains_the_codebook_table_matches():
    assert [(m.table, m.code) for m in match_terms("poetry", BOOK, ["loan_log_2020"])] == [("loan_log_2020", "3")]
    assert match_terms("poetry", BOOK, ["reader"]) == []


def test_empty_text_empty_label_and_short_label_give_no_match():
    assert match_terms("", BOOK) == []
    assert match_terms("   ...  ", BOOK) == []
    assert match_terms("x", BOOK) == [TermMatch("loan", "return_state", "1", "X", "exact", 3.01, (RowRef("codes:codes", 10, ""),))]
    assert match_terms("a point x of view", BOOK) == []
    assert match_terms("anything", BOOK, []) == []


def test_limit_and_stop_words_come_from_the_settings():
    text = "novel poetry essay dictionary monday"
    assert len(match_terms(text, BOOK)) == 5
    assert [m.label for m in match_terms(text, BOOK, settings=TermSettings(max_matches=2))] == ["Dictionary", "Monday"]
    assert match_terms(text, BOOK, settings=TermSettings(max_matches=0)) == []
    custom = TermSettings(stop_words=("vault", "in", "the"))
    assert pairs(match_terms("rare book", BOOK, settings=custom)) == [("shelf", "2", "subset")]


def test_same_label_in_two_codebook_rows_is_one_match_and_different_fields_are_two():
    rows = {"a": [(1, ["field", "code", "label"]), (2, ["f", "1", "Red"]), (3, ["f", "1", "red"]),
                  (4, ["g", "1", "Red"])]}
    matches = match_terms("red", codebook_from_rows("c", rows))
    assert [(m.field, m.code) for m in matches] == [("f", "1"), ("g", "1")]


def test_term_facts_say_label_code_field_and_table():
    facts = term_facts(match_terms("monday and poetry", BOOK, ["loan"]))
    assert [(f.topic, f.value, f.note) for f in facts] == [("term", "1", "phrase match"), ("term", "3", "phrase match")]
    assert facts[1].name == 'the text mentions "Poetry", code 3 of field kind of table loan'
    assert facts[0].name == 'the text mentions "Monday", code 1 of field dow of table loan'
    assert facts[1].refs == (RowRef("codes:codes", 4, ""),)
    shared = term_facts(match_terms("monday", BOOK))
    assert shared[0].name == 'the text mentions "Monday", code 1 of field dow of any table'
    assert term_facts([]) == []


def test_term_facts_carry_an_answer_sentence_with_table_field_label_and_code():
    facts = term_facts(match_terms("monday and poetry", BOOK, ["loan"]))
    assert [f.sentence for f in facts] == ["loan.dow = Monday is code 1", "loan.kind = Poetry is code 3"]
    assert term_facts(match_terms("monday", BOOK))[0].sentence == "dow = Monday is code 1"


def test_at_most_max_per_field_candidates_per_table_and_field_best_first():
    rows = {"a": [(1, ["table", "field", "code", "label"])] + [
        (n + 2, ["t", "f", str(n), label]) for n, label in enumerate(
            ["red", "dark red", "very dark red", "dark red wine", "blue"])]}
    book = codebook_from_rows("c", rows)
    text = "very dark red wine blue"
    default = match_terms(text, book)
    assert [m.label for m in default] == ["very dark red", "dark red wine", "dark red"]
    assert [m.label for m in match_terms(text, book, settings=TermSettings(max_per_field=1))] == ["very dark red"]
    assert len(match_terms(text, book, settings=TermSettings(max_per_field=5))) == 5
    assert match_terms(text, book, settings=TermSettings(max_per_field=0)) == []


def test_the_cap_counts_each_field_and_table_on_its_own():
    rows = {"a": [(1, ["table", "field", "code", "label"]), (2, ["t", "f", "1", "red"]), (3, ["t", "g", "1", "red"]),
                  (4, ["u", "f", "1", "red"])]}
    found = match_terms("red", codebook_from_rows("c", rows), settings=TermSettings(max_per_field=1))
    assert [(m.table, m.field) for m in found] == [("t", "f"), ("t", "g"), ("u", "f")]


def test_one_shared_word_of_a_longer_label_is_never_a_candidate():
    assert match_terms("which rare things", BOOK) == []
    assert match_terms("book vault", BOOK) == []


# ---- qualifiers in parentheses, "/" for "or"

QUAL = codebook_from_rows("codes", {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["t", "kind", "1", "Kind North (with extra parts)"]),
    (3, ["t", "kind", "2", "Kind South - older records"]),
    (4, ["t", "kind", "3", "(only a qualifier)"]),
    (5, ["t", "mode", "1", "Alpha or beta (mixed)"]),
    (6, ["t", "mode", "2", "Gamma"]),
]})


def test_words_in_parentheses_are_optional_and_the_label_matches_without_them():
    matches = match_terms("How many rows of kind north were there?", QUAL)
    assert [(m.field, m.code, m.label) for m in matches] == [("kind", "1", "Kind North (with extra parts)")]
    assert matches[0].kind == "phrase"
    assert [(m.code, m.kind) for m in match_terms("Kind North", QUAL)] == [("1", "exact")]
    # The words inside parentheses still count when they are written.
    assert [m.kind for m in match_terms("rows of kind north with extra parts", QUAL)] == ["phrase"]


def test_words_after_a_spaced_dash_are_optional_too():
    assert [(m.code, m.kind) for m in match_terms("rows of kind south", QUAL)] == [("2", "phrase")]


def test_a_label_that_is_only_a_qualifier_stays_whole():
    assert [m.code for m in match_terms("only a qualifier", QUAL)] == ["3"]
    assert match_terms("nothing here", QUAL) == []


def test_a_slash_between_two_label_words_reads_as_or():
    assert [(m.field, m.code) for m in match_terms("rows of alpha/beta", QUAL)] == [("mode", "1")]
    assert [(m.field, m.code) for m in match_terms("rows of alpha or beta", QUAL)] == [("mode", "1")]
    assert match_terms("rows of alpha", QUAL) == []


def test_the_label_that_covers_more_words_still_wins_with_qualifiers():
    book = codebook_from_rows("codes", {"codes": [
        (1, ["Table", "Field", "Code", "Label"]),
        (2, ["t", "kind", "1", "Kind North (x)"]), (3, ["t", "kind", "2", "Kind North big (y)"])]})
    assert [m.code for m in match_terms("kind north big rows", book)] == ["2", "1"]


# ---- K1: labels that must not match on their own

K_ROWS = {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["gear", "band", "1", "3 - 7"]),
    (3, ["gear", "band", "2", "8 - 12"]),
    (4, ["gear", "part", "1", "Other widget"]),
    (5, ["gear", "part", "2", "Rare widget"]),
    (6, ["gear", "make", "1", "Alpha"]),
    (7, ["gear", "make", "2", "Beta"]),
    (8, ["gear", "part", "3", "Not known"]),
]}
K_BOOK = codebook_from_rows("codes", K_ROWS)


def test_a_label_of_numbers_only_never_matches_even_when_the_numbers_are_in_the_text():
    assert match_terms("ages 3-7 and 8 to 12", K_BOOK) == []
    assert match_terms("3 - 7", K_BOOK) == []


def test_a_label_needs_a_word_that_is_no_name_of_a_table_or_column():
    text = "the widget shelf"
    assert [m.code for m in match_terms(text, K_BOOK, names=["widget", "shelf"])] == []
    # Without the names the shared word still matches, as before; a rare word of its own wins.
    assert match_terms("widget", K_BOOK, settings=TermSettings(fallback_words=()))
    assert [m.code for m in match_terms("a rare widget", K_BOOK, names=["widget"])] == ["2"]
    assert match_terms("widgets", K_BOOK, names=["widget"]) == []


def test_a_label_that_starts_with_a_fallback_word_needs_that_word_next_to_the_rest():
    assert [m.code for m in match_terms("a widget", K_BOOK) if m.code == "1"] == []
    assert [m.code for m in match_terms("an other widget", K_BOOK) if m.code == "1"] == ["1"]
    assert [m.code for m in match_terms("other kinds, and one widget far away", K_BOOK) if m.code == "1"] == []
    settings = TermSettings(fallback_words=())
    assert any(m.code == "1" for m in match_terms("a widget", K_BOOK, settings=settings))


def test_a_one_word_label_inside_a_longer_capitalised_name_is_no_match():
    assert match_terms("sold by the Alpha Zeta company", K_BOOK) == []
    assert match_terms("sold by Zeta Alpha", K_BOOK) == []
    assert [m.code for m in match_terms("sold by the alpha zeta company", K_BOOK)] == ["1"]
    assert [m.code for m in match_terms("sold by Alpha", K_BOOK)] == ["1"]
    # A word of a table or column name next to it is no proper name, and a sentence start is no neighbour.
    assert [m.code for m in match_terms("Alpha Makes are sold", K_BOOK, names=["make"])] == ["1"]
    assert [m.code for m in match_terms("Count Alpha", K_BOOK)] == ["1"]
    assert [m.code for m in match_terms("It is Alpha. Zeta is far", K_BOOK)] == ["1"]


# ---- L-A: column words stay distinctive, hyphenated words also count joined

L_BOOK = codebook_from_rows("codes", {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["trip", "mode", "1", "Fuel"]),
    (3, ["trip", "body", "7", "Sidecar"]),
]})


def test_a_label_word_that_is_a_column_name_word_still_matches_when_only_table_names_are_given():
    # "fuel" is the name of a column of the table trip: only the words of TABLE names are no distinctive part.
    assert [m.code for m in match_terms("trips by fuel", L_BOOK, ["trip"], names=["trip"])] == ["1"]
    assert match_terms("trips by fuel", L_BOOK, ["trip"], names=["trip", "fuel"]) == []


def test_a_hyphenated_word_counts_as_its_parts_and_as_the_joined_word():
    assert [m.code for m in match_terms("trips with a side-car", L_BOOK, ["trip"])] == ["7"]
    assert [m.code for m in match_terms("trips with a side car", L_BOOK, ["trip"])] == []
    assert [m.code for m in match_terms("fuel-type trips", L_BOOK, ["trip"])] == ["1"]
