"""Each part of the reading gets the time expressions of its own piece of the question (exp/p4, the owner's design of
29.11.2026): the pieces are those package B2 splits a question into at a question word; a first piece without one is
shared by every part; when the pieces do not match the parts, every part gets every expression. Invented questions."""

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_periods import assign_expressions, read_expressions
from genai_skopje.answering.understanding import Part, Understanding

LEXICON = load_lexicon()
WORDS = load_answering_settings().expected_answer_part_words


def _reading(*ops: str) -> Understanding:
    return Understanding(tuple(Part(op, "benches", "bench") for op in ops), "count")


BENCHES_LAMPS = Understanding((Part("COUNT", "benches", "bench"), Part("COUNT", "lamps", "lamp")), "count")


def _given(question: str, reading: Understanding, words: tuple[str, ...] = WORDS) -> list[tuple[int, list[str], bool]]:
    found = assign_expressions(reading, question, read_expressions(question, LEXICON), words)
    return [(item.part, [expression.text for expression in item.expressions], item.shared) for item in found]


def test_one_part_gets_every_expression_of_the_question() -> None:
    assert _given("How many benches were painted between 2015 and 2019 or after March 2021?", _reading("COUNT")) == [
        (1, ["between 2015 and 2019", "after March 2021"], False)]


def test_each_part_gets_the_expressions_of_its_own_piece() -> None:
    question = "How many benches were painted in 2015, and how many lamps were fixed since 2019?"

    assert _given(question, BENCHES_LAMPS) == [(1, ["in 2015"], False), (2, ["since 2019"], False)]


def test_a_first_piece_without_a_question_word_is_shared_by_every_part() -> None:
    question = "In 2019, how many benches were painted, and how many lamps were fixed in May?"

    assert _given(question, BENCHES_LAMPS) == [(1, ["In 2019"], False), (2, ["In 2019"], False)]


def test_a_piece_without_an_expression_gives_its_part_none() -> None:
    question = "How many benches were painted in 2015, and how many lamps were green?"

    assert _given(question, BENCHES_LAMPS) == [(1, ["in 2015"], False), (2, [], False)]


def test_parts_with_the_same_words_or_without_their_words_in_their_piece_are_shared() -> None:
    question = "How many benches were painted in 2015, and what share of them were green?"

    # "them" names no part, and the first piece holds the words of both (review 2 of exp/p4).
    assert _given(question, _reading("COUNT", "SHARE")) == [(1, ["in 2015"], True), (2, ["in 2015"], True)]


def test_when_the_pieces_do_not_match_the_parts_every_part_gets_every_expression() -> None:
    question = "Were more benches painted in 2015 than in 2019?"

    assert _given(question, _reading("COUNT", "COUNT", "COMPARE")) == [
        (1, ["in 2015", "in 2019"], True), (2, ["in 2015", "in 2019"], True), (3, ["in 2015", "in 2019"], True)]
    # Without part words the question is one piece.
    assert _given("How many benches in 2015, and how many in 2019?", _reading("COUNT", "COUNT"), ()) == [
        (1, ["in 2015", "in 2019"], True), (2, ["in 2015", "in 2019"], True)]


def test_a_question_without_an_expression_gives_every_part_none() -> None:
    assert _given("How many benches are green?", _reading("COUNT")) == [(1, [], False)]


def test_parts_whose_words_stand_in_each_other_s_piece_are_shared() -> None:
    question = "How many benches were painted in 2015, and how many lamps were fixed since 2019?"
    reading = Understanding((Part("COUNT", "lamps", "lamp"), Part("COUNT", "benches", "bench")), "count")

    assert _given(question, reading) == [(1, ["in 2015", "since 2019"], True), (2, ["in 2015", "since 2019"], True)]
