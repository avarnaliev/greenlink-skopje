"""Phase 3 of the program's parts (experiment of 29.11.2026), without any model: the op of each part from the
lexicon's phrases in its words and its answer type, the program's proposal first, with one or two alternatives when
they conflict. Invented questions only."""

import pytest

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_parts import ProgramPart, propose_ops

LEXICON = load_lexicon()


@pytest.mark.parametrize(("span", "answer_type", "hint", "options"), [
    ("Is the pool deeper than 3 m?", "yes_no", "", ("COMPARE",)),
    ("How many benches are in the park?", "count", "", ("COUNT",)),
    ("What share of the trees are oaks?", "percentage", "", ("SHARE",)),
    ("By what percentage did the ridership increase?", "percentage", "", ("CHANGE",)),
    ("What percentage of the lamps were replaced, and how did that change?", "percentage", "", ("CHANGE", "SHARE")),
    ("Which ward has the highest tree density?", "text", "", ("MAX",)),
    ("Which wards have the highest and the lowest density?", "text", "MIN", ("MIN",)),
    ("List the wards along the river.", "list", "", ("LIST",)),
    ("What is the total area of the lawns?", "decimal", "", ("SUM",)),
])
def test_one_certain_op(span: str, answer_type: str, hint: str, options: tuple[str, ...]) -> None:
    assert propose_ops(ProgramPart(span, answer_type, hint=hint), LEXICON) == options


@pytest.mark.parametrize(("span", "answer_type", "hint", "options"), [
    # A value of a superlative entity: the type's op first, the entity's superlative only as an alternative.
    ("what are the shares?", "percentage", "MAX", ("SHARE", "MAX")),
    ("how many does it have?", "count", "MAX", ("COUNT", "MAX")),
    # Its own phrase first, the entity's superlative after it.
    ("what is the average age of its fleet?", "decimal", "MAX", ("AVG", "MAX")),
    ("What is the average of the highest readings?", "decimal", "", ("AVG", "MAX")),
    ("What is the highest share of green roofs?", "percentage", "", ("MAX", "SHARE")),
    # "how many" of no count: one of the ops it may name besides a count or a share.
    ("How many square metres does the lawn cover?", "decimal", "", ("SUM", "CHANGE")),
])
def test_conflicting_signals_give_the_program_s_op_first_and_alternatives(
        span: str, answer_type: str, hint: str, options: tuple[str, ...]) -> None:
    assert propose_ops(ProgramPart(span, answer_type, hint=hint, inherited=bool(hint)), LEXICON) == options


# Review 1 of phases 2-3: VALUE by default (no phrase) and a superlative inherited from an entity are no certain op;
# the op is left open for the understanding call to choose.
@pytest.mark.parametrize(("span", "answer_type", "hint"), [
    ("Which ward contains the stadium?", "text", ""),
    ("When did the market open?", "date", ""),
    ("What is the area of the lawn?", "decimal", ""),
    ("what is its area?", "decimal", "MAX"),
])
def test_no_evidence_leaves_the_op_open(span: str, answer_type: str, hint: str) -> None:
    assert propose_ops(ProgramPart(span, answer_type, hint=hint, inherited=bool(hint)), LEXICON) == ()


def test_the_value_of_a_superlative_entity_never_takes_its_superlative_by_itself() -> None:
    from genai_skopje.answering.config import load_answering_settings
    from genai_skopje.answering.program_parts import PartWords, split_candidates

    found = split_candidates("Which ward has the highest population and what is its area?", "", LEXICON,
                             PartWords.from_settings(load_answering_settings()), 3)
    first, second = found.splits[0].parts

    assert propose_ops(first, LEXICON) == ("MAX",)
    assert propose_ops(second, LEXICON) == ()


def test_no_more_than_three_options() -> None:
    found = propose_ops(ProgramPart("What is the total, the average and the highest change of the lowest fees?",
                                    "decimal"), LEXICON)

    assert len(found) == 3 and found[0] == "SUM"
