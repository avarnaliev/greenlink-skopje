import pytest

from devset import copy_problems, similarity
from genai_skopje.dataset import Question, TrainExample

SHARED = " ".join(f"s{i}" for i in range(1, 10))  # 9 words: 7 trigrams in common


def example(qid: str, text: str, evidence: tuple[str, ...] = ("book.xlsx, sheet Data, cell C2",), context: str = "",
            answer: str = "An answer.") -> TrainExample:
    return TrainExample(Question(qid, "case-e", "buildings_energy", text, context, ("SRC_x",)), answer, evidence)


def too_close(field: str, score: str) -> str:
    return f"dev-001: the {field} is too close to Train question t1 (word-trigram similarity {score}, limit 0.35)."


def words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(1, n + 1))


TRAIN = [example("t1", f"{SHARED} {words('a', 6)}", ("book.xlsx, sheet Data, cell C2",
                                                       "book.xlsx, sheet Data, cell B2"))]


def test_similarity_is_the_jaccard_of_word_trigrams() -> None:
    # 13 and 14 trigrams, 7 shared: 7 / (13 + 14 - 7).
    assert similarity(f"{SHARED} {words('a', 6)}", f"{SHARED} {words('b', 7)}") == 7 / 20
    assert similarity("Same words, SAME case?", "same words same case") == 1.0
    assert similarity("too short", "too short") == 0.0


def test_an_identical_question_is_a_problem() -> None:
    problems = copy_problems([example("dev-001", TRAIN[0].question.question)], TRAIN, 0.35)

    assert problems == [too_close("question", "1.00")]


def test_exactly_at_the_threshold_is_a_problem() -> None:
    problems = copy_problems([example("dev-001", f"{SHARED} {words('b', 7)}")], TRAIN, 0.35)

    assert problems == [too_close("question", "0.35")]


@pytest.mark.parametrize("field", ["context", "answer"])
def test_a_copied_context_or_answer_is_a_problem(field: str) -> None:
    # Review, 15.11.2026: the Train context and answer are Train text too.
    text = "Use the stored values of the workbook and keep every intermediate result unrounded."
    train = [example("t1", "A first question.", ("other.csv, row 1",), **{field: text})]

    assert copy_problems([example("dev-001", "A second question.", **{field: text})], train, 0.35) == \
           [too_close(field, "1.00")]


def test_just_below_the_threshold_is_fine() -> None:
    # 7 / (13 + 15 - 7) = 0.333...
    assert copy_problems([example("dev-001", f"{SHARED} {words('b', 8)}")], TRAIN, 0.35) == []


def test_a_paraphrase_with_the_same_cells_is_a_problem() -> None:
    paraphrase = example("dev-001", "Tell me the growth of regional energy demand between the two years.",
                         (" book.xlsx, sheet Data, cell B2", "BOOK.xlsx,  sheet Data, cell C2"))

    assert copy_problems([paraphrase], TRAIN, 0.35) == ["dev-001 cites the same evidence as Train question t1."]


@pytest.mark.parametrize("train_evidence, ours", [
    (("register.csv, reference=TPO1, made_date and confirmed_date",),
     ("register.csv, reference=TPO1", "register.csv, made_date column", "register.csv, confirmed_date column")),
    (("equal.csv, reference column; trees.gpkg, trees.reference",),
     ("equal.csv, reference column", "trees.gpkg, trees.reference column")),
], ids=["date", "set"])
def test_the_same_evidence_in_another_locator_style_is_a_problem(train_evidence: tuple[str, ...],
                                                                 ours: tuple[str, ...]) -> None:
    # Review, 15.11.2026: our locators are written differently from Train's, so the content is compared.
    train = [example("t1", "Which dates were recorded for the first order?", train_evidence)]

    assert copy_problems([example("dev-001", "A reworded question about the same record.", ours)], train, 0.35) == \
           ["dev-001 cites the same evidence as Train question t1."]


@pytest.mark.parametrize("evidence", [("book.xlsx, sheet Data, cell C2",), ()], ids=["subset", "empty"])
def test_other_evidence_is_fine(evidence: tuple[str, ...]) -> None:
    train = TRAIN + [example("t2", "An unrelated question about trees.", ())]

    assert copy_problems([example("dev-001", "A different question.", evidence)], train, 0.35) == []


def test_our_evidence_may_be_a_superset_of_a_train_example() -> None:
    # Review, 15.11.2026: only support 1 in both directions is a copy; citing more than Train is not.
    train = [example("t1", "A first question.", ("book.xlsx, sheet Data, cell C2",))]
    ours = ("book.xlsx, sheet Data, cell C2", "book.xlsx, sheet Data, cell B2")

    assert copy_problems([example("dev-001", "A second question.", ours)], train, 0.35) == []
