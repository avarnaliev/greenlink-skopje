"""The answer as it goes into the submission (package D2 plan, step 1.5, 16.11.2026): one line without Markdown,
cut at a sentence end within max_answer_chars."""

import re

import pytest

from genai_skopje.answering.postprocess import clean_answer, cut_at_word
from genai_skopje.submission import Answer, render_submission


def test_headings_bold_and_line_breaks_go() -> None:
    assert clean_answer("## Result\nIt is **5** ha.\r\n\n  # Note:\tdraft  ", 600) == "Result It is 5 ha. Note: draft"


def test_a_hash_inside_the_text_stays() -> None:
    assert clean_answer("Zone #3 has 4 trees.", 600) == "Zone #3 has 4 trees."


@pytest.mark.parametrize("text", ["", "  \n\t", "**", "## ", "#\n**\n"])
def test_nothing_but_white_space_and_marks_is_none(text: str) -> None:
    assert clean_answer(text, 600) is None


def test_an_answer_of_exactly_the_limit_stays_whole() -> None:
    text = "One two. Three four"

    assert clean_answer(text, len(text)) == text


def test_one_over_the_limit_is_cut_at_the_last_sentence_end() -> None:
    text = "One two. Three four"

    assert clean_answer(text, len(text) - 1) == "One two."


def test_the_last_sentence_end_within_the_limit_is_taken() -> None:
    assert clean_answer("A. Bc. Def ghi", 6) == "A. Bc."
    assert clean_answer("A! Bc? Def ghi", 7) == "A! Bc?"


def test_a_decimal_point_is_no_sentence_end() -> None:
    assert clean_answer("It is 3.48 ha in total", 9) == "It is"


def test_without_a_sentence_end_the_answer_is_cut_at_a_word_boundary() -> None:
    assert clean_answer("One two three", 9) == "One two"


def test_a_cut_never_leaves_nothing() -> None:
    assert cut_at_word(" abcdef", 4) == " abc"


@pytest.mark.parametrize("text, cleaned", [
    ("**#3** has 4 trees.", "3 has 4 trees."),
    ("#3 is the largest zone, yes.", "3 is the largest zone, yes."),
    ("## ### Total is 5.", "Total is 5."),
    ("# # Total", "Total"),
    ("#Parks grew.", "Parks grew."),
    ("**## Total**\n#2 is the largest.", "Total #2 is the largest."),
    ("#\u00a0Title", "Title"),
    ("\u00a0**#5** ha", "5 ha"),
])
def test_no_answer_starts_with_a_number_sign(text: str, cleaned: str) -> None:
    # Review rounds 1 and 2, 16.11.2026: a leading "#" made render_submission refuse the whole submission; it is
    # deleted, in any form, and nothing is put in its place (the owner's decision of 16.11.2026).
    assert clean_answer(text, 600) == cleaned


HOSTILE = ["#", "# ", "#3", "##3 ha", "**#3**", "# # #", "#\n#\n#x", "**#**#3", "#\u00a0Title", " \t# a\n  ## b",
           "*#*# c", "#\r\n# d", "Total\n# heading", "a\n#b", "####", "#\u20283", "**", "#**#", "x" * 700 + "\n# y",
           "# " + "word " * 200, "#1. A. B.", "\u00a0#5", "#\v\f#7",
           # The reviewer's cases of round 2.
           "#3 is the largest zone, yes.", "**#3** is the largest zone, yes.", "#\u00a0#3, no.", "# Total: 3, yes.",
           "**#**\u00a0#12 trees", "#yes", "# **No** change."]


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _is_subsequence(part: str, whole: str) -> bool:
    rest = iter(whole)
    return all(char in rest for char in part)


@pytest.mark.parametrize("text", HOSTILE)
def test_cleaning_only_deletes(text: str) -> None:
    # The owner's decision of 16.11.2026: post-processing deletes characters and never adds any.
    cleaned = clean_answer(text, 600)

    assert cleaned is None or _is_subsequence(_collapsed(cleaned), _collapsed(text))


_VERDICT = re.compile(r"(yes|no)\b", re.IGNORECASE)
# The original "starts" with a verdict when only white space and marks come before it.
_ORIGINAL_VERDICT = re.compile(r"[\s#*]*(yes|no)\b", re.IGNORECASE)


@pytest.mark.parametrize("text", HOSTILE)
def test_a_verdict_at_the_start_only_comes_from_the_original(text: str) -> None:
    cleaned = clean_answer(text, 600)

    if cleaned is not None and _VERDICT.match(cleaned):
        assert _ORIGINAL_VERDICT.match(text)


@pytest.mark.parametrize("text", HOSTILE)
def test_every_cleaned_answer_renders_into_a_submission(text: str) -> None:
    cleaned = clean_answer(text, 600)

    if cleaned is not None:
        assert not cleaned.startswith("#") and len(cleaned) <= 600
        assert "## q1" in render_submission(["q1"], {"q1": Answer(cleaned, ())})
