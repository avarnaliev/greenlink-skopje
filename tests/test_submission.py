import os
from pathlib import Path

import pytest

from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import load_manifest, load_test
from genai_skopje.submission import Answer, SubmissionError, check_submission, render_submission, write_submission

IDS = ["q1", "q2"]
SOURCES = {"SRC_a", "SRC_b"}
GOOD = {
    "q1": Answer("It is 3.48 hectares.", ("SRC_b | plan.pdf, page 2 | the zone is 3.48 ha",)),
    "q2": Answer("The data cannot tell.", ()),
}
EXPECTED = (
    "# Submission\n"
    "\n## q1\n\nIt is 3.48 hectares.\n\n### Evidence\n- SRC_b | plan.pdf, page 2 | the zone is 3.48 ha\n"
    "\n## q2\n\nThe data cannot tell.\n\n### Evidence\n\n"
)


# Step 5: writing

def test_the_text_follows_the_sample_format() -> None:
    assert render_submission(IDS, GOOD) == EXPECTED


def test_the_file_is_utf8_without_bom_and_with_lf_endings(tmp_path: Path) -> None:
    path = write_submission(tmp_path / "Submission.md", IDS, GOOD)

    data = path.read_bytes()
    assert data == EXPECTED.encode("utf-8")
    assert b"\r" not in data and not data.startswith(b"\xef\xbb\xbf")


def test_windows_line_breaks_in_an_answer_become_lf() -> None:
    answers = GOOD | {"q2": Answer("Line one.\r\nLine two.", ())}

    assert "Line one.\nLine two." in render_submission(IDS, answers)


def test_a_missing_answer_is_refused() -> None:
    with pytest.raises(SubmissionError, match="missing.*q2"):
        render_submission(IDS, {"q1": GOOD["q1"]})


def test_an_answer_for_an_unknown_question_is_refused() -> None:
    with pytest.raises(SubmissionError, match="unknown.*q9"):
        render_submission(IDS, GOOD | {"q9": GOOD["q1"]})


def test_an_empty_answer_is_refused() -> None:
    with pytest.raises(SubmissionError, match="q2.*empty"):
        render_submission(IDS, GOOD | {"q2": Answer("   ", ())})


@pytest.mark.parametrize("text", ["## q1", "Intro\n### Evidence\nmore", "# Title"])
def test_a_heading_inside_an_answer_is_refused(text: str) -> None:
    with pytest.raises(SubmissionError, match="q2.*heading"):
        render_submission(IDS, GOOD | {"q2": Answer(text, ())})


@pytest.mark.parametrize("item, word", [
    ("", "three parts"), ("no pipes", "three parts"), ("SRC_a | b | c | d", "three parts"), ("SRC_a |  | c", "empty"),
])
def test_writing_refuses_evidence_the_check_would_refuse(item: str, word: str) -> None:
    # The writer and the check must agree, or we could write a file the check rejects (review, 15.11.2026).
    with pytest.raises(SubmissionError, match=f"q2.*{word}"):
        render_submission(IDS, GOOD | {"q2": Answer("x", (item,))})


def test_a_line_break_inside_an_evidence_item_is_refused() -> None:
    with pytest.raises(SubmissionError, match="q2.*evidence"):
        render_submission(IDS, GOOD | {"q2": Answer("x", ("SRC_a | t | a\nb",))})


# Step 6: checking a finished file

def test_a_rendered_submission_passes_the_check() -> None:
    assert check_submission(EXPECTED, IDS, SOURCES) == []


def test_the_title_must_come_first() -> None:
    assert any("title" in p for p in check_submission(EXPECTED.replace("# Submission\n", ""), IDS, SOURCES))


def test_a_missing_question_is_reported() -> None:
    text = EXPECTED.split("\n## q2")[0] + "\n"

    assert any("q2" in p and "missing" in p for p in check_submission(text, IDS, SOURCES))


def test_wrong_order_is_reported() -> None:
    assert any("order" in p for p in check_submission(render_submission(["q2", "q1"], GOOD), IDS, SOURCES))


def test_a_duplicate_question_is_reported() -> None:
    text = EXPECTED + "\n## q2\n\nAgain.\n\n### Evidence\n\n"

    assert any("q2" in p and "more than once" in p for p in check_submission(text, IDS, SOURCES))


def test_an_empty_answer_is_reported() -> None:
    text = EXPECTED.replace("The data cannot tell.", "")

    assert any("q2" in p and "empty" in p for p in check_submission(text, IDS, SOURCES))


def test_a_missing_evidence_heading_is_reported() -> None:
    text = EXPECTED.replace("\n\n### Evidence\n\n", "\n\n")

    assert any("q2" in p and "Evidence" in p for p in check_submission(text, IDS, SOURCES))


@pytest.mark.parametrize("item, word", [
    ("SRC_b | plan.pdf, page 2", "three parts"),
    ("SRC_zzz | plan.pdf, page 2 | claim", "unknown source"),
    ("SRC_b |  | claim", "empty"),
])
def test_a_bad_evidence_item_is_reported(item: str, word: str) -> None:
    text = EXPECTED.replace("SRC_b | plan.pdf, page 2 | the zone is 3.48 ha", item)

    assert any("q1" in p and word in p for p in check_submission(text, IDS, SOURCES))


def test_a_line_under_evidence_that_is_not_a_list_item_is_reported() -> None:
    text = EXPECTED.replace("- SRC_b", "SRC_b")

    assert any("q1" in p and "'- '" in p for p in check_submission(text, IDS, SOURCES))


def test_windows_line_endings_and_a_bom_are_reported() -> None:
    problems = check_submission("﻿" + EXPECTED.replace("\n", "\r\n"), IDS, SOURCES)

    assert any("CRLF" in p for p in problems)
    assert any("BOM" in p for p in problems)


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_rendering_the_placeholders_reproduces_the_sample_submission_exactly() -> None:
    data = Path(os.environ[ENV_VAR])
    ids = [q.id for q in load_test(data, load_manifest(data))]
    placeholders = {qid: Answer("Write your answer here.", ("SOURCE_ID | locator | supported claim",)) for qid in ids}

    # Bytes, not text: read_text would turn CRLF into LF and hide a line-ending difference (review, 15.11.2026).
    assert render_submission(ids, placeholders).encode("utf-8") == (data / "SampleSubmission.md").read_bytes()
