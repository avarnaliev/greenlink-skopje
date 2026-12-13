import pytest

from genai_skopje.locators import Line, Lines, Row
from genai_skopje.readers.text import TEXT
from readerfixtures import DEFAULTS, given, settings


def pieces(data: bytes | str, **changes: object) -> list[tuple[object, str]]:
    return [(p.locator, p.text) for p in TEXT.read(given(data), settings(**changes))]


def test_each_paragraph_is_a_piece_with_its_lines() -> None:
    text = "Trees in the city.\nThey are counted.\n\n\nOne line here.\n  \nLast one\nends here.\n"

    assert pieces(text) == [(Lines(1, 2), "Trees in the city.\nThey are counted."), (Line(5), "One line here."),
                            (Lines(7, 8), "Last one\nends here.")]


def test_a_long_paragraph_is_split_by_lines_within_the_limit() -> None:
    # 5 + 1 + 5 = 11 characters fit in 11; the third line starts a new piece.
    assert pieces("aaaaa\nbbbbb\nccccc\nd", max_chunk_chars=11) == [(Lines(1, 2), "aaaaa\nbbbbb"),
                                                                    (Lines(3, 4), "ccccc\nd")]


def test_a_line_longer_than_the_limit_is_split_but_keeps_its_line() -> None:
    assert pieces("first\nabcdefghij\nlast", max_chunk_chars=5) == [
        (Line(1), "first"), (Line(2), "abcde"), (Line(2), "fghij"), (Line(3), "last")]


def test_cr_and_crlf_count_as_line_ends() -> None:
    assert pieces(b"one\r\ntwo\r\rfour\rfive") == [(Lines(1, 2), "one\ntwo"), (Lines(4, 5), "four\nfive")]


@pytest.mark.parametrize("data", ["", "  \n\t\n\n"], ids=["empty", "white-space"])
def test_text_without_words_has_no_pieces(data: str) -> None:
    assert pieces(data) == []


@pytest.mark.parametrize("locator, text", [
    (Line(2), "two"), (Lines(1, 3), "one\ntwo\n"), (Line(3), ""), (Line(5), None), (Lines(3, 5), None),
    (Row(1), None)], ids=["line", "lines", "blank-line", "line-out-of-range", "lines-out-of-range", "other-form"])
def test_resolve_gives_the_text_of_a_place_or_none(locator: object, text: str | None) -> None:
    assert TEXT.resolve(given("one\ntwo\n\nfour"), locator, DEFAULTS) == text


def test_resolve_gives_at_most_the_chunk_limit() -> None:
    assert TEXT.resolve(given("abcdefghij"), Line(1), settings(max_chunk_chars=4)) == "abcd"
    assert TEXT.resolve(given("ab\ncd\nef\ngh"), Lines(1, 4), settings(max_chunk_chars=4)) == "ab\nc"
