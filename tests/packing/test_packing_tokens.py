"""The token estimate of packing (package V2 plan, step 5, 16.11.2026): a digit is one token, any other character
1/chars_per_token of one, the sum raised by token_margin and rounded up."""

import pytest

from genai_skopje.packing.tokens import estimate_tokens
from packingfixtures import COUNTING, DEFAULTS, settings


@pytest.mark.parametrize("text, tokens", [
    ("1234", 5),          # 4 digits, x1.15 = 4.6
    ("abcdefg", 3),       # 7 / 3.5 = 2, x1.15 = 2.3
    ("4,763", 5),         # 4 digits + 1/3.5, x1.15 = 4.93
    ("", 0),
])
def test_digits_are_one_token_each_and_the_rest_by_characters(text: str, tokens: int) -> None:
    assert estimate_tokens(text, DEFAULTS) == tokens


def test_non_ascii_text_is_counted_by_characters() -> None:
    assert estimate_tokens("Ыйхтеэнсä", COUNTING) == 9
    assert estimate_tokens("Ыйхтеэнсä", DEFAULTS) == estimate_tokens("abcdefghi", DEFAULTS)


def test_a_digit_of_another_script_is_counted_as_a_character() -> None:
    assert estimate_tokens("٣٣٣٣٣٣٣", DEFAULTS) == 3


def test_without_a_margin_the_sum_is_only_rounded_up() -> None:
    assert estimate_tokens("12ab", settings(chars_per_token=4.0)) == 3
    assert estimate_tokens("12345", COUNTING) == 5


def test_a_sum_that_floats_just_above_a_whole_number_is_not_rounded_up() -> None:
    # 150 / 3 x 1.1 is 55 exactly, but 55.00000000000001 in floats (review round 1, 16.11.2026).
    assert estimate_tokens("a" * 150, settings(chars_per_token=3.0, token_margin=0.1)) == 55


def test_the_margin_never_adds_a_token_by_a_rounding_error() -> None:
    # 100 digits x 1.15 is 114.99999999999999 or 115.00000000000001 in floats; the answer is 115.
    assert estimate_tokens("1" * 100, DEFAULTS) == 115


@pytest.mark.parametrize("chars_per_token, tokens", [(1e9, 2), (2.5e9, 1)])
def test_the_sum_is_rounded_to_9_places_before_it_is_rounded_up(chars_per_token: float, tokens: int) -> None:
    # Review round 6, 16.11.2026: a digit and one other character. 1e-9 of a token is a part of one and counts;
    # 4e-10 is float noise, as in 114.99999999999999, and does not.
    assert estimate_tokens("1a", settings(chars_per_token=chars_per_token)) == tokens
