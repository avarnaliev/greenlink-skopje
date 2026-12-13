"""The token estimate of packing (package V2, 16.11.2026). No tokenizer is loaded: a model's tokenizers split numbers
into short runs of digits, so a digit is one token, and any other character 1/chars_per_token of one; token_margin
raises the sum for what the estimate misses."""

import math

from genai_skopje.packing.config import PackingSettings

_DIGITS = frozenset("0123456789")
# A float sum such as 114.99999999999999 is rounded first, so the ceiling never adds a token by itself.
_PLACES = 9


def estimate_tokens(text: str, settings: PackingSettings) -> int:
    digits = sum(char in _DIGITS for char in text)
    estimate = (digits + (len(text) - digits) / settings.chars_per_token) * (1 + settings.token_margin)
    return math.ceil(round(estimate, _PLACES))
