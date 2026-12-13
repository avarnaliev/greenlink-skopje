"""The word lists and limits of the articles family, read once from the settings (articles_*), and the small text
helpers over them. Nothing here knows a paper: every list is general words from the settings."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.articles import passages
from genai_skopje.articles.figures import Number, numbers_in
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.locators import Page, format_locator

MAX_KEYS = 4
_CORE = re.compile(r"[-−]?\d[\d,]*(?:\.\d+)?")
# The characters around a number in which the word next to it is looked for.
_NEAR = 64


@dataclass(frozen=True)
class Words:
    stop: tuple[str, ...]
    units: tuple[str, ...]
    percent: tuple[str, ...]
    complement: tuple[str, ...]
    order: tuple[str, ...]
    order_low: tuple[str, ...]
    order_high: tuple[str, ...]
    thresholds: tuple[tuple[str, tuple[str, ...]], ...]
    row_skip: tuple[str, ...]
    labels: tuple[str, ...]
    minus: tuple[str, ...]
    numbers: tuple[str, ...]
    quantity: tuple[str, ...]
    aliases: tuple[str, ...]
    question_weight: float
    digit_boost: float
    pair_gap: int
    dates: tuple[str, ...]
    months: tuple[str, ...]
    captions: tuple[str, ...]
    join: int
    join_chars: int
    min_words: int
    bm25_b: float
    date_boost: float
    cells_chars: int
    passage_sentences: int
    shares: tuple[str, ...]
    wholes_many: int
    consistent: tuple[str, ...]
    normative: tuple[str, ...]
    consistent_max_count: int
    consistent_max_percents: int
    wholes_max: int
    consistent_show: int
    min_whole: int
    year_first: int
    year_last: int
    threshold_gap: int
    quote_words: int
    pair_facts: int
    row_min_chars: int
    max_number_chars: int
    max_token_chars: int
    passage_min_integer: int
    max_quantities: int
    max_sentence_chars: int

    @staticmethod
    def of(cfg: AnsweringSettings) -> "Words":
        return Words(
            stop=cfg.articles_stop_words, units=cfg.articles_units, percent=cfg.articles_percent_words,
            complement=cfg.articles_complement_words, order=cfg.articles_order_words,
            order_high=cfg.articles_order_high_words,
            order_low=cfg.articles_order_low_words,
            thresholds=(("min", cfg.articles_threshold_min_words), ("max", cfg.articles_threshold_max_words),
                        ("lt", cfg.articles_threshold_lt_words), ("gt", cfg.articles_threshold_gt_words)),
            row_skip=cfg.articles_row_skip_words, labels=cfg.articles_label_words, minus=cfg.articles_minus_words,
            numbers=cfg.articles_number_words, quantity=cfg.articles_quantity_words,
            aliases=cfg.articles_unit_aliases,
            question_weight=cfg.articles_question_weight, digit_boost=cfg.articles_digit_boost,
            pair_gap=cfg.articles_pair_gap, dates=cfg.articles_date_words,
            months=cfg.articles_month_words, captions=cfg.articles_caption_words,
            join=cfg.articles_passage_join,
            join_chars=cfg.articles_join_chars, min_words=cfg.articles_min_words, bm25_b=cfg.articles_bm25_b,
            date_boost=cfg.articles_date_boost,
            cells_chars=cfg.articles_cells_chars, passage_sentences=cfg.articles_passage_sentences,
            shares=cfg.articles_share_words, wholes_many=cfg.articles_wholes_many,
            consistent=cfg.articles_consistent_words, normative=cfg.articles_normative_words,
            consistent_max_count=cfg.articles_consistent_max_count,
            consistent_max_percents=cfg.articles_consistent_max_percents, wholes_max=cfg.articles_wholes_max,
            consistent_show=cfg.articles_consistent_show, min_whole=cfg.articles_min_whole,
            year_first=cfg.articles_year_first, year_last=cfg.articles_year_last,
            threshold_gap=cfg.articles_threshold_gap, quote_words=cfg.articles_quote_words,
            pair_facts=cfg.articles_pair_facts, row_min_chars=cfg.articles_row_min_chars,
            max_number_chars=cfg.articles_max_number_chars, max_token_chars=cfg.articles_max_token_chars,
            passage_min_integer=cfg.articles_passage_min_integer,
            max_quantities=cfg.articles_max_quantities,
            max_sentence_chars=cfg.articles_max_sentence_chars)

    def toks(self, text: str, stop: bool = True) -> list[str]:
        """The word tokens of a text: stop words out (unless asked), number words as digits."""
        return passages.words(text, self.stop if stop else (), self.numbers, self.max_token_chars)

    def canon(self, unit: str | None) -> str:
        """A unit in its short form (metres, meters and metre are m); "" for none."""
        if not unit:
            return ""
        folded = passages.fold(unit)
        return dict(entry.split("=", 1) for entry in self.aliases if "=" in entry).get(folded, folded)

    def threshold_words(self) -> dict[str, tuple[str, ...]]:
        return dict(self.thresholds)


def phrase_at(tokens: list[str], phrase: str) -> int | None:
    """The place in a list of word tokens (passages.words) where the words of a phrase stand in a row, None if nowhere."""
    wanted = passages.words(phrase, ())
    if not wanted:
        return None
    at = -1
    while True:
        try:
            at = tokens.index(wanted[0], at + 1)      # a search in C, then the rest of the phrase
        except ValueError:
            return None
        if tokens[at:at + len(wanted)] == wanted:
            return at


def has_phrase(text: str, phrases: Sequence[str]) -> bool:
    """Whether any phrase of the list stands in the text as whole (lightly stemmed) words in a row."""
    tokens = passages.words(text, ())
    return any(phrase_at(tokens, phrase) is not None for phrase in phrases)


def first_phrase(text: str, phrases: Sequence[str]) -> int | None:
    """The place of the first word of the text that starts any phrase of the list, None if none stands in it."""
    tokens = passages.words(text, ())
    found = [at for at in (phrase_at(tokens, phrase) for phrase in phrases) if at is not None]
    return min(found, default=None)


def bare(number: Number) -> str:
    """The digits of a printed number as written (no percent sign, no unit, no range end)."""
    match = _CORE.match(number.text)
    return match.group(0) if match else number.text


def is_year(number: Number, words: Words) -> bool:
    return (number.unit is None and not number.percent and number.decimals == 0 and number.high is None
            and words.year_first <= number.value <= words.year_last)


def printed_numbers(text: str, words: Words) -> list[Number]:
    """The numbers a text asks about or states: years and the numbers that label something (Table 2, page 5) are not."""
    return list(_printed(text, words))


@lru_cache(maxsize=64)
def _printed(text: str, words: Words) -> tuple[Number, ...]:
    """The numbers of printed_numbers, read once for a text (the same sentence is read for every part)."""
    found = numbers_in(text, words.units, words.percent, words.max_number_chars)
    labels = {passages.fold(word) for word in words.labels}
    minus = {passages.fold(word) for word in words.minus}
    kept = []
    for number in found:
        # Only the word next to the number is read, from a window of the text (linear in the text).
        before = passages.fold(text[max(0, number.start - _NEAR):number.start]).split()
        if before and before[-1].strip(".:,") in labels:
            continue
        after = passages.fold(text[number.end:number.end + _NEAR]).split()
        if after and after[0].strip(".:,") in minus:
            continue
        if is_year(number, words):
            continue
        kept.append(number)
    return tuple(kept)


def without_units(text: str, words: Words) -> str:
    """The text with the unit of every number that has one (the unit stands directly after the number: "9 min") blanked
    out. A unit word anywhere else ("min. width", a leading "min") stays a word."""
    chars = list(text)
    for number in numbers_in(text, words.units, words.percent, words.max_number_chars):
        if number.unit:
            chars[number.end - len(number.unit):number.end] = " " * len(number.unit)
    return "".join(chars)


def page_refs(source_id: str, pages: Sequence[int]) -> tuple[RowRef, ...]:
    """The places of evidence of the given pages (counted from 1; an HTML text has page 0 and no place), once each."""
    return tuple(RowRef(source_id, None, format_locator(Page(page))) for page in dict.fromkeys(pages) if page >= 1)
