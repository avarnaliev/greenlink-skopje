"""When a column the model chose agrees with the reading (review 2 of phases 5 and 6, 29.11.2026): the one rule every
role uses, the measure of every op, the entity of a count, a maximum or minimum and a list, a filter's column and a
period's column, in phase 6 and in D4 alike, so a choice never passes a check the program applies to the words.

  (a) when the words name exactly one column, the words win: a choice of another one is ignored;
  (b) the choice settles only words that name none or several columns, and among several it must be one of them;
  (c) the choice shares a word stem with the role's words; a period's column also when the filter's words are only
      date words. A choice that shares none, for words that name no column, is kept only with allow_unshared (the
      setting choose_links_allow_unshared, an owner's decision; off by default);
  (d) what the role adds: a date column for a period, the rate, scale, milli or mega and percentage of a measure.
"""

from collections.abc import Callable, Collection
from dataclasses import dataclass

from genai_skopje.sql.binding import _stems
from genai_skopje.sql.store import ColumnMeta


@dataclass(frozen=True)
class AgreementRules:
    allow_unshared: bool = False
    # The stems of the words that only say "a date" ("date", "year", "when", ...).
    date_stems: frozenset[str] = frozenset()


def date_stems_of(words: Collection[str]) -> frozenset[str]:
    return frozenset(stem for word in words for stem in _stems(word))


def choice_agrees(chosen: ColumnMeta, words: str, found: Collection[str], rules: AgreementRules, *,
                  period: bool = False, check: Callable[[ColumnMeta], bool] | None = None) -> bool:
    """True when `chosen` may stand for the role's `words`, given the columns `found` that the words name."""
    names = {name.lower() for name in found}
    if len(names) == 1:
        return chosen.name.lower() in names
    if names and chosen.name.lower() not in names:
        return False
    word_stems = set(_stems(words))
    shared = bool(word_stems & (set(_stems(chosen.name)) | set(_stems(chosen.original))))
    if period and word_stems and word_stems <= rules.date_stems:
        shared = True
    if not shared and (names or not rules.allow_unshared):
        return False
    return check is None or check(chosen)
