"""Short fact sentences of the linked family (2.12.2026): see `short_fact`.

In the program and select answer modes the answer of a part is the sentence of its first fact, so a long sentence of
computation is a long answer. `short_fact` cuts a sentence to its leading statement; the value and the keys of the fact
are not touched.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from genai_skopje.gtfs.facts import Fact, _text

SEPARATOR = "; "
_TRAILING = " \t\r\n.;,!?"
_OPENING = frozenset(" \t\r\n([=")
# The same number written a second way in a group ("(0.4, i.e. 40.0%)"): the last thing to go when the cap is over.
_AGAIN = re.compile(r", i\.e\. [^()]*(?=\))")


@dataclass(frozen=True)
class _Unit:
    """A clause of the sentence: its characters `start` to `end` (not the separator after it) and its sentence."""
    start: int
    end: int
    sentence: int


def _closing(text: str, start: int) -> int | None:
    """The index of the quote that closes the one opened at `start` (a quote opens after a space, a bracket or an
    equals sign and closes before a space, a punctuation mark or the end), else None: it is then no quote."""
    quote = text[start]
    if start + 1 >= len(text) or text[start + 1].isspace() or (start and text[start - 1] not in _OPENING):
        return None
    for i in range(start + 1, len(text)):
        if text[i] == quote and (i + 1 == len(text) or not text[i + 1].isalnum()):
            return i
    return None


def _scan(text: str) -> tuple[list[tuple[int, int]], list[int]]:
    """The groups in round brackets at depth 1 (start, index of the closing bracket) and the indexes of the characters
    that end a sentence (a full stop, ! or ? and then a space) or a clause (a semicolon and then a space), outside quotes
    and brackets: a label in quotes and a number such as 3.5 are never cut."""
    groups: list[tuple[int, int]] = []
    ends: list[int] = []
    depth, opened, i = 0, 0, 0
    while i < len(text):
        char = text[i]
        if char in "'\"":
            closed = _closing(text, i)
            if closed is not None:
                i = closed + 1
                continue
        elif char == "(":
            if depth == 0:
                opened = i
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if depth == 0:
                groups.append((opened, i))
        elif depth == 0 and char in ".!?;" and i + 1 < len(text) and text[i + 1].isspace():
            ends.append(i)
        i += 1
    return groups, ends


def _units(text: str, ends: list[int]) -> list[_Unit]:
    units, start, sentence = [], 0, 0
    for end in [*ends, len(text)]:
        if text[start:end].strip():
            units.append(_Unit(start, end, sentence))
        if end < len(text) and text[end] != ";":
            sentence += 1
        start = end + 1
    return units


def _whole(text: str) -> re.Pattern[str]:
    """`text` as a whole number or word: never inside a longer number (4 in 14 or in 0.4)."""
    return re.compile(rf"(?<![\w.]){re.escape(text)}(?!\w)(?!\.\d)")


def _lead(sentence: str, units: list[_Unit], value: object) -> list[_Unit]:
    """The units of the leading statement: the clause that holds the value (the whole sentence when the value runs over
    its clauses), else the whole first sentence (the value is then not written in it as it is)."""
    shown = "" if value is None else _text(value).strip()
    found = None
    if shown:
        groups, _ = _scan(sentence)
        # Not in a code ("(code 2)"); a place outside the groups before one inside them.
        places = [item for item in _whole(shown).finditer(sentence) if not sentence[:item.start()].endswith("code ")]
        outside = [item for item in places if not any(a < item.start() < b for a, b in groups)]
        found = next(iter(outside or places), None)
    if found is None:
        return [unit for unit in units if unit.sentence == units[0].sentence]
    here = next((unit for unit in units if unit.start <= found.start() < unit.end), units[0])
    if found.end() <= here.end:
        return [here]
    return [unit for unit in units if unit.sentence == here.sentence]


_OPERATOR = re.compile(r"(?:[=<>]|\b(?:in|to|is|than|equals?|from|between)\b)\s*$", re.IGNORECASE)
_CONDITIONS = re.compile(r"\bconditions?\b|\s(?:[=<>]|!=|in \()", re.IGNORECASE)


def _is_condition(text: str, start: int, end: int) -> bool:
    """Whether the group is part of a condition: the operand of one (it follows `in`, `=`, `to`...) or the list of
    them (it holds a comparison or the word conditions). Only an explanatory group may be dropped."""
    return bool(_OPERATOR.search(text[:start]) or _CONDITIONS.search(text[start:end + 1]))


def _drop_groups(text: str, keep: list[str], max_chars: int) -> str:
    """`text` without the longest groups in round brackets that hold none of `keep`, one by one, until it fits; then
    without the second way a number is written in a group."""
    while len(text) > max_chars:
        groups, _ = _scan(text)
        free = [(a, b) for a, b in groups
                if not any(item in text[a:b + 1] for item in keep) and not _is_condition(text, a, b)]
        if not free:
            return _AGAIN.sub("", text, count=1)
        a, b = max(free, key=lambda group: group[1] - group[0])
        before = text[:a].rstrip() if a and text[a - 1].isspace() else text[:a]
        text = f"{before}{text[b + 1:]}" if text[b + 1:b + 2] in ("", ".", ",", ";", ":") else f"{before} {text[b + 1:].lstrip()}"
    return text


def short_sentence(sentence: str, value: object, keys: tuple[str, ...], max_chars: int) -> str:
    """The sentence cut to its leading statement: the first clause that holds the value (the whole first sentence when
    the value is not written in it as it is) and the first clause of each key that is not in it yet; what follows
    (explanations, lists, the second way of a computation) is dropped. Over `max_chars`, the groups in round brackets that
    hold neither the value nor a key are dropped, the longest first; a statement that still does not fit stays whole:
    the value and the keys are never cut. The result is the sentence itself when nothing can be said shorter or the
    sentence cannot be read in clauses."""
    if not sentence.strip():
        return sentence
    _, ends = _scan(sentence)
    units = _units(sentence, ends)
    if not units:
        return sentence
    chosen = _lead(sentence, units, value)
    for key in keys:
        if any(key in sentence[unit.start:unit.end] for unit in chosen):
            continue
        holder = next((unit for unit in units if key in sentence[unit.start:unit.end]), None)
        if holder is None:
            return sentence
        chosen.append(holder)
    parts = [sentence[unit.start:unit.end].strip().rstrip(_TRAILING) for unit in sorted(set(chosen), key=lambda u: u.start)]
    shown = "" if value is None else _text(value).strip()
    text = _drop_groups(SEPARATOR.join(parts), [item for item in (shown, *keys) if item], max_chars - 1) + "."
    # The value, when the sentence writes it as it is, and the keys are never cut.
    kept = (not shown or shown not in sentence or shown in text) and all(key in text for key in keys)
    return text if kept else sentence


def short_fact(fact: Fact, max_chars: int) -> Fact:
    """The fact with its sentence cut by `short_sentence`; its value, keys and the rest are the same."""
    said = short_sentence(fact.sentence, fact.value, fact.keys, max_chars)
    return fact if said == fact.sentence else replace(fact, sentence=said)
