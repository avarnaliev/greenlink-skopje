"""The one place where the model takes part in the conditions of a part of a question (F03, 30.11.2026, experiment):
when the program found two or three candidates (a label with its table and field) that fit the words equally well
(`Conditions.ambiguous`; the candidates may be labels of one field or the same label in different fields), the model
picks one by letter, in a closed choice. It never writes a condition. A reply that is missing, not a letter of the list
or not usable gives the candidate whose field the part names, else the first, so the program never stops for it.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from genai_skopje.families.provider import FamilyAsk
from genai_skopje.linked.conditions import Conditions, LabelPick, NumberRange
from genai_skopje.linked.relations import relations
from genai_skopje.linked.table import TableSet

NL = chr(10)


@dataclass(frozen=True)
class ChooseSettings:
    """`max_groups`: the most groups of labels asked about for one part (the others take their first label).
    `max_options`: the most labels offered in one group. `max_tokens`: the room of one reply."""
    max_groups: int = 2
    max_options: int = 3
    max_tokens: int = 40


def letters(count: int) -> list[str]:
    return [chr(ord("A") + number) for number in range(count)]


def choice_schema(count: int) -> dict:
    """The closed JSON of one choice: an object with one letter of the list."""
    return {"type": "object", "properties": {"choice": {"type": "string", "enum": letters(count)}},
            "required": ["choice"], "additionalProperties": False}


def _options(group: Sequence[LabelPick], settings: ChooseSettings) -> list[LabelPick]:
    return list(group[:max(settings.max_options, 1)])


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")))


def _named(options: Sequence[LabelPick], part: str) -> LabelPick:
    """The candidate whose field has all its words in the part (the field with most words wins); else the first."""
    spoken = _words(part)
    best, size = options[0], 0
    for item in options:
        words = _words(item.field)
        if words and words <= spoken and len(words) > size:
            best, size = item, len(words)
    return best


def _picked(reply: object, count: int) -> int | None:
    """The index the reply chose; None for anything that is not a letter of the list."""
    choice = reply.get("choice") if isinstance(reply, dict) else None
    if isinstance(choice, str) and choice.strip().upper() in letters(count):
        return ord(choice.strip().upper()) - ord("A")
    return None


def _shown(item: LabelPick) -> str:
    return f"{item.label} ({item.table}.{item.field})" if item.table else f"{item.label} ({item.field})"


def open_ranges(cond: Conditions) -> list[int]:
    """The positions of the ranges with no column that have candidate columns (`Conditions.range_choices`)."""
    choices = getattr(cond, "range_choices", ())
    return [number for number, item in enumerate(cond.ranges)
            if not item.column and number < len(choices) and choices[number]]


def _with_column(cond: Conditions, picked: Mapping[int, tuple[str, str]]) -> Conditions:
    """The conditions with the column (and its table) of each chosen range set and its candidates dropped."""
    if not picked:
        return cond
    ranges = [replace(item, column=picked[number][1]) if number in picked else item
              for number, item in enumerate(cond.ranges)]
    tables = list(cond.range_tables) + [""] * (len(ranges) - len(cond.range_tables))
    for number, (table, _) in picked.items():
        tables[number] = table
    choices = tuple(() if number in picked else item for number, item in enumerate(cond.range_choices))
    return replace(cond, ranges=tuple(ranges), range_tables=tuple(tables), range_choices=choices)


def first_labels(cond: Conditions, settings: ChooseSettings = ChooseSettings()) -> Conditions:
    """The conditions with the first label of every ambiguous group chosen, and the first candidate column of every
    open range, no model asked."""
    cond = _with_column(cond, {number: cond.range_choices[number][0] for number in open_ranges(cond)})
    if not cond.ambiguous:
        return cond
    groups = [_options(group, settings) for group in cond.ambiguous if group]
    return replace(cond, labels=cond.labels + tuple(group[0] for group in groups), ambiguous=())


def choose_columns(ask: FamilyAsk | None, cond: Conditions, part: str, settings: ChooseSettings = ChooseSettings(),
                   budget: int | None = None) -> Conditions:
    """The conditions with a column chosen for every open range: the model picks one of its two or three candidates
    (table.column) by letter, in at most `budget` calls (default `settings.max_groups`); the other ranges, a missing
    `ask` and a reply that is no letter of the list take the first candidate."""
    left = max(settings.max_groups if budget is None else budget, 0)
    picked: dict[int, tuple[str, str]] = {}
    for number in open_ranges(cond):
        options = list(cond.range_choices[number][:max(settings.max_options, 1)])
        pick = options[0]
        if ask is not None and left > 0 and len(options) > 1:
            left -= 1
            lines = NL.join(f"{letter}: {table}.{column}" for letter, (table, column) in zip(letters(len(options)), options))
            asked = f"{part.strip()}{NL}Which column does the range \"{cond.ranges[number].text}\" apply to?".strip()
            prompt = ask.prompts.fill("linked_choose", part=asked, field=cond.ranges[number].text or "(range)", options=lines)
            index = _picked(ask(ask.prompts.fill("linked_choose_system"), prompt, choice_schema(len(options)),
                                settings.max_tokens), len(options))
            pick = pick if index is None else options[index]
        picked[number] = pick
    return _with_column(cond, picked)


def choose_labels(ask: FamilyAsk | None, cond: Conditions, part: str,
                  settings: ChooseSettings = ChooseSettings()) -> Conditions:
    """The conditions with one label chosen for every ambiguous group. One call per group, at most
    `settings.max_groups` groups; the other groups, a missing `ask` and a reply that is not a letter of the list take
    the candidate whose field the part names, else the first. The calls count in the budget of the question as every call of `ask`."""
    chosen: list[LabelPick] = []
    asked_groups = 0
    for number, group in enumerate(cond.ambiguous):
        options = _options(group, settings)
        if not options:
            continue
        pick = _named(options, part)
        if ask is not None and number < max(settings.max_groups, 0) and len(options) > 1:
            lines = NL.join(f"{letter}: {_shown(item)}" for letter, item in zip(letters(len(options)), options))
            prompt = ask.prompts.fill("linked_choose", part=part.strip() or "(none)", field=", ".join(dict.fromkeys(item.field for item in options)),
                                      options=lines)
            reply = ask(ask.prompts.fill("linked_choose_system"), prompt, choice_schema(len(options)),
                        settings.max_tokens)
            asked_groups += 1
            index = _picked(reply, len(options))
            pick = pick if index is None else options[index]
        chosen.append(pick)
    cond = replace(cond, labels=cond.labels + tuple(chosen), ambiguous=())
    return choose_columns(ask, cond, part, settings, max(settings.max_groups, 0) - asked_groups)


def top_tables(ts: TableSet) -> list[str]:
    """The tables whose key is the shortest way between the tables (unique on it), by name; every table when there is
    no way."""
    ways = sorted({way for relation in relations(ts) for way in relation.ways}, key=lambda way: (len(way), way))
    if not ways:
        return sorted(ts.tables)
    found = []
    for name in sorted(ts.tables):
        counts = ts.tables[name].key_counts(ways[0])
        if counts and sum(counts.values()) == len(counts):
            found.append(name)
    return found


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _in_text(name: str, spoken: set[str]) -> bool:
    """Whether all the words of a field or column name (a plural too) are words of the text."""
    words = {_stem(word) for word in _words(name)}
    return bool(words) and words <= spoken


def order_candidates(cond: Conditions, guide: str, top: Sequence[str]) -> Conditions:
    """The candidates of a closed choice in the order of the first choice: the field (or column) whose name words appear
    in the text of the documents (`guide`) first, then the field of a top table (`top_tables`), then the rest; each
    group keeps its own order otherwise. The model is offered this order, and no model takes the first."""
    spoken = {_stem(word) for word in _words(guide)}

    def rank(field: str, table: str) -> tuple[bool, bool]:
        return (not _in_text(field, spoken), table not in top)

    groups = tuple(tuple(sorted(group, key=lambda item: rank(item.field, item.table))) for group in cond.ambiguous)
    choices = tuple(tuple(sorted(each, key=lambda item: rank(item[1], item[0]))) for each in cond.range_choices)
    return replace(cond, ambiguous=groups, range_choices=choices)
