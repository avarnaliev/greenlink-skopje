"""The sets of pathway modes a Context or a guide defines, read by the program (family F01, 01.12.2026, experiment).

A sentence with a word for a model, a verb of permission and a list of numbers defines a named set ("<name> model
permits modes 1, 5 and 7", or "model <name> permits 1, 5, 7"); a sentence that says every mode makes the set of all
modes; a sentence with a word of exclusion and a verb of removal ("excluding <word> removes mode <n>") gives, for every
named set, the derived set "<name> without <word>"; a sentence with a word of default and the name of a set makes that
set the default. Modes are the whole numbers of PATHWAY_MODE (1 to 7); any other number is dropped. The words are all
settings (`gtfs_model_words`, `gtfs_permit_words`, ...), never this code. No model is called.

For a part, `part_sets` gives the sets the part asks for: a set whose name the part writes, the derived set of a
"without <word>", the sets that lack the mode of that word, and all modes for a part that asks for no restriction.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.gtfs.facts import PATHWAY_MODE, ModeSet

_SENTENCE = re.compile(r"(?<=[.?!;])\s+|\n+")
_WORD = re.compile(r"[\w'-]+")
_NUMBER = re.compile(r"(?<![\w.])\d+(?!\w|\.\d)")
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "′": "'", "´": "'", "`": "'"})
_NAME_WORDS = 3
ALL_MODES = frozenset(PATHWAY_MODE)


@dataclass(frozen=True)
class Models:
    """The named sets of modes (the derived ones after the named ones) and the name of the default set ("" for none)."""
    sets: tuple[ModeSet, ...] = ()
    default: str = ""


def _has(text: str, words: Iterable[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) for word in words)


def _tokens(text: str) -> list[str]:
    return [token.strip("'-") for token in _WORD.findall(text) if token.strip("'-")]


def _valid(numbers: Iterable[str]) -> frozenset[int]:
    return frozenset(int(number) for number in numbers if number.isascii() and int(number) in PATHWAY_MODE)


def _first_of(tokens: list[str], words: Iterable[str]) -> int | None:
    wanted = set(words)
    return next((number for number, token in enumerate(tokens) if token in wanted), None)


def mode_of_word(word: str, cfg: AnsweringSettings) -> int | None:
    """The mode a word of the lexicon `gtfs_mode_names` ("word:number") means, else None."""
    word = word.strip().lower()
    for entry in cfg.gtfs_mode_names:
        name, _, number = entry.rpartition(":")
        if name == word and number.isdigit() and int(number) in PATHWAY_MODE:
            return int(number)
    return None


def _strip_links(tokens: list[str], cfg: AnsweringSettings) -> list[str]:
    links = set(cfg.gtfs_link_words)
    while tokens and tokens[0] in links:
        tokens = tokens[1:]
    return tokens


def _backward(tokens: list[str], cfg: AnsweringSettings) -> list[str]:
    """The words at the end of `tokens`, back to a link word (excluded)."""
    links, found = set(cfg.gtfs_link_words), []
    for token in reversed(tokens):
        if token in links:
            break
        found.insert(0, token)
    return found


def _named(sentence: str, cfg: AnsweringSettings) -> ModeSet | None:
    """The set a sentence defines: a name, a word for a model, a verb of permission after it, and the modes (or all of
    them). The name stands between the word for a model and the verb, else before the word back to a link word. The
    clauses (cut at a colon or a comma) are read in turn, so a clause such as "Routing models" does not hide the next."""
    for head in re.split(r"[:,]", sentence):
        tokens = _tokens(head)
        model = _first_of(tokens, cfg.gtfs_model_words)
        if model is None:
            continue
        verb = next((number for number in range(model + 1, len(tokens)) if tokens[number] in cfg.gtfs_permit_words), None)
        name = _strip_links(tokens[model + 1:verb], cfg) or _backward(tokens[:model], cfg)[-_NAME_WORDS:]             if verb is not None else []
        if verb is None or not name:
            continue
        where = re.search(rf"(?<!\w){re.escape(tokens[verb])}(?!\w)", head)
        rest = sentence[sentence.find(head) + where.end():] if where else ""
        modes = ALL_MODES if _has(rest, cfg.gtfs_all_modes_words) else _valid(_NUMBER.findall(rest))
        if modes:
            return ModeSet(" ".join(name), modes)
    return None


def _exclusion(sentence: str, cfg: AnsweringSettings) -> tuple[str, frozenset[int]] | None:
    """(the word, the modes removed) of a sentence with a word of exclusion and a verb of removal."""
    tokens = _tokens(sentence)
    start, end = _first_of(tokens, cfg.gtfs_exclude_words), _first_of(tokens, cfg.gtfs_remove_words)
    if start is None or end is None or end < start:
        return None
    words = _strip_links(tokens[start + 1:end], cfg)
    if not words:
        return None
    word = words[0]
    rest = sentence[sentence.lower().find(tokens[end]) + len(tokens[end]):]
    modes = _valid(_NUMBER.findall(rest))
    if not modes and (found := mode_of_word(word, cfg)) is not None:
        modes = frozenset({found})
    return (word, modes) if modes else None


def read_models(text: str, cfg: AnsweringSettings) -> Models:
    """The named sets of `text`, the sets derived by its exclusions, and its default."""
    text = text.translate(_APOSTROPHES).lower()
    sentences = [part.strip() for part in _SENTENCE.split(text) if part.strip()]
    named: dict[str, ModeSet] = {}
    for sentence in sentences:
        found = _named(sentence, cfg)
        if found is not None and found.name not in named:
            named[found.name] = found
    derived: list[ModeSet] = []
    for sentence in sentences:
        exclusion = _exclusion(sentence, cfg)
        if exclusion is None:
            continue
        word, removed = exclusion
        for base in named.values():
            modes = base.modes - removed
            name = f"{base.name} without {word}"
            if modes and modes != base.modes and all(item.name != name for item in derived):
                derived.append(ModeSet(name, modes))
    default = ""
    for sentence in sentences:
        if not _has(sentence, cfg.gtfs_default_words):
            continue
        for name in sorted(named, key=lambda item: (-len(item), item)):
            if _has(sentence, (name,)):
                default = name
                break
        if default:
            break
    return Models((*named.values(), *derived), default)


def default_set(models: Models) -> ModeSet | None:
    return next((item for item in models.sets if item.name == models.default), None)


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def part_sets(part: str, models: Models, cfg: AnsweringSettings) -> list[ModeSet | None]:
    """The sets of `models` the part asks for in the order of its text (None: every mode), without repeats. A set the
    part names; for a word of exclusion ("without", "no", "exclude") with a word of the lexicon of modes, the derived set
    of the Context and the sets that lack that mode; a second exclusion takes that mode from those sets again (a set
    derived from them when the Context has none); a word of exclusion with a word of no restriction, or the words for
    every mode, ask for every mode."""
    text = part.translate(_APOSTROPHES).lower()
    found: list[tuple[int, int, ModeSet | None]] = []

    def add(place: int, item: ModeSet | None) -> None:
        found.append((place, len(found), item))

    for item in sorted(models.sets, key=lambda item: (-len(item.name), item.name)):
        match = re.search(rf"(?<!\w){re.escape(item.name)}(?!\w)", text)
        if match:
            add(match.start(), item)
    for phrase in cfg.gtfs_all_modes_words:
        match = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text)
        if match:
            add(match.start(), None)
    words = [(match.group().strip("'-"), match.start()) for match in _WORD.finditer(text)]
    tokens = [word for word, _ in words]
    candidates: list[ModeSet] = []
    started = -1
    for number, (token, place) in enumerate(words):
        if token not in cfg.gtfs_exclude_words:
            continue
        ahead = tokens[number + 1:number + 4]
        if set(ahead) & set(cfg.gtfs_unrestricted_words):
            add(place, None)
            continue
        named = _strip_links(tokens[number + 1:number + 3], cfg)[:1]
        mode = mode_of_word(named[0], cfg) if named else None
        if not named:
            continue
        if started < 0:
            started = place
            candidates = [item for item in models.sets if item.name.endswith(f" without {named[0]}")
                          or _stem(item.name.rsplit(" ", 1)[-1]) == _stem(named[0]) and " without " in item.name]
            if mode is not None:
                candidates += [item for item in models.sets if mode not in item.modes and item not in candidates]
        elif mode is not None:
            candidates = [_without(item, named[0], mode, models) for item in candidates]
    for item in candidates:
        add(started, item)
    chosen: list[ModeSet | None] = []
    for _, _, item in sorted(found, key=lambda entry: entry[:2]):
        key = lambda one: None if one is None or one.modes == ALL_MODES else one.modes  # noqa: E731
        if all(key(other) != key(item) for other in chosen):
            chosen.append(item)
    return chosen


def _without(item: ModeSet, word: str, mode: int, models: Models) -> ModeSet:
    """`item` without `mode`: the set of the Context with that name, else a derived one; `item` itself when it lacks the
    mode or nothing would be left."""
    if mode not in item.modes or item.modes == {mode}:
        return item
    name = f"{item.name} without {word}"
    return next((other for other in models.sets if other.name == name), ModeSet(name, item.modes - {mode}))
