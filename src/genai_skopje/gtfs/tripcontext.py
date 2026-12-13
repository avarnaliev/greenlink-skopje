"""What a Context says of trips (family F01, 1.12.2026): the words before the id of a trip are its label ("Detour run:
trip X"), the date of its sentence is its service day, and two ids with an arrow or the word "to" between them are a pair
of trips at the place the sentence names after them. A part of the question is matched with a label by the significant
words they share (no fixed list of roles); a part that shares none takes every trip or pair of the Context. Nothing here
knows a label, an id or a date of a feed: the ids are those the mentions already found in the feed.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.answering.question_values import question_dates
from genai_skopje.gtfs.facts import Feed, PairBinding, Row, TripBinding
from genai_skopje.gtfs.space import stops_by_id

_SENTENCE = re.compile(r"(?<=[.?!;])\s+|\n+")
_BETWEEN = re.compile(r"\s*(?:→|->|=>|-->|to)\s*", re.IGNORECASE)
_WORD = re.compile(r"[a-z][a-z'-]*|\d+")
_QUOTES = "\"'`"


def _label(prefix: str) -> str:
    """The label from the text before the first id of a sentence: the words before a colon, else the last words."""
    head, keep = (prefix.split(":")[0], 6) if ":" in prefix else (prefix, 4)
    return " ".join(re.findall(r"[\w'-]+", head.lower())[-keep:])


def _occurrences(sentence: str, trips: Iterable[str], cfg: AnsweringSettings) -> list[tuple[int, int, str]]:
    """Where each trip id stands in the sentence; an id of only digits only after a word of an id or in quotes."""
    found: list[tuple[int, int, str]] = []
    for trip in trips:
        for match in re.finditer(rf"(?<![\w-]){re.escape(trip)}(?![\w-])", sentence):
            before = sentence[:match.start()].rstrip(_QUOTES).split()
            quoted = match.start() > 0 and sentence[match.start() - 1] in _QUOTES
            if trip.isdigit() and not quoted and not (before and before[-1].strip(".:,").lower() in cfg.gtfs_id_words):
                continue
            found.append((match.start(), match.end(), trip))
    return sorted(found)


def _place(rest: str, stops: Sequence[str], index: Mapping[str, Row]) -> str:
    """The first of `stops` that `rest` writes, by its id or its whole name; "" when none."""
    lowered, best = rest.lower(), (len(rest) + 1, "")
    for stop in stops:
        forms = {stop.lower(), index.get(stop, {}).get("stop_name", "").strip().lower()} - {""}
        for form in forms:
            match = re.search(rf"(?<!\w){re.escape(form)}(?!\w)", lowered)
            if match and (match.start(), stop) < best:
                best = (match.start(), stop)
    return best[1]


def context_bindings(feed: Feed, context: str, trips: Sequence[str], stops: Sequence[str], cfg: AnsweringSettings
                     ) -> tuple[tuple[TripBinding, ...], tuple[PairBinding, ...]]:
    """The labelled trips and the pairs of trips of `context`, in the order of the text. The service day of a trip is
    the date of its sentence, else the one date of the whole Context, else none."""
    index = stops_by_id(feed)
    context_days = sorted(question_dates(context, ""))
    only: date | None = context_days[0] if len(context_days) == 1 else None
    bindings: list[TripBinding] = []
    pairs: list[PairBinding] = []
    for sentence in _SENTENCE.split(context):
        hits = _occurrences(sentence, trips, cfg)
        if not hits:
            continue
        label = _label(sentence[:hits[0][0]])
        days = sorted(question_dates(sentence, ""))
        day = days[0] if days else only
        for _, _, trip in hits:
            item = TripBinding(label, trip, day)
            if item not in bindings:
                bindings.append(item)
        for left, right in zip(hits, hits[1:]):
            if left[2] != right[2] and _BETWEEN.fullmatch(sentence[left[1]:right[0]]):
                pairs.append(PairBinding(label, left[2], right[2], _place(sentence[right[1]:], stops, index)))
    return tuple(bindings), tuple(pairs)


def _significant(text: str, cfg: AnsweringSettings) -> set[str]:
    """The words of a text that tell what it is about: no stop or noise words, a plural as its singular."""
    noise = {*cfg.family_stop_words, *cfg.gtfs_id_words, *cfg.gtfs_menu_noise_words, *cfg.gtfs_label_noise_words}
    words = (word.strip("'-") for word in _WORD.findall(text.lower()))
    return {word[:-1] if len(word) > 3 and word.endswith("s") else word
            for word in words if word and word not in noise and len(word) > 1}


def _best(labels: Sequence[str], part: str, cfg: AnsweringSettings) -> set[str]:
    """The labels that share the most significant words with `part` (none when no label shares one)."""
    wanted = _significant(part, cfg)
    scores = {label: len(wanted & _significant(label, cfg)) for label in labels}
    top = max(scores.values(), default=0)
    return {label for label, score in scores.items() if score == top} if top else set()


def select_trips(bindings: Sequence[TripBinding], part: str, cfg: AnsweringSettings) -> tuple[TripBinding, ...]:
    """The trips whose label shares the most words with `part`; () when no label shares any."""
    chosen = _best([item.label for item in bindings], part, cfg)
    return tuple(item for item in bindings if item.label in chosen)


def select_pairs(pairs: Sequence[PairBinding], part: str, cfg: AnsweringSettings) -> tuple[PairBinding, ...]:
    """The pairs whose label shares the most words with `part`; every pair when no label shares any."""
    chosen = _best([item.label for item in pairs], part, cfg)
    return tuple(item for item in pairs if item.label in chosen) if chosen else tuple(pairs)
