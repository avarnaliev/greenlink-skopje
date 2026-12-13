"""The optional call of the GTFS family (30.11.2026): what the program cannot read from the question and its Context.

The call is made only for what the words of the settings say is there and the program did not read itself: a day named
without a number (a holiday), a named set of pathway modes, a buffer, or the time to be somewhere by. Every value of the
reply is checked against the feed: a date inside the feed's period, modes among 1..7, a time that parses, a buffer of
0 to 86400 seconds; an invalid one is dropped, and one that was not asked for is ignored.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.families.provider import FamilyAsk
from genai_skopje.gtfs.entities import Picked, has_words
from genai_skopje.gtfs.facts import PATHWAY_MODE, Feed, Mentions, ModeSet
from genai_skopje.gtfs.load import period_of
from genai_skopje.gtfs.pathways import format_time, parse_time
from genai_skopje.retrieval.guides import Guide

NL = chr(10)
MAX_BUFFER_S = 86400
_MAX_SETS = 3
_NAME_CHARS = 60
SCHEMA = {
    "type": "object",
    "properties": {
        "dates": {"type": "array", "items": {"type": "string"}},
        "mode_sets": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"},
                           "modes": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 7}}},
            "required": ["name", "modes"]}},
        "buffer_s": {"type": ["integer", "null"]},
        "depart_at": {"type": ["string", "null"]},
    },
    "required": ["dates", "mode_sets", "buffer_s", "depart_at"], "additionalProperties": False,
}


@dataclass(frozen=True)
class Wants:
    dates: bool = False
    modes: bool = False
    buffer: bool = False
    depart: bool = False

    def any(self) -> bool:
        return self.dates or self.modes or self.buffer or self.depart


def wants(feed: Feed, found: Mentions, text: str, cfg: AnsweringSettings) -> Wants:
    return Wants(
        dates=not found.dates and has_words(text, cfg.gtfs_named_day_words),
        modes=feed.has("pathways") and not found.mode_sets and has_words(text, cfg.gtfs_mode_words),
        buffer=found.buffer_s is None and has_words(text, cfg.gtfs_buffer_words),
        depart=found.depart_at is None and has_words(text, cfg.gtfs_depart_words),
    )


def _valid_dates(raw: object, feed: Feed) -> tuple[date, ...]:
    period = period_of(feed)
    found: list[date] = []
    for item in raw if isinstance(raw, list) else []:
        try:
            day = date.fromisoformat(item) if isinstance(item, str) else None
        except ValueError:
            day = None
        if day is not None and period is not None and period.covers(day) and day not in found:
            found.append(day)
    return tuple(found)


def _valid_sets(raw: object) -> tuple[ModeSet, ...]:
    found: list[ModeSet] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("modes"), list):
            continue
        name = " ".join(item["name"].split())[:_NAME_CHARS]
        modes = [m for m in item["modes"] if isinstance(m, int) and not isinstance(m, bool) and m in PATHWAY_MODE]
        # A set with a value outside the reference is dropped whole: it is not the set the question defines.
        if name and modes and len(modes) == len(item["modes"]):
            found.append(ModeSet(name, frozenset(modes)))
    return tuple(found[:_MAX_SETS])


def checked(data: dict, wanted: Wants, feed: Feed) -> Picked:
    """What the reply `data` gives that was asked for and is valid."""
    buffer = data.get("buffer_s")
    depart = data.get("depart_at")
    seconds = parse_time(depart) if isinstance(depart, str) else None
    return Picked(
        dates=_valid_dates(data.get("dates"), feed) if wanted.dates else (),
        mode_sets=_valid_sets(data.get("mode_sets")) if wanted.modes else (),
        buffer_s=(buffer if wanted.buffer and isinstance(buffer, int) and not isinstance(buffer, bool)
                  and 0 <= buffer <= MAX_BUFFER_S else None),
        depart_at=format_time(seconds) if wanted.depart and seconds is not None else None,
    )


def guide_text(guides: Sequence[Guide], limit: int) -> str:
    """The text of the guides of the question, cut at `limit` characters."""
    return NL.join(chunk.piece.text for guide in guides for chunk in guide.chunks)[:limit].rstrip() or "(none)"


def pick(ask: FamilyAsk, question_text: str, guides: str, feed: Feed, wanted: Wants, max_tokens: int) -> Picked:
    """The optional call; empty when it gave nothing usable."""
    period = period_of(feed)
    span = ("an unknown period" if period is None or period.start is None or period.end is None
            else f"{period.start.isoformat()} to {period.end.isoformat()}")
    modes = NL.join(f"{number}: {name}" for number, name in PATHWAY_MODE.items())
    data = ask(ask.prompts.fill("gtfs_pick_system"),
               ask.prompts.fill("gtfs_pick", question=question_text, guide=guides, period=span, modes=modes),
               SCHEMA, max_tokens)
    return checked(data, wanted, feed) if data is not None else Picked()
