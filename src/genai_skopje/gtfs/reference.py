"""Whether a question that names nothing of the feed is about the feed at all (family F01, 30.11.2026, experiment).

A question may have a GTFS package among its sources only as a distraction, while its Context sends the reader to
another source (a report, a spreadsheet). With no id, name or covered date of the feed in the text, the question is
of the feed only when its text refers to it: a word of the settings (`gtfs_feed_words`), the name of the package or
of a GTFS file, or a field of the feed written with an underscore. The words of the settings are never in this code.
"""

import re
from collections.abc import Mapping, Sequence

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.gtfs.core import STANDARD_FILES
from genai_skopje.gtfs.entities import has_words
from genai_skopje.gtfs.facts import ROW_KEY, Feed, Mentions
from genai_skopje.gtfs.load import LoadedFeed, _name_forms, period_of
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.guides import Guide, is_guide

OTHER_SOURCE = "other_source"
NO_FEED_REFERENCE = "no_feed_reference"


def _covered(feed: Feed, found: Mentions) -> bool:
    """Whether a date asked falls in the calendar range or among the added dates of the feed."""
    period = period_of(feed)
    return period is not None and any(period.covers(day) for day in found.dates)


def names_feed(feed: Feed, found: Mentions) -> bool:
    """Whether the text names an entity of the feed: an id or name, or a date the feed covers."""
    return any((found.stops, found.trips, found.routes, found.services, found.pathways, found.levels)) \
        or _covered(feed, found)


def _field_names(feed: Feed) -> set[str]:
    return {name for rows in feed.tables.values() for row in rows[:1] for name in row
            if name != ROW_KEY and "_" in name}


def refers_to_feed(loaded: LoadedFeed, text: str, cfg: AnsweringSettings) -> bool:
    """Whether the text points to the feed: a word of the settings, the name of its package or of one of its files, or
    a field of the feed with an underscore in its name (a plain word such as "date" says nothing)."""
    names = [*(loaded.candidate.names if loaded.candidate else ()), *(f"{stem}.txt" for stem in STANDARD_FILES)]
    return has_words(text, [*cfg.gtfs_feed_words, *names, *sorted(_field_names(loaded.feed))])


def names_other_source(question: Question, sources: Mapping[str, Source], loaded: LoadedFeed,
                       guides: Sequence[Guide], retrieval: RetrievalSettings, text: str) -> bool:
    """Whether the text names, by its file name, a source of the question that is not part of the feed or a guide."""
    mine = {source.source_id for source, _ in loaded.files.values()} | {guide.source_id for guide in guides}
    for source_id in question.source_ids:
        source = sources.get(source_id)
        if source is None or source_id in mine or is_guide(source, retrieval):
            continue
        if has_words(text, _name_forms(source.original_file)):
            return True
    return False


def not_of_the_feed(question: Question, sources: Mapping[str, Source], loaded: LoadedFeed, found: Mentions,
                    guides: Sequence[Guide], cfg: AnsweringSettings, retrieval: RetrievalSettings) -> str | None:
    """The code of why the question is not of the feed (it names nothing of it and does not refer to it), else None."""
    if names_feed(loaded.feed, found):
        return None
    text = f"{question.question}\n{question.context}"
    if refers_to_feed(loaded, text, cfg):
        return None
    return OTHER_SOURCE if names_other_source(question, sources, loaded, guides, retrieval, text) \
        else NO_FEED_REFERENCE
