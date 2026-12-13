"""Recognising and reading the GTFS feed of a question (family F01, 30.11.2026, experiment).

A feed is either one zip source with GTFS files as members, or several sources that are each one GTFS file
(`stops.txt`, `trips.txt`, ...). It is recognised when it has `stops` or `trips` and at least one more file of the
GTFS reference (core.STANDARD_FILES). A guide of the question is never part of a feed. With several feeds among the
sources, the one whose file name the question or its Context names wins, then the one that holds the entities the
question mentions, then the one whose period covers the dates asked (sql.feeds.feed_for_dates); with none of these
there is no choice and the question goes the old way.

The values are the exact text of the CSV (leading zeros, "25:10:00", empty = ""), read with the table reader of the
package (its encoding detection, its row numbers) and within limits: the zip limits of the reader settings, the size
of a loose file and the number of rows KEPT in memory. Two phases (gtfs/stream.py): the small files are read whole,
the big ones (stop_times, shapes) as streams that give the exact row counts, and, once the mentions are known, the
rows of stop_times the question needs. A feed over a limit is not read. Nothing here knows any id or name of a
particular feed.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from pathlib import PurePosixPath

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.gtfs.core import STANDARD_FILES, services_on
from genai_skopje.gtfs.entities import extract_mentions
from genai_skopje.gtfs.facts import Feed, Row
from genai_skopje.gtfs.stream import (STOP_TIMES, STREAMED, StopTimeFilter, count_rows, filtered_stop_times, make_row,
                                      shape_stats, trip_ends)
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.dispatch import source_input
from genai_skopje.readers.tables import _rows
from genai_skopje.readers.ziplimits import SafeZip
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.guides import is_guide
from genai_skopje.sql.feeds import FeedPeriod, feed_for_dates

# The reasons a question has no feed, as short codes of the trace.
NO_FEED = "no_feed"
AMBIGUOUS_FEED = "ambiguous_feed"
FEED_UNREADABLE = "feed_unreadable"
FEED_TOO_LARGE = "feed_too_large"
_CORE = ("stops", "trips")
_SUFFIX = ".txt"
_CACHE_SIZE = 2
_ENTITY_KINDS = ("stops", "trips", "routes", "services", "pathways", "levels")


class FeedError(Exception):
    """The question has no feed that can be used; `code` says why."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Candidate:
    """The GTFS files of one possible feed: stem -> (source, member path or "")."""
    name: str
    files: Mapping[str, tuple[Source, str]]
    # The names of its sources, lower case, for finding them in the question.
    names: tuple[str, ...]

    def is_feed(self) -> bool:
        return any(stem in self.files for stem in _CORE) and len(self.files) >= 2


@dataclass(frozen=True)
class LoadedFeed:
    feed: Feed
    # stem -> (the source and the member path in its zip, "" for a source that is the file itself).
    files: Mapping[str, tuple[Source, str]]
    name: str
    # Where the files are, to read the rows of stop_times a question needs (add_stop_times).
    candidate: Candidate | None = None


def _stem_of(path: str) -> str | None:
    """The stem of a GTFS file name ("stops" of "dir/Stops.txt"), None for any other name."""
    name = PurePosixPath(path.replace("\\", "/"))
    stem = name.stem.lower()
    return stem if name.suffix.lower() == _SUFFIX and stem in STANDARD_FILES else None


def _runs_on(feed: Feed, day: date) -> bool:
    """Whether at least one trip of the feed runs on `day` after calendar_dates."""
    active = services_on(feed, day).active
    return any(trip.get("service_id", "") in active for trip in feed.rows("trips"))


def _line_runs_on_every(feed: Feed, routes: Sequence[str], dates: Sequence[date]) -> bool:
    """Whether the named lines (route_id) have at least one trip running on every one of `dates`."""
    wanted = set(routes)
    for day in dates:
        active = services_on(feed, day).active
        if not any(trip.get("route_id", "") in wanted and trip.get("service_id", "") in active
                   for trip in feed.rows("trips")):
            return False
    return True


def _name_forms(name: str) -> tuple[str, ...]:
    """The names a question may use for a source, lower case: the file name, without its suffix, and without a prefix
    before "__"."""
    lowered = name.lower()
    forms = [lowered, lowered.removesuffix(".zip")]
    forms += [form.split("__", 1)[1] for form in forms if "__" in form]
    return tuple(dict.fromkeys(form for form in forms if form))


def candidates(question: Question, manifest: Mapping[str, Source], data_dir, readers: ReaderSettings,
               retrieval: RetrievalSettings, cache_dir=None,
               skip_ids: frozenset[str] = frozenset()) -> list[Candidate]:
    """The feeds among the question's sources, in the order of the sources: one for each zip with GTFS members, and
    one for the loose GTFS files together (two loose files of one stem make that group unusable)."""
    found: list[Candidate] = []
    loose: dict[str, tuple[Source, str]] = {}
    spoiled = False
    for source_id in question.source_ids:
        source = manifest.get(source_id)
        if source is None or source_id in skip_ids or is_guide(source, retrieval):
            continue
        if source.original_file.lower().endswith(".zip"):
            members = _zip_members(data_dir, source, readers, cache_dir)
            if members:
                found.append(Candidate(source.original_file, members, _name_forms(source.original_file)))
        elif (stem := _stem_of(source.original_file)) is not None:
            spoiled = spoiled or stem in loose
            loose[stem] = (source, "")
    group = Candidate("", loose, tuple(source.original_file.lower() for source, _ in loose.values()))
    if loose and not spoiled and group.is_feed():
        found.append(group)
    return [item for item in found if item.is_feed()]


def _zip_members(data_dir, source: Source, readers: ReaderSettings, cache_dir) -> dict[str, tuple[Source, str]]:
    try:
        inp = source_input(data_dir, source, readers, cache_dir)
        with SafeZip(inp, readers) as package:
            names = package.names()
    except (DataError, OSError):
        return {}
    members: dict[str, tuple[Source, str]] = {}
    for member in names:
        stem = _stem_of(member)
        # The first member of a stem wins; a file in a deeper folder never replaces one nearer the top.
        if stem is not None and (stem not in members or member.count("/") < members[stem][1].count("/")):
            members[stem] = (source, member)
    return members


def _gtfs_date(text: str) -> date | None:
    text = text.strip()
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:8])) if len(text) == 8 and text.isdigit() else None
    except ValueError:
        return None


def period_of(feed: Feed) -> FeedPeriod | None:
    """The calendar range of a feed and the dates its calendar_dates add; None when it has neither."""
    starts = [d for row in feed.rows("calendar") if (d := _gtfs_date(row.get("start_date", ""))) is not None]
    ends = [d for row in feed.rows("calendar") if (d := _gtfs_date(row.get("end_date", ""))) is not None]
    days = frozenset(d for row in feed.rows("calendar_dates")
                     if row.get("exception_type") == "1" and (d := _gtfs_date(row.get("date", ""))) is not None)
    start, end = (min(starts), max(ends)) if starts and ends else (None, None)
    return None if start is None and not days else FeedPeriod(start, end, days)


@contextmanager
def _guarded() -> Iterator[None]:
    """The errors of reading a file as the reasons of a feed that cannot be used."""
    try:
        yield
    except ReadError as error:
        raise FeedError(FEED_TOO_LARGE if error.kind == "too_large" else FEED_UNREADABLE) from error
    except (DataError, OSError) as error:
        raise FeedError(FEED_UNREADABLE) from error


class _Rows:
    """The rows still allowed to be kept for the whole feed."""

    def __init__(self, limit: int) -> None:
        self.left = limit

    def take(self) -> None:
        if self.left <= 0:
            raise FeedError(FEED_TOO_LARGE)
        self.left -= 1


def _table(inp: Input, readers: ReaderSettings, allowance: _Rows) -> tuple[Row, ...]:
    rows: list[Row] = []
    for number, names, fields in _rows(inp, readers):
        if number == 0:
            continue
        allowance.take()
        rows.append(make_row(names, fields, number))
    return tuple(rows)


def _input(item: Candidate, stem: str, packages: dict[str, SafeZip], data_dir, readers: ReaderSettings,
           max_file_bytes: int, cache_dir) -> Input:
    """The file of a stem as an Input that streams: a zip member is opened as a stream, never read whole."""
    source, member = item.files[stem]
    if not member:
        if source.bytes > max_file_bytes:
            raise FeedError(FEED_TOO_LARGE)
        return source_input(data_dir, source, readers, cache_dir)
    if source.source_id not in packages:
        packages[source.source_id] = SafeZip(source_input(data_dir, source, readers, cache_dir), readers)
    package = packages[source.source_id]
    size = next(info.file_size for info in package.infolist() if info.filename == member)
    return Input(member, size, lambda: package.open(member))


def read_candidate(item: Candidate, stems: Sequence[str] | None, data_dir, readers: ReaderSettings, *,
                   max_file_bytes: int, max_rows: int, cache_dir=None) -> LoadedFeed:
    """Phase one: the files `stems` of a candidate (None: all of them) as a Feed. The small files are read whole, up
    to `max_rows` rows kept in all; the big ones are only counted (shapes: also its points and shape_id values), so
    the rows of stop_times come later (add_stop_times). FeedError when a file cannot be read or a limit is passed."""
    allowance = _Rows(max_rows)
    tables: dict[str, tuple[Row, ...]] = {}
    counts: dict[str, int] = {}
    stats: dict[str, dict[str, int]] = {}
    packages: dict[str, SafeZip] = {}
    try:
        with _guarded():
            for stem in item.files:
                if stems is not None and stem not in stems:
                    continue
                inp = _input(item, stem, packages, data_dir, readers, max_file_bytes, cache_dir)
                if stem == "shapes":
                    points, distinct = shape_stats(inp, readers)
                    counts[stem], stats[stem] = points, {"points": points}
                    if distinct is not None:
                        stats[stem]["distinct_shape_id"] = distinct
                    tables[stem] = ()
                elif stem in STREAMED:
                    counts[stem], tables[stem] = count_rows(inp, readers), ()
                else:
                    tables[stem] = _table(inp, readers, allowance)
    finally:
        for package in packages.values():
            package.close()
    return LoadedFeed(Feed(tables, counts, stats), dict(item.files), item.name, item)


def add_stop_times(loaded: LoadedFeed, flt: StopTimeFilter, data_dir, readers: ReaderSettings, *,
                   max_file_bytes: int, cache_dir=None) -> LoadedFeed:
    """Phase two: `loaded` with the rows of stop_times that `flt` keeps. The feed is returned as it is when it has no
    stop_times or the filter keeps nothing. The stats say whether the rows of the stops are all there (stop_times:
    stop_rows_complete 1) or were left out for being over the limit, so no fact counts on missing rows."""
    item = loaded.candidate
    if item is None or STOP_TIMES not in item.files or flt.is_empty():
        return loaded
    packages: dict[str, SafeZip] = {}
    try:
        with _guarded():
            inp = _input(item, STOP_TIMES, packages, data_dir, readers, max_file_bytes, cache_dir)
            rows, dropped = filtered_stop_times(inp, readers, flt)
            # The first and the last stop of the trips that stop at a mentioned location: a second pass over the
            # file, holding only these trips (they are among the rows kept, so at most the limit of rows).
            complete = bool(flt.stops) and not dropped
            visiting = frozenset(row.get("trip_id", "") for row in rows if row.get("stop_id", "") in flt.stops)
            ends = trip_ends(inp, readers, visiting - {""}) if complete and visiting else {}
    finally:
        for package in packages.values():
            package.close()
    feed = loaded.feed
    stats = {**feed.stats, STOP_TIMES: {"stop_rows_complete": int(complete), "ends_complete": int(complete)}}
    return replace(loaded, feed=Feed({**feed.tables, STOP_TIMES: rows}, feed.counts, stats, ends))


_cache: dict[tuple, LoadedFeed] = {}


def find_feed(question: Question, manifest: Mapping[str, Source], data_dir, readers: ReaderSettings,
              retrieval: RetrievalSettings, dates: Sequence[date], *, max_file_bytes: int, max_rows: int,
              cache_dir=None, skip_ids: frozenset[str] = frozenset(),
              mention_cfg: AnsweringSettings | None = None) -> LoadedFeed:
    """The one feed of the question, phase one; FeedError with the reason when there is none. The cache holds only the
    small files and the counts, never the rows a question picked from stop_times."""
    options = candidates(question, manifest, data_dir, readers, retrieval, cache_dir, skip_ids)
    if not options:
        raise FeedError(NO_FEED)
    chosen = options[0] if len(options) == 1 else _choose(options, question, dates, data_dir, readers,
                                                           max_file_bytes=max_file_bytes, max_rows=max_rows,
                                                           cache_dir=cache_dir, mention_cfg=mention_cfg)
    key = (str(data_dir), chosen.name, tuple(sorted((stem, source.source_id, source.sha256, member)
                                                    for stem, (source, member) in chosen.files.items())))
    if key not in _cache:
        if len(_cache) >= _CACHE_SIZE:
            _cache.pop(next(iter(_cache)))
        _cache[key] = read_candidate(chosen, None, data_dir, readers, max_file_bytes=max_file_bytes,
                                     max_rows=max_rows, cache_dir=cache_dir)
    return _cache[key]


def _choose(options: list[Candidate], question: Question, dates: Sequence[date], data_dir,
            readers: ReaderSettings, *, max_file_bytes: int, max_rows: int, cache_dir,
            mention_cfg: AnsweringSettings | None = None) -> Candidate:
    """In order: the feed the question names; the one that holds the entities of the question (strictly the most:
    ids, names of stops, names of routes); the only one with a trip running on every date asked (the range of a
    calendar says little when calendar_dates removes days); the one whose period covers the dates; else ambiguous."""
    text = f"{question.question}\n{question.context}".lower()
    named = [item for item in options if any(name in text for name in item.names)]
    if len(named) == 1:
        return named[0]
    pool = named or options
    feeds = []
    for item in pool:
        stems = [stem for stem in item.files if stem not in STREAMED] if mention_cfg is not None \
            else ("calendar", "calendar_dates", "trips")
        feeds.append(read_candidate(item, stems, data_dir, readers, max_file_bytes=max_file_bytes,
                                    max_rows=max_rows, cache_dir=cache_dir).feed)
    if mention_cfg is not None:
        scores, lines = [], []
        for feed in feeds:
            found = extract_mentions(feed, question.question, question.context, mention_cfg, dates=dates)
            scores.append(sum(len(getattr(found, kind)) for kind in _ENTITY_KINDS))
            lines.append(found.routes)
        best = max(scores)
        if best > 0 and scores.count(best) == 1:
            return pool[scores.index(best)]
        # Of the feeds with the most entities, the only one where the line the question names runs on every date.
        top = [index for index, score in enumerate(scores) if score == best and best > 0]
        if dates and len(top) > 1 and all(lines[index] for index in top):
            running = [index for index in top if _line_runs_on_every(feeds[index], lines[index], dates)]
            if len(running) == 1:
                return pool[running[0]]
    if dates:
        running = [index for index, feed in enumerate(feeds) if all(_runs_on(feed, day) for day in dates)]
        if len(running) == 1:
            return pool[running[0]]
    periods: dict[str, FeedPeriod] = {}
    for index, feed in enumerate(feeds):
        if (period := period_of(feed)) is not None:
            periods[str(index)] = period
    index = feed_for_dates(dates, periods)
    if index is None:
        raise FeedError(AMBIGUOUS_FEED)
    return pool[int(index)]
