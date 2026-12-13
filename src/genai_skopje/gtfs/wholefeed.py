"""The facts about a feed as a whole (family F01, 30.11.2026, experiment): for a question that names no entity of the
feed ("how many routes have no short name?", "is there fare data?"). The rows of the small tables, how many different
keys each file has, how the records divide by the coded values of the GTFS reference, how many are 0 or empty in the
numeric fields, the files and kinds of data the feed does not have, and what the text says about a field and a value
that are in the feed. Nothing here knows any id, name or value of a particular feed.
"""

import re
from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.gtfs.core import STANDARD_FILES, _count_by, _get, _has_column, _int, _ref
from genai_skopje.gtfs.facts import DIRECTION_ID, EXCEPTION_TYPE, ROW_KEY, WHEELCHAIR_BOARDING, Fact, Feed

# The key column of each file, for "how many different ...".
_KEYS = {"agency": "agency_id", "stops": "stop_id", "routes": "route_id", "trips": "trip_id",
         "calendar": "service_id", "calendar_dates": "service_id", "pathways": "pathway_id", "levels": "level_id",
         "transfers": "from_stop_id", "frequencies": "trip_id", "feed_info": "feed_publisher_name"}
# The coded fields of the reference that the overview does not divide yet (it has location_type, route_type,
# pathway_mode, transfer_type, bikes_allowed and wheelchair_accessible), with their meanings.
_CODED = (("stops", "wheelchair_boarding", WHEELCHAIR_BOARDING), ("trips", "direction_id", DIRECTION_ID),
          ("pathways", "is_bidirectional", {0: "one way", 1: "usable both ways"}),
          ("calendar_dates", "exception_type", EXCEPTION_TYPE))
# Coded fields where an empty value means 0 by the reference.
_EMPTY_IS_ZERO = ("wheelchair_boarding",)
# The numeric fields in which 0 and empty differ, by file.
_NUMERIC = (("pathways", "traversal_time"), ("pathways", "length"), ("pathways", "stair_count"),
            ("pathways", "max_slope"), ("pathways", "min_width"), ("transfers", "min_transfer_time"))
# The left edge keeps the search linear on a long word.
_PAIR = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s,;()]+)")
_WORD = re.compile(r"[^\s,;()\[\]{}\"'`?!<>=]+")
_STRIP = ".,:;?!()\"'`"


def _small(feed: Feed, stem: str, limit: int) -> bool:
    rows = feed.rows(stem)
    return bool(rows) and len(rows) <= limit and feed.count(stem) == len(rows)


def _row_facts(feed: Feed, limit: int) -> list[Fact]:
    facts = []
    for stem in [s for s in STANDARD_FILES if feed.has(s)] + sorted(s for s in feed.tables if s not in STANDARD_FILES):
        if not _small(feed, stem, limit):
            continue
        for row in feed.rows(stem):
            fields = "; ".join(f"{name}={value}" for name, value in row.items() if name != ROW_KEY and value)
            facts.append(Fact("overview", f"row {row.get(ROW_KEY, '?')} of {stem}", fields or "empty row", "",
                              (_ref(stem, row),)))
    return facts


def _distinct_facts(feed: Feed) -> list[Fact]:
    facts = []
    for stem, column in _KEYS.items():
        rows = feed.rows(stem)
        if rows and _has_column(rows, column) and feed.count(stem) == len(rows):
            values = {_get(row, column) for row in rows} - {""}
            facts.append(Fact("overview", f"distinct {column} in {stem}", len(values), "count",
                              (_ref(stem, None, column),)))
    return facts


def _coded_facts(feed: Feed) -> list[Fact]:
    facts: list[Fact] = []
    for stem, column, table in _CODED:
        zero = column in _EMPTY_IS_ZERO
        facts += _count_by(feed, stem, column, table, empty_as="0" if zero else None,
                           empty_note="empty = 0" if zero else "empty", subject=stem)
    return facts


def _numeric_facts(feed: Feed) -> list[Fact]:
    facts = []
    for stem, column in _NUMERIC:
        rows = feed.rows(stem)
        if not rows or not _has_column(rows, column):
            continue
        zero = sum(1 for row in rows if _get(row, column) and _int(_get(row, column)) == 0)
        empty = sum(1 for row in rows if not _get(row, column))
        ref = (_ref(stem, None, column),)
        facts.append(Fact("overview", f"{stem} with {column} 0", zero, "count", ref))
        facts.append(Fact("overview", f"{stem} with {column} empty", empty, "count", ref, "not given, not zero"))
    return facts


def _absence_facts(feed: Feed) -> list[Fact]:
    """What the feed does not hold. The last one is a note of the reference, not data of the feed."""
    missing = [stem for stem in STANDARD_FILES if not feed.has(stem)]
    facts = [Fact("overview", "GTFS files that are not in the feed", ", ".join(missing) or "none",
                  note=f"{len(missing)} of the {len(STANDARD_FILES)} files of the GTFS Schedule reference")]
    facts.append(Fact("overview", "live data (GTFS Realtime) in a Schedule feed", "none",
                      note="note of the GTFS reference: GTFS Realtime is a separate feed; a Schedule feed holds the "
                           "timetable only, with no live positions or delays"))
    return facts


def _columns(feed: Feed) -> dict[str, list[str]]:
    """Field name -> the files that have it (the files whose rows are held)."""
    found: dict[str, list[str]] = {}
    for stem, rows in feed.tables.items():
        if rows and feed.count(stem) == len(rows):
            for name in rows[0]:
                if name != ROW_KEY:
                    found.setdefault(name, []).append(stem)
    return found


def _asked_values(text: str, columns: dict[str, list[str]], limit: int) -> list[tuple[str, str, bool]]:
    """(field, value, written with "=") pairs the text names: `field=value`, or a field of the feed with a value
    right after it."""
    found: list[tuple[str, str, bool]] = []
    for match in _PAIR.finditer(text):
        name, value = match.group(1).lower(), match.group(2).strip("\"'`")
        if name in columns and value:
            found.append((name, value, True))
    words = [(m.group().strip(_STRIP), m.group()) for m in _WORD.finditer(text)]
    for (word, _), (value, _) in zip(words, words[1:]):
        if word.lower() in columns and value and value.lower() != word.lower():
            found.append((word.lower(), value, False))
    return list(dict.fromkeys(found))[:max(limit, 0)]


def _value_facts(feed: Feed, text: str, cfg: AnsweringSettings) -> list[Fact]:
    columns = _columns(feed)
    facts = []
    for name, value, explicit in _asked_values(text, columns, cfg.gtfs_max_entities):
        for stem in columns[name]:
            rows = [row for row in feed.rows(stem) if _get(row, name) == value]
            if rows or explicit:
                facts.append(Fact("overview", f"rows of {stem} with {name} {value}", len(rows), "count",
                                  (_ref(stem, None, name), *(_ref(stem, row, name) for row in rows[:3]))))
    return facts


def whole_feed_facts(feed: Feed, text: str, cfg: AnsweringSettings) -> list[Fact]:
    """The facts about the feed as a whole, in the order of the sheet: what the text asks of a field and a value,
    what the feed lacks, the divisions by coded values, the zero and empty values, the numbers of keys, and the rows
    of the small tables."""
    facts = _value_facts(feed, text, cfg) + _absence_facts(feed) + _coded_facts(feed) + _numeric_facts(feed) \
        + _distinct_facts(feed) + _row_facts(feed, cfg.gtfs_small_table_rows)
    return list(dict.fromkeys(facts))

