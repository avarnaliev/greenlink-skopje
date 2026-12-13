"""The shared types of the GTFS fact sheet (family F01, 30.11.2026, experiment): the feed as plain rows, what the
question mentions, and a fact with its value, unit and the rows it comes from.

Every fact function takes a Feed and some mentions and returns a list of Fact; it never raises for a missing file,
column or row of the feed (that fact is left out) and never calls a model. The sheet builder labels the facts F1, F2,
... in order, cuts the sheet to its size limit, and turns each RowRef into an evidence locator. Nothing here or in
the fact functions knows any id, name, date or set of modes of a particular feed: those come from the question,
its Context and the reading guide at answer time.

The meanings below are the enumerations of the GTFS Schedule reference (https://gtfs.org/schedule/reference/).
"""

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

# A row of a feed file: field name (lower case, stripped) -> raw text ("" when empty or missing), plus ROW_KEY.
Row = Mapping[str, str]
# The 1-based number of the data record in its file (the header is row 0), as text; the SQL store's `_row`.
ROW_KEY = "_row"

Value = str | int | float | bool | None


@dataclass(frozen=True)
class Feed:
    """The files of one GTFS feed by stem ("stops" for stops.txt), each a tuple of rows in file order."""
    tables: Mapping[str, tuple[Row, ...]]
    # The exact number of rows of a file whose rows were not all kept (read as a stream); a file missing here has as
    # many rows as `tables` holds. `stats` holds numbers counted while streaming a file, e.g. shapes: points and
    # distinct_shape_id. Both are empty for a feed built whole, so the fact functions read the rows then.
    counts: Mapping[str, int] = field(default_factory=dict)
    stats: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    # trip_id -> (stop_id of its first row, stop_id of its last row) by stop_sequence, read while streaming stop_times,
    # for the trips that stop at a mentioned location; stats["stop_times"]["ends_complete"] 1 says they are all there.
    ends: Mapping[str, tuple[str, str]] = field(default_factory=dict)

    def rows(self, stem: str) -> tuple[Row, ...]:
        return self.tables.get(stem, ())

    def count(self, stem: str) -> int:
        """The number of rows of a file: counted while streaming, else the rows held."""
        return self.counts.get(stem, len(self.rows(stem)))

    def has(self, stem: str) -> bool:
        return stem in self.tables

    @staticmethod
    def from_csv_texts(texts: Mapping[str, str]) -> "Feed":
        """A feed from the CSV text of each file, keyed by stem; for tests and small feeds. Field names are lower
        case and stripped, values stripped, a missing value is ""."""
        tables: dict[str, tuple[Row, ...]] = {}
        for stem, text in texts.items():
            reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
            rows = []
            for number, raw in enumerate(reader, start=1):
                row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items() if k is not None}
                row[ROW_KEY] = str(number)
                rows.append(row)
            tables[stem.lower()] = tuple(rows)
        return Feed(tables)


@dataclass(frozen=True)
class RowRef:
    """Where a fact comes from: a file of the feed by stem, the 1-based data record (None: the file as a whole, e.g.
    a count), and the field (""; the whole row). The sheet builder maps the stem to the source and its locator."""
    file: str
    row: int | None = None
    field: str = ""


@dataclass(frozen=True)
class Fact:
    """One computed statement. `topic` is the section of the sheet (see TOPICS); `name` says in plain English what
    the value is, with the ids it is about (e.g. "trips active on 2026-04-05 after calendar_dates"); `unit` is "" or
    one of UNITS; `note` gives the meaning of a coded value by the GTFS reference or the reading guide."""
    topic: str
    name: str
    value: Value
    unit: str = ""
    refs: tuple[RowRef, ...] = ()
    note: str = ""
    # Skeleton v2 (30.11.2026): the fact as one plain sentence in the shape of an answer, with the meaning of a coded
    # value and the unit written out (e.g. "Bicycles on trip X: not allowed (bikes_allowed = 2)."). When it is set,
    # the sheet shows it instead of name/value/unit/note; those stay for the evidence claim and the program.
    sentence: str = ""
    # Value guard (1.12.2026): the key values the sentence carries (a number, an id, a code, a date, a time), as they
    # are written in it; filled by the provider. A fact without them is not guarded.
    keys: tuple[str, ...] = ()

    def render(self, label: str) -> str:
        """One line of the sheet, e.g. `F3 [date] trips active on 2026-04-05 after calendar_dates: 12 count`, or
        `F3 <sentence>` when the fact has a sentence."""
        if self.sentence:
            return f"{label} {self.sentence}"
        unit = f" {self.unit}" if self.unit else ""
        note = f" ({self.note})" if self.note else ""
        return f"{label} [{self.topic}] {self.name}: {_text(self.value)}{unit}{note}"


TOPICS = ("overview", "date", "trip", "transfer", "location", "distance", "route", "departure")
UNITS = ("count", "s", "m", "date", "time", "datetime")


@dataclass(frozen=True)
class ModeSet:
    """A named set of pathway_mode values a question or its Context allows (e.g. a routing model without stairs)."""
    name: str
    modes: frozenset[int]


@dataclass(frozen=True)
class TripBinding:
    """A trip the Context labels (the words before its id, lower case) and the service day of its sentence."""
    label: str
    trip: str
    day: date | None = None


@dataclass(frozen=True)
class PairBinding:
    """Two trips the Context joins with an arrow or "to", its label, and the stop of the place that follows ("")."""
    label: str
    first: str
    second: str
    station: str = ""


@dataclass(frozen=True)
class Mentions:
    """What a question and its Context mention, each value checked against the feed (ids exist in their file).
    `stops` holds ids of stops.txt of any location_type. Times are "HH:MM:SS" (hours may be 24 or more)."""
    stops: tuple[str, ...] = ()
    trips: tuple[str, ...] = ()
    routes: tuple[str, ...] = ()
    services: tuple[str, ...] = ()
    pathways: tuple[str, ...] = ()
    levels: tuple[str, ...] = ()
    dates: tuple[date, ...] = ()
    times: tuple[str, ...] = ()
    radii_m: tuple[float, ...] = ()
    # location_type values the question looks for near a stop (e.g. 2 for "nearest entrance").
    wanted_types: tuple[int, ...] = ()
    mode_sets: tuple[ModeSet, ...] = ()
    buffer_s: int | None = None
    depart_at: str | None = None
    # Decimals for distances as the Context asks; None: the sheet keeps DEFAULT_DISTANCE_DECIMALS.
    decimals: int | None = None
    # What the Question itself names (ids of any kind) and the dates it asks, as against the Context, which often
    # lists everything of the extract; the sheet puts what the Question names first.
    from_question: tuple[str, ...] = ()
    question_dates: tuple[date, ...] = ()
    # The stations anchored by an exact id or a whole name: only inside them a part of a name counts (entities.py).
    anchors: tuple[str, ...] = ()
    # What the Context binds (01.12.2026): (phrase, id) for a phrase with a role or a name next to an id; the id of the
    # centre of a circle; the name of the default set of modes (its sets are in mode_sets).
    aliases: tuple[tuple[str, str], ...] = ()
    centre: str = ""
    default_set: str = ""
    # The locations a part names by a role and a number or a short code inside an anchored station (not by a name).
    local: tuple[str, ...] = ()
    # What the Context says of trips (1.12.2026): the labelled trips with their service day, and the pairs of trips.
    trip_bindings: tuple[TripBinding, ...] = ()
    trip_pairs: tuple[PairBinding, ...] = ()
    extra: Mapping[str, str] = field(default_factory=dict)


DEFAULT_DISTANCE_DECIMALS = 2

# Enumerations of the GTFS Schedule reference. A value outside a map is shown raw, with "not in the GTFS reference".
LOCATION_TYPE = {0: "stop or platform", 1: "station", 2: "entrance/exit", 3: "generic node", 4: "boarding area"}
PATHWAY_MODE = {1: "walkway", 2: "stairs", 3: "moving sidewalk/travelator", 4: "escalator", 5: "elevator",
                6: "fare gate", 7: "exit gate"}
TRANSFER_TYPE = {0: "recommended transfer point", 1: "timed transfer", 2: "requires a minimum transfer time",
                 3: "transfer not possible", 4: "in-seat transfer (stay on board)",
                 5: "in-seat transfer not allowed (must alight and re-board)"}
ROUTE_TYPE = {0: "tram/light rail", 1: "subway/metro", 2: "rail", 3: "bus", 4: "ferry", 5: "cable tram",
              6: "aerial lift", 7: "funicular", 11: "trolleybus", 12: "monorail"}
WHEELCHAIR_ACCESSIBLE = {0: "no information", 1: "can accommodate at least one wheelchair", 2: "no wheelchair"}
BIKES_ALLOWED = {0: "no information", 1: "at least one bicycle allowed", 2: "no bicycles allowed"}
WHEELCHAIR_BOARDING = {0: "no information", 1: "some wheelchair boarding possible", 2: "wheelchair boarding not possible"}
EXCEPTION_TYPE = {1: "service added", 2: "service removed"}
DIRECTION_ID = {0: "one direction (e.g. outbound)", 1: "opposite direction (e.g. inbound)"}
NOT_IN_REFERENCE = "not in the GTFS reference"


def meaning(table: Mapping[int, str], raw: str, *, empty: str = "empty") -> str:
    """The meaning of a raw coded value by `table`; `empty` for "", NOT_IN_REFERENCE for anything else unknown."""
    text = raw.strip()
    if not text:
        return empty
    try:
        return table.get(int(text), NOT_IN_REFERENCE)
    except ValueError:
        return NOT_IN_REFERENCE


def _text(value: Value) -> str:
    if value is None:
        return "not given"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)
