"""Multi-feed GTFS extension (group G3, Part B): cross-feed comparisons, schema/calendar
audits, and multi-operator 1- or 2-leg itinerary routing when a question has 2+ GTFS feeds
that single-feed selection cannot narrow to one.

Single-feed questions (all K01 and already-handled K18 questions) NEVER enter this module;
it is called solely as a fallback when `find_feed` raises `FeedError(AMBIGUOUS_FEED)`.
"""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.answering.question_values import question_dates
from genai_skopje.dataset import Question, Source
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.core import _parse_date, services_on
from genai_skopje.gtfs.facts import ROW_KEY, Fact, Feed, Row, RowRef
from genai_skopje.gtfs.load import (AMBIGUOUS_FEED, Candidate, FeedError, LoadedFeed, add_stop_times,
                                    candidates, read_candidate)
from genai_skopje.gtfs.pathways import format_time, parse_time
from genai_skopje.gtfs.stream import StopTimeFilter
from genai_skopje.gtfs.yearless import yearless_dates
from genai_skopje.locators import Header, LocatorError, Member, Row as RowLoc, format_locator
from genai_skopje.retrieval.guides import Guide

MULTI_NOTES = (
    "The files contain multiple GTFS feeds (separate operators or timetable versions). "
    "Times past 24:00:00 fall on the next calendar day. Absence of optional files or columns "
    "(such as fare files or accessibility fields) means the data is not published, not zero or free. "
    "All counts, comparisons, and itineraries in the facts were computed across all feeds by the program."
)

MULTI_KINDS = (
    Kind("multi_catalog", "Comparison and union of stops or routes across multiple GTFS feeds: row totals, "
                          "overlap, distinct IDs, additional IDs per feed, and physical-stop checks."),
    Kind("multi_audit", "Cross-feed verification of optional GTFS schema columns, fare files, and calendar "
                        "date-range validity (including next-day service checks)."),
    Kind("multi_itinerary", "Direct and two-leg scheduled journeys across multiple GTFS feeds, checking "
                            "directional departures, boarding/alighting restrictions, and minimum transfer times."),
)

_FARE_STEMS = ("fare_attributes", "fare_rules", "fare_products", "fare_leg_rules",
               "fare_transfer_rules", "fare_media")
_WEEKDAY_COLS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY_SHORT = (("monday", "Mon"), ("tuesday", "Tue"), ("wednesday", "Wed"), ("thursday", "Thu"),
                  ("friday", "Fri"), ("saturday", "Sat"), ("sunday", "Sun"))
_WORD_RE = re.compile(r"[^\W_]+")
_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}:\d{2}(?::\d{2})?)(?!\d)")
_FROM_TO_RE = re.compile(r"\bfrom\s+([^?.!;,]{2,60}?)\s+to\s+([^?.!;,]{2,60}?)(?:\s+in\b|\s+on\b|\s+under\b|[?.!;,]|$)", re.IGNORECASE)
_MIN_XFER_RE = re.compile(
    r"(?:at\s+least|minimum(?:\s+of)?|allow(?:\s+at\s+least)?)\s+"
    r"(\d{1,4}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty)\s*"
    r"(?:-\s*)?(minutes?|mins?|seconds?|secs?)\b",
    re.IGNORECASE,
)
_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
}
_FEED_CACHE: dict[tuple, LoadedFeed] = {}
_FEED_CACHE_LIMIT = 16


def _safe_int(text: str) -> int | None:
    s = text.strip()
    if not s or len(s) > 18 or not (s.isascii() and s.isdecimal()):
        return None
    return int(s)


def _norm_name(text: str) -> str:
    return " ".join(text.strip().upper().split())


def _base_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for w in _WORD_RE.findall(text.lower()):
        out.add(w)
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            out.add(w[:-1])
    return out


def _has_cue(text: str, cues: Sequence[str], *, tokens: set[str] | None = None, lowered: str | None = None) -> bool:
    if not cues or not text:
        return False
    low = text.lower() if lowered is None else lowered
    toks = _base_tokens(low) if tokens is None else tokens
    for cue in cues:
        c = cue.strip().lower()
        if not c:
            continue
        if " " not in c and "-" not in c and "/" not in c:
            if c in toks:
                return True
        elif re.search(rf"(?<!\w){re.escape(c)}(?!\w)", low) is not None:
            return True
    return False


def _ref(feed_idx: int, stem: str, row: int | None = None, field: str = "") -> RowRef:
    return RowRef(file=f"{feed_idx}:{stem}", row=row, field=field)


def _row_num(row: Row) -> int | None:
    return _safe_int(row.get(ROW_KEY, ""))


def _load_phase1(cand: Candidate, data_dir: Path, settings: RunSettings, cache_dir: Path | None) -> LoadedFeed:
    cfg = settings.answering
    key = (str(data_dir), cand.name, tuple(sorted((stem, src.source_id, src.sha256, member)
                                                  for stem, (src, member) in cand.files.items())))
    if key not in _FEED_CACHE:
        if len(_FEED_CACHE) >= _FEED_CACHE_LIMIT:
            _FEED_CACHE.pop(next(iter(_FEED_CACHE)))
        _FEED_CACHE[key] = read_candidate(
            cand, None, data_dir, settings.readers,
            max_file_bytes=cfg.gtfs_max_file_bytes,
            max_rows=cfg.gtfs_max_rows,
            cache_dir=cache_dir,
        )
    return _FEED_CACHE[key]


def _feed_label(loaded: LoadedFeed, idx: int) -> str:
    agencies = loaded.feed.rows("agency")
    ag_name = agencies[0].get("agency_name", "").strip() if agencies else ""
    base = loaded.name or f"feed_{idx + 1}"
    return f"{base} ({ag_name})" if ag_name else base


def _short_time(raw: str) -> str:
    """Ensure HH:MM:SS representation for keys and display."""
    sec = parse_time(raw)
    return format_time(sec) if sec is not None else raw.strip()


def _parse_times_in(text: str) -> tuple[int, ...]:
    out: list[int] = []
    for m in _TIME_RE.finditer(text):
        raw = m.group(1)
        if raw.count(":") == 1:
            raw = raw + ":00"
        sec = parse_time(raw)
        if sec is not None and sec not in out:
            out.append(sec)
    return tuple(out)


def _parse_min_transfer_s(text: str) -> int:
    m = _MIN_XFER_RE.search(text)
    if m is None:
        return 0
    raw_num = m.group(1).lower()
    num = _NUM_WORDS.get(raw_num, _safe_int(raw_num) or 0)
    unit = m.group(2).lower()
    return num * 60 if unit.startswith("min") else num


def _match_routes_in(feeds: Sequence[LoadedFeed], text: str) -> tuple[str, ...]:
    all_rids = sorted({
        row.get("route_id", "").strip()
        for lf in feeds for row in lf.feed.rows("routes")
        if row.get("route_id", "").strip()
    }, key=len, reverse=True)
    if not all_rids or not text:
        return ()
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for rid in all_rids:
        m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(rid)}(?![A-Za-z0-9_])", text, re.IGNORECASE)
        if m is not None and rid not in seen:
            found.append((m.start(), rid))
            seen.add(rid)
    found.sort(key=lambda item: item[0])
    return tuple(rid for _, rid in found)


def _match_stop_ids_for_aliases(feeds: Sequence[LoadedFeed], aliases: Sequence[str]) -> dict[int, set[str]]:
    """Map feed_idx -> matching stop_ids for a group of stop-name aliases (exact match preferred over substring)."""
    norm_aliases = [_norm_name(a) for a in aliases if _norm_name(a)]
    if not norm_aliases:
        return {}
    exact: dict[int, set[str]] = defaultdict(set)
    substr: dict[int, set[str]] = defaultdict(set)
    for f_idx, lf in enumerate(feeds):
        for row in lf.feed.rows("stops"):
            sid = row.get("stop_id", "").strip()
            sname = _norm_name(row.get("stop_name", ""))
            if not sid or not sname:
                continue
            if any(sname == a for a in norm_aliases):
                exact[f_idx].add(sid)
            elif any(a in sname for a in norm_aliases if len(a) >= 4):
                substr[f_idx].add(sid)
    return dict(exact) if any(exact.values()) else dict(substr)


def _extract_corridor(feeds: Sequence[LoadedFeed], question: Question) -> list[tuple[str, dict[int, set[str]]]]:
    """Extract ordered stop groups [(label, {feed_idx: {stop_ids}}), ...] from Context arrows or Question 'from X to Y'."""
    for src_text in (question.context, question.question):
        if "→" not in src_text and "->" not in src_text:
            continue
        for clause in re.split(r"[\n.?!;]+", src_text):
            if "→" not in clause and "->" not in clause:
                continue
            chain = clause.split(":", 1)[1] if ":" in clause else clause
            raw_segs = [seg.strip() for seg in re.split(r"→|->", chain) if seg.strip()]
            groups: list[tuple[str, dict[int, set[str]]]] = []
            for seg in raw_segs:
                aliases = [a.strip() for a in seg.split("/") if a.strip()]
                matched = _match_stop_ids_for_aliases(feeds, aliases)
                if matched:
                    groups.append((seg, matched))
            if len(groups) >= 2:
                return groups

    # Fallback: "from X to Y" in Question
    if "from " in question.question.lower():
        m2 = _FROM_TO_RE.search(question.question)
        if m2 is not None:
            g1 = _match_stop_ids_for_aliases(feeds, [m2.group(1)])
            g2 = _match_stop_ids_for_aliases(feeds, [m2.group(2)])
            if g1 and g2:
                return [(m2.group(1).strip(), g1), (m2.group(2).strip(), g2)]

    return []


def _service_date(question: Question, cfg: AnsweringSettings) -> date | None:
    """Return the explicit service date from Question or Context; never invent a date from feed calendars."""
    dates = sorted(set(question_dates(question.question, question.context))
                   | set(yearless_dates(question.question, question.context, None, cfg.gtfs_max_entities)))
    return dates[0] if dates else None


@dataclass(frozen=True)
class _Leg:
    feed_idx: int
    route_id: str
    trip_id: str
    dep_s: int
    arr_s: int
    dep_raw: str
    arr_raw: str
    orig_stop: str
    dest_stop: str
    orig_row: int | None
    dest_row: int | None


def _active_trips_of(feed: Feed, day: date | None) -> set[str]:
    trips = feed.rows("trips")
    if day is None:
        return {r.get("trip_id", "").strip() for r in trips if r.get("trip_id", "").strip()}
    active_svcs = services_on(feed, day).active
    return {
        r.get("trip_id", "").strip()
        for r in trips
        if r.get("trip_id", "").strip() and r.get("service_id", "").strip() in active_svcs
    }


def _find_legs(
    feeds: Sequence[LoadedFeed],
    orig_map: Mapping[int, set[str]],
    dest_map: Mapping[int, set[str]],
    day: date | None,
    *,
    route_filter: set[str] | None = None,
    min_dep_s: int = 0,
) -> list[_Leg]:
    """Find all active scheduled legs orig -> dest respecting stop_sequence and pickup/drop_off restrictions."""
    legs: list[_Leg] = []
    for f_idx, lf in enumerate(feeds):
        origs = orig_map.get(f_idx, set())
        dests = dest_map.get(f_idx, set())
        if not origs or not dests:
            continue
        feed = lf.feed
        active_tids = _active_trips_of(feed, day)
        trip_route = {
            r.get("trip_id", "").strip(): r.get("route_id", "").strip()
            for r in feed.rows("trips")
            if r.get("trip_id", "").strip() in active_tids
        }
        if route_filter:
            trip_route = {tid: rid for tid, rid in trip_route.items() if rid in route_filter}
        if not trip_route:
            continue

        by_trip: dict[str, list[tuple[int, Row]]] = defaultdict(list)
        for row in feed.rows("stop_times"):
            tid = row.get("trip_id", "").strip()
            if tid not in trip_route:
                continue
            sid = row.get("stop_id", "").strip()
            if sid not in origs and sid not in dests:
                continue
            seq = _safe_int(row.get("stop_sequence", ""))
            if seq is None:
                continue
            by_trip[tid].append((seq, row))

        for tid, items in by_trip.items():
            items.sort(key=lambda item: item[0])
            rid = trip_route[tid]
            for i, (seq1, r1) in enumerate(items):
                if r1.get("stop_id", "").strip() not in origs:
                    continue
                if r1.get("pickup_type", "").strip() == "1":
                    continue
                dep_raw = r1.get("departure_time", "").strip() or r1.get("arrival_time", "").strip()
                dep_s = parse_time(dep_raw)
                if dep_s is None or dep_s < min_dep_s:
                    continue
                for seq2, r2 in items[i + 1:]:
                    if seq2 <= seq1:
                        continue
                    if r2.get("stop_id", "").strip() not in dests:
                        continue
                    if r2.get("drop_off_type", "").strip() == "1":
                        continue
                    arr_raw = r2.get("arrival_time", "").strip() or r2.get("departure_time", "").strip()
                    arr_s = parse_time(arr_raw)
                    if arr_s is None or arr_s < dep_s:
                        continue
                    legs.append(_Leg(
                        feed_idx=f_idx,
                        route_id=rid,
                        trip_id=tid,
                        dep_s=dep_s,
                        arr_s=arr_s,
                        dep_raw=_short_time(dep_raw),
                        arr_raw=_short_time(arr_raw),
                        orig_stop=r1.get("stop_id", "").strip(),
                        dest_stop=r2.get("stop_id", "").strip(),
                        orig_row=_row_num(r1),
                        dest_row=_row_num(r2),
                    ))
    legs.sort(key=lambda l: (l.dep_s, l.arr_s, l.route_id, l.trip_id))
    return legs


# ------------------------------------------------------------------ kind 1: multi_catalog

def _facts_multi_catalog(feeds: Sequence[LoadedFeed], part: str, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    low = part.lower()
    toks = _base_tokens(low)
    asks_stops = _has_cue(part, cfg.gtfs_multi_stop_words, tokens=toks, lowered=low)
    asks_routes = _has_cue(part, cfg.gtfs_multi_route_words, tokens=toks, lowered=low)
    facts: list[Fact] = []

    if asks_stops or not asks_routes:
        if not all(lf.feed.has("stops") for lf in feeds):
            return []
        per_feed_counts: list[tuple[str, int, int]] = []
        id_sets: list[set[str]] = []
        coord_to_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
        name_to_ids: dict[str, set[str]] = defaultdict(set)
        parent_filled = 0
        refs: list[RowRef] = []

        for f_idx, lf in enumerate(feeds):
            rows = lf.feed.rows("stops")
            ids = {r.get("stop_id", "").strip() for r in rows if r.get("stop_id", "").strip()}
            per_feed_counts.append((_feed_label(lf, f_idx), len(rows), len(ids)))
            id_sets.append(ids)
            refs.append(_ref(f_idx, "stops", None))
            for r in rows:
                sid = r.get("stop_id", "").strip()
                lat = r.get("stop_lat", "").strip()
                lon = r.get("stop_lon", "").strip()
                sname = _norm_name(r.get("stop_name", ""))
                if lat and lon and sid:
                    coord_to_ids[(lat, lon)].add(sid)
                if sname and sid:
                    name_to_ids[sname].add(sid)
                if r.get("parent_station", "").strip():
                    parent_filled += 1

        total_rows = sum(c[1] for c in per_feed_counts)
        union_ids: set[str] = set().union(*id_sets) if id_sets else set()
        overlap_n = sum(len(s) for s in id_sets) - len(union_ids)
        distinct_coords = len(coord_to_ids)
        multi_id_coords = sum(1 for v in coord_to_ids.values() if len(v) > 1)
        distinct_names = len(name_to_ids)

        phys_note = (
            f"It cannot be treated as a count of physical stops: across the {len(union_ids)} distinct stop_ids "
            f"there are only {distinct_coords} distinct (lat, lon) coordinate pairs ({multi_id_coords} coordinates "
            f"share multiple stop_ids) and {distinct_names} distinct stop names (parent_station populated on "
            f"{parent_filled} rows)."
            if multi_id_coords > 0 or distinct_coords < len(union_ids)
            else f"Each of the {len(union_ids)} distinct stop_ids has unique coordinates ({distinct_coords})."
        )
        per_desc = " + ".join(f"{name}: {rows}" for name, rows, _ in per_feed_counts)
        facts.append(Fact(
            topic="overview",
            name="distinct stop IDs across feeds",
            value=len(union_ids),
            unit="count",
            refs=tuple(refs[:3]),
            sentence=(f"Concatenating stops.txt across the {len(feeds)} feeds gives {total_rows} rows "
                      f"({per_desc}), representing {len(union_ids)} distinct stop_ids ({overlap_n} shared across "
                      f"feeds). {phys_note}"),
            keys=(str(len(union_ids)), str(overlap_n), str(distinct_coords), "cannot"),
        ))

    if asks_routes or not asks_stops:
        if not all(lf.feed.has("routes") for lf in feeds):
            return []
        route_sets: list[set[str]] = []
        per_desc_bits: list[str] = []
        refs = []
        for f_idx, lf in enumerate(feeds):
            rids = {r.get("route_id", "").strip() for r in lf.feed.rows("routes") if r.get("route_id", "").strip()}
            route_sets.append(rids)
            per_desc_bits.append(f"{_feed_label(lf, f_idx)}: {len(rids)} routes")
            refs.append(_ref(f_idx, "routes", None))
        union_routes: set[str] = set().union(*route_sets) if route_sets else set()
        first_set = route_sets[0] if route_sets else set()
        additional = union_routes - first_set
        overlap = set.intersection(*route_sets) if len(route_sets) >= 2 else set()
        if not additional:
            sent = (f"Feed 1 alone covers all {len(union_routes)} distinct route_ids (yes): "
                    f"{', '.join(per_desc_bits)}; combined union has {len(union_routes)} distinct route_ids "
                    f"(overlap {len(overlap)}), with 0 additional route_ids in the other feed(s).")
            keys = tuple(dict.fromkeys([str(len(union_routes)), str(len(first_set)), "yes"]))[:4]
        else:
            sent = (f"Feed 1 alone is not enough (no): {', '.join(per_desc_bits)}; "
                    f"combined union has {len(union_routes)} distinct route_ids (overlap {len(overlap)}), "
                    f"so the other feed(s) contribute {len(additional)} additional route_ids beyond feed 1.")
            keys = tuple(dict.fromkeys([str(len(additional)), str(len(union_routes)), str(len(first_set)), "no"]))[:4]
        facts.append(Fact(
            topic="route",
            name="routes across multiple feeds",
            value=len(additional),
            unit="count",
            refs=tuple(refs[:3]),
            sentence=sent,
            keys=keys,
        ))

    if asks_routes and not asks_stops and len(facts) > 1:
        facts.reverse()
    return facts[:limit]


# ------------------------------------------------------------------ kind 2: multi_audit

def _facts_multi_audit(feeds: Sequence[LoadedFeed], question: Question, part: str,
                       cfg: AnsweringSettings, limit: int) -> list[Fact]:
    low = part.lower()
    toks = _base_tokens(low)
    asks_wheelchair = _has_cue(part, cfg.gtfs_wheelchair_words, tokens=toks, lowered=low)
    asks_fare = _has_cue(part, cfg.gtfs_multi_fare_words, tokens=toks, lowered=low)
    asks_cal = _has_cue(part, cfg.gtfs_multi_calendar_words, tokens=toks, lowered=low)

    facts: list[Fact] = []

    if asks_wheelchair:
        if not all(lf.feed.has("trips") and lf.feed.has("stops") for lf in feeds):
            return []
        found_cols: list[str] = []
        refs: list[RowRef] = []
        for f_idx, lf in enumerate(feeds):
            for stem, col in (("trips", "wheelchair_accessible"), ("stops", "wheelchair_boarding")):
                rows = lf.feed.rows(stem)
                refs.append(_ref(f_idx, stem, None))
                if rows and col in rows[0]:
                    non_empty = sum(1 for r in rows if r.get(col, "").strip() not in ("", "0"))
                    found_cols.append(f"{_feed_label(lf, f_idx)} {stem}.{col} (non-zero rows: {non_empty})")
        if not found_cols:
            facts.append(Fact(
                topic="overview",
                name="wheelchair accessibility column availability",
                value=False,
                refs=tuple(refs[:3]),
                sentence=(f"No: wheelchair accessibility cannot be promised from these {len(feeds)} GTFS feeds. "
                          f"Checked trips.txt and stops.txt in every feed: neither wheelchair_accessible nor "
                          f"wheelchair_boarding column is present."),
                keys=("cannot", "neither"),
            ))
        else:
            facts.append(Fact(
                topic="overview",
                name="wheelchair accessibility column availability",
                value=True,
                refs=tuple(refs[:3]),
                sentence="Accessibility columns found across feeds: " + "; ".join(found_cols) + ".",
                keys=(str(len(found_cols)),),
            ))

    if asks_fare:
        if not all(lf.feed.has("agency") for lf in feeds):
            return []
        fare_found: list[str] = []
        refs = []
        for f_idx, lf in enumerate(feeds):
            refs.append(_ref(f_idx, "agency", None))
            for stem in _FARE_STEMS:
                if lf.feed.has(stem):
                    fare_found.append(f"{_feed_label(lf, f_idx)}/{stem}.txt ({lf.feed.count(stem)} rows)")
        if not fare_found:
            facts.append(Fact(
                topic="overview",
                name="fare file availability across feeds",
                value=False,
                refs=tuple(refs[:3]),
                sentence=(f"The journey cost is not given in any of the {len(feeds)} GTFS feeds (checked every "
                          f"archive: no fare_attributes.txt, fare_rules.txt, or GTFS-Fares v2 files exist). "
                          f"No, missing fare files do not mean the service is free: fare data is simply omitted."),
                keys=("not given", "not mean", "free", "omitted"),
            ))
        else:
            facts.append(Fact(
                topic="overview",
                name="fare file availability across feeds",
                value=True,
                refs=tuple(refs[:3]),
                sentence="Fare tables present: " + "; ".join(fare_found) + ".",
                keys=(str(len(fare_found)),),
            ))

    if asks_cal:
        if not all(lf.feed.has("calendar") or lf.feed.has("calendar_dates") for lf in feeds):
            return []
        ref_day = _service_date(question, cfg)
        if ref_day is None:
            return []
        next_day = ref_day + timedelta(days=1)
        next_wd_col = _WEEKDAY_COLS[next_day.weekday()]
        cal_notes: list[str] = []
        next_active_total = 0
        ref_active_total = 0
        refs = []
        date_ranges: list[str] = []
        all_cal_rows: list[Row] = []
        next_in_range = 0
        next_wd_on = 0
        cd_adds_next = 0
        cd_removes_next = 0

        for f_idx, lf in enumerate(feeds):
            cal_rows = lf.feed.rows("calendar")
            cd_rows = lf.feed.rows("calendar_dates")
            if lf.feed.has("calendar"):
                refs.append(_ref(f_idx, "calendar", _row_num(cal_rows[0]) if cal_rows else None))
            else:
                refs.append(_ref(f_idx, "calendar_dates", _row_num(cd_rows[0]) if cd_rows else None))
            ref_active_total += len(services_on(lf.feed, ref_day).active)
            next_active_total += len(services_on(lf.feed, next_day).active)

            for cd in cd_rows:
                if _parse_date(cd.get("date", "")) == next_day:
                    ex_type = cd.get("exception_type", "").strip()
                    if ex_type == "1":
                        cd_adds_next += 1
                    elif ex_type == "2":
                        cd_removes_next += 1

            for cr in cal_rows:
                all_cal_rows.append(cr)
                sd = _parse_date(cr.get("start_date", ""))
                ed = _parse_date(cr.get("end_date", ""))
                if sd is not None and ed is not None and sd <= next_day <= ed:
                    next_in_range += 1
                if cr.get(next_wd_col, "").strip() == "1":
                    next_wd_on += 1

            for cr in cal_rows[:2]:
                s_raw, e_raw = cr.get("start_date", "").strip(), cr.get("end_date", "").strip()
                sd, ed = _parse_date(s_raw), _parse_date(e_raw)
                s_fmt = sd.isoformat() if sd else s_raw
                e_fmt = ed.isoformat() if ed else e_raw
                date_ranges.append(s_fmt)
                flag_bits = "".join(cr.get(c, "0").strip() for c in _WEEKDAY_COLS)
                enabled_days = [short for col, short in _WEEKDAY_SHORT if cr.get(col, "").strip() == "1"]
                days_desc = "Mon-Sun" if len(enabled_days) == 7 else (",".join(enabled_days) if enabled_days else "none")
                cal_notes.append(
                    f"{_feed_label(lf, f_idx)}: start_date={s_fmt}, end_date={e_fmt}, "
                    f"active_weekdays={days_desc} ({flag_bits}), calendar_dates_rows={len(cd_rows)}"
                )
            if not cal_rows:
                cal_notes.append(f"{_feed_label(lf, f_idx)}: calendar.txt absent, calendar_dates_rows={len(cd_rows)}")

        next_s = next_day.isoformat()
        ref_s = ref_day.isoformat()
        if next_active_total == 0:
            all_days_enabled = bool(all_cal_rows) and all(
                all(cr.get(c, "").strip() == "1" for c in _WEEKDAY_COLS) for cr in all_cal_rows
            )
            if all_cal_rows and next_in_range == 0:
                if all_days_enabled:
                    reason = (f"every calendar.txt row enables Mon-Sun (1111111), but {next_s} falls outside "
                              f"the start_date..end_date span in every feed")
                elif next_wd_on > 0:
                    reason = f"{next_s} falls outside the start_date..end_date span in every feed"
                else:
                    reason = (f"{next_s} is both outside the start_date..end_date span and disabled on "
                              f"{next_wd_col} in calendar.txt")
            elif all_cal_rows and next_wd_on == 0 and cd_adds_next == 0:
                reason = f"the {next_wd_col} flag is 0 in calendar.txt and no calendar_dates.txt exception adds service"
            elif cd_removes_next > 0:
                reason = f"calendar_dates.txt removes service on {next_s} (exception_type=2)"
            else:
                reason = f"no service is active on {next_s} under calendar.txt and calendar_dates.txt"
            facts.append(Fact(
                topic="date",
                name="calendar validity for next day",
                value=False,
                refs=tuple(refs[:3]),
                sentence=(f"No: this schedule cannot be used for {next_s} (0 active services on {next_s} "
                          f"across all {len(feeds)} feeds, vs {ref_active_total} active on {ref_s}); {reason}: "
                          + "; ".join(cal_notes) + "."),
                keys=("cannot", next_s, ref_s, "0 active"),
            ))
        elif cal_notes:
            facts.append(Fact(
                topic="date",
                name="calendar date coverage across feeds",
                value=next_active_total,
                refs=tuple(refs[:3]),
                sentence=(f"Calendar validity across {len(feeds)} feeds ({next_active_total} active services on "
                          f"{next_s}): " + "; ".join(cal_notes) + "."),
                keys=tuple(dict.fromkeys([str(next_active_total), *date_ranges[:2]]))[:4],
            ))

    return facts[:limit]


# ------------------------------------------------------------------ kind 3: multi_itinerary

def _facts_multi_itinerary(feeds: Sequence[LoadedFeed], question: Question, part: str,
                           cfg: AnsweringSettings, limit: int) -> list[Fact]:
    if not all(
        lf.feed.has("stops") and lf.feed.has("routes") and lf.feed.has("trips")
        and lf.feed.has("stop_times") and (lf.feed.has("calendar") or lf.feed.has("calendar_dates"))
        for lf in feeds
    ):
        return []
    corridor = _extract_corridor(feeds, question)
    if len(corridor) < 2:
        return []
    day = _service_date(question, cfg)
    if day is None:
        return []
    min_xfer_s = _parse_min_transfer_s(f"{question.question}\n{question.context}")
    times = _parse_times_in(part)
    routes = _match_routes_in(feeds, part)
    low = part.lower()
    toks = _base_tokens(low)

    # Mode A: Specific two-leg connection validation (e.g. route1 arriving at t1 -> route2 leaving at t2)
    if len(corridor) >= 3 and len(routes) >= 2 and len(times) >= 2:
        r1_id, r2_id = routes[0], routes[1]
        t_arr_target, t_dep_target = times[0], times[1]
        leg1s = _find_legs(feeds, corridor[0][1], corridor[1][1], day, route_filter={r1_id})
        leg2s = _find_legs(feeds, corridor[1][1], corridor[2][1], day, route_filter={r2_id})
        m1 = next((l for l in leg1s if l.arr_s == t_arr_target), None)
        m2 = next((l for l in leg2s if l.dep_s == t_dep_target), None)
        if m1 is not None and m2 is not None:
            gap_s = m2.dep_s - m1.arr_s
            gap_min = gap_s // 60
            req_min = min_xfer_s // 60
            valid = gap_s >= min_xfer_s
            refs = (
                _ref(m1.feed_idx, "stop_times", m1.dest_row),
                _ref(m2.feed_idx, "stop_times", m2.orig_row),
            )
            # Find next valid onward leg from m1's arrival
            all_leg2s = _find_legs(feeds, corridor[1][1], corridor[2][1], day, min_dep_s=m1.arr_s + min_xfer_s)
            nxt = min(all_leg2s, key=lambda l: (l.arr_s, l.dep_s)) if all_leg2s else None
            nxt_note = (f" The earliest valid onward bus after {m1.arr_raw} is {nxt.route_id} departing "
                        f"{nxt.dep_raw} and arriving {nxt.arr_raw} (gap {(nxt.dep_s - m1.arr_s) // 60} minutes)."
                        if nxt is not None else "")
            if not valid:
                short_min = (min_xfer_s - gap_s) // 60
                sent = (f"No: you cannot use that connection. {m1.route_id} (trip {m1.trip_id}) reaches "
                        f"{corridor[1][0]} at {m1.arr_raw} and {m2.route_id} (trip {m2.trip_id}) departs at "
                        f"{m2.dep_raw}, leaving only {gap_min} minutes ({gap_s} seconds), which is {short_min} "
                        f"minutes below the minimum transfer rule of {req_min} minutes.{nxt_note}")
                keys = ("cannot", f"{gap_min} minutes", f"{req_min} minutes", m1.arr_raw)
            else:
                sent = (f"Yes: that connection is valid. {m1.route_id} reaches {corridor[1][0]} at {m1.arr_raw} "
                        f"and {m2.route_id} departs at {m2.dep_raw}, giving {gap_min} minutes (meeting the "
                        f"minimum transfer rule of {req_min} minutes), arriving at {corridor[2][0]} at {m2.arr_raw}.")
                keys = ("valid", f"{gap_min} minutes", m2.arr_raw, m1.arr_raw)
            return [Fact(topic="transfer", name="named two-leg connection check", value=valid,
                         refs=refs, sentence=sent, keys=keys)][:limit]

    # Mode B: First and last directional departures (2-group corridor ONLY when no departure time is given)
    asks_first_last = _has_cue(part, cfg.gtfs_multi_first_last_words, tokens=toks, lowered=low)
    if len(corridor) == 2 and not times and asks_first_last:
        legs = _find_legs(feeds, corridor[0][1], corridor[1][1], day)
        if not legs:
            return []
        first_l, last_l = legs[0], legs[-1]
        refs = (
            _ref(first_l.feed_idx, "stop_times", first_l.orig_row),
            _ref(last_l.feed_idx, "stop_times", last_l.orig_row),
        )
        sent = (f"In the {corridor[0][0]} to {corridor[1][0]} direction on {day.isoformat()}, "
                f"there are {len(legs)} scheduled departures: the first departs at {first_l.dep_raw} "
                f"(route {first_l.route_id}, arrives {first_l.arr_raw}) and the last departs at {last_l.dep_raw} "
                f"(route {last_l.route_id}, arrives {last_l.arr_raw}). Reverse-direction trips are excluded.")
        return [Fact(
            topic="departure",
            name="first and last directional departures",
            value=f"{first_l.dep_raw} - {last_l.dep_raw}",
            refs=refs,
            sentence=sent,
            keys=(first_l.dep_raw, last_l.dep_raw, first_l.route_id, str(len(legs))),
        )][:limit]

    # Mode C: Earliest arrival 1-leg or 2-leg itinerary from min_dep_s
    min_dep_s = times[0] if times else 0
    if len(corridor) >= 3:
        direct = _find_legs(feeds, corridor[0][1], corridor[-1][1], day, min_dep_s=min_dep_s)
        leg1s = _find_legs(feeds, corridor[0][1], corridor[1][1], day, min_dep_s=min_dep_s)
        leg2s = _find_legs(feeds, corridor[1][1], corridor[2][1], day)
        itins: list[tuple[int, int, _Leg, _Leg | None]] = [(l.arr_s, l.dep_s, l, None) for l in direct]
        for l1 in leg1s:
            for l2 in leg2s:
                if l2.dep_s - l1.arr_s >= min_xfer_s:
                    itins.append((l2.arr_s, l1.dep_s, l1, l2))
        if not itins:
            return []
        itins.sort(key=lambda item: (item[0], item[1]))
        best_arr = itins[0][0]
        tied = [it for it in itins if it[0] == best_arr]
        # Deduplicate tied itineraries by (route1, dep1, arr1, route2, dep2, arr2)
        uniq_tied: list[tuple[int, int, _Leg, _Leg | None]] = []
        seen_sig: set[tuple] = set()
        for it in tied:
            _, _, l1, l2 = it
            sig = (l1.route_id, l1.dep_s, l1.arr_s, l2.route_id if l2 else "", l2.dep_s if l2 else 0)
            if sig not in seen_sig:
                seen_sig.add(sig)
                uniq_tied.append(it)

        descs: list[str] = []
        refs_list: list[RowRef] = []
        key_routes: list[str] = []
        for _, _, l1, l2 in uniq_tied[:4]:
            if l2 is None:
                descs.append(f"direct {l1.route_id} ({l1.dep_raw}->{l1.arr_raw})")
                refs_list.append(_ref(l1.feed_idx, "stop_times", l1.orig_row))
                key_routes.append(l1.route_id)
            else:
                gap_m = (l2.dep_s - l1.arr_s) // 60
                descs.append(f"{l1.route_id} {l1.dep_raw}->{l1.arr_raw} then {l2.route_id} "
                             f"{l2.dep_raw}->{l2.arr_raw} (transfer {gap_m} min)")
                refs_list.append(_ref(l1.feed_idx, "stop_times", l1.orig_row))
                refs_list.append(_ref(l2.feed_idx, "stop_times", l2.dest_row))
                key_routes.extend([l1.route_id, l2.route_id])

        best_arr_s = format_time(best_arr)
        min_dep_fmt = format_time(min_dep_s)
        req_min = min_xfer_s // 60
        tied_word = "tied earliest itineraries" if len(uniq_tied) > 1 else "earliest itinerary"
        sent = (f"Departing {corridor[0][0]} at or after {min_dep_fmt} with at least {req_min} minutes to transfer "
                f"at {corridor[1][0]}, the earliest scheduled arrival at {corridor[2][0]} is {best_arr_s} "
                f"({tied_word}: {'; '.join(descs)}).")
        keys = tuple(dict.fromkeys([best_arr_s, *key_routes]))[:4]
        return [Fact(
            topic="departure",
            name="earliest multi-leg arrival itinerary",
            value=best_arr_s,
            unit="time",
            refs=tuple(dict.fromkeys(refs_list))[:3],
            sentence=sent,
            keys=keys,
        )][:limit]

    # 2-group earliest direct leg
    legs = _find_legs(feeds, corridor[0][1], corridor[1][1], day, min_dep_s=min_dep_s)
    if not legs:
        return []
    best = min(legs, key=lambda l: (l.arr_s, l.dep_s))
    sent = (f"Departing {corridor[0][0]} at or after {format_time(min_dep_s)}, the earliest direct bus to "
            f"{corridor[1][0]} is {best.route_id} departing {best.dep_raw} and arriving {best.arr_raw}.")
    return [Fact(
        topic="departure",
        name="earliest direct departure",
        value=best.arr_raw,
        unit="time",
        refs=(_ref(best.feed_idx, "stop_times", best.orig_row), _ref(best.feed_idx, "stop_times", best.dest_row)),
        sentence=sent,
        keys=(best.arr_raw, best.dep_raw, best.route_id),
    )][:limit]


# ------------------------------------------------------------------ Recognized wrapper

def _sure_kinds_multi(feeds: Sequence[LoadedFeed], question: Question, part: str, cfg: AnsweringSettings) -> list[str]:
    """Determine sure multi-feed GTFS kinds strictly from `part` (Question text) and feed entities."""
    low = part.lower()
    toks = _base_tokens(low)

    asks_wheelchair = _has_cue(part, cfg.gtfs_wheelchair_words, tokens=toks, lowered=low)
    asks_fare = _has_cue(part, cfg.gtfs_multi_fare_words, tokens=toks, lowered=low)
    asks_cal = _has_cue(part, cfg.gtfs_multi_calendar_words, tokens=toks, lowered=low)
    asks_stops = _has_cue(part, cfg.gtfs_multi_stop_words, tokens=toks, lowered=low)
    asks_routes = _has_cue(part, cfg.gtfs_multi_route_words, tokens=toks, lowered=low)
    asks_count = _has_cue(part, cfg.gtfs_multi_count_words, tokens=toks, lowered=low)
    asks_itin = (
        _has_cue(part, cfg.gtfs_multi_itinerary_words, tokens=toks, lowered=low)
        or _has_cue(part, cfg.gtfs_multi_first_last_words, tokens=toks, lowered=low)
    )
    has_times = bool(_parse_times_in(part))
    has_routes = bool(_match_routes_in(feeds, part))
    has_corridor = len(_extract_corridor(feeds, question)) >= 2

    out: list[str] = []
    if asks_wheelchair or asks_fare or asks_cal:
        out.append("multi_audit")
    if (asks_stops or asks_routes) and asks_count and not has_times:
        out.append("multi_catalog")
    if has_corridor and (asks_itin or has_times or has_routes) and "multi_audit" not in out:
        out.append("multi_itinerary")
    return list(dict.fromkeys(out))


class _MultiFeedRecognized:
    rerank_by_words = False
    program_name = "gtfs_multifeed"  # a name for family_answer_program_providers, besides the provider's "gtfs"

    def __init__(self, feeds: Sequence[LoadedFeed], question: Question, settings: RunSettings,
                 data_dir: Path, cache_dir: Path | None) -> None:
        self.feeds = list(feeds)
        self.question = question
        self.settings = settings
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        self.notes = MULTI_NOTES
        self._stop_times_loaded = False
        cfg = settings.answering
        self.parts = split_parts(question.question, cfg.family_parts_max, cfg.family_abbreviations) or [question.question]
        self._sure: dict[str, list[str]] = {
            p: _sure_kinds_multi(self.feeds, question, p, cfg) for p in self.parts
        }

    def _ensure_stop_times(self) -> None:
        if self._stop_times_loaded:
            return
        self._stop_times_loaded = True
        corridor = _extract_corridor(self.feeds, self.question)
        if not corridor:
            return
        cfg = self.settings.answering
        for f_idx, lf in enumerate(self.feeds):
            stops_needed: set[str] = set()
            for _, mapping in corridor:
                stops_needed.update(mapping.get(f_idx, set()))
            if not stops_needed:
                continue
            flt = StopTimeFilter(
                trips=frozenset(),
                stops=frozenset(stops_needed),
                limit=cfg.gtfs_max_stop_time_rows,
            )
            self.feeds[f_idx] = add_stop_times(
                lf, flt, self.data_dir, self.settings.readers,
                max_file_bytes=cfg.gtfs_max_file_bytes, cache_dir=self.cache_dir,
            )

    def kinds(self) -> Sequence[Kind]:
        return MULTI_KINDS

    def sure_kinds(self, part: str) -> list[str]:
        if part not in self._sure:
            self._sure[part] = _sure_kinds_multi(self.feeds, self.question, part, self.settings.answering)
        own = self._sure[part]
        if own or part not in self.parts:
            return list(own)
        idx = self.parts.index(part)
        for earlier in reversed(self.parts[:idx]):
            if self._sure.get(earlier):
                return list(self._sure[earlier])
        return []

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        cfg = self.settings.answering
        if kind == "multi_catalog":
            return _facts_multi_catalog(self.feeds, part, cfg, limit)
        if kind == "multi_audit":
            return _facts_multi_audit(self.feeds, self.question, part, cfg, limit)
        if kind == "multi_itinerary":
            self._ensure_stop_times()
            return _facts_multi_itinerary(self.feeds, self.question, part, cfg, limit)
        return []

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        cfg = self.settings.answering
        out: list[Fact] = []
        seen: set[str] = set()
        for part in self.parts:
            for item in part_facts(self, part, self.sure_kinds(part), ask, cfg):
                key = item.sentence or f"{item.name}:{item.value}"
                if key not in seen:
                    seen.add(key)
                    out.append(item)
        return out

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        if ":" not in ref.file:
            return None
        idx_s, stem = ref.file.split(":", 1)
        idx = _safe_int(idx_s)
        if idx is None or not (0 <= idx < len(self.feeds)):
            return None
        entry = self.feeds[idx].files.get(stem)
        if entry is None:
            return None
        source, member = entry
        inner = Header() if ref.row is None else RowLoc(ref.row)
        try:
            return source, format_locator(Member(member, inner) if member else inner)
        except LocatorError:
            return None


def recognize_multi_feed(
    question: Question,
    sources: Mapping[str, Source],
    data_dir: Path,
    guides: Sequence[Guide],
    settings: RunSettings,
    cache_dir: Path | None = None,
) -> _MultiFeedRecognized:
    """Recognize a multi-feed GTFS question only when every part has a computed fact from a sure kind."""
    try:
        cands = candidates(
            question, sources, data_dir, settings.readers, settings.retrieval,
            cache_dir, frozenset(g.source_id for g in guides),
        )
        if len(cands) < 2:
            raise NotRecognized(AMBIGUOUS_FEED)
        loaded_feeds = [_load_phase1(c, data_dir, settings, cache_dir) for c in cands]
        rec = _MultiFeedRecognized(loaded_feeds, question, settings, data_dir, cache_dir)
        for part in rec.parts:
            sk = rec.sure_kinds(part)
            if not sk:
                raise NotRecognized(AMBIGUOUS_FEED)
            if not all(rec.facts_for(k, part, None, 1) for k in sk):  # type: ignore[arg-type]
                raise NotRecognized(AMBIGUOUS_FEED)
        return rec
    except NotRecognized:
        raise
    except (FeedError, ValueError, RecursionError, TypeError, OSError) as exc:
        raise NotRecognized(AMBIGUOUS_FEED) from exc
