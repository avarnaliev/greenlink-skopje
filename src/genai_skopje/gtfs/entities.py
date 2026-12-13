"""What a question and its Context mention, read by the program (family F01, 30.11.2026, experiment).

Every id, name, date, time and distance found here is checked against the feed: a word counts as an id only when it is
exactly an id of the key column of its file (stops.stop_id, trips.trip_id, routes.route_id, calendar service_id,
pathways.pathway_id, levels.level_id), or a stop name or route name written whole, in any case, longest first. An id of
only digits counts only after one of the words of `id_words` or in quotes, so a quantity is not taken for an id. The
words of the kinds of location, of the units and of the depart and buffer sentences come from the settings, never from
this code. What the program cannot read (a named day, a named set of modes) is left to the optional call.

An entity is only an exact id or a whole name. A part of a name or a short code (the end of an id after a separator,
a platform_code, a number of a lift, the words of a name after the name of its station) names a location only inside
a station that is already anchored by an exact id or a whole name, among its children and grandchildren, and only
when it names one of them: never anywhere else in the feed. Without an anchor there are no such entities. Typographic
apostrophes are read as the plain one.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date

from genai_skopje.answering.checks import asked_decimals
from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.answering.question_values import question_dates
from genai_skopje.gtfs.core import _children_map, _descendants
from genai_skopje.gtfs.facts import Feed, Mentions, ModeSet
from genai_skopje.gtfs.modes import read_models
from genai_skopje.gtfs.pathways import _root, parse_time
from genai_skopje.gtfs.space import stops_by_id
from genai_skopje.gtfs.tripcontext import context_bindings
from genai_skopje.gtfs.yearless import context_year, yearless_dates

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "′": "'", "´": "'", "`": "'"})
_SEPARATORS = re.compile(r"[-_:./\s]+")
_TOKEN = re.compile(r"[^\s,;()\[\]{}\"'`?!<>]+")
_QUOTES = "\"'`"
_TIME = re.compile(r"(?<![\d:])(\d{1,2}):([0-5]\d)(?::([0-5]\d))?(?![\d:])")
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?"
_DATE_FORMS = (re.compile(r"\d{4}-\d{2}-\d{2}"), re.compile(r"\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}"),
               re.compile(r"\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"),
               re.compile(r"[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"))
_SENTENCE = re.compile(r"(?<=[.?!;])\s+|\n+")
# The kinds of entity: (file stem, the key column that owns the id, the columns whose exact value names it).
_KEYS = {"stops": (("stops", "stop_id", ("stop_id",)),), "trips": (("trips", "trip_id", ("trip_id",)),),
         "routes": (("routes", "route_id", ("route_id", "route_short_name")),),
         "services": (("calendar", "service_id", ("service_id",)), ("calendar_dates", "service_id", ("service_id",)),
                      ("trips", "service_id", ("service_id",))),
         "pathways": (("pathways", "pathway_id", ("pathway_id",)),), "levels": (("levels", "level_id", ("level_id",)),)}


@dataclass(frozen=True)
class Found:
    """An entity of the question: its id and where its words begin in the text."""
    value: str
    position: int


def normalize(text: str) -> str:
    """`text` with the typographic apostrophes as the plain one; every character stays one character."""
    return text.translate(_APOSTROPHES)


def has_words(text: str, words: Iterable[str]) -> bool:
    """Whether any of `words` (a word or a phrase, lower case) stands in `text` as whole words."""
    lowered = text.lower()
    return any(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", lowered) for word in words)


def _mask(text: str, patterns: Iterable[re.Pattern[str]]) -> str:
    """`text` with every match of `patterns` replaced by spaces of the same length, so positions stay."""
    for pattern in patterns:
        text = pattern.sub(lambda match: " " * len(match.group()), text)
    return text


def _to_number(text: str) -> float | None:
    text = text.strip()
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _distance_pattern(cfg: AnsweringSettings) -> re.Pattern[str] | None:
    units = sorted({*cfg.gtfs_units_m, *cfg.gtfs_units_km}, key=len, reverse=True)
    if not units:
        return None
    return re.compile(rf"(?<![\w.,])({_NUMBER})\s*({'|'.join(re.escape(u) for u in units)})(?!\w)", re.IGNORECASE)


def _distance_spans(cfg: AnsweringSettings) -> list[re.Pattern[str]]:
    pattern = _distance_pattern(cfg)
    return [] if pattern is None else [pattern]


def distances_m(text: str, cfg: AnsweringSettings) -> tuple[float, ...]:
    """The distances of `text` with a unit of metres or kilometres, in metres, in order and without repeats."""
    pattern = _distance_pattern(cfg)
    if pattern is None:
        return ()
    found: list[float] = []
    for match in pattern.finditer(text):
        number = _to_number(match[1])
        if number is None:
            continue
        meters = number * (1000.0 if match[2].lower() in cfg.gtfs_units_km else 1.0)
        if meters not in found:
            found.append(meters)
    return tuple(found)


def clock_times(text: str) -> tuple[str, ...]:
    """The times H:MM or H:MM:SS of `text` as HH:MM:SS, in order and without repeats."""
    found: list[str] = []
    for match in _TIME.finditer(text):
        value = f"{int(match[1]):02d}:{match[2]}:{match[3] or '00'}"
        if value not in found:
            found.append(value)
    return tuple(found)


def _sentences_with(text: str, words: Iterable[str]) -> list[str]:
    words = tuple(words)
    return [sentence for sentence in _SENTENCE.split(text) if has_words(sentence, words)]


def buffer_seconds(text: str, cfg: AnsweringSettings) -> int | None:
    """The buffer in seconds a sentence with a buffer word gives as a number and a unit of seconds or minutes."""
    units = {**{u: 1 for u in cfg.gtfs_units_seconds}, **{u: 60 for u in cfg.gtfs_units_minutes}}
    if not units:
        return None
    pattern = re.compile(rf"(?<![\w.,])(\d+(?:\.\d+)?)[\s-]*({'|'.join(re.escape(u) for u in sorted(units, key=len, reverse=True))})(?!\w)",
                         re.IGNORECASE)
    for sentence in _sentences_with(text, cfg.gtfs_buffer_words):
        if match := pattern.search(sentence):
            seconds = float(match[1]) * units[match[2].lower()]
            return int(seconds) if seconds == int(seconds) else None
    return None


def wanted_location_types(text: str, cfg: AnsweringSettings) -> tuple[int, ...]:
    """The location_type values the words of `text` look for, by the lexicon of the settings."""
    lexicon = ((2, cfg.gtfs_words_entrance), (0, cfg.gtfs_words_platform), (4, cfg.gtfs_words_boarding_area),
               (3, cfg.gtfs_words_generic_node), (1, cfg.gtfs_words_station))
    return tuple(kind for kind, words in lexicon if has_words(text, words))


def _value_index(feed: Feed, kind: str) -> dict[str, list[str]]:
    """The values of the key columns of a kind: exact text -> the ids they name."""
    index: dict[str, list[str]] = {}
    for stem, key, columns in _KEYS[kind]:
        for row in feed.rows(stem):
            owner = row.get(key, "")
            for column in columns:
                value = row.get(column, "")
                if value and owner and owner not in index.setdefault(value, []):
                    index[value].append(owner)
    return index


def _previous_words(text: str, start: int, count: int = 2) -> list[str]:
    return [word.strip(".:").lower() for word in text[:start].split()[-count:]]


def _id_hits(text: str, indexes: Mapping[str, dict[str, list[str]]], cfg: AnsweringSettings
             ) -> dict[str, list[Found]]:
    """The ids named exactly by a word of `text`, by kind, in the order of the text."""
    hits: dict[str, list[Found]] = {kind: [] for kind in indexes}
    id_words = set(cfg.gtfs_id_words)
    for match in _TOKEN.finditer(text):
        token = match.group().strip(".:-_")
        if not token:
            continue
        start = match.start() + match.group().index(token)
        quoted = start > 0 and text[start - 1] in _QUOTES
        if token.isdigit() and not quoted and not (set(_previous_words(text, start)) & id_words):
            continue
        for kind, index in indexes.items():
            for value in index.get(token, ()):
                if all(item.value != value for item in hits[kind]):
                    hits[kind].append(Found(value, start))
    return hits


def _stands_alone(name: str, cfg: AnsweringSettings) -> bool:
    """Whether a stop name names a place without a station: a word that is no word of a role, no number and has at
    least four letters (and `gtfs_min_name_chars`)."""
    roles, shortest = set(cfg.gtfs_role_words), max(4, cfg.gtfs_min_name_chars)
    return any(word not in roles and not word.isdigit() and len(word) >= shortest for word in re.findall(r"\w+", name))


def _name_hits(text: str, feed: Feed, cfg: AnsweringSettings, roots: Iterable[str] = ()
               ) -> tuple[list[Found], list[Found], list[bool]]:
    """The stops and routes named whole by a stop name or a route name, longest name first, never inside a longer
    name already found, and which characters of the text those names take. A stop name counts alone (all the rows that
    carry it) when it has a word that is no word of a role, no number and not short; else only for a stop inside one of the stations
    `roots` (anchored by an exact id or a name that counts alone)."""
    lowered = normalize(text).lower()
    index, anchored = stops_by_id(feed), set(roots)
    names: dict[str, tuple[str, list[str]]] = {}
    for stem, column, key, kind in (("stops", "stop_name", "stop_id", "stops"),
                                    ("routes", "route_long_name", "route_id", "routes"),
                                    ("routes", "route_short_name", "route_id", "routes")):
        for row in feed.rows(stem):
            name = normalize(row.get(column, "")).strip().lower()
            if len(name) >= cfg.gtfs_min_name_chars and not name.isdigit() and row.get(key):
                names.setdefault(f"{kind}\0{name}", (kind, []))[1].append(row[key])
    for key, (kind, ids) in list(names.items()):
        if kind == "stops" and not _stands_alone(key.split("\0")[1], cfg):
            ids[:] = [stop for stop in ids if _root(index, stop) in anchored]
            if not ids:
                del names[key]
    taken = [False] * len(lowered)
    found: dict[str, list[Found]] = {"stops": [], "routes": []}
    for key in sorted(names, key=lambda item: (-len(item.split("\0")[1]), item)):
        kind, ids = names[key]
        name = key.split("\0")[1]
        for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", lowered):
            if any(taken[match.start():match.end()]):
                continue
            taken[match.start():match.end()] = [True] * (match.end() - match.start())
            found[kind].extend(Found(value, match.start()) for value in ids if all(f.value != value for f in found[kind]))
            break
    return found["stops"], found["routes"], taken


def _anchor_roots(feed: Feed, groups: Iterable[Found]) -> list[str]:
    """The stations (the topmost parent) of the locations found by an exact id or a whole name, in order."""
    index = stops_by_id(feed)
    roots: list[str] = []
    for item in sorted((i for group in groups for i in group), key=lambda found: found.position):
        root = _root(index, item.value)
        if item.value in index and root not in roots:
            roots.append(root)
    return roots


def _local_forms(row: dict, root_name: str) -> list[str]:
    """The short forms a location of an anchored station may be called by: the end of its id after a separator, its
    platform_code and stop_code, and the words of its name after the name of its station or the trailing words of
    its name. Lower case, apostrophes plain; the whole name is not here (that is a strict name)."""
    stop_id, name = row.get("stop_id", ""), normalize(row.get("stop_name", "")).strip().lower()
    forms = {row.get("platform_code", "").strip().lower(), row.get("stop_code", "").strip().lower()}
    parts = [part for part in _SEPARATORS.split(stop_id) if part]
    forms.update(part.lower() for part in parts[1:])
    words = name.split()
    forms.update(" ".join(words[start:]) for start in range(1, len(words)))
    if root_name and name.startswith(root_name + " "):
        forms.add(name[len(root_name):].strip())
    forms.discard("")
    forms.discard(stop_id.lower())
    forms.discard(name)
    return sorted(forms)


def _local_hits(text: str, feed: Feed, roots: Iterable[str], cfg: AnsweringSettings
                ) -> tuple[list[Found], list[tuple[int, int]]]:
    """The locations named by a part of a name or a short code, only among the children and grandchildren of the
    anchored stations `roots`, and only a form that names exactly one of them. A form made only of the words of the
    kinds of location (a bare "entrance") names nothing; a short form (under the minimum of a name) or one of only
    digits counts after one of those words or in quotes. The longest form wins and the text it takes is not read
    again. Also the spans (start, end) of the text the forms took."""
    index, children = stops_by_id(feed), _children_map(feed)
    owners: dict[str, set[str]] = {}
    for root in roots:
        root_name = normalize(index.get(root, {}).get("stop_name", "")).strip().lower()
        for child in _descendants(children, root)[1:]:
            for form in _local_forms(index[child], root_name):
                owners.setdefault(form, set()).add(child)
    kind_words = {part for words in (cfg.gtfs_words_entrance, cfg.gtfs_words_platform, cfg.gtfs_words_boarding_area,
                                     cfg.gtfs_words_generic_node, cfg.gtfs_words_station,
                                     [entry.rpartition(":")[0] for entry in cfg.gtfs_mode_names])
                  for word in words for part in (word, *word.split())}
    lowered = normalize(text).lower()
    taken = [False] * len(lowered)
    found: list[Found] = []
    spans: list[tuple[int, int]] = []
    for form in sorted(owners, key=lambda item: (-len(item), item)):
        if len(owners[form]) != 1 or set(form.split()) <= kind_words:
            continue
        short = len(form) < cfg.gtfs_min_name_chars or form.isdigit()
        for match in re.finditer(rf"(?<!\w){re.escape(form)}(?!\w)", lowered):
            if any(taken[match.start():match.end()]):
                continue
            if short:
                quoted = match.start() > 0 and lowered[match.start() - 1] in _QUOTES
                if not quoted and not (set(_previous_words(lowered, match.start())) & kind_words):
                    continue
            taken[match.start():match.end()] = [True] * (match.end() - match.start())
            spans.append((match.start(), match.end()))
            child = next(iter(owners[form]))
            if all(item.value != child for item in found):
                found.append(Found(child, match.start()))
            break
    return found, spans


_BOUNDARY = re.compile(r"[.:;,!?()\[\]\n]")
_PHRASE_WORDS = 6
_PREFIX_WORD = re.compile(r"\w[\w-]*")


def _words(text: str) -> list[str]:
    return [word for word in (token.strip("\"'`-") for token in normalize(text).lower().split()) if word]


def _backward(segment: str, links: set[str]) -> list[str]:
    """The words at the end of `segment`, back to a link word (excluded)."""
    found: list[str] = []
    for word in reversed(_words(segment)):
        if word in links:
            break
        found.insert(0, word)
    return found[-_PHRASE_WORDS:]


def _forward(segment: str, links: set[str]) -> list[str]:
    found: list[str] = []
    for word in _words(segment):
        if word in links:
            break
        found.append(word)
    return found[:_PHRASE_WORDS]


def _phrases(words: list[str], cfg: AnsweringSettings) -> list[str]:
    """The phrases of the words next to an id that may name it: the whole phrase and every part of it of two words or
    more, none made only of roles and digits, except a role with a number; a lone word only when it is the whole
    phrase, a name and not short."""
    found: list[str] = []
    roles = set(cfg.gtfs_role_words)
    for size in range(len(words), 0, -1):
        for start in range(len(words) - size + 1):
            part = words[start:start + size]
            named = any(word not in roles and not word.isdigit() for word in part)
            numbered = any(word in roles for word in part) and any(word.isdigit() for word in part)
            if size == 1:
                keep = len(words) == 1 and named and len(part[0]) >= max(cfg.gtfs_min_name_chars, 2)
            else:
                keep = named or numbered
            phrase = " ".join(part)
            if keep and phrase not in found:
                found.append(phrase)
    return found


def _occurrences(text: str, hits: list[Found]) -> list[Found]:
    """Every place of `text` that writes an id found (a number id only where it was found, as a number needs a word)."""
    found = {(item.value, item.position): item for item in hits}
    for hit in hits:
        if hit.value.isdigit():
            continue
        for match in re.finditer(rf"(?<!\w){re.escape(hit.value)}(?!\w)", text):
            found.setdefault((hit.value, match.start()), Found(hit.value, match.start()))
    return list(found.values())


def _named_numbers(text: str, index: Mapping[str, list[str]], cfg: AnsweringSettings) -> list[Found]:
    """The ids of only digits (three or more) that stand right after a word of a name ("<name> 1234") and are no quantity
    (no unit of length or time before or after them): such an id binds the name before it."""
    units = {*cfg.gtfs_units_m, *cfg.gtfs_units_km, *cfg.gtfs_units_seconds, *cfg.gtfs_units_minutes}
    found: list[Found] = []
    for match in re.finditer(r"(?<![\w.])\d{3,}(?![\w.])", text):
        before, after = _words(text[:match.start()])[-1:], _words(text[match.end():])[:1]
        if match.group() in index and before and re.search(r"[^\W\d]", before[0]) and before[0] not in units                 and not (after and after[0] in units):
            found.append(Found(match.group(), match.start()))
    return found


def context_aliases(feed: Feed, text: str, cfg: AnsweringSettings) -> tuple[tuple[str, str], ...]:
    """The phrases of `text` that the Context binds to an id of the feed: the words just before an id (back to a link
    word or a punctuation mark), or just after it; when the words before are only roles ("stop <id>"), the words of the
    clause before them after a comma or a colon. A phrase that binds two ids is dropped. Lower case, in the order of the
    text."""
    links, roles = set(cfg.gtfs_link_words), set(cfg.gtfs_role_words)
    index = _value_index(feed, "stops")
    hits = _id_hits(text, {"stops": index}, cfg)["stops"]
    bound: dict[str, set[str]] = {}
    for item in sorted([*_occurrences(text, hits), *_named_numbers(text, index, cfg)], key=lambda found: found.position):
        before = text[:item.position].rstrip(_QUOTES + " ")
        cut = list(_BOUNDARY.finditer(before))
        words = _backward(before[cut[-1].end() if cut else 0:], links)
        phrases: list[list[str]] = [words] if words else []
        if all(word in roles for word in words) and cut and cut[-1].group() in ",:":
            earlier = before[:cut[-1].start()]
            more = list(_BOUNDARY.finditer(earlier))
            phrases.append(_backward(earlier[more[-1].end() if more else 0:], links))
        after = text[item.position + len(item.value):].lstrip(_QUOTES + " ")
        if after and not _BOUNDARY.match(after[0]):
            phrases.append(_forward(_BOUNDARY.split(after, maxsplit=1)[0], links))
        for phrase in phrases:
            for alias in _phrases(phrase, cfg):
                bound.setdefault(alias, set()).add(item.value)
    return tuple((alias, next(iter(ids))) for alias, ids in bound.items() if len(ids) == 1)


def context_centre(aliases: Iterable[tuple[str, str]], cfg: AnsweringSettings) -> str:
    """The id a phrase with a word for a centre is bound to, or ""."""
    return next((stop for phrase, stop in aliases if has_words(phrase, cfg.gtfs_centre_words)), "")


def _alias_hits(text: str, aliases: Iterable[tuple[str, str]]) -> tuple[list[Found], list[tuple[int, int]]]:
    """The ids of the aliases the text writes whole (any case), the longest alias first, and the spans they take."""
    lowered = normalize(text).lower()
    taken = [False] * len(lowered)
    found: list[Found] = []
    spans: list[tuple[int, int]] = []
    for phrase, stop in sorted(set(aliases), key=lambda item: (-len(item[0]), item)):
        for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", lowered):
            if any(taken[match.start():match.end()]):
                continue
            taken[match.start():match.end()] = [True] * (match.end() - match.start())
            spans.append((match.start(), match.end()))
            if all(item.value != stop for item in found):
                found.append(Found(stop, match.start()))
            break
    return found, spans


def _prefix_anchors(text: str, feed: Feed, cfg: AnsweringSettings) -> list[Found]:
    """The stations a word of `text` anchors by being the first word of a name: of exactly one station (location_type
    1), or, when no station has it, of the locations of exactly one parent_station. A word of a role, a link, a number
    or under four letters (or `gtfs_min_name_chars`) anchors nothing; a possessive is read as the word."""
    index = stops_by_id(feed)
    stations: dict[str, set[str]] = {}
    groups: dict[str, set[str]] = {}
    for stop_id, row in index.items():
        words = normalize(row.get("stop_name", "")).lower().split()
        if not words:
            continue
        first = re.sub(r"'s$", "", words[0].strip("\"'`,.;:"))
        groups.setdefault(first, set()).add(_root(index, stop_id))
        if row.get("location_type", "").strip() == "1":
            stations.setdefault(first, set()).add(stop_id)
    skip = {*cfg.gtfs_role_words, *cfg.gtfs_link_words, *cfg.gtfs_menu_noise_words}
    shortest = max(4, cfg.gtfs_min_name_chars)
    found: list[Found] = []
    for match in _PREFIX_WORD.finditer(normalize(text).lower()):
        word = re.sub(r"'s$", "", match.group())
        if len(word) < shortest or word in skip or word.isdigit():
            continue
        owners = stations.get(word) or groups.get(word, set())
        if len(owners) == 1 and all(item.value != next(iter(owners)) for item in found):
            found.append(Found(next(iter(owners)), match.start()))
    return found


def anchored_station(feed: Feed, mentions: Mentions) -> str | None:
    """The one station the mentions are anchored to (by an exact id, a whole name, a bound phrase or a word of a name),
    or None when there is none or there are several."""
    if len(mentions.anchors) != 1:
        return None
    return mentions.anchors[0] if mentions.anchors[0] in stops_by_id(feed) else None


def _blank(text: str, taken: list[bool], spans: Iterable[tuple[int, int]]) -> str:
    """`text` with the characters of the names and of the spans replaced by spaces."""
    chars = [" " if flag else char for char, flag in zip(text, taken)]
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _ordered(*groups: Iterable[Found], limit: int) -> tuple[str, ...]:
    """The values of the groups, by their first position in the text, without repeats, at most `limit`."""
    first: dict[str, int] = {}
    for group in groups:
        for item in group:
            first[item.value] = min(item.position, first.get(item.value, item.position))
    return tuple(sorted(first, key=lambda value: (first[value], value))[:limit])


def _by_origin(ids: list[Found], question_chars: int, names: list[list[Found]], limit: int) -> tuple[str, ...]:
    """The ids of the Context first (all of them: the limit never cuts one), then those of the Question, then the names
    found in anchored stations, each in the order of the text; the limit cuts only the last two."""
    context = [item for item in ids if item.position > question_chars]
    first = _ordered(context, limit=len(context))
    rest = [*_ordered([item for item in ids if item.position <= question_chars], limit=limit),
            *_ordered(*names, limit=limit)]
    return first + tuple(value for value in dict.fromkeys(rest) if value not in first)[:max(limit - len(first), 0)]


def extract_mentions(feed: Feed, question: str, context: str, cfg: AnsweringSettings,
                     *, dates: Iterable[date] | None = None) -> Mentions:
    """The mentions of the question and its Context, checked against `feed`. `dates` are the dates asked when the
    caller already has them (otherwise question_dates, and the dates written without a year, with the year of the
    Context or of the calendar of the feed)."""
    found = _mentions(feed, question, context, cfg, dates, with_origin=True)
    year = context_year(context)
    trips, pairs = context_bindings(feed, normalize(context), found.trips, found.stops, cfg)
    found = replace(found, trip_bindings=trips, trip_pairs=pairs)
    return found if year is None else replace(found, extra={**found.extra, "context_year": str(year)})


def part_mentions(feed: Feed, text: str, cfg: AnsweringSettings, anchors: Iterable[str] = (),
                  aliases: Iterable[tuple[str, str]] = ()) -> Mentions:
    """The mentions of one part of a question: its own ids, names and dates; the stations in `anchors` (those of the
    whole question) let its short forms of locations count too, and the phrases in `aliases` (those of the Context) name
    the ids they are bound to before any name of the feed does."""
    return _mentions(feed, text, "", cfg, None, with_origin=False, anchors=anchors, aliases=tuple(aliases))


def _mentions(feed: Feed, question: str, context: str, cfg: AnsweringSettings, dates: Iterable[date] | None,
              with_origin: bool, anchors: Iterable[str] = (), aliases: tuple[tuple[str, str], ...] = ()) -> Mentions:
    text = f"{question}\n{context}"
    limit = cfg.gtfs_max_entities
    asked = sorted(set(question_dates(question, context)) | set(yearless_dates(question, context, feed, limit))
                   if dates is None else set(dates))
    plain = _mask(text, [*_DATE_FORMS, _TIME])
    distances = distances_m(text, cfg)
    hits = _id_hits(_mask(plain, _distance_spans(cfg)), {kind: _value_index(feed, kind) for kind in _KEYS}, cfg)
    if with_origin:
        aliases = context_aliases(feed, normalize(context), cfg) if context else ()
    bound, bound_spans = _alias_hits(text, aliases)
    words = _blank(text, [False] * len(text), bound_spans)
    stops_hit = [*hits["stops"], *bound]
    by_id = list(dict.fromkeys((*anchors, *_anchor_roots(feed, (stops_hit,)))))
    name_stops, name_routes, taken = _name_hits(words, feed, cfg, by_id)
    prefix = _prefix_anchors(words, feed, cfg)
    roots = list(dict.fromkeys((*anchors, *_anchor_roots(feed, (stops_hit, name_stops, prefix)))))
    if set(roots) != set(by_id):
        name_stops, name_routes, taken = _name_hits(words, feed, cfg, roots)
    local_stops, local_spans = _local_hits(_blank(_mask(plain, _distance_spans(cfg)), [False] * len(text), bound_spans),
                                           feed, roots, cfg)
    times = clock_times(text)
    depart_at = _depart_time(text, cfg)
    models = read_models(context if with_origin else "", cfg)
    own = _mentions(feed, question, "", cfg, None, with_origin=False, anchors=roots,
                    aliases=aliases) if with_origin else None
    from_question = () if own is None else tuple(dict.fromkeys(
        (*own.stops, *own.trips, *own.routes, *own.services, *own.pathways, *own.levels)))
    return Mentions(
        from_question=from_question, question_dates=() if own is None else own.dates,
        stops=_by_origin(stops_hit, len(question), [name_stops, local_stops], limit), anchors=tuple(roots),
        local=tuple(item.value for item in local_stops),
        aliases=aliases, centre=context_centre(aliases, cfg),
        trips=_by_origin(hits["trips"], len(question), [], limit),
        routes=_by_origin(hits["routes"], len(question), [name_routes], limit),
        services=_ordered(hits["services"], limit=limit),
        pathways=_ordered(hits["pathways"], limit=limit),
        levels=_ordered(hits["levels"], limit=limit),
        dates=tuple(asked[:limit]),
        times=times[:limit],
        radii_m=distances[:limit],
        wanted_types=wanted_location_types(_blank(text, taken, [*local_spans, *bound_spans]), cfg),
        mode_sets=models.sets, default_set=models.default,
        buffer_s=buffer_seconds(text, cfg),
        depart_at=depart_at,
        decimals=asked_decimals(context),
    )


def _depart_time(text: str, cfg: AnsweringSettings) -> str | None:
    """The first time of a sentence with a depart word, as HH:MM:SS."""
    for sentence in _sentences_with(text, cfg.gtfs_depart_words):
        found = clock_times(sentence)
        if found and parse_time(found[0]) is not None:
            return found[0]
    return None


def has_entities(found: Mentions) -> bool:
    """Whether anything of the feed is mentioned that a fact can be computed about."""
    return any((found.stops, found.trips, found.routes, found.services, found.pathways, found.levels, found.dates))


@dataclass(frozen=True)
class Picked:
    """What the optional call gave, every value already checked against the feed."""
    dates: tuple[date, ...] = ()
    mode_sets: tuple[ModeSet, ...] = ()
    buffer_s: int | None = None
    depart_at: str | None = None


def with_models(found: Mentions, text: str, cfg: AnsweringSettings) -> Mentions:
    """`found` with the sets of modes (and the default) that `text` defines (the Context and the guides together); the
    same when it defines none."""
    models = read_models(text, cfg)
    return replace(found, mode_sets=models.sets, default_set=models.default) if models.sets else found


def merge_picked(found: Mentions, picked: Picked) -> Mentions:
    """`found` with what the optional call gave: its dates and mode sets, and the buffer and the depart time that the
    program did not read itself."""
    return replace(found, dates=tuple(dict.fromkeys((*found.dates, *picked.dates))), mode_sets=found.mode_sets or picked.mode_sets,
                   buffer_s=found.buffer_s if found.buffer_s is not None else picked.buffer_s,
                   depart_at=found.depart_at if found.depart_at is not None else picked.depart_at)
