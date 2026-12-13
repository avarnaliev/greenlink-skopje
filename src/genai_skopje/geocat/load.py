"""Reading the files of a GeoJSON-catalogue question (line K03): GeoJSON FeatureCollections, WFS hits XML, CKAN catalogue
JSONs and the reading guide as text.

The sources are opened the way the readers open them (path, size and SHA256 checked by `source_input`). A
FeatureCollection over max_json_bytes is read as a stream, feature by feature, as the stream reader does; any other
JSON over the limit is left out. A parsed source is kept in a module-level cache keyed by (path, size, sha256), so a
big file is parsed once per run. Nothing here knows a name or a value of a particular dataset.
"""

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath
from urllib.parse import unquote

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.readers import ReadError
from genai_skopje.readers.dispatch import source_input
from genai_skopje.readers.encoding import head_text, text_lines
from genai_skopje.readers.jsondoc import load_json
from genai_skopje.readers.jsonstream import _checked, _items, _Stream, top_level_type
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.guides import Guide, is_guide
from genai_skopje.sources import source_path
from genai_skopje.geocat import docs
from genai_skopje.geocat.geometry import _is_num, _is_pos

PREFIX = re.compile(r"^([A-Z0-9]+_)(.+)$")
MAX_DISTINCT = 50_000
_ID_SHARE = 0.99
_MIN_PREFIX_ROWS = 2
_CACHE_SIZE = 12
_GEOM = {"Point": "point", "MultiPoint": "point", "LineString": "line", "MultiLineString": "line",
         "Polygon": "polygon", "MultiPolygon": "polygon"}
_HITS_ROOT = re.compile(r"\s*(?:<\?xml[^>]*\?>\s*)?(?:<!--.*?-->\s*)*<(?:[\w.-]+:)?FeatureCollection\b([^>]*)>", re.S)
_HITS_COUNT = re.compile(r"\bnumberOfFeatures\s*=\s*[\"'](\d+)[\"']")
_TYPENAME = re.compile(r"typenames?=([\w.:%-]+)", re.I)


YEAR_MIN, YEAR_MAX = 1700, 2100
_YEAR_SHARE = 0.9
_MAX_INT_DIGITS = 30


def is_empty(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def parse_int(text: str, max_digits: int = _MAX_INT_DIGITS) -> int | None:
    """Parse an unsigned decimal integer string up to `max_digits` digits; None otherwise."""
    s = text.strip()
    if not s or len(s) > max_digits or not s.isdecimal():
        return None
    return int(s)


def year_of(value: object) -> int | None:
    """The value as a year when it is a whole number (or digits) between YEAR_MIN and YEAR_MAX."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not (math.isfinite(value) and value.is_integer()):
            return None
        number = int(value)
    elif isinstance(value, str):
        number = parse_int(value)
        if number is None:
            return None
    else:
        return None
    return number if YEAR_MIN <= number <= YEAR_MAX else None


def strip_prefix(value: str) -> str:
    match = PREFIX.match(value)
    return match.group(2) if match else value


def stem_words(name: str) -> tuple[str, ...]:
    return tuple(w.lower() for w in re.split(r"[^A-Za-zÄÖÜäöüß]+", PurePath(name).stem) if w)


@dataclass(eq=False)
class Collection:
    """One GeoJSON FeatureCollection. `memo` holds what is computed lazily (columns, indexes); a copy made by
    `replace` shares it."""
    label: str
    stem_words: tuple[str, ...]
    features: list
    geom_kind: str
    has_z: bool
    id_field: str | None = None
    bbox_member: tuple | None = None
    crs_name: str | None = None
    memo: dict = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        return len(self.features)

    def props(self, index: int) -> Mapping:
        value = self.features[index].get("properties")
        return value if isinstance(value, Mapping) else {}

    def geometry(self, index: int) -> dict | None:
        geometry = self.features[index].get("geometry")
        return geometry if isinstance(geometry, dict) else None

    def _memo(self, key, make):
        if key not in self.memo:
            self.memo[key] = make()
        return self.memo[key]

    @property
    def fields(self) -> tuple[str, ...]:
        def make():
            seen: dict[str, None] = {}
            for feature in self.features:
                props = feature.get("properties")
                if isinstance(props, Mapping):
                    for key in props:
                        if isinstance(key, str):
                            seen.setdefault(key)
            return tuple(seen)
        return self._memo("fields", make)

    def field_named(self, name: str) -> str | None:
        """The property whose name equals `name` ignoring case."""
        low = name.lower()
        return next((f for f in self.fields if f.lower() == low), None)

    def column(self, name: str) -> list:
        return self._memo(("col", name), lambda: [self.props(i).get(name) for i in range(self.n)])

    def distinct(self, name: str, limit: int | None = MAX_DISTINCT) -> dict[str, int] | None:
        """Distinct string values of a field with their counts; None when the field holds a non-string value or has
        over `limit` distinct values (None: no limit, for the id candidates)."""
        def make():
            counts: Counter = Counter()
            for value in self.column(name):
                if is_empty(value):
                    continue
                if not isinstance(value, str):
                    return None
                counts[value] += 1
                if limit is not None and len(counts) > limit:
                    return None
            return dict(counts)
        return self._memo(("distinct", name, limit), make)

    def fill(self, name: str) -> int:
        return sum(not is_empty(v) for v in self.column(name))

    def index_of(self, name: str) -> dict[str, list[int]]:
        def make():
            index: dict[str, list[int]] = {}
            for i, value in enumerate(self.column(name)):
                if isinstance(value, str) and value:
                    index.setdefault(value, []).append(i)
            return index
        return self._memo(("ids", name), make)

    def bare_index_of(self, name: str) -> dict[str, list[int]]:
        def make():
            index: dict[str, list[int]] = {}
            for value, rows in self.index_of(name).items():
                index.setdefault(strip_prefix(value), []).extend(rows)
            return index
        return self._memo(("bare", name), make)

    def id_index(self) -> dict[str, list[int]]:
        return self.index_of(self.id_field) if self.id_field else {}

    def bare_index(self) -> dict[str, list[int]]:
        return self.bare_index_of(self.id_field) if self.id_field else {}

    def key_fields(self) -> list[str]:
        """The id field first, then the other fields that could be an id (unique string values)."""
        return ([self.id_field] if self.id_field else []) + [
            n for n in self.memo.get("alts", ()) if n != self.id_field]

    def prefix_counts(self) -> Counter:
        def make():
            counts: Counter = Counter()
            for value, rows in self.id_index().items():
                match = PREFIX.match(value)
                if match:
                    counts[match.group(1)] += len(rows)
            return Counter({p: c for p, c in counts.items() if c >= _MIN_PREFIX_ROWS})
        return self._memo(("prefixes", self.id_field), make)

    def year_columns(self) -> list[str]:
        """The non-id fields whose filled values (at least 90% of them) look like years, the best filled first."""
        def make():
            found = []
            for name in self.fields:
                if name == self.id_field:
                    continue
                values = [v for v in self.column(name) if not is_empty(v)]
                if values and sum(year_of(v) is not None for v in values) >= _YEAR_SHARE * len(values):
                    found.append(name)
            return sorted(found, key=lambda n: (-self.fill(n), len(n), n))
        return self._memo(("years", self.id_field), make)

    def id_of(self, index: int) -> str:
        value = self.props(index).get(self.id_field) if self.id_field else None
        return value if isinstance(value, str) and value else f"row {index + 1}"

    def extent(self) -> tuple[float, float, float, float] | None:
        """(min x, min y, max x, max y) of all coordinates of the features, None when there are none."""
        def make():
            box = [float("inf"), float("inf"), float("-inf"), float("-inf")]
            stack = []
            for feature in self.features:
                geometry = feature.get("geometry")
                if isinstance(geometry, dict):
                    stack.append(geometry.get("coordinates"))
            while stack:
                node = stack.pop()
                if not isinstance(node, (list, tuple)) or not node:
                    continue
                if _is_pos(node):
                    x, y = float(node[0]), float(node[1])
                    box[0], box[1] = min(box[0], x), min(box[1], y)
                    box[2], box[3] = max(box[2], x), max(box[3], y)
                elif not isinstance(node[0], (int, float, bool)):
                    stack.extend(node)
            return tuple(box) if box[0] <= box[2] else None
        return self._memo("extent", make)

    def bbox(self) -> tuple[float, float, float, float] | None:
        """(min lon, min lat, max lon, max lat): the member `bbox` of the collection when it has one, else the
        extent of all coordinates."""
        return self.bbox_member if self.bbox_member is not None else self.extent()


@dataclass(frozen=True)
class Hits:
    """A WFS hits document: the number of features it reports and the type name it asks for ("" when absent)."""
    label: str
    stem_words: tuple[str, ...]
    count: int
    type_name: str


@dataclass
class Found:
    collections: list[Collection] = field(default_factory=list)
    hits: list[Hits] = field(default_factory=list)
    catalogues: list = field(default_factory=list)
    guide_texts: list[tuple[str, str]] = field(default_factory=list)
    files: dict[str, Source] = field(default_factory=dict)
    damaged_geojson: bool = False


# --- reading -------------------------------------------------------------------------------------------------

_cache: dict[tuple, object] = {}


def _valid_coords(kind: str, coords: object) -> bool:
    if kind == "Point":
        return _is_pos(coords)
    if kind in ("MultiPoint", "LineString"):
        return isinstance(coords, list) and all(_is_pos(p) for p in coords)
    if kind in ("MultiLineString", "Polygon"):
        return isinstance(coords, list) and all(
            isinstance(ring, list) and all(_is_pos(p) for p in ring) for ring in coords)
    if kind == "MultiPolygon":
        return isinstance(coords, list) and all(
            isinstance(poly, list) and all(
                isinstance(ring, list) and all(_is_pos(p) for p in ring) for ring in poly)
            for poly in coords)
    return True


def _valid_feature(feature: object) -> bool:
    if not isinstance(feature, dict):
        return False
    props = feature.get("properties")
    if props is not None and not isinstance(props, dict):
        return False
    geom = feature.get("geometry")
    if geom is not None:
        if not isinstance(geom, dict):
            return False
        kind = geom.get("type")
        if kind in _GEOM and not _valid_coords(kind, geom.get("coordinates")):
            return False
    return True


def _stream_features(inp, readers: ReaderSettings) -> tuple[list[dict], tuple | None, str | None]:
    stream = _Stream(inp, readers)
    stream.take("{")
    features: list[dict] = []
    bbox, crs_name = None, None
    while True:
        key = stream.value()
        if not isinstance(key, str):
            raise stream.damaged()
        stream.take(":")
        if key == "features":
            if stream.peek() != "[":
                raise ReadError("damaged", f"{stream.name} has no list of features.")
            stream.take("[")
            for _ in _items(stream):
                feature = _checked(stream.value(), 2, readers, stream.name)
                if not _valid_feature(feature):
                    raise ReadError("damaged", f"{stream.name} has a malformed feature.")
                features.append(feature)
        else:
            value = _checked(stream.value(), 1, readers, stream.name)
            if key == "crs":
                crs_name = _crs_name({"crs": value})
            if key == "bbox" and isinstance(value, list) and len(value) == 4 \
                    and all(_is_num(v) for v in value):
                bbox = tuple(float(v) for v in value)
        if stream.take(",}") == "}":
            break
    return features, bbox, crs_name


def _geom_info(features: list) -> tuple[str, bool]:
    kinds: Counter = Counter()
    for feature in features:
        geometry = feature.get("geometry")
        if isinstance(geometry, dict) and geometry.get("type") in _GEOM:
            kinds[_GEOM[geometry["type"]]] += 1
    kind = kinds.most_common(1)[0][0] if kinds else "none"
    z = False
    for feature in features[:50]:
        geometry = feature.get("geometry")
        node = geometry.get("coordinates") if isinstance(geometry, dict) else None
        while isinstance(node, list) and node and isinstance(node[0], list):
            node = node[0]
        if isinstance(node, list) and len(node) >= 3 and all(isinstance(v, (int, float)) for v in node):
            z = True
            break
    return kind, z


def _crs_name(document: object) -> str | None:
    """The name a FeatureCollection declares in its `crs` member (properties.name), None when it declares none."""
    crs = document.get("crs") if isinstance(document, dict) else None
    props = crs.get("properties") if isinstance(crs, dict) else None
    name = props.get("name") if isinstance(props, dict) else None
    return name if isinstance(name, str) and name.strip() else None


def _collection(label: str, stems: tuple[str, ...], features: list, bbox: tuple | None,
                crs_name: str | None = None) -> Collection:
    kind, z = _geom_info(features)
    return Collection(label, stems, features, kind, z, None, bbox, crs_name)


def _hits(head: str, label: str, stems: tuple[str, ...]) -> Hits | None:
    match = _HITS_ROOT.match(head)
    if match is None:
        return None
    count = _HITS_COUNT.search(match.group(1))
    if count is None:
        return None
    number = parse_int(count.group(1))
    if number is None:
        raise ReadError("damaged", f"{label} has an invalid numberOfFeatures.")
    named = _TYPENAME.search(head)
    return Hits(label, stems, number, unquote(named.group(1)) if named else "")


def _read(source: Source, data_dir: Path, readers: ReaderSettings, cache_dir) -> object | None:
    inp = source_input(data_dir, source, readers, cache_dir)
    start, _ = head_text(inp, readers)
    lead = start.lstrip("﻿ \t\r\n")
    stems = stem_words(source.original_file)
    if lead.startswith("<"):
        return _hits(start, source.source_id, stems)
    if lead[:1] not in ("{", "["):
        return None
    kind = top_level_type(start) if lead.startswith("{") else None
    big = inp.size > readers.max_json_bytes
    try:
        if big:
            if kind != "FeatureCollection":
                return None
            features, bbox, crs_name = _stream_features(inp, readers)
            return _collection(source.source_id, stems, features, bbox, crs_name)
        document = load_json(inp, readers)
    except ValueError as exc:
        raise ReadError("damaged", f"{inp.name} has an unreadable JSON value.") from exc
    if isinstance(document, dict) and document.get("type") == "FeatureCollection":
        features = document.get("features")
        if not isinstance(features, list) or not all(_valid_feature(f) for f in features):
            raise ReadError("damaged", f"{inp.name} has malformed GeoJSON features.")
        box = document.get("bbox")
        bbox = tuple(float(v) for v in box) if (isinstance(box, list) and len(box) == 4 and all(
            _is_num(v) for v in box)) else None
        return _collection(source.source_id, stems, features, bbox, _crs_name(document))
    return docs.read_catalogue(document, source.source_id, stems)


def _guide_text(source: Source, data_dir: Path, readers: ReaderSettings, cache_dir) -> str:
    inp = source_input(data_dir, source, readers, cache_dir)
    if inp.size > readers.max_json_bytes:
        return ""
    return "\n".join(text_lines(inp, readers))


def _cached(source: Source, data_dir: Path, readers: ReaderSettings, cache_dir) -> object | None:
    key = (str(source_path(data_dir, source)), source.bytes, source.sha256, source.source_id)
    if key not in _cache:
        if len(_cache) >= _CACHE_SIZE:
            _cache.pop(next(iter(_cache)))
        _cache[key] = _read(source, data_dir, readers, cache_dir)
    return _cache[key]


def find_sources(question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                 readers: ReaderSettings, retrieval: RetrievalSettings, cache_dir: Path | None = None) -> Found:
    """The collections, hits documents and catalogues among the question's sources, and the text of its guides. A
    source that cannot be read is left out."""
    found = Found()
    guide_ids = {guide.source_id for guide in guides}
    for source_id in question.source_ids:
        source = sources.get(source_id)
        if source is None:
            continue
        if source_id in guide_ids or is_guide(source, retrieval):
            try:
                text = _guide_text(source, data_dir, readers, cache_dir)
            except (ReadError, DataError, OSError, ValueError, RecursionError, ArithmeticError):
                continue
            if text:
                found.guide_texts.append((source_id, text))
                found.files[source_id] = source
            continue
        try:
            item = _cached(source, data_dir, readers, cache_dir)
        except ReadError as error:
            if error.kind == "damaged":
                found.damaged_geojson = True
            continue
        except (DataError, OSError, ValueError, RecursionError, ArithmeticError):
            continue
        if isinstance(item, Collection):
            found.collections.append(item)
        elif isinstance(item, Hits):
            found.hits.append(item)
        elif item is not None:
            found.catalogues.append(item)
        else:
            continue
        found.files[source_id] = source
    found.collections = assign_id_fields(found.collections)
    return found


# --- the id field --------------------------------------------------------------------------------------------

def _id_candidates(col: Collection) -> list[tuple[str, float]]:
    """(field, fill rate) of the string fields whose non-null values are unique in >= 99% of the features."""
    found = []
    for name in col.fields:
        distinct = col.distinct(name, None)
        if not distinct or col.n == 0:
            continue
        filled = sum(distinct.values())
        if len(distinct) >= _ID_SHARE * col.n and len(distinct) >= _ID_SHARE * filled:
            found.append((name, filled / col.n))
    return found


def assign_id_fields(cols: list[Collection]) -> list[Collection]:
    """Each collection with its id_field: the best candidate by fill rate, a tie by how many of its values (without
    a leading `XX_`) also occur in another collection."""
    candidates = {c.label: _id_candidates(c) for c in cols}

    def stripped(col: Collection, name: str) -> set[str]:
        return col.memo.setdefault(("stripped", name), {strip_prefix(v) for v in col.distinct(name, None) or ()})

    out = []
    for col in cols:
        found = candidates[col.label]
        if not found:
            out.append(_key_fallback(col, cols, candidates, stripped))
            continue
        best = max(rate for _, rate in found)
        tied = [name for name, rate in found if rate == best]
        if len(tied) > 1:
            def overlap(name: str) -> int:
                mine = stripped(col, name)
                return max((len(mine & stripped(other, o)) for other in cols if other is not col
                            for o, _ in candidates[other.label]), default=0)
            tied.sort(key=lambda name: -overlap(name))
        col.memo["alts"] = [name for name, _ in found if name != tied[0]]
        out.append(replace(col, id_field=tied[0]))
    return out


def _key_fallback(col: Collection, cols: list[Collection], candidates, stripped) -> Collection:
    """A collection whose ids repeat (e.g. one row per part of a tree) has no unique id field: the string field, at
    least 99% filled, most of whose distinct values (without a leading `XX_`) are ids of another collection."""
    best, best_share = None, 0.5
    for name in col.fields:
        distinct = col.distinct(name, None)
        if not distinct or col.fill(name) < _ID_SHARE * col.n:
            continue
        mine = {strip_prefix(v) for v in distinct}
        for other in cols:
            if other is col:
                continue
            for o, _ in candidates[other.label]:
                share = len(mine & stripped(other, o)) / len(mine)
                if share > best_share:
                    best, best_share = name, share
    return replace(col, id_field=best) if best else col
