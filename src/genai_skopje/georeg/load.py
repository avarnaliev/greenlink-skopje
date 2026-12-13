"""Recognising and reading a geographic building-register extract from the sources of a question.

An extract is one or more JSON files that are arrays of building objects (they have an `rnb_id`), joined by `rnb_id`;
the first of them without `plots` is the "records" view (its order is the order of the extract; with all having plots,
the first one), the ones with `plots` are the "details". Optional: a GeoJSON FeatureCollection of the same buildings,
a "collection" object that describes how the extract was acquired, and a plain-text guide. Nothing here knows any id,
name or value of a particular extract.

The parsed extract is kept per (path, SHA256) in a small dictionary of the module.
"""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from collections.abc import Mapping, Sequence

from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.sources import source_path
from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE

NO_RECORDS = "no_georeg_records"
TOO_BIG = "too_big"
UNREADABLE = "georeg_unreadable"

RECORDS, DETAILS, FEATURES, COLLECTION, GUIDE, VIEW = "records", "details", "features", "collection", "guide", "view"
_TEXT_SUFFIXES = (".txt", ".md")
_CACHE_SIZE = 4
_NESTED = ("addresses", "ext_ids", "plots")


class _Written(float):
    """A float that remembers the text it was written with in the file (the marker is quoted as written)."""
    written: str

    def __new__(cls, text: str) -> "_Written":
        item = super().__new__(cls, text)
        item.written = text
        return item


def fold(text: str) -> str:
    """A text in lower case without accents, character by character (the same length as the text)."""
    out = []
    for char in text:
        base = next((c for c in unicodedata.normalize("NFD", char) if not unicodedata.combining(c)), char)
        out.append(base.lower() if len(base.lower()) == 1 else base)
    return "".join(out)


@dataclass(frozen=True)
class Address:
    """One link of a building to an address; `index` is its 0-based place in the `addresses` list of the building."""
    index: int
    id: str
    ban_id: str | None
    source: str
    street_number: str | None
    street_rep: str | None
    street: str
    city_name: str
    city_zipcode: str | None
    city_insee_code: str | None


@dataclass(frozen=True)
class ExtId:
    index: int
    id: str
    source: str
    created_at: str
    source_version: str


@dataclass(frozen=True)
class Plot:
    index: int
    id: str
    bdg_cover_ratio: float | None


@dataclass(frozen=True)
class Building:
    """One building: its record joined with its details and its place in each file (file key -> 1-based index)."""
    rnb_id: str
    position: int
    status: str | None
    is_active: bool | None
    point: tuple[float, float] | None
    point_text: tuple[str, str] | None
    shape: Mapping
    addresses: tuple[Address, ...]
    ext_ids: tuple[ExtId, ...]
    plots: tuple[Plot, ...] | None
    places: Mapping[str, int] = field(default_factory=dict)
    # The top-level scalar fields of the record (status, is_active, ...), by name.
    values: Mapping[str, object] = field(default_factory=dict)
    # The geometry the GeoJSON view gives for it, when there is one.
    feature_geometry: Mapping | None = None


@dataclass(frozen=True)
class FileInfo:
    """A source of the extract: its key (the source id), its role, its object count and its rnb_ids in file order."""
    key: str
    source: Source
    role: str
    count: int
    ids: tuple[str, ...] = ()
    has_plots: bool = False


@dataclass(frozen=True)
class GuideLine:
    file: str
    line: int
    text: str


@dataclass(frozen=True)
class Extract:
    """The buildings in the order of the records file, the files, the collection fields as ordered (name, value)
    pairs, the lines of the guide and the names of the fields of the records."""
    buildings: tuple[Building, ...]
    files: tuple[FileInfo, ...]
    collection: tuple[tuple[str, object], ...] = ()
    guide: tuple[GuideLine, ...] = ()
    field_names: tuple[str, ...] = ()
    # Whether every geometry of the extract (the points and shapes of the records, the features of the GeoJSON) is
    # longitude and latitude in one geographic CRS: no `crs` member is lon/lat, a `crs` member must resolve to the
    # same geographic CRS of the verified table, and every coordinate fits +-180 / +-90.
    geographic: bool = True

    @cached_property
    def by_id(self) -> Mapping[str, Building]:
        return {item.rnb_id: item for item in self.buildings}

    @cached_property
    def plot_ids(self) -> frozenset[str]:
        return frozenset(plot.id for item in self.buildings for plot in item.plots or ())

    @cached_property
    def scalar_fields(self) -> frozenset[str]:
        """The names of the top-level fields of the records that hold a single value."""
        return frozenset(name for item in self.buildings for name in item.values)

    @cached_property
    def has_plots(self) -> bool:
        return any(item.plots is not None for item in self.buildings)

    @cached_property
    def address_sources(self) -> tuple[str, ...]:
        return tuple(sorted({a.source for item in self.buildings for a in item.addresses}))

    @cached_property
    def ext_sources(self) -> tuple[str, ...]:
        return tuple(sorted({e.source for item in self.buildings for e in item.ext_ids}))

    @cached_property
    def by_street(self) -> Mapping[str, tuple[tuple[str, Address], ...]]:
        """The address links by the folded street name: (rnb_id, address) in the order of the extract."""
        found: dict[str, list[tuple[str, Address]]] = {}
        for item in self.buildings:
            for address in item.addresses:
                found.setdefault(" ".join(fold(address.street).split()), []).append((item.rnb_id, address))
        return {name: tuple(rows) for name, rows in found.items()}

    def file(self, role: str) -> FileInfo | None:
        return next((item for item in self.files if item.role == role), None)

    def files_of(self, role: str) -> tuple[FileInfo, ...]:
        return tuple(item for item in self.files if item.role == role)

    def name_of(self, key: str) -> str:
        """The original file name of a file by its key."""
        return next((item.source.original_file for item in self.files if item.key == key), key)


_cache: dict[tuple[str, str], Extract] = {}
_LONLAT = "OGC:CRS84"
_CRS_NAME = (re.compile(r"urn:ogc:def:crs:epsg:[^:]*:(\d+)", re.IGNORECASE),
             re.compile(r"opengis\.net/def/crs/epsg/[^/\s]+/(\d+)", re.IGNORECASE),
             re.compile(r"^\s*epsg\s*:{1,2}\s*(\d+)\s*$", re.IGNORECASE))
_CRS84_NAME = re.compile(r"crs84", re.IGNORECASE)


def crs_key(member: object) -> str | None:
    """The key in the verified CRS table of a GeoJSON `crs` member ({"type": "name", "properties": {"name": ...}}),
    None when it names nothing the table knows."""
    props = member.get("properties") if isinstance(member, dict) else None
    name = props.get("name") if isinstance(props, dict) else None
    if not isinstance(name, str):
        return None
    if _CRS84_NAME.search(name):
        return _LONLAT
    for pattern in _CRS_NAME:
        found = pattern.search(name)
        if found:
            key = f"EPSG:{int(found[1])}"
            return key if key in VERIFIED_CRS_TABLE else None
    return None


def layer_is_lonlat(data: object) -> bool:
    """A GeoJSON object without a `crs` member is lon/lat; with one it must be the same geographic CRS as lon/lat."""
    if not isinstance(data, dict) or "crs" not in data:
        return True
    key = crs_key(data["crs"])
    base, entry = VERIFIED_CRS_TABLE.get(_LONLAT), VERIFIED_CRS_TABLE.get(key) if key else None
    return bool(base and entry and entry.kind == "geographic" and entry.canon == base.canon)


def fits_lonlat(value: object) -> bool:
    """Whether every position of a GeoJSON coordinates value is within +-180 / +-90."""
    stack: list[object] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            current = current.get("coordinates")
        if not isinstance(current, list):
            if current is not None:
                return False
            continue
        if len(current) >= 2 and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in current[:2]):
            if not (abs(current[0]) <= 180 and abs(current[1]) <= 90):
                return False
            continue
        stack.extend(current)
    return True


def _text(value: object) -> str | None:
    return None if value is None else str(value)


def _point(value: object) -> tuple[tuple[float, float], tuple[str, str]] | None:
    coords = value.get("coordinates") if isinstance(value, dict) and value.get("type") == "Point" else None
    if (not isinstance(coords, list) or len(coords) < 2
            or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in coords[:2])):
        return None
    texts = tuple(c.written if isinstance(c, _Written) else repr(float(c)) for c in coords[:2])
    return (float(coords[0]), float(coords[1])), (texts[0], texts[1])


def _list(raw: object, build) -> tuple:
    return tuple(build(number, item) for number, item in enumerate(raw if isinstance(raw, list) else [])
                 if isinstance(item, dict))


def _address(number: int, item: dict) -> Address:
    return Address(number, str(item.get("id", "")), _text(item.get("ban_id")), str(item.get("source", "")),
                   _text(item.get("street_number")), _text(item.get("street_rep")), str(item.get("street", "")),
                   str(item.get("city_name", "")), _text(item.get("city_zipcode")),
                   _text(item.get("city_insee_code")))


def _ext(number: int, item: dict) -> ExtId:
    return ExtId(number, str(item.get("id", "")), str(item.get("source", "")), str(item.get("created_at", "")),
                 str(item.get("source_version", "")))


def _ratio(value: object) -> float | None:
    return None if isinstance(value, bool) or not isinstance(value, (int, float)) else float(value)


def _plot(number: int, item: dict) -> Plot:
    return Plot(number, str(item.get("id", "")), _ratio(item.get("bdg_cover_ratio")))


def _is_building_array(data: object) -> bool:
    return (isinstance(data, list) and bool(data) and all(isinstance(item, dict) for item in data)
            and sum(isinstance(item.get("rnb_id"), str) for item in data) * 2 > len(data))


def _flatten(data: Mapping) -> tuple[tuple[str, object], ...]:
    """The fields of a collection object in order; a nested object is flattened one level as `parent.child`."""
    out: list[tuple[str, object]] = []
    for name, value in data.items():
        if isinstance(value, dict):
            out.extend((f"{name}.{inner}", item) for inner, item in value.items())
        else:
            out.append((str(name), value))
    return tuple(out)


@dataclass
class _Read:
    source: Source
    role: str
    data: object = None
    lines: tuple[str, ...] = ()


def _read(source: Source, data_dir: Path, max_bytes: int) -> tuple[_Read | None, bool]:
    """One source read as a georeg file part, and whether it was left out for its size; None when it is not one."""
    name = source.original_file.lower()
    if source.bytes > max_bytes:
        return None, name.endswith(".json") or name.endswith(".geojson")
    try:
        path = source_path(data_dir, source)
        raw = path.read_bytes()
    except (DataError, OSError):
        return None, False
    if source.sha256 and hashlib.sha256(raw).hexdigest() != source.sha256.lower():
        return None, False
    if name.endswith(_TEXT_SUFFIXES):
        return _Read(source, GUIDE, lines=tuple(raw.decode("utf-8", "replace").lstrip("﻿").splitlines())), False
    if not name.endswith((".json", ".geojson")):
        return None, False
    try:
        data = json.loads(raw.decode("utf-8-sig"), parse_float=_Written)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None, False
    if _is_building_array(data):
        return _Read(source, VIEW, data), False
    if isinstance(data, dict) and isinstance(data.get("features"), list):
        return _Read(source, FEATURES, data), False
    if isinstance(data, dict):
        return _Read(source, COLLECTION, data), False
    return None, False


def find_extract(question: Question, sources: Mapping[str, Source], data_dir: Path, max_bytes: int,
                 guide_ids: frozenset[str] = frozenset()) -> Extract:
    """The extract of the question's sources, or NotRecognized: "no_georeg_records" without a JSON array of buildings,
    "too_big" when the only candidates are over `max_bytes`. Text files (.txt, .md) are the guide."""
    chosen = [sources[item] for item in question.source_ids if item in sources]
    chosen += [sources[item] for item in guide_ids if item in sources and sources[item] not in chosen]
    key = tuple((str(data_dir), item.source_id, item.sha256) for item in chosen)
    if key in _cache:
        return _cache[key]
    read: list[_Read] = []
    too_big = False
    for source in chosen:
        item, big = _read(source, data_dir, max_bytes)
        too_big = too_big or big
        if item is not None:
            read.append(item)
    views = [item for item in read if item.role == VIEW]
    if not views:
        raise NotRecognized(TOO_BIG if too_big else NO_RECORDS)
    extract = _build(read, views)
    if len(_cache) >= _CACHE_SIZE:
        _cache.pop(next(iter(_cache)))
    _cache[key] = extract
    return extract


def _has_plots(item: _Read) -> bool:
    return any(isinstance(row, dict) and "plots" in row for row in item.data)


def _build(read: Sequence[_Read], views: Sequence[_Read]) -> Extract:
    plain = [item for item in views if not _has_plots(item)]
    records = (plain or list(views))[0]
    for item in views:
        item.role = RECORDS if item is records else (DETAILS if _has_plots(item) else VIEW)
    ordered = [records, *(item for item in views if item is not records)]
    by_file: list[tuple[_Read, dict[str, tuple[int, dict]]]] = []
    ids_of: dict[str, tuple[str, ...]] = {}
    for item in ordered:
        rows: dict[str, tuple[int, dict]] = {}
        order: list[str] = []
        for number, row in enumerate(item.data, 1):
            rnb_id = row.get("rnb_id")
            if isinstance(rnb_id, str):
                rows.setdefault(rnb_id, (number, row))
                order.append(rnb_id)
        by_file.append((item, rows))
        ids_of[item.source.source_id] = tuple(order)
    features: dict[str, tuple[int, Mapping]] = {}
    features_read = next((item for item in read if item.role == FEATURES), None)
    feature_ids: tuple[str, ...] = ()
    if features_read is not None:
        order = []
        for number, feature in enumerate(features_read.data["features"], 1):
            if isinstance(feature, dict):
                props = feature.get("properties")
                if props is not None and not isinstance(props, dict):
                    raise NotRecognized(UNREADABLE)
                if isinstance(feature.get("id"), str):
                    features.setdefault(feature["id"], (number, feature))
                    order.append(feature["id"])
        feature_ids = tuple(order)
    buildings: list[Building] = []
    names: dict[str, None] = {}
    for position, rnb_id in enumerate(dict.fromkeys(ids_of[records.source.source_id]), 1):
        parts = [(item.source.source_id, rows[rnb_id]) for item, rows in by_file if rnb_id in rows]
        merged: dict[str, object] = {}
        for _, (_, row) in parts:
            for name, value in row.items():
                if name not in merged or merged[name] is None:
                    merged[name] = value
        places = {key: number for key, (number, _) in parts}
        feature = features.get(rnb_id)
        if feature is not None:
            places[features_read.source.source_id] = feature[0]
            props = feature[1].get("properties")
            if isinstance(props, dict):
                for name, value in props.items():
                    merged.setdefault(name, value)
        point = _point(merged.get("point"))
        shape = merged.get("shape")
        if not isinstance(shape, dict) and feature is not None:
            shape = feature[1].get("geometry")
        has_plots = any("plots" in row for _, (_, row) in parts)
        for name, value in merged.items():
            names[name] = None
            if name in _NESTED and isinstance(value, list):
                for entry in value:
                    names.update(dict.fromkeys(entry) if isinstance(entry, dict) else {})
        buildings.append(Building(
            rnb_id, position, _text(merged.get("status")),
            merged.get("is_active") if isinstance(merged.get("is_active"), bool) else None,
            point[0] if point else None, point[1] if point else None, shape if isinstance(shape, dict) else {},
            _list(merged.get("addresses"), _address), _list(merged.get("ext_ids"), _ext),
            _list(merged.get("plots"), _plot) if has_plots else None, places,
            {name: value for name, value in merged.items() if value is None or isinstance(value, (str, int, float))},
            feature[1].get("geometry") if feature is not None and isinstance(feature[1].get("geometry"), dict)
            else None))
    files = [FileInfo(item.source.source_id, item.source, item.role, len(item.data), ids_of[item.source.source_id],
                      _has_plots(item)) for item, _ in by_file]
    collection: tuple[tuple[str, object], ...] = ()
    guide: list[GuideLine] = []
    for item in read:
        if item.role == FEATURES:
            files.append(FileInfo(item.source.source_id, item.source, FEATURES, len(item.data["features"]),
                                  feature_ids))
        elif item.role == COLLECTION:
            collection = collection or _flatten(item.data)
            files.append(FileInfo(item.source.source_id, item.source, COLLECTION, len(item.data)))
        elif item.role == GUIDE:
            files.append(FileInfo(item.source.source_id, item.source, GUIDE, len(item.lines)))
            guide.extend(GuideLine(item.source.source_id, number, text.strip())
                         for number, text in enumerate(item.lines, 1) if text.strip())
    geographic = (all(fits_lonlat(item.point and list(item.point)) and fits_lonlat(item.shape) for item in buildings)
                  and all(fits_lonlat(item.feature_geometry) for item in buildings)
                  and (features_read is None or layer_is_lonlat(features_read.data)))
    return Extract(tuple(buildings), tuple(files), collection, tuple(guide), tuple(names), geographic)
