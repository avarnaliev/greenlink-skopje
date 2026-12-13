"""The features of a GML FeatureCollection as records for the SQL agent (round 012, 23.11.2026), with the standard
library only.

The events come from readers.xml._events, so DTDs and entities are refused and max_xml_bytes, max_xml_elements and
max_markup_depth hold. A feature is what readers.xml counts as one: an element under featureMember, member or
featureMembers, numbered in the same running count, so its number is the Feature(n) the GML reader resolves.
"""

import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.xml import (_GML_GEOMETRIES, _GML_MULTI, _GML_WRAPPERS, _clean_attrs, _events, _local,
                                      _raw_attr)
from genai_skopje.readers.xmlsafe import START, TEXT
from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE

_FEATURE_WRAPPERS = _GML_WRAPPERS | {_GML_MULTI}
_GEOMETRIES = _GML_GEOMETRIES | {"Envelope"}
_ID_ATTRS = frozenset({"id", "fid"})
_EPSG_AS_WRITTEN = re.compile(r"^(?:epsg:|https?://www\.opengis\.net/gml/srs/epsg\.xml#)(\d+)$", re.IGNORECASE)
_EPSG_AXIS_ORDER = re.compile(
    r"^(?:urn:(?:x-)?ogc:def:crs:epsg:[^:]*:|https?://www\.opengis\.net/def/crs/epsg/0/)(\d+)$", re.IGNORECASE)
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_EXTERIOR = frozenset({"exterior", "outerBoundaryIs"})
_INTERIOR = frozenset({"interior", "innerBoundaryIs"})
# A multi-geometry: its GeoJSON type, the elements that hold its members and the one geometry a member may be.
_MULTI = {
    "MultiPoint": ("MultiPoint", frozenset({"pointMember", "pointMembers"}), "Point"),
    "MultiLineString": ("MultiLineString", frozenset({"lineStringMember"}), "LineString"),
    "MultiCurve": ("MultiLineString", frozenset({"curveMember", "curveMembers"}), "LineString"),
    "MultiPolygon": ("MultiPolygon", frozenset({"polygonMember"}), "Polygon"),
    "MultiSurface": ("MultiPolygon", frozenset({"surfaceMember", "surfaceMembers"}), "Polygon"),
}


@dataclass
class _El:
    local: str
    attrs: dict[str, str]
    text: list[str] = field(default_factory=list)
    children: list["_El"] = field(default_factory=list)

    def joined(self) -> str:
        return " ".join("".join(self.text).split())


@dataclass(frozen=True)
class GmlGeometry:
    type_name: str
    geojson: dict | None
    srs: str | None
    note: str | None = None


@dataclass(frozen=True)
class GmlFeature:
    number: int
    type_name: str
    id: str | None
    properties: dict[str, str]
    geometry: GmlGeometry | None
    bounded_srs: str | None = None


def _attr(attrs: dict[str, str], local: str) -> str | None:
    return next((value.strip() for key, value in attrs.items() if _local(key) == local and value.strip()), None)


def _walk(el: _El) -> Iterator[_El]:
    yield el
    for child in el.children:
        yield from _walk(child)


def _first_srs(el: _El) -> str | None:
    return next((srs for node in _walk(el) if (srs := _attr(node.attrs, "srsName")) is not None), None)


class _Unsupported(Exception):
    """A geometry, or a part of one, that is not turned into GeoJSON; its argument is the GML name."""


class _Broken(Exception):
    """Coordinates that cannot be read: a number that is not one, too few, or a count the dimension does not
    divide. Only the geometry of that feature goes unmeasured (decision of 23.11.2026)."""


class _Budget:
    """The numbers of coordinates read from one source, at most max_gml_coordinates."""

    def __init__(self, limit: int, name: str) -> None:
        self.limit, self.name, self.count = limit, name, 0

    def numbers(self, tokens: list[str], decimal: str = ".") -> list[float]:
        self.count += len(tokens)
        if self.count > self.limit:
            raise ReadError("too_large", f"{self.name} has more than {self.limit} coordinates.")
        out = []
        for token in tokens:
            # With another decimal sign a "." is not part of a number.
            text = token.strip() if decimal == "." else token.strip().replace(".", " ").replace(decimal, ".")
            if not _NUMBER.fullmatch(text) or not math.isfinite(value := float(text)):
                raise _Broken
            out.append(value)
        return out


def _dim(el: _El, inherited: int) -> int:
    value = _attr(el.attrs, "srsDimension")
    return int(value) if value is not None and value.isascii() and value.isdigit() and int(value) >= 2 else inherited


def _position(numbers: list[float]) -> list[float]:
    if len(numbers) < 2:
        raise _Broken
    return numbers[:2]


def _split(text: str, separator: str) -> list[str]:
    """`text` split at `separator`, or at any run of whitespace when the separator is whitespace."""
    return text.split(separator) if separator.strip() else text.split()


def _tuples(el: _El, budget: _Budget) -> list[list[float]]:
    # As written, not stripped: a separator may be a space.
    cs, ts = _raw_attr(el.attrs, "cs") or ",", _raw_attr(el.attrs, "ts") or " "
    decimal = _raw_attr(el.attrs, "decimal") or "."
    return [_position(budget.numbers(_split(tup, cs), decimal))
            for tup in _split("".join(el.text), ts) if tup.strip()]


def _positions(el: _El, dim: int, budget: _Budget) -> list[list[float]]:
    out: list[list[float]] = []
    for child in el.children:
        own = _dim(child, dim)
        if child.local == "pos":
            out.append(_position(budget.numbers(child.joined().split())))
        elif child.local == "posList":
            numbers = budget.numbers(child.joined().split())
            if len(numbers) % own:
                raise _Broken
            out.extend(numbers[i:i + 2] for i in range(0, len(numbers), own))
        elif child.local == "coordinates":
            out.extend(_tuples(child, budget))
    if not out:
        raise _Broken
    return out


def _ring(boundary: _El, dim: int, budget: _Budget) -> list[list[float]]:
    dim = _dim(boundary, dim)
    for child in boundary.children:
        if child.local != "LinearRing":
            raise _Unsupported(child.local)
        return _positions(child, _dim(child, dim), budget)
    raise _Broken


def _corner(el: _El, local: str, budget: _Budget) -> list[float]:
    corner = next((child for child in el.children if child.local == local), None)
    if corner is None:
        raise _Broken
    return _position(budget.numbers(corner.joined().split()))


def _geojson(el: _El, dim: int, budget: _Budget) -> dict:
    dim = _dim(el, dim)
    if el.local == "Point":
        return {"type": "Point", "coordinates": _positions(el, dim, budget)[0]}
    if el.local in ("LineString", "LinearRing"):
        return {"type": "LineString", "coordinates": _positions(el, dim, budget)}
    if el.local == "Polygon":
        outer = [_ring(child, dim, budget) for child in el.children if child.local in _EXTERIOR]
        if not outer:
            raise _Broken
        inner = [_ring(child, dim, budget) for child in el.children if child.local in _INTERIOR]
        return {"type": "Polygon", "coordinates": outer[:1] + inner}
    if el.local == "Envelope":
        (x1, y1), (x2, y2) = _corner(el, "lowerCorner", budget), _corner(el, "upperCorner", budget)
        return {"type": "Polygon", "coordinates": [[[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]]}
    if el.local not in _MULTI:
        raise _Unsupported(el.local)
    gtype, wrappers, part = _MULTI[el.local]
    parts = []
    for wrapper in el.children:
        if wrapper.local in wrappers:
            for child in wrapper.children:
                if child.local != part:
                    raise _Unsupported(child.local)
                parts.append(_geojson(child, _dim(wrapper, dim), budget)["coordinates"])
    return {"type": gtype, "coordinates": parts}


def _geometry(el: _El, budget: _Budget) -> GmlGeometry:
    try:
        geojson, note = _geojson(el, 2, budget), None
    except _Unsupported as error:
        geojson, note = None, f"unsupported GML geometry {error.args[0]}"
    except _Broken:
        geojson, note = None, "broken coordinates"
    return GmlGeometry(el.local, geojson, _first_srs(el), note)


def _nested(el: _El) -> dict[str, object]:
    out: dict[str, object] = {}
    for child in el.children:
        value: object = _nested(child) if child.children else child.joined()
        if not value:
            continue
        if child.local not in out:
            out[child.local] = value
        elif isinstance(out[child.local], list):
            out[child.local].append(value)
        else:
            out[child.local] = [out[child.local], value]
    return out


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _cell(found: list[object]) -> str:
    """One value as it is; a nested property as JSON; a property found more than once as a JSON list."""
    if len(found) > 1:
        return _json(found)
    return found[0] if isinstance(found[0], str) else _json(found[0])


def _properties(children: list[_El]) -> dict[str, str]:
    values: dict[str, list[object]] = {}
    for child in children:
        if child.children:
            nested = _nested(child)
            if nested:
                values.setdefault(child.local, []).append(nested)
            continue
        text = child.joined()
        if text:
            values.setdefault(child.local, []).append(text)
        for key, value in _clean_attrs(child.attrs, skip_schema_loc=True):
            values.setdefault(f"{child.local}_{key}", []).append(value)
    return {name: _cell(found) for name, found in values.items()}


def _feature(el: _El, number: int, budget: _Budget) -> GmlFeature:
    bounded_srs = None
    geometry = holder = None
    for child in el.children:
        if child.local == "boundedBy":
            bounded_srs = bounded_srs or _first_srs(child)
        elif geometry is None:
            geometry = next((node for node in _walk(child) if node.local in _GEOMETRIES), None)
            holder = child if geometry is not None else None
    columns = [child for child in el.children if child.local != "boundedBy" and child is not holder]
    fid = next((value.strip() for key, value in el.attrs.items() if _local(key) in _ID_ATTRS and value.strip()), None)
    return GmlFeature(number, el.local, fid, _properties(columns),
                      None if geometry is None else _geometry(geometry, budget), bounded_srs)


class GmlFeatures:
    """The features of one GML source, read as they are iterated. `srs` is the srsName of the collection, on its
    root or in its own boundedBy, once the features are read."""

    def __init__(self, inp: Input, settings: ReaderSettings) -> None:
        self.srs: str | None = None
        self._features = self._scan(inp, settings)

    def __iter__(self) -> "GmlFeatures":
        return self

    def __next__(self) -> GmlFeature:
        return next(self._features)

    def _scan(self, inp: Input, settings: ReaderSettings) -> Iterator[GmlFeature]:
        stack: list[_El] = []
        feature: _El | None = None
        number = 0
        budget = _Budget(settings.max_gml_coordinates, inp.name)
        for event in _events(inp, settings):
            if event[0] == START:
                el = _El(_local(event[1]), event[2])
                depth = len(stack) + 1
                if depth == 1:
                    if el.local != "FeatureCollection":
                        return
                    self.srs = _attr(el.attrs, "srsName")
                elif feature is not None:
                    stack[-1].children.append(el)
                elif depth == 3 and stack[1].local in _FEATURE_WRAPPERS:
                    feature = el
                    number += 1
                elif self.srs is None and (el if depth == 2 else stack[1]).local == "boundedBy":
                    self.srs = _attr(el.attrs, "srsName")
                stack.append(el)
            elif event[0] == TEXT:
                if feature is not None:
                    stack[-1].text.append(event[1])
            elif stack.pop() is feature:
                yield _feature(feature, number, budget)
                feature = None


def iter_features(inp: Input, settings: ReaderSettings) -> GmlFeatures:
    """The features of a GML FeatureCollection in document order; nothing when the root is another element."""
    return GmlFeatures(inp, settings)


def normalize_srs(raw: str | None) -> tuple[str | None, bool]:
    """The CRS hint of an srsName for sql.geometry, and whether its positions are written lat,lon. EPSG:n and the
    epsg.xml#n form are lon,lat as written; the urn and http forms follow the EPSG axis order, lat,lon for the
    geographic codes. Any other name is kept as written, for sql.geometry to classify."""
    text = (raw or "").strip()
    if not text:
        return None, False
    if found := _EPSG_AS_WRITTEN.match(text):
        return f"EPSG:{int(found[1])}", False
    if found := _EPSG_AXIS_ORDER.match(text):
        code_str = f"EPSG:{int(found[1])}"
        entry = VERIFIED_CRS_TABLE.get(code_str)
        return code_str, (entry is not None and entry.kind == "geographic")
    return text, False


def _swapped(coordinates: list) -> list:
    if coordinates and not isinstance(coordinates[0], list):
        return [coordinates[1], coordinates[0]]
    return [_swapped(part) for part in coordinates]


def swap_axes(geojson: dict) -> dict:
    """A copy of a GeoJSON geometry with x and y of every position swapped."""
    return {**geojson, "coordinates": _swapped(geojson["coordinates"])}
