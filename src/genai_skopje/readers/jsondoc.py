"""JSON read whole, up to max_json_bytes (package B1a, 15.11.2026).

An array of objects is an array of records: a piece per record, cited by its JSON Pointer, with the record's
top-level values as fields. Elsewhere the values that are not objects or arrays are grouped by their parent, a
piece per parent. A JSON Pointer counts array items from 0, as RFC 6901 says.
"""

import json
import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError
from genai_skopje.locators import Feature, Key, Locator, LocatorError, Pointer, can_format
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.encoding import detect_encoding, text_blocks
from genai_skopje.readers.text import Packer

_INDEX = re.compile(r"0|[1-9]\d*")


def load_json(inp: Input, settings: ReaderSettings) -> object:
    if inp.size > settings.max_json_bytes:
        raise ReadError("too_large", f"{inp.name} has {inp.size} bytes, over the limit of {settings.max_json_bytes} "
                                     f"for reading it whole.")
    text = "".join(text_blocks(inp, settings))
    if not text.strip():
        raise ReadError("damaged", f"{inp.name} is empty.")
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        # The position only; the message never quotes the content.
        raise ReadError("damaged", f"{inp.name} is not valid JSON ({error.msg}, line {error.lineno}, column "
                                   f"{error.colno}).") from None
    except RecursionError:
        raise ReadError("damaged", f"{inp.name} is nested too deeply to read.") from None
    if depth(document) > settings.max_json_depth:
        raise ReadError("damaged", f"{inp.name} is nested deeper than {settings.max_json_depth} levels.")
    return document


def depth(document: object) -> int:
    deepest, stack = 0, [(document, 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, (dict, list)):
            deepest = max(deepest, depth + 1)
            stack += [(child, depth + 1) for child in (node.values() if isinstance(node, dict) else node)]
    return deepest


def is_container(value: object) -> bool:
    return isinstance(value, (dict, list))


def is_records(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, dict) for item in value)


def scalar_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _items(node: dict | list) -> list[tuple[str, object]]:
    return list(node.items()) if isinstance(node, dict) else [(str(i), item) for i, item in enumerate(node)]


def flat_lines(node: object, prefix: str = "") -> Iterator[str]:
    """`path: value` for every value under node that is not an object or an array; paths are relative."""
    if not is_container(node):
        yield f"{prefix}: {scalar_text(node)}" if prefix else scalar_text(node)
        return
    for key, value in _items(node):
        yield from flat_lines(value, f"{prefix}/{key}" if prefix else key)


def packed(locator: Locator, lines: Iterator[str], settings: ReaderSettings, fields: tuple = ()) -> Iterator[Piece]:
    """Lines as pieces of at most max_chunk_chars at one locator; the fields go with the first piece."""
    packer = Packer(settings.max_chunk_chars, lambda first, last: locator)
    first = True
    for number, line in enumerate(lines, start=1):
        for piece in packer.add(number, line):
            yield replace(piece, fields=fields) if first else piece
            first = False
    for piece in packer.flush():
        yield replace(piece, fields=fields) if first else piece
        first = False


def cited_pieces(tokens: tuple[str, ...], lines: Iterator[str], settings: ReaderSettings,
                 fields: tuple = ()) -> Iterator[Piece]:
    """Lines at the pointer of `tokens`. A key with "|", a line break or spaces at its ends cannot be cited; then
    the nearest parent that can (at worst the top level) is cited, and the lines start with the path from it, so
    the evidence line never breaks and the fact still says where it is (review, 15.11.2026)."""
    pointer, path = _cited(tokens)
    return packed(pointer, (f"{path}/{line}" for line in lines) if path else lines, settings, fields)


def _cited(tokens: tuple[str, ...]) -> tuple[Pointer, str]:
    keep = next(n for n in range(len(tokens), -1, -1) if can_format(Pointer(tokens[:n])))
    return Pointer(tokens[:keep]), "/".join(tokens[keep:])


def record_pieces(record: dict, tokens: tuple[str, ...], settings: ReaderSettings) -> Iterator[Piece]:
    fields = tuple((key, value) for key, value in record.items() if not is_container(value))
    return cited_pieces(tokens, flat_lines(record), settings, fields)


def array_pieces(items: Iterator[tuple[int, object]], tokens: tuple[str, ...],
                 settings: ReaderSettings) -> Iterator[Piece]:
    """The items of an array in order: an object is a record cited by its index; a run of other values is cited
    by the array, each line with its index; an array goes one level deeper. Item by item, so the stream reader
    gives a large array the same pieces as a read of the whole file (decision of 15.11.2026)."""
    pointer, path = _cited(tokens)
    packer = Packer(settings.max_chunk_chars, lambda first, last: pointer)
    for index, item in items:
        if not is_container(item):
            line = f"{index}: {scalar_text(item)}"
            yield from packer.add(index, f"{path}/{line}" if path else line)
            continue
        yield from packer.flush()
        inner = tokens + (str(index),)
        yield from record_pieces(item, inner, settings) if isinstance(item, dict) else \
            array_pieces(enumerate(item), inner, settings)
    yield from packer.flush()


def json_pieces(node: object, settings: ReaderSettings, tokens: tuple[str, ...] = ()) -> Iterator[Piece]:
    if isinstance(node, list):
        yield from array_pieces(enumerate(node), tokens, settings)
        return
    if not is_container(node):
        yield from cited_pieces(tokens, iter([scalar_text(node)]), settings)
        return
    items = _items(node)
    yield from cited_pieces(tokens, (f"{key}: {scalar_text(value)}" for key, value in items
                                     if not is_container(value)), settings)
    for key, value in items:
        if is_container(value):
            yield from json_pieces(value, settings, tokens + (key,))


def follow(document: object, tokens: tuple[str, ...]) -> tuple[bool, object]:
    """(found, the value at the pointer)."""
    node = document
    for token in tokens:
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list) and _INDEX.fullmatch(token) and int(token) < len(node):
            node = node[int(token)]
        else:
            return False, None
    return True, node


def _record_arrays(node: object) -> Iterator[list]:
    # The outermost arrays of records only: arrays inside a record belong to that record.
    if is_records(node):
        yield node
    elif is_container(node):
        for _, value in _items(node):
            yield from _record_arrays(value)


def resolve_in(document: object, locator: Locator, settings: ReaderSettings, name: str) -> str | None:
    match locator:
        case Pointer(tokens):
            found, node = follow(document, tokens)
            if not found:
                return None
            text = json.dumps(node, ensure_ascii=False) if is_container(node) else scalar_text(node)
            return text[:settings.max_chunk_chars]
        case Key(field, value):
            arrays = list(_record_arrays(document))
            if len(arrays) > 1:
                raise LocatorError(f"{name}: the key is ambiguous: the document has {len(arrays)} arrays of "
                                   f"records.")
            for record in arrays[0] if arrays else []:
                if field in record and not is_container(record[field]) and scalar_text(record[field]) == value:
                    return "\n".join(flat_lines(record))[:settings.max_chunk_chars]
    return None


# GeoJSON (RFC 7946), known by its content: a FeatureCollection or a Feature, whatever the file is called.
_GEOJSON_TYPES = ("FeatureCollection", "Feature")
_GEOMETRY_TYPES = ("Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon",
                   "GeometryCollection")
# Members of a collection that are not its features; they make one piece, after the features.
_COLLECTION_KEYS = ("type", "features")


def is_geojson(document: object) -> bool:
    return isinstance(document, dict) and document.get("type") in _GEOJSON_TYPES


def _positions(coordinates: object) -> Iterator[list]:
    # A position is an array that starts with a number; anything else is walked into or skipped.
    if isinstance(coordinates, list):
        if coordinates and isinstance(coordinates[0], (int, float)) and not isinstance(coordinates[0], bool):
            yield coordinates
        else:
            for item in coordinates:
                yield from _positions(item)


def _geometry_lines(geometry: object) -> list[str]:
    """A summary and a bounding box; never the coordinates, which can be millions of numbers (15.11.2026)."""
    if not isinstance(geometry, dict):
        return ["geometry: none"]
    kind = geometry.get("type")
    if kind not in _GEOMETRY_TYPES:
        return [f"geometry: {scalar_text(kind)}, not a GeoJSON geometry type"]
    members = [g for g in geometry.get("geometries") or [] if isinstance(g, dict)] if kind == "GeometryCollection" \
        else [geometry]
    points = [p for member in members for p in _positions(member.get("coordinates"))
              if len(p) >= 2 and all(isinstance(v, (int, float)) for v in p[:2])]
    name = kind if kind != "GeometryCollection" else \
        f"{kind} of {', '.join(scalar_text(m.get('type')) for m in members)}"
    lines = [f"geometry: {name} with {len(points)} points"]
    if points:
        box = (min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points),
               max(p[1] for p in points))
        lines.append(f"bbox: {', '.join(scalar_text(v) for v in box)}")
    return lines


def _feature_lines(feature: dict) -> tuple[list[str], tuple]:
    properties = feature.get("properties")
    properties = properties if isinstance(properties, dict) else {}
    head = [("id", feature["id"])] if "id" in feature and not is_container(feature["id"]) else []
    fields = tuple(head) + tuple((f"properties.{key}", value) for key, value in properties.items()
                                 if not is_container(value))
    lines = [f"id: {scalar_text(v)}" for _, v in head] + list(flat_lines(properties))
    return lines + _geometry_lines(feature.get("geometry")), fields


def feature_pieces(number: int, feature: dict, settings: ReaderSettings) -> Iterator[Piece]:
    lines, fields = _feature_lines(feature)
    return packed(Feature(number), iter(lines), settings, fields)


def members_pieces(members: dict, settings: ReaderSettings) -> Iterator[Piece]:
    rest = {key: value for key, value in members.items() if key not in _COLLECTION_KEYS}
    return packed(Pointer(), flat_lines(rest), settings) if rest else iter(())


def _features(document: dict, name: str) -> list[dict]:
    if document["type"] == "Feature":
        return [document]
    features = document.get("features")
    if not isinstance(features, list) or not all(isinstance(f, dict) for f in features):
        raise ReadError("damaged", f"{name} has no list of features.")
    return features


def geojson_pieces(document: dict, settings: ReaderSettings, name: str) -> Iterator[Piece]:
    for number, feature in enumerate(_features(document, name), start=1):
        yield from feature_pieces(number, feature, settings)
    if document["type"] == "FeatureCollection":
        yield from members_pieces(document, settings)


def _resolve_geojson(document: dict, locator: Locator, settings: ReaderSettings, name: str) -> str | None:
    features = _features(document, name)
    match locator:
        case Feature(number):
            found = features[number - 1:number]
        case Key(field, value):
            found = [f for f in features if (field, value) in
                     ((k, scalar_text(v)) for k, v in _feature_lines(f)[1])][:1]
        case _:
            return resolve_in(document, locator, settings, name)
    return "\n".join(_feature_lines(found[0])[0])[:settings.max_chunk_chars] if found else None


# CityJSON: a piece for the metadata, then one per city object, cited by its pointer (package B1a, 15.11.2026).
_CITYJSON = "CityJSON"
_CITY_OBJECTS = "CityObjects"
_METADATA = "metadata"


def is_cityjson(document: object) -> bool:
    return isinstance(document, dict) and document.get("type") == _CITYJSON


def _city_object_lines(identifier: str, city_object: dict) -> tuple[list[str], tuple]:
    attributes = city_object.get("attributes")
    attributes = attributes if isinstance(attributes, dict) else {}
    fields = (("id", identifier), ("type", city_object.get("type"))) + tuple(
        (f"attributes.{key}", value) for key, value in attributes.items() if not is_container(value))
    lines = [f"id: {identifier}", f"type: {scalar_text(city_object.get('type'))}"] + list(flat_lines(attributes))
    for relation in ("parents", "children"):
        if isinstance(city_object.get(relation), list) and city_object[relation]:
            lines.append(f"{relation}: {', '.join(scalar_text(item) for item in city_object[relation])}")
    # The type and level of detail of each geometry; never its boundaries.
    geometries = [g for g in city_object.get("geometry") or [] if isinstance(g, dict)]
    if geometries:
        lines.append("geometry: " + ", ".join(f"{scalar_text(g.get('type'))} LoD {scalar_text(g.get('lod'))}"
                                               for g in geometries))
    return lines, fields


def cityjson_pieces(document: dict, settings: ReaderSettings, name: str) -> Iterator[Piece]:
    city_objects = document.get(_CITY_OBJECTS)
    if not isinstance(city_objects, dict):
        raise ReadError("damaged", f"{name} has no object of {_CITY_OBJECTS}.")
    if isinstance(document.get(_METADATA), dict):
        yield from packed(Pointer((_METADATA,)), flat_lines(document[_METADATA]), settings)
    for identifier, city_object in city_objects.items():
        lines, fields = _city_object_lines(identifier, city_object if isinstance(city_object, dict) else {})
        yield from cited_pieces((_CITY_OBJECTS, identifier), iter(lines), settings, fields)


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    if inp.size > settings.max_json_bytes:
        # Imported here: the stream reader builds on this module (15.11.2026).
        from genai_skopje.readers.jsonstream import stream_pieces
        return stream_pieces(inp, settings)
    # The content decides: a .json file with a FeatureCollection is read as GeoJSON (15.11.2026).
    document = load_json(inp, settings)
    if is_geojson(document):
        return geojson_pieces(document, settings, inp.name)
    if is_cityjson(document):
        return cityjson_pieces(document, settings, inp.name)
    return json_pieces(document, settings)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    document = load_json(inp, settings)
    if is_geojson(document):
        return _resolve_geojson(document, locator, settings, inp.name)
    return resolve_in(document, locator, settings, inp.name)


JSON = ReaderSpec("json", 1, _read, _resolve, detect_encoding)
GEOJSON = ReaderSpec("geojson", 1, _read, _resolve, detect_encoding)
CITYJSON = ReaderSpec("cityjson", 1, _read, _resolve, detect_encoding)


def geojson_features(path: Path, file: str) -> list[dict]:
    """The features of a GeoJSON file, whole, for the dev set; null properties become {} (RFC 7946 allows null).
    Moved from dev/tools/recipes.py (package B1a, 15.11.2026); the message now names the kind of error only, never
    the bytes that a decoding error carries."""
    try:
        features = json.loads(path.read_text(encoding="utf-8"))["features"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise DataError(f"{file} cannot be read as GeoJSON ({type(error).__name__}).") from error
    return [feature | {"properties": feature.get("properties") or {}} for feature in features]
