"""Streamed XML, XML Schema (XSD) and standard OGC GML readers over readers.xmlsafe (#653, 18.11.2026).

All three stream expat events through xmlsafe.xml_events (DTDs and entity declarations refused, max_markup_depth
checked) with bounded memory. General XML and XSD emit cohesive records at RFC 6901 Pointers; GML FeatureCollections
emit Feature(n) pieces with summarized geometry bounding boxes and no raw coordinate arrays.
"""

import math
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Feature, Key, Locator, Pointer
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError, Scalar
from genai_skopje.readers.encoding import detect_xml_encoding, text_blocks
from genai_skopje.readers.jsondoc import cited_pieces, packed, scalar_text
from genai_skopje.readers.xlsx import number_text
from genai_skopje.readers.xmlsafe import START, TEXT, Event, xml_events

_XML_ENCODING = re.compile(r'^(\s*<\?xml\s[^?]*?\bencoding\s*=\s*["\'])[^"\']+(["\'])', re.IGNORECASE)
_MAX_PROLOG_CHARS = 1024
_GML_WRAPPERS = frozenset({"featureMember", "member"})
_GML_MULTI = "featureMembers"
_GML_GEOMETRIES = frozenset({
    "Point", "LineString", "LinearRing", "Curve", "Polygon", "Surface", "CompositeSurface", "PolyhedralSurface",
    "Solid", "MultiPoint", "MultiLineString", "MultiCurve", "MultiPolygon", "MultiSurface", "MultiSolid",
    "MultiGeometry",
})
_ID_ATTRS = frozenset({"id", "fid"})
_SKIP_ATTRS = frozenset({"schemaLocation"})


def _local(name: str) -> str:
    return name.rsplit(":", 1)[-1]


def _clean_attrs(attrs: dict[str, str], *, skip_schema_loc: bool = False) -> tuple[tuple[str, str], ...]:
    cleaned: list[tuple[str, str]] = []
    for key, value in attrs.items():
        if key == "xmlns" or key.startswith("xmlns:"):
            continue
        local = _local(key)
        if skip_schema_loc and local in _SKIP_ATTRS:
            continue
        if value.strip():
            cleaned.append((local, value.strip()))
    return tuple(cleaned)


def _incomplete_xml_decl(text: str) -> bool:
    if len(text) >= _MAX_PROLOG_CHARS or "?>" in text:
        return False
    start = text.lstrip()
    if len(start) < 6:
        return "<?xml".startswith(start.lower())
    return start[:5].lower() == "<?xml" and start[5].isspace()


class _Utf8BlockStream:
    """Re-encodes non-UTF-8 decoded text blocks to UTF-8 for expat without holding the whole file."""

    def __init__(self, blocks: Iterator[str]) -> None:
        self._blocks = blocks
        self._buf = bytearray()
        self._first = True

    def _fill_prolog(self) -> None:
        self._first = False
        prolog = ""
        for block in self._blocks:
            prolog += block
            if not _incomplete_xml_decl(prolog):
                break
        if prolog:
            self._buf.extend(_XML_ENCODING.sub(r"\1utf-8\2", prolog, count=1).encode("utf-8"))

    def read(self, size: int) -> bytes:
        if self._first:
            self._fill_prolog()
        while len(self._buf) < size:
            try:
                text = next(self._blocks)
            except StopIteration:
                break
            self._buf.extend(text.encode("utf-8"))
        out = bytes(self._buf[:size])
        del self._buf[:len(out)]
        return out


def _counted_events(raw: Iterator[Event], name: str, limit: int) -> Iterator[Event]:
    elements = 0
    for event in raw:
        if event[0] == START:
            elements += 1
            if elements > limit:
                raise ReadError("too_large", f"{name} has more than {limit} elements.")
        yield event


def _events(inp: Input, settings: ReaderSettings) -> Iterator[Event]:
    if inp.size > settings.max_xml_bytes:
        raise ReadError("too_large", f"{inp.name} has {inp.size} bytes, over the limit of "
                                     f"{settings.max_xml_bytes}.")
    encoding = detect_xml_encoding(inp, settings)
    if encoding != "utf-8":
        stream = _Utf8BlockStream(text_blocks(inp, settings, encoding))
        yield from _counted_events(xml_events(stream, inp.name, settings), inp.name, settings.max_xml_elements)
        return
    with inp.open() as handle:
        yield from _counted_events(xml_events(handle, inp.name, settings), inp.name, settings.max_xml_elements)


@dataclass(frozen=True)
class _Completed:
    tokens: tuple[str, ...]
    own_lines: list[str]
    fields: tuple[tuple[str, Scalar], ...]
    as_parent_lines: list[str]
    leaf_field: tuple[str, str] | None


@dataclass
class _Node:
    local: str
    tokens: tuple[str, ...]
    rel_name: str
    attrs: tuple[tuple[str, str], ...]
    text_parts: list[str] = field(default_factory=list)
    child_counts: dict[str, int] = field(default_factory=dict)
    buffered: list[_Completed] = field(default_factory=list)
    chars: int = 0
    has_children: bool = False
    streamed: bool = False

    def direct_lines(self) -> list[str]:
        lines = [f"@{k}: {v}" for k, v in self.attrs]
        joined = " ".join("".join(self.text_parts).split())
        if joined:
            lines.append(joined)
        return lines

    def as_completed(self) -> _Completed:
        direct_text = " ".join("".join(self.text_parts).split())
        own_lines = [f"@{k}: {v}" for k, v in self.attrs]
        if direct_text:
            own_lines.append(direct_text)
        as_parent = [f"{self.rel_name}/@{k}: {v}" for k, v in self.attrs]
        if direct_text:
            as_parent.append(f"{self.rel_name}: {direct_text}")
        field_items: list[tuple[str, Scalar]] = list(self.attrs)
        for child in self.buffered:
            own_lines.extend(child.as_parent_lines)
            as_parent.extend(f"{self.rel_name}/{line}" for line in child.as_parent_lines)
            if child.leaf_field is not None:
                field_items.append(child.leaf_field)
        leaf = (self.local, direct_text) if not self.has_children and not self.attrs and direct_text else None
        return _Completed(self.tokens, own_lines, tuple(field_items), as_parent, leaf)


def _emit_direct(node: _Node, settings: ReaderSettings) -> Iterator[Piece]:
    lines = node.direct_lines()
    if lines:
        yield from cited_pieces(node.tokens, iter(lines), settings, node.attrs)


def _read_xml_events(events: Iterator[Event], inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    limit = settings.max_chunk_chars
    stack: list[_Node] = []
    emitted = 0

    def promote(up_to: int) -> Iterator[Piece]:
        nonlocal emitted
        for idx in range(up_to + 1):
            anc = stack[idx]
            if anc.streamed:
                continue
            anc.streamed = True
            for piece in _emit_direct(anc, settings):
                emitted += 1
                yield piece
            for child in anc.buffered:
                for piece in cited_pieces(child.tokens, iter(child.own_lines), settings, child.fields):
                    emitted += 1
                    yield piece
            anc.buffered.clear()
            anc.text_parts.clear()
            anc.chars = 0

    for event in events:
        kind = event[0]
        if kind == START:
            local = _local(event[1])
            attrs = _clean_attrs(event[2])
            if not stack:
                tokens, rel_name = (local,), local
            else:
                parent = stack[-1]
                parent.has_children = True
                idx = parent.child_counts.get(local, 0)
                parent.child_counts[local] = idx + 1
                tokens = parent.tokens + (local, str(idx))
                rel_name = local if idx == 0 else f"{local}/{idx}"
            attr_chars = sum(len(k) + len(v) + 4 for k, v in attrs)
            stack.append(_Node(local, tokens, rel_name, attrs, chars=attr_chars))
        elif kind == TEXT:
            node = stack[-1]
            chunk = event[1]
            if chunk.strip():
                node.text_parts.append(chunk)
                node.chars += len(chunk)
            elif node.text_parts:
                node.text_parts.append(" ")
        else:
            node = stack.pop()
            if node.streamed:
                rest = " ".join("".join(node.text_parts).split())
                if rest:
                    for piece in cited_pieces(node.tokens, iter([rest]), settings):
                        emitted += 1
                        yield piece
                continue
            completed = node.as_completed()
            if not stack:
                if completed.own_lines:
                    for piece in cited_pieces(completed.tokens, iter(completed.own_lines), settings, completed.fields):
                        emitted += 1
                        yield piece
                continue
            parent = stack[-1]
            if parent.streamed:
                if completed.own_lines:
                    for piece in cited_pieces(completed.tokens, iter(completed.own_lines), settings, completed.fields):
                        emitted += 1
                        yield piece
                continue
            if not completed.own_lines:
                continue
            parent.buffered.append(completed)
            parent.chars += sum(len(line) + 1 for line in completed.as_parent_lines)
            if parent.chars > limit:
                yield from promote(len(stack) - 1)

    if emitted == 0:
        raise ReadError("damaged", f"{inp.name} has no readable content.")


def _read_xml(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    return _read_xml_events(_events(inp, settings), inp, settings)


def _resolve_xml_events(events: Iterator[Event], tokens: tuple[str, ...], name: str,
                        settings: ReaderSettings) -> str | None:
    target_depth: int | None = None
    saw_content = False
    path: list[str] = []
    counts_stack: list[dict[str, int]] = []
    collect_stack: list[_Node] = []

    for event in events:
        kind = event[0]
        if kind == START:
            local = _local(event[1])
            attrs = _clean_attrs(event[2])
            if attrs:
                saw_content = True
            if not path:
                path = [local]
                rel = local
            else:
                counts = counts_stack[-1]
                idx = counts.get(local, 0)
                counts[local] = idx + 1
                path.extend((local, str(idx)))
                rel = local if idx == 0 else f"{local}/{idx}"
            counts_stack.append({})
            if target_depth is None and tokens and tuple(path) == tokens:
                target_depth = len(counts_stack)
                collect_stack.append(_Node(local, tuple(path), rel, attrs))
            elif target_depth is not None:
                parent = collect_stack[-1]
                parent.has_children = True
                collect_stack.append(_Node(local, tuple(path), rel, attrs))
        elif kind == TEXT:
            if event[1].strip():
                saw_content = True
            if target_depth is not None:
                node = collect_stack[-1]
                if event[1].strip():
                    node.text_parts.append(event[1])
                elif node.text_parts:
                    node.text_parts.append(" ")
        else:
            counts_stack.pop()
            if target_depth is not None:
                done = collect_stack.pop()
                if len(counts_stack) + 1 == target_depth:
                    lines = done.as_completed().own_lines
                    if lines:
                        return "\n".join(lines)[:settings.max_chunk_chars]
                    target_depth = None
                else:
                    done_completed = done.as_completed()
                    if done_completed.own_lines:
                        collect_stack[-1].buffered.append(done_completed)
            if len(path) == 1:
                path.pop()
            else:
                path.pop()
                path.pop()
    if not saw_content:
        raise ReadError("damaged", f"{name} has no readable content.")
    return None


def _resolve_xml(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    events = _events(inp, settings)
    tokens = locator.tokens if isinstance(locator, Pointer) else ()
    return _resolve_xml_events(events, tokens, inp.name, settings)


@dataclass
class _GmlFeatureState:
    feat_attrs: tuple[tuple[str, str], ...]
    lines: list[str] = field(default_factory=list)
    fields: list[tuple[str, Scalar]] = field(default_factory=list)
    geom_depth: int | None = None
    geom_type: str = ""
    geom_srs: str = ""
    geom_dim: int = 2
    dim_stack: list[int] = field(default_factory=list)
    coord_sep: str = ","
    tuple_sep: str | None = None
    geom_tag: str = ""
    geom_text: list[str] = field(default_factory=list)
    pts: int = 0
    box: list[float] | None = None
    prop_stack: list[tuple[str, tuple[tuple[str, str], ...], list[str], bool]] = field(default_factory=list)

    def start_geometry(self, depth: int, local: str, attrs: tuple[tuple[str, str], ...]) -> None:
        """Resets per-geometry tracking when a new GML geometry begins inside a feature."""
        self.geom_depth = depth
        self.geom_type = local
        self.geom_srs = next((v for k, v in attrs if k == "srsName"), "")
        self.geom_dim = _dim(attrs, 2)
        self.dim_stack = [self.geom_dim]
        self.coord_sep = ","
        self.tuple_sep = None
        self.geom_tag = ""
        self.geom_text = []
        self.pts = 0
        self.box = None

    def add_point(self, x: float, y: float) -> None:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("non-finite coordinate")
        self.pts += 1
        if self.box is None:
            self.box = [x, y, x, y]
        else:
            self.box[0] = min(self.box[0], x)
            self.box[1] = min(self.box[1], y)
            self.box[2] = max(self.box[2], x)
            self.box[3] = max(self.box[3], y)


def _dim(attrs: tuple[tuple[str, str], ...], default: int) -> int:
    for k, v in attrs:
        if k == "srsDimension" and v.isascii() and v.isdigit() and int(v) >= 2:
            return int(v)
    return default


def _raw_attr(attrs: dict[str, str], local: str) -> str | None:
    for key, value in attrs.items():
        if _local(key) == local and value:
            return value
    return None


def _parse_gml_coords(state: _GmlFeatureState, tag: str, raw: str) -> None:
    text = raw.strip()
    if not text:
        return
    if tag == "pos":
        nums = [float(p) for p in text.split()]
        if len(nums) >= 2:
            state.add_point(nums[0], nums[1])
    elif tag == "posList":
        nums = [float(p) for p in text.split()]
        step = state.geom_dim
        for i in range(0, len(nums) - 1, step):
            state.add_point(nums[i], nums[i + 1])
    else:
        pairs = text.split(state.tuple_sep) if state.tuple_sep else text.split()
        for pair in pairs:
            parts = [p.strip() for p in pair.split(state.coord_sep) if p.strip()]
            if len(parts) >= 2:
                state.add_point(float(parts[0]), float(parts[1]))


def _iter_gml(events: Iterator[Event], inp: Input) -> Iterator[tuple[str, object]]:
    """Yields ('meta', lines) or ('feature', (number, lines, fields)) from a GML FeatureCollection stream."""
    stack: list[tuple[str, tuple[tuple[str, str], ...], list[str]]] = []
    meta_lines: list[str] = []
    feature_count = 0
    feature_depth: int | None = None
    fstate: _GmlFeatureState | None = None

    for event in events:
        kind = event[0]
        if kind == START:
            local = _local(event[1])
            attrs = _clean_attrs(event[2], skip_schema_loc=True)
            depth = len(stack) + 1
            stack.append((local, attrs, []))
            if depth == 1:
                meta_lines.extend(f"@{k}: {v}" for k, v in attrs)
            elif feature_depth is None and depth == 3 and (
                stack[1][0] in _GML_WRAPPERS or stack[1][0] == _GML_MULTI
            ):
                feature_depth = depth
                feature_count += 1
                fstate = _GmlFeatureState(attrs)
                for k, v in attrs:
                    name = "id" if k in _ID_ATTRS else k
                    fstate.lines.append(f"{name}: {v}")
                    fstate.fields.append((name, v))
            elif fstate is not None:
                if fstate.geom_depth is None and local in _GML_GEOMETRIES:
                    fstate.start_geometry(depth, local, attrs)
                elif fstate.geom_depth is not None:
                    srs = next((v for k, v in attrs if k == "srsName"), "")
                    if srs and not fstate.geom_srs:
                        fstate.geom_srs = srs
                    dim = _dim(attrs, fstate.dim_stack[-1])
                    fstate.dim_stack.append(dim)
                    fstate.geom_dim = dim
                    if local in ("pos", "posList", "coordinates"):
                        fstate.geom_tag = local
                        fstate.geom_text = []
                        if local == "coordinates":
                            fstate.coord_sep = _raw_attr(event[2], "cs") or ","
                            fstate.tuple_sep = _raw_attr(event[2], "ts")
                else:
                    if fstate.prop_stack:
                        pl, pa, pt, _ = fstate.prop_stack[-1]
                        fstate.prop_stack[-1] = (pl, pa, pt, True)
                    fstate.prop_stack.append((local, attrs, [], False))
            elif depth >= 2 and stack[1][0] not in _GML_WRAPPERS and stack[1][0] != _GML_MULTI:
                meta_lines.extend(f"{'/'.join(s[0] for s in stack[1:])}/@{k}: {v}" for k, v in attrs)
        elif kind == TEXT:
            if not event[1].strip():
                continue
            if fstate is not None:
                if fstate.geom_depth is not None:
                    if fstate.geom_tag:
                        fstate.geom_text.append(event[1])
                elif fstate.prop_stack:
                    fstate.prop_stack[-1][2].append(event[1])
            elif len(stack) >= 2 and stack[1][0] not in _GML_WRAPPERS and stack[1][0] != _GML_MULTI:
                stack[-1][2].append(event[1])
        else:
            depth = len(stack)
            top_section = stack[1][0] if depth >= 2 else ""
            local, attrs, top_text = stack.pop()
            if fstate is not None:
                if depth == feature_depth:
                    counts = Counter(k for k, _ in fstate.fields)
                    fields = tuple((k, v) for k, v in fstate.fields if counts[k] == 1)
                    lines = fstate.lines
                    fstate = None
                    feature_depth = None
                    if lines:
                        yield ("feature", (feature_count, lines, fields))
                elif fstate.geom_depth is not None:
                    if fstate.geom_tag == local:
                        try:
                            _parse_gml_coords(fstate, local, "".join(fstate.geom_text))
                        except ValueError:
                            raise ReadError("damaged", f"{inp.name} has unreadable coordinates.") from None
                        fstate.geom_tag = ""
                        fstate.geom_text.clear()
                    fstate.dim_stack.pop()
                    if fstate.dim_stack:
                        fstate.geom_dim = fstate.dim_stack[-1]
                    if depth == fstate.geom_depth:
                        srs_suffix = f" ({fstate.geom_srs})" if fstate.geom_srs else ""
                        fstate.lines.append(f"geometry: {fstate.geom_type} with {fstate.pts} points{srs_suffix}")
                        if fstate.box is not None:
                            fstate.lines.append("bbox: " + ", ".join(number_text(v) for v in fstate.box))
                        fstate.geom_depth = None
                else:
                    pl, pa, pt, had_children = fstate.prop_stack.pop()
                    prefix = "/".join(item[0] for item in fstate.prop_stack + [(pl, pa, pt, had_children)])
                    for ak, av in pa:
                        fstate.lines.append(f"{prefix}/@{ak}: {av}")
                    text = " ".join("".join(pt).split())
                    if text:
                        fstate.lines.append(f"{prefix}: {text}")
                        if not fstate.prop_stack and not had_children:
                            fstate.fields.append((pl, text))
            elif depth >= 2 and top_section not in _GML_WRAPPERS and top_section != _GML_MULTI:
                text = " ".join("".join(top_text).split())
                if text:
                    meta_lines.append(f"{'/'.join([s[0] for s in stack[1:]] + [local])}: {text}")

    if feature_count == 0 and not meta_lines:
        raise ReadError("damaged", f"{inp.name} has no features.")
    if meta_lines:
        yield ("meta", meta_lines)


def _is_feature_collection(events: Iterator[Event]) -> tuple[bool, Iterator[Event]]:
    event = next(events)
    return event[0] == START and _local(event[1]) == "FeatureCollection", _replay_from([event], events)


def _replay_from(head: list[Event], tail: Iterator[Event]) -> Iterator[Event]:
    yield from head
    yield from tail


def _read_gml(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    events = _events(inp, settings)
    is_fc, replayed = _is_feature_collection(events)
    if not is_fc:
        yield from _read_xml_events(replayed, inp, settings)
        return
    emitted = False
    for kind, payload in _iter_gml(replayed, inp):
        if kind == "feature":
            number, lines, fields = payload
            for piece in packed(Feature(number), iter(lines), settings, fields):
                emitted = True
                yield piece
        else:
            for piece in packed(Pointer(), iter(payload), settings):
                emitted = True
                yield piece
    if not emitted:
        raise ReadError("damaged", f"{inp.name} has no features.")


def _resolve_gml(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    events = _events(inp, settings)
    is_fc, replayed = _is_feature_collection(events)
    if not is_fc:
        tokens = locator.tokens if isinstance(locator, Pointer) else ()
        return _resolve_xml_events(replayed, tokens, inp.name, settings)
    emitted = False
    for kind, payload in _iter_gml(replayed, inp):
        emitted = True
        if kind == "feature":
            number, lines, fields = payload
            if locator == Feature(number):
                return "\n".join(lines)[:settings.max_chunk_chars]
            if isinstance(locator, Key) and any(
                k == locator.field and scalar_text(v) == locator.value for k, v in fields
            ):
                return "\n".join(lines)[:settings.max_chunk_chars]
        elif kind == "meta" and locator == Pointer():
            return "\n".join(payload)[:settings.max_chunk_chars]
    if not emitted:
        raise ReadError("damaged", f"{inp.name} has no features.")
    return None


XML = ReaderSpec("xml", 1, _read_xml, _resolve_xml, detect_xml_encoding)
XSD = ReaderSpec("xsd", 1, _read_xml, _resolve_xml, detect_xml_encoding)
GML = ReaderSpec("gml", 1, _read_gml, _resolve_gml, detect_xml_encoding)
