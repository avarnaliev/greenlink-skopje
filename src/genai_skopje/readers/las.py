"""LAS 1.0-1.4 point clouds as tables for the SQL agent (round 012, 23.11.2026), with the standard library only.

The points are read in batches, so a cloud is never held whole in memory."""

import math
import re
import struct
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from operator import itemgetter

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Locator, TableHeader, TableRow
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.tiff import (ASCII, DOUBLE, GEO_ASCII, GEO_DIRECTORY, GEO_DOUBLES, LINEAR_UNITS, SHORT,
                                      ByteSource, GeoCrs, byte_source, geocrs_from_keys, read_geokeys,
                                      tag_from_bytes)
from genai_skopje.readers.xlsx import number_text
from genai_skopje.sql.geometry import _classify_crs

_SIGNATURE = b"LASF"
# The public header block up to the bounds (1.0-1.2), then the waveform offset (1.3), then the EVLRs and the
# 64-bit counts (1.4).
_HEADER = struct.Struct("<4sHH16sBB32s32sHHHIIBHI5I3d3d6d")
_WAVEFORM = struct.Struct("<Q")
_EXTENDED = struct.Struct("<QIQ15Q")
_HEADER_SIZES = {0: _HEADER.size, 1: _HEADER.size, 2: _HEADER.size, 3: _HEADER.size + _WAVEFORM.size,
                 4: _HEADER.size + _WAVEFORM.size + _EXTENDED.size}
# The shortest record of each point format (LAS 1.4 R15); a longer one has extra bytes after it.
_RECORD_LENGTHS = {0: 20, 1: 28, 2: 26, 3: 34, 4: 57, 5: 63, 6: 30, 7: 36, 8: 38, 9: 59, 10: 67}
_LAST_LEGACY_FORMAT = 5
# LAZ (LASzip) sets bit 7 or 6 of the point format byte, and adds this VLR; its points are compressed.
_LAZ_BITS = 0xC0
_LASZIP = ("laszip encoded", 22204)
LAZ_POINTS = "compressed LAZ point data cannot be read"
_VLR = struct.Struct("<H16sHH32s")
_EVLR = struct.Struct("<H16sHQ32s")
# The CRS records (LAS 1.4 R15): GeoKeys as in GeoTIFF, and an OGC coordinate system WKT; 2111, a math transform
# WKT, is no CRS.
_PROJECTION = "LASF_Projection"
_WKT = 2112
# The GeoKey records are the GeoKey tags of GeoTIFF, little endian: their record ID is the tag, of this type.
_GEOKEY_TYPES = {GEO_DIRECTORY: SHORT, GEO_DOUBLES: DOUBLE, GEO_ASCII: ASCII}
_CRS_RECORDS = frozenset({*_GEOKEY_TYPES, _WKT})
# Global encoding bit 4: the CRS is WKT; bit 1: the waveform data packets are inside the file.
_WKT_BIT, _INTERNAL_WAVEFORM_BIT = 16, 2
_EPSG_RE = re.compile(r'\b(?:AUTHORITY|ID)\s*[\[(]\s*"EPSG"\s*,\s*"?(?P<code>\d+)"?', re.IGNORECASE)


@dataclass(frozen=True)
class LasHeader:
    version_major: int
    version_minor: int
    file_source_id: int
    global_encoding: int
    system_id: str
    software: str
    creation_day: int
    creation_year: int
    header_size: int
    offset_to_points: int
    vlr_count: int
    point_format: int
    record_length: int
    # The 64-bit count in 1.4, else the legacy one.
    points_header: int
    legacy_points: int
    # Points by return number from 1: five in 1.0-1.3, fifteen in 1.4.
    returns_header: tuple[int, ...]
    scale: tuple[float, float, float]
    offset: tuple[float, float, float]
    # (min_x, min_y, min_z, max_x, max_y, max_z) as the header gives them.
    bounds: tuple[float, float, float, float, float, float]
    # 0 when the version has no such field.
    waveform_start: int
    evlr_start: int
    evlr_count: int
    # LAZ: the point format byte has bit 7 or 6 set, or a LASzip VLR says so (open_las).
    compressed: bool

    @property
    def version(self) -> str:
        return f"{self.version_major}.{self.version_minor}"


def _text(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("latin-1").strip()


def read_las_header(src: ByteSource, settings: ReaderSettings, name: str) -> LasHeader:
    """The public header block of a LAS file; a version or a layout this reader cannot read is refused."""
    if src.size > settings.max_las_bytes:
        raise ReadError("too_large", f"{name} has {src.size} bytes, more than max_las_bytes "
                                     f"{settings.max_las_bytes}.")
    if src.size < _HEADER.size:
        raise ReadError("damaged", f"{name} is damaged: {src.size} bytes are shorter than a LAS header.")
    (signature, source_id, encoding, _, major, minor, system_id, software, day, year, size, start, vlrs,
     point_format, length, legacy, *rest) = _HEADER.unpack(src.read_at(0, _HEADER.size))
    if signature != _SIGNATURE:
        raise ReadError("damaged", f"{name} is damaged: no LAS file signature.")
    if major != 1 or minor not in _HEADER_SIZES:
        raise ReadError("unsupported", f"{name}: LAS version {major}.{minor} is not supported.")
    if size < _HEADER_SIZES[minor]:
        raise ReadError("damaged", f"{name} is damaged: a LAS {major}.{minor} header of {size} bytes, less than "
                                   f"{_HEADER_SIZES[minor]}.")
    if start < size:
        raise ReadError("damaged", f"{name} is damaged: its point data starts at {start}, inside its header.")
    compressed, point_format = bool(point_format & _LAZ_BITS), point_format & ~_LAZ_BITS
    if point_format not in _RECORD_LENGTHS:
        raise ReadError("unsupported", f"{name}: LAS point format {point_format} is not supported.")
    if length < _RECORD_LENGTHS[point_format]:
        raise ReadError("damaged", f"{name} is damaged: point records of {length} bytes, shorter than the "
                                   f"{_RECORD_LENGTHS[point_format]} of point format {point_format}.")
    returns, scale, offset = tuple(rest[:5]), tuple(rest[5:8]), tuple(rest[8:11])
    max_x, min_x, max_y, min_y, max_z, min_z = rest[11:17]
    waveform = evlr_start = evlr_count = 0
    count = legacy
    if minor >= 3:
        (waveform,) = _WAVEFORM.unpack(src.read_at(_HEADER.size, _WAVEFORM.size))
    if minor >= 4:
        evlr_start, evlr_count, count, *wide = _EXTENDED.unpack(
            src.read_at(_HEADER.size + _WAVEFORM.size, _EXTENDED.size))
        returns = tuple(wide)
    return LasHeader(major, minor, source_id, encoding, _text(system_id), _text(software), day, year, size, start,
                     vlrs, point_format, length, count, legacy, returns, scale, offset,
                     (min_x, min_y, min_z, max_x, max_y, max_z), waveform, evlr_start, evlr_count, compressed)


@dataclass(frozen=True)
class Vlr:
    user_id: str
    record_id: int
    description: str
    # Only the payloads of the CRS records are kept; any other is b"".
    data: bytes
    # An EVLR of LAS 1.4, after the points.
    extended: bool


def _kept(user_id: str, record_id: int) -> bool:
    return user_id == _PROJECTION and record_id in _CRS_RECORDS


def read_vlrs(src: ByteSource, header: LasHeader, settings: ReaderSettings, name: str) -> list[Vlr]:
    """The VLRs between the header and the points, then the EVLRs of LAS 1.4; each lies whole inside its part of
    the file."""
    total = header.vlr_count + header.evlr_count
    if total > settings.max_las_vlrs:
        raise ReadError("too_large", f"{name} has {total} variable length records, more than max_las_vlrs "
                                     f"{settings.max_las_vlrs}.")
    found: list[Vlr] = []
    at = header.header_size
    for _ in range(header.vlr_count):
        if at + _VLR.size > header.offset_to_points:
            raise ReadError("damaged", f"{name} is damaged: a VLR at {at} crosses the start of its point data.")
        record, at = _record(src, _VLR, at, header.offset_to_points, settings, name, False)
        found.append(record)
    at = header.evlr_start
    for _ in range(header.evlr_count):
        record, at = _record(src, _EVLR, at, src.size, settings, name, True)
        found.append(record)
    return found


def _record(src: ByteSource, layout: struct.Struct, at: int, end: int, settings: ReaderSettings, name: str,
            extended: bool) -> tuple[Vlr, int]:
    """The record at `at` and the offset after it; it must end at or before `end`."""
    _, user, record_id, length, description = layout.unpack(src.read_at(at, layout.size))
    user_id, following = _text(user), at + layout.size + length
    if following > min(end, src.size):
        where = "the end of the file" if following > src.size else "the start of its point data"
        raise ReadError("damaged", f"{name} is damaged: a variable length record at {at} crosses {where}.")
    data = b""
    if _kept(user_id, record_id):
        if length > settings.max_tiff_tag_bytes:
            raise ReadError("too_large", f"{name} has a CRS record of {length} bytes, more than "
                                         f"max_tiff_tag_bytes {settings.max_tiff_tag_bytes}.")
        data = src.read_at(at + layout.size, length)
    return Vlr(user_id, record_id, _text(description), data, extended), following


def las_crs(vlrs: list[Vlr], header: LasHeader, name: str) -> GeoCrs:
    """The CRS of the cloud: GeoKeys or an OGC WKT; with both, the WKT bit of the global encoding chooses. The
    first record of each kind counts."""
    payloads: dict[int, bytes] = {}
    for record in vlrs:
        if _kept(record.user_id, record.record_id):
            payloads.setdefault(record.record_id, record.data)
    has_keys, has_wkt = GEO_DIRECTORY in payloads, _WKT in payloads
    if has_wkt and (header.global_encoding & _WKT_BIT or not has_keys):
        return crs_from_wkt(payloads[_WKT].split(b"\x00", 1)[0].decode("latin-1"))
    if not has_keys:
        return geocrs_from_keys({})
    tags = {record_id: tag_from_bytes(record_id, kind, payloads[record_id], "<", name)
            for record_id, kind in _GEOKEY_TYPES.items() if record_id in payloads}
    return geocrs_from_keys(read_geokeys(tags, name))


def crs_from_wkt(wkt: str) -> GeoCrs:
    """The CRS of an OGC WKT (1 or 2), classified as the vector readers do; the EPSG code is the last one given
    directly in the outer CRS, never one of a nested datum, unit or base CRS."""
    kind, scale = _classify_crs(None, wkt)
    epsg = _outer_epsg(wkt)
    if kind == "geographic":
        return GeoCrs(epsg, "geographic", None, None, 1, "", False)
    if kind not in ("projected", "web_mercator"):
        return GeoCrs(epsg, "unknown", None, None, 1, "", False)
    code = next((unit for unit, (_, metres) in LINEAR_UNITS.items() if math.isclose(metres, scale)), None)
    return GeoCrs(epsg, "projected", code, scale, 1, "", kind == "projected")


def _outer_epsg(wkt: str) -> int | None:
    found = None
    for match in _EPSG_RE.finditer(wkt):
        if _depth(wkt, match.start()) == 1:
            found = int(match["code"])
    return found


def _depth(text: str, end: int) -> int:
    """How deep `end` lies in the brackets of a WKT, quoted text left out."""
    depth, quoted = 0, False
    for char in text[:end]:
        if char == '"':
            quoted = not quoted
        elif not quoted and char in "[(":
            depth += 1
        elif not quoted and char in "])":
            depth -= 1
    return depth


# A point as the tables use it: (x, y, z, intensity, return_number, number_of_returns, classification).
LasPoint = tuple[float, float, float, int, int, int, int]


def _layout(header: LasHeader) -> struct.Struct:
    """X, Y, Z, intensity, the return byte and the class byte of a record; the rest, extra bytes included, is
    skipped. Formats 6-10 have a flags byte between the two."""
    if header.point_format <= _LAST_LEGACY_FORMAT:
        return struct.Struct(f"<iiiHBB{header.record_length - 16}x")
    return struct.Struct(f"<iiiHBxB{header.record_length - 17}x")


def _raw_batches(src: ByteSource, header: LasHeader, settings: ReaderSettings,
                 count: int) -> Iterator[list[tuple[int, int, int, int, int, int, int]]]:
    """The first `count` records in batches of las_batch_points, as raw X, Y and Z and decoded returns and class:
    in formats 0-5 three bits each for the returns and the low five bits for the class, in formats 6-10 four bits
    each and the whole byte."""
    layout, size, step = _layout(header), header.record_length, settings.las_batch_points
    for first in range(0, count, step):
        yield _decoded(header, layout, src.read_at(header.offset_to_points + first * size,
                                                   min(step, count - first) * size))


def _decoded(header: LasHeader, layout: struct.Struct, block: bytes) -> list[tuple[int, int, int, int, int, int, int]]:
    if header.point_format <= _LAST_LEGACY_FORMAT:
        return [(x, y, z, i, b & 7, b >> 3 & 7, c & 31) for x, y, z, i, b, c in layout.iter_unpack(block)]
    return [(x, y, z, i, b & 15, b >> 4, c) for x, y, z, i, b, c in layout.iter_unpack(block)]


def scaled(header: LasHeader, batch: list[tuple]) -> list[LasPoint]:
    """Raw records with X, Y and Z as coordinates: value times scale plus offset."""
    (sx, sy, sz), (ox, oy, oz) = header.scale, header.offset
    return [(x * sx + ox, y * sy + oy, z * sz + oz, i, r, n, c) for x, y, z, i, r, n, c in batch]


@dataclass(frozen=True)
class PointCount:
    # The whole records between the start of the points and their end.
    read: int
    # When the header says another count, or a partial record is left at the end; else None.
    warning: str | None


def point_count(src: ByteSource, header: LasHeader, settings: ReaderSettings, name: str) -> PointCount:
    """The points the file holds, whatever the header says: they end at the first EVLR (1.4), else at internal
    waveform data (1.3 and 1.4), else at the end of the file, whichever comes first after their start."""
    if header.compressed:
        raise ReadError("unsupported", f"{name}: {LAZ_POINTS}")
    start, size = header.offset_to_points, header.record_length
    if start > src.size:
        raise ReadError("damaged", f"{name} is damaged: its point data starts at {start}, after its {src.size} "
                                   f"bytes.")
    ends = [src.size]
    if header.evlr_count and header.evlr_start > start:
        ends.append(header.evlr_start)
    if header.global_encoding & _INTERNAL_WAVEFORM_BIT and header.waveform_start > start:
        ends.append(header.waveform_start)
    available, trailing = divmod(min(ends) - start, size)
    if available > settings.max_las_points:
        raise ReadError("too_large", f"{name} holds {available} points, more than max_las_points "
                                     f"{settings.max_las_points}.")
    warnings = []
    if available != header.points_header:
        warnings.append(f"The header says {header.points_header} points, the file holds {available}; all "
                        f"{available} are read.")
    if trailing:
        warnings.append(f"{trailing} trailing bytes are not a whole point record and are left out.")
    return PointCount(available, " ".join(warnings) or None)


def iter_points(src: ByteSource, header: LasHeader, settings: ReaderSettings, name: str) -> Iterator[list[LasPoint]]:
    """The points the file holds (see point_count) in batches of at most las_batch_points."""
    for batch in _raw_batches(src, header, settings, point_count(src, header, settings, name).read):
        yield scaled(header, batch)


@dataclass(frozen=True)
class ClassStats:
    classification: int
    count: int
    min_z: float
    max_z: float
    mean_z: float
    mean_intensity: float
    min_x: float
    min_y: float
    max_x: float
    max_y: float


@dataclass(frozen=True)
class CellStats:
    cell_row: int
    cell_col: int
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    classification: int
    count: int
    min_z: float
    max_z: float
    mean_z: float


@dataclass(frozen=True)
class LasSummary:
    points_read: int
    warning: str | None
    bounds: tuple[float, float, float, float, float, float] | None
    classes: tuple[ClassStats, ...]
    returns: tuple[tuple[int, int], ...]
    grid: tuple[CellStats, ...]


# Called with the index of the first point of a batch, counted from 0, and the batch, in the pass over the points.
PointSink = Callable[[int, list[LasPoint]], None]
_RETURN_NUMBER, _CLASSIFICATION = itemgetter(4), itemgetter(6)


class _Raw:
    """Count, extremes and sums of the raw integers of one class: sums of integers are exact, so the means do
    not depend on the batches."""

    def __init__(self) -> None:
        self.count = self.sum_z = self.sum_intensity = 0
        self.low: list[int] = []
        self.high: list[int] = []

    def add(self, count: int, xs: Sequence[int], ys: Sequence[int], zs: Sequence[int],
            intensities: Sequence[int]) -> None:
        low, high = [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]
        self.low = list(map(min, self.low, low)) if self.count else low
        self.high = list(map(max, self.high, high)) if self.count else high
        self.count += count
        self.sum_z += sum(zs)
        self.sum_intensity += sum(intensities)


def _axis(header: LasHeader, axis: int, raw: int) -> float:
    return raw * header.scale[axis] + header.offset[axis]


def _span(header: LasHeader, axis: int, low: int, high: int) -> tuple[float, float]:
    """The coordinates of two raw extremes, smallest first: a negative scale turns them round."""
    first, second = _axis(header, axis, low), _axis(header, axis, high)
    return min(first, second), max(first, second)


def summarize_las(src: ByteSource, header: LasHeader, settings: ReaderSettings, name: str,
                  point_sink: PointSink | None = None) -> LasSummary:
    """The statistics of the points the file holds: by class and by return in one pass, which also gives every
    batch to `point_sink`, then by class in las_grid_cells x las_grid_cells cells over the bounds of the points
    read."""
    count = point_count(src, header, settings, name)
    classes: dict[int, _Raw] = {}
    returns: Counter[int] = Counter()
    first = 0
    for batch in _raw_batches(src, header, settings, count.read):
        if point_sink is not None:
            point_sink(first, scaled(header, batch))
        first += len(batch)
        returns.update(map(_RETURN_NUMBER, batch))
        for kind, group in groupby(sorted(batch, key=_CLASSIFICATION), key=_CLASSIFICATION):
            xs, ys, zs, intensities, *_ = zip(*group)
            classes.setdefault(kind, _Raw()).add(len(xs), xs, ys, zs, intensities)
    if not classes:
        return LasSummary(0, count.warning, None, (), (), ())
    low = [min(stats.low[axis] for stats in classes.values()) for axis in range(3)]
    high = [max(stats.high[axis] for stats in classes.values()) for axis in range(3)]
    spans = [_span(header, axis, low[axis], high[axis]) for axis in range(3)]
    return LasSummary(
        count.read, count.warning, tuple(span[0] for span in spans) + tuple(span[1] for span in spans),
        tuple(_class_stats(header, kind, classes[kind]) for kind in sorted(classes)), tuple(sorted(returns.items())),
        _grid(src, header, settings, count.read, low, high, spans))


def _class_stats(header: LasHeader, kind: int, stats: _Raw) -> ClassStats:
    (min_x, max_x), (min_y, max_y), (min_z, max_z) = (
        _span(header, axis, stats.low[axis], stats.high[axis]) for axis in range(3))
    return ClassStats(kind, stats.count, min_z, max_z, _axis(header, 2, 0) + stats.sum_z / stats.count *
                      header.scale[2], stats.sum_intensity / stats.count, min_x, min_y, max_x, max_y)


def _grid(src: ByteSource, header: LasHeader, settings: ReaderSettings, count: int, low: list[int],
          high: list[int], spans: list[tuple[float, float]]) -> tuple[CellStats, ...]:
    """Count and z of each class in each cell, rows from the smallest y and columns from the smallest x, from 1.
    The cells are found in raw integers, so a point on an edge between two cells is in the second, and one on the
    largest edge in the last."""
    cells, last = settings.las_grid_cells, settings.las_grid_cells - 1
    # Each axis counts from its smallest coordinate: the smallest raw value, or the largest under a negative scale.
    (x0, y0), (dx, dy) = ((high[axis] if header.scale[axis] < 0 else low[axis] for axis in (0, 1)),
                          (-1 if header.scale[axis] < 0 else 1 for axis in (0, 1)))
    # All points on one line along an axis are in its first cell.
    wx, wy = max(high[0] - low[0], 1), max(high[1] - low[1], 1)
    found: dict[tuple[int, int, int], list[int]] = {}
    for batch in _raw_batches(src, header, settings, count):
        for x, y, z, _, _, _, kind in batch:
            key = (min((y - y0) * dy * cells // wy, last), min((x - x0) * dx * cells // wx, last), kind)
            stats = found.get(key)
            if stats is None:
                found[key] = [1, z, z, z]
                continue
            stats[0] += 1
            stats[1] = min(stats[1], z)
            stats[2] = max(stats[2], z)
            stats[3] += z
    rows = []
    for (row, col, kind), (members, low_z, high_z, sum_z) in sorted(found.items()):
        x_min, x_max = _edges(spans[0], col, cells)
        y_min, y_max = _edges(spans[1], row, cells)
        min_z, max_z = _span(header, 2, low_z, high_z)
        rows.append(CellStats(row + 1, col + 1, x_min, y_min, x_max, y_max, kind, members, min_z, max_z,
                              _axis(header, 2, 0) + sum_z / members * header.scale[2]))
    return tuple(rows)


def _edges(span: tuple[float, float], cell: int, cells: int) -> tuple[float, float]:
    """The coordinates where cell `cell` (from 0) starts and ends; the last ends exactly at the largest."""
    low, high = span
    size = (high - low) / cells
    return low + cell * size, high if cell == cells - 1 else low + (cell + 1) * size


@dataclass(frozen=True)
class LasCloud:
    name: str
    header: LasHeader
    crs: GeoCrs
    # None when the points are compressed (LAZ) and cannot be read.
    count: PointCount | None


def open_las(src: ByteSource, settings: ReaderSettings, name: str) -> LasCloud:
    """The header, the CRS and the point count of a LAS or LAZ file, without its points."""
    header = read_las_header(src, settings, name)
    vlrs = read_vlrs(src, header, settings, name)
    if any((record.user_id, record.record_id) == _LASZIP for record in vlrs):
        header = replace(header, compressed=True)
    count = None if header.compressed else point_count(src, header, settings, name)
    return LasCloud(name, header, las_crs(vlrs, header, name), count)


def las_tables(cloud: LasCloud, settings: ReaderSettings) -> tuple[str, ...]:
    """The tables of the cloud: of LAZ only las_header and las_returns, las_points only up to
    max_las_point_rows points."""
    if cloud.count is None:
        return "las_header", "las_returns"
    return ("las_header", "las_returns", "las_classes", "las_grid",
            *(("las_points",) if cloud.count.read <= settings.max_las_point_rows else ()))


HEADER_COLUMNS = (("file", "TEXT"), ("version", "TEXT"), ("point_format", "INTEGER"), ("record_length", "INTEGER"),
                  ("points_header", "INTEGER"), ("points_read", "INTEGER"), ("scale_x", "REAL"), ("scale_y", "REAL"),
                  ("scale_z", "REAL"), ("offset_x", "REAL"), ("offset_y", "REAL"), ("offset_z", "REAL"),
                  ("min_x", "REAL"), ("min_y", "REAL"), ("min_z", "REAL"), ("max_x", "REAL"), ("max_y", "REAL"),
                  ("max_z", "REAL"), ("epsg", "INTEGER"), ("crs_kind", "TEXT"), ("unit", "TEXT"),
                  ("compressed", "INTEGER"), ("points_readable", "INTEGER"), ("system_id", "TEXT"),
                  ("software", "TEXT"), ("creation_year", "INTEGER"), ("creation_day", "INTEGER"),
                  ("warning", "TEXT"), ("note", "TEXT"))
RETURN_COLUMNS = (("return_number", "INTEGER"), ("count_header", "INTEGER"), ("count_read", "INTEGER"))
CLASS_COLUMNS = (("classification", "INTEGER"), ("count", "INTEGER"), ("min_z", "REAL"), ("max_z", "REAL"),
                 ("mean_z", "REAL"), ("mean_intensity", "REAL"), ("min_x", "REAL"), ("min_y", "REAL"),
                 ("max_x", "REAL"), ("max_y", "REAL"))
GRID_COLUMNS = (("cell_row", "INTEGER"), ("cell_col", "INTEGER"), ("x_min", "REAL"), ("y_min", "REAL"),
                ("x_max", "REAL"), ("y_max", "REAL"), ("classification", "INTEGER"), ("count", "INTEGER"),
                ("min_z", "REAL"), ("max_z", "REAL"), ("mean_z", "REAL"))
POINT_COLUMNS = (("x", "REAL"), ("y", "REAL"), ("z", "REAL"), ("intensity", "INTEGER"), ("return_number", "INTEGER"),
                 ("number_of_returns", "INTEGER"), ("classification", "INTEGER"))
# The columns of each table after _row, which numbers the rows from 1.
TABLE_COLUMNS = {"las_header": HEADER_COLUMNS, "las_returns": RETURN_COLUMNS, "las_classes": CLASS_COLUMNS,
                 "las_grid": GRID_COLUMNS, "las_points": POINT_COLUMNS}


def unit_name(crs: GeoCrs) -> str | None:
    """The linear unit by name, by EPSG code when it has no name here, or by its length in metres."""
    if crs.unit_code in LINEAR_UNITS:
        return LINEAR_UNITS[crs.unit_code][0]
    if crs.unit_code is not None:
        return f"EPSG unit {crs.unit_code}"
    return f"{crs.unit_scale:g} m" if crs.unit_scale is not None else None


def header_row(cloud: LasCloud, settings: ReaderSettings) -> tuple:
    """The one row of las_header, in the order of HEADER_COLUMNS."""
    header, crs, count = cloud.header, cloud.crs, cloud.count
    return (cloud.name, header.version, header.point_format, header.record_length, header.points_header,
            count.read if count else None, *header.scale, *header.offset, *header.bounds, crs.epsg, crs.kind,
            unit_name(crs), int(header.compressed), int(count is not None), header.system_id, header.software,
            header.creation_year, header.creation_day, count.warning if count else None, _note(cloud, settings))


def _note(cloud: LasCloud, settings: ReaderSettings) -> str:
    cells = settings.las_grid_cells
    if cloud.count is None:
        return (f"{LAZ_POINTS[0].upper()}{LAZ_POINTS[1:]}: only the header, its CRS and its counts are given, and "
                f"points_read, las_returns.count_read, las_classes, las_grid and las_points are not. min_x to max_z "
                f"are the extent the header gives.")
    notes = [f"min_x to max_z are the extent the header gives; las_classes and las_grid are computed from the "
             f"points read, las_grid in {cells} x {cells} cells over their bounds."]
    if "las_points" not in las_tables(cloud, settings):
        notes.append(f"las_points is left out: {cloud.count.read} points are more than max_las_point_rows "
                     f"{settings.max_las_point_rows}.")
    return " ".join(notes)


def return_rows(cloud: LasCloud, summary: LasSummary | None) -> list[tuple[int, tuple]]:
    """(_row, row) of las_returns: every return number the header counts or a point has, from the smallest.
    count_header is NULL for a number the header has no count for, count_read without a summary (LAZ)."""
    by_header = {number: count for number, count in enumerate(cloud.header.returns_header, start=1)}
    read = dict(summary.returns) if summary is not None else {}
    numbers = sorted({number for number, count in by_header.items() if count} | set(read))
    return [(row, (number, by_header.get(number), read.get(number, 0) if summary is not None else None))
            for row, number in enumerate(numbers, start=1)]


def class_rows(summary: LasSummary) -> list[tuple[int, tuple]]:
    """(_row, row) of las_classes, by class."""
    return [(number, (stats.classification, stats.count, stats.min_z, stats.max_z, stats.mean_z,
                      stats.mean_intensity, stats.min_x, stats.min_y, stats.max_x, stats.max_y))
            for number, stats in enumerate(summary.classes, start=1)]


def grid_rows(summary: LasSummary) -> list[tuple[int, tuple]]:
    """(_row, row) of las_grid, by cell row, column and class."""
    return [(number, (cell.cell_row, cell.cell_col, cell.x_min, cell.y_min, cell.x_max, cell.y_max,
                      cell.classification, cell.count, cell.min_z, cell.max_z, cell.mean_z))
            for number, cell in enumerate(summary.grid, start=1)]


def header_text(table: str) -> str:
    return f"{table} header: {'; '.join(name for name, _ in TABLE_COLUMNS[table])}"


def row_text(table: str, row: tuple, number: int) -> str:
    """The text of row `number` of a table, the same for a piece and for a resolved locator."""
    values = dict(zip((name for name, _ in TABLE_COLUMNS[table]), row))
    if table == "las_header":
        return _header_text(values)
    if table == "las_returns":
        counted = values["count_header"]
        text = (f"return {values['return_number']}: "
                + (f"{counted} in the header" if counted is not None else "not counted in the header"))
        return text + (f", {values['count_read']} read" if values["count_read"] is not None else "")
    if table == "las_classes":
        return (f"class {values['classification']}: count {values['count']}, {_range(values, 'z')}, mean z "
                f"{_num(values['mean_z'])}, mean intensity {_num(values['mean_intensity'])}, {_range(values, 'x')}, "
                f"{_range(values, 'y')}")
    if table == "las_grid":
        return (f"cell row {values['cell_row']}, col {values['cell_col']}, x {_num(values['x_min'])} to "
                f"{_num(values['x_max'])}, y {_num(values['y_min'])} to {_num(values['y_max'])}, class "
                f"{values['classification']}: count {values['count']}, {_range(values, 'z')}, mean z "
                f"{_num(values['mean_z'])}")
    return (f"point {number}: x {_num(values['x'])}, y {_num(values['y'])}, z {_num(values['z'])}, intensity "
            f"{values['intensity']}, return {values['return_number']} of {values['number_of_returns']}, class "
            f"{values['classification']}")


def _num(value: int | float) -> str:
    return str(value) if isinstance(value, int) else number_text(value)


def _range(values: dict, axis: str) -> str:
    return f"{axis} {_num(values[f'min_{axis}'])} to {_num(values[f'max_{axis}'])}"


def _header_text(values: dict) -> str:
    parts = [f"LAS {values['version']}", f"point format {values['point_format']}",
             f"records of {values['record_length']} bytes", f"{values['points_header']} points in the header",
             f"{values['points_read']} read" if values["points_readable"] else "compressed (LAZ)",
             f"CRS {values['crs_kind']}" + (f" EPSG:{values['epsg']}" if values["epsg"] is not None else "")]
    if values["unit"] is not None:
        parts.append(f"unit {values['unit']}")
    parts += [_range(values, axis) for axis in "xyz"]
    parts += [f"scale {' '.join(_num(values[f'scale_{axis}']) for axis in 'xyz')}",
              f"offset {' '.join(_num(values[f'offset_{axis}']) for axis in 'xyz')}"]
    if values["system_id"]:
        parts.append(f"system {values['system_id']}")
    if values["software"]:
        parts.append(f"software {values['software']}")
    if values["creation_year"]:
        parts.append(f"created {values['creation_year']} day {values['creation_day']}")
    warning = f" Warning: {values['warning']}" if values["warning"] else ""
    return f"{values['file']}: {', '.join(parts)}.{warning} {values['note']}"


def _pieces(locator: Locator, text: str, limit: int) -> Iterator[Piece]:
    for start in range(0, len(text), limit):
        yield Piece(locator, text[start:start + limit], (), start > 0)


def table_rows(cloud: LasCloud, summary: LasSummary | None,
               settings: ReaderSettings) -> dict[str, list[tuple[int, tuple]]]:
    """(_row, row) of every table but las_points; without a summary (LAZ) only las_header and las_returns."""
    rows = {"las_header": [(1, header_row(cloud, settings))], "las_returns": return_rows(cloud, summary)}
    if summary is not None:
        rows |= {"las_classes": class_rows(summary), "las_grid": grid_rows(summary)}
    return rows


def _summary(src: ByteSource, cloud: LasCloud, settings: ReaderSettings) -> LasSummary | None:
    return summarize_las(src, cloud.header, settings, cloud.name) if cloud.count is not None else None


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    """las_header, las_returns, las_classes and las_grid, each a header and its rows; las_points is only a table of
    the SQL agent, never a piece per point."""
    with byte_source(inp, settings, settings.max_raster_memory_bytes) as src:
        cloud = open_las(src, settings, inp.name)
        rows = table_rows(cloud, _summary(src, cloud, settings), settings)
    for table, found in rows.items():
        yield from _pieces(TableHeader(table), header_text(table), settings.max_chunk_chars)
        for number, row in found:
            yield from _pieces(TableRow(table, number), row_text(table, row, number), settings.max_chunk_chars)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    """The text of a header or a row of the five tables, or None when there is no such table or row. A point
    reads only its own record; a point of LAZ cannot be read. The file is opened first, so a damaged cloud is
    damaged whatever the locator."""
    with byte_source(inp, settings, settings.max_raster_memory_bytes) as src:
        cloud = open_las(src, settings, inp.name)
        if not isinstance(locator, (TableHeader, TableRow)):
            return None
        if cloud.count is None and isinstance(locator, TableRow) and locator.table == "las_points":
            raise ReadError("unsupported", f"{inp.name}: {LAZ_POINTS}")
        if locator.table not in las_tables(cloud, settings):
            return None
        if isinstance(locator, TableHeader):
            text = header_text(locator.table)
        elif locator.table == "las_points":
            text = _point_text(src, cloud, locator.row)
        else:
            summary = _summary(src, cloud, settings) if locator.table != "las_header" else None
            rows = dict(table_rows(cloud, summary, settings)[locator.table])
            text = row_text(locator.table, rows[locator.row], locator.row) if locator.row in rows else None
    return text[:settings.max_chunk_chars] if text is not None else None


def _point_text(src: ByteSource, cloud: LasCloud, number: int) -> str | None:
    """The text of point `number`, from 1, of a cloud whose points can be read."""
    header, count = cloud.header, cloud.count
    if not 1 <= number <= count.read:
        return None
    block = src.read_at(header.offset_to_points + (number - 1) * header.record_length, header.record_length)
    (point,) = scaled(header, _decoded(header, _layout(header), block))
    return row_text("las_points", point, number)


LAS = ReaderSpec("las", 1, _read, _resolve)
