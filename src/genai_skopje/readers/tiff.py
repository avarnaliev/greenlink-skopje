"""The structure of TIFF and BigTIFF files (round 012, 23.11.2026): the header and the image file directories (IFDs)
with their tags, shared by the GeoTIFF reader, EXIF in JPEG and the GeoKeys of LAS."""

import io
import struct
from dataclasses import dataclass
from typing import BinaryIO

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input, ReadError
from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE, _WEB_MERCATOR_RE

BYTE, ASCII, SHORT, LONG, RATIONAL, UNDEFINED, SRATIONAL, DOUBLE, LONG8 = 1, 2, 3, 4, 5, 7, 10, 12, 16
# Type code: (size of one value in bytes, struct format of one number; a rational is two numbers).
TYPES = {1: (1, "B"), 2: (1, ""), 3: (2, "H"), 4: (4, "I"), 5: (8, "I"), 6: (1, "b"), 7: (1, ""), 8: (2, "h"),
         9: (4, "i"), 10: (8, "i"), 11: (4, "f"), 12: (8, "d"), 13: (4, "I"), 16: (8, "Q"), 17: (8, "q"),
         18: (8, "Q")}
# The names of the types (TIFF 6.0, section 2; TIFF Technical Note 1; BigTIFF), for messages.
TYPE_NAMES = {1: "BYTE", 2: "ASCII", 3: "SHORT", 4: "LONG", 5: "RATIONAL", 6: "SBYTE", 7: "UNDEFINED", 8: "SSHORT",
              9: "SLONG", 10: "SRATIONAL", 11: "FLOAT", 12: "DOUBLE", 13: "IFD", 16: "LONG8", 17: "SLONG8",
              18: "IFD8"}
_BYTE_ORDERS = {b"II": "<", b"MM": ">"}
_CLASSIC, _BIG = 42, 43


@dataclass(frozen=True)
class _Layout:
    count: str
    entry: str
    offset: str

    @property
    def inline(self) -> int:
        return struct.calcsize(f"<{self.offset}")

    @property
    def entry_size(self) -> int:
        return struct.calcsize(f"<{self.entry}{self.offset}")


# Classic entries are 12 bytes with 4 inline; BigTIFF entries are 20 bytes with 8 inline.
_LAYOUTS = {False: _Layout("H", "HHI", "I"), True: _Layout("Q", "HHQ", "Q")}


class ByteSource:
    """Random access to the bytes of one source: bytes in memory or a seekable binary stream, which `close` (or the
    end of a `with` block) closes."""

    def __init__(self, name: str, source: bytes | BinaryIO) -> None:
        self.name = name
        if isinstance(source, bytes):
            self._data, self._stream = source, None
            self.size = len(source)
        else:
            self._data, self._stream = b"", source
            self.size = source.seek(0, io.SEEK_END)

    def read_at(self, offset: int, length: int) -> bytes:
        """`length` bytes from `offset`; a range outside the data, or a short read, is damaged."""
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ReadError("damaged", f"{self.name} is damaged: bytes {offset} to {offset + length} are outside "
                                       f"its {self.size} bytes.")
        if self._stream is None:
            return self._data[offset:offset + length]
        self._stream.seek(offset)
        block = self._stream.read(length)
        if len(block) != length:
            raise ReadError("damaged", f"{self.name} is damaged: {len(block)} of {length} bytes read at {offset}.")
        return block

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()

    def __enter__(self) -> "ByteSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def byte_source(inp: Input, settings: ReaderSettings, max_memory: int) -> ByteSource:
    """The bytes of `inp`: its stream when seekable, else the whole input in memory, at most `max_memory` bytes."""
    stream = inp.open()
    if stream.seekable():
        return ByteSource(inp.name, stream)
    with stream:
        if inp.size > max_memory:
            raise ReadError("too_large", f"{inp.name} cannot be read in place and its {inp.size} bytes are more "
                                         f"than the {max_memory} it may hold in memory.")
        data = stream.read(max_memory + 1)
    if len(data) > max_memory:
        raise ReadError("too_large", f"{inp.name} cannot be read in place and is longer than the {max_memory} bytes "
                                     f"it may hold in memory.")
    return ByteSource(inp.name, data)


@dataclass(frozen=True)
class TiffTag:
    tag: int
    type: int
    count: int
    # Numbers; (num, den) pairs for rationals; one str for ASCII; one bytes for UNDEFINED.
    values: tuple


@dataclass(frozen=True)
class TiffHeader:
    order: str
    big: bool
    first_ifd: int


def read_header(src: ByteSource, name: str, base: int = 0) -> TiffHeader:
    """The byte order, the variant and the offset of the first IFD, relative to `base`."""
    head = src.read_at(base, 8)
    order = _BYTE_ORDERS.get(head[:2])
    if order is None:
        raise ReadError("damaged", f"{name} is damaged: no TIFF byte order mark.")
    magic, first_ifd = struct.unpack(f"{order}HI", head[2:8])
    if magic == _CLASSIC:
        return TiffHeader(order, False, first_ifd)
    if magic != _BIG:
        raise ReadError("damaged", f"{name} is damaged: no TIFF version number.")
    bytesize, reserved = struct.unpack(f"{order}HH", head[4:8])
    if bytesize != 8 or reserved != 0:
        raise ReadError("damaged", f"{name} is damaged: BigTIFF header has offset size {bytesize} and reserved "
                                   f"{reserved}, not 8 and 0.")
    (first_ifd,) = struct.unpack(f"{order}Q", src.read_at(base + 8, 8))
    return TiffHeader(order, True, first_ifd)


def read_ifd(src: ByteSource, header: TiffHeader, offset: int, settings: ReaderSettings, name: str,
             base: int = 0) -> tuple[dict[int, TiffTag], int]:
    """The tags of the IFD at `offset` (relative to `base`) and the offset of the next IFD, 0 for none. A tag of a
    type TIFF does not know is kept without values: its size is unknown, so its value is never read nor checked, and
    tag_values finds it damaged when a reader uses it (decision of 23.11.2026)."""
    if offset == 0:
        raise ReadError("damaged", f"{name} is damaged: an image directory at offset 0.")
    order, layout = header.order, _LAYOUTS[header.big]
    count_size = struct.calcsize(f"<{layout.count}")
    (count,) = struct.unpack(f"{order}{layout.count}", src.read_at(base + offset, count_size))
    if count > settings.max_tiff_ifd_entries:
        raise ReadError("too_large", f"{name} has an image directory of {count} entries, more than "
                                     f"max_tiff_ifd_entries {settings.max_tiff_ifd_entries}.")
    entries = count * layout.entry_size
    block = src.read_at(base + offset + count_size, entries + layout.inline)
    tags: dict[int, TiffTag] = {}
    for start in range(0, entries, layout.entry_size):
        field = start + layout.entry_size - layout.inline
        tag, kind, number = struct.unpack(f"{order}{layout.entry}", block[start:field])
        if kind not in TYPES:
            tags[tag] = TiffTag(tag, kind, number, ())
            continue
        size = TYPES[kind][0] * number
        if size > settings.max_tiff_tag_bytes:
            raise ReadError("too_large", f"{name} has a TIFF tag {tag} of {size} bytes, more than "
                                         f"max_tiff_tag_bytes {settings.max_tiff_tag_bytes}.")
        value = block[field:field + layout.inline]
        raw = (value[:size] if size <= layout.inline
               else src.read_at(base + struct.unpack(f"{order}{layout.offset}", value)[0], size))
        tags[tag] = TiffTag(tag, kind, number, _values(kind, number, raw, order))
    (following,) = struct.unpack(f"{order}{layout.offset}", block[entries:])
    return tags, following


def next_ifd_offset(src: ByteSource, header: TiffHeader, offset: int, base: int = 0) -> int:
    """The offset of the IFD after the one at `offset`, reading only its entry count and its next-IFD field."""
    layout = _LAYOUTS[header.big]
    count_size = struct.calcsize(f"<{layout.count}")
    (count,) = struct.unpack(f"{header.order}{layout.count}", src.read_at(base + offset, count_size))
    field = base + offset + count_size + count * layout.entry_size
    return struct.unpack(f"{header.order}{layout.offset}", src.read_at(field, layout.inline))[0]


@dataclass(frozen=True)
class Count:
    """How many values a tag may hold: one of `choices` when there are any, else at least `least` and a multiple of
    `step`."""
    choices: frozenset[int] = frozenset()
    least: int = 1
    step: int = 1

    def allows(self, number: int) -> bool:
        if self.choices:
            return number in self.choices
        return number >= self.least and number % self.step == 0

    def __str__(self) -> str:
        if self.choices:
            return " or ".join(map(str, sorted(self.choices)))
        return f"{self.least} or more" + (f", a multiple of {self.step}" if self.step > 1 else "")


def exactly(number: int) -> Count:
    return Count(frozenset({number}))


def one_or(number: int) -> Count:
    """One value, or `number` of them, such as one for every sample."""
    return Count(frozenset({1, number}))


def at_least(number: int, step: int = 1) -> Count:
    return Count(least=number, step=step)


def tag_values(tags: dict[int, TiffTag], tag: int, name: str, *, types: frozenset[int], count: Count,
               default: tuple | None = None) -> tuple:
    """The values of `tag` when its type is one of `types` and `count` allows its number of values; `default` when it
    is absent, and an absent tag without a default (a required one) is damaged. The message names the tag, its type
    and its count, never its values, so its length does not depend on the file (decision of 23.11.2026). A type TIFF
    does not know is named by its code."""
    found = tags.get(tag)
    if found is None:
        if default is None:
            raise ReadError("damaged", f"{name} is damaged: TIFF tag {tag} is missing.")
        return default
    if found.type not in types or not count.allows(found.count):
        expected = " or ".join(TYPE_NAMES[kind] for kind in sorted(types))
        kind = TYPE_NAMES.get(found.type, f"{found.type} (unknown)")
        raise ReadError("damaged", f"{name} is damaged: TIFF tag {tag} has type {kind} and {found.count} values, "
                                   f"not {expected} and {count}.")
    return found.values


def tag_from_bytes(tag: int, kind: int, raw: bytes, order: str, name: str) -> TiffTag:
    """The tag whose values of type `kind` are the bytes `raw`, as a LAS record holds a GeoKey tag; bytes that are
    no whole number of values are damaged."""
    size = TYPES[kind][0]
    if len(raw) % size:
        raise ReadError("damaged", f"{name} is damaged: TIFF tag {tag} of type {TYPE_NAMES[kind]} has {len(raw)} "
                                   f"bytes, not a whole number of values.")
    return TiffTag(tag, kind, len(raw) // size, _values(kind, len(raw) // size, raw, order))


def _values(kind: int, count: int, raw: bytes, order: str) -> tuple:
    if kind == ASCII:
        return (raw.decode("latin-1").rstrip("\x00"),)
    if kind == UNDEFINED:
        return (bytes(raw),)
    if kind in (RATIONAL, SRATIONAL):
        numbers = struct.unpack(f"{order}{2 * count}{TYPES[kind][1]}", raw)
        return tuple(zip(numbers[::2], numbers[1::2]))
    return struct.unpack(f"{order}{count}{TYPES[kind][1]}", raw)


# GeoKeys (GeoTIFF 1.1, OGC 19-008): where a key's value is, the keys this reader uses, and the linear units it
# knows, in metres per unit.
GEO_DIRECTORY, GEO_DOUBLES, GEO_ASCII = 34735, 34736, 34737
_MODEL_TYPE, _RASTER_TYPE, _CITATION, _GEOGRAPHIC_TYPE = 1024, 1025, 1026, 2048
_PROJECTED_TYPE, _PCS_CITATION, _COORD_TRANS, _LINEAR_UNITS = 3072, 3073, 3075, 3076
_USER_DEFINED = 32767
_MAX_SHORT = 0xFFFF
# A Mercator keeps angles, not areas: Web/World Mercator codes from epsg_crs.toml, and CT_Mercator.
_MERCATOR_EPSG = frozenset(
    int(code.removeprefix("EPSG:"))
    for code, entry in VERIFIED_CRS_TABLE.items()
    if entry.kind in ("web_mercator", "world_mercator")
)
_CT_MERCATOR = 7
_MODEL_KINDS = {1: "projected", 2: "geographic", 3: "geocentric"}
LINEAR_UNITS = {9001: ("metre", 1.0), 9002: ("foot", 0.3048), 9003: ("US survey foot", 1200 / 3937),
                9036: ("kilometre", 1000.0)}


@dataclass(frozen=True)
class GeoCrs:
    epsg: int | None
    # 'projected', 'geographic', 'geocentric' or 'unknown'.
    kind: str
    unit_code: int | None
    # Metres per CRS unit; None when the unit is not known.
    unit_scale: float | None
    # 1 PixelIsArea, 2 PixelIsPoint.
    raster_type: int
    citation: str
    # Projected with a known linear unit, and not a Mercator: only then is an area in square metres computed.
    area_ok: bool


def parse_geokeys(directory: tuple[int, ...], doubles: tuple[float, ...], ascii: str,
                  name: str) -> dict[int, int | float | str]:
    """The GeoKeys of a GeoKeyDirectory: a header [version, revision, minor, count], then entries [key, location,
    count, value]. Location 0 holds the value itself, GeoDoubleParams and GeoAsciiParams hold it at the offset
    `value`; a key elsewhere is skipped. An entry outside its array, a directory of other values than unsigned
    shorts, or parameters that are not numbers, are damaged."""
    if not all(isinstance(number, int) and 0 <= number <= _MAX_SHORT for number in directory):
        raise ReadError("damaged", f"{name} is damaged: its GeoKey directory holds values that are not unsigned "
                                   f"shorts.")
    if not all(isinstance(number, (int, float)) for number in doubles):
        raise ReadError("damaged", f"{name} is damaged: its GeoKey double parameters are not numbers.")
    if len(directory) < 4 or 4 + 4 * directory[3] > len(directory):
        raise ReadError("damaged", f"{name} is damaged: its GeoKey directory is shorter than its count.")
    keys: dict[int, int | float | str] = {}
    for at in range(4, 4 + 4 * directory[3], 4):
        key, location, count, value = directory[at:at + 4]
        if location == 0:
            keys[key] = value
        elif location in (GEO_DOUBLES, GEO_ASCII):
            source = doubles if location == GEO_DOUBLES else ascii
            if value + count > len(source):
                raise ReadError("damaged", f"{name} is damaged: GeoKey {key} points outside its parameters.")
            if location == GEO_ASCII:
                keys[key] = ascii[value:value + count].removesuffix("|")
            else:
                keys[key] = doubles[value] if count == 1 else tuple(doubles[value:value + count])
    return keys


def read_geokeys(tags: dict[int, TiffTag], name: str) -> dict[int, int | float | str]:
    """The GeoKeys of the GeoKey tags of a TIFF image or of LAS records; none without a GeoKeyDirectory, and then its
    parameters are not read. Each tag is read by tag_values with the type and count of GeoTIFF 1.1: the directory
    SHORT, a header and entries of four each; the parameters DOUBLE and ASCII, one value at least."""
    directory = tag_values(tags, GEO_DIRECTORY, name, types=frozenset({SHORT}), count=at_least(4, 4), default=())
    if not directory:
        return {}
    doubles = tag_values(tags, GEO_DOUBLES, name, types=frozenset({DOUBLE}), count=at_least(1), default=())
    (ascii,) = tag_values(tags, GEO_ASCII, name, types=frozenset({ASCII}), count=at_least(1), default=("",))
    return parse_geokeys(directory, doubles, ascii, name)


def geocrs_from_keys(keys: dict) -> GeoCrs:
    """The CRS the GeoKeys describe. Without GTModelType a ProjectedCSType makes it projected and a GeographicType
    geographic. The linear unit is ProjLinearUnits only: it is never guessed from the EPSG code."""
    model = keys.get(_MODEL_TYPE)
    if model is None:
        kind = "projected" if _PROJECTED_TYPE in keys else "geographic" if _GEOGRAPHIC_TYPE in keys else "unknown"
    else:
        kind = _MODEL_KINDS.get(model, "unknown")
    code = keys.get({"projected": _PROJECTED_TYPE, "geographic": _GEOGRAPHIC_TYPE}.get(kind, 0))
    epsg = code if isinstance(code, int) and code != _USER_DEFINED else None
    unit = keys.get(_LINEAR_UNITS) if kind == "projected" else None
    unit_code = unit if isinstance(unit, int) else None
    unit_scale = LINEAR_UNITS[unit_code][1] if unit_code in LINEAR_UNITS else None
    citation = "; ".join(text for text in (keys.get(_CITATION), keys.get(_PCS_CITATION)) if isinstance(text, str))
    mercator = (epsg in _MERCATOR_EPSG or keys.get(_COORD_TRANS) == _CT_MERCATOR
                or _WEB_MERCATOR_RE.search(citation) is not None)
    return GeoCrs(epsg, kind, unit_code, unit_scale, 2 if keys.get(_RASTER_TYPE) == 2 else 1, citation,
                  kind == "projected" and unit_scale is not None and not mercator)
