"""The metadata of JPEG images as one table for the SQL agent (round 012, 23.11.2026), with the standard library
only: the frame header and EXIF. The image itself is never decoded."""

import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass, replace

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Locator, TableHeader, TableRow
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.tiff import (ASCII, BYTE, LONG, RATIONAL, SHORT, ByteSource, TiffHeader, TiffTag, at_least,
                                      exactly, read_header, read_ifd, tag_values)
from genai_skopje.readers.xlsx import number_text

_SOI = b"\xff\xd8"
_EOI, _SOS = 0xD9, 0xDA
# Markers without a length: TEM and the restart markers RST0-RST7 (ITU T.81, table B.1).
_STANDALONE = frozenset({0x01, *range(0xD0, 0xD8)})
# The frame headers (SOF) by their coding process; C4 (DHT), C8 (JPG) and CC (DAC) are no frame.
PROCESSES = {0xC0: "baseline", 0xC1: "extended sequential", 0xC2: "progressive", 0xC3: "lossless",
             0xC5: "differential sequential", 0xC6: "differential progressive", 0xC7: "differential lossless",
             0xC9: "extended sequential, arithmetic", 0xCA: "progressive, arithmetic", 0xCB: "lossless, arithmetic",
             0xCD: "differential sequential, arithmetic", 0xCE: "differential progressive, arithmetic",
             0xCF: "differential lossless, arithmetic"}
_FRAME = struct.Struct(">BHHB")
# EXIF (CIPA DC-008): the first APP1 whose payload starts with "Exif\0\0" holds a TIFF structure.
_APP1 = 0xE1
_EXIF_MAGIC = b"Exif\x00\x00"
# The name EXIF's errors are made with, so that a note never names the file.
_EXIF = "EXIF"
_MAKE, _MODEL, _ORIENTATION, _DATETIME, _EXIF_IFD, _GPS_IFD = 0x010F, 0x0110, 0x0112, 0x0132, 0x8769, 0x8825
_DATETIME_ORIGINAL = 0x9003
_LAT_REF, _LAT, _LON_REF, _LON, _ALT_REF, _ALT = 1, 2, 3, 4, 5, 6
_ALT_SIGNS = {0: 1, 1: -1}
_EXIF_DATE = re.compile(r"(\d{4}):(\d{2}):(\d{2}) (\d{2}:\d{2}:\d{2})")
# The type and count of each tag this reader reads (CIPA DC-008). A date may be of any length, as it is kept as
# written when it is not in the EXIF form; a GPS reference is one letter and its NUL.
_TAG_SHAPES = {
    _MAKE: (ASCII, at_least(1)), _MODEL: (ASCII, at_least(1)), _DATETIME: (ASCII, at_least(1)),
    _DATETIME_ORIGINAL: (ASCII, at_least(1)), _ORIENTATION: (SHORT, exactly(1)), _EXIF_IFD: (LONG, exactly(1)),
    _GPS_IFD: (LONG, exactly(1)), _LAT_REF: (ASCII, exactly(2)), _LAT: (RATIONAL, exactly(3)),
    _LON_REF: (ASCII, exactly(2)), _LON: (RATIONAL, exactly(3)), _ALT_REF: (BYTE, exactly(1)),
    _ALT: (RATIONAL, exactly(1)),
}
# The names of those tags (CIPA DC-008), for the note of a value that cannot be read.
_TAG_NAMES = {
    _MAKE: "Make", _MODEL: "Model", _ORIENTATION: "Orientation", _DATETIME: "DateTime",
    _DATETIME_ORIGINAL: "DateTimeOriginal", _EXIF_IFD: "ExifIFDPointer", _GPS_IFD: "GPSInfoIFDPointer",
    _LAT_REF: "GPSLatitudeRef", _LAT: "GPSLatitude", _LON_REF: "GPSLongitudeRef", _LON: "GPSLongitude",
    _ALT_REF: "GPSAltitudeRef", _ALT: "GPSAltitude",
}
_DAMAGED_PREFIX = f"{_EXIF} is damaged: "


@dataclass(frozen=True)
class JpegMeta:
    width: int
    # None when the frame says 0: the height is defined later, by a DNL marker after the first scan.
    height: int | None
    components: int
    # The sample precision.
    bits: int
    process: str
    has_exif: bool = False
    datetime_original: str | None = None
    datetime: str | None = None
    make: str | None = None
    model: str | None = None
    orientation: int | None = None
    # Decimal degrees, negative to the south and west; None when unknown.
    gps_lat: float | None = None
    gps_lon: float | None = None
    # Metres, negative below sea level.
    gps_alt_m: float | None = None
    # Why EXIF that is there could not be read.
    exif_note: str | None = None


class _Header:
    """Reads the markers of one file, never past max_image_header_bytes from its start."""

    def __init__(self, src: ByteSource, settings: ReaderSettings, name: str) -> None:
        self.src, self.limit, self.name = src, settings.max_image_header_bytes, name

    def read(self, offset: int, length: int, what: str) -> bytes:
        """`length` bytes at `offset`; past the limit is too_large, past the end of the data is damaged by `what`."""
        end = offset + length
        if end > self.limit:
            raise ReadError("too_large", f"{self.name} has no scan within its first {self.limit} bytes, the "
                                         f"max_image_header_bytes it may read.")
        if end > self.src.size:
            raise self.damaged(what)
        return self.src.read_at(offset, length)

    def damaged(self, what: str) -> ReadError:
        return ReadError("damaged", f"{self.name} is damaged: {what}.")


def read_jpeg_meta(src: ByteSource, settings: ReaderSettings, name: str) -> JpegMeta:
    """The frame header of a JPEG, read marker by marker up to its first scan (SOS). The image data after it is
    never read. No start of image, a byte where a marker must start, a bad marker length, or the end of the image
    or of the data before the scan is damaged; so is a scan before any frame header."""
    header = _Header(src, settings, name)
    if src.size < len(_SOI) or src.read_at(0, len(_SOI)) != _SOI:
        raise header.damaged("no JPEG start of image (SOI)")
    frame: JpegMeta | None = None
    tiff: bytes | None = None
    at = len(_SOI)
    ended = "it ends before its scan (SOS)"
    while True:
        if header.read(at, 1, ended) != b"\xff":
            raise header.damaged(f"no marker at byte {at}")
        at += 1
        code = header.read(at, 1, ended)[0]
        while code == 0xFF:
            at += 1
            code = header.read(at, 1, ended)[0]
        at += 1
        if code in _STANDALONE:
            continue
        if code == _EOI:
            raise header.damaged("its image ends (EOI) before its scan (SOS)")
        if code == _SOS:
            if frame is None:
                raise header.damaged("no SOF before SOS")
            return frame if tiff is None else _with_exif(frame, tiff, settings)
        (length,) = struct.unpack(">H", header.read(at, 2, ended))
        if length < 2:
            raise header.damaged(f"bad marker length {length} at byte {at}")
        payload = header.read(at + 2, length - 2, f"bad marker length {length} at byte {at}")
        if code in PROCESSES and frame is None:
            frame = _frame(code, payload, header)
        elif code == _APP1 and tiff is None and payload.startswith(_EXIF_MAGIC):
            tiff = payload[len(_EXIF_MAGIC):]
        at += length


def _frame(code: int, payload: bytes, header: _Header) -> JpegMeta:
    if len(payload) < _FRAME.size:
        raise header.damaged("its frame header (SOF) is too short for its size")
    bits, height, width, components = _FRAME.unpack_from(payload)
    return JpegMeta(width, height or None, components, bits, PROCESSES[code])


def _with_exif(frame: JpegMeta, tiff: bytes, settings: ReaderSettings) -> JpegMeta:
    """The frame with its EXIF. EXIF whose structure is broken leaves the frame as it is, with a note why (the
    owner's decision of 23.11.2026): only a broken JPEG structure is damaged. A value of another type or count is
    None, with the reason in the note, and the other values stay (decision of 23.11.2026)."""
    try:
        fields = _exif_fields(ByteSource(_EXIF, tiff), settings)
    except ReadError as error:
        return replace(frame, exif_note=f"EXIF unreadable: {_reason(error)}")
    return replace(frame, has_exif=True, **fields)


def _reason(error: ReadError) -> str:
    return str(error).removeprefix(_DAMAGED_PREFIX)


class _Tags:
    """Reads the EXIF tags one at a time, by the type and count _TAG_SHAPES gives: another type or count makes that
    value None and keeps its reason for the note, which names each tag once and never quotes a value."""

    def __init__(self) -> None:
        self.problems: list[str] = []

    def values(self, tags: dict[int, TiffTag], tag: int, default: tuple = ()) -> tuple | None:
        """The values of `tag`, `default` when it is absent, or None when they cannot be read."""
        kind, count = _TAG_SHAPES[tag]
        try:
            return tag_values(tags, tag, _EXIF, types=frozenset({kind}), count=count, default=default)
        except ReadError as error:
            self.problems.append(f"{_TAG_NAMES[tag]}: {_reason(error).removesuffix('.')}")
            return None

    def note(self) -> str | None:
        return f"EXIF values unreadable: {'; '.join(self.problems)}." if self.problems else None


def _exif_fields(src: ByteSource, settings: ReaderSettings) -> dict:
    """The tags of IFD0, the Exif IFD and the GPS IFD, and the note of the values that cannot be read. `src` holds
    only the TIFF structure of the APP1 payload, so an offset outside it is damaged, never read from the rest of the
    file."""
    header = read_header(src, _EXIF)
    ifd0, _ = read_ifd(src, header, header.first_ifd, settings, _EXIF)
    tags = _Tags()
    exif = _directory(src, header, ifd0, _EXIF_IFD, settings, tags)
    gps = _directory(src, header, ifd0, _GPS_IFD, settings, tags)
    fields = {"datetime_original": _date(_text(tags, exif, _DATETIME_ORIGINAL)),
              "datetime": _date(_text(tags, ifd0, _DATETIME)), "make": _text(tags, ifd0, _MAKE),
              "model": _text(tags, ifd0, _MODEL), "orientation": _integer(tags, ifd0, _ORIENTATION),
              "gps_lat": _coordinate(tags, gps, _LAT_REF, _LAT, ("N", "S"), 90.0),
              "gps_lon": _coordinate(tags, gps, _LON_REF, _LON, ("E", "W"), 180.0), "gps_alt_m": _altitude(tags, gps)}
    return fields | {"exif_note": tags.note()}


def _directory(src: ByteSource, header: TiffHeader, ifd0: dict[int, TiffTag], pointer: int,
               settings: ReaderSettings, tags: _Tags) -> dict[int, TiffTag]:
    """The tags of the IFD that the tag `pointer` of IFD0 points at; none without that tag, or when the pointer
    cannot be read. An IFD that cannot be read where it points is a broken structure."""
    offset = tags.values(ifd0, pointer)
    return read_ifd(src, header, offset[0], settings, _EXIF)[0] if offset else {}


def _text(tags: _Tags, directory: dict[int, TiffTag], tag: int) -> str | None:
    """ASCII stripped of NULs and spaces; None when absent, empty or unreadable."""
    values = tags.values(directory, tag)
    return (values[0].strip("\x00 ") or None) if values else None


def _date(text: str | None) -> str | None:
    """"YYYY:MM:DD HH:MM:SS" as "YYYY-MM-DD HH:MM:SS"; any other text as written."""
    found = _EXIF_DATE.fullmatch(text) if text is not None else None
    return f"{found[1]}-{found[2]}-{found[3]} {found[4]}" if found else text


def _integer(tags: _Tags, directory: dict[int, TiffTag], tag: int) -> int | None:
    values = tags.values(directory, tag)
    return values[0] if values else None


def _coordinate(tags: _Tags, gps: dict[int, TiffTag], ref_tag: int, tag: int, refs: tuple[str, str],
                limit: float) -> float | None:
    """Decimal degrees of three rationals (degrees, minutes, seconds), negative for the second reference. A missing,
    unknown or unreadable reference, a zero denominator or a value beyond `limit` is None: the sign or the value is
    unknown. Without the value its reference is not read."""
    value = tags.values(gps, tag)
    if not value:
        return None
    sign = {refs[0]: 1, refs[1]: -1}.get(_text(tags, gps, ref_tag) or "")
    if sign is None or any(den == 0 for _, den in value):
        return None
    degrees = sum(num / den / scale for (num, den), scale in zip(value, (1, 60, 3600)))
    return sign * degrees if degrees <= limit else None


def _altitude(tags: _Tags, gps: dict[int, TiffTag]) -> float | None:
    """Metres; negative when the reference is 1, below sea level. Without a reference it is above (EXIF's default
    0); another or an unreadable reference, or a zero denominator, is None. Without the altitude its reference is
    not read."""
    value = tags.values(gps, _ALT)
    if not value:
        return None
    ref = tags.values(gps, _ALT_REF, (0,))
    sign = _ALT_SIGNS.get(ref[0]) if ref is not None else None
    num, den = value[0]
    if sign is None or den == 0:
        return None
    return sign * num / den


TABLE = "image_metadata"
TABLE_COLUMNS = (("file", "TEXT"), ("width", "INTEGER"), ("height", "INTEGER"), ("components", "INTEGER"),
                 ("bits", "INTEGER"), ("process", "TEXT"), ("has_exif", "INTEGER"), ("datetime_original", "TEXT"),
                 ("datetime", "TEXT"), ("make", "TEXT"), ("model", "TEXT"), ("orientation", "INTEGER"),
                 ("gps_lat", "REAL"), ("gps_lon", "REAL"), ("gps_alt_m", "REAL"), ("exif_note", "TEXT"))


def open_jpeg(inp: Input, settings: ReaderSettings) -> JpegMeta:
    """The metadata of `inp` from its first max_image_header_bytes only: a large photo, in a ZIP archive too, is
    never read whole."""
    with inp.open() as stream:
        head = stream.read(settings.max_image_header_bytes)
    return read_jpeg_meta(ByteSource(inp.name, head), settings, inp.name)


def image_row(meta: JpegMeta, file: str) -> tuple:
    """The values of the one row of image_metadata, in the order of TABLE_COLUMNS; has_exif is 0 or 1."""
    return (file, meta.width, meta.height, meta.components, meta.bits, meta.process, int(meta.has_exif),
            meta.datetime_original, meta.datetime, meta.make, meta.model, meta.orientation, meta.gps_lat,
            meta.gps_lon, meta.gps_alt_m, meta.exif_note)


def header_text() -> str:
    return f"{TABLE} header: {'; '.join(name for name, _ in TABLE_COLUMNS)}"


def row_text(meta: JpegMeta, file: str) -> str:
    """The text of the one row, the same for a piece and for a resolved locator."""
    size = (f"{meta.width} x {meta.height} pixels" if meta.height is not None
            else f"{meta.width} pixels wide, height defined after the first scan (DNL)")
    frame = (f"{file}: {size}, {meta.components} component{'s' if meta.components != 1 else ''}, {meta.bits} bits, "
             f"{meta.process}")
    if not meta.has_exif:
        return f"{frame}; {meta.exif_note or 'no EXIF.'}"
    parts = _exif_parts(meta)
    exif = f"EXIF: {', '.join(parts)}." if parts else "EXIF without date, camera, orientation or GPS."
    return f"{frame}; {exif}" + (f" {meta.exif_note}" if meta.exif_note is not None else "")


def _exif_parts(meta: JpegMeta) -> list[str]:
    camera = " ".join(text for text in (meta.make, meta.model) if text is not None)
    named = (("taken", meta.datetime_original), ("date", meta.datetime), ("camera", camera or None),
             ("orientation", meta.orientation), ("GPS latitude", meta.gps_lat), ("longitude", meta.gps_lon))
    parts = [f"{label} {_num(value)}" for label, value in named if value is not None]
    if meta.gps_alt_m is not None:
        parts.append(f"{'altitude' if meta.gps_lat is not None else 'GPS altitude'} {_num(meta.gps_alt_m)} m")
    return parts


def _num(value: int | float | str) -> str:
    return number_text(value) if isinstance(value, float) else str(value)


def _pieces(locator: Locator, text: str, limit: int) -> Iterator[Piece]:
    for start in range(0, len(text), limit):
        yield Piece(locator, text[start:start + limit], (), start > 0)


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    """The header and the one row of image_metadata."""
    meta = open_jpeg(inp, settings)
    yield from _pieces(TableHeader(TABLE), header_text(), settings.max_chunk_chars)
    yield from _pieces(TableRow(TABLE, 1), row_text(meta, inp.name), settings.max_chunk_chars)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    """The text of the header or of row 1 of image_metadata, else None. The file is read first, so a damaged JPEG is
    damaged whatever the locator."""
    meta = open_jpeg(inp, settings)
    if locator == TableHeader(TABLE):
        text = header_text()
    elif locator == TableRow(TABLE, 1):
        text = row_text(meta, inp.name)
    else:
        return None
    return text[:settings.max_chunk_chars]


JPEG = ReaderSpec("jpeg", 1, _read, _resolve)
