"""Builds small TIFF and BigTIFF files with struct for the raster, EXIF and LAS tests (round 012, 23.11.2026), and
a TIFF LZW encoder that is independent of the reader's decoder. No binary file is kept in the repo."""

import math
import struct
import zlib
from dataclasses import dataclass

BYTE, ASCII, SHORT, LONG, RATIONAL, SBYTE, UNDEFINED, SSHORT, SLONG, SRATIONAL, FLOAT, DOUBLE, IFD = range(1, 14)
LONG8, SLONG8, IFD8 = 16, 17, 18
FORMATS = {BYTE: "B", SHORT: "H", LONG: "I", RATIONAL: "I", SBYTE: "b", SSHORT: "h", SLONG: "i", SRATIONAL: "i",
           FLOAT: "f", DOUBLE: "d", IFD: "I", LONG8: "Q", SLONG8: "q", IFD8: "Q"}


@dataclass(frozen=True)
class Entry:
    """One IFD entry. `values` are numbers, (num, den) pairs for rationals, a str for ASCII or bytes, which are
    written as they are. `count` overrides the count written; `at` writes that offset instead of the value."""
    tag: int
    type: int
    values: tuple | str | bytes
    count: int | None = None
    at: int | None = None


def pack(entry: Entry, order: str) -> tuple[int, bytes]:
    """The count and the bytes of an entry's value."""
    if isinstance(entry.values, bytes):
        return len(entry.values), entry.values
    if isinstance(entry.values, str):
        raw = entry.values.encode("latin-1") + b"\x00"
        return len(raw), raw
    if entry.type in (RATIONAL, SRATIONAL):
        flat = [number for pair in entry.values for number in pair]
        return len(entry.values), struct.pack(f"{order}{len(flat)}{FORMATS[entry.type]}", *flat)
    return len(entry.values), struct.pack(f"{order}{len(entry.values)}{FORMATS[entry.type]}", *entry.values)


class TiffBuilder:
    """Lays out a header, then blobs and IFDs in the order they are added; the IFDs are chained in that order."""

    def __init__(self, order: str = "<", big: bool = False) -> None:
        self.order, self.big = order, big
        self._body = bytearray(16 if big else 8)
        self._ifds: list[int] = []
        self._next_fields: list[int] = []

    def blob(self, data: bytes) -> int:
        """Appends raw data (strips, tiles, values) and returns its offset."""
        self._align()
        offset = len(self._body)
        self._body += data
        return offset

    def ifd(self, entries: list[Entry]) -> int:
        """Appends an IFD with its values that do not fit inline, and returns its offset."""
        self._align()
        offset = len(self._body)
        count_format, entry_format, offset_format, inline = (
            ("Q", "HHQ", "Q", 8) if self.big else ("H", "HHI", "I", 4))
        size = struct.calcsize(f"{self.order}{count_format}") + len(entries) * (
            struct.calcsize(f"{self.order}{entry_format}") + inline) + struct.calcsize(f"{self.order}{offset_format}")
        table = bytearray(struct.pack(f"{self.order}{count_format}", len(entries)))
        values = bytearray()
        for entry in sorted(entries, key=lambda item: item.tag):
            count, raw = pack(entry, self.order)
            count = entry.count if entry.count is not None else count
            table += struct.pack(f"{self.order}{entry_format}", entry.tag, entry.type, count)
            if entry.at is not None:
                table += struct.pack(f"{self.order}{offset_format}", entry.at)
            elif len(raw) <= inline:
                table += raw.ljust(inline, b"\x00")
            else:
                values += b"\x00" * (len(values) % 2)
                table += struct.pack(f"{self.order}{offset_format}", offset + size + len(values))
                values += raw
        self._next_fields.append(offset + len(table))
        table += b"\x00" * struct.calcsize(f"{self.order}{offset_format}")
        self._body += table + values
        self._ifds.append(offset)
        return offset

    def build(self, first_ifd: int | None = None, last_next: int | None = None) -> bytes:
        """The file; `last_next` writes that offset into the last IFD's next-IFD field, e.g. to make a loop."""
        body = bytearray(self._body)
        first = first_ifd if first_ifd is not None else (self._ifds[0] if self._ifds else 0)
        if self.big:
            body[:16] = (b"II" if self.order == "<" else b"MM") + struct.pack(f"{self.order}HHHQ", 43, 8, 0, first)
        else:
            body[:8] = (b"II" if self.order == "<" else b"MM") + struct.pack(f"{self.order}HI", 42, first)
        offset_format = "Q" if self.big else "I"
        width = struct.calcsize(offset_format)
        for field, following in zip(self._next_fields, self._ifds[1:]):
            body[field:field + width] = struct.pack(f"{self.order}{offset_format}", following)
        if last_next is not None:
            field = self._next_fields[-1]
            body[field:field + width] = struct.pack(f"{self.order}{offset_format}", last_next)
        return bytes(body)

    def _align(self) -> None:
        self._body += b"\x00" * (len(self._body) % 2)


def tiff(entries: list[Entry], order: str = "<", big: bool = False) -> bytes:
    """A file with one IFD."""
    builder = TiffBuilder(order, big)
    builder.ifd(entries)
    return builder.build()


def pack_codes(codes: list[int], width: int = 9) -> bytes:
    """Codes of one width packed most significant bit first, the last byte padded with zero bits."""
    return _pack_bits([(code, width) for code in codes])


def _pack_bits(codes: list[tuple[int, int]]) -> bytes:
    bits = "".join(format(code, f"0{width}b") for code, width in codes)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[index:index + 8], 2) for index in range(0, len(bits), 8))


def lzw_encode(data: bytes) -> bytes:
    """TIFF LZW written from the specification and libtiff's encoder, for tests that need long inputs: MSB-first
    codes, Clear 256, EOI 257, the width grows once the encoder's next free code passes the largest code of the
    width (the decoder, one entry behind, sees 511, 1023, 2047), and Clear when the next free code is 4094."""
    codes: list[tuple[int, int]] = []
    state = {"width": 9, "next": 258}
    table = {bytes([value]): value for value in range(256)}

    def emit(code: int) -> None:
        codes.append((code, state["width"]))

    def added() -> None:
        state["next"] += 1
        if state["next"] == 4094:
            emit(256)
            table.clear()
            table.update({bytes([value]): value for value in range(256)})
            state.update(width=9, next=258)
        elif state["next"] >= 1 << state["width"]:
            state["width"] += 1

    emit(256)
    current = b""
    for value in data:
        candidate = current + bytes([value])
        if candidate in table:
            current = candidate
            continue
        emit(table[current])
        table[candidate] = state["next"]
        added()
        current = bytes([value])
    if current:
        emit(table[current])
        added()
    emit(257)
    return _pack_bits(codes)


# The GeoTIFF builder (round 012, 23.11.2026): bands of rows of values, laid out in strips or tiles, chunky or
# planar, then differenced and compressed as a writer would.
SAMPLE_CODES = {("uint", 8): "B", ("int", 8): "b", ("uint", 16): "H", ("int", 16): "h", ("uint", 32): "I",
                ("int", 32): "i", ("float", 32): "f", ("float", 64): "d"}
SAMPLE_FORMATS = {"uint": 1, "int": 2, "float": 3}
_UNSIGNED_CODES = {8: "B", 16: "H", 32: "I"}


def packbits_encode(data: bytes) -> bytes:
    """PackBits with literal runs only: valid for any reader, and independent of the decoder."""
    return b"".join(bytes([len(data[at:at + 128]) - 1]) + data[at:at + 128] for at in range(0, len(data), 128))


def _differenced(row: list, kind: str, bits: int, samples: int, predictor: int, order: str) -> bytes:
    code = SAMPLE_CODES[(kind, bits)]
    if predictor == 2:
        mask = (1 << bits) - 1
        unsigned = list(struct.unpack(f"{order}{len(row)}{_UNSIGNED_CODES[bits]}",
                                      struct.pack(f"{order}{len(row)}{code}", *row)))
        diffs = [unsigned[at] if at < samples else (unsigned[at] - unsigned[at - samples]) & mask
                 for at in range(len(unsigned))]
        return struct.pack(f"{order}{len(row)}{_UNSIGNED_CODES[bits]}", *diffs)
    if predictor == 3:
        size, count = bits // 8, len(row)
        big = struct.pack(f">{count}{code}", *row)
        planes = bytes(big[value * size + plane] for plane in range(size) for value in range(count))
        return bytes(planes[at] if at < samples else (planes[at] - planes[at - samples]) & 0xFF
                     for at in range(len(planes)))
    return struct.pack(f"{order}{len(row)}{code}", *row)


def _compressed(data: bytes, compression: int) -> bytes:
    if compression in (8, 32946):
        return zlib.compress(data)
    if compression == 5:
        return lzw_encode(data)
    if compression == 32773:
        return packbits_encode(data)
    return data


def geotiff_ifd(builder: TiffBuilder, bands: list[list[list]], *, kind: str = "uint", bits: int = 8,
                tile: tuple[int, int] | None = None, rows_per_strip: int | None = None, planar: int = 1,
                compression: int = 1, predictor: int = 1, pad: float = 0, extra: tuple[Entry, ...] = (),
                replace: dict[int, Entry | None] | None = None) -> int:
    """Adds the chunks and the IFD of one image to `builder`. `bands[b][row][col]` are the values; a tile's
    padding is `pad`; `extra` adds tags (GeoKeys, NoData) and `replace` puts another entry, or none, for a tag."""
    order, count = builder.order, len(bands)
    height, width = len(bands[0]), len(bands[0][0])
    chunk_width, chunk_height = tile if tile else (width, rows_per_strip or height)
    across, down = math.ceil(width / chunk_width), math.ceil(height / chunk_height)
    planes = [[band] for band in bands] if planar == 2 else [bands]
    samples = 1 if planar == 2 else count
    offsets, counts = [], []
    for plane in planes:
        for index in range(across * down):
            top, left = divmod(index, across)
            top, left = top * chunk_height, left * chunk_width
            rows = chunk_height if tile else min(chunk_height, height - top)
            raw = b""
            for row in range(top, top + rows):
                values = [band[row][col] if row < height and col < width else pad
                          for col in range(left, left + chunk_width) for band in plane]
                raw += _differenced(values, kind, bits, samples, predictor, order)
            data = _compressed(raw, compression)
            offsets.append(builder.blob(data))
            counts.append(len(data))
    offset_type = LONG8 if builder.big else LONG
    entries = {
        256: Entry(256, LONG, (width,)), 257: Entry(257, LONG, (height,)),
        258: Entry(258, SHORT, (bits,) * count), 259: Entry(259, SHORT, (compression,)),
        262: Entry(262, SHORT, (1,)), 277: Entry(277, SHORT, (count,)), 284: Entry(284, SHORT, (planar,)),
        339: Entry(339, SHORT, (SAMPLE_FORMATS[kind],) * count),
    }
    if predictor != 1:
        entries[317] = Entry(317, SHORT, (predictor,))
    if tile:
        entries |= {322: Entry(322, LONG, (chunk_width,)), 323: Entry(323, LONG, (chunk_height,)),
                    324: Entry(324, offset_type, tuple(offsets)), 325: Entry(325, LONG, tuple(counts))}
    else:
        entries |= {273: Entry(273, offset_type, tuple(offsets)), 278: Entry(278, LONG, (chunk_height,)),
                    279: Entry(279, LONG, tuple(counts))}
    entries |= {entry.tag: entry for entry in extra}
    for tag, entry in (replace or {}).items():
        if entry is None:
            entries.pop(tag, None)
        else:
            entries[tag] = entry
    return builder.ifd(list(entries.values()))


def geotiff(bands: list[list[list]], *, order: str = "<", big: bool = False, **options) -> bytes:
    """A GeoTIFF file with one image; see geotiff_ifd for the options."""
    builder = TiffBuilder(order, big)
    geotiff_ifd(builder, bands, **options)
    return builder.build()


def geokeys(*keys: tuple[int, int, int, int | float | str], doubles: tuple[float, ...] = (),
            ascii: str = "") -> tuple[Entry, ...]:
    """GeoKeyDirectory, GeoDoubleParams and GeoAsciiParams for keys given as (key, location, count, value)."""
    directory = [1, 1, 0, len(keys)]
    for key in keys:
        directory += list(key)
    entries = [Entry(34735, SHORT, tuple(directory))]
    if doubles:
        entries.append(Entry(34736, DOUBLE, doubles))
    if ascii:
        entries.append(Entry(34737, ASCII, ascii))
    return tuple(entries)


def projected(epsg: int, unit: int | None = 9001, *extra: tuple[int, int, int, int]) -> tuple[Entry, ...]:
    """GeoKeys of a projected CRS by EPSG code, with ProjLinearUnits unless `unit` is None."""
    keys = [(1024, 0, 1, 1), (1025, 0, 1, 1), (3072, 0, 1, epsg)]
    if unit is not None:
        keys.append((3076, 0, 1, unit))
    return geokeys(*keys, *extra)


def scale_tiepoint(scale_x: float, scale_y: float, x: float, y: float, i: float = 0, j: float = 0) -> tuple[Entry, ...]:
    """ModelPixelScale and one ModelTiepoint: pixel (i, j) is at (x, y)."""
    return (Entry(33550, DOUBLE, (scale_x, scale_y, 0.0)), Entry(33922, DOUBLE, (i, j, 0.0, x, y, 0.0)))


def nodata(text: str) -> Entry:
    return Entry(42113, ASCII, text)
