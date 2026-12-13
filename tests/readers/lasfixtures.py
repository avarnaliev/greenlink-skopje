"""Builds small LAS 1.0-1.4 files with struct for the LAS tests (round 012, 23.11.2026): the header of each
version, VLRs and EVLRs, points of formats 0-10 with extra bytes, wrong counts and the LAZ flags. No binary file
is kept in the repo."""

import struct
from dataclasses import dataclass

HEADER_SIZES = {0: 227, 1: 227, 2: 227, 3: 235, 4: 375}
# The shortest record of each point format.
RECORD_LENGTHS = {0: 20, 1: 28, 2: 26, 3: 34, 4: 57, 5: 63, 6: 30, 7: 36, 8: 38, 9: 59, 10: 67}
# The bytes after the fields the reader reads are filled with this, so a reader that reads them shows it.
FILL = 0xAB


@dataclass(frozen=True)
class Point:
    """The raw values of one point record: X, Y and Z before scale and offset."""
    x: int
    y: int
    z: int
    intensity: int = 0
    return_number: int = 1
    number_of_returns: int = 1
    classification: int = 1


def point_record(point: Point, point_format: int, length: int) -> bytes:
    """One record of `length` bytes. Formats 0-5 set the scan direction and edge bits and the three flags above
    the 5-bit class; formats 6-10 set every flag of byte 15. The rest, extra bytes included, is FILL."""
    head = struct.pack("<iiiH", point.x, point.y, point.z, point.intensity)
    if point_format <= 5:
        head += bytes([point.return_number | point.number_of_returns << 3 | 0xC0, point.classification | 0xE0])
    else:
        head += bytes([point.return_number | point.number_of_returns << 4, 0xFF, point.classification])
    return head + bytes([FILL]) * (length - len(head))


def vlr(user_id: str, record_id: int, data: bytes, description: str = "") -> bytes:
    return struct.pack("<H16sHH32s", 0, user_id.encode("latin-1"), record_id, len(data),
                       description.encode("latin-1")) + data


def evlr(user_id: str, record_id: int, data: bytes, description: str = "") -> bytes:
    return struct.pack("<H16sHQ32s", 0, user_id.encode("latin-1"), record_id, len(data),
                       description.encode("latin-1")) + data


def geokey_vlrs(*keys: tuple[int, int, int, int], doubles: tuple[float, ...] = (), ascii: str = "") -> list[bytes]:
    """GeoKeyDirectory, GeoDoubleParams and GeoAsciiParams records of LASF_Projection."""
    directory = [1, 1, 0, len(keys)] + [number for key in keys for number in key]
    records = [vlr("LASF_Projection", 34735, struct.pack(f"<{len(directory)}H", *directory))]
    if doubles:
        records.append(vlr("LASF_Projection", 34736, struct.pack(f"<{len(doubles)}d", *doubles)))
    if ascii:
        records.append(vlr("LASF_Projection", 34737, ascii.encode("latin-1") + b"\x00"))
    return records


def projected_vlrs(epsg: int, unit: int = 9001) -> list[bytes]:
    return geokey_vlrs((1024, 0, 1, 1), (3072, 0, 1, epsg), (3076, 0, 1, unit))


def wkt_record(wkt: str, extended: bool = False) -> bytes:
    return (evlr if extended else vlr)("LASF_Projection", 2112, wkt.encode("latin-1") + b"\x00")


def las(points: list[Point] = (), *, version: tuple[int, int] = (1, 2), point_format: int = 0,
        record_length: int | None = None, scale: tuple[float, float, float] = (0.01, 0.01, 0.01),
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0), vlrs: list[bytes] = (), evlrs: list[bytes] = (),
        header_count: int | None = None, legacy_count: int | None = None, returns: tuple[int, ...] | None = None,
        global_encoding: int = 0, header_size: int | None = None, format_byte: int | None = None,
        offset_to_points: int | None = None, tail: bytes = b"", bounds: tuple[float, ...] | None = None,
        waveform_start: int = 0, evlr_start: int | None = None, vlr_count: int | None = None,
        evlr_count: int | None = None, system_id: str = "SYNTHETIC", software: str = "lasfixtures",
        creation: tuple[int, int] = (327, 2026)) -> bytes:
    """A LAS file: header, VLRs, point records, then `tail` and the EVLRs (1.4). Counts, returns and bounds come
    from the points unless given; `format_byte` writes another point format byte, e.g. with the LAZ bits."""
    minor = version[1]
    size = header_size or HEADER_SIZES.get(minor, 375)
    length = record_length or RECORD_LENGTHS[point_format]
    body = b"".join(vlrs)
    start = offset_to_points if offset_to_points is not None else size + len(body)
    records = b"".join(point_record(point, point_format, length) for point in points)
    count = len(points) if header_count is None else header_count
    slots = 15 if minor >= 4 else 5
    by_return = returns or tuple(sum(1 for point in points if point.return_number == number)
                                 for number in range(1, slots + 1))
    if bounds is None:
        scaled = [[(point.x, point.y, point.z)[axis] * scale[axis] + offset[axis] for point in points]
                  for axis in range(3)]
        bounds = tuple(min(values, default=0.0) for values in scaled) + tuple(max(values, default=0.0)
                                                                              for values in scaled)
    min_x, min_y, min_z, max_x, max_y, max_z = bounds
    legacy = count if legacy_count is None else legacy_count
    legacy_returns = (0,) * 5 if legacy == 0 else (by_return + (0,) * 5)[:5]
    head = struct.pack("<4sHH16sBB32s32sHHHIIBHI5I3d3d6d", b"LASF", 0, global_encoding, bytes(16), version[0],
                       minor, system_id.encode("latin-1"), software.encode("latin-1"), creation[0], creation[1],
                       size, start, len(vlrs) if vlr_count is None else vlr_count,
                       point_format if format_byte is None else format_byte, length, legacy, *legacy_returns,
                       *scale, *offset, max_x, min_x, max_y, min_y, max_z, min_z)
    first_evlr = start + len(records) + len(tail) if evlr_start is None else evlr_start
    if minor >= 3:
        head += struct.pack("<Q", waveform_start)
    if minor >= 4:
        head += struct.pack("<QIQ15Q", first_evlr if evlrs or evlr_start is not None else 0,
                            len(evlrs) if evlr_count is None else evlr_count, count,
                            *(by_return + (0,) * 15)[:15])
    head = head.ljust(size, b"\x00")[:size] if header_size is not None else head
    gap = bytes(max(0, start - len(head) - len(body)))
    return head + body + gap + records + tail + b"".join(evlrs)
