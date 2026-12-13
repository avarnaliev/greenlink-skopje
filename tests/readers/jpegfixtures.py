"""Builds small JPEG files with struct for the image metadata tests (round 012, 23.11.2026): markers, segments, frame
headers of each kind, scans and EXIF built with TiffBuilder. Only the structure is written; no image is encoded, and
no binary file is kept in the repo."""

import struct

from readers.tifffixtures import ASCII, BYTE, LONG, RATIONAL, SHORT, Entry, TiffBuilder

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"
BASELINE, PROGRESSIVE = 0xC0, 0xC2
EXIF_MAGIC = b"Exif\x00\x00"
XMP_MAGIC = b"http://ns.adobe.com/xap/1.0/\x00"
MAKE, MODEL, ORIENTATION, DATETIME, EXIF_IFD, GPS_IFD = 0x010F, 0x0110, 0x0112, 0x0132, 0x8769, 0x8825
DATETIME_ORIGINAL = 0x9003
LAT_REF, LAT, LON_REF, LON, ALT_REF, ALT = 1, 2, 3, 4, 5, 6


def segment(code: int, payload: bytes, length: int | None = None) -> bytes:
    """A marker with a length; `length` overrides the length written."""
    return b"\xff" + bytes([code]) + struct.pack(">H", len(payload) + 2 if length is None else length) + payload


def sof(width: int = 640, height: int = 480, components: int = 3, bits: int = 8, code: int = BASELINE) -> bytes:
    """A frame header with one (id, sampling, table) triple per component."""
    triples = b"".join(bytes([index + 1, 0x11, 0]) for index in range(components))
    return segment(code, struct.pack(">BHHB", bits, height, width, components) + triples)


def jfif() -> bytes:
    return segment(0xE0, b"JFIF\x00\x01\x02\x00\x00\x01\x00\x01\x00\x00")


def dqt() -> bytes:
    return segment(0xDB, b"\x00" + bytes(range(64)))


def sos(components: int = 3) -> bytes:
    """A scan header and a little entropy-coded data, with a stuffed FF 00 and a restart marker, then EOI."""
    header = bytes([components]) + b"".join(bytes([index + 1, 0]) for index in range(components)) + b"\x00\x3f\x00"
    return segment(0xDA, header) + b"\x12\xff\x00\x34\xff\xd0\x56" + EOI


def jpeg(*segments: bytes, frame: bytes | None = None, scan: bytes | None = None) -> bytes:
    """SOI, the segments, the frame header and the scan."""
    return SOI + b"".join(segments) + (sof() if frame is None else frame) + (sos() if scan is None else scan)


def app1_exif(tiff: bytes) -> bytes:
    return segment(0xE1, EXIF_MAGIC + tiff)


def app1_xmp(text: str) -> bytes:
    return segment(0xE1, XMP_MAGIC + text.encode("utf-8"))


def dms(degrees: int, minutes: int, seconds: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    return ((degrees, 1), (minutes, 1), seconds)


def swap(entries: list[Entry], replace: dict[int, Entry] | None) -> list[Entry]:
    """The entries with the one of each tag in `replace` put in its place."""
    return [(replace or {}).get(entry.tag, entry) for entry in entries]


def exif(ifd0: list[Entry] = (), exif_ifd: list[Entry] | None = None, gps: list[Entry] | None = None,
         order: str = "<", replace: dict[int, Entry] | None = None) -> bytes:
    """A TIFF structure as EXIF writes it: IFD0 with pointers to the Exif IFD and the GPS IFD when they are given;
    `replace` puts another entry in the place of a pointer."""
    builder = TiffBuilder(order)
    pointers = []
    if exif_ifd is not None:
        pointers.append(Entry(EXIF_IFD, LONG, (builder.ifd(exif_ifd),)))
    if gps is not None:
        pointers.append(Entry(GPS_IFD, LONG, (builder.ifd(gps),)))
    first = builder.ifd([*ifd0, *swap(pointers, replace)])
    return builder.build(first_ifd=first, last_next=0)


def camera(order: str = "<", replace: dict[int, Entry] | None = None) -> bytes:
    """EXIF with Make, Model, Orientation, DateTime, DateTimeOriginal and a GPS position 41 deg 59' 46.8" N,
    21 deg 25' 51.6" E at 240.5 m; `replace` puts another entry in the place of a tag, a pointer too."""
    return exif(
        swap([Entry(MAKE, ASCII, "Camera Maker "), Entry(MODEL, ASCII, "Model 7"), Entry(ORIENTATION, SHORT, (6,)),
              Entry(DATETIME, ASCII, "2026:05:02 09:15:00")], replace),
        swap([Entry(DATETIME_ORIGINAL, ASCII, "2026:05:01 18:30:12")], replace),
        swap([Entry(LAT_REF, ASCII, "N"), Entry(LAT, RATIONAL, dms(41, 59, (468, 10))), Entry(LON_REF, ASCII, "E"),
              Entry(LON, RATIONAL, dms(21, 25, (516, 10))), Entry(ALT_REF, BYTE, (0,)),
              Entry(ALT, RATIONAL, ((481, 2),))], replace),
        order, replace)
