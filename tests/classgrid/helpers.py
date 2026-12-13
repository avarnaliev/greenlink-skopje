"""Pure-stdlib synthetic GeoTIFF, GeoJSON, and companion-doc builders for `tests/classgrid/`."""

import hashlib
import json
import struct
import zlib
from collections.abc import Sequence
from pathlib import Path

from genai_skopje.dataset import Question, Source


def write_geotiff(
    path: Path,
    pixels: Sequence[Sequence[int]],
    *,
    origin_x: float,
    origin_y: float,
    scale_x: float,
    scale_y: float,
    epsg: int | None = 32631,
    geographic: bool = False,
    unit_code: int | None = 9001,
    bits: int = 8,
    sample_format: int = 1,
    samples_per_pixel: int = 1,
    nodata: str | None = "0",
    gdal_metadata: str | None = None,
    tiled: bool = False,
    tile_size: int = 16,
    rotated_matrix: tuple[float, ...] | None = None,
    compress: bool = True,
) -> Path:
    """Writes a minimal valid Classic little-endian GeoTIFF (strip or tile, uint8/uint16/float32)."""
    height = len(pixels)
    width = len(pixels[0]) if height else 0
    fmt_map = {(1, 8): "B", (1, 16): "H", (2, 16): "h", (3, 32): "f"}
    pfmt = fmt_map[(sample_format, bits)]

    if tiled:
        tw, th = tile_size, tile_size
        tiles_x = (width + tw - 1) // tw
        tiles_y = (height + th - 1) // th
        chunks: list[bytes] = []
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                buf = bytearray()
                for ly in range(th):
                    r = ty * th + ly
                    for lx in range(tw):
                        c = tx * tw + lx
                        val = pixels[r][c] if (r < height and c < width) else 0
                        for _ in range(samples_per_pixel):
                            buf += struct.pack(f"<{pfmt}", val)
                raw = bytes(buf)
                chunks.append(zlib.compress(raw) if compress else raw)
    else:
        buf = bytearray()
        for row in pixels:
            for val in row:
                for _ in range(samples_per_pixel):
                    buf += struct.pack(f"<{pfmt}", val)
        raw = bytes(buf)
        chunks = [zlib.compress(raw) if compress else raw]

    # GeoKeyDirectory (tag 34735): header [1, 1, 0, count] + entries [key, loc, count, val]
    geokeys: list[tuple[int, int, int, int]] = []
    if epsg is not None:
        model_type = 2 if geographic else 1
        geokeys.append((1024, 0, 1, model_type))
        geokeys.append((1025, 0, 1, 1))  # PixelIsArea
        geokeys.append((2048 if geographic else 3072, 0, 1, epsg))
        if not geographic and unit_code is not None:
            geokeys.append((3076, 0, 1, unit_code))

    # Build IFD entries: (tag, type_code, count, raw_bytes)
    entries: list[tuple[int, int, int, bytes]] = []

    def add_short(tag: int, vals: Sequence[int]) -> None:
        entries.append((tag, 3, len(vals), struct.pack(f"<{len(vals)}H", *vals)))

    def add_long(tag: int, vals: Sequence[int]) -> None:
        entries.append((tag, 4, len(vals), struct.pack(f"<{len(vals)}I", *vals)))

    def add_double(tag: int, vals: Sequence[float]) -> None:
        entries.append((tag, 12, len(vals), struct.pack(f"<{len(vals)}d", *vals)))

    def add_ascii(tag: int, text: str) -> None:
        b = text.encode("utf-8") + b"\x00"
        entries.append((tag, 2, len(b), b))

    add_long(256, [width])
    add_long(257, [height])
    add_short(258, [bits] * samples_per_pixel)
    add_short(259, [8 if compress else 1])
    add_short(262, [1])
    add_short(277, [samples_per_pixel])
    add_short(284, [1])
    add_short(339, [sample_format] * samples_per_pixel)

    if rotated_matrix is not None:
        add_double(34264, list(rotated_matrix))
    else:
        add_double(33550, [scale_x, scale_y, 0.0])
        add_double(33922, [0.0, 0.0, 0.0, origin_x, origin_y, 0.0])

    if geokeys:
        flat = [1, 1, 0, len(geokeys)]
        for k, loc, cnt, val in geokeys:
            flat.extend([k, loc, cnt, val])
        add_short(34735, flat)

    if gdal_metadata is not None:
        add_ascii(42112, gdal_metadata)
    if nodata is not None:
        add_ascii(42113, nodata)

    # Reserve placeholder offsets for strip/tile tags
    data_offset_start = 8
    chunk_offsets: list[int] = []
    cur = data_offset_start
    for ch in chunks:
        chunk_offsets.append(cur)
        cur += len(ch)
    if cur % 2:
        cur += 1

    if tiled:
        add_long(322, [tile_size])
        add_long(323, [tile_size])
        add_long(324, chunk_offsets)
        add_long(325, [len(c) for c in chunks])
    else:
        add_long(273, chunk_offsets)
        add_long(278, [height])
        add_long(279, [len(c) for c in chunks])

    entries.sort(key=lambda e: e[0])

    # Place external tag values right after chunks, then IFD at the end.
    ext_blob = bytearray()
    ext_base = cur
    ifd_records = bytearray()
    for tag, tcode, cnt, raw_val in entries:
        if len(raw_val) <= 4:
            padded = raw_val + b"\x00" * (4 - len(raw_val))
            ifd_records += struct.pack("<HHI", tag, tcode, cnt) + padded
        else:
            off = ext_base + len(ext_blob)
            ext_blob += raw_val
            if len(ext_blob) % 2:
                ext_blob += b"\x00"
            ifd_records += struct.pack("<HHII", tag, tcode, cnt, off)

    ifd_offset = ext_base + len(ext_blob)
    out = bytearray()
    out += b"II" + struct.pack("<HI", 42, ifd_offset)
    for ch in chunks:
        out += ch
    if len(out) < ext_base:
        out += b"\x00" * (ext_base - len(out))
    out += ext_blob
    out += struct.pack("<H", len(entries)) + ifd_records + struct.pack("<I", 0)
    path.write_bytes(bytes(out))
    return path


def gdal_xml(items: dict[str, str]) -> str:
    lines = ["<GDALMetadata>"]
    for k, v in items.items():
        lines.append(f'  <Item name="{k}">{v}</Item>')
    lines.append("</GDALMetadata>")
    return "\n".join(lines)


def make_source(root: Path, rel_path: str, sid: str) -> Source:
    full = root / rel_path
    data = full.read_bytes()
    return Source(
        source_id=sid,
        file=rel_path,
        source_set="synthetic",
        original_file=Path(rel_path).name,
        publisher="Synthetic Publisher",
        licence="CC BY 4.0",
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def make_question(qid: str, text: str, context: str, sids: Sequence[str]) -> Question:
    return Question(qid, "CASE_SYN", "Synthetic", text, context, tuple(sids))


def write_json(path: Path, obj: object) -> Path:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path
