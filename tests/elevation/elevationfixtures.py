"""Synthetic fixture builders for elevation provider tests (zero Test data or schema mirrors)."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Sequence

from genai_skopje.dataset import Source


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_source(root: Path, rel: str, sid: str) -> Source:
    path = root / rel
    return Source(sid, rel, "synth", path.name, "SynthOrg", "CC0", path.stat().st_size, sha256_file(path))


def write_las_file(
    path: Path,
    *,
    points_count: int = 1200,
    returns: tuple[int, ...] = (900, 250, 50),
    bounds: tuple[float, float, float, float, float, float] = (500000.0, 4600000.0, 12.5, 500200.0, 4600100.0, 48.25),
    scale: tuple[float, float, float] = (0.01, 0.01, 0.01),
    creation_year: int = 2024,
    creation_day: int = 215,
    compressed: bool = True,
    wkt: str = "",
) -> Path:
    """Write a minimal valid LAS 1.4 header + optional WKT VLR (2112) and optional LASzip VLR (22204)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vlrs: list[tuple[str, int, str, bytes]] = []
    if wkt:
        vlrs.append(("LASF_Projection", 2112, "Synthetic WKT", wkt.encode("ascii") + b"\x00"))
    if compressed:
        vlrs.append(("laszip encoded", 22204, "synthetic laz", b""))

    vlr_blob = bytearray()
    for uid, rid, desc, payload in vlrs:
        vlr_blob += struct.pack(
            "<H16sHH32s",
            0,
            uid.encode("ascii").ljust(16, b"\x00")[:16],
            rid,
            len(payload),
            desc.encode("ascii").ljust(32, b"\x00")[:32],
        )
        vlr_blob += payload

    header_size = 375
    offset_to_points = header_size + len(vlr_blob)
    global_enc = 16 if wkt else 0  # bit 4 = WKT CRS
    point_format = (6 | 0x80) if compressed else 6
    min_x, min_y, min_z, max_x, max_y, max_z = bounds
    legacy_returns = (0, 0, 0, 0, 0)
    ext_returns = tuple(list(returns[:15]) + [0] * max(0, 15 - len(returns)))

    base = struct.pack(
        "<4sHH16sBB32s32sHHHIIBHI5I3d3d6d",
        b"LASF", 1, global_enc, b"\x00" * 16, 1, 4,
        b"SYNTH_SYS".ljust(32, b"\x00"),
        b"SynthTool".ljust(32, b"\x00"),
        creation_day, creation_year, header_size, offset_to_points, len(vlrs),
        point_format, 30, 0, *legacy_returns,
        scale[0], scale[1], scale[2], 0.0, 0.0, 0.0,
        max_x, min_x, max_y, min_y, max_z, min_z,
    )
    waveform = struct.pack("<Q", 0)
    extended = struct.pack("<QIQ15Q", 0, 0, points_count, *ext_returns)
    path.write_bytes(base + waveform + extended + bytes(vlr_blob))
    return path


def write_geotiff(
    path: Path,
    values: Sequence[Sequence[float]],
    *,
    origin_x: float = 500000.0,
    origin_y: float = 4600100.0,
    pixel_x: float = 2.0,
    pixel_y: float = 2.0,
    epsg: int | None = 32634,
    linear_unit_code: int | None = 9001,
    include_crs: bool = True,
    nodata: float | None = -9999.0,
    bits: int = 32,
    sample_format: int = 3,
    bands: int = 1,
    compress_deflate: bool = False,
    tiled: bool = False,
    tile_size: int = 4,
) -> Path:
    """Write a minimal valid GeoTIFF (stripped or tiled, uncompressed or Deflate) readable by readers/geotiff.py."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height = len(values)
    width = len(values[0])
    fmt_code = {
        (3, 32): "<f",
        (3, 64): "<d",
        (1, 8): "<B",
        (1, 16): "<H",
    }[(sample_format, bits)]

    chunks: list[bytes] = []
    if tiled:
        tw, th = tile_size, tile_size
        for r0 in range(0, height, th):
            for c0 in range(0, width, tw):
                buf = bytearray()
                for dr in range(th):
                    r = r0 + dr
                    for dc in range(tw):
                        c = c0 + dc
                        v = values[r][c] if (r < height and c < width) else 0
                        for _ in range(bands):
                            buf += struct.pack(fmt_code, v)
                raw = zlib.compress(bytes(buf)) if compress_deflate else bytes(buf)
                chunks.append(raw)
    else:
        buf = bytearray()
        for r in range(height):
            for c in range(width):
                for _ in range(bands):
                    buf += struct.pack(fmt_code, values[r][c])
        chunks.append(zlib.compress(bytes(buf)) if compress_deflate else bytes(buf))

    # Build GeoKeyDirectoryTag (34735)
    geokeys: list[tuple[int, int, int, int]] = [(1024, 0, 1, 1), (1025, 0, 1, 1)]  # Projected, PixelIsArea
    if epsg is not None:
        geokeys.append((3072, 0, 1, epsg))
    if linear_unit_code is not None:
        geokeys.append((3076, 0, 1, linear_unit_code))
    geokey_shorts = [1, 1, 0, len(geokeys)]
    for k, loc, cnt, val in geokeys:
        geokey_shorts.extend((k, loc, cnt, val))

    # Layout: 8-byte header, then chunk data, then IFD + extra tag payloads
    data_start = 8
    chunk_offsets: list[int] = []
    chunk_counts: list[int] = []
    cur = data_start
    for ch in chunks:
        chunk_offsets.append(cur)
        chunk_counts.append(len(ch))
        cur += len(ch)
    if cur % 2:
        cur += 1
    ifd_offset = cur

    # Collect tags: (tag_id, tiff_type, count, raw_bytes_of_values)
    # Types: 2=ASCII, 3=SHORT, 4=LONG, 12=DOUBLE
    tags: list[tuple[int, int, int, bytes]] = [
        (256, 4, 1, struct.pack("<I", width)),
        (257, 4, 1, struct.pack("<I", height)),
        (258, 3, bands, struct.pack(f"<{bands}H", *([bits] * bands))),
        (259, 3, 1, struct.pack("<H", 8 if compress_deflate else 1)),
        (277, 3, 1, struct.pack("<H", bands)),
        (284, 3, 1, struct.pack("<H", 1)),
        (339, 3, bands, struct.pack(f"<{bands}H", *([sample_format] * bands))),
        (33550, 12, 3, struct.pack("<3d", pixel_x, pixel_y, 0.0)),
        (33922, 12, 6, struct.pack("<6d", 0.0, 0.0, 0.0, origin_x, origin_y, 0.0)),
    ]
    if include_crs:
        tags.append((34735, 3, len(geokey_shorts), struct.pack(f"<{len(geokey_shorts)}H", *geokey_shorts)))
    if tiled:
        tags.extend([
            (322, 4, 1, struct.pack("<I", tile_size)),
            (323, 4, 1, struct.pack("<I", tile_size)),
            (324, 4, len(chunk_offsets), struct.pack(f"<{len(chunk_offsets)}I", *chunk_offsets)),
            (325, 4, len(chunk_counts), struct.pack(f"<{len(chunk_counts)}I", *chunk_counts)),
        ])
    else:
        tags.extend([
            (273, 4, len(chunk_offsets), struct.pack(f"<{len(chunk_offsets)}I", *chunk_offsets)),
            (278, 4, 1, struct.pack("<I", height)),
            (279, 4, len(chunk_counts), struct.pack(f"<{len(chunk_counts)}I", *chunk_counts)),
        ])
    if nodata is not None:
        nd_text = ("nan" if math.isnan(nodata) else str(nodata)).encode("ascii") + b"\x00"
        tags.append((42113, 2, len(nd_text), nd_text))

    tags.sort(key=lambda t: t[0])
    ifd_size = 2 + 12 * len(tags) + 4
    extra_offset = ifd_offset + ifd_size
    ifd_entries = bytearray(struct.pack("<H", len(tags)))
    extra_blob = bytearray()
    for tag_id, ttype, cnt, payload in tags:
        if len(payload) <= 4:
            val_field = payload.ljust(4, b"\x00")
        else:
            val_field = struct.pack("<I", extra_offset + len(extra_blob))
            extra_blob += payload
            if len(extra_blob) % 2:
                extra_blob += b"\x00"
        ifd_entries += struct.pack("<HHI", tag_id, ttype, cnt) + val_field
    ifd_entries += struct.pack("<I", 0)  # next IFD = 0

    out = bytearray(struct.pack("<2sHI", b"II", 42, ifd_offset))
    for ch in chunks:
        out += ch
    while len(out) < ifd_offset:
        out += b"\x00"
    out += ifd_entries
    out += extra_blob
    path.write_bytes(bytes(out))
    return path


def write_geojson_zones(path: Path, epsg_name: str, features: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": epsg_name}},
        "features": features,
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path
