"""GeoTIFF rasters as tables for the SQL agent (round 012, 23.11.2026), with the standard library only.

Only the first image (IFD0) is read, strip by strip or tile by tile, so a raster is never held whole in memory."""

import math
import struct
import sys
from array import array
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Locator, TableHeader, TableRow
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.tiff import (ASCII, DOUBLE, LINEAR_UNITS, LONG, LONG8, SHORT, ByteSource, Count, GeoCrs,
                                      TiffHeader, TiffTag, at_least, byte_source, exactly, geocrs_from_keys,
                                      next_ifd_offset, one_or, read_geokeys, read_header, read_ifd, tag_values)
from genai_skopje.readers.tiffcodec import decompress, undo_predictor2, undo_predictor3
from genai_skopje.readers.xlsx import number_text

_WIDTH, _HEIGHT, _BITS, _COMPRESSION, _SAMPLES = 256, 257, 258, 259, 277
_STRIP_OFFSETS, _ROWS_PER_STRIP, _STRIP_COUNTS, _PLANAR, _PREDICTOR = 273, 278, 279, 284, 317
_TILE_WIDTH, _TILE_LENGTH, _TILE_OFFSETS, _TILE_COUNTS, _SAMPLE_FORMAT = 322, 323, 324, 325, 339
_GDAL_NODATA = 42113
_PIXEL_SCALE, _TIEPOINT, _TRANSFORMATION = 33550, 33922, 34264
_PHOTOMETRIC, _SUBSAMPLING, _YCBCR = 262, 530, 6
# YCbCrSubSampling when the tag is absent (TIFF 6.0, section 21); only (1, 1) has one sample of each band per pixel.
_DEFAULT_SUBSAMPLING, _NOT_SUBSAMPLED = (2, 2), (1, 1)
_SAMPLE_FORMATS = {1: "uint", 2: "int", 3: "float"}
# The array typecode of each sample type this reader reads.
_TYPECODES = {("uint", 8): "B", ("int", 8): "b", ("uint", 16): "H", ("int", 16): "h", ("uint", 32): "I",
              ("int", 32): "i", ("float", 32): "f", ("float", 64): "d"}
_MACHINE_ORDER = "<" if sys.byteorder == "little" else ">"
_COMPRESSION_NAMES = {1: "none", 5: "LZW", 8: "Deflate", 32946: "Deflate", 32773: "PackBits"}
# The predictor each sample format takes besides 1 (none): 2 differences integers, 3 floats.
_PREDICTORS = {"uint": 2, "int": 2, "float": 3}
# The types each tag this reader reads may have: TIFF 6.0, with LONG8 for offsets and byte counts from BigTIFF;
# GDAL_NODATA as GDAL writes it; the georeference as GeoTIFF 1.1 gives it. The GeoKeys are read by read_geokeys.
_SHORT, _SHORT_OR_LONG, _OFFSET_TYPES = frozenset({SHORT}), frozenset({SHORT, LONG}), frozenset({SHORT, LONG, LONG8})
_DOUBLE = frozenset({DOUBLE})
_TAG_TYPES = {
    _WIDTH: _SHORT_OR_LONG, _HEIGHT: _SHORT_OR_LONG, _ROWS_PER_STRIP: _SHORT_OR_LONG, _TILE_WIDTH: _SHORT_OR_LONG,
    _TILE_LENGTH: _SHORT_OR_LONG, _STRIP_OFFSETS: _OFFSET_TYPES, _STRIP_COUNTS: _OFFSET_TYPES,
    _TILE_OFFSETS: _OFFSET_TYPES, _TILE_COUNTS: _OFFSET_TYPES, _BITS: _SHORT, _SAMPLE_FORMAT: _SHORT,
    _COMPRESSION: _SHORT, _PHOTOMETRIC: _SHORT, _PREDICTOR: _SHORT, _PLANAR: _SHORT, _SAMPLES: _SHORT,
    _SUBSAMPLING: _SHORT, _GDAL_NODATA: frozenset({ASCII}), _PIXEL_SCALE: _DOUBLE, _TIEPOINT: _DOUBLE,
    _TRANSFORMATION: _DOUBLE,
}
# ModelPixelScale: x, y and z (GeoTIFF 1.1), or x and y only, as GDAL reads it.
_SCALE_COUNT = Count(frozenset({2, 3}))


@dataclass(frozen=True)
class BandStats:
    band: int
    count: int
    nodata_count: int
    # None when every pixel of the band is NoData.
    min: int | float | None
    max: int | float | None
    mean: float | None
    sum: int | float | None


@dataclass(frozen=True)
class BlockStats:
    band: int
    # Pixel rows and columns, counted from 1, both ends included.
    row_first: int
    row_last: int
    col_first: int
    col_last: int
    # The bounding box of the block in the CRS; None without georeferencing.
    x_min: float | None
    y_min: float | None
    x_max: float | None
    y_max: float | None
    count: int
    min: int | float | None
    max: int | float | None
    mean: float | None
    sum: int | float | None


@dataclass(frozen=True)
class RasterSummary:
    bands: tuple[BandStats, ...]
    # None when there would be more blocks than max_raster_block_rows.
    blocks: tuple[BlockStats, ...] | None


@dataclass(frozen=True)
class Affine:
    """x = a*px + b*py + d and y = e*px + f*py + h, where (px, py) = (0, 0) is the outer corner of the first
    pixel."""
    a: float
    b: float
    d: float
    e: float
    f: float
    h: float

    @property
    def rotated(self) -> bool:
        return self.b != 0 or self.e != 0


@dataclass(frozen=True)
class RasterImage:
    name: str
    width: int
    height: int
    bands: int
    bits: int
    # 'uint', 'int' or 'float'.
    sample_format: str
    # 1 chunky (the samples of a pixel together), 2 planar (one band after the other).
    planar: int
    compression: int
    predictor: int
    tiled: bool
    # Strips are width x RowsPerStrip; tiles are TileWidth x TileLength.
    chunk_width: int
    chunk_height: int
    offsets: tuple[int, ...]
    byte_counts: tuple[int, ...]
    order: str
    # GDAL_NODATA as written, NaN included; None without it.
    nodata: float | None
    crs: GeoCrs
    # None when the image is not georeferenced, or not in a way this reader reads.
    transform: Affine | None
    # The images in the file, the first included; only the first is read.
    ifd_count: int
    header: TiffHeader


def data_type(image: RasterImage) -> str:
    """The sample type by name, e.g. 'uint16' or 'float32'."""
    return f"{image.sample_format}{image.bits}"


def open_raster(src: ByteSource, settings: ReaderSettings, name: str) -> RasterImage:
    """The description of the first image of a GeoTIFF; a type or layout this reader cannot read is refused."""
    if src.size > settings.max_raster_bytes:
        raise ReadError("too_large", f"{name} has {src.size} bytes, more than max_raster_bytes "
                                     f"{settings.max_raster_bytes}.")
    header = read_header(src, name)
    tags, _ = read_ifd(src, header, header.first_ifd, settings, name)
    width, height = _number(tags, _WIDTH, name), _number(tags, _HEIGHT, name)
    bands = _number(tags, _SAMPLES, name, 1)
    if min(width, height, bands) < 1:
        raise ReadError("damaged", f"{name} is damaged: an image of {width} x {height} pixels and {bands} bands.")
    if width * height * bands > settings.max_raster_pixels:
        raise ReadError("too_large", f"{name} has {width} x {height} pixels in {bands} bands, more than "
                                     f"max_raster_pixels {settings.max_raster_pixels}.")
    bits = _per_sample(tags, _BITS, bands, 1, name)
    format_code = _per_sample(tags, _SAMPLE_FORMAT, bands, 1, name)
    sample_format = _SAMPLE_FORMATS.get(format_code, "")
    if (sample_format, bits) not in _TYPECODES:
        raise ReadError("unsupported", f"{name}: {bits}-bit samples of format {format_code} are not supported.")
    predictor = _number(tags, _PREDICTOR, name, 1)
    if predictor not in (1, _PREDICTORS[sample_format]):
        raise ReadError("unsupported", f"{name}: predictor {predictor} on {sample_format} samples is not supported.")
    planar = _number(tags, _PLANAR, name, 1)
    if planar not in (1, 2):
        raise ReadError("damaged", f"{name} is damaged: planar configuration {planar}.")
    _check_ycbcr(tags, name)
    tiled = _TILE_WIDTH in tags
    if tiled:
        chunk_width, chunk_height = _number(tags, _TILE_WIDTH, name), _number(tags, _TILE_LENGTH, name)
        offsets, counts = _TILE_OFFSETS, _TILE_COUNTS
    else:
        chunk_width, chunk_height = width, min(_number(tags, _ROWS_PER_STRIP, name, height), height)
        offsets, counts = _STRIP_OFFSETS, _STRIP_COUNTS
    if min(chunk_width, chunk_height) < 1:
        raise ReadError("damaged", f"{name} is damaged: strips or tiles of {chunk_width} x {chunk_height} pixels.")
    crs = geocrs_from_keys(read_geokeys(tags, name))
    image = RasterImage(
        name, width, height, bands, bits, sample_format, planar, _number(tags, _COMPRESSION, name, 1),
        predictor, tiled, chunk_width, chunk_height, _numbers(tags, offsets, name), _numbers(tags, counts, name),
        header.order, _nodata(tags, name), crs, _transform(tags, crs.raster_type, name),
        _count_ifds(src, header, settings.max_tiff_ifds), header)
    _check_chunks(image, src.size, settings)
    return image


def _check_ycbcr(tags: dict[int, TiffTag], name: str) -> None:
    """YCbCr with subsampled chroma stores fewer Cb and Cr samples than pixels, which this reader never reads as
    chunky samples."""
    if _number(tags, _PHOTOMETRIC, name, 0) != _YCBCR:
        return
    subsampling = _values(tags, _SUBSAMPLING, name, exactly(2), _DEFAULT_SUBSAMPLING)
    if subsampling != _NOT_SUBSAMPLED:
        raise ReadError("unsupported", f"{name}: YCbCr subsampled {' x '.join(map(str, subsampling))} is not "
                                       f"supported.")


def _nodata(tags: dict[int, TiffTag], name: str) -> float | None:
    """GDAL_NODATA, a number written in ASCII; None without it."""
    values = _values(tags, _GDAL_NODATA, name, at_least(1), ())
    if not values:
        return None
    try:
        return float(values[0].strip())
    except ValueError:
        raise ReadError("damaged", f"{name} is damaged: its NoData value (GDAL_NODATA) is not a number.") from None


def _count_ifds(src: ByteSource, header: TiffHeader, limit: int) -> int:
    """The images in the chain of IFDs: it ends at offset 0, at an IFD already seen (a loop), at one outside the
    file, or after `limit` (max_tiff_ifds). The images after the first are only counted: a count, not a limit of
    what is read."""
    seen: set[int] = set()
    offset = header.first_ifd
    while offset and offset not in seen and len(seen) < limit:
        try:
            following = next_ifd_offset(src, header, offset)
        except ReadError:
            break
        seen.add(offset)
        offset = following
    return len(seen)


def _transform(tags: dict[int, TiffTag], raster_type: int, name: str) -> Affine | None:
    """The georeferencing, as GDAL reads it: ModelPixelScale with the first ModelTiepoint (its pixel (i, j) is at
    (x, y)), else ModelTransformation. Tiepoints without a scale are control points, not a transform; a zero or
    non-finite scale, or a matrix that flattens the image, gives none. With PixelIsPoint the coordinates are those
    of pixel centres, so the corner is half a pixel off. The tags hold DOUBLE values: the scale 3 (GeoTIFF 1.1), or 2
    as GDAL reads it, since only x and y are used (decision of 23.11.2026); the tiepoints six each and the matrix
    16."""
    scale = _values(tags, _PIXEL_SCALE, name, _SCALE_COUNT, ())
    tiepoint = _values(tags, _TIEPOINT, name, at_least(6, 6), ())
    matrix = _values(tags, _TRANSFORMATION, name, exactly(16), ())
    if scale and tiepoint:
        (scale_x, scale_y), (i, j, _, x, y, _) = scale[:2], tiepoint[:6]
        found = Affine(scale_x, 0.0, x - i * scale_x, 0.0, -scale_y, y + j * scale_y)
    elif matrix:
        found = Affine(matrix[0], matrix[1], matrix[3], matrix[4], matrix[5], matrix[7])
    else:
        return None
    numbers = (found.a, found.b, found.d, found.e, found.f, found.h)
    if not all(map(math.isfinite, numbers)) or found.a * found.f - found.b * found.e == 0:
        return None
    if raster_type == 2:
        found = Affine(found.a, found.b, found.d - (found.a + found.b) / 2, found.e, found.f,
                       found.h - (found.e + found.f) / 2)
    return found


def _check_chunks(image: RasterImage, size: int, settings: ReaderSettings) -> None:
    """Every strip or tile is listed, lies inside the file and is within max_raster_chunk_bytes, compressed and
    decoded."""
    name, what = image.name, _chunk_word(image)
    count = _chunks_per_band(image) * (image.bands if image.planar == 2 else 1)
    if len(image.offsets) != count or len(image.byte_counts) != count:
        raise ReadError("damaged", f"{name} is damaged: {count} {what}s, but {len(image.offsets)} offsets and "
                                   f"{len(image.byte_counts)} byte counts.")
    limit = settings.max_raster_chunk_bytes
    decoded = image.chunk_width * image.chunk_height * _samples_per_chunk(image) * image.bits // 8
    if decoded > limit:
        raise ReadError("too_large", f"{name} has {what}s of {decoded} bytes, more than max_raster_chunk_bytes "
                                     f"{limit}.")
    for index, (offset, length) in enumerate(zip(image.offsets, image.byte_counts)):
        if length > limit:
            raise ReadError("too_large", f"{name} has {what} {index} of {length} bytes, more than "
                                         f"max_raster_chunk_bytes {limit}.")
        if offset + length > size:
            raise ReadError("damaged", f"{name} is damaged: {what} {index} is outside its {size} bytes.")


def _chunk_word(image: RasterImage) -> str:
    return "tile" if image.tiled else "strip"


def _values(tags: dict[int, TiffTag], tag: int, name: str, count: Count, default: tuple | None = None) -> tuple:
    """The values of a tag of the image description, of a type its specification gives (_TAG_TYPES)."""
    return tag_values(tags, tag, name, types=_TAG_TYPES[tag], count=count, default=default)


def _numbers(tags: dict[int, TiffTag], tag: int, name: str) -> tuple[int, ...]:
    """The offsets or byte counts of the strips or tiles: a required tag of one value at least."""
    return _values(tags, tag, name, at_least(1))


def _number(tags: dict[int, TiffTag], tag: int, name: str, default: int | None = None) -> int:
    """The one value of a tag, or `default` when it is absent; a required tag that is absent is damaged."""
    return _values(tags, tag, name, exactly(1), None if default is None else (default,))[0]


def _per_sample(tags: dict[int, TiffTag], tag: int, bands: int, default: int, name: str) -> int:
    """The value of a tag given once, or once for every sample; samples of different kinds are not supported."""
    values = _values(tags, tag, name, one_or(bands), (default,))
    if len(set(values)) > 1:
        raise ReadError("unsupported", f"{name}: samples of different sizes or formats are not supported.")
    return values[0]


def _samples_per_chunk(image: RasterImage) -> int:
    return 1 if image.planar == 2 else image.bands


def _across(image: RasterImage) -> int:
    return math.ceil(image.width / image.chunk_width)


def _chunks_per_band(image: RasterImage) -> int:
    return _across(image) * math.ceil(image.height / image.chunk_height)


def decode_chunk(src: ByteSource, image: RasterImage,
                 index: int) -> list[tuple[int, int, int, int, int, array]]:
    """The values of strip or tile `index` as (band, row0, col0, rows, cols, values): the band counted from 1, the
    first row and column of the chunk from 0, and its values row by row, without the padding of an edge tile."""
    band, place = divmod(index, _chunks_per_band(image))
    top, left = divmod(place, _across(image))
    row0, col0 = top * image.chunk_height, left * image.chunk_width
    rows, cols = min(image.chunk_height, image.height - row0), min(image.chunk_width, image.width - col0)
    # A tile is stored whole, padding included; a strip only has the rows of the image.
    stored = image.chunk_height if image.tiled else rows
    samples, size = _samples_per_chunk(image), image.bits // 8
    row_bytes = image.chunk_width * samples * size
    expected = stored * row_bytes
    data = decompress(image.compression, src.read_at(image.offsets[index], image.byte_counts[index]), expected,
                      image.name)
    if len(data) < expected:
        raise ReadError("damaged", f"{image.name} is damaged: {_chunk_word(image)} {index} gives {len(data)} of "
                                   f"{expected} bytes.")
    kept = bytearray()
    for row in range(rows):
        line = data[row * row_bytes:(row + 1) * row_bytes]
        if image.predictor == 2:
            line = undo_predictor2(line, image.chunk_width, samples, image.bits, image.order)
        elif image.predictor == 3:
            line = undo_predictor3(line, image.chunk_width, samples, image.bits, image.order)
        kept += line[:cols * samples * size]
    values = array(_TYPECODES[(image.sample_format, image.bits)], bytes(kept))
    if image.order != _MACHINE_ORDER:
        values.byteswap()
    if samples == 1:
        return [(band + 1, row0, col0, rows, cols, values)]
    return [(sample + 1, row0, col0, rows, cols, values[sample::samples]) for sample in range(samples)]


def _nodata_sample(image: RasterImage) -> int | float | None:
    """The NoData value as a sample of the image holds it, or None when no sample can equal it: a float32 image
    compares the value rounded to float32, an integer image only an integral value."""
    value = image.nodata
    if value is None or math.isnan(value):
        return None
    if image.sample_format != "float":
        return int(value) if value.is_integer() else None
    if image.bits == 64:
        return value
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return None


def nodata_filter(image: RasterImage) -> Callable[[Sequence[int | float]], Sequence[int | float]]:
    """A function that leaves out of some values the NoData ones and NaN, which is never a value."""
    target, floating = _nodata_sample(image), image.sample_format == "float"

    def keep(values: Sequence[int | float]) -> Sequence[int | float]:
        if floating and any(map(math.isnan, values)):
            values = [value for value in values if not math.isnan(value)]
        if target is not None and values.count(target):
            values = [value for value in values if value != target]
        return values

    return keep


def pixel_area_m2(image: RasterImage) -> float | None:
    """The area of one pixel in square metres; None unless the CRS is projected with a known linear unit, not a
    Mercator, and the image is georeferenced: an area is never guessed."""
    if not image.crs.area_ok or image.crs.unit_scale is None or image.transform is None:
        return None
    t = image.transform
    return abs(t.a * t.f - t.b * t.e) * image.crs.unit_scale ** 2


def pixel_centre(transform: Affine, row: int, col: int) -> tuple[float, float]:
    """The CRS coordinates of the centre of a pixel; `row` and `col` count from 0."""
    return _apply(transform, col + 0.5, row + 0.5)


def pixel_bounds(transform: Affine, row: int, col: int) -> tuple[float, float, float, float] | None:
    """(x_min, y_min, x_max, y_max) of a pixel; None when the transform is rotated, since a pixel then is no
    rectangle along the axes."""
    if transform.rotated:
        return None
    return _extent(transform, row, col, row + 1, col + 1)


def _apply(transform: Affine, px: float, py: float) -> tuple[float, float]:
    t = transform
    return t.a * px + t.b * py + t.d, t.e * px + t.f * py + t.h


def _extent(transform: Affine, row0: int, col0: int, row1: int, col1: int) -> tuple[float, float, float, float]:
    """The bounding box of the corners of the pixels from (row0, col0) up to, not including, (row1, col1)."""
    corners = [_apply(transform, px, py) for px in (col0, col1) for py in (row0, row1)]
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    return min(xs), min(ys), max(xs), max(ys)


class _Stats:
    """Count, NoData count, min, max and the partial sums of the values seen so far."""

    def __init__(self) -> None:
        self.count = self.excluded = 0
        self.low: int | float | None = None
        self.high: int | float | None = None
        self.parts: list[int | float] = []

    def add(self, kept: Sequence[int | float], excluded: int) -> None:
        self.excluded += excluded
        if kept:
            self.add_part(len(kept), min(kept), max(kept), [sum(kept)])

    def merge(self, other: "_Stats") -> None:
        self.excluded += other.excluded
        if other.count:
            self.add_part(other.count, other.low, other.high, other.parts)

    def add_part(self, count: int, low, high, parts: list) -> None:
        self.low = low if self.low is None else min(self.low, low)
        self.high = high if self.high is None else max(self.high, high)
        self.count += count
        self.parts += parts

    def values(self) -> tuple:
        """min, max, mean and sum; None each when there is no value."""
        # sum() of floats is compensated since Python 3.12, so partial sums lose little.
        total = sum(self.parts) if self.count else None
        return self.low, self.high, (total / self.count if total is not None else None), total


def block_grid(image: RasterImage, settings: ReaderSettings) -> tuple[int, int] | None:
    """The blocks down and across a band, or None when all bands would have more than max_raster_block_rows."""
    size = settings.raster_block_pixels
    down, across = math.ceil(image.height / size), math.ceil(image.width / size)
    return (down, across) if image.bands * down * across <= settings.max_raster_block_rows else None


# Called with (band, row0, col0, rows, cols, values) for each decoded strip or tile and band, as decode_chunk
# gives them.
PixelSink = Callable[[int, int, int, int, int, Sequence[int | float]], None]


def summarize(src: ByteSource, image: RasterImage, settings: ReaderSettings,
              pixel_sink: PixelSink | None = None) -> RasterSummary:
    """The statistics of every band and every block without NoData, in one pass over the strips or tiles. The
    blocks are squares of raster_block_pixels from the first pixel, whatever the strips or tiles of the file.
    `pixel_sink` sees every decoded chunk in the same pass, so the pixels are written without a second one."""
    keep, size, grid = nodata_filter(image), settings.raster_block_pixels, block_grid(image, settings)
    down, across = grid or (1, 1)
    bands = [_Stats() for _ in range(image.bands)]
    blocks = [_Stats() for _ in range(image.bands * down * across)] if grid else []
    for index in range(len(image.offsets)):
        for band, row0, col0, rows, cols, values in decode_chunk(src, image, index):
            if pixel_sink is not None:
                pixel_sink(band, row0, col0, rows, cols, values)
            if not grid:
                kept = keep(values)
                bands[band - 1].add(kept, len(values) - len(kept))
                continue
            for row in range(rows):
                first = ((band - 1) * down + (row0 + row) // size) * across
                start, col = row * cols - col0, col0
                while col < col0 + cols:
                    end = min(col0 + cols, (col // size + 1) * size)
                    segment = values[start + col:start + end]
                    kept = keep(segment)
                    blocks[first + col // size].add(kept, len(segment) - len(kept))
                    col = end
    for number, stats in enumerate(blocks):
        bands[number // (down * across)].merge(stats)
    return RasterSummary(
        tuple(BandStats(band, stats.count, stats.excluded, *stats.values())
              for band, stats in enumerate(bands, start=1)),
        tuple(_block(image, number, down, across, size, stats) for number, stats in enumerate(blocks))
        if grid else None)


def _block(image: RasterImage, number: int, down: int, across: int, size: int, stats: _Stats) -> BlockStats:
    band, place = divmod(number, down * across)
    top, left = divmod(place, across)
    row0, col0 = top * size, left * size
    row1, col1 = min(row0 + size, image.height), min(col0 + size, image.width)
    box = (_extent(image.transform, row0, col0, row1, col1) if image.transform is not None
           else (None, None, None, None))
    return BlockStats(band + 1, row0 + 1, row1, col0 + 1, col1, *box, stats.count, *stats.values())


def _nodata_test(image: RasterImage) -> Callable[[int | float], bool]:
    target = _nodata_sample(image)
    return lambda value: value != value or value == target


def pixel_rows(image: RasterImage, band: int, row0: int, col0: int, rows: int, cols: int,
               values: Sequence[int | float]) -> Iterator[tuple[int, tuple]]:
    """(_row, row) of raster_pixels for the values of a chunk, NoData left out: band, px_row and px_col from 1,
    x and y of the centre, the bounds of the pixel unless the raster is rotated, and the value. _row counts the
    pixels of all bands from 1, band by band and row by row, so it is the same whatever the layout."""
    is_nodata, transform = _nodata_test(image), image.transform
    for row in range(rows):
        for col in range(cols):
            value = values[row * cols + col]
            if is_nodata(value):
                continue
            pixel_row, pixel_col = row0 + row, col0 + col
            centre = pixel_centre(transform, pixel_row, pixel_col) if transform else (None, None)
            bounds = (pixel_bounds(transform, pixel_row, pixel_col) if transform else None) or (None,) * 4
            number = ((band - 1) * image.height + pixel_row) * image.width + pixel_col + 1
            yield number, (band, pixel_row + 1, pixel_col + 1, *centre, *bounds, value)


def _pixel_count(image: RasterImage) -> int:
    return image.width * image.height * image.bands


def raster_tables(image: RasterImage, settings: ReaderSettings) -> tuple[str, ...]:
    """The tables of the image: raster_blocks only up to max_raster_block_rows blocks, raster_pixels only up to
    max_raster_pixel_rows pixels of all bands."""
    return ("raster_info", "raster_bands",
            *(("raster_blocks",) if block_grid(image, settings) else ()),
            *(("raster_pixels",) if _pixel_count(image) <= settings.max_raster_pixel_rows else ()))


INFO_COLUMNS = (("file", "TEXT"), ("width", "INTEGER"), ("height", "INTEGER"), ("bands", "INTEGER"),
                ("data_type", "TEXT"), ("compression", "TEXT"), ("nodata", "REAL"), ("epsg", "INTEGER"),
                ("crs_kind", "TEXT"), ("unit", "TEXT"), ("res_x", "REAL"), ("res_y", "REAL"), ("min_x", "REAL"),
                ("min_y", "REAL"), ("max_x", "REAL"), ("max_y", "REAL"), ("pixel_area_m2", "REAL"),
                ("rotated", "INTEGER"), ("ifd_count", "INTEGER"), ("pixels_in_table", "INTEGER"),
                ("note", "TEXT"))


def info_row(image: RasterImage, settings: ReaderSettings) -> tuple:
    """The one row of raster_info, in the order of INFO_COLUMNS."""
    t, crs = image.transform, image.crs
    resolution = (math.hypot(t.a, t.e), math.hypot(t.b, t.f)) if t else (None, None)
    extent = _extent(t, 0, 0, image.height, image.width) if t else (None,) * 4
    unit = (LINEAR_UNITS[crs.unit_code][0] if crs.unit_code in LINEAR_UNITS
            else f"EPSG unit {crs.unit_code}" if crs.unit_code is not None else None)
    nodata = image.nodata if image.nodata is not None and not math.isnan(image.nodata) else None
    tables = raster_tables(image, settings)
    return (image.name, image.width, image.height, image.bands, data_type(image),
            _COMPRESSION_NAMES.get(image.compression, f"compression {image.compression}"), nodata, crs.epsg,
            crs.kind, unit, *resolution, *extent, pixel_area_m2(image), int(bool(t and t.rotated)),
            image.ifd_count, int("raster_pixels" in tables), _note(image, settings, tables))


def _note(image: RasterImage, settings: ReaderSettings, tables: tuple[str, ...]) -> str:
    notes = ["NoData pixels (NaN and the NoData value) are left out of every count and statistic and of "
             "raster_pixels."]
    if image.ifd_count > 1:
        notes.append(f"Only the first of {image.ifd_count} images is read.")
    if image.nodata is not None and math.isnan(image.nodata):
        notes.append("The NoData value is NaN.")
    if image.transform is None:
        notes.append("The raster is not georeferenced: its coordinates are NULL.")
    elif image.transform.rotated:
        notes.append("The raster is rotated: the bounds of a pixel are NULL.")
    if pixel_area_m2(image) is None:
        notes.append(_area_note(image))
    if "raster_blocks" not in tables:
        size = settings.raster_block_pixels
        count = image.bands * math.ceil(image.height / size) * math.ceil(image.width / size)
        notes.append(f"raster_blocks is left out: {count} blocks are more than max_raster_block_rows "
                     f"{settings.max_raster_block_rows}.")
    if "raster_pixels" not in tables:
        notes.append(f"raster_pixels is left out: {_pixel_count(image)} pixel values are more than "
                     f"max_raster_pixel_rows {settings.max_raster_pixel_rows}.")
    return " ".join(notes)


def _area_note(image: RasterImage) -> str:
    """Why pixel_area_m2 is NULL. A georeferenced raster projected with a known linear unit has none only because
    its projection is a Mercator (GeoCrs.area_ok)."""
    crs = image.crs
    if image.transform is not None and crs.kind == "projected" and crs.unit_scale is not None:
        return "pixel_area_m2 is NULL: a Mercator projection does not keep areas."
    return ("pixel_area_m2 is NULL: the CRS is not projected with a known linear unit, or the raster is not "
            "georeferenced.")


BAND_COLUMNS = (("band", "INTEGER"), ("count", "INTEGER"), ("nodata_count", "INTEGER"), ("min", "REAL"),
                ("max", "REAL"), ("mean", "REAL"), ("sum", "REAL"))
BLOCK_COLUMNS = (("band", "INTEGER"), ("row_first", "INTEGER"), ("row_last", "INTEGER"), ("col_first", "INTEGER"),
                 ("col_last", "INTEGER"), ("x_min", "REAL"), ("y_min", "REAL"), ("x_max", "REAL"),
                 ("y_max", "REAL"), ("count", "INTEGER"), ("min", "REAL"), ("max", "REAL"), ("mean", "REAL"),
                 ("sum", "REAL"))
PIXEL_COLUMNS = (("band", "INTEGER"), ("px_row", "INTEGER"), ("px_col", "INTEGER"), ("x", "REAL"), ("y", "REAL"),
                 ("x_min", "REAL"), ("y_min", "REAL"), ("x_max", "REAL"), ("y_max", "REAL"), ("value", "REAL"))
# The columns of each table after _row, which numbers the rows from 1.
TABLE_COLUMNS = {"raster_info": INFO_COLUMNS, "raster_bands": BAND_COLUMNS, "raster_blocks": BLOCK_COLUMNS,
                 "raster_pixels": PIXEL_COLUMNS}


def band_rows(summary: RasterSummary) -> list[tuple[int, tuple]]:
    """(_row, row) of raster_bands: _row is the band."""
    return [(stats.band, (stats.band, stats.count, stats.nodata_count, stats.min, stats.max, stats.mean,
                          stats.sum)) for stats in summary.bands]


def block_rows(summary: RasterSummary) -> list[tuple[int, tuple]]:
    """(_row, row) of raster_blocks, band by band, then by block row and column."""
    return [(number, (stats.band, stats.row_first, stats.row_last, stats.col_first, stats.col_last, stats.x_min,
                      stats.y_min, stats.x_max, stats.y_max, stats.count, stats.min, stats.max, stats.mean,
                      stats.sum)) for number, stats in enumerate(summary.blocks or (), start=1)]


def header_text(table: str) -> str:
    return f"{table} header: {'; '.join(name for name, _ in TABLE_COLUMNS[table])}"


def row_text(table: str, row: tuple) -> str:
    """The text of a row of a table, the same for a piece and for a resolved locator."""
    values = dict(zip((name for name, _ in TABLE_COLUMNS[table]), row))
    if table == "raster_info":
        return _info_text(values)
    if table == "raster_bands":
        return f"band {values['band']}: count {values['count']}, NoData {values['nodata_count']}{_stats_text(values)}"
    if table == "raster_blocks":
        place = (f"band {values['band']}, pixel rows {values['row_first']}-{values['row_last']}, "
                 f"cols {values['col_first']}-{values['col_last']}{_box_text(values)}")
        return f"{place}: count {values['count']}{_stats_text(values)}"
    centre = (f", x {_num(values['x'])}, y {_num(values['y'])}" if values["x"] is not None else "")
    return (f"band {values['band']}, pixel row {values['px_row']}, col {values['px_col']}{centre}: "
            f"value {_num(values['value'])}")


def _num(value: int | float) -> str:
    return str(value) if isinstance(value, int) else number_text(value)


def _stats_text(values: dict) -> str:
    if not values["count"]:
        return ""
    return "".join(f", {name} {_num(values[name])}" for name in ("min", "max", "mean", "sum"))


def _box_text(values: dict) -> str:
    if values["x_min"] is None:
        return ""
    return (f", x {_num(values['x_min'])} to {_num(values['x_max'])}, "
            f"y {_num(values['y_min'])} to {_num(values['y_max'])}")


def _info_text(values: dict) -> str:
    bands = values["bands"]
    parts = [f"{values['width']} x {values['height']} pixels", f"{bands} band{'s' if bands != 1 else ''}",
             f"data type {values['data_type']}", f"compression {values['compression']}"]
    if values["nodata"] is not None:
        parts.append(f"NoData {_num(values['nodata'])}")
    parts.append(f"CRS {values['crs_kind']}" + (f" EPSG:{values['epsg']}" if values["epsg"] is not None else ""))
    if values["unit"] is not None:
        parts.append(f"unit {values['unit']}")
    if values["res_x"] is not None:
        parts += [f"pixel size {_num(values['res_x'])} x {_num(values['res_y'])}",
                  f"x {_num(values['min_x'])} to {_num(values['max_x'])}",
                  f"y {_num(values['min_y'])} to {_num(values['max_y'])}"]
    if values["pixel_area_m2"] is not None:
        parts.append(f"pixel area {_num(values['pixel_area_m2'])} m2")
    images = values["ifd_count"]
    parts.append(f"{images} image{'s' if images != 1 else ''}")
    return f"{values['file']}: {', '.join(parts)}. {values['note']}"


def _pieces(locator: Locator, text: str, limit: int) -> Iterator[Piece]:
    for start in range(0, len(text), limit):
        yield Piece(locator, text[start:start + limit], (), start > 0)


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    """raster_info, raster_bands and raster_blocks, each a header and its rows; raster_pixels is only a table of
    the SQL agent, never a piece per pixel."""
    with byte_source(inp, settings, settings.max_raster_memory_bytes) as src:
        image = open_raster(src, settings, inp.name)
        summary = summarize(src, image, settings)
    tables = {"raster_info": [(1, info_row(image, settings))], "raster_bands": band_rows(summary)}
    if summary.blocks is not None:
        tables["raster_blocks"] = block_rows(summary)
    for table, rows in tables.items():
        yield from _pieces(TableHeader(table), header_text(table), settings.max_chunk_chars)
        for number, row in rows:
            yield from _pieces(TableRow(table, number), row_text(table, row), settings.max_chunk_chars)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    """The text of a header or a row of the four tables, or None when there is no such table, row or pixel. A
    pixel decodes only its own strip or tile; a band or a block needs the pass over the whole raster. The image
    is opened first, so a damaged raster is damaged whatever the locator."""
    with byte_source(inp, settings, settings.max_raster_memory_bytes) as src:
        image = open_raster(src, settings, inp.name)
        if not isinstance(locator, (TableHeader, TableRow)) or locator.table not in raster_tables(image, settings):
            return None
        if isinstance(locator, TableHeader):
            text = header_text(locator.table)
        elif locator.table == "raster_pixels":
            text = _pixel_text(src, image, locator.row)
        elif locator.table == "raster_info":
            text = row_text(locator.table, info_row(image, settings)) if locator.row == 1 else None
        else:
            summary = summarize(src, image, settings)
            rows = dict(band_rows(summary) if locator.table == "raster_bands" else block_rows(summary))
            text = row_text(locator.table, rows[locator.row]) if locator.row in rows else None
    return text[:settings.max_chunk_chars] if text is not None else None


def _pixel_text(src: ByteSource, image: RasterImage, number: int) -> str | None:
    band, place = divmod(number - 1, image.width * image.height)
    if not 0 <= band < image.bands:
        return None
    row, col = divmod(place, image.width)
    index = ((band if image.planar == 2 else 0) * _chunks_per_band(image)
             + row // image.chunk_height * _across(image) + col // image.chunk_width)
    chunks = decode_chunk(src, image, index)
    _, row0, col0, _, cols, values = chunks[0 if image.planar == 2 else band]
    found = dict(pixel_rows(image, band + 1, row, col, 1, 1, [values[(row - row0) * cols + col - col0]]))
    return row_text("raster_pixels", found[number]) if found else None


GEOTIFF = ReaderSpec("geotiff", 1, _read, _resolve)
