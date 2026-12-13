"""The GeoTIFF reader: image description, strips and tiles, NoData, GeoKeys, georeferencing, statistics and the
tables for the SQL agent (round 012, 23.11.2026). Every raster is built here with struct."""

import io
import math
import struct

import pytest

from genai_skopje.locators import Line, TableHeader, TableRow
from genai_skopje.readers import Input, Piece, ReadError
from genai_skopje.readers.geotiff import (GEOTIFF, INFO_COLUMNS, Affine, BandStats, BlockStats, RasterSummary,
                                         data_type, decode_chunk, info_row, nodata_filter, open_raster,
                                         pixel_area_m2, pixel_bounds, pixel_centre, pixel_rows, raster_tables,
                                         summarize)
from genai_skopje.readers.tiff import ByteSource, GeoCrs
from readerfixtures import DEFAULTS, settings
from tifffixtures import (ASCII, BYTE, DOUBLE, FLOAT, LONG, LONG8, RATIONAL, SHORT, SLONG, SSHORT, Entry, TiffBuilder,
                          geokeys, geotiff, geotiff_ifd, nodata, projected, scale_tiepoint)

NAME = "dem.tif"
GRID = [[[1, 2, 3], [4, 5, 6]]]


def opened(data: bytes, limits=DEFAULTS):
    return open_raster(ByteSource(NAME, data), limits, NAME)


def refused(kind: str, data: bytes, limits=DEFAULTS) -> ReadError:
    with pytest.raises(ReadError) as caught:
        opened(data, limits)
    assert caught.value.kind == kind and NAME in str(caught.value)
    return caught.value


# Step 12: the description of the image and the sample types it reads.
@pytest.mark.parametrize("kind, bits, name", [
    ("uint", 8, "uint8"), ("int", 8, "int8"), ("uint", 16, "uint16"), ("int", 16, "int16"), ("uint", 32, "uint32"),
    ("int", 32, "int32"), ("float", 32, "float32"), ("float", 64, "float64"),
])
def test_supported_sample_types(kind: str, bits: int, name: str) -> None:
    image = opened(geotiff([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [1, 2, 3]]], kind=kind, bits=bits))

    assert (image.width, image.height, image.bands) == (3, 2, 2)
    assert (image.sample_format, image.bits, data_type(image)) == (kind, bits, name)
    assert (image.planar, image.compression, image.predictor) == (1, 1, 1)


@pytest.mark.parametrize("replace", [
    {258: Entry(258, SHORT, (1,))},
    {258: None},
    {258: Entry(258, SHORT, (8, 16)), 277: Entry(277, SHORT, (2,))},
    {339: Entry(339, SHORT, (5,))},
    {339: Entry(339, SHORT, (6,))},
    {339: Entry(339, SHORT, (4,))},
    {339: Entry(339, SHORT, (1, 2)), 277: Entry(277, SHORT, (2,)), 258: Entry(258, SHORT, (8, 8))},
    {258: Entry(258, SHORT, (16,)), 339: Entry(339, SHORT, (3,))},
    {258: Entry(258, SHORT, (64,))},
], ids=["1-bit", "1-bit-by-default", "mixed-bits", "complex-int", "complex-float", "void", "mixed-formats",
        "float16", "uint64"])
def test_unsupported_sample_types(replace: dict) -> None:
    error = refused("unsupported", geotiff(GRID, replace=replace))

    assert "sample" in str(error)


@pytest.mark.parametrize("replace", [{256: None}, {257: None}, {256: Entry(256, SHORT, (0,))},
                                     {277: Entry(277, SHORT, (0,))}, {284: Entry(284, SHORT, (3,))},
                                     {258: Entry(258, SHORT, ())}, {339: Entry(339, SHORT, ())}],
                         ids=["no-width", "no-height", "zero-width", "zero-bands", "planar-3", "no-bits-values",
                              "no-format-values"])
def test_unusable_description_is_damaged(replace: dict) -> None:
    refused("damaged", geotiff(GRID, replace=replace))


# Guard (review 1 of round 012): a description tag of a type that holds no integer was already damaged.
@pytest.mark.parametrize("replace", [
    {256: Entry(256, RATIONAL, ((3, 1),))}, {257: Entry(257, DOUBLE, (2.0,))}, {277: Entry(277, FLOAT, (1.0,))},
    {258: Entry(258, RATIONAL, ((8, 1),))}, {339: Entry(339, DOUBLE, (1.0,))}, {259: Entry(259, ASCII, "1")},
    {317: Entry(317, DOUBLE, (2.0,))}, {284: Entry(284, RATIONAL, ((1, 1),))}, {278: Entry(278, DOUBLE, (1.0,))},
    {322: Entry(322, DOUBLE, (16.0,))}, {256: Entry(256, SSHORT, (-3,))},
], ids=["rational-width", "double-height", "float-bands", "rational-bits", "double-format", "ascii-compression",
        "double-predictor", "rational-planar", "double-rows-per-strip", "double-tile-width", "negative-width"])
def test_description_tags_of_the_wrong_type_are_damaged(replace: dict) -> None:
    refused("damaged", geotiff(GRID, replace=replace))


# Review 2 of round 012 (decision of 23.11.2026): a description tag of a type or a count its specification does not
# give is damaged, in a short message that names the tag; a tag given once for every sample may be given once.
PAIR = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]


@pytest.mark.parametrize("bands, replace, tag", [
    (GRID, {256: Entry(256, SHORT, (3, 3))}, 256), (GRID, {257: Entry(257, LONG8, (2,))}, 257),
    (GRID, {257: Entry(257, BYTE, (2,))}, 257), (GRID, {277: Entry(277, LONG, (1,))}, 277),
    (PAIR, {258: Entry(258, SHORT, (8, 8, 8))}, 258), (GRID, {258: Entry(258, BYTE, (8,))}, 258),
    (PAIR, {339: Entry(339, SHORT, (1, 1, 1))}, 339), (GRID, {339: Entry(339, LONG, (1,))}, 339),
    (GRID, {259: Entry(259, LONG, (1,))}, 259), (GRID, {259: Entry(259, SHORT, (1, 1))}, 259),
    (GRID, {262: Entry(262, SHORT, (1, 1))}, 262), (GRID, {262: Entry(262, LONG, (1,))}, 262),
    (GRID, {317: Entry(317, LONG, (1,))}, 317), (GRID, {284: Entry(284, SHORT, (1, 1))}, 284),
    (GRID, {278: Entry(278, LONG, (2, 2))}, 278), (GRID, {273: Entry(273, BYTE, (8,))}, 273),
    (GRID, {279: Entry(279, SSHORT, (6,))}, 279),
], ids=["two-widths", "long8-height", "byte-height", "long-bands", "bits-for-3-of-2-bands", "byte-bits",
        "formats-for-3-of-2-bands", "long-format", "long-compression", "two-compressions", "two-photometrics",
        "long-photometric", "long-predictor", "two-planar", "two-rows-per-strip", "byte-offsets",
        "signed-short-byte-counts"])
def test_description_tags_of_a_count_or_type_their_specification_does_not_give_are_damaged(
        bands: list, replace: dict, tag: int) -> None:
    error = refused("damaged", geotiff(bands, replace=replace))

    assert f"TIFF tag {tag} has type" in str(error)


@pytest.mark.parametrize("replace", [
    {322: Entry(322, LONG, (16, 16))}, {323: Entry(323, BYTE, (16,))}, {324: Entry(324, BYTE, (8,))},
    {325: Entry(325, DOUBLE, (8.0,))},
], ids=["two-tile-widths", "byte-tile-length", "byte-tile-offsets", "double-tile-byte-counts"])
def test_tile_tags_of_a_count_or_type_their_specification_does_not_give_are_damaged(replace: dict) -> None:
    tag = next(iter(replace))

    assert f"TIFF tag {tag} has type" in str(refused("damaged", geotiff(GRID, tile=(16, 16), replace=replace)))


# Guard: one value for all the samples was read before, and still is.
def test_one_bits_per_sample_and_one_sample_format_for_every_band_are_read() -> None:
    data = geotiff(PAIR, replace={258: Entry(258, SHORT, (8,)), 339: Entry(339, SHORT, (1,))})

    assert grid(data) == PAIR


def grid(data: bytes, limits=DEFAULTS) -> list[list[list]]:
    """Every value of the image as bands of rows, put together from its decoded strips or tiles."""
    src = ByteSource(NAME, data)
    image = open_raster(src, limits, NAME)
    bands = [[[None] * image.width for _ in range(image.height)] for _ in range(image.bands)]
    for index in range(len(image.offsets)):
        for band, row0, col0, rows, cols, values in decode_chunk(src, image, index):
            for row in range(rows):
                bands[band - 1][row0 + row][col0:col0 + cols] = list(values[row * cols:(row + 1) * cols])
    return bands


TWO_BANDS = [[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
             [[21, 22, 23], [24, 25, 26], [27, 28, 29], [30, 31, 32]]]
FIVE_ROWS = [[[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], [[11, 12], [13, 14], [15, 16], [17, 18], [19, 20]]]


# Step 13: strips, chunky and planar, with a shorter last strip.
def test_strips_chunky_two_bands() -> None:
    data = geotiff(TWO_BANDS, rows_per_strip=3)

    assert len(opened(data).offsets) == 2 and grid(data) == TWO_BANDS


def test_strips_planar() -> None:
    data = geotiff(FIVE_ROWS, rows_per_strip=2, planar=2)
    image = opened(data)

    assert (image.planar, image.chunk_height, len(image.offsets)) == (2, 2, 6)
    assert grid(data) == FIVE_ROWS


@pytest.mark.parametrize("rows_per_strip", [None, Entry(278, LONG, (2**32 - 1,))], ids=["absent", "huge"])
def test_strips_without_a_usable_rows_per_strip_are_one_strip(rows_per_strip: Entry | None) -> None:
    data = geotiff(TWO_BANDS, replace={278: rows_per_strip})

    assert opened(data).chunk_height == 4 and grid(data) == TWO_BANDS


TYPED = {
    ("uint", 8): [[[0, 255, 7]]], ("int", 8): [[[-128, 127, -1]]], ("uint", 16): [[[0, 65535, 258]]],
    ("int", 16): [[[-32768, 32767, -2]]], ("uint", 32): [[[0, 2**32 - 1, 65536]]],
    ("int", 32): [[[-2**31, 2**31 - 1, -3]]], ("float", 32): [[[-1.5, 0.25, 2.0**127]]],
    ("float", 64): [[[-1e300, 0.1, 2.5]]],
}


@pytest.mark.parametrize("kind, bits", list(TYPED), ids=[f"{kind}{bits}" for kind, bits in TYPED])
@pytest.mark.parametrize("order, big", [("<", False), (">", False), (">", True)], ids=["II", "MM", "MM-big"])
def test_every_sample_type_in_both_byte_orders(kind: str, bits: int, order: str, big: bool) -> None:
    assert grid(geotiff(TYPED[(kind, bits)], kind=kind, bits=bits, order=order, big=big)) == TYPED[(kind, bits)]


@pytest.mark.parametrize("compression, predictor, kind, bits", [
    (5, 2, "uint", 16), (8, 2, "int", 32), (32773, 1, "uint", 8), (5, 2, "uint", 8), (8, 3, "float", 32),
    (32946, 3, "float", 64),
], ids=["lzw-p2-u16", "deflate-p2-i32", "packbits", "lzw-p2-u8", "deflate-p3-f32", "adobe-deflate-p3-f64"])
@pytest.mark.parametrize("order", ["<", ">"], ids=["II", "MM"])
def test_compressed_strips_with_predictors(compression: int, predictor: int, kind: str, bits: int,
                                           order: str) -> None:
    values = [[[(row * 7 + col * 3 + band) % 50 - (10 if kind != "uint" else 0) for col in range(5)]
               for row in range(4)] for band in range(2)]
    if kind == "float":
        values = [[[value / 4 for value in row] for row in band] for band in values]

    data = geotiff(values, kind=kind, bits=bits, compression=compression, predictor=predictor, order=order,
                   rows_per_strip=3)

    assert grid(data) == values


@pytest.mark.parametrize("predictor, kind, bits", [(2, "float", 32), (3, "uint", 16), (4, "uint", 8)],
                         ids=["2-on-floats", "3-on-integers", "unknown"])
def test_predictor_the_type_does_not_take_is_unsupported(predictor: int, kind: str, bits: int) -> None:
    data = geotiff(GRID, kind=kind, bits=bits, replace={317: Entry(317, SHORT, (predictor,))})

    assert "predictor" in str(refused("unsupported", data))


# Review 1 of round 012: YCbCr with its chroma subsampled (YCbCrSubSampling, (2, 2) when absent) is refused, since
# its samples are not one per pixel; without subsampling it is read as it is.
YCBCR = [[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]]


@pytest.mark.parametrize("subsampling", [(Entry(530, SHORT, (2, 2)),), (), (Entry(530, SHORT, (2, 1)),)],
                         ids=["2-by-2", "absent", "2-by-1"])
def test_subsampled_ycbcr_is_unsupported(subsampling: tuple) -> None:
    data = geotiff(YCBCR, extra=(Entry(262, SHORT, (6,)), *subsampling))

    assert "YCbCr subsampled" in str(refused("unsupported", data))


# Guard: YCbCr without subsampling was read before and still is.
def test_ycbcr_without_subsampling_is_read() -> None:
    assert grid(geotiff(YCBCR, extra=(Entry(262, SHORT, (6,)), Entry(530, SHORT, (1, 1))))) == YCBCR


# Review 2 of round 012 (decision of 23.11.2026): a damaged YCbCrSubSampling, of another type than SHORT or of
# another count than 2, is damaged in a short message that never quotes its values.
@pytest.mark.parametrize("entry", [Entry(530, SHORT, (2,)), Entry(530, SHORT, (1, 1, 1)), Entry(530, LONG, (1, 1)),
                                   Entry(530, SHORT, (2,) * 10_000)],
                         ids=["one-value", "three-values", "long", "ten-thousand-values"])
def test_a_damaged_ycbcr_subsampling_is_damaged_in_a_short_message(entry: Entry) -> None:
    error = str(refused("damaged", geotiff(YCBCR, extra=(Entry(262, SHORT, (6,)), entry))))

    assert error.startswith(f"{NAME} is damaged: TIFF tag 530 has type ") and len(error) < 100 + len(NAME)


# Guard: the subsampling of an image that is not YCbCr is never used, and was never checked.
def test_the_subsampling_of_an_image_that_is_not_ycbcr_is_not_checked() -> None:
    assert grid(geotiff(YCBCR, extra=(Entry(530, LONG, (2,)),))) == YCBCR


def test_a_photometric_interpretation_that_is_not_a_number_is_damaged() -> None:
    refused("damaged", geotiff(YCBCR, extra=(Entry(262, RATIONAL, ((6, 1),)),)))


# Step 14: tiles, whose edge tiles are cropped to the image.
def test_tiles_crop_padding() -> None:
    values = [[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]]
    data = geotiff(values, tile=(4, 4), pad=255)
    src = ByteSource(NAME, data)
    image = open_raster(src, DEFAULTS, NAME)

    chunks = [chunk for index in range(len(image.offsets)) for chunk in decode_chunk(src, image, index)]

    assert (image.tiled, image.chunk_width, image.chunk_height, len(image.offsets)) == (True, 4, 4, 2)
    assert [(row0, col0, rows, cols, len(values)) for _, row0, col0, rows, cols, values in chunks] == [
        (0, 0, 3, 4, 12), (0, 4, 3, 1, 3)]
    assert grid(data) == values and 255 not in [value for chunk in chunks for value in chunk[5]]


def test_tiles_planar_with_a_predictor() -> None:
    values = [[[(row * 20 + col) % 251 for col in range(20)] for row in range(18)],
              [[(row + col * 5) % 13 for col in range(20)] for row in range(18)]]

    data = geotiff(values, kind="uint", bits=16, tile=(16, 16), planar=2, compression=8, predictor=2, pad=9999)

    assert grid(data) == values


@pytest.mark.parametrize("replace", [
    {322: Entry(322, LONG, (0,))}, {323: Entry(323, LONG, (0,))}, {323: None}, {278: Entry(278, LONG, (0,))},
], ids=["tile-width-0", "tile-length-0", "no-tile-length", "rows-per-strip-0"])
def test_chunks_of_no_size_are_damaged(replace: dict) -> None:
    tile = (16, 16) if 278 not in replace else None

    refused("damaged", geotiff(GRID, tile=tile, replace=replace))


# Step 15: strips and tiles that are broken or too large.
STRIPS = [[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]]


@pytest.mark.parametrize("tiled", [False, True], ids=["strip", "tile"])
@pytest.mark.parametrize("broken", ["offset", "byte-count"])
def test_chunk_past_the_end_of_the_file_is_damaged(tiled: bool, broken: str) -> None:
    options = {"tile": (16, 16)} if tiled else {"rows_per_strip": 2}
    values = [[[1] * 20 for _ in range(4)]]
    image = opened(geotiff(values, **options))
    offsets, counts = (324, 325) if tiled else (273, 279)
    tag, field = (offsets, list(image.offsets)) if broken == "offset" else (counts, list(image.byte_counts))
    field[1] = 10**6

    error = refused("damaged", geotiff(values, **options, replace={tag: Entry(tag, LONG, tuple(field))}))

    assert f"{'tile' if tiled else 'strip'} 1 " in str(error)


def test_strip_shorter_than_its_rows_is_damaged() -> None:
    image = opened(geotiff(STRIPS, rows_per_strip=2))
    data = geotiff(STRIPS, rows_per_strip=2, replace={279: Entry(279, LONG, (8, 7))})

    with pytest.raises(ReadError) as caught:
        grid(data)

    assert caught.value.kind == "damaged" and "strip 1 " in str(caught.value) and image.byte_counts == (8, 8)


@pytest.mark.parametrize("tiled, replace", [
    (False, {279: None}), (False, {273: None}), (False, {279: Entry(279, LONG, (8,))}),
    (False, {273: Entry(273, LONG, (8, 16, 24))}), (True, {325: None}), (True, {324: None}),
], ids=["no-strip-byte-counts", "no-strip-offsets", "too-few-counts", "too-many-offsets", "no-tile-byte-counts",
        "no-tile-offsets"])
def test_missing_or_mismatched_offsets_are_damaged(tiled: bool, replace: dict) -> None:
    options = {"tile": (16, 16)} if tiled else {"rows_per_strip": 2}

    refused("damaged", geotiff(STRIPS, **options, replace=replace))


# Review 1 of round 012: a negative offset or byte count (a signed type) is damaged when the image is opened.
@pytest.mark.parametrize("tiled", [False, True], ids=["strip", "tile"])
@pytest.mark.parametrize("broken", ["offset", "byte-count"])
def test_negative_offsets_or_byte_counts_are_damaged(tiled: bool, broken: str) -> None:
    options = {"tile": (16, 16)} if tiled else {"rows_per_strip": 2}
    image = opened(geotiff(STRIPS, **options))
    offsets, counts = (324, 325) if tiled else (273, 279)
    tag, field = (offsets, list(image.offsets)) if broken == "offset" else (counts, list(image.byte_counts))
    field[0] = -8

    refused("damaged", geotiff(STRIPS, **options, replace={tag: Entry(tag, SLONG, tuple(field))}))


# Guard (review 1 of round 012): offsets or byte counts that hold no integers were already damaged.
@pytest.mark.parametrize("replace", [
    {273: Entry(273, RATIONAL, ((8, 1), (16, 1)))}, {279: Entry(279, DOUBLE, (8.0, 8.0))}, {273: Entry(273, LONG, ())},
], ids=["rational-offsets", "double-counts", "no-offset-values"])
def test_offsets_of_the_wrong_type_are_damaged(replace: dict) -> None:
    refused("damaged", geotiff(STRIPS, rows_per_strip=2, replace=replace))


@pytest.mark.parametrize("compression, limit, passes", [(1, 32, True), (1, 31, False), (8, 32, True),
                                                       (8, 31, False)],
                         ids=["raw-at-limit", "raw-over", "decoded-at-limit", "decoded-over"])
def test_chunk_size_limit(compression: int, limit: int, passes: bool) -> None:
    # Strips of 2 rows of 16 zeros: 32 bytes decoded, much less compressed.
    values = [[[0] * 16 for _ in range(4)]]
    data = geotiff(values, rows_per_strip=2, compression=compression)
    limits = settings(max_raster_chunk_bytes=limit)

    if passes:
        assert grid(data, limits) == values
    else:
        assert "max_raster_chunk_bytes" in str(refused("too_large", data, limits))


def test_compressed_chunk_over_the_limit_is_too_large() -> None:
    # Eight bytes that do not repeat compress into more than eight.
    values = [[[17, 201, 3, 88], [140, 9, 251, 66]]]
    data = geotiff(values, compression=8)

    assert opened(data).byte_counts[0] > 8
    refused("too_large", data, settings(max_raster_chunk_bytes=8))


# Step 16: the limits of a whole raster.
@pytest.mark.parametrize("spare, passes", [(0, True), (-1, False)], ids=["at-limit", "one-over"])
def test_raster_bytes_limit(spare: int, passes: bool) -> None:
    data = geotiff(TWO_BANDS)
    limits = settings(max_raster_bytes=len(data) + spare)

    if passes:
        assert opened(data, limits).bands == 2
    else:
        assert "max_raster_bytes" in str(refused("too_large", data, limits))


@pytest.mark.parametrize("limit, passes", [(24, True), (23, False)], ids=["at-limit", "one-over"])
def test_raster_pixels_limit_counts_every_band(limit: int, passes: bool) -> None:
    limits = settings(max_raster_pixels=limit)

    if passes:
        assert opened(geotiff(TWO_BANDS), limits).width == 3
    else:
        assert "max_raster_pixels" in str(refused("too_large", geotiff(TWO_BANDS), limits))


# Step 17: NoData, from GDAL_NODATA; NaN is never a value.
def kept(data: bytes) -> list:
    image = opened(data)
    return list(nodata_filter(image)([value for band in grid(data) for row in band for value in row]))


@pytest.mark.parametrize("text", ["0", " 0 ", "0.0", "-0"], ids=["plain", "spaces", "decimal", "minus-zero"])
def test_integer_nodata_is_excluded(text: str) -> None:
    data = geotiff([[[0, 5, 0], [7, 0, 9]]], bits=16, extra=(nodata(text),))

    assert opened(data).nodata == 0.0 and kept(data) == [5, 7, 9]


@pytest.mark.parametrize("text", ["1.5", "70000", "-1"], ids=["fraction", "out-of-range", "negative-on-uint"])
def test_integer_nodata_no_sample_can_hold_excludes_nothing(text: str) -> None:
    assert kept(geotiff([[[1, 2, 255]]], extra=(nodata(text),))) == [1, 2, 255]


@pytest.mark.parametrize("text", ["nan", "NaN", "-nan"], ids=["nan", "NaN", "minus-nan"])
def test_nan_nodata_excludes_nan(text: str) -> None:
    data = geotiff([[[math.nan, 1.5, -2.0]]], kind="float", bits=32, extra=(nodata(text),))

    assert math.isnan(opened(data).nodata) and kept(data) == [1.5, -2.0]


@pytest.mark.parametrize("kind, bits, values, expected", [
    ("uint", 8, [0, 255, 3], [0, 255, 3]),
    ("float", 32, [0.0, math.nan, -1.0], [0.0, -1.0]),
    ("float", 64, [math.nan, math.nan, 2.5], [2.5]),
], ids=["uint8", "float32", "float64"])
def test_without_nodata_everything_but_nan_counts(kind: str, bits: int, values: list, expected: list) -> None:
    data = geotiff([[values]], kind=kind, bits=bits)

    assert opened(data).nodata is None and kept(data) == expected


@pytest.mark.parametrize("entry", [nodata("abc"), nodata("")], ids=["text", "empty"])
def test_unreadable_nodata_is_damaged(entry: Entry) -> None:
    assert "NoData" in str(refused("damaged", geotiff(GRID, extra=(entry,))))


# Review 2 of round 012 (decision of 23.11.2026): GDAL_NODATA of another type than ASCII, or of no byte, is damaged
# by tag_values, in its message.
@pytest.mark.parametrize("entry", [Entry(42113, DOUBLE, (1.0,)), Entry(42113, BYTE, ()), Entry(42113, ASCII, b"")],
                         ids=["not-ascii", "no-byte-values", "ascii-of-no-byte"])
def test_nodata_of_another_type_or_of_no_byte_is_damaged_by_its_type_and_count(entry: Entry) -> None:
    assert "TIFF tag 42113 has type" in str(refused("damaged", geotiff(GRID, extra=(entry,))))


LOWEST_FLOAT32 = struct.unpack("<f", bytes([0xFF, 0xFF, 0x7F, 0xFF]))[0]


@pytest.mark.parametrize("text", ["-3.4028234663852886e+38", "-3.4028235e+38", "-3.40282347e+38"],
                         ids=["gdal", "short", "nine-digits"])
def test_float32_nodata_matches_after_rounding_to_float32(text: str) -> None:
    data = geotiff([[[LOWEST_FLOAT32, 0.5, LOWEST_FLOAT32]]], kind="float", bits=32, extra=(nodata(text),))

    assert kept(data) == [0.5]


def test_float32_nodata_rounds_like_the_samples() -> None:
    # 0.1 is not a float32: the samples hold the nearest float32, and so does the NoData value.
    data = geotiff([[[0.1, 0.25]]], kind="float", bits=32, extra=(nodata("0.1"),))

    assert kept(data) == [0.25]


def test_float32_nodata_beyond_float32_excludes_nothing() -> None:
    assert kept(geotiff([[[0.5, -1.0]]], kind="float", bits=32, extra=(nodata("1e39"),))) == [0.5, -1.0]


def test_float64_nodata_is_compared_as_it_is() -> None:
    assert kept(geotiff([[[0.1, 0.25]]], kind="float", bits=64, extra=(nodata("0.1"),))) == [0.25]


# Step 18: the CRS from the GeoKeys.
def test_projected_crs_with_metres() -> None:
    assert opened(geotiff(GRID, extra=projected(6316))).crs == GeoCrs(6316, "projected", 9001, 1.0, 1, "", True)


def test_geographic_crs() -> None:
    crs = opened(geotiff(GRID, extra=geokeys((1024, 0, 1, 2), (2048, 0, 1, 4326)))).crs

    assert crs == GeoCrs(4326, "geographic", None, None, 1, "", False)


def test_user_defined_projected_crs_has_no_epsg() -> None:
    crs = opened(geotiff(GRID, extra=projected(32767, 9001))).crs

    assert (crs.epsg, crs.kind, crs.unit_scale) == (None, "projected", 1.0)


def test_citation_from_geo_ascii_params() -> None:
    keys = geokeys((1024, 0, 1, 1), (3072, 0, 1, 6316), (1026, 34737, 9, 0), ascii="MGI zone|")

    assert opened(geotiff(GRID, extra=keys)).crs.citation == "MGI zone"


@pytest.mark.parametrize("extra", [
    (Entry(34735, SHORT, (1, 1, 0, 3, 1024, 0, 1, 1)),),
    geokeys((1024, 0, 1, 1), (2057, 34736, 1, 4), doubles=(1.0,)),
    geokeys((1024, 0, 1, 1), (1026, 34737, 30, 0), ascii="short|"),
    geokeys((1024, 0, 1, 1), (2057, 34736, 1, 0)),
], ids=["directory", "doubles", "ascii", "no-doubles"])
def test_truncated_geokeys_are_damaged(extra: tuple) -> None:
    refused("damaged", geotiff(GRID, extra=extra))


# Review 1 of round 012: a GeoKey tag of another type than its own is damaged, never another error.
@pytest.mark.parametrize("extra", [
    (Entry(34735, DOUBLE, (1.0, 1.0, 0.0, 1.0, 1024.0, 0.0, 1.0, 1.0)),),
    (Entry(34735, RATIONAL, ((1, 1),) * 8),),
    (geokeys((1024, 0, 1, 1), (2057, 34736, 1, 0))[0], Entry(34736, RATIONAL, ((1, 2),))),
    (*geokeys((1024, 0, 1, 1)), Entry(34737, SHORT, ())),
    (*geokeys((1024, 0, 1, 1)), Entry(34737, SHORT, (65,))),
], ids=["double-directory", "rational-directory", "rational-doubles", "ascii-of-no-shorts", "ascii-of-shorts"])
def test_geokey_tags_of_the_wrong_type_are_damaged(extra: tuple) -> None:
    assert "TIFF tag 3473" in str(refused("damaged", geotiff(GRID, extra=extra)))


# Review 2 of round 012 (decision of 23.11.2026): the GeoKey tags are read by tag_values, with the types and counts
# of GeoTIFF 1.1: the directory SHORT in fours, the parameters DOUBLE and ASCII of one value at least.
@pytest.mark.parametrize("extra, tag", [
    ((Entry(34735, SHORT, (1, 1, 0, 0, 1024, 0)),), 34735),
    ((Entry(34735, LONG, (1, 1, 0, 1, 1024, 0, 1, 1)),), 34735),
    ((geokeys((1024, 0, 1, 1), (2057, 34736, 1, 0))[0], Entry(34736, FLOAT, (1.5,))), 34736),
    ((*geokeys((1024, 0, 1, 1)), Entry(34736, DOUBLE, ())), 34736),
    ((*geokeys((1024, 0, 1, 1)), Entry(34737, ASCII, b"")), 34737),
], ids=["directory-of-six", "long-directory", "float-doubles", "no-doubles", "ascii-of-no-byte"])
def test_geokey_tags_of_a_count_or_type_geotiff_does_not_give_are_damaged(extra: tuple, tag: int) -> None:
    assert f"TIFF tag {tag} has type" in str(refused("damaged", geotiff(GRID, extra=extra)))


# Guard: without a GeoKey directory its parameters are never used, and were never checked.
def test_geokey_parameters_without_a_directory_are_not_checked() -> None:
    crs = opened(geotiff(GRID, extra=(Entry(34736, FLOAT, (1.5,)), Entry(34737, SHORT, (65,))))).crs

    assert crs == GeoCrs(None, "unknown", None, None, 1, "", False)


def test_without_geokeys_the_crs_is_unknown() -> None:
    assert opened(geotiff(GRID)).crs == GeoCrs(None, "unknown", None, None, 1, "", False)


# Step 19: the area of a pixel, only in a projected CRS with a known linear unit.
def area(extra: tuple) -> float | None:
    return pixel_area_m2(opened(geotiff(GRID, extra=extra)))


def test_pixel_area_in_metres() -> None:
    assert area(projected(6316) + scale_tiepoint(2.0, 3.0, 7500000.0, 4650000.0)) == 6.0


def test_pixel_area_in_feet() -> None:
    assert area(projected(2264, 9002) + scale_tiepoint(10.0, 10.0, 0.0, 0.0)) == pytest.approx(100 * 0.3048**2)


@pytest.mark.parametrize("keys", [
    projected(6316, None), projected(3857), projected(3395), projected(32767, 9001, (3075, 0, 1, 7)),
    geokeys((1024, 0, 1, 2), (2048, 0, 1, 4326)), (),
], ids=["projected-without-unit", "web-mercator", "world-mercator", "mercator", "geographic", "no-geokeys"])
def test_no_pixel_area_without_a_projected_crs_and_a_known_unit(keys: tuple) -> None:
    assert area(keys + scale_tiepoint(1.0, 1.0, 0.0, 0.0)) is None


def test_no_pixel_area_without_georeferencing() -> None:
    assert area(projected(6316)) is None


# Step 20: georeferencing by scale and tiepoint or by a transformation matrix.
def transform(extra: tuple) -> Affine | None:
    return opened(geotiff(GRID, extra=extra)).transform


def matrix(a: float, b: float, d: float, e: float, f: float, h: float) -> Entry:
    return Entry(34264, DOUBLE, (a, b, 0.0, d, e, f, 0.0, h, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))


def test_scale_and_tiepoint() -> None:
    found = transform(scale_tiepoint(2.0, 3.0, 500020.0, 4640060.0, i=10, j=20))

    assert found == Affine(2.0, 0.0, 500000.0, 0.0, -3.0, 4640120.0) and not found.rotated
    assert pixel_centre(found, 1, 2) == (500005.0, 4640115.5)
    assert pixel_bounds(found, 1, 2) == (500004.0, 4640114.0, 500006.0, 4640117.0)


def test_model_transformation_with_rotation() -> None:
    # Pixels of 2 x 2 turned by 90 degrees: a step along a row goes down, a step down a column goes left.
    found = transform((matrix(0.0, -2.0, 1000.0, -2.0, 0.0, 5000.0),))

    assert found == Affine(0.0, -2.0, 1000.0, -2.0, 0.0, 5000.0) and found.rotated
    assert pixel_centre(found, 0, 0) == (999.0, 4999.0) and pixel_centre(found, 1, 2) == (997.0, 4995.0)
    assert pixel_bounds(found, 1, 2) is None


def test_scale_and_tiepoint_come_before_a_transformation() -> None:
    found = transform(scale_tiepoint(1.0, 1.0, 0.0, 0.0) + (matrix(5.0, 0.0, 9.0, 0.0, -5.0, 9.0),))

    assert found == Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0)


@pytest.mark.parametrize("georeference, expected", [
    (scale_tiepoint(2.0, 2.0, 100.0, 200.0), Affine(2.0, 0.0, 99.0, 0.0, -2.0, 201.0)),
    ((matrix(0.0, -2.0, 1000.0, -2.0, 0.0, 5000.0),), Affine(0.0, -2.0, 1001.0, -2.0, 0.0, 5001.0)),
], ids=["scale-tiepoint", "transformation"])
def test_pixel_is_point_shifts_by_half_a_pixel(georeference: tuple, expected: Affine) -> None:
    keys = geokeys((1024, 0, 1, 1), (1025, 0, 1, 2), (3072, 0, 1, 6316))

    assert transform(keys + georeference) == expected


def test_several_tiepoints_without_a_scale_give_no_transform() -> None:
    tiepoints = Entry(33922, DOUBLE, (0.0, 0.0, 0.0, 100.0, 200.0, 0.0, 3.0, 2.0, 0.0, 106.0, 196.0, 0.0))

    assert transform((tiepoints,)) is None


@pytest.mark.parametrize("scale", [(0.0, 1.0), (1.0, 0.0), (math.nan, 1.0), (1.0, math.inf)],
                         ids=["zero-x", "zero-y", "nan", "inf"])
def test_an_unusable_scale_gives_no_transform(scale: tuple) -> None:
    assert transform(scale_tiepoint(*scale, 0.0, 0.0)) is None


@pytest.mark.parametrize("extra", [
    (matrix(0.0, 0.0, 1.0, 0.0, 0.0, 1.0),),
    (matrix(1.0, 0.0, math.nan, 0.0, -1.0, 0.0),),
], ids=["flat-matrix", "nan-matrix"])
def test_an_unusable_georeference_gives_no_transform(extra: tuple) -> None:
    assert transform(extra) is None


# Review 2 of round 012 (decision of 23.11.2026): a georeference tag of another type than DOUBLE, or of another
# count than GeoTIFF 1.1 gives (ModelPixelScale 3, ModelTiepoint six each, ModelTransformation 16), is damaged; it
# gave no transform before. Review 3 (decision of 23.11.2026): ModelPixelScale of 2 values is read, as GDAL reads it.
TIEPOINT = Entry(33922, DOUBLE, (0.0, 0.0, 0.0, 1.0, 1.0, 0.0))


@pytest.mark.parametrize("extra, tag", [
    ((Entry(33550, DOUBLE, (1.0,)), TIEPOINT), 33550),
    ((Entry(33550, DOUBLE, (1.0, 1.0, 0.0, 0.0)), TIEPOINT), 33550),
    ((Entry(33550, DOUBLE, (1.0, 1.0, 0.0)), Entry(33922, DOUBLE, (0.0, 0.0, 0.0, 1.0))), 33922),
    ((Entry(33550, DOUBLE, (1.0, 1.0, 0.0)), Entry(33922, DOUBLE, (0.0,) * 7)), 33922),
    ((Entry(34264, DOUBLE, (1.0, 0.0, 0.0, 0.0)),), 34264),
    ((Entry(34264, DOUBLE, (1.0,) * 17),), 34264),
    ((Entry(33550, RATIONAL, ((1, 1), (1, 1), (0, 1))), TIEPOINT), 33550),
    ((Entry(33550, FLOAT, (1.0, 1.0, 0.0)), TIEPOINT), 33550),
    ((Entry(33550, DOUBLE, (1.0, 1.0, 0.0)), Entry(33922, ASCII, "0 0 0 1 1 0")), 33922),
    ((Entry(34264, DOUBLE, ()),), 34264),
], ids=["scale-of-one", "scale-of-four", "tiepoint-of-four", "tiepoint-of-seven", "matrix-of-four",
        "matrix-of-seventeen", "rational-scale", "float-scale", "ascii-tiepoint", "no-matrix-values"])
def test_georeference_tags_of_a_count_or_type_geotiff_does_not_give_are_damaged(extra: tuple, tag: int) -> None:
    assert f"TIFF tag {tag} has type" in str(refused("damaged", geotiff(GRID, extra=extra)))


def test_a_pixel_scale_of_two_values_gives_the_transform_of_three() -> None:
    three = scale_tiepoint(2.0, 3.0, 500020.0, 4640060.0, i=10, j=20)

    found = transform((Entry(33550, DOUBLE, (2.0, 3.0)), three[1]))

    assert found == transform(three) == Affine(2.0, 0.0, 500000.0, 0.0, -3.0, 4640120.0)


# Review 3 of round 012 (decision of 23.11.2026): a tag the reader uses, of a type TIFF does not know, is damaged; it
# was skipped before, so a damaged GDAL_NODATA let its NoData value into the statistics.
@pytest.mark.parametrize("extra, replace, tag", [
    ((Entry(42113, 0, b"0\x00"),), {}, 42113), ((Entry(42113, 99, b"0\x00"),), {}, 42113),
    ((), {256: Entry(256, 99, b"\x03\x00")}, 256), ((), {273: Entry(273, 14, b"\x08\x00\x00\x00")}, 273),
    ((Entry(34735, 99, b"\x01\x00" * 8),), {}, 34735),
    ((Entry(33550, 99, b"\x00" * 24), Entry(33922, DOUBLE, (0.0,) * 6)), {}, 33550),
], ids=["nodata-of-type-0", "nodata-of-type-99", "width", "strip-offsets", "geokey-directory", "pixel-scale"])
def test_a_used_tag_of_an_unknown_type_is_damaged(extra: tuple, replace: dict, tag: int) -> None:
    error = refused("damaged", geotiff(GRID, extra=extra, replace=replace))

    assert f"TIFF tag {tag} has type " in str(error) and "(unknown)" in str(error)


# Guard: a tag of an unknown type that the reader never uses was skipped before, and still does not matter.
def test_an_unused_tag_of_an_unknown_type_does_not_matter() -> None:
    assert grid(geotiff(GRID, extra=(Entry(65000, 99, b"\x01\x02\x03\x04\x05\x06"),))) == GRID


# Step 21: the statistics of each band, without NoData.
def summary(data: bytes, limits=DEFAULTS, sink=None) -> RasterSummary:
    src = ByteSource(NAME, data)
    return summarize(src, open_raster(src, limits, NAME), limits, sink)


NINE = [[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]


def test_band_statistics_of_a_known_grid() -> None:
    assert summary(geotiff(NINE)).bands == (BandStats(1, 9, 0, 1, 9, 5.0, 45),)


def test_band_statistics_of_two_bands_with_nodata() -> None:
    data = geotiff([[[1, 0, 3], [0, 5, 6]], [[0, 0, 10], [20, 30, 40]]], kind="int", bits=16, planar=2,
                   extra=(nodata("0"),))

    assert summary(data).bands == (BandStats(1, 4, 2, 1, 6, 3.75, 15), BandStats(2, 4, 2, 10, 40, 25.0, 100))


def test_a_band_of_only_nodata_has_no_statistics() -> None:
    data = geotiff([[[1, 2], [3, 4]], [[-9, -9], [-9, -9]]], kind="int", bits=8, extra=(nodata("-9"),))

    assert summary(data).bands[1] == BandStats(2, 0, 4, None, None, None, None)


def test_float_statistics_leave_nan_out() -> None:
    data = geotiff([[[0.5, math.nan], [1.5, -1.0]]], kind="float", bits=32, compression=8, predictor=3)

    assert summary(data).bands == (BandStats(1, 3, 1, -1.0, 1.5, 1.0 / 3, 1.0),)


def test_padding_of_edge_tiles_never_enters_the_statistics() -> None:
    values = [[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]]

    for pad in (0, 255):
        assert summary(geotiff(values, tile=(4, 4), pad=pad)).bands == (BandStats(1, 15, 0, 1, 15, 8.0, 120),)


# Step 22: blocks of raster_block_pixels squared, aligned to the first pixel and not to the strips or tiles.
FIVE = [[[row * 5 + col + 1 for col in range(5)] for row in range(5)]]
BLOCKS = settings(raster_block_pixels=2)


def block(band: int, rows: tuple[int, int], cols: tuple[int, int], count: int, low: int, high: int, mean: float,
          total: int, box: tuple = (None, None, None, None)) -> BlockStats:
    return BlockStats(band, *rows, *cols, *box, count, low, high, mean, total)


def test_blocks_of_a_5_by_5_grid() -> None:
    assert summary(geotiff(FIVE), BLOCKS).blocks == (
        block(1, (1, 2), (1, 2), 4, 1, 7, 4.0, 16), block(1, (1, 2), (3, 4), 4, 3, 9, 6.0, 24),
        block(1, (1, 2), (5, 5), 2, 5, 10, 7.5, 15), block(1, (3, 4), (1, 2), 4, 11, 17, 14.0, 56),
        block(1, (3, 4), (3, 4), 4, 13, 19, 16.0, 64), block(1, (3, 4), (5, 5), 2, 15, 20, 17.5, 35),
        block(1, (5, 5), (1, 2), 2, 21, 22, 21.5, 43), block(1, (5, 5), (3, 4), 2, 23, 24, 23.5, 47),
        block(1, (5, 5), (5, 5), 1, 25, 25, 25.0, 25),
    )


@pytest.mark.parametrize("layout", [{"rows_per_strip": 1}, {"rows_per_strip": 3}, {"tile": (3, 3)},
                                    {"tile": (16, 16), "compression": 8, "predictor": 2}],
                         ids=["strips-of-1", "strips-of-3", "tiles-3", "tiles-16-deflate"])
def test_blocks_do_not_depend_on_the_layout(layout: dict) -> None:
    assert summary(geotiff(FIVE, **layout), BLOCKS) == summary(geotiff(FIVE), BLOCKS)


def test_coordinates_of_a_block() -> None:
    data = geotiff(FIVE, extra=projected(6316) + scale_tiepoint(10.0, 10.0, 500000.0, 4640000.0))

    edge = summary(data, BLOCKS).blocks[5]

    assert edge == block(1, (3, 4), (5, 5), 2, 15, 20, 17.5, 35, (500040.0, 4639960.0, 500050.0, 4639980.0))


def test_blocks_of_several_bands_and_of_nodata() -> None:
    data = geotiff([[[1, 2, 3]], [[0, 0, 7]]], extra=(nodata("0"),))

    assert summary(data, BLOCKS).blocks == (
        block(1, (1, 1), (1, 2), 2, 1, 2, 1.5, 3), block(1, (1, 1), (3, 3), 1, 3, 3, 3.0, 3),
        BlockStats(2, 1, 1, 1, 2, None, None, None, None, 0, None, None, None, None),
        block(2, (1, 1), (3, 3), 1, 7, 7, 7.0, 7),
    )


@pytest.mark.parametrize("limit, present", [(9, True), (8, False)], ids=["at-limit", "one-over"])
def test_blocks_over_the_limit_are_left_out(limit: int, present: bool) -> None:
    found = summary(geotiff(FIVE), settings(raster_block_pixels=2, max_raster_block_rows=limit))

    assert (found.blocks is not None) == present
    assert found.bands == (BandStats(1, 25, 0, 1, 25, 13.0, 325),)


# Step 23: one row per pixel that is not NoData, written in the same pass.
def pixels(data: bytes, limits=DEFAULTS) -> dict[int, tuple]:
    """The rows of raster_pixels by _row, from the pixel sink of summarize."""
    src = ByteSource(NAME, data)
    image = open_raster(src, limits, NAME)
    found: dict[int, tuple] = {}

    def sink(band: int, row0: int, col0: int, rows: int, cols: int, values) -> None:
        found.update(pixel_rows(image, band, row0, col0, rows, cols, values))

    summarize(src, image, limits, sink)
    return found


GEO = projected(6316) + scale_tiepoint(10.0, 10.0, 500000.0, 4640000.0)


def test_pixel_rows_with_values_and_coordinates() -> None:
    found = pixels(geotiff([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], tile=(16, 16), extra=GEO))

    assert sorted(found) == list(range(1, 13))
    assert found[1] == (1, 1, 1, 500005.0, 4639995.0, 500000.0, 4639990.0, 500010.0, 4640000.0, 1)
    assert found[6] == (1, 2, 3, 500025.0, 4639985.0, 500020.0, 4639980.0, 500030.0, 4639990.0, 6)
    assert found[12] == (2, 2, 3, 500025.0, 4639985.0, 500020.0, 4639980.0, 500030.0, 4639990.0, 12)


def test_pixel_rows_without_georeferencing_have_no_coordinates() -> None:
    assert pixels(geotiff([[[4, 5]]]))[2] == (1, 1, 2, None, None, None, None, None, None, 5)


def test_pixel_rows_of_a_rotated_raster_have_centres_only() -> None:
    found = pixels(geotiff([[[4, 5]]], extra=(matrix(0.0, -2.0, 1000.0, -2.0, 0.0, 5000.0),)))

    assert found[2] == (1, 1, 2, 999.0, 4997.0, None, None, None, None, 5)


def test_nodata_pixels_have_no_row() -> None:
    found = pixels(geotiff([[[1.0, -9999.0], [math.nan, 2.5]]], kind="float", bits=32, extra=(nodata("-9999"),)))

    assert found == {1: (1, 1, 1, None, None, None, None, None, None, 1.0),
                     4: (1, 2, 2, None, None, None, None, None, None, 2.5)}


def info(data: bytes, limits=DEFAULTS) -> dict:
    return dict(zip([name for name, _ in INFO_COLUMNS], info_row(opened(data, limits), limits)))


@pytest.mark.parametrize("limit, present", [(12, True), (11, False)], ids=["at-limit", "one-over"])
def test_pixel_table_only_up_to_max_raster_pixel_rows(limit: int, present: bool) -> None:
    data = geotiff([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])
    limits = settings(max_raster_pixel_rows=limit)

    found = info(data, limits)

    assert ("raster_pixels" in raster_tables(opened(data, limits), limits)) == present
    assert found["pixels_in_table"] == int(present)
    assert ("raster_pixels is left out" in found["note"]) == (not present)
    assert ("max_raster_pixel_rows 11" in found["note"]) == (not present)


# Step 24: only the first image is read; the others are counted, and a chain that loops ends.
def chained(images: int, last_next: int | None = None) -> bytes:
    builder = TiffBuilder("<")
    for image in range(images):
        geotiff_ifd(builder, [[[image + 1] * (3 - image % 2)] * 2])
    return builder.build(last_next=last_next)


def test_only_the_first_of_two_images_is_read() -> None:
    data = chained(2)
    image = opened(data)

    assert (image.width, image.ifd_count) == (3, 2)
    assert summary(data).bands == (BandStats(1, 6, 0, 1, 1, 1.0, 6),)
    assert info(data)["ifd_count"] == 2 and "Only the first of 2 images is read." in info(data)["note"]


def test_one_image_has_no_note_of_others() -> None:
    assert info(chained(1))["ifd_count"] == 1 and "Only the first" not in info(chained(1))["note"]


@pytest.mark.parametrize("images, back_to, count", [(2, 0, 2), (1, 0, 1), (3, 1, 3)],
                         ids=["back-to-the-first", "to-itself", "back-to-the-second"])
def test_a_chain_of_images_that_loops_ends(images: int, back_to: int, count: int) -> None:
    builder = TiffBuilder("<")
    offsets = [geotiff_ifd(builder, [[[1, 2]]]) for _ in range(images)]

    assert opened(builder.build(last_next=offsets[back_to])).ifd_count == count


def test_a_next_image_outside_the_file_ends_the_count() -> None:
    assert opened(chained(1, last_next=10**6)).ifd_count == 1


# Review 1 of round 012: the cap of the count is the setting max_tiff_ifds.
@pytest.mark.parametrize("images, count", [(3, 3), (4, 3)], ids=["at-limit", "one-over"])
def test_the_count_of_images_stops_at_max_tiff_ifds(images: int, count: int) -> None:
    assert opened(chained(images), settings(max_tiff_ifds=3)).ifd_count == count


# Step 25: the pieces of GEOTIFF.read: raster_info, raster_bands and raster_blocks, never one per pixel.
def pieces(data: bytes, limits=DEFAULTS) -> list[Piece]:
    return list(GEOTIFF.read(Input.from_bytes(data, NAME), limits))


def test_read_gives_info_bands_and_blocks() -> None:
    found = pieces(geotiff(FIVE, extra=GEO), BLOCKS)

    assert [piece.locator for piece in found] == [
        TableHeader("raster_info"), TableRow("raster_info", 1), TableHeader("raster_bands"),
        TableRow("raster_bands", 1), TableHeader("raster_blocks"),
        *(TableRow("raster_blocks", number) for number in range(1, 10))]
    assert found[2].text == "raster_bands header: band; count; nodata_count; min; max; mean; sum"
    assert found[3].text == "band 1: count 25, NoData 0, min 1, max 25, mean 13, sum 325"
    assert found[5].text == ("band 1, pixel rows 1-2, cols 1-2, x 500000 to 500020, y 4639980 to 4640000: "
                             "count 4, min 1, max 7, mean 4, sum 16")


def test_read_describes_the_raster() -> None:
    text = pieces(geotiff(NINE, kind="float", bits=32, compression=8, extra=GEO + (nodata("-9999"),)))[1].text

    assert text.startswith("dem.tif: 3 x 3 pixels, 1 band, data type float32, compression Deflate, NoData -9999, "
                           "CRS projected EPSG:6316, unit metre, pixel size 10 x 10, x 500000 to 500030, "
                           "y 4639970 to 4640000, pixel area 100 m2, 1 image. NoData pixels")


def test_read_of_a_raster_without_crs_or_georeferencing() -> None:
    text = pieces(geotiff([[[1, 2]], [[3, 4]]]))[1].text

    assert text.startswith("dem.tif: 2 x 1 pixels, 2 bands, data type uint8, compression none, CRS unknown, "
                           "1 image. NoData pixels")
    assert "not georeferenced" in text and "pixel_area_m2 is NULL" in text


def test_read_of_bands_and_blocks_of_only_nodata() -> None:
    found = pieces(geotiff([[[0, 0]]], extra=(nodata("0"),)))

    assert found[3].text == "band 1: count 0, NoData 2"
    assert found[5].text == "band 1, pixel rows 1-1, cols 1-2: count 0"


def test_read_leaves_out_blocks_over_the_limit() -> None:
    found = pieces(geotiff(FIVE), settings(raster_block_pixels=2, max_raster_block_rows=8))

    assert TableHeader("raster_blocks") not in [piece.locator for piece in found]
    assert "raster_blocks is left out: 9 blocks are more than max_raster_block_rows 8." in found[1].text


def test_read_splits_long_texts() -> None:
    found = pieces(geotiff(NINE), settings(max_chunk_chars=40))
    info_pieces = [piece for piece in found if piece.locator == TableRow("raster_info", 1)]

    assert len(info_pieces) > 1 and all(len(piece.text) <= 40 for piece in found)
    assert [piece.continued for piece in info_pieces] == [False] + [True] * (len(info_pieces) - 1)


def test_read_of_a_damaged_raster_fails() -> None:
    with pytest.raises(ReadError) as caught:
        pieces(geotiff(GRID, replace={279: None}))

    assert caught.value.kind == "damaged"


class Forward(io.RawIOBase):
    """A stream that reads forward only, as a member of a ZIP archive."""

    def __init__(self, data: bytes) -> None:
        self._stream = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        block = self._stream.read(len(buffer))
        buffer[:len(block)] = block
        return len(block)


@pytest.mark.parametrize("spare, passes", [(0, True), (-1, False)], ids=["at-limit", "one-over"])
def test_read_of_an_unseekable_raster_holds_at_most_max_raster_memory_bytes(spare: int, passes: bool) -> None:
    data = geotiff(NINE)
    inp = Input(NAME, len(data), lambda: Forward(data))
    limits = settings(max_raster_memory_bytes=len(data) + spare)

    if passes:
        assert len(list(GEOTIFF.read(inp, limits))) == 6
    else:
        with pytest.raises(ReadError) as caught:
            list(GEOTIFF.read(inp, limits))
        assert caught.value.kind == "too_large"


# Step 26: GEOTIFF.resolve, the same text as the pieces; a pixel decodes only its own strip or tile.
def resolve(data: bytes, locator, limits=DEFAULTS) -> str | None:
    return GEOTIFF.resolve(Input.from_bytes(data, NAME), locator, limits)


def test_resolve_gives_the_text_of_every_piece() -> None:
    data = geotiff(FIVE, extra=GEO)

    found = pieces(data, BLOCKS)

    assert all(resolve(data, piece.locator, BLOCKS) == piece.text for piece in found)


TWELVE = [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]


@pytest.mark.parametrize("planar", [1, 2], ids=["chunky", "planar"])
def test_resolve_a_pixel(planar: int) -> None:
    data = geotiff(TWELVE, rows_per_strip=1, planar=planar, extra=GEO)

    assert resolve(data, TableRow("raster_pixels", 12)) == "band 2, pixel row 2, col 3, x 500025, y 4639985: value 12"
    assert resolve(data, TableRow("raster_pixels", 2)) == "band 1, pixel row 1, col 2, x 500015, y 4639995: value 2"


def test_resolve_a_pixel_without_georeferencing() -> None:
    assert resolve(geotiff(TWELVE), TableRow("raster_pixels", 5)) == "band 1, pixel row 2, col 2: value 5"


def test_resolve_a_pixel_decodes_only_its_own_tile() -> None:
    values = [[[(row + col) % 7 for col in range(32)] for row in range(32)]]
    data = bytearray(geotiff(values, tile=(16, 16), compression=8))
    image = opened(bytes(data))
    # The other tiles no longer inflate; a pixel of the first is still found.
    for offset in image.offsets[1:]:
        data[offset:offset + 2] = bytes([0xFF, 0xFF])

    assert resolve(bytes(data), TableRow("raster_pixels", 34)) == "band 1, pixel row 2, col 2: value 2"
    with pytest.raises(ReadError):
        resolve(bytes(data), TableRow("raster_pixels", 32))


def test_resolve_headers_of_the_tables() -> None:
    data = geotiff(TWELVE)

    assert resolve(data, TableHeader("raster_pixels")) == (
        "raster_pixels header: band; px_row; px_col; x; y; x_min; y_min; x_max; y_max; value")
    assert resolve(data, TableHeader("raster_info")).startswith("raster_info header: file; width; height;")


@pytest.mark.parametrize("locator", [
    TableRow("raster_pixels", 2), TableRow("raster_pixels", 13), TableRow("raster_pixels", 0),
    TableRow("raster_bands", 3), TableRow("raster_blocks", 3), TableRow("raster_info", 2), TableRow("other", 1),
    TableHeader("other"), Line(1),
], ids=["nodata-pixel", "pixel-past-the-end", "pixel-0", "band-3", "block-3", "info-2", "unknown-table",
        "unknown-header", "other-locator"])
def test_resolve_of_no_such_place_is_none(locator) -> None:
    data = geotiff([[[1, 0, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], extra=(nodata("0"),))

    assert resolve(data, locator) is None


def test_resolve_of_tables_left_out_is_none() -> None:
    limits = settings(max_raster_pixel_rows=11, max_raster_block_rows=1)

    assert resolve(geotiff(TWELVE), TableRow("raster_pixels", 1), limits) is None
    assert resolve(geotiff(TWELVE), TableHeader("raster_pixels"), limits) is None
    assert resolve(geotiff(TWELVE), TableRow("raster_blocks", 1), limits) is None
    assert resolve(geotiff(TWELVE), TableRow("raster_bands", 2), limits) == (
        "band 2: count 6, NoData 0, min 7, max 12, mean 9.5, sum 57")


def test_resolve_cuts_a_text_at_max_chunk_chars() -> None:
    assert resolve(geotiff(TWELVE), TableRow("raster_info", 1), settings(max_chunk_chars=20)) == "dem.tif: 3 x 2 pixel"


# Guard tests added with step 27: the notes of raster_info that step 23 wrote without a test of their own.
def test_info_of_a_rotated_raster() -> None:
    found = info(geotiff([[[4, 5]]], extra=projected(6316) + (matrix(0.0, -2.0, 1000.0, -2.0, 0.0, 5000.0),)))

    assert (found["res_x"], found["res_y"], found["rotated"], found["pixel_area_m2"]) == (2.0, 2.0, 1, 4.0)
    assert (found["min_x"], found["min_y"], found["max_x"], found["max_y"]) == (998.0, 4996.0, 1000.0, 5000.0)
    assert "The raster is rotated: the bounds of a pixel are NULL." in found["note"]


def test_info_of_a_nan_nodata() -> None:
    found = info(geotiff([[[1.5, math.nan]]], kind="float", bits=32, extra=(nodata("nan"),)))

    assert found["nodata"] is None and "The NoData value is NaN." in found["note"]


# Review 1 of round 012: a Mercator raster says why it has no pixel area; the other NULL cases keep their wording.
MERCATOR_NOTE = "pixel_area_m2 is NULL: a Mercator projection does not keep areas."
OTHER_NOTE = "pixel_area_m2 is NULL: the CRS is not projected with a known linear unit"


@pytest.mark.parametrize("keys", [projected(3857), projected(3395), projected(32767, 9001, (3075, 0, 1, 7))],
                         ids=["web-mercator", "world-mercator", "ct-mercator"])
def test_info_of_a_mercator_raster_says_it_keeps_no_areas(keys: tuple) -> None:
    note = info(geotiff(GRID, extra=keys + scale_tiepoint(1.0, 1.0, 0.0, 0.0)))["note"]

    assert MERCATOR_NOTE in note and OTHER_NOTE not in note


# Guard: the other cases of a NULL pixel area keep their wording.
@pytest.mark.parametrize("extra", [projected(6316, None) + scale_tiepoint(1.0, 1.0, 0.0, 0.0), projected(3857),
                                   geokeys((1024, 0, 1, 2), (2048, 0, 1, 4326)) + scale_tiepoint(1.0, 1.0, 0.0, 0.0)],
                         ids=["projected-without-unit", "mercator-not-georeferenced", "geographic"])
def test_info_of_other_rasters_without_a_pixel_area(extra: tuple) -> None:
    note = info(geotiff(GRID, extra=extra))["note"]

    assert OTHER_NOTE in note and MERCATOR_NOTE not in note


# Step 28: a damaged raster is damaged for every locator, as the evidence check reports it.
@pytest.mark.parametrize("locator", [Line(1), TableHeader("other"), TableRow("raster_info", 1)],
                         ids=["other-locator", "unknown-table", "info"])
def test_resolve_on_a_damaged_raster_is_damaged(locator) -> None:
    with pytest.raises(ReadError) as caught:
        resolve(b"II*\x00" + bytes(8), locator)

    assert caught.value.kind == "damaged" and NAME in str(caught.value)
