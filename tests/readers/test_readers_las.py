"""The LAS reader: the header of every version, VLRs and EVLRs with the CRS, point formats 0-10, wrong counts,
statistics by class and by area, LAZ and the tables for the SQL agent (round 012, 23.11.2026). Every file is built
here with struct."""

import io
import struct

import pytest

from genai_skopje.locators import Line, TableHeader, TableRow
from genai_skopje.readers import Input, Piece, ReadError
from genai_skopje.readers.las import (HEADER_COLUMNS, LAS, CellStats, ClassStats, LasCloud, LasSummary, PointCount,
                                     Vlr, header_row, iter_points, las_crs, las_tables, open_las, point_count,
                                     read_las_header, read_vlrs, return_rows, summarize_las)
from genai_skopje.readers.tiff import ByteSource, GeoCrs
from lasfixtures import HEADER_SIZES, RECORD_LENGTHS, Point, evlr, geokey_vlrs, las, projected_vlrs, vlr, wkt_record
from readerfixtures import DEFAULTS, CountingInput, settings

NAME = "cloud.las"
THREE = [Point(100, 200, 300, 10, 1, 2, 2), Point(150, 260, 310, 20, 2, 2, 2), Point(120, 210, 330, 30, 1, 1, 5)]


def header(data: bytes, limits=DEFAULTS):
    return read_las_header(ByteSource(NAME, data), limits, NAME)


def refused(kind: str, data: bytes, limits=DEFAULTS) -> ReadError:
    with pytest.raises(ReadError) as caught:
        header(data, limits)
    assert caught.value.kind == kind and NAME in str(caught.value)
    return caught.value


# Step 29: the header of LAS 1.0 to 1.4.
def test_header_of_las_1_2() -> None:
    found = header(las(THREE, point_format=1, scale=(0.01, 0.01, 0.1), offset=(500000.0, 4640000.0, 0.0)))

    assert (found.version, found.version_minor, found.header_size, found.offset_to_points) == ("1.2", 2, 227, 227)
    assert (found.point_format, found.record_length, found.vlr_count) == (1, 28, 0)
    assert (found.points_header, found.returns_header) == (3, (2, 1, 0, 0, 0))
    assert found.scale == (0.01, 0.01, 0.1) and found.offset == (500000.0, 4640000.0, 0.0)
    assert found.bounds == pytest.approx((500001.0, 4640002.0, 30.0, 500001.5, 4640002.6, 33.0))
    assert (found.system_id, found.software, found.creation_day, found.creation_year) == (
        "SYNTHETIC", "lasfixtures", 327, 2026)
    assert (found.waveform_start, found.evlr_start, found.evlr_count) == (0, 0, 0)


def test_header_of_las_1_0() -> None:
    found = header(las(THREE, version=(1, 0)))

    assert (found.version, found.header_size, found.points_header) == ("1.0", 227, 3)


def test_header_of_las_1_3_has_the_waveform_offset() -> None:
    found = header(las(THREE, version=(1, 3), waveform_start=12345, global_encoding=2))

    assert (found.version, found.header_size, found.offset_to_points) == ("1.3", 235, 235)
    assert (found.waveform_start, found.global_encoding, found.points_header) == (12345, 2, 3)


def test_header_of_las_1_4_counts_with_64_bits() -> None:
    returns = (2**33, 7) + (0,) * 12 + (5,)
    found = header(las(THREE, version=(1, 4), point_format=6, header_count=2**33 + 12, legacy_count=0,
                       returns=returns))

    assert (found.version, found.header_size, found.offset_to_points) == ("1.4", 375, 375)
    assert (found.points_header, found.legacy_points, found.returns_header) == (2**33 + 12, 0, returns)
    assert (found.evlr_start, found.evlr_count) == (0, 0)


@pytest.mark.parametrize("version", [(1, 5), (2, 0), (0, 9)], ids=["1.5", "2.0", "0.9"])
def test_an_unknown_version_is_unsupported(version: tuple[int, int]) -> None:
    error = refused("unsupported", las(THREE, version=version, header_size=375))

    assert f"LAS version {version[0]}.{version[1]} is not supported" in str(error)


@pytest.mark.parametrize("version, size", [((1, 2), 226), ((1, 3), 234), ((1, 4), 374)], ids=["1.2", "1.3", "1.4"])
def test_a_header_smaller_than_its_version_is_damaged(version: tuple[int, int], size: int) -> None:
    refused("damaged", las(THREE, version=version, header_size=size))


def test_point_data_that_starts_inside_the_header_is_damaged() -> None:
    refused("damaged", las(THREE, offset_to_points=226))


@pytest.mark.parametrize("data", [b"", las(THREE)[:100], las(THREE, version=(1, 4))[:300], b"LASX" + bytes(400)],
                         ids=["empty", "truncated", "truncated-1.4", "no-signature"])
def test_an_empty_truncated_or_foreign_file_is_damaged(data: bytes) -> None:
    refused("damaged", data)


@pytest.mark.parametrize("spare, passes", [(0, True), (-1, False)], ids=["at-limit", "one-over"])
def test_a_file_over_max_las_bytes_is_too_large(spare: int, passes: bool) -> None:
    data = las(THREE)
    limits = settings(max_las_bytes=len(data) + spare)

    if passes:
        assert header(data, limits).points_header == 3
    else:
        assert "max_las_bytes" in str(refused("too_large", data, limits))


# Step 30: VLRs and EVLRs, and the CRS they give as GeoKeys or WKT.
def records(data: bytes, limits=DEFAULTS) -> list[Vlr]:
    src = ByteSource(NAME, data)
    return read_vlrs(src, read_las_header(src, limits, NAME), limits, NAME)


def crs(data: bytes, limits=DEFAULTS) -> GeoCrs:
    src = ByteSource(NAME, data)
    found = read_las_header(src, limits, NAME)
    return las_crs(read_vlrs(src, found, limits, NAME), found, NAME)


def vlrs_refused(kind: str, data: bytes, limits=DEFAULTS) -> ReadError:
    with pytest.raises(ReadError) as caught:
        records(data, limits)
    assert caught.value.kind == kind and NAME in str(caught.value)
    return caught.value


MGI_BALKANS_7 = (
    'PROJCS["MGI 1901 / Balkans zone 7",GEOGCS["MGI 1901",DATUM["MGI_1901",SPHEROID["Bessel 1841",6377397.155,'
    '299.1528128,AUTHORITY["EPSG","7004"]],AUTHORITY["EPSG","1031"]],PRIMEM["Greenwich",0],UNIT["degree",'
    '0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","3907"]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["latitude_of_origin",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","6316"]]')
UTM_34N = (
    'PROJCRS["ETRS89 / UTM zone 34N",BASEGEOGCRS["ETRS89",DATUM["European Terrestrial Reference System 1989",'
    'ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]],ID["EPSG",4258]],CONVERSION['
    '"UTM zone 34N",METHOD["Transverse Mercator",ID["EPSG",9807]]],CS[Cartesian,2],AXIS["easting",east],'
    'AXIS["northing",north],LENGTHUNIT["metre",1],ID["EPSG",25834]]')
FEET = ('PROJCS["Feet",GEOGCS["NAD83",DATUM["NAD83",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM['
        '"Greenwich",0],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]]],PROJECTION['
        '"Lambert_Conformal_Conic_2SP"],UNIT["foot",0.3048]]')
WGS84 = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
         'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]')
PSEUDO_MERCATOR = ('PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",'
                   '6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION['
                   '"Mercator_1SP"],UNIT["metre",1],AUTHORITY["EPSG","3857"]]')
GEOCENTRIC = ('GEOCCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
              'UNIT["metre",1]]')
WKT_BIT = 16


def test_vlrs_are_read_with_the_crs_payloads_kept() -> None:
    found = records(las(THREE, vlrs=[vlr("Other", 7, b"\x01" * 9, "anything"), *projected_vlrs(6316)]))

    assert [(item.user_id, item.record_id, item.extended) for item in found] == [
        ("Other", 7, False), ("LASF_Projection", 34735, False)]
    assert found[0].description == "anything" and found[0].data == b""
    assert len(found[1].data) == 2 * 16


def test_geokeys_give_the_epsg_code() -> None:
    found = crs(las(THREE, vlrs=projected_vlrs(6316)))

    assert (found.epsg, found.kind, found.unit_code, found.unit_scale, found.area_ok) == (
        6316, "projected", 9001, 1.0, True)


def test_geokeys_with_their_double_and_ascii_parameters() -> None:
    keys = geokey_vlrs((1024, 0, 1, 1), (3072, 0, 1, 32767), (3073, 34737, 9, 0), (3076, 0, 1, 9002),
                       (4097, 34736, 1, 0), doubles=(1.5,), ascii="Local ft|")

    found = crs(las(THREE, vlrs=keys))

    assert (found.epsg, found.kind, found.unit_scale, found.citation) == (None, "projected", 0.3048, "Local ft")


@pytest.mark.parametrize("wkt, expected", [
    (MGI_BALKANS_7, (6316, "projected", 9001, 1.0, True)),
    (UTM_34N, (25834, "projected", 9001, 1.0, True)),
    (FEET, (None, "projected", 9002, 0.3048, True)),
    (WGS84, (4326, "geographic", None, None, False)),
    (PSEUDO_MERCATOR, (3857, "projected", 9001, 1.0, False)),
    (GEOCENTRIC, (None, "unknown", None, None, False)),
], ids=["wkt1-metre", "wkt2-metre", "foot-no-outer-epsg", "geographic", "web-mercator", "geocentric"])
def test_a_wkt_vlr_gives_the_crs(wkt: str, expected: tuple) -> None:
    found = crs(las(THREE, vlrs=[wkt_record(wkt)], global_encoding=WKT_BIT))

    assert (found.epsg, found.kind, found.unit_code, found.unit_scale, found.area_ok) == expected


def test_a_wkt_in_an_unusual_unit_keeps_its_scale() -> None:
    found = crs(las(THREE, vlrs=[wkt_record(FEET.replace('"foot",0.3048', '"link",0.201168'))]))

    assert (found.kind, found.unit_code, found.unit_scale, found.area_ok) == ("projected", None, 0.201168, True)


def test_a_wkt_evlr_of_las_1_4() -> None:
    data = las(THREE, version=(1, 4), point_format=6, evlrs=[wkt_record(UTM_34N, extended=True)],
               global_encoding=WKT_BIT)

    found = records(data)

    assert [(item.record_id, item.extended) for item in found] == [(2112, True)]
    assert crs(data).epsg == 25834


@pytest.mark.parametrize("bit, epsg", [(WKT_BIT, 25834), (0, 6316)], ids=["wkt-bit", "no-wkt-bit"])
def test_with_both_the_wkt_bit_chooses(bit: int, epsg: int) -> None:
    data = las(THREE, vlrs=[*projected_vlrs(6316), wkt_record(UTM_34N)], global_encoding=bit)

    assert crs(data).epsg == epsg


def test_a_math_transform_wkt_is_not_a_crs() -> None:
    found = crs(las(THREE, vlrs=[vlr("LASF_Projection", 2111, b'PARAM_MT["Affine"]\x00')]))

    assert (found.epsg, found.kind) == (None, "unknown")


def test_no_crs_record_is_an_unknown_crs() -> None:
    assert crs(las(THREE)) == GeoCrs(None, "unknown", None, None, 1, "", False)


# Review 2 of round 012 (decision of 23.11.2026): the GeoKey records are checked as the GeoKey tags of a GeoTIFF are:
# a whole number of values, the directory in fours, the parameters of one value at least.
DIRECTORY = struct.pack("<8H", 1, 1, 0, 1, 1024, 0, 1, 1)


@pytest.mark.parametrize("records, message", [
    ([vlr("LASF_Projection", 34735, DIRECTORY + b"\x00")], "TIFF tag 34735 of type SHORT has 17 bytes"),
    ([vlr("LASF_Projection", 34735, DIRECTORY[:12])], "TIFF tag 34735 has type SHORT and 6 values"),
    ([vlr("LASF_Projection", 34735, DIRECTORY), vlr("LASF_Projection", 34736, bytes(9))],
     "TIFF tag 34736 of type DOUBLE has 9 bytes"),
    ([vlr("LASF_Projection", 34735, DIRECTORY), vlr("LASF_Projection", 34736, b"")],
     "TIFF tag 34736 has type DOUBLE and 0 values"),
    ([vlr("LASF_Projection", 34735, DIRECTORY), vlr("LASF_Projection", 34737, b"")],
     "TIFF tag 34737 has type ASCII and 0 values"),
], ids=["odd-directory", "directory-of-six", "doubles-of-nine-bytes", "no-doubles", "ascii-of-no-byte"])
def test_geokey_records_of_a_shape_or_count_geotiff_does_not_give_are_damaged(records: list, message: str) -> None:
    with pytest.raises(ReadError) as caught:
        crs(las(THREE, vlrs=records))

    assert caught.value.kind == "damaged" and str(caught.value).startswith(f"{NAME} is damaged: {message}")


def test_a_vlr_that_crosses_the_start_of_the_points_is_damaged() -> None:
    error = vlrs_refused("damaged", las(THREE, vlrs=projected_vlrs(6316), offset_to_points=227 + 54 + 10))

    assert "point data" in str(error)


def test_a_vlr_header_that_crosses_the_start_of_the_points_is_damaged() -> None:
    vlrs_refused("damaged", las(THREE, vlrs=projected_vlrs(6316), offset_to_points=227 + 40))


def test_a_vlr_that_crosses_the_end_of_the_file_is_damaged() -> None:
    data = las(vlrs=[vlr("Other", 1, bytes(10))])

    vlrs_refused("damaged", data[:-4])


@pytest.mark.parametrize("start", [10**6, None], ids=["start-outside", "payload-outside"])
def test_an_evlr_outside_the_file_is_damaged(start: int | None) -> None:
    data = las(THREE, version=(1, 4), point_format=6, evlrs=[wkt_record(UTM_34N, extended=True)],
               evlr_start=start)

    vlrs_refused("damaged", data if start else data[:-5])


@pytest.mark.parametrize("spare, passes", [(0, True), (-1, False)], ids=["at-limit", "one-over"])
def test_more_vlrs_and_evlrs_than_max_las_vlrs_are_too_large(spare: int, passes: bool) -> None:
    data = las(THREE, version=(1, 4), point_format=6, vlrs=[vlr("Other", 1, b"")] * 2,
               evlrs=[evlr("Other", 2, b"")])
    limits = settings(max_las_vlrs=3 + spare)

    if passes:
        assert len(records(data, limits)) == 3
    else:
        assert "max_las_vlrs" in str(vlrs_refused("too_large", data, limits))


@pytest.mark.parametrize("spare, passes", [(0, True), (-1, False)], ids=["at-limit", "one-over"])
def test_a_crs_payload_over_max_tiff_tag_bytes_is_too_large(spare: int, passes: bool) -> None:
    payload = UTM_34N.encode("latin-1") + b"\x00"
    data = las(THREE, vlrs=[wkt_record(UTM_34N), vlr("Other", 1, bytes(len(payload) + 50))])
    limits = settings(max_tiff_tag_bytes=len(payload) + spare)

    if passes:
        assert records(data, limits)[0].data == payload
    else:
        assert "max_tiff_tag_bytes" in str(vlrs_refused("too_large", data, limits))


# Step 31: the points of formats 0 to 10, scaled, with extra bytes skipped.
def points(data: bytes, limits=DEFAULTS) -> list[list[tuple]]:
    src = ByteSource(NAME, data)
    return list(iter_points(src, read_las_header(src, limits, NAME), limits, NAME))


SCALE, OFFSET = (0.01, 0.01, 0.001), (500000.0, 4640000.0, 100.0)
LEGACY = [Point(12345, -6789, 4321, 65535, 3, 5, 21), Point(-1, 2**31 - 1, -2**31, 0, 7, 7, 31)]
EXTENDED = [Point(12345, -6789, 4321, 65535, 12, 15, 200), Point(-1, 2**31 - 1, -2**31, 0, 1, 1, 255)]


def scaled(point: Point) -> tuple:
    return (point.x * SCALE[0] + OFFSET[0], point.y * SCALE[1] + OFFSET[1], point.z * SCALE[2] + OFFSET[2],
            point.intensity, point.return_number, point.number_of_returns, point.classification)


@pytest.mark.parametrize("point_format", range(11))
@pytest.mark.parametrize("extra", [0, 5], ids=["exact", "extra-bytes"])
def test_every_point_format_gives_its_fields(point_format: int, extra: int) -> None:
    given = LEGACY if point_format <= 5 else EXTENDED
    data = las(given, version=(1, 4), point_format=point_format, scale=SCALE, offset=OFFSET,
               record_length=RECORD_LENGTHS[point_format] + extra)

    assert points(data) == [[scaled(point) for point in given]]


def test_points_come_in_batches_of_las_batch_points() -> None:
    batches = points(las(THREE), settings(las_batch_points=2))

    assert [len(batch) for batch in batches] == [2, 1]


def test_no_points_give_no_batch() -> None:
    assert points(las()) == []


@pytest.mark.parametrize("point_format", [0, 6, 10])
def test_a_record_shorter_than_its_format_is_damaged(point_format: int) -> None:
    error = refused("damaged", las(EXTENDED, version=(1, 4), point_format=point_format,
                                   record_length=RECORD_LENGTHS[point_format] - 1))

    assert f"point format {point_format}" in str(error)


@pytest.mark.parametrize("point_format", [11, 63])
def test_a_point_format_above_10_is_unsupported(point_format: int) -> None:
    error = refused("unsupported", las(version=(1, 4), point_format=0, format_byte=point_format))

    assert f"LAS point format {point_format} is not supported" in str(error)


# Step 32: the points the file holds are read, whatever the header says, with a warning when they differ.
def counted(data: bytes, limits=DEFAULTS) -> PointCount:
    src = ByteSource(NAME, data)
    return point_count(src, read_las_header(src, limits, NAME), limits, NAME)


def all_points(data: bytes, limits=DEFAULTS) -> list[tuple]:
    return [point for batch in points(data, limits) for point in batch]


def test_a_header_with_the_right_count_has_no_warning() -> None:
    assert counted(las(THREE)) == PointCount(3, None)


@pytest.mark.parametrize("says", [5, 1, 0], ids=["more", "fewer", "none"])
def test_the_points_the_file_holds_are_read_whatever_the_header_says(says: int) -> None:
    data = las(THREE, header_count=says)

    assert counted(data) == PointCount(3, f"The header says {says} points, the file holds 3; all 3 are read.")
    assert [point[2] for point in all_points(data)] == pytest.approx([3.0, 3.1, 3.3])


def test_las_1_4_points_end_at_the_first_evlr() -> None:
    data = las(THREE, version=(1, 4), point_format=6, header_count=1, evlrs=[evlr("Other", 1, bytes(31))])

    assert counted(data) == PointCount(3, "The header says 1 points, the file holds 3; all 3 are read.")
    assert len(all_points(data)) == 3


@pytest.mark.parametrize("version", [(1, 3), (1, 4)])
def test_internal_waveform_data_after_the_points_is_not_points(version: tuple[int, int]) -> None:
    waveform = bytes(45)
    start = HEADER_SIZES[version[1]] + 3 * RECORD_LENGTHS[4]

    found = counted(las(THREE, version=version, point_format=4, global_encoding=2, waveform_start=start,
                        tail=waveform))

    assert found == PointCount(3, None)


def test_external_waveform_data_does_not_end_the_points() -> None:
    start = HEADER_SIZES[3] + 3 * RECORD_LENGTHS[4]

    found = counted(las(THREE, version=(1, 3), point_format=4, waveform_start=start, tail=bytes(5)))

    assert found == PointCount(3, "5 trailing bytes are not a whole point record and are left out.")


def test_a_partial_last_record_is_left_out() -> None:
    data = las(THREE, header_count=4, tail=bytes(19))

    assert counted(data) == PointCount(3, "The header says 4 points, the file holds 3; all 3 are read. 19 trailing "
                                          "bytes are not a whole point record and are left out.")
    assert len(all_points(data)) == 3


def test_point_data_that_starts_after_the_end_of_the_file_is_damaged() -> None:
    data = las(offset_to_points=400)

    with pytest.raises(ReadError) as caught:
        counted(data[:300])

    assert caught.value.kind == "damaged" and NAME in str(caught.value)


@pytest.mark.parametrize("limit, passes", [(3, True), (2, False)], ids=["at-limit", "one-over"])
def test_more_points_than_max_las_points_are_too_large(limit: int, passes: bool) -> None:
    data = las(THREE, header_count=1)
    limits = settings(max_las_points=limit)

    if passes:
        assert counted(data, limits).read == 3
    else:
        with pytest.raises(ReadError) as caught:
            points(data, limits)
        assert caught.value.kind == "too_large" and "max_las_points 2" in str(caught.value)


# Step 33: statistics by class and return in one pass, then by class in the cells of a grid.
def summary(data: bytes, limits=DEFAULTS, sink=None) -> LasSummary:
    src = ByteSource(NAME, data)
    return summarize_las(src, read_las_header(src, limits, NAME), limits, NAME, sink)


EXACT = dict(scale=(0.5, 0.5, 0.25), offset=(1000.0, 2000.0, 10.0))
CLOUD = [Point(0, 0, 4, 100, 1, 2, 2), Point(20, 8, 8, 200, 2, 2, 2), Point(10, 2, 0, 300, 1, 1, 2),
         Point(4, 20, 40, 50, 1, 3, 6), Point(16, 16, 20, 70, 3, 3, 6)]


def test_statistics_by_class_are_exact() -> None:
    found = summary(las(CLOUD, **EXACT))

    assert found.points_read == 5 and found.warning is None
    assert found.bounds == (1000.0, 2000.0, 10.0, 1010.0, 2010.0, 20.0)
    assert found.classes == (
        ClassStats(2, 3, 10.0, 12.0, 11.0, 200.0, 1000.0, 2000.0, 1010.0, 2004.0),
        ClassStats(6, 2, 15.0, 20.0, 17.5, 60.0, 1002.0, 2008.0, 1008.0, 2010.0))


def test_returns_are_counted_as_read() -> None:
    assert summary(las(CLOUD, **EXACT)).returns == ((1, 3), (2, 1), (3, 1))


def test_grid_cells_hold_their_points_by_class() -> None:
    found = summary(las(CLOUD, **EXACT), settings(las_grid_cells=2))

    assert found.grid == (
        CellStats(1, 1, 1000.0, 2000.0, 1005.0, 2005.0, 2, 1, 11.0, 11.0, 11.0),
        CellStats(1, 2, 1005.0, 2000.0, 1010.0, 2005.0, 2, 2, 10.0, 12.0, 11.0),
        CellStats(2, 1, 1000.0, 2005.0, 1005.0, 2010.0, 6, 1, 20.0, 20.0, 20.0),
        CellStats(2, 2, 1005.0, 2005.0, 1010.0, 2010.0, 6, 1, 15.0, 15.0, 15.0))


def test_the_grid_counts_add_up_to_the_points_read() -> None:
    cloud = [Point(x * 7 % 101, x * 13 % 97, x % 50, x % 300, 1, 1, x % 4) for x in range(500)]

    found = summary(las(cloud))

    assert sum(cell.count for cell in found.grid) == 500 == sum(item.count for item in found.classes)
    assert max(cell.cell_row for cell in found.grid) == max(cell.cell_col for cell in found.grid) == 32


def test_points_on_the_largest_edge_fall_in_the_last_cell() -> None:
    found = summary(las([Point(0, 0, 0), Point(10, 10, 0)], **EXACT), settings(las_grid_cells=4))

    assert [(cell.cell_row, cell.cell_col, cell.x_max, cell.y_max) for cell in found.grid] == [
        (1, 1, 1001.25, 2001.25), (4, 4, 1005.0, 2005.0)]


def test_one_place_is_one_cell() -> None:
    found = summary(las([Point(3, 3, 1), Point(3, 3, 2)], **EXACT))

    assert [(cell.cell_row, cell.cell_col, cell.count, cell.x_min, cell.x_max) for cell in found.grid] == [
        (1, 1, 2, 1001.5, 1001.5)]


def test_a_negative_scale_keeps_the_cells_in_coordinate_order() -> None:
    found = summary(las([Point(0, 0, 0), Point(10, 10, 0, classification=3)], scale=(-0.5, -0.5, 0.25),
                        offset=(1000.0, 2000.0, 0.0)), settings(las_grid_cells=2))

    assert found.bounds == (995.0, 1995.0, 0.0, 1000.0, 2000.0, 0.0)
    assert [(cell.cell_row, cell.cell_col, cell.classification, cell.x_min) for cell in found.grid] == [
        (1, 1, 3, 995.0), (2, 2, 1, 997.5)]
    assert (found.classes[0].min_x, found.classes[0].max_x) == (1000.0, 1000.0)


def test_small_batches_give_the_same_summary() -> None:
    cloud = [Point(x * 37 % 1000, x * 91 % 1000, x * 7 % 333, x % 999, x % 5 + 1, 5, x % 9) for x in range(300)]
    data = las(cloud, scale=(0.001, 0.001, 0.001), offset=(500000.123, 4640000.456, 0.789))

    assert summary(data, settings(las_batch_points=2)) == summary(data)


def test_an_empty_cloud_has_no_statistics() -> None:
    found = summary(las())

    assert (found.points_read, found.bounds, found.classes, found.returns, found.grid) == (0, None, (), (), ())


def test_the_sink_sees_every_batch_of_points_in_the_same_pass() -> None:
    seen = []

    summary(las(CLOUD, **EXACT), settings(las_batch_points=2), lambda first, batch: seen.append((first, batch)))

    assert [(first, len(batch)) for first, batch in seen] == [(0, 2), (2, 2), (4, 1)]
    assert seen[2][1] == [(1008.0, 2008.0, 15.0, 70, 3, 3, 6)]


# Step 34: the row of las_header, and las_points only up to max_las_point_rows.
def cloud(data: bytes, limits=DEFAULTS) -> LasCloud:
    return open_las(ByteSource(NAME, data), limits, NAME)


def header_values(data: bytes, limits=DEFAULTS) -> dict:
    return dict(zip([name for name, _ in HEADER_COLUMNS], header_row(cloud(data, limits), limits)))


def test_the_header_row_holds_the_header_the_crs_and_the_points_read() -> None:
    data = las(CLOUD, version=(1, 4), point_format=6, header_count=7, vlrs=projected_vlrs(6316), **EXACT)

    found = header_values(data)

    assert found == {
        "file": NAME, "version": "1.4", "point_format": 6, "record_length": 30, "points_header": 7,
        "points_read": 5, "scale_x": 0.5, "scale_y": 0.5, "scale_z": 0.25, "offset_x": 1000.0, "offset_y": 2000.0,
        "offset_z": 10.0, "min_x": 1000.0, "min_y": 2000.0, "min_z": 10.0, "max_x": 1010.0, "max_y": 2010.0,
        "max_z": 20.0, "epsg": 6316, "crs_kind": "projected", "unit": "metre", "compressed": 0,
        "points_readable": 1, "system_id": "SYNTHETIC", "software": "lasfixtures", "creation_year": 2026,
        "creation_day": 327, "warning": "The header says 7 points, the file holds 5; all 5 are read.",
        "note": found["note"]}
    assert found["note"].startswith("min_x to max_z are the extent the header gives;")


@pytest.mark.parametrize("vlrs, unit", [
    ([], None), (projected_vlrs(6316, 9002), "foot"), (projected_vlrs(6316, 9099), "EPSG unit 9099"),
    ([wkt_record(FEET.replace('"foot",0.3048', '"link",0.201168'))], "0.201168 m"),
], ids=["no-crs", "foot", "unknown-code", "wkt-scale"])
def test_the_unit_of_the_header_row(vlrs: list[bytes], unit: str | None) -> None:
    assert header_values(las(THREE, vlrs=vlrs))["unit"] == unit


@pytest.mark.parametrize("limit, present", [(3, True), (2, False)], ids=["at-limit", "one-over"])
def test_the_point_table_only_up_to_max_las_point_rows(limit: int, present: bool) -> None:
    data = las(THREE)
    limits = settings(max_las_point_rows=limit)

    note = header_values(data, limits)["note"]

    assert las_tables(cloud(data, limits), limits) == (
        "las_header", "las_returns", "las_classes", "las_grid", *(("las_points",) if present else ()))
    assert ("las_points is left out: 3 points are more than max_las_point_rows 2." in note) == (not present)


# Step 35: LAZ: the header and its CRS are read, the compressed points are not.
LAZ_MESSAGE = f"{NAME}: compressed LAZ point data cannot be read"
LAZ_CASES = [dict(point_format=6, format_byte=128 | 6), dict(point_format=1, format_byte=64 | 1),
             dict(point_format=6, vlrs=[vlr("laszip encoded", 22204, bytes(34))])]
LAZ_IDS = ["bit-7", "bit-6", "laszip-vlr"]


def laz(case: dict) -> bytes:
    options = dict(case)
    options["vlrs"] = options.get("vlrs", []) + projected_vlrs(6316)
    return las(THREE, version=(1, 4), **options)


@pytest.mark.parametrize("case", LAZ_CASES, ids=LAZ_IDS)
def test_laz_is_recognised_with_its_real_point_format(case: dict) -> None:
    found = cloud(laz(case))

    assert found.header.compressed and found.header.point_format == case["point_format"]
    assert found.count is None and found.crs.epsg == 6316


def test_a_las_file_is_not_compressed() -> None:
    found = cloud(las(THREE))

    assert not found.header.compressed and found.count == PointCount(3, None)


@pytest.mark.parametrize("case", LAZ_CASES, ids=LAZ_IDS)
def test_the_header_row_of_laz(case: dict) -> None:
    found = header_values(laz(case))

    assert (found["compressed"], found["points_readable"], found["points_read"], found["warning"]) == (1, 0, None,
                                                                                                       None)
    assert (found["points_header"], found["epsg"], found["point_format"]) == (3, 6316, case["point_format"])
    assert "Compressed LAZ point data cannot be read" in found["note"]
    assert "las_points is left out" not in found["note"]


def test_laz_has_only_the_header_and_returns_tables() -> None:
    assert las_tables(cloud(laz(LAZ_CASES[0])), DEFAULTS) == ("las_header", "las_returns")


def test_the_returns_of_laz_come_from_the_header() -> None:
    assert return_rows(cloud(laz(LAZ_CASES[0])), None) == [(1, (1, 2, None)), (2, (2, 1, None))]


def test_the_returns_of_las_are_counted_and_compared() -> None:
    data = las(THREE + [Point(1, 1, 1, 0, 0, 0, 1)], returns=(2, 1, 0, 0, 4))
    found = cloud(data)

    rows = return_rows(found, summary(data))

    assert rows == [(1, (0, None, 1)), (2, (1, 2, 2)), (3, (2, 1, 1)), (4, (5, 4, 0))]


@pytest.mark.parametrize("read", ["iter_points", "summarize_las"])
def test_the_points_of_laz_cannot_be_read(read: str) -> None:
    src = ByteSource(NAME, laz(LAZ_CASES[2]))
    found = open_las(src, DEFAULTS, NAME)

    with pytest.raises(ReadError) as caught:
        if read == "iter_points":
            list(iter_points(src, found.header, DEFAULTS, NAME))
        else:
            summarize_las(src, found.header, DEFAULTS, NAME)

    assert caught.value.kind == "unsupported" and str(caught.value) == LAZ_MESSAGE


# Step 36: the pieces of LAS.read, and LAS.resolve of every table; a point is read from its own record.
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


def pieces(data: bytes, limits=DEFAULTS) -> list[Piece]:
    return list(LAS.read(Input.from_bytes(data, NAME), limits))


def resolve(data: bytes, locator, limits=DEFAULTS) -> str | None:
    return LAS.resolve(Input.from_bytes(data, NAME), locator, limits)


GRID2 = settings(las_grid_cells=2)
EXACT_CLOUD = las(CLOUD, vlrs=projected_vlrs(6316), **EXACT)


def test_read_gives_header_returns_classes_and_grid() -> None:
    found = pieces(EXACT_CLOUD, GRID2)

    assert [piece.locator for piece in found] == [
        TableHeader("las_header"), TableRow("las_header", 1),
        TableHeader("las_returns"), *(TableRow("las_returns", number) for number in (1, 2, 3)),
        TableHeader("las_classes"), TableRow("las_classes", 1), TableRow("las_classes", 2),
        TableHeader("las_grid"), *(TableRow("las_grid", number) for number in (1, 2, 3, 4))]
    assert found[2].text == "las_returns header: return_number; count_header; count_read"
    assert found[3].text == "return 1: 3 in the header, 3 read"
    assert found[7].text == ("class 2: count 3, z 10 to 12, mean z 11, mean intensity 200, x 1000 to 1010, "
                             "y 2000 to 2004")
    assert found[11].text == ("cell row 1, col 2, x 1005 to 1010, y 2000 to 2005, class 2: count 2, z 10 to 12, "
                              "mean z 11")


def test_read_describes_the_cloud() -> None:
    text = pieces(las(CLOUD, vlrs=projected_vlrs(6316), header_count=6, **EXACT))[1].text

    assert text.startswith("cloud.las: LAS 1.2, point format 0, records of 20 bytes, 6 points in the header, 5 "
                           "read, CRS projected EPSG:6316, unit metre, x 1000 to 1010, y 2000 to 2010, z 10 to 20, "
                           "scale 0.5 0.5 0.25, offset 1000 2000 10, system SYNTHETIC, software lasfixtures, "
                           "created 2026 day 327. Warning: The header says 6 points, the file holds 5; all 5 are "
                           "read. min_x to max_z")


def test_read_describes_a_cloud_without_crs_names_or_date() -> None:
    text = pieces(las(THREE, system_id="", software="", creation=(0, 0)))[1].text

    assert text.startswith("cloud.las: LAS 1.2, point format 0, records of 20 bytes, 3 points in the header, 3 "
                           "read, CRS unknown, x ")
    assert "system" not in text and "created" not in text and "Warning" not in text


def test_read_of_laz_gives_the_header_and_the_returns_only() -> None:
    found = pieces(laz(LAZ_CASES[0]))

    assert [piece.locator for piece in found] == [
        TableHeader("las_header"), TableRow("las_header", 1), TableHeader("las_returns"),
        TableRow("las_returns", 1), TableRow("las_returns", 2)]
    assert "3 points in the header, compressed (LAZ)," in found[1].text
    assert found[3].text == "return 1: 2 in the header"


def test_a_return_the_header_does_not_count() -> None:
    found = pieces(las([Point(1, 1, 1, 0, 0, 0, 1)], returns=(0,) * 5))

    assert found[3].text == "return 0: not counted in the header, 1 read"


def test_read_splits_long_texts() -> None:
    found = pieces(EXACT_CLOUD, settings(max_chunk_chars=40))
    header_pieces = [piece for piece in found if piece.locator == TableRow("las_header", 1)]

    assert len(header_pieces) > 1 and all(len(piece.text) <= 40 for piece in found)
    assert [piece.continued for piece in header_pieces] == [False] + [True] * (len(header_pieces) - 1)


def test_read_of_a_damaged_cloud_fails() -> None:
    with pytest.raises(ReadError) as caught:
        pieces(las(THREE)[:200])

    assert caught.value.kind == "damaged"


@pytest.mark.parametrize("spare, passes", [(0, True), (-1, False)], ids=["at-limit", "one-over"])
def test_read_of_an_unseekable_cloud_holds_at_most_max_raster_memory_bytes(spare: int, passes: bool) -> None:
    data = las(THREE)
    inp = Input(NAME, len(data), lambda: Forward(data))
    limits = settings(max_raster_memory_bytes=len(data) + spare)

    if passes:
        assert len(list(LAS.read(inp, limits))) == 12
    else:
        with pytest.raises(ReadError) as caught:
            list(LAS.read(inp, limits))
        assert caught.value.kind == "too_large"


def test_resolve_gives_the_text_of_every_piece() -> None:
    assert all(resolve(EXACT_CLOUD, piece.locator, GRID2) == piece.text for piece in pieces(EXACT_CLOUD, GRID2))


def test_resolve_gives_the_text_of_every_piece_of_laz() -> None:
    data = laz(LAZ_CASES[1])

    assert all(resolve(data, piece.locator) == piece.text for piece in pieces(data))


def test_resolve_a_point() -> None:
    assert resolve(EXACT_CLOUD, TableRow("las_points", 4)) == (
        "point 4: x 1002, y 2010, z 20, intensity 50, return 1 of 3, class 6")
    assert resolve(EXACT_CLOUD, TableHeader("las_points")) == (
        "las_points header: x; y; z; intensity; return_number; number_of_returns; classification")


def test_resolve_a_point_reads_only_its_own_record() -> None:
    cloud_points = [Point(x, x, x, x % 100, 1, 1, 2) for x in range(2000)]
    data = las(cloud_points)
    inp = CountingInput(data, NAME)

    assert LAS.resolve(inp, TableRow("las_points", 1500), DEFAULTS) == (
        "point 1500: x 14.99, y 14.99, z 14.99, intensity 99, return 1 of 1, class 2")
    assert inp.read_bytes < 1000 < len(data)


@pytest.mark.parametrize("locator", [
    TableRow("las_points", 0), TableRow("las_points", 6), TableRow("las_header", 2), TableRow("las_returns", 4),
    TableRow("las_classes", 3), TableRow("las_grid", 5), TableRow("other", 1), TableHeader("other"), Line(1),
], ids=["point-0", "point-past-the-end", "header-2", "return-4", "class-3", "cell-5", "unknown-table",
        "unknown-header", "other-locator"])
def test_resolve_of_no_such_place_is_none(locator) -> None:
    assert resolve(EXACT_CLOUD, locator, GRID2) is None


def test_resolve_of_the_point_table_left_out_is_none() -> None:
    limits = settings(max_las_point_rows=4)

    assert resolve(EXACT_CLOUD, TableRow("las_points", 1), limits) is None
    assert resolve(EXACT_CLOUD, TableHeader("las_points"), limits) is None


def test_resolve_of_a_point_of_laz_is_unsupported() -> None:
    data = laz(LAZ_CASES[0])

    with pytest.raises(ReadError) as caught:
        resolve(data, TableRow("las_points", 1))

    assert caught.value.kind == "unsupported" and str(caught.value) == LAZ_MESSAGE
    assert resolve(data, TableRow("las_classes", 1)) is None and resolve(data, TableHeader("las_grid")) is None


def test_resolve_cuts_a_text_at_max_chunk_chars() -> None:
    assert resolve(EXACT_CLOUD, TableRow("las_header", 1), settings(max_chunk_chars=20)) == "cloud.las: LAS 1.2, "


@pytest.mark.parametrize("locator", [Line(1), TableRow("las_header", 1)], ids=["other-locator", "header"])
def test_resolve_on_a_damaged_cloud_is_damaged(locator) -> None:
    with pytest.raises(ReadError) as caught:
        resolve(b"LASF" + bytes(8), locator)

    assert caught.value.kind == "damaged" and NAME in str(caught.value)
