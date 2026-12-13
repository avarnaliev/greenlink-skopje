"""The JPEG reader: the markers up to the scan, the frame header, EXIF from APP1 and the one table of image metadata
(round 012, 23.11.2026). Only metadata is read; no image is decoded. Every file is built here with struct."""

import struct

import pytest

from genai_skopje.locators import Line, TableHeader, TableRow
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.jpeg import JPEG, read_jpeg_meta
from genai_skopje.readers.tiff import ByteSource
from jpegfixtures import (ALT, ALT_REF, BASELINE, DATETIME, DATETIME_ORIGINAL, EXIF_IFD, GPS_IFD, LAT, LAT_REF, LON,
                          LON_REF, MAKE, MODEL, ORIENTATION, PROGRESSIVE, SOI, app1_exif, app1_xmp, camera, dms, dqt,
                          exif, jfif, jpeg, segment, sof, sos)
from readerfixtures import DEFAULTS, CountingInput, settings
from readers.tifffixtures import ASCII, BYTE, LONG, RATIONAL, SHORT, Entry

NAME = "photo.jpg"


def meta(data: bytes, limits=DEFAULTS):
    return read_jpeg_meta(ByteSource(NAME, data), limits, NAME)


def refused(kind: str, data: bytes, limits=DEFAULTS) -> ReadError:
    with pytest.raises(ReadError) as caught:
        meta(data, limits)
    assert caught.value.kind == kind and NAME in str(caught.value)
    return caught.value


# Step 44: the markers up to the scan and the frame header.
def test_a_baseline_frame_gives_its_size_components_and_precision() -> None:
    found = meta(jpeg(jfif(), dqt(), frame=sof(width=4000, height=3000, components=3, bits=8)))

    assert (found.width, found.height, found.components, found.bits, found.process) == (
        4000, 3000, 3, 8, "baseline")


@pytest.mark.parametrize("code, process", [
    (0xC1, "extended sequential"), (0xC2, "progressive"), (0xC3, "lossless"), (0xC5, "differential sequential"),
    (0xC6, "differential progressive"), (0xC7, "differential lossless"), (0xC9, "extended sequential, arithmetic"),
    (0xCA, "progressive, arithmetic"), (0xCB, "lossless, arithmetic"),
    (0xCD, "differential sequential, arithmetic"), (0xCE, "differential progressive, arithmetic"),
    (0xCF, "differential lossless, arithmetic")])
def test_every_kind_of_frame_names_its_process(code: int, process: str) -> None:
    found = meta(jpeg(frame=sof(width=17, height=9, components=1, bits=12, code=code), scan=sos(1)))

    assert (found.width, found.height, found.components, found.bits, found.process) == (17, 9, 1, 12, process)


@pytest.mark.parametrize("code", [0xC4, 0xC8, 0xCC], ids=["DHT", "JPG", "DAC"])
def test_markers_among_the_frame_codes_that_are_no_frame_are_skipped(code: int) -> None:
    lookalike = segment(code, struct.pack(">BHHB", 8, 1, 2, 1) + b"\x01\x11\x00")

    found = meta(jpeg(lookalike, frame=sof(width=64, height=32, code=PROGRESSIVE)))

    assert (found.width, found.height, found.process) == (64, 32, "progressive")


def test_only_the_first_frame_counts() -> None:
    found = meta(jpeg(sof(width=10, height=20), frame=sof(width=30, height=40, code=PROGRESSIVE)))

    assert (found.width, found.height, found.process) == (10, 20, "baseline")


def test_fill_bytes_and_standalone_markers_are_skipped() -> None:
    data = (SOI + b"\xff\xff" + jfif() + b"\xff\x01\xff\xd0\xff\xff\xd7" + b"\xff" + dqt() + sof(width=8, height=8)
            + sos())

    found = meta(data)

    assert (found.width, found.height, found.process) == (8, 8, "baseline")


def test_a_height_of_zero_is_defined_later_and_unknown() -> None:
    found = meta(jpeg(frame=sof(width=100, height=0)))

    assert (found.width, found.height) == (100, None)


@pytest.mark.parametrize("data", [b"", b"\xff", b"\x00\xd8" + jfif(), jpeg()[2:], b"\xff\xd9" + sof() + sos()],
                         ids=["empty", "one-byte", "no-ff", "no-soi", "eoi-first"])
def test_a_file_without_a_start_of_image_is_damaged(data: bytes) -> None:
    refused("damaged", data)


def test_a_scan_without_a_frame_header_before_it_is_damaged() -> None:
    error = refused("damaged", SOI + jfif() + sos() + sof())

    assert "no SOF before SOS" in str(error)


@pytest.mark.parametrize("length", [0, 1], ids=["zero", "one"])
def test_a_marker_length_below_two_is_damaged(length: int) -> None:
    error = refused("damaged", SOI + segment(0xE0, b"", length=length) + sof() + sos())

    assert "bad marker length" in str(error)


def test_a_marker_length_past_the_end_of_the_file_is_damaged() -> None:
    data = SOI + jfif() + segment(0xE2, b"profile", length=200)

    error = refused("damaged", data)

    assert "bad marker length" in str(error)


def test_a_marker_length_that_ends_exactly_at_the_end_of_the_file_is_read() -> None:
    error = refused("damaged", SOI + jfif() + segment(0xE2, b"profile"))

    assert "bad marker length" not in str(error) and "before its scan" in str(error)


def test_a_frame_header_too_short_for_its_size_is_damaged() -> None:
    error = refused("damaged", SOI + segment(BASELINE, b"\x08\x00\x10\x00") + sos())

    assert "SOF" in str(error)


@pytest.mark.parametrize("data", [
    SOI + jfif() + sof() + b"\xff\xd9", SOI + jfif() + sof(), SOI + jfif() + sof() + b"\xff",
    SOI + jfif() + sof() + b"\xff\xff", SOI + b"\xff\xe0\x00"],
    ids=["eoi", "end-of-data", "end-after-ff", "end-in-fill", "end-in-length"])
def test_the_end_of_the_image_or_of_the_data_before_the_scan_is_damaged(data: bytes) -> None:
    error = refused("damaged", data)

    assert "before its scan" in str(error)


def test_a_byte_that_is_no_marker_where_a_marker_must_start_is_damaged() -> None:
    error = refused("damaged", SOI + jfif() + b"\x00" + sof() + sos())

    assert "no marker" in str(error)


@pytest.mark.parametrize("spare, passes", [(0, True), (-1, False)], ids=["sos-at-the-limit", "one-byte-beyond"])
def test_a_scan_beyond_max_image_header_bytes_is_too_large(spare: int, passes: bool) -> None:
    data = jpeg(jfif(), dqt())
    limits = settings(max_image_header_bytes=data.index(b"\xff\xda") + 2 + spare)

    if passes:
        assert meta(data, limits).width == 640
    else:
        error = refused("too_large", data, limits)
        assert "max_image_header_bytes" in str(error)


def test_a_segment_that_crosses_max_image_header_bytes_is_too_large_though_the_file_holds_it() -> None:
    data = SOI + dqt() + jfif() + sof() + sos()
    limits = settings(max_image_header_bytes=len(SOI) + len(dqt()) - 1)

    error = refused("too_large", data, limits)

    assert "bad marker length" not in str(error)


# Step 45: EXIF in APP1. A damaged EXIF leaves the frame header as it is (the owner's decision of 23.11.2026).
NONE_OF_EXIF = dict(has_exif=False, datetime_original=None, datetime=None, make=None, model=None, orientation=None,
                    gps_lat=None, gps_lon=None, gps_alt_m=None)
LAT_DEG, LON_DEG = 41 + 59 / 60 + 46.8 / 3600, 21 + 25 / 60 + 51.6 / 3600


def exif_fields(found) -> dict:
    return {key: getattr(found, key) for key in NONE_OF_EXIF}


def gps(entries: list[Entry]):
    return meta(jpeg(app1_exif(exif(gps=entries))))


def position(lat_ref: str = "N", lon_ref: str = "E", lat=dms(41, 59, (468, 10)),
             lon=dms(21, 25, (516, 10))) -> list[Entry]:
    return [Entry(LAT_REF, ASCII, lat_ref), Entry(LAT, RATIONAL, lat), Entry(LON_REF, ASCII, lon_ref),
            Entry(LON, RATIONAL, lon)]


@pytest.mark.parametrize("order", ["<", ">"], ids=["little-endian", "big-endian"])
def test_exif_gives_the_camera_the_dates_and_the_orientation(order: str) -> None:
    found = meta(jpeg(jfif(), app1_exif(camera(order)), frame=sof(width=4000, height=3000)))

    assert (found.width, found.height, found.has_exif, found.exif_note) == (4000, 3000, True, None)
    assert (found.make, found.model, found.orientation) == ("Camera Maker", "Model 7", 6)
    assert (found.datetime_original, found.datetime) == ("2026-05-01 18:30:12", "2026-05-02 09:15:00")


def test_gps_in_degrees_minutes_and_seconds_becomes_decimal_degrees() -> None:
    found = meta(jpeg(app1_exif(camera(">"))))

    assert (found.gps_lat, found.gps_lon) == pytest.approx((LAT_DEG, LON_DEG))
    assert found.gps_alt_m == 240.5


def test_south_and_west_are_negative() -> None:
    found = gps(position("S", "W"))

    assert (found.gps_lat, found.gps_lon) == pytest.approx((-LAT_DEG, -LON_DEG))


@pytest.mark.parametrize("ref, altitude", [((1,), -12.5), ((0,), 12.5), (None, 12.5), ((2,), None)],
                         ids=["below-sea-level", "above", "no-ref-is-above", "unknown-ref"])
def test_the_altitude_reference_gives_the_sign_of_the_altitude(ref: tuple | None, altitude: float | None) -> None:
    entries = [Entry(ALT, RATIONAL, ((25, 2),))] + ([Entry(ALT_REF, BYTE, ref)] if ref is not None else [])

    found = gps(entries)

    assert (found.has_exif, found.gps_alt_m) == (True, altitude)


@pytest.mark.parametrize("lat, lon, alt, expected", [
    (dms(41, 59, (468, 0)), dms(21, 25, (516, 10)), ((481, 2),), (None, LON_DEG, 240.5)),
    (((41, 0), (59, 1), (0, 1)), dms(21, 25, (516, 10)), ((481, 2),), (None, LON_DEG, 240.5)),
    (dms(41, 59, (468, 10)), ((21, 1), (25, 0), (0, 1)), ((481, 2),), (LAT_DEG, None, 240.5)),
    (dms(41, 59, (468, 10)), dms(21, 25, (516, 10)), ((481, 0),), (LAT_DEG, LON_DEG, None))],
    ids=["lat-seconds", "lat-degrees", "lon-minutes", "altitude"])
def test_a_zero_denominator_makes_only_that_value_null(lat, lon, alt, expected: tuple) -> None:
    found = gps(position(lat=lat, lon=lon) + [Entry(ALT, RATIONAL, alt)])

    assert (found.gps_lat, found.gps_lon, found.gps_alt_m) == pytest.approx(expected)


@pytest.mark.parametrize("drop", [LAT_REF, LON_REF], ids=["latitude", "longitude"])
def test_a_missing_reference_makes_its_coordinate_null(drop: int) -> None:
    found = gps([entry for entry in position() if entry.tag != drop])

    assert (found.gps_lat is None, found.gps_lon is None) == (drop == LAT_REF, drop == LON_REF)


@pytest.mark.parametrize("lat_ref, lon_ref", [("X", "E"), ("N", "w")], ids=["x", "lower"])
def test_an_unknown_reference_makes_its_coordinate_null(lat_ref: str, lon_ref: str) -> None:
    found = gps(position(lat_ref, lon_ref))

    assert (found.gps_lat is None, found.gps_lon is None) == (lat_ref != "N", lon_ref != "E")


@pytest.mark.parametrize("lat, lon, expected", [
    (((90, 1), (0, 1), (0, 1)), ((180, 1), (0, 1), (0, 1)), (-90.0, -180.0)),
    (((90, 1), (0, 1), (1, 1)), ((180, 1), (0, 1), (1, 1)), (None, None))],
    ids=["on-the-limit", "one-second-beyond"])
def test_a_coordinate_outside_the_globe_is_null(lat, lon, expected: tuple) -> None:
    found = gps(position("S", "W", lat, lon))

    assert (found.has_exif, found.gps_lat, found.gps_lon) == (True, *expected)


@pytest.mark.parametrize("written, read", [
    ("2026:05:01 18:30:12", "2026-05-01 18:30:12"), (" 2026-05-01T18:30 ", "2026-05-01T18:30"),
    ("2026:05:01", "2026:05:01"), ("  \x00 ", None)], ids=["exif", "other", "date-only", "blank"])
def test_dates_in_the_exif_form_get_dashes_and_others_stay_as_written(written: str, read: str | None) -> None:
    found = meta(jpeg(app1_exif(exif([Entry(DATETIME, ASCII, written)], [Entry(DATETIME_ORIGINAL, ASCII, written)]))))

    assert (found.has_exif, found.datetime, found.datetime_original) == (True, read, read)


def test_text_is_stripped_of_nuls_and_spaces_and_empty_text_is_null() -> None:
    found = meta(jpeg(app1_exif(exif([Entry(MAKE, ASCII, "  Maker\x00\x00 "), Entry(MODEL, ASCII, " \x00")]))))

    assert (found.make, found.model) == ("Maker", None)


def test_exif_without_its_tags_is_exif_with_nulls() -> None:
    found = meta(jpeg(app1_exif(exif())))

    assert exif_fields(found) == NONE_OF_EXIF | {"has_exif": True} and found.exif_note is None


# Guard test: the frame alone was read before EXIF was.
def test_without_exif_only_the_frame_is_read() -> None:
    found = meta(jpeg(jfif(), frame=sof(width=320, height=200)))

    assert (found.width, found.height, found.exif_note) == (320, 200, None)
    assert exif_fields(found) == NONE_OF_EXIF


def test_an_xmp_packet_in_app1_is_not_exif() -> None:
    alone = meta(jpeg(app1_xmp("<x:xmpmeta/>")))
    before = meta(jpeg(app1_xmp("<x:xmpmeta/>"), app1_exif(camera())))

    assert exif_fields(alone) == NONE_OF_EXIF and alone.exif_note is None
    assert (before.has_exif, before.make) == (True, "Camera Maker")


def test_only_the_first_exif_counts() -> None:
    found = meta(jpeg(app1_exif(exif([Entry(MAKE, ASCII, "First")])), app1_exif(camera())))

    assert (found.make, found.model) == ("First", None)


def damaged_exif(tiff: bytes, *after: bytes, limits=DEFAULTS) -> str:
    found = meta(jpeg(app1_exif(tiff), *after, frame=sof(width=1024, height=768)), limits)
    assert (found.width, found.height, found.process) == (1024, 768, "baseline")
    assert exif_fields(found) == NONE_OF_EXIF
    assert found.exif_note.startswith("EXIF unreadable: ") and NAME not in found.exif_note
    return found.exif_note


@pytest.mark.parametrize("tiff", [b"XX*\x00\x08\x00\x00\x00", b"II*\x00", b"II\x2c\x00\x08\x00\x00\x00", b""],
                         ids=["byte-order", "short", "version", "empty"])
def test_a_damaged_exif_header_keeps_the_frame_and_notes_why(tiff: bytes) -> None:
    damaged_exif(tiff)


def test_the_note_names_the_reason_without_the_file() -> None:
    assert damaged_exif(b"XX*\x00\x08\x00\x00\x00") == "EXIF unreadable: no TIFF byte order mark."


def test_an_ifd_outside_the_exif_is_never_read_from_the_rest_of_the_file() -> None:
    # IFD0 at offset 12 is past the 8 bytes of this TIFF: it would be the payload of the APP2 after it, a valid IFD.
    elsewhere = segment(0xE2, struct.pack("<HHHI4sI", 1, MAKE, 2, 4, b"Abc\x00", 0))

    damaged_exif(b"II*\x00" + struct.pack("<I", 12), elsewhere)


@pytest.mark.parametrize("tiff", [exif([Entry(GPS_IFD, LONG, (0,))]), exif([Entry(EXIF_IFD, LONG, (4000,))])],
                         ids=["pointer-to-zero", "pointer-outside"])
def test_a_pointer_to_no_directory_in_the_exif_makes_exif_unreadable(tiff: bytes) -> None:
    damaged_exif(tiff)


# Review 2 of round 012 (decision of 23.11.2026): the EXIF tags are read by tag_values with the types and counts of
# CIPA DC-008: text ASCII, a GPS reference of 2 bytes; Orientation one SHORT; the pointers one LONG; a GPS position
# three RATIONAL; the altitude one RATIONAL and its reference one BYTE. Review 3 (decision of 23.11.2026): another
# type or count makes only that value NULL, with the reason in exif_note; the other values stay. A pointer of
# another type or count makes the values of its directory NULL; only a broken structure makes EXIF unreadable.
POSITION = [Entry(LAT_REF, ASCII, "N"), Entry(LAT, RATIONAL, dms(41, 59, (468, 10)))]
VALUES_UNREADABLE = "EXIF values unreadable: "


def bad_values(tiff: bytes) -> str:
    found = meta(jpeg(app1_exif(tiff), frame=sof(width=1024, height=768)))
    assert (found.width, found.height, found.has_exif) == (1024, 768, True)
    assert found.exif_note.startswith(VALUES_UNREADABLE) and NAME not in found.exif_note
    return found.exif_note


@pytest.mark.parametrize("tiff, tag", [
    (exif([Entry(MAKE, SHORT, (7,))]), MAKE), (exif([Entry(MODEL, BYTE, (7,))]), MODEL),
    (exif([Entry(DATETIME, SHORT, (2026,))]), DATETIME),
    (exif([], [Entry(DATETIME_ORIGINAL, SHORT, (2026,))]), DATETIME_ORIGINAL),
    (exif([Entry(ORIENTATION, ASCII, "6")]), ORIENTATION), (exif([Entry(ORIENTATION, SHORT, ())]), ORIENTATION),
    (exif([Entry(ORIENTATION, SHORT, (6, 6))]), ORIENTATION), (exif([Entry(ORIENTATION, LONG, (6,))]), ORIENTATION),
    (exif([Entry(EXIF_IFD, SHORT, (8,))]), EXIF_IFD), (exif([Entry(EXIF_IFD, ASCII, "abc")]), EXIF_IFD),
    (exif([Entry(GPS_IFD, LONG, (8, 8))]), GPS_IFD),
    (exif(gps=[Entry(LAT_REF, ASCII, ""), POSITION[1]]), LAT_REF),
    (exif(gps=[Entry(LAT_REF, ASCII, "NN"), POSITION[1]]), LAT_REF),
    (exif(gps=[POSITION[0], Entry(LAT, RATIONAL, ((41, 1), (59, 1)))]), LAT),
    (exif(gps=[POSITION[0], Entry(LAT, SHORT, (41, 59, 46))]), LAT),
    (exif(gps=[Entry(LON_REF, ASCII, "E"), Entry(LON, RATIONAL, ((21, 1),) * 4)]), LON),
    (exif(gps=[Entry(ALT, RATIONAL, ((1, 1), (2, 1)))]), ALT), (exif(gps=[Entry(ALT, SHORT, (12,))]), ALT),
    (exif(gps=[Entry(ALT, RATIONAL, ((25, 2),)), Entry(ALT_REF, ASCII, "1")]), ALT_REF),
    (exif(gps=[Entry(ALT, RATIONAL, ((25, 2),)), Entry(ALT_REF, SHORT, (1,))]), ALT_REF),
    (exif(gps=[Entry(ALT, RATIONAL, ((25, 2),)), Entry(ALT_REF, BYTE, (0, 0))]), ALT_REF),
], ids=["short-make", "byte-model", "short-date", "short-date-original", "ascii-orientation", "no-orientation",
        "two-orientations", "long-orientation", "short-exif-pointer", "ascii-exif-pointer", "two-gps-pointers",
        "reference-of-one-byte", "reference-of-three-bytes", "two-rationals-latitude", "short-latitude",
        "four-rationals-longitude", "two-rationals-altitude", "short-altitude", "ascii-altitude-reference",
        "short-altitude-reference", "two-altitude-references"])
def test_an_exif_tag_of_a_type_or_count_exif_does_not_give_is_null_with_a_note(tiff: bytes, tag: int) -> None:
    note = bad_values(tiff)

    assert note.count("TIFF tag ") == 1 and f": TIFF tag {tag} has type " in note and note.endswith(".")


CAMERA = dict(has_exif=True, datetime_original="2026-05-01 18:30:12", datetime="2026-05-02 09:15:00",
              make="Camera Maker", model="Model 7", orientation=6, gps_lat=pytest.approx(LAT_DEG),
              gps_lon=pytest.approx(LON_DEG), gps_alt_m=240.5)


@pytest.mark.parametrize("entry, label, nulls", [
    (Entry(MAKE, SHORT, (7,)), "Make", ["make"]), (Entry(MODEL, BYTE, (7,)), "Model", ["model"]),
    (Entry(ORIENTATION, SHORT, (6, 6)), "Orientation", ["orientation"]),
    (Entry(DATETIME, SHORT, (2026,)), "DateTime", ["datetime"]),
    (Entry(DATETIME_ORIGINAL, SHORT, (2026,)), "DateTimeOriginal", ["datetime_original"]),
    (Entry(EXIF_IFD, SHORT, (8,)), "ExifIFDPointer", ["datetime_original"]),
    (Entry(GPS_IFD, LONG, (8, 8)), "GPSInfoIFDPointer", ["gps_lat", "gps_lon", "gps_alt_m"]),
    (Entry(LAT_REF, ASCII, "NN"), "GPSLatitudeRef", ["gps_lat"]),
    (Entry(LAT, SHORT, (41, 59, 46)), "GPSLatitude", ["gps_lat"]),
    (Entry(LON_REF, ASCII, ""), "GPSLongitudeRef", ["gps_lon"]),
    (Entry(LON, RATIONAL, ((21, 1),) * 4), "GPSLongitude", ["gps_lon"]),
    (Entry(ALT_REF, SHORT, (1,)), "GPSAltitudeRef", ["gps_alt_m"]),
    (Entry(ALT, RATIONAL, ((1, 1), (2, 1))), "GPSAltitude", ["gps_alt_m"]),
], ids=["make", "model", "orientation", "datetime", "datetime-original", "exif-pointer", "gps-pointer",
        "latitude-reference", "latitude", "longitude-reference", "longitude", "altitude-reference", "altitude"])
def test_one_bad_exif_value_keeps_every_other_value(entry: Entry, label: str, nulls: list[str]) -> None:
    found = meta(jpeg(app1_exif(camera(replace={entry.tag: entry}))))

    assert exif_fields(found) == CAMERA | {field: None for field in nulls}
    assert found.exif_note.startswith(f"{VALUES_UNREADABLE}{label}: TIFF tag {entry.tag} has type ")


@pytest.mark.parametrize("gps_entries, label", [
    ([Entry(LAT_REF, ASCII, "NN"), Entry(LAT, SHORT, (41, 59, 46))], "GPSLatitude"),
    ([Entry(LON_REF, ASCII, ""), Entry(LON, RATIONAL, ((21, 1),) * 4)], "GPSLongitude"),
    ([Entry(ALT_REF, SHORT, (1,)), Entry(ALT, SHORT, (12,))], "GPSAltitude"),
], ids=["latitude", "longitude", "altitude"])
def test_without_its_gps_value_a_bad_reference_is_not_read(gps_entries: list[Entry], label: str) -> None:
    note = bad_values(exif(gps=gps_entries))

    assert note.count("TIFF tag ") == 1 and note.startswith(f"{VALUES_UNREADABLE}{label}: ")


# Review 3 of round 012 (decision of 23.11.2026): an EXIF tag of a type TIFF does not know is a bad value too; it was
# skipped before, as if it were absent.
@pytest.mark.parametrize("entry, label, nulls", [
    (Entry(MAKE, 99, b"Abc\x00"), "Make", ["make"]),
    (Entry(EXIF_IFD, 0, b"\x08\x00\x00\x00"), "ExifIFDPointer", ["datetime_original"]),
    (Entry(LAT, 14, b"\x00" * 24), "GPSLatitude", ["gps_lat"]),
], ids=["make", "exif-pointer", "latitude"])
def test_an_exif_tag_of_an_unknown_type_is_null_with_a_note(entry: Entry, label: str, nulls: list[str]) -> None:
    found = meta(jpeg(app1_exif(camera(replace={entry.tag: entry}))))

    assert exif_fields(found) == CAMERA | {field: None for field in nulls}
    assert found.exif_note.startswith(f"{VALUES_UNREADABLE}{label}: TIFF tag {entry.tag} has type {entry.type} "
                                      f"(unknown) and ")


# Guard: an EXIF tag of an unknown type that the reader never reads was skipped before, and still does not matter.
def test_an_unread_exif_tag_of_an_unknown_type_does_not_matter() -> None:
    found = meta(jpeg(app1_exif(exif([Entry(MODEL, ASCII, "Model 7"), Entry(0x9999, 99, b"\x01\x02\x03\x04\x05")]))))

    assert (found.has_exif, found.model, found.exif_note) == (True, "Model 7", None)


def test_every_bad_value_is_in_the_note_in_the_order_it_is_read() -> None:
    note = bad_values(exif([Entry(MAKE, SHORT, (7,)), Entry(ORIENTATION, LONG, (6,))],
                           gps=[Entry(LAT_REF, ASCII, "N"), Entry(LAT, SHORT, (1, 2, 3))]))

    assert note == (f"{VALUES_UNREADABLE}Make: TIFF tag 271 has type SHORT and 1 values, not ASCII and 1 or more; "
                    "Orientation: TIFF tag 274 has type LONG and 1 values, not SHORT and 1; "
                    "GPSLatitude: TIFF tag 2 has type SHORT and 3 values, not RATIONAL and 3.")


def test_the_note_of_bad_values_never_quotes_them_so_its_length_is_bounded() -> None:
    many = (54321,) * 400
    tiff = exif([Entry(MAKE, SHORT, many), Entry(MODEL, SHORT, many), Entry(ORIENTATION, SHORT, many),
                 Entry(DATETIME, SHORT, many)], [Entry(DATETIME_ORIGINAL, SHORT, many)],
                [Entry(LAT, SHORT, many), Entry(LON, SHORT, many), Entry(ALT, SHORT, many)])

    note = bad_values(tiff)

    assert note.count("TIFF tag ") == 8 and "54321" not in note
    assert len(note) < len(VALUES_UNREADABLE) + 8 * 100


def test_more_entries_than_max_tiff_ifd_entries_make_exif_unreadable() -> None:
    note = damaged_exif(camera(), limits=settings(max_tiff_ifd_entries=4))

    assert "max_tiff_ifd_entries" in note


# Guard test: a damaged EXIF does not hide a damaged structure.
def test_a_damaged_structure_after_a_damaged_exif_is_still_damaged() -> None:
    refused("damaged", SOI + app1_exif(b"XX") + sof())


# Step 46: the one table, image_metadata, as pieces and resolved locators.
HEADER = ("image_metadata header: file; width; height; components; bits; process; has_exif; datetime_original; "
          "datetime; make; model; orientation; gps_lat; gps_lon; gps_alt_m; exif_note")
PHOTO = jpeg(jfif(), app1_exif(camera()), frame=sof(width=4000, height=3000))


def pieces(data: bytes, limits=DEFAULTS) -> list:
    return list(JPEG.read(Input.from_bytes(data, NAME), limits))


def resolve(data: bytes, locator, limits=DEFAULTS) -> str | None:
    return JPEG.resolve(Input.from_bytes(data, NAME), locator, limits)


def test_read_gives_the_header_and_the_one_row() -> None:
    found = pieces(PHOTO)

    assert [piece.locator for piece in found] == [TableHeader("image_metadata"), TableRow("image_metadata", 1)]
    assert found[0].text == HEADER
    assert found[1].text.startswith(
        "photo.jpg: 4000 x 3000 pixels, 3 components, 8 bits, baseline; EXIF: taken 2026-05-01 18:30:12, date "
        "2026-05-02 09:15:00, camera Camera Maker Model 7, orientation 6, GPS latitude 41.9963")
    assert ", longitude 21.431" in found[1].text and found[1].text.endswith(", altitude 240.5 m.")


@pytest.mark.parametrize("data, text", [
    (jpeg(jfif(), frame=sof(width=320, height=200, components=1)),
     "photo.jpg: 320 x 200 pixels, 1 component, 8 bits, baseline; no EXIF."),
    (jpeg(app1_exif(b"XX*\x00\x08\x00\x00\x00"), frame=sof(width=1024, height=768, code=PROGRESSIVE)),
     "photo.jpg: 1024 x 768 pixels, 3 components, 8 bits, progressive; EXIF unreadable: no TIFF byte order mark."),
    (jpeg(app1_exif(exif()), frame=sof(width=100, height=0, bits=12)),
     "photo.jpg: 100 pixels wide, height defined after the first scan (DNL), 3 components, 12 bits, baseline; "
     "EXIF without date, camera, orientation or GPS."),
    (jpeg(app1_exif(exif([Entry(MODEL, ASCII, "Model 7")],
                         gps=[Entry(ALT, RATIONAL, ((25, 2),)), Entry(ALT_REF, BYTE, (1,))]))),
     "photo.jpg: 640 x 480 pixels, 3 components, 8 bits, baseline; EXIF: camera Model 7, GPS altitude -12.5 m."),
    (jpeg(app1_exif(exif([Entry(MAKE, SHORT, (7,)), Entry(MODEL, ASCII, "Model 7")]))),
     "photo.jpg: 640 x 480 pixels, 3 components, 8 bits, baseline; EXIF: camera Model 7. EXIF values unreadable: "
     "Make: TIFF tag 271 has type SHORT and 1 values, not ASCII and 1 or more."),
    (jpeg(app1_exif(exif([Entry(MAKE, SHORT, (7,))]))),
     "photo.jpg: 640 x 480 pixels, 3 components, 8 bits, baseline; EXIF without date, camera, orientation or GPS. "
     "EXIF values unreadable: Make: TIFF tag 271 has type SHORT and 1 values, not ASCII and 1 or more.")],
    ids=["no-exif", "damaged-exif", "no-tags-and-no-height", "model-and-altitude-only", "a-bad-value",
         "only-a-bad-value"])
def test_the_row_says_what_was_read(data: bytes, text: str) -> None:
    assert pieces(data)[1].text == text


def test_read_splits_long_texts() -> None:
    found = pieces(PHOTO, settings(max_chunk_chars=40))
    rows = [piece for piece in found if piece.locator == TableRow("image_metadata", 1)]

    assert len(rows) > 1 and all(len(piece.text) <= 40 for piece in found)
    assert [piece.continued for piece in rows] == [False] + [True] * (len(rows) - 1)
    assert "".join(piece.text for piece in rows) == pieces(PHOTO)[1].text


def test_resolve_gives_the_text_of_every_piece() -> None:
    assert [resolve(PHOTO, piece.locator) for piece in pieces(PHOTO)] == [piece.text for piece in pieces(PHOTO)]


def test_resolve_cuts_its_text_at_max_chunk_chars() -> None:
    assert resolve(PHOTO, TableRow("image_metadata", 1), settings(max_chunk_chars=40)) == pieces(PHOTO)[1].text[:40]


@pytest.mark.parametrize("locator", [TableRow("image_metadata", 2), TableRow("image_metadata", 0),
                                     TableRow("las_header", 1), TableHeader("raster_info"), Line(1)],
                         ids=["row-2", "row-0", "other-table", "other-header", "line"])
def test_resolve_of_any_other_place_is_none(locator) -> None:
    assert resolve(PHOTO, locator) is None


@pytest.mark.parametrize("locator", [TableHeader("image_metadata"), TableRow("image_metadata", 1), Line(1)],
                         ids=["header", "row", "line"])
def test_a_damaged_jpeg_is_damaged_for_resolve_whatever_the_locator(locator) -> None:
    with pytest.raises(ReadError) as caught:
        resolve(PHOTO[:40], locator)

    assert caught.value.kind == "damaged" and NAME in str(caught.value)


def test_a_damaged_jpeg_is_damaged_for_read() -> None:
    with pytest.raises(ReadError) as caught:
        pieces(PHOTO[:40])

    assert caught.value.kind == "damaged" and NAME in str(caught.value)


@pytest.mark.parametrize("call", ["read", "resolve"])
def test_only_the_first_max_image_header_bytes_are_read(call: str) -> None:
    data = PHOTO + bytes(200_000)
    inp = CountingInput(data, NAME)
    limits = settings(max_image_header_bytes=4096)

    found = (list(JPEG.read(inp, limits))[1].text if call == "read"
             else JPEG.resolve(inp, TableRow("image_metadata", 1), limits))

    assert found == pieces(PHOTO)[1].text and inp.read_bytes <= 4096
