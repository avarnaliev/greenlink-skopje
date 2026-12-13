"""The TIFF and BigTIFF structure: header, IFDs and tag values (round 012, 23.11.2026)."""

import io
import zipfile

import pytest

from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.tiff import (ByteSource, GeoCrs, TiffHeader, TiffTag, at_least, byte_source, exactly,
                                      geocrs_from_keys, one_or, parse_geokeys, read_header, read_ifd, tag_values)
from readerfixtures import DEFAULTS, CountingInput, settings
from tifffixtures import (ASCII, BYTE, DOUBLE, FLOAT, IFD, IFD8, LONG, LONG8, RATIONAL, SBYTE, SHORT, SLONG, SLONG8,
                          SRATIONAL, SSHORT, UNDEFINED, Entry, TiffBuilder, tiff)

NAME = "map.tif"
ENTRIES = [
    Entry(256, SHORT, (3,)),
    Entry(257, LONG, (70000,)),
    Entry(282, RATIONAL, ((72, 1),)),
    Entry(305, ASCII, "abc"),
    Entry(33550, DOUBLE, (0.5, 0.25, 0.0)),
]
EXPECTED = {
    256: TiffTag(256, SHORT, 1, (3,)),
    257: TiffTag(257, LONG, 1, (70000,)),
    282: TiffTag(282, RATIONAL, 1, ((72, 1),)),
    305: TiffTag(305, ASCII, 4, ("abc",)),
    33550: TiffTag(33550, DOUBLE, 3, (0.5, 0.25, 0.0)),
}


def parse(data: bytes) -> tuple[TiffHeader, dict[int, TiffTag], int]:
    src = ByteSource(NAME, data)
    header = read_header(src, NAME)
    tags, following = read_ifd(src, header, header.first_ifd, DEFAULTS, NAME)
    return header, tags, following


def test_tiff_little_endian_tags() -> None:
    header, tags, following = parse(tiff(ENTRIES, "<"))

    assert header == TiffHeader("<", False, 8)
    assert tags == EXPECTED
    assert following == 0


def test_tiff_big_endian_tags() -> None:
    header, tags, following = parse(tiff(ENTRIES, ">"))

    assert header == TiffHeader(">", False, 8)
    assert tags == EXPECTED
    assert following == 0


def test_tiff_value_at_offset() -> None:
    # Classic entries hold up to 4 bytes inline: 4 bytes stay in the entry, 5 bytes and more are at an offset.
    _, tags, _ = parse(tiff([
        Entry(270, ASCII, "abc"),
        Entry(271, ASCII, "abcd"),
        Entry(258, SHORT, (8, 8)),
        Entry(259, SHORT, (1, 2, 3)),
    ]))

    assert tags[270].values == ("abc",) and tags[271].values == ("abcd",)
    assert tags[258].values == (8, 8) and tags[259].values == (1, 2, 3)


def test_tiff_next_ifd_offset_is_returned() -> None:
    builder = TiffBuilder("<")
    builder.ifd([Entry(256, SHORT, (1,))])
    second = builder.ifd([Entry(256, SHORT, (2,))])
    data = builder.build()
    src = ByteSource(NAME, data)
    header = read_header(src, NAME)

    _, following = read_ifd(src, header, header.first_ifd, DEFAULTS, NAME)
    tags, last = read_ifd(src, header, following, DEFAULTS, NAME)

    assert following == second and tags[256].values == (2,) and last == 0


@pytest.mark.parametrize("entry, values", [
    (Entry(1, BYTE, (0, 255)), (0, 255)),
    (Entry(2, SBYTE, (-128, 127)), (-128, 127)),
    (Entry(3, UNDEFINED, b"\x00\x01\xff\x7f\x80"), (b"\x00\x01\xff\x7f\x80",)),
    (Entry(4, SSHORT, (-2, 3)), (-2, 3)),
    (Entry(5, SLONG, (-70000,)), (-70000,)),
    (Entry(6, SRATIONAL, ((-1, 3), (2, -5))), ((-1, 3), (2, -5))),
    (Entry(7, FLOAT, (1.5, -0.25)), (1.5, -0.25)),
    (Entry(8, IFD, (1234,)), (1234,)),
    (Entry(9, ASCII, "two\x00words"), ("two\x00words",)),
    (Entry(10, ASCII, b"pad\x00\x00\x00"), ("pad",)),
    (Entry(11, ASCII, "\xe9t\xe9"), ("\xe9t\xe9",)),
], ids=["byte", "sbyte", "undefined", "sshort", "slong", "srational", "float", "ifd", "ascii-two", "ascii-nuls",
        "ascii-latin1"])
def test_tiff_every_classic_type_decodes(entry: Entry, values: tuple) -> None:
    _, tags, _ = parse(tiff([entry]))

    assert tags[entry.tag].values == values


@pytest.mark.parametrize("order", ["<", ">"], ids=["little", "big"])
def test_bigtiff_tags(order: str) -> None:
    data = tiff(ENTRIES + [
        Entry(400, LONG8, (2**40,)),
        Entry(401, SLONG8, (-(2**40),)),
        Entry(402, IFD8, (2**33, 7)),
    ], order, big=True)

    header, tags, following = parse(data)

    assert header == TiffHeader(order, True, 16)
    assert {tag: tags[tag] for tag in EXPECTED} == EXPECTED
    assert tags[400].values == (2**40,) and tags[401].values == (-(2**40),) and tags[402].values == (2**33, 7)
    assert following == 0


def test_bigtiff_value_at_offset() -> None:
    # BigTIFF entries hold up to 8 bytes inline: 8 bytes stay in the entry, 9 bytes and more are at an offset.
    _, tags, _ = parse(tiff([Entry(270, ASCII, "abcdefg"), Entry(271, ASCII, "abcdefgh")], big=True))

    assert tags[270].values == ("abcdefg",) and tags[271].values == ("abcdefgh",)


@pytest.mark.parametrize("at, value", [(4, 4), (4, 16), (6, 1)], ids=["bytesize-4", "bytesize-16", "reserved-1"])
def test_bigtiff_bad_bytesize_is_damaged(at: int, value: int) -> None:
    data = bytearray(tiff([Entry(256, SHORT, (1,))], big=True))
    data[at:at + 2] = value.to_bytes(2, "little")

    with pytest.raises(ReadError) as caught:
        read_header(ByteSource(NAME, bytes(data)), NAME)

    assert caught.value.kind == "damaged" and f"{NAME} is damaged: BigTIFF" in str(caught.value)


def raises(kind: str, data: bytes, limits=DEFAULTS) -> ReadError:
    with pytest.raises(ReadError) as caught:
        src = ByteSource(NAME, data)
        header = read_header(src, NAME)
        read_ifd(src, header, header.first_ifd, limits, NAME)
    assert caught.value.kind == kind and NAME in str(caught.value)
    return caught.value


def test_truncated_tiff_header_is_damaged() -> None:
    raises("damaged", tiff([Entry(256, SHORT, (1,))])[:7])


def test_truncated_bigtiff_header_is_damaged() -> None:
    raises("damaged", tiff([Entry(256, SHORT, (1,))], big=True)[:12])


def test_ifd_offset_zero_is_damaged() -> None:
    raises("damaged", TiffBuilder("<").build(first_ifd=0))


@pytest.mark.parametrize("big", [False, True], ids=["classic", "bigtiff"])
def test_ifd_offset_past_the_end_is_damaged(big: bool) -> None:
    builder = TiffBuilder("<", big)
    builder.ifd([Entry(256, SHORT, (1,))])

    raises("damaged", builder.build(first_ifd=10_000))


def test_truncated_ifd_is_damaged() -> None:
    data = tiff([Entry(256, SHORT, (1,)), Entry(257, SHORT, (1,))])

    raises("damaged", data[:-6])


def test_ifd_entries_up_to_the_limit_are_read() -> None:
    src = ByteSource(NAME, tiff([Entry(256, SHORT, (1,)), Entry(257, SHORT, (2,))]))
    header = read_header(src, NAME)

    tags, _ = read_ifd(src, header, header.first_ifd, settings(max_tiff_ifd_entries=2), NAME)

    assert sorted(tags) == [256, 257]


def test_ifd_entries_over_the_limit_are_too_large() -> None:
    data = tiff([Entry(256, SHORT, (1,)), Entry(257, SHORT, (2,)), Entry(258, SHORT, (3,))])

    raises("too_large", data, settings(max_tiff_ifd_entries=2))


def test_tag_value_past_the_end_is_damaged() -> None:
    raises("damaged", tiff([Entry(273, LONG, (1, 2), at=10_000)]))


# Review 3 of round 012 (decision of 23.11.2026): a tag of a type TIFF does not know is kept without values, so a
# reader that uses it finds it damaged; its value is never read and its size never checked, as it is unknown.
@pytest.mark.parametrize("kind", [0, 14, 99, 0xFFFF], ids=["zero", "fourteen", "ninety-nine", "largest"])
def test_a_tag_of_an_unknown_type_is_kept_without_values(kind: int) -> None:
    _, tags, _ = parse(tiff([Entry(256, SHORT, (1,)), Entry(300, kind, b"\x01\x02")]))

    assert tags == {256: TiffTag(256, SHORT, 1, (1,)), 300: TiffTag(300, kind, 2, ())}


@pytest.mark.parametrize("big", [False, True], ids=["classic", "bigtiff"])
def test_a_tag_of_an_unknown_type_is_never_read_whatever_its_count_and_offset(big: bool) -> None:
    count = 2**40 if big else 2**32 - 1
    data = tiff([Entry(256, BYTE, (1,)), Entry(300, 99, b"", count=count, at=10**9)], big=big)
    src = ByteSource(NAME, data)
    header = read_header(src, NAME)

    tags, _ = read_ifd(src, header, header.first_ifd, settings(max_tiff_tag_bytes=1), NAME)

    assert tags[300] == TiffTag(300, 99, count, ())


def test_tag_value_up_to_the_limit_is_read() -> None:
    src = ByteSource(NAME, tiff([Entry(258, SHORT, (8, 8, 8))]))
    header = read_header(src, NAME)

    tags, _ = read_ifd(src, header, header.first_ifd, settings(max_tiff_tag_bytes=6), NAME)

    assert tags[258].values == (8, 8, 8)


def test_tag_value_over_the_limit_is_too_large() -> None:
    raises("too_large", tiff([Entry(258, SHORT, (8, 8, 8, 8))]), settings(max_tiff_tag_bytes=6))


def test_huge_bigtiff_count_is_too_large_before_reading() -> None:
    raises("too_large", tiff([Entry(273, LONG8, (1,), count=2**40, at=16)], big=True))


# Guard tests: the structure check of step 2 already refuses these.
@pytest.mark.parametrize("data", [b"", b"XX*\x00\x08\x00\x00\x00", b"II)\x00\x08\x00\x00\x00"],
                         ids=["empty", "no-byte-order", "other-version"])
def test_not_a_tiff_is_damaged(data: bytes) -> None:
    raises("damaged", data)


class Unseekable(io.RawIOBase):
    """A stream that reads forward only, as the stream of a ZIP member does in the archive reader."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        block = self._stream.read(len(buffer))
        buffer[:len(block)] = block
        return len(block)

    def close(self) -> None:
        self._stream.close()
        super().close()


def member_input(data: bytes, size: int | None = None) -> tuple[Input, list]:
    """An input whose opener gives the unseekable stream of a ZIP member, and the list of the streams it opened."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(NAME, data)
    opened: list = []

    def opener() -> Unseekable:
        stream = Unseekable(zipfile.ZipFile(io.BytesIO(buffer.getvalue())).open(NAME))
        opened.append(stream)
        return stream

    return Input(NAME, len(data) if size is None else size, opener), opened


def tags_of(src: ByteSource) -> dict[int, TiffTag]:
    header = read_header(src, NAME)
    return read_ifd(src, header, header.first_ifd, DEFAULTS, NAME)[0]


def test_unseekable_input_within_the_memory_limit_is_buffered() -> None:
    data = tiff(ENTRIES)
    inp, opened = member_input(data)

    with byte_source(inp, DEFAULTS, len(data)) as src:
        assert tags_of(src) == EXPECTED

    assert all(stream.closed for stream in opened)


def test_unseekable_input_over_the_memory_limit_is_too_large() -> None:
    data = tiff(ENTRIES)
    inp, opened = member_input(data)

    with pytest.raises(ReadError) as caught:
        byte_source(inp, DEFAULTS, len(data) - 1)

    assert caught.value.kind == "too_large" and NAME in str(caught.value)
    assert all(stream.closed for stream in opened)


def test_unseekable_input_longer_than_its_size_is_too_large() -> None:
    data = tiff(ENTRIES)
    inp, opened = member_input(data, size=10)

    with pytest.raises(ReadError) as caught:
        byte_source(inp, DEFAULTS, len(data) - 1)

    assert caught.value.kind == "too_large" and all(stream.closed for stream in opened)


def test_seekable_input_is_not_read_whole() -> None:
    builder = TiffBuilder("<")
    builder.blob(b"\x00" * 1_000_000)
    builder.ifd(ENTRIES)
    inp = CountingInput(builder.build(), NAME)

    with byte_source(inp, DEFAULTS, 1) as src:
        assert src.size == inp.size and tags_of(src) == EXPECTED

    assert inp.read_bytes < 1000


def test_byte_source_closes_a_seekable_stream() -> None:
    streams: list = []

    def opener() -> io.BytesIO:
        streams.append(io.BytesIO(tiff(ENTRIES)))
        return streams[-1]

    with byte_source(Input(NAME, 0, opener), DEFAULTS, 1) as src:
        tags_of(src)

    assert streams[0].closed


def test_short_read_from_a_stream_is_damaged() -> None:
    class Short(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            return super().read(size)[:-1]

    with byte_source(Input(NAME, 0, lambda: Short(tiff(ENTRIES))), DEFAULTS, 1) as src:
        with pytest.raises(ReadError) as caught:
            read_header(src, NAME)

    assert caught.value.kind == "damaged" and NAME in str(caught.value)


# Step 18 of round 012: the GeoKeys of GeoTIFF and LAS.
def test_geokeys_short_double_and_ascii_values() -> None:
    directory = (1, 1, 0, 4, 1024, 0, 1, 1, 2057, 34736, 1, 1, 2062, 34736, 3, 2, 1026, 34737, 7, 4)

    keys = parse_geokeys(directory, (9.0, 6378137.0, 1.0, 2.0, 3.0), "abc|UTM 34|", NAME)

    assert keys == {1024: 1, 2057: 6378137.0, 2062: (1.0, 2.0, 3.0), 1026: "UTM 34"}


def test_geokeys_entry_in_another_location_is_skipped() -> None:
    assert parse_geokeys((1, 1, 0, 2, 1024, 0, 1, 2, 2048, 34735, 1, 4), (), "", NAME) == {1024: 2}


@pytest.mark.parametrize("directory, doubles, ascii", [
    ((1, 1, 0), (), ""),
    ((1, 1, 0, 2, 1024, 0, 1, 1), (), ""),
    ((1, 1, 0, 1, 2057, 34736, 1, 1), (1.0,), ""),
    ((1, 1, 0, 1, 2062, 34736, 3, 0), (1.0, 2.0), ""),
    ((1, 1, 0, 1, 1026, 34737, 5, 0), (), "abcd"),
], ids=["no-header", "count-past-the-directory", "double-past-the-end", "doubles-past-the-end",
        "ascii-past-the-end"])
def test_truncated_geokeys_are_damaged(directory: tuple, doubles: tuple, ascii: str) -> None:
    with pytest.raises(ReadError) as caught:
        parse_geokeys(directory, doubles, ascii, NAME)

    assert caught.value.kind == "damaged" and NAME in str(caught.value)


# Review 1 of round 012: a directory that holds no unsigned shorts, or parameters that hold no numbers, are damaged.
@pytest.mark.parametrize("directory, doubles", [
    ((1.0, 1.0, 0.0, 1.0, 1024.0, 0.0, 1.0, 1.0), ()),
    (((1, 1),) * 8, ()),
    ((1, 1, 0, 1, 1026, 34737, 2, -3), ()),
    ((1, 1, 0, 1, 1024, 0, 1, 65536), ()),
    ((1, 1, 0, 1, 2057, 34736, 1, 0), ((1, 2),)),
    ((1, 1, 0, 1, 2057, 34736, 1, 0), ("1.5",)),
], ids=["double-directory", "rational-directory", "negative-offset", "beyond-a-short", "rational-doubles",
        "ascii-doubles"])
def test_geokeys_of_the_wrong_type_are_damaged(directory: tuple, doubles: tuple) -> None:
    with pytest.raises(ReadError) as caught:
        parse_geokeys(directory, doubles, "abcd|", NAME)

    assert caught.value.kind == "damaged" and NAME in str(caught.value)


def test_geokeys_at_the_largest_short_are_read() -> None:
    assert parse_geokeys((1, 1, 0, 1, 1024, 0, 1, 65535), (), "", NAME) == {1024: 65535}


@pytest.mark.parametrize("keys, epsg, kind, unit", [
    ({1024: 1, 3072: 6316, 3076: 9001}, 6316, "projected", 9001),
    ({1024: 2, 2048: 4326}, 4326, "geographic", None),
    ({1024: 1, 3072: 32767, 3076: 9001}, None, "projected", 9001),
    ({1024: 2, 2048: 32767}, None, "geographic", None),
    ({1024: 3}, None, "geocentric", None),
    ({3072: 6316}, 6316, "projected", None),
    ({2048: 4258}, 4258, "geographic", None),
    ({}, None, "unknown", None),
    ({1024: 9, 3072: 6316}, None, "unknown", None),
], ids=["projected", "geographic", "user-defined-projected", "user-defined-geographic", "geocentric",
        "projected-without-model", "geographic-without-model", "no-keys", "unknown-model"])
def test_crs_from_geokeys(keys: dict, epsg: int | None, kind: str, unit: int | None) -> None:
    crs = geocrs_from_keys(keys)

    assert (crs.epsg, crs.kind, crs.unit_code, crs.raster_type) == (epsg, kind, unit, 1)


def test_crs_raster_type_and_citations() -> None:
    crs = geocrs_from_keys({1024: 1, 1025: 2, 3072: 6316, 1026: "MGI 1901", 3073: "Balkans zone 7"})

    assert crs.raster_type == 2 and crs.citation == "MGI 1901; Balkans zone 7"


def test_crs_of_metres() -> None:
    assert geocrs_from_keys({1024: 1, 3072: 6316, 3076: 9001}) == GeoCrs(6316, "projected", 9001, 1.0, 1, "", True)


@pytest.mark.parametrize("keys", [
    {1024: 1, 3072: 3857, 3076: 9001}, {1024: 1, 3072: 3785, 3076: 9001},
    {1024: 1, 3072: 900913, 3076: 9001}, {1024: 1, 3072: 3395, 3076: 9001},
    {3072: 3395, 3076: 9001},
    {1024: 1, 3072: 32767, 3075: 7, 3076: 9001},
    {1024: 1, 3072: 32767, 3076: 9001, 1026: "WGS 84 / Pseudo-Mercator"},
    {1024: 1, 3072: 32767, 3076: 9001, 3073: "EPSG:900913"},
], ids=[
    "3857", "3785", "900913", "3395", "3395-no-model-no-ct",
    "ct-mercator", "pseudo-mercator-citation", "900913-citation",
])
def test_a_mercator_crs_gives_no_area(keys: dict) -> None:
    crs = geocrs_from_keys(keys)

    assert crs.kind == "projected" and crs.unit_scale == 1.0 and not crs.area_ok


def test_web_mercator_epsg_set_matches_verified_crs_table() -> None:
    from genai_skopje.readers.tiff import _MERCATOR_EPSG
    from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE

    expected = {
        int(code.removeprefix("EPSG:"))
        for code, v in VERIFIED_CRS_TABLE.items()
        if v.kind in ("web_mercator", "world_mercator")
    }
    assert _MERCATOR_EPSG == expected and {3857, 3395} <= _MERCATOR_EPSG


@pytest.mark.parametrize("unit, scale", [(9001, 1.0), (9002, 0.3048), (9003, 1200 / 3937), (9036, 1000.0)],
                         ids=["metre", "foot", "us-survey-foot", "kilometre"])
def test_known_linear_units(unit: int, scale: float) -> None:
    crs = geocrs_from_keys({1024: 1, 3072: 32767, 3075: 1, 3076: unit})

    assert crs.unit_scale == scale and crs.area_ok


@pytest.mark.parametrize("keys", [{1024: 1, 3072: 6316}, {1024: 1, 3072: 6316, 3076: 9030},
                                  {1024: 2, 2048: 4326, 3076: 9001}, {1024: 3, 3076: 9001}, {}],
                         ids=["no-unit", "unknown-unit", "geographic", "geocentric", "no-keys"])
def test_no_area_without_a_projected_crs_and_a_known_unit(keys: dict) -> None:
    assert not geocrs_from_keys(keys).area_ok


# Review 2 of round 012 (decision of 23.11.2026): every tag a reader uses is read by tag_values, which checks its type
# and its count; a short message names the tag, its type and its count, never its values.
SHORTS = frozenset({SHORT})
SHORT_OR_LONG = frozenset({SHORT, LONG})


def one_tag(kind: int, count: int, values: tuple | None = None) -> dict[int, TiffTag]:
    return {530: TiffTag(530, kind, count, values if values is not None else (7,) * count)}


@pytest.mark.parametrize("count, number, allowed", [
    (exactly(2), 2, True), (exactly(2), 1, False), (exactly(2), 3, False), (exactly(2), 0, False),
    (one_or(3), 1, True), (one_or(3), 3, True), (one_or(3), 2, False), (one_or(3), 4, False), (one_or(1), 1, True),
    (at_least(4, 4), 4, True), (at_least(4, 4), 8, True), (at_least(4, 4), 0, False), (at_least(4, 4), 3, False),
    (at_least(4, 4), 6, False), (at_least(4, 4), 9, False), (at_least(6, 6), 12, True), (at_least(6, 6), 7, False),
    (at_least(1), 1, True), (at_least(1), 5, True), (at_least(1), 0, False),
], ids=["exactly-on", "exactly-one-below", "exactly-one-above", "exactly-none", "one-of-one-or-3", "3-of-one-or-3",
        "2-of-one-or-3", "4-of-one-or-3", "one-of-one-or-1", "4-of-4-step-4", "8-of-4-step-4", "0-of-4-step-4",
        "3-of-4-step-4", "6-of-4-step-4", "9-of-4-step-4", "12-of-6-step-6", "7-of-6-step-6", "1-of-at-least-1",
        "5-of-at-least-1", "0-of-at-least-1"])
def test_a_tag_is_read_only_with_a_count_it_may_have(count, number: int, allowed: bool) -> None:
    tags = one_tag(SHORT, number)

    if allowed:
        assert tag_values(tags, 530, NAME, types=SHORTS, count=count) == (7,) * number
    else:
        with pytest.raises(ReadError) as caught:
            tag_values(tags, 530, NAME, types=SHORTS, count=count)
        assert caught.value.kind == "damaged" and str(caught.value) == (
            f"{NAME} is damaged: TIFF tag 530 has type SHORT and {number} values, not SHORT and {count}.")


@pytest.mark.parametrize("kind, allowed", [(SHORT, True), (LONG, True), (LONG8, False), (DOUBLE, False),
                                           (SSHORT, False), (RATIONAL, False), (ASCII, False)],
                         ids=["short", "long", "long8", "double", "signed-short", "rational", "ascii"])
def test_a_tag_is_read_only_with_a_type_it_may_have(kind: int, allowed: bool) -> None:
    tags = one_tag(kind, 1)

    if allowed:
        assert tag_values(tags, 530, NAME, types=SHORT_OR_LONG, count=exactly(1)) == (7,)
    else:
        with pytest.raises(ReadError) as caught:
            tag_values(tags, 530, NAME, types=SHORT_OR_LONG, count=exactly(1))
        assert caught.value.kind == "damaged" and "TIFF tag 530" in str(caught.value)
        assert str(caught.value).endswith("values, not SHORT or LONG and 1.")


def test_an_ascii_tag_counts_its_bytes() -> None:
    tags = {305: TiffTag(305, ASCII, 4, ("abc",))}

    assert tag_values(tags, 305, NAME, types=frozenset({ASCII}), count=at_least(1)) == ("abc",)
    with pytest.raises(ReadError) as caught:
        tag_values(tags, 305, NAME, types=frozenset({ASCII}), count=exactly(2))
    assert str(caught.value) == f"{NAME} is damaged: TIFF tag 305 has type ASCII and 4 values, not ASCII and 2."


def test_an_absent_tag_gives_its_default_and_a_required_one_is_damaged() -> None:
    assert tag_values({}, 530, NAME, types=SHORTS, count=exactly(2), default=(2, 2)) == (2, 2)
    assert tag_values({}, 530, NAME, types=SHORTS, count=exactly(2), default=()) == ()
    with pytest.raises(ReadError) as caught:
        tag_values({}, 530, NAME, types=SHORTS, count=exactly(2))
    assert caught.value.kind == "damaged" and str(caught.value) == f"{NAME} is damaged: TIFF tag 530 is missing."


@pytest.mark.parametrize("kind", [0, 99, 0xFFFF], ids=["zero", "ninety-nine", "largest"])
def test_a_used_tag_of_an_unknown_type_is_damaged_by_its_type_code(kind: int) -> None:
    with pytest.raises(ReadError) as caught:
        tag_values(one_tag(kind, 2, ()), 530, NAME, types=SHORTS, count=exactly(1), default=(1,))

    assert caught.value.kind == "damaged" and str(caught.value) == (
        f"{NAME} is damaged: TIFF tag 530 has type {kind} (unknown) and 2 values, not SHORT and 1.")


@pytest.mark.parametrize("number", [3, 100_000], ids=["few", "many"])
def test_the_message_never_quotes_the_values_so_its_length_is_bounded(number: int) -> None:
    with pytest.raises(ReadError) as caught:
        tag_values(one_tag(SHORT, number, (54321,) * number), 530, NAME, types=SHORTS, count=exactly(2))

    assert "54321" not in str(caught.value) and len(str(caught.value)) < 100 + len(NAME)
