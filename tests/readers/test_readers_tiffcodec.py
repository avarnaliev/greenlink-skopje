"""The compressions and predictors of TIFF strips and tiles (round 012, 23.11.2026)."""

import random
import struct
import zlib
from types import SimpleNamespace

import pytest

from genai_skopje.readers import ReadError, tiffcodec
from genai_skopje.readers.tiffcodec import (decode_deflate, decode_lzw, decode_packbits, decompress, undo_predictor2,
                                             undo_predictor3)
from tifffixtures import lzw_encode, pack_codes

NAME = "map.tif"


def damaged(decode, data: bytes, expected: int) -> ReadError:
    with pytest.raises(ReadError) as caught:
        decode(data, expected, NAME)
    assert caught.value.kind == "damaged" and NAME in str(caught.value)
    return caught.value


def test_packbits_specification_example() -> None:
    # The example of the TIFF 6.0 specification, section 9.
    packed = bytes.fromhex("FE AA 02 80 00 2A FD AA 03 80 00 2A 22 F7 AA")
    unpacked = bytes.fromhex("AA AA AA 80 00 2A AA AA AA AA 80 00 2A 22 AA AA AA AA AA AA AA AA AA AA")

    assert decode_packbits(packed, len(unpacked), NAME) == unpacked


def test_packbits_literal_run() -> None:
    assert decode_packbits(b"\x02abc", 3, NAME) == b"abc"


def test_packbits_repeat_run() -> None:
    assert decode_packbits(b"\xfdx", 4, NAME) == b"xxxx"


def test_packbits_minus_128_is_a_no_op() -> None:
    assert decode_packbits(b"\x80\x00a", 1, NAME) == b"a"


@pytest.mark.parametrize("data", [b"\x03ab", b"\xfd", b"\x01a", b""], ids=["literal", "repeat", "short", "empty"])
def test_packbits_truncated_input_is_damaged(data: bytes) -> None:
    assert "of 4 bytes" in str(damaged(decode_packbits, data, 4))


def test_packbits_output_is_exactly_expected() -> None:
    # A run that goes past the expected size is cut, and the input after it is ignored.
    assert decode_packbits(b"\xfdx\x01ab", 2, NAME) == b"xx"


# The example of the TIFF 6.0 specification, section 13: 7 7 7 8 8 7 7 6 6 is Clear, 7, 258, 8, 8, 258, 6, 6, EOI,
# nine bits each, most significant bit first: 100000000 000000111 100000010 000001000 000001000 100000010
# 000000110 000000110 100000001 and seven zero bits of padding.
SPEC_LZW = bytes.fromhex("80 01 e0 40 80 44 08 0c 06 80 80")
SPEC_PLAIN = bytes([7, 7, 7, 8, 8, 7, 7, 6, 6])


def test_lzw_specification_example() -> None:
    assert decode_lzw(SPEC_LZW, len(SPEC_PLAIN), NAME) == SPEC_PLAIN


def test_lzw_stops_at_expected() -> None:
    assert decode_lzw(SPEC_LZW, 5, NAME) == SPEC_PLAIN[:5]


def test_lzw_code_width_grows_to_12_bits_and_clear_resets_it() -> None:
    # Random bytes give about one code per byte: the table passes 511, 1023 and 2047 and is cleared at 4094.
    plain = random.Random(12).randbytes(20_000)

    assert decode_lzw(lzw_encode(plain), len(plain), NAME) == plain


def test_lzw_long_repeated_strings() -> None:
    plain = bytes(range(256)) * 60 + b"\x00" * 5000

    assert decode_lzw(lzw_encode(plain), len(plain), NAME) == plain


def test_lzw_kwkwk_code() -> None:
    # 258 arrives before it is in the table: it is the previous string and its own first byte.
    assert decode_lzw(pack_codes([256, 7, 258, 257]), 3, NAME) == b"\x07\x07\x07"


def test_lzw_without_eoi_reads_to_the_end() -> None:
    assert decode_lzw(pack_codes([256, 7, 8]), 2, NAME) == b"\x07\x08"


@pytest.mark.parametrize("codes", [[256, 7, 8, 257], [256, 7, 8]], ids=["eoi", "data-ends"])
def test_lzw_short_output_is_damaged(codes: list[int]) -> None:
    assert "2 of 3 bytes" in str(damaged(decode_lzw, pack_codes(codes), 3))


@pytest.mark.parametrize("codes", [[256, 7, 300, 257], [256, 258, 257], [256, 7, 8, 256, 259, 257]],
                         ids=["past-the-table", "first-code", "after-clear"])
def test_lzw_code_beyond_the_table_is_damaged(codes: list[int]) -> None:
    damaged(decode_lzw, pack_codes(codes), 4)


# Review 1 of round 012: old-style LZW by libtiff's rule, a first byte 0 and a second byte with its lowest bit set.
@pytest.mark.parametrize("head", [b"\x00\x01", b"\x00\x03", b"\x00\x81"], ids=["00-01", "00-03", "00-81"])
def test_old_style_lzw_is_unsupported(head: bytes) -> None:
    with pytest.raises(ReadError) as caught:
        decode_lzw(head + b"\x0e\x00", 4, NAME)

    assert caught.value.kind == "unsupported" and "old-style LZW" in str(caught.value) and NAME in str(caught.value)


# Guard: a new-style stream that starts with a zero byte and an even second byte is decoded.
def test_new_style_lzw_that_starts_with_a_zero_byte_is_decoded() -> None:
    data = pack_codes([0, 128, 257])

    assert data[:2] == b"\x00\x20" and decode_lzw(data, 2, NAME) == b"\x00\x80"


PLAIN = bytes(range(256)) * 4


def test_deflate_valid_stream() -> None:
    assert decode_deflate(zlib.compress(PLAIN), len(PLAIN), NAME) == PLAIN


class CountingInflater:
    """A zlib inflater that counts the bytes it gives."""

    def __init__(self) -> None:
        self.inner, self.given = zlib.decompressobj(), 0

    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        out = self.inner.decompress(data, max_length)
        self.given += len(out)
        return out

    def __getattr__(self, attribute: str):
        return getattr(self.inner, attribute)


def inflated(monkeypatch: pytest.MonkeyPatch, data: bytes, expected: int) -> tuple[bytes, int]:
    """What decode_deflate gives, and how many bytes zlib inflated for it."""
    made: list[CountingInflater] = []

    def counting() -> CountingInflater:
        made.append(CountingInflater())
        return made[-1]

    monkeypatch.setattr(tiffcodec, "zlib", SimpleNamespace(decompressobj=counting, error=zlib.error))
    out = decode_deflate(data, expected, NAME)
    return out, sum(inflater.given for inflater in made)


# Review 2 of round 012 (decision of 23.11.2026): what a Deflate stream gives past the expected bytes is ignored, as
# LZW and PackBits ignore it, and never more than the expected bytes are inflated.
@pytest.mark.parametrize("plain, expected", [(PLAIN, 10), (PLAIN, len(PLAIN) - 1), (bytes(10_000_000), 10)],
                         ids=["one-more-block", "one-byte-over", "long-run"])
def test_deflate_output_past_expected_is_ignored_and_never_inflated(monkeypatch: pytest.MonkeyPatch, plain: bytes,
                                                                     expected: int) -> None:
    assert inflated(monkeypatch, zlib.compress(plain), expected) == (plain[:expected], expected)


@pytest.mark.parametrize("data", [b"not a zlib stream", zlib.compress(PLAIN)[:2] + b"\xff" * 8],
                         ids=["no-header", "bad-block"])
def test_deflate_corrupt_stream_is_damaged(data: bytes) -> None:
    damaged(decode_deflate, data, len(PLAIN))


@pytest.mark.parametrize("data", [zlib.compress(PLAIN[:-1]), zlib.compress(PLAIN)[:40]], ids=["short", "truncated"])
def test_deflate_short_output_is_damaged(data: bytes) -> None:
    assert f"of {len(PLAIN)} bytes" in str(damaged(decode_deflate, data, len(PLAIN)))


def test_deflate_expected_zero_is_still_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    # zlib reads a max_length of 0 as no limit at all: one byte is the most it may inflate then.
    assert decode_deflate(zlib.compress(b""), 0, NAME) == b""
    assert inflated(monkeypatch, zlib.compress(PLAIN), 0) == (b"", 1)


def test_predictor2_uint8_wraps_around() -> None:
    # 200, then +100 is 300, which wraps to 44, then +0.
    assert undo_predictor2(bytes([200, 100, 0]), 3, 1, 8, "<") == bytes([200, 44, 44])


@pytest.mark.parametrize("order", ["<", ">"], ids=["little", "big"])
def test_predictor2_uint16_two_samples(order: str) -> None:
    # Each sample adds to the same sample of the pixel before it: 65535 + 2 wraps to 1, 1001 + 65535 wraps to 1000.
    row = struct.pack(f"{order}6H", 1000, 65535, 1, 2, 65535, 0)

    assert undo_predictor2(row, 3, 2, 16, order) == struct.pack(f"{order}6H", 1000, 65535, 1001, 1, 1000, 1)


def test_predictor2_uint32_wraps_around() -> None:
    row = struct.pack("<3I", 2**32 - 1, 1, 5)

    assert undo_predictor2(row, 3, 1, 32, "<") == struct.pack("<3I", 2**32 - 1, 0, 5)


@pytest.mark.parametrize("order", ["<", ">"], ids=["little", "big"])
def test_predictor3_float32(order: str) -> None:
    # 1.0 is 3F 80 00 00 and 2.0 is 40 00 00 00, most significant byte first. The byte planes, most significant
    # first, are [3F 40] [80 00] [00 00] [00 00]; byte differences along the row: 3F, 40-3F=01, 80-40=40,
    # 00-80=80 (mod 256), then zeros.
    row = bytes.fromhex("3F 01 40 80 00 00 00 00")

    assert undo_predictor3(row, 2, 1, 32, order) == struct.pack(f"{order}2f", 1.0, 2.0)


def test_predictor3_float32_two_samples() -> None:
    # Pixels (1.0, -1.0) and (2.0, 0.5): 3F800000 BF800000 40000000 3F000000. Planes: [3F BF 40 3F]
    # [80 80 00 00] and zeros. Differences with a stride of 2 samples: 3F, BF, 40-3F=01, 3F-BF=80, 80-40=40,
    # 80-3F=41, 00-80=80, 00-80=80, then zeros.
    row = bytes.fromhex("3F BF 01 80 40 41 80 80 00 00 00 00 00 00 00 00")

    assert undo_predictor3(row, 2, 2, 32, "<") == struct.pack("<4f", 1.0, -1.0, 2.0, 0.5)


@pytest.mark.parametrize("order", ["<", ">"], ids=["little", "big"])
def test_predictor3_float64(order: str) -> None:
    # 1.0 is 3FF0000000000000 and 2.0 is 4000000000000000. Planes: [3F 40] [F0 00] and zeros. Differences: 3F,
    # 40-3F=01, F0-40=B0, 00-F0=10 (mod 256), then zeros.
    row = bytes.fromhex("3F 01 B0 10") + bytes(12)

    assert undo_predictor3(row, 2, 1, 64, order) == struct.pack(f"{order}2d", 1.0, 2.0)


@pytest.mark.parametrize("code, data, expected", [
    (1, b"raw bytes", b"raw bytes"),
    (5, SPEC_LZW, SPEC_PLAIN),
    (8, zlib.compress(PLAIN), PLAIN),
    (32946, zlib.compress(PLAIN), PLAIN),
    (32773, b"\x02abc\xfdx", b"abcxxxx"),
], ids=["none", "lzw", "deflate", "old-deflate", "packbits"])
def test_decompress_chooses_the_decoder_by_code(code: int, data: bytes, expected: bytes) -> None:
    assert decompress(code, data, len(expected), NAME) == expected


@pytest.mark.parametrize("code, label", [
    (2, "CCITT RLE"), (3, "CCITT Group 3"), (4, "CCITT Group 4"), (6, "old JPEG"), (7, "JPEG"), (34887, "LERC"),
    (34925, "LZMA"), (50000, "ZSTD"), (50001, "WebP"), (12345, "unknown"),
])
def test_unsupported_compression(code: int, label: str) -> None:
    with pytest.raises(ReadError) as caught:
        decompress(code, b"data", 4, NAME)

    assert caught.value.kind == "unsupported"
    assert str(caught.value) == f"{NAME}: unsupported compression {code} ({label})"
