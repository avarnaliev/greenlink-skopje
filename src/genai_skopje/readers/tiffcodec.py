"""The compressions and predictors of TIFF strips and tiles (round 012, 23.11.2026), with the standard library only.
Every decoder gives exactly the expected number of bytes: it stops there, and less is damaged."""

import struct
import zlib
from itertools import accumulate

from genai_skopje.readers import ReadError

_LZW_CLEAR, _LZW_EOI, _LZW_MIN_WIDTH, _LZW_MAX_WIDTH = 256, 257, 9, 12
# struct codes of the unsigned integers predictor 2 works on, by bits per sample.
_UNSIGNED = {8: "B", 16: "H", 32: "I"}


def decode_packbits(data: bytes, expected: int, name: str) -> bytes:
    """PackBits (compression 32773): a header n then n + 1 literal bytes (0..127), or one byte repeated 1 - n times
    (-127..-1); -128 is a no-op."""
    out = bytearray()
    at, end = 0, len(data)
    while at < end and len(out) < expected:
        header = data[at] - 256 if data[at] > 127 else data[at]
        at += 1
        if header >= 0:
            out += data[at:at + header + 1]
            at += header + 1
        elif header != -128 and at < end:
            out += data[at:at + 1] * (1 - header)
            at += 1
    return _exact(out, expected, name)


def _exact(out: bytes | bytearray, expected: int, name: str) -> bytes:
    if len(out) < expected:
        raise ReadError("damaged", f"{name} is damaged: a strip or tile gives {len(out)} of {expected} bytes.")
    return bytes(out[:expected])


def decode_lzw(data: bytes, expected: int, name: str) -> bytes:
    """TIFF LZW (compression 5): codes most significant bit first, 9 to 12 bits wide, Clear 256, EOI 257. The
    width grows when the next code to assign is 511, 1023 or 2047 (TIFF's early change); a missing EOI ends with
    the data."""
    if _old_style_lzw(data):
        raise ReadError("unsupported", f"{name}: old-style LZW (before TIFF 6.0) is not supported.")
    out = bytearray()
    table = _lzw_table()
    width, previous = _LZW_MIN_WIDTH, b""
    buffer = bits = at = 0
    while len(out) < expected:
        while bits < width and at < len(data):
            buffer, bits, at = (buffer << 8) | data[at], bits + 8, at + 1
        if bits < width:
            break
        bits -= width
        code, buffer = buffer >> bits, buffer & ((1 << bits) - 1)
        if code == _LZW_EOI:
            break
        if code == _LZW_CLEAR:
            table, width, previous = _lzw_table(), _LZW_MIN_WIDTH, b""
            continue
        if code < len(table):
            entry = table[code]
        elif code == len(table) and previous:
            entry = previous + previous[:1]
        else:
            raise ReadError("damaged", f"{name} is damaged: LZW code {code} is beyond its table of {len(table)}.")
        out += entry
        if previous:
            table.append(previous + entry[:1])
            if len(table) + 1 >= 1 << width and width < _LZW_MAX_WIDTH:
                width += 1
        previous = entry
    return _exact(out, expected, name)


def _old_style_lzw(data: bytes) -> bool:
    """Before TIFF 6.0, LZW wrote its codes least significant bit first; libtiff knows such a stream by a first
    byte 0 and a second byte with its lowest bit set, as a Clear code written that way starts."""
    return len(data) >= 2 and data[0] == 0 and data[1] & 1 == 1


def _lzw_table() -> list[bytes]:
    # Codes 0..255 are the bytes; Clear and EOI hold no string.
    return [bytes([value]) for value in range(256)] + [b"", b""]


def decode_deflate(data: bytes, expected: int, name: str) -> bytes:
    """Deflate in a zlib stream (compressions 8 and 32946), inflated to at most `expected` bytes; what it would give
    past them is ignored, as LZW and PackBits ignore it (decision of 23.11.2026). A stream zlib refuses is damaged."""
    try:
        # A max_length of 0 is no limit to zlib: one byte is asked for then, and cut by _exact.
        out = zlib.decompressobj().decompress(data, max(expected, 1))
    except zlib.error:
        raise ReadError("damaged", f"{name} is damaged: a Deflate strip or tile is not a valid zlib stream.") from None
    return _exact(out, expected, name)


def undo_predictor2(row: bytes, width: int, samples: int, bits: int, order: str) -> bytes:
    """Undoes TIFF predictor 2 on one row of 8, 16 or 32-bit integers: each sample is the difference to the same
    sample of the pixel before it, modulo 2**bits, in the file's byte order."""
    count, code, mask = width * samples, _UNSIGNED[bits], (1 << bits) - 1
    values = list(struct.unpack(f"{order}{count}{code}", row))
    for sample in range(samples):
        values[sample::samples] = accumulate(values[sample::samples], lambda total, step: (total + step) & mask)
    return struct.pack(f"{order}{count}{code}", *values)


def undo_predictor3(row: bytes, width: int, samples: int, bits: int, order: str) -> bytes:
    """Undoes TIFF predictor 3 on one row of 32 or 64-bit floats: the row holds byte planes, most significant
    first, differenced byte by byte with a stride of one pixel; the values come back in the file's byte order."""
    count, size = width * samples, bits // 8
    planes = bytearray(row)
    for sample in range(samples):
        planes[sample::samples] = bytes(accumulate(planes[sample::samples], lambda total, step: (total + step) & 0xFF))
    values = bytearray(count * size)
    for plane in range(size):
        # Plane 0 holds the most significant byte of each value: first in big endian, last in little endian.
        at = plane if order == ">" else size - 1 - plane
        values[at::size] = planes[plane * count:(plane + 1) * count]
    return bytes(values)


_DECODERS = {5: decode_lzw, 8: decode_deflate, 32946: decode_deflate, 32773: decode_packbits}
# Compressions this reader does not decode, named in the message.
_UNSUPPORTED = {2: "CCITT RLE", 3: "CCITT Group 3", 4: "CCITT Group 4", 6: "old JPEG", 7: "JPEG", 34887: "LERC",
                34925: "LZMA", 50000: "ZSTD", 50001: "WebP"}
_NONE = 1


def decompress(code: int, data: bytes, expected: int, name: str) -> bytes:
    """The bytes of a strip or tile stored with TIFF compression `code`; uncompressed data comes back as it is."""
    if code == _NONE:
        return data
    decoder = _DECODERS.get(code)
    if decoder is None:
        raise ReadError("unsupported", f"{name}: unsupported compression {code} ({_UNSUPPORTED.get(code, 'unknown')})")
    return decoder(data, expected, name)
