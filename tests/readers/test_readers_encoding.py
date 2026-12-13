import codecs

import pytest

from genai_skopje.readers import ReadError
from genai_skopje.readers.encoding import detect_encoding, text_lines, valid_text_codec
from readerfixtures import DEFAULTS, given, settings


@pytest.mark.parametrize("bom, codec", [(codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF16_LE, "utf-16-le"),
                                        (codecs.BOM_UTF16_BE, "utf-16-be"), (codecs.BOM_UTF32_LE, "utf-32-le"),
                                        (codecs.BOM_UTF32_BE, "utf-32-be")],
                         ids=["utf-8", "utf-16le", "utf-16be", "utf-32le", "utf-32be"])
def test_a_byte_order_mark_decides_the_encoding(bom: bytes, codec: str) -> None:
    item = given(bom + "Шума\r\nДрво\n".encode(codec))

    assert list(text_lines(item, DEFAULTS)) == ["Шума", "Дрво"]
    assert list(text_lines(item, settings(sniff_bytes=1))) == ["Шума", "Дрво"]


def test_utf8_without_a_bom_is_read() -> None:
    item = given("Зелен катастар\nline two")

    assert detect_encoding(item, DEFAULTS) == "utf-8"
    assert list(text_lines(item, DEFAULTS)) == ["Зелен катастар", "line two"]


def test_cr_and_crlf_end_lines_too() -> None:
    assert list(text_lines(given(b"a\r\nb\rc\n\nd"), DEFAULTS)) == ["a", "b", "c", "", "d"]


def test_text_that_is_not_utf8_falls_back_to_cp1252() -> None:
    item = given("Café 5°\n".encode("cp1252"))

    assert detect_encoding(item, DEFAULTS) == "cp1252"
    assert list(text_lines(item, DEFAULTS)) == ["Café 5°"]


def test_an_invalid_byte_after_the_sniff_window_is_still_caught() -> None:
    item = given(b"a" * (DEFAULTS.sniff_bytes + 5000) + b"\n\xff\n")

    with pytest.raises(ReadError, match="file.txt is not utf-8 text") as error:
        list(text_lines(item, DEFAULTS))

    assert error.value.kind == "encoding"


def test_a_character_split_by_the_sniff_window_is_not_an_error() -> None:
    # "ш" is two bytes in UTF-8; the window of 4 bytes ends between them, and so does a block (15.11.2026).
    item = given("abcш\nшшш")

    assert detect_encoding(item, settings(sniff_bytes=4)) == "utf-8"
    assert list(text_lines(item, settings(sniff_bytes=4))) == ["abcш", "шшш"]


def test_text_that_no_encoding_fits_is_an_encoding_error() -> None:
    # 0x81 is undefined in cp1252 and invalid UTF-8.
    with pytest.raises(ReadError, match="file.txt fits none of the encodings utf-8, cp1252") as error:
        detect_encoding(given(b"abc\x81def"), DEFAULTS)

    assert error.value.kind == "encoding"


def test_an_empty_file_is_empty_text() -> None:
    assert detect_encoding(given(b""), DEFAULTS) == "utf-8"
    assert list(text_lines(given(b""), DEFAULTS)) == []


def test_valid_text_codec_accepts_whatwg_allowlist_and_rejects_unsafe_ones() -> None:
    allowed = (
        ("utf-8", "utf-8"),
        ("UTF8", "utf-8"),
        ("ascii", "ascii"),
        ("us-ascii", "ascii"),
        *((f"windows-{n}", f"cp{n}") for n in range(1250, 1259)),
        *((f"x-cp{n}", f"cp{n}") for n in range(1250, 1259)),
        ("windows-874", "cp874"),
        ("dos-874", "cp874"),
        ("tis-620", "tis-620"),
        *((f"iso-8859-{n}", f"iso8859-{n}") for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16)),
        ("iso-8859-8-i", "iso8859-8"),
        ("iso-8859-8-e", "iso8859-8"),
        (" 'ISO-8859-5' ", "iso8859-5"),
        ("latin1", "iso8859-1"),
        ("koi8-r", "koi8-r"),
        ("koi8", "koi8-r"),
        ("koi8-u", "koi8-u"),
        ("koi8-ru", "koi8-u"),
        ("mac-cyrillic", "mac-cyrillic"),
        ("x-mac-cyrillic", "mac-cyrillic"),
        ("x-mac-ukrainian", "mac-cyrillic"),
        ("macintosh", "mac-roman"),
        ("x-mac-roman", "mac-roman"),
        ("ibm866", "cp866"),
        ("cp866", "cp866"),
        ("gb18030", "gb18030"),
        ("gbk", "gbk"),
        ("x-gbk", "gbk"),
        ("gb2312", "gb2312"),
        ("big5", "big5"),
        ("shift_jis", "shift_jis"),
        ("x-sjis", "shift_jis"),
        ("windows-31j", "cp932"),
        ("euc-jp", "euc_jp"),
        ("x-euc-jp", "euc_jp"),
        ("euc-kr", "euc_kr"),
        ("windows-949", "euc_kr"),
    )
    for label, expected in allowed:
        assert valid_text_codec(label) == expected, label

    rejected = (
        "",
        "utf 8",
        "windows 1251",
        "cp1251!",
        "a" * 65,
        "123",
        "no-such-codec",
        "iso-8859-12",
        "unicode_escape",
        "unicode-escape",
        "raw_unicode_escape",
        "raw-unicode-escape",
        "charmap",
        "mbcs",
        "oem",
        "iso-2022-jp",
        "iso2022_jp",
        "hz",
        "cp437",
        "cp850",
        "cp500",
        "cp037",
        "utf-7",
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "utf-32",
        "utf-32-le",
        "utf-32-be",
        "undefined",
        "idna",
        "punycode",
        "base64",
        "rot13",
        "hex",
        "bz2",
        "zlib",
        "replacement",
        "x-user-defined",
    )
    for label in rejected:
        assert valid_text_codec(label) is None, label
