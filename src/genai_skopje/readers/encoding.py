"""Text decoding for the readers: a byte order mark decides, else the first of the configured encodings that
decodes the sniff window. The rest is decoded as it is read, strictly, so a bad byte further on is still an
error and never a silently replaced character (package B1a, 15.11.2026)."""

import codecs
import io
import re
from collections.abc import Callable, Iterator
from typing import TextIO

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input, ReadError

# The "utf-16" and "utf-32" codecs read their byte order mark and drop it, in either byte order.
_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)
_MAX_BOM_BYTES = 4
_ENC_NAME = re.compile(r"^[a-z][a-z0-9._-]{0,63}$")
ALLOWED_TEXT_CODECS = frozenset({
    "utf-8", "ascii",
    "cp1250", "cp1251", "cp1252", "cp1253", "cp1254", "cp1255", "cp1256", "cp1257", "cp1258", "cp874",
    "iso8859-1", "iso8859-2", "iso8859-3", "iso8859-4", "iso8859-5", "iso8859-6", "iso8859-7", "iso8859-8",
    "iso8859-9", "iso8859-10", "iso8859-11", "iso8859-13", "iso8859-14", "iso8859-15", "iso8859-16",
    "koi8-r", "koi8-u", "mac-cyrillic", "mac-roman", "cp866", "tis-620",
    "gb18030", "gbk", "gb2312", "big5", "big5hkscs", "shift_jis", "cp932", "euc_jp", "euc_kr",
})
_WHATWG_ALIASES = {
    "x-mac-cyrillic": "mac-cyrillic",
    "x-mac-ukrainian": "mac-cyrillic",
    "x-mac-roman": "mac-roman",
    "windows-874": "cp874",
    "dos-874": "cp874",
    "iso-8859-8-i": "iso8859-8",
    "iso-8859-8-e": "iso8859-8",
    "koi8": "koi8-r",
    "koi8-ru": "koi8-u",
    "x-sjis": "shift_jis",
    "windows-31j": "cp932",
    "x-euc-jp": "euc_jp",
    "windows-949": "euc_kr",
    "x-gbk": "gbk",
    **{f"x-cp{n}": f"cp{n}" for n in range(1250, 1259)},
}
_XML_DECL = re.compile(r"^\s*<\?xml\s([^?]*)\?>", re.IGNORECASE)
_XML_DECL_ENC = re.compile(r'\bencoding\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s"\'?]*))', re.IGNORECASE)
_HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")
_META_TAG = re.compile(r"<meta\b([^>]*)/?>", re.IGNORECASE)
_META_ATTR = re.compile(r'([a-zA-Z_-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s"\'=<>`]+))')
_CHARSET_PARAM = re.compile(r"(?:^|;)\s*charset\s*=\s*([^\s;]+)", re.IGNORECASE)


def valid_text_codec(label: str) -> str | None:
    """Canonical Python codec name for an allowed WHATWG text encoding label, or None."""
    cleaned = label.strip().strip("\"'").lower()
    if not _ENC_NAME.match(cleaned):
        return None
    if mapped := _WHATWG_ALIASES.get(cleaned):
        return mapped
    try:
        name = codecs.lookup(cleaned).name
    except LookupError:
        return None
    return name if name in ALLOWED_TEXT_CODECS else None


def bom_encoding(head: bytes) -> str | None:
    """The codec named by a byte order mark at the start of `head`, or None."""
    for bom, encoding in _BOMS:
        if head.startswith(bom):
            return encoding
    return None


def fits_encoding(head: bytes, whole: bool, encoding: str) -> bool:
    """Whether `head` decodes strictly as `encoding`; a cut trailing character is allowed unless `whole`."""
    try:
        codecs.getincrementaldecoder(encoding)(errors="strict").decode(head, final=whole)
    except UnicodeDecodeError:
        return False
    return True


def _first_fitting(inp: Input, head: bytes, whole: bool, settings: ReaderSettings) -> str:
    for encoding in settings.text_encodings:
        if fits_encoding(head, whole, encoding):
            return encoding
    raise ReadError("encoding", f"{inp.name} fits none of the encodings {', '.join(settings.text_encodings)} "
                                f"in its first {len(head)} bytes.")


def _input_bom(inp: Input, settings: ReaderSettings) -> str | None:
    return bom_encoding(inp.head(max(settings.sniff_bytes, _MAX_BOM_BYTES)))


def detect_encoding(inp: Input, settings: ReaderSettings) -> str:
    if bom := _input_bom(inp, settings):
        return bom
    head = inp.head(settings.sniff_bytes)
    # A window that ends inside a character is not an error, unless the window is the whole file.
    whole = len(head) >= inp.size
    return _first_fitting(inp, head, whole, settings)


def _declared_xml_encoding(inp: Input, text: str, head: bytes, whole: bool) -> str | None:
    decl = _XML_DECL.match(text)
    if decl and (enc_match := _XML_DECL_ENC.search(decl.group(1))):
        if enc_match.group(3) is not None:
            raise ReadError("encoding", f"{inp.name} declares an invalid XML encoding.")
        raw_label = enc_match.group(1) if enc_match.group(1) is not None else enc_match.group(2)
        codec = valid_text_codec(raw_label)
        if codec is None or not fits_encoding(head, whole, codec):
            raise ReadError("encoding", f"{inp.name} has an unreadable or unsupported XML encoding declaration.")
        return codec
    return None


def _declared_html_encoding(text: str, head: bytes, whole: bool) -> str | None:
    cleaned = _HTML_COMMENT.sub("", text)
    for match in _META_TAG.finditer(cleaned):
        attrs = {am.group(1).lower(): (am.group(2) or am.group(3) or am.group(4) or "").strip()
                 for am in _META_ATTR.finditer(match.group(1))}
        label = attrs.get("charset")
        if label is None and attrs.get("http-equiv", "").lower() == "content-type":
            content_match = _CHARSET_PARAM.search(attrs.get("content", ""))
            if content_match:
                label = content_match.group(1)
        if label is not None and (codec := valid_text_codec(label)) and fits_encoding(head, whole, codec):
            return codec
    return None


def detect_xml_encoding(inp: Input, settings: ReaderSettings) -> str:
    """Chooses XML encoding from BOM, then the `<?xml ... encoding=...?>` declaration, then `text_encodings`."""
    if bom := _input_bom(inp, settings):
        return bom
    head = inp.head(settings.sniff_bytes)
    whole = len(head) >= inp.size
    return (
        _declared_xml_encoding(inp, head.decode("latin-1"), head, whole)
        or _first_fitting(inp, head, whole, settings)
    )


def detect_html_encoding(inp: Input, settings: ReaderSettings) -> str:
    """Chooses HTML encoding from BOM, then XML `encoding=`, then HTML `<meta>`, then `text_encodings`."""
    if bom := _input_bom(inp, settings):
        return bom
    head = inp.head(settings.sniff_bytes)
    whole = len(head) >= inp.size
    text = head.decode("latin-1")
    return (
        _declared_xml_encoding(inp, text, head, whole)
        or _declared_html_encoding(text, head, whole)
        or _first_fitting(inp, head, whole, settings)
    )


def head_text(inp: Input, settings: ReaderSettings, chosen: str | None = None) -> tuple[str, bool]:
    """(the sniff window as text, whether it is the whole file); a character cut at its end is left out."""
    head = inp.head(settings.sniff_bytes)
    whole = len(head) >= inp.size
    decoder = codecs.getincrementaldecoder(chosen or detect_encoding(inp, settings))(errors="strict")
    return decoder.decode(head, final=whole), whole


def text_lines(inp: Input, settings: ReaderSettings) -> Iterator[str]:
    """The lines without their ends; CRLF and a lone CR end a line too."""
    return _decoded(inp, settings, None, lambda text: (line.removesuffix("\n") for line in text))


def text_blocks(inp: Input, settings: ReaderSettings, chosen: str | None = None) -> Iterator[str]:
    """The text in blocks of at most sniff_bytes characters, line ends untouched."""
    return _decoded(inp, settings, "", lambda text: iter(lambda: text.read(settings.sniff_bytes), ""), chosen)


def raw_lines(inp: Input, settings: ReaderSettings) -> Iterator[str]:
    """The lines with their ends untouched, as the csv module wants them."""
    return _decoded(inp, settings, "", iter)


def _decoded(inp: Input, settings: ReaderSettings, newline: str | None,
             parts: Callable[[TextIO], Iterator[str]], chosen: str | None = None) -> Iterator[str]:
    encoding = chosen or detect_encoding(inp, settings)
    with io.TextIOWrapper(inp.open(), encoding=encoding, errors="strict", newline=newline) as text:
        try:
            yield from parts(text)
        except UnicodeDecodeError as error:
            raise ReadError("encoding", f"{inp.name} is not {encoding.removesuffix('-sig')} text further on "
                                        f"({error.reason}).") from error
