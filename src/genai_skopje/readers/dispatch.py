"""Chooses the reader of a source by its content; the extension only breaks a tie (package B1a, 15.11.2026).

Magic bytes come first: ZIP packages (workbooks, DOCX, else ZIP archive; OpenDocument text/presentation/graphics,
EPUB, `.pptx`/`.vsdx` and other unhandled OOXML packages, `.jar`, and `.kmz` are unsupported), PDF by `%PDF-`,
SQLite (`GPKG` by application_id or `gpkg_contents`, else `SQLITE`), TIFF or BigTIFF as `GEOTIFF`, LAS or LAZ by
"LASF" as `LAS`, and JPEG by FF D8 FF as `JPEG` (round 012).
A format that a later package reads is a ReadError of kind unsupported naming that package; a NUL byte outside UTF-16
or UTF-32 makes a binary file. Then the text decides: ISO 10303-21 STEP (`IFC` when FILE_SCHEMA is IFC, else
unsupported STEP), JSON/GeoJSON/CityJSON, HTML/XML/XSD/GML, table, markdown, or plain text.
"""

import codecs
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Source
from genai_skopje.locators import Locator
from genai_skopje.readers import Chunk, Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.archive import ZIP
from genai_skopje.readers.cache import cached_read, lookup
from genai_skopje.readers.docx import DOCX
from genai_skopje.readers.encoding import detect_html_encoding, detect_xml_encoding, head_text
from genai_skopje.readers.geotiff import GEOTIFF
from genai_skopje.readers.html import HTML
from genai_skopje.readers.ifc import IFC, step_is_ifc
from genai_skopje.readers.jpeg import JPEG
from genai_skopje.readers.jsondoc import CITYJSON, GEOJSON, JSON
from genai_skopje.readers.jsonstream import incomplete, top_level_type
from genai_skopje.readers.las import LAS
from genai_skopje.readers.ocr import with_image_text
from genai_skopje.readers.ods import ODS
from genai_skopje.readers.pdf import PDF
from genai_skopje.readers.sqlite import GPKG, SQLITE, is_geopackage
from genai_skopje.readers.tables import TABLE, sniff_table
from genai_skopje.readers.text import MARKDOWN, TEXT, has_headings
from genai_skopje.readers.xlsx import XLSX
from genai_skopje.readers.xml import GML, XML, XSD
from genai_skopje.readers.ziplimits import SafeZip
from genai_skopje.sources import source_path, verify_sha256
from genai_skopje.vision.hooks import with_described_place, with_descriptions

# The packages that read what package B1a does not (assumed from the B1a plan, 15.11.2026):
# B2 documents; B3 images and rasters; B4 point clouds.
LATER = "a later package"
_ZIP = (b"PK\x03\x04", b"PK\x05\x06")
_SQLITE = b"SQLite format 3\x00"
MAGIC_HEAD_BYTES = len(_SQLITE)
# TIFF and BigTIFF, little and big endian (round 012, 23.11.2026).
_TIFF = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
# LAS 1.0-1.4 and LAZ (round 012, 23.11.2026).
_LAS = b"LASF"
# A JPEG's start of image and the first marker after it (round 012, 23.11.2026).
_JPEG = b"\xff\xd8\xff"
_OPENDOCUMENT = b"application/vnd.oasis.opendocument"
_ODS_MIMETYPE = _OPENDOCUMENT + b".spreadsheet"
_EPUB_MIMETYPE = b"application/epub+zip"
_XLSX_PART = "xl/workbook.xml"
_UNICODE_BOMS = (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
_JSON_KINDS = {"FeatureCollection": GEOJSON, "Feature": GEOJSON, "CityJSON": CITYJSON}
_SUFFIX_KINDS = {".geojson": GEOJSON}
# Extensions that say what a "[", "{" or "<" at the start means; any other file must show it.
_JSON_SUFFIXES = (".json", ".geojson")
_MARKUP_SUFFIXES = (".html", ".htm", ".xhtml", ".xml", ".gml", ".xsd", ".kml", ".svg")
_MARKUP_STARTS = ("<?xml", "<!doctype", "<html")
_HTML_SUFFIXES = (".html", ".htm", ".xhtml")
_HTML_ROOTS = frozenset({"html", "head", "body"})
_DECL_OR_COMMENT = re.compile(r"(?:\s+|<\?[\s\S]*?\?>|<!--[\s\S]*?-->|<!DOCTYPE[^>]*>)*", re.IGNORECASE)
_STEP_LEAD = re.compile(r"(?:\s+|/\*(?:[^*]|\*(?!/))*\*/)*")
_FIRST_TAG = re.compile(r"<\s*(?P<tag>[^\s/>]+)(?P<attrs>[^>]*)>")


def _unsupported(inp: Input, what: str, package: str) -> ReadError:
    where = package if package == LATER else f"package {package}"
    return ReadError("unsupported", f"{inp.name} is {what}; it is read in {where}.")


def _zip_reader(inp: Input, settings: ReaderSettings) -> ReaderSpec:
    """The reader of a zip package by its parts: .xlsx and .xlsm by xl/workbook.xml, .ods by its mimetype, .docx by
    word/, and plain archives by ZIP; unhandled OOXML/ODF packages (.xlsb, .pptx, .vsdx, ODT/ODP/ODG), EPUB, JAR,
    and KMZ fail with unsupported."""
    with SafeZip(inp, settings) as archive:
        names = archive.names()
        lower = {name.lower() for name in names}
        if _XLSX_PART in names:
            return XLSX
        if "xl/workbook.bin" in names:
            raise _unsupported(inp, "an OOXML binary spreadsheet (.xlsb)", LATER)
        if "mimetype" in names:
            with archive.open("mimetype") as mimetype:
                kind = mimetype.read(len(_ODS_MIMETYPE) + 1)
            if kind == _ODS_MIMETYPE:
                return ODS
            if kind.startswith(_OPENDOCUMENT):
                raise _unsupported(inp, "an OpenDocument document", "B2")
            if kind.strip() == _EPUB_MIMETYPE:
                raise _unsupported(inp, "an EPUB document", "B2")
        if any(name.startswith("word/") for name in names):
            return DOCX
        if "meta-inf/manifest.xml" in lower:
            raise _unsupported(inp, "an OpenDocument document", "B2")
        if "[content_types].xml" in lower:
            if any(name.startswith("ppt/") for name in lower):
                raise _unsupported(inp, "an OOXML presentation (.pptx)", LATER)
            if any(name.startswith("visio/") for name in lower):
                raise _unsupported(inp, "an OOXML drawing (.vsdx)", LATER)
            raise _unsupported(inp, "an OOXML package", LATER)
        if any(name.endswith(".kml") and "/" not in name for name in lower):
            raise _unsupported(inp, "a Keyhole Markup Language archive (.kmz)", LATER)
        if "meta-inf/manifest.mf" in lower:
            raise _unsupported(inp, "a Java archive (.jar)", LATER)
        return ZIP


def _is_json(text: str, whole: bool) -> bool:
    """Whether the window is JSON: all of it, or a start of JSON that the window's end cuts."""
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        return not whole and incomplete(error, text)
    except RecursionError:
        # Nested deeper than Python reads: still JSON, and the reader says it is damaged.
        return True
    return True


def _markup_reader(inp: Input, start: str) -> ReaderSpec:
    if "<!doctype html" in start[:256].lower():
        return HTML
    body = start[_DECL_OR_COMMENT.match(start).end():]
    matched = _FIRST_TAG.match(body)
    root = matched["tag"] if matched else ""
    attrs = matched["attrs"] if matched else ""
    local = root.rsplit(":", 1)[-1]
    if local.lower() in _HTML_ROOTS:
        return HTML
    if local == "schema" and (
        "http://www.w3.org/2001/xmlschema" in (root + attrs).lower()
        or root.lower().startswith(("xs:", "xsd:"))
        or inp.suffix == ".xsd"
    ):
        return XSD
    if local == "FeatureCollection" and "http://www.opengis.net/gml" in start:
        return GML
    if inp.suffix in _HTML_SUFFIXES:
        return HTML
    if inp.suffix == ".xsd":
        return XSD
    if inp.suffix == ".gml":
        return GML
    return XML


def _is_html_markup(inp: Input, start: str) -> bool:
    return (
        (inp.suffix in _MARKUP_SUFFIXES or start.lower().startswith(_MARKUP_STARTS))
        and _markup_reader(inp, start) is HTML
    )


def _sniff_text(inp: Input, head: bytes, settings: ReaderSettings) -> tuple[str, bool]:
    try:
        return head_text(inp, settings)
    except ReadError:
        if head.lstrip().startswith(b"<"):
            text, whole = head_text(inp, settings, detect_html_encoding(inp, settings))
            if not _is_html_markup(inp, text.lstrip()):
                detect_xml_encoding(inp, settings)
            return text, whole
        raise


@with_image_text
def choose_reader(inp: Input, settings: ReaderSettings) -> ReaderSpec:
    magic_head = inp.head(max(settings.sniff_bytes, MAGIC_HEAD_BYTES))
    head = inp.head(settings.sniff_bytes)
    if magic_head.startswith(_ZIP):
        return _zip_reader(inp, settings)
    # A PDF document starts with "%PDF-" and its version (#670, 19.11.2026); seen through any sniff window.
    if magic_head.startswith(b"%PDF-"):
        return PDF
    if magic_head.startswith(b"%PDF"):
        raise ReadError("damaged", f"{inp.name} starts like a PDF document but has no version.")
    if magic_head.startswith(_SQLITE):
        return GPKG if is_geopackage(inp, settings) else SQLITE
    if magic_head.startswith(_TIFF):
        return GEOTIFF
    if magic_head.startswith(_LAS):
        return LAS
    if magic_head.startswith(_JPEG):
        return JPEG
    # UTF-16 and UTF-32 text contain NUL bytes; their byte order mark says they are text.
    if b"\x00" in head and not magic_head.startswith(_UNICODE_BOMS):
        raise ReadError("unsupported", f"{inp.name} is a binary file of a kind no reader knows.")
    text, whole = _sniff_text(inp, head, settings)
    start = text.lstrip()
    step_start = text[_STEP_LEAD.match(text).end():]
    if step_start.startswith("ISO-10303-21") or (
        not whole and bool(step_start) and "ISO-10303-21".startswith(step_start)
    ):
        is_ifc = step_is_ifc(inp, settings)
        if is_ifc is True:
            return IFC
        if is_ifc is False:
            raise _unsupported(inp, "an ISO 10303-21 STEP model", LATER)
    # A first "[" or "<" alone decides nothing: a markdown badge, an ini section, a dated log line or a comment
    # start so too. Outside the JSON and markup extensions the window must really be JSON or markup (review,
    # 15.11.2026); JSON in a .txt file is still JSON.
    if start[:1] in ("{", "[") and (inp.suffix in _JSON_SUFFIXES or _is_json(text, whole)):
        return _JSON_KINDS.get(top_level_type(text) or "", _SUFFIX_KINDS.get(inp.suffix, JSON))
    if start[:1] == "<" and (inp.suffix in _MARKUP_SUFFIXES or start.lower().startswith(_MARKUP_STARTS)):
        return _markup_reader(inp, start)
    if inp.suffix == ".csv":
        return TABLE
    if inp.suffix == ".md":
        return MARKDOWN
    if sniff_table(text, settings, complete=whole, strict_header=True):
        return TABLE
    return MARKDOWN if has_headings(text) else TEXT


def source_input(data_dir: Path, source: Source, settings: ReaderSettings, cache_dir: Path | None = None) -> Input:
    """The input of a manifest source, after its path, size and SHA256 were checked; named by its original file."""
    path = source_path(data_dir, source)
    verify_sha256(path, source, settings.hash_block_bytes, cache_dir)
    return Input.from_path(path, source.original_file)


def with_source_id(source: Source, error: ReadError) -> ReadError:
    return ReadError(error.kind, f"{source.source_id}: {error}")


@with_descriptions
def read_source(data_dir: Path, source: Source, settings: ReaderSettings,
                cache_dir: Path | None = None) -> Iterator[Chunk]:
    """The chunks of one source, by its source ID: two sources with the same original file name stay apart. The
    hash is checked here, before anything is read; a reader's errors come with the source ID. With a cache folder
    a complete read is kept there (package B1b, 15.11.2026)."""
    inp = source_input(data_dir, source, settings, cache_dir)
    try:
        spec = choose_reader(inp, settings)
    except ReadError as error:
        raise with_source_id(source, error) from error
    return _chunks(source, lambda: cached_read(cache_dir, source.sha256, spec, inp, settings))


@with_described_place
def resolve_source(data_dir: Path, source: Source, locator: Locator, settings: ReaderSettings,
                   cache_dir: Path | None = None) -> str | None:
    """The text at a locator of one source, or None when the source has no such place. With a cache folder a
    locator of the source's pieces is read from the cache (package B1b, 15.11.2026), any other by the reader."""
    inp = source_input(data_dir, source, settings, cache_dir)
    try:
        spec = choose_reader(inp, settings)
        found = lookup(cache_dir, source.sha256, spec, inp, settings, [locator])
        if found is not None and locator in found:
            return found[locator]
        return spec.resolve(inp, locator, settings)
    except ReadError as error:
        raise with_source_id(source, error) from error


def _chunks(source: Source, pieces: Callable[[], Iterator[Piece]]) -> Iterator[Chunk]:
    # Some readers fail as they are called (JSON read whole), others as they are iterated; both are caught here.
    try:
        for piece in pieces():
            yield Chunk(source.source_id, source.original_file, piece)
    except ReadError as error:
        raise with_source_id(source, error) from error
