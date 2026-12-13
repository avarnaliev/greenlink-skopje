"""The limits of a zip package (package B1b, 15.11.2026): checked on the central directory before anything is
unpacked, and members read in memory only, never to the disk."""

import errno
import io
import os
import struct
import zipfile
from pathlib import Path

import pytest

from genai_skopje.locators import Line, SheetRow
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.docx import DOCX
from genai_skopje.readers.ods import ODS
from genai_skopje.readers.xlsx import XLSX
from genai_skopje.readers.ziplimits import SafeZip
from readerfixtures import DEFAULTS, given, settings

# Offsets in the local file header and in the central directory header (APPNOTE 4.3.7 and 4.3.12).
LOCAL, CENTRAL = b"PK\x03\x04", b"PK\x01\x02"
FIELDS = {"flags": (6, 8), "method": (8, 10), "crc": (14, 16), "compressed": (18, 20), "size": (22, 24)}


def zipped(members: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def patched(data: bytes, field: str, value: int, local: bool = True) -> bytes:
    """One member's header field set to `value`, in the central directory and, with `local`, in the local header."""
    data = bytearray(data)
    at_local, at_central = FIELDS[field]
    size = 2 if field in ("flags", "method") else 4
    places = [(data.find(CENTRAL), at_central)] + ([(data.find(LOCAL), at_local)] if local else [])
    for start, offset in places:
        data[start + offset:start + offset + size] = value.to_bytes(size, "little")
    return bytes(data)


def opened(data: bytes, chosen=DEFAULTS) -> SafeZip:
    return SafeZip(given(data, "book.xlsx"), chosen)


def test_members_are_listed_and_read_whole_or_as_a_stream() -> None:
    with opened(zipped({"a.xml": b"<a/>", "b/c.xml": b"<c>" + b"x" * 5000 + b"</c>"})) as archive:
        assert archive.names() == ["a.xml", "b/c.xml"]
        assert archive.read("a.xml") == b"<a/>"
        with archive.open("b/c.xml") as stream:
            assert stream.read(3) == b"<c>" and len(stream.read()) == 5004
        with io.BufferedReader(archive.open("b/c.xml")) as stream:
            assert stream.readable() and stream.read(3) == b"<c>"


def test_a_missing_member_is_none_when_read_and_damaged_when_required() -> None:
    with opened(zipped({"a.xml": b"<a/>"})) as archive:
        assert archive.read("b.xml", required=False) is None
        with pytest.raises(ReadError, match="book.xlsx has no part b.xml") as error:
            archive.read("b.xml")
    assert error.value.kind == "damaged"


def test_a_file_that_is_no_zip_is_damaged() -> None:
    with pytest.raises(ReadError, match="book.xlsx cannot be opened as a zip package") as error:
        opened(b"PK\x03\x04" + bytes(30))
    assert error.value.kind == "damaged"


@pytest.mark.parametrize("members, too_large", [(3, False), (4, True)], ids=["at-the-limit", "one-above"])
def test_the_number_of_members_is_limited(members: int, too_large: bool) -> None:
    data = zipped({f"m{n}.xml": b"<a/>" for n in range(members)})
    check(data, settings(max_zip_members=3), too_large, "has 4 members, over the limit of 3")


def check(data: bytes, chosen, too_large: bool, message: str) -> None:
    if not too_large:
        opened(data, chosen).close()
        return
    with pytest.raises(ReadError, match=f"book.xlsx {message}") as error:
        opened(data, chosen)
    assert error.value.kind == "too_large"


@pytest.mark.parametrize("size, too_large", [(100, False), (101, True)], ids=["at-the-limit", "one-above"])
def test_the_size_of_a_member_is_limited(size: int, too_large: bool) -> None:
    check(zipped({"a.xml": b"x" * size}), settings(max_zip_member_bytes=100), too_large,
          "has a member of 101 bytes, over the limit of 100")


@pytest.mark.parametrize("size, too_large", [(60, False), (61, True)], ids=["at-the-limit", "one-above"])
def test_the_total_size_is_limited(size: int, too_large: bool) -> None:
    check(zipped({"a.xml": b"x" * 40, "b.xml": b"y" * size}), settings(max_zip_total_bytes=100), too_large,
          "unpacks to 101 bytes, over the limit of 100")


@pytest.mark.parametrize("compressed, too_large", [(25, False), (24, True)], ids=["at-the-limit", "one-above"])
def test_the_compression_ratio_of_a_large_member_is_limited(compressed: int, too_large: bool) -> None:
    # A stored member of 100 bytes that says it was compressed to 25 or 24: a ratio of 4 or a little above.
    data = patched(zipped({"a.xml": b"x" * 100}, zipfile.ZIP_STORED), "compressed", compressed, local=False)
    check(data, settings(max_zip_ratio=4, zip_ratio_min_bytes=99), too_large,
          "has a member compressed more than 4 times")


@pytest.mark.parametrize("minimum, too_large", [(100, False), (99, True)], ids=["at-the-minimum", "one-above"])
def test_only_a_member_above_the_minimum_size_has_its_ratio_checked(minimum: int, too_large: bool) -> None:
    data = patched(zipped({"a.xml": b"x" * 100}, zipfile.ZIP_STORED), "compressed", 1, local=False)
    check(data, settings(max_zip_ratio=4, zip_ratio_min_bytes=minimum), too_large,
          "has a member compressed more than 4 times")


@pytest.mark.parametrize("size, too_large", [(100, False), (101, True)], ids=["at-the-limit", "one-above"])
def test_a_member_read_whole_is_limited_by_the_memory_limit(size: int, too_large: bool) -> None:
    with opened(zipped({"a.xml": b"x" * size}), settings(max_zip_memory_bytes=100)) as archive:
        if not too_large:
            assert len(archive.read("a.xml")) == size
            return
        with pytest.raises(ReadError, match="book.xlsx: a.xml has 101 bytes, over the limit of 100 for reading it "
                                            "whole") as error:
            archive.read("a.xml")
    assert error.value.kind == "too_large"


CONTENT = b"<a>" + b"tree " * 2000 + b"</a>"


@pytest.mark.parametrize("damage", ["size-too-small", "size-too-large", "bad-crc"])
def test_a_member_that_lies_about_its_size_or_checksum_is_damaged(damage: str) -> None:
    data = zipped({"a.xml": CONTENT})
    if damage == "bad-crc":
        data = patched(data, "crc", 12345)
    else:
        data = patched(data, "size", len(CONTENT) + (-10 if damage == "size-too-small" else 10))

    with opened(data) as archive:
        for how in ("read", "stream", "chunks"):
            with pytest.raises(ReadError, match="book.xlsx: a.xml is damaged") as error:
                if how == "read":
                    archive.read("a.xml")
                elif how == "stream":
                    archive.open("a.xml").read()
                else:
                    with archive.open("a.xml") as stream:
                        while stream.read(1024):
                            pass
            assert error.value.kind == "damaged"


def test_an_encrypted_member_is_damaged() -> None:
    data = patched(zipped({"a.xml": CONTENT}), "flags", 1)

    with opened(data) as archive, pytest.raises(ReadError, match="book.xlsx: a.xml is encrypted") as error:
        archive.open("a.xml")
    assert error.value.kind == "damaged"


@pytest.mark.parametrize("method", [9, 99], ids=["deflate64", "aes"])
def test_a_member_with_a_compression_method_no_reader_knows_is_unsupported(method: int) -> None:
    data = patched(zipped({"a.xml": CONTENT}), "method", method)

    with opened(data) as archive:
        for how in ("read", "stream"):
            with pytest.raises(ReadError, match="book.xlsx: a.xml uses a compression method no reader knows") \
                    as error:
                archive.read("a.xml") if how == "read" else archive.open("a.xml")
            assert error.value.kind == "unsupported"


def test_members_are_read_in_memory_and_never_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    data = zipped({"../evil.xml": b"<evil/>", "/abs.xml": b"<abs/>"})

    with opened(data) as archive:
        assert [archive.read(name) for name in archive.names()] == [b"<evil/>", b"<abs/>"]

    assert os.listdir(tmp_path) == [] and not (tmp_path.parent / "evil.xml").exists()


def test_the_central_directory_offsets_used_here_are_those_of_zipfile() -> None:
    # Guard of the test helper: the patched fields are where zipfile reads them.
    data = patched(zipped({"a.xml": b"x" * 100}, zipfile.ZIP_STORED), "compressed", 7, local=False)
    info = zipfile.ZipFile(io.BytesIO(data)).infolist()[0]
    assert (info.compress_size, info.file_size) == (7, 100)
    assert struct.unpack("<I", data[data.find(LOCAL) + 18:][:4])[0] == 100


def _corrupt_first_payload(data: bytes, member: str, method: int) -> bytes:
    buf = bytearray(data)
    pos = buf.find(LOCAL)
    fn_len = int.from_bytes(buf[pos + 26:pos + 28], "little")
    extra_len = int.from_bytes(buf[pos + 28:pos + 30], "little")
    assert buf[pos + 30:pos + 30 + fn_len] == member.encode("utf-8")
    start = pos + 30 + fn_len + extra_len
    if method == zipfile.ZIP_BZIP2:
        buf[start:start + 4] = b"XXXX"
    else:
        buf[start + 4] = 0xFF
    return bytes(buf)


def _mixed_method_zip(first: tuple[str, bytes, int], rest: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo(first[0]), first[1], compress_type=first[2])
        for name, content in rest.items():
            archive.writestr(name, content)
    return buf.getvalue()


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA], ids=["bzip2", "lzma"])
def test_bzip2_and_lzma_members_read_when_intact_and_raise_damaged_when_corrupted(method: int) -> None:
    intact = zipped({"a.xml": CONTENT}, method)
    with opened(intact) as archive:
        assert archive.read("a.xml") == CONTENT
        assert archive.open("a.xml").read() == CONTENT

    corrupt = _corrupt_first_payload(intact, "a.xml", method)
    with opened(corrupt) as archive:
        for how in ("read", "stream"):
            with pytest.raises(ReadError, match="book.xlsx: a.xml is damaged") as error:
                archive.read("a.xml") if how == "read" else archive.open("a.xml").read()
            assert error.value.kind == "damaged"


def test_xlsx_and_docx_with_corrupt_bzip2_or_lzma_part_raise_damaged() -> None:
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    xl_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

    sheet_xml = (f'<worksheet xmlns="{xl_main}"><sheetData>'
                 '<row r="1"><c r="A1" t="inlineStr"><is><t>' + ("Oak " * 40) + '</t></is></c></row>'
                 "</sheetData></worksheet>").encode("utf-8")
    raw_xlsx = _mixed_method_zip(
        ("xl/worksheets/sheet1.xml", sheet_xml, zipfile.ZIP_BZIP2),
        {
            "[Content_Types].xml": b"<Types/>",
            "xl/workbook.xml": (f'<workbook xmlns="{xl_main}" xmlns:r="{r_ns}">'
                                '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>'
                                ).encode("utf-8"),
            "xl/_rels/workbook.xml.rels": (f'<Relationships xmlns="{pkg_rel}">'
                                           f'<Relationship Id="rId1" Type="{r_ns}/worksheet" '
                                           'Target="worksheets/sheet1.xml"/></Relationships>').encode("utf-8"),
        },
    )
    bad_xlsx = _corrupt_first_payload(raw_xlsx, "xl/worksheets/sheet1.xml", zipfile.ZIP_BZIP2)
    with pytest.raises(ReadError) as err_xlsx:
        list(XLSX.read(given(bad_xlsx, "bad.xlsx"), DEFAULTS))
    assert err_xlsx.value.kind == "damaged"

    doc_xml = f'<w:document xmlns:w="{w_ns}"><w:body><w:p><w:r><w:t>' + ("Park " * 40) + "</w:t></w:r></w:p></w:body>"
    raw_docx = _mixed_method_zip(
        ("word/document.xml", (doc_xml + "</w:document>").encode("utf-8"), zipfile.ZIP_LZMA),
        {
            "_rels/.rels": (f'<Relationships xmlns="{pkg_rel}">'
                            f'<Relationship Id="rId1" Type="{r_ns}/officeDocument" Target="word/document.xml"/>'
                            "</Relationships>").encode("utf-8"),
        },
    )
    bad_docx = _corrupt_first_payload(raw_docx, "word/document.xml", zipfile.ZIP_LZMA)
    with pytest.raises(ReadError) as err_docx:
        list(DOCX.read(given(bad_docx, "bad.docx"), DEFAULTS))
    assert err_docx.value.kind == "damaged"


def _local_span(data: bytes, member: str) -> tuple[int, int, int]:
    """(local_header_offset, payload_offset, central_directory_offset) of `member` in a zip blob."""
    target = member.encode("utf-8")
    pos = 0
    while (pos := data.find(LOCAL, pos)) != -1:
        fn_len = int.from_bytes(data[pos + 26:pos + 28], "little")
        extra_len = int.from_bytes(data[pos + 28:pos + 30], "little")
        if data[pos + 30:pos + 30 + fn_len] == target:
            cd_start = data.find(CENTRAL)
            assert cd_start != -1
            return pos, pos + 30 + fn_len + extra_len, cd_start
        pos += 4
    raise AssertionError(f"member {member} not found")


def _corrupt_local_header(data: bytes, member: str, kind: str) -> bytes:
    buf = bytearray(data)
    target = member.encode("utf-8")
    local_pos, _, _ = _local_span(data, member)
    if kind == "magic":
        buf[local_pos:local_pos + 4] = b"PK\x00\x00"
    elif kind == "differ":
        buf[local_pos + 30] ^= 0x01
    elif kind == "overlap":
        pos, other_cds = 0, []
        while (pos := buf.find(CENTRAL, pos)) != -1:
            fn_len = int.from_bytes(buf[pos + 28:pos + 30], "little")
            if buf[pos + 46:pos + 46 + fn_len] != target:
                other_cds.append(pos)
            pos += 4
        assert other_cds
        buf[other_cds[-1] + 42:other_cds[-1] + 46] = (local_pos + 1).to_bytes(4, "little")
    else:
        raise AssertionError(f"unknown kind {kind}")
    return bytes(buf)


def _range_fault_input(
    data: bytes, name: str, start: int, end: int, action: BaseException | bytes,
) -> Input:
    """An Input whose stream raises `action` or returns `action` (e.g. b'') when reading within [start, end)."""
    class _FaultStream(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            pos = self.tell()
            if start <= pos < end:
                if isinstance(action, BaseException):
                    raise action
                return action
            return super().read(size)

    return Input(name, len(data), lambda: _FaultStream(data))


@pytest.mark.parametrize("kind", ["magic", "differ", "overlap"])
def test_corrupt_local_header_messages_raise_damaged_in_safezip(kind: str) -> None:
    raw = zipped({"p0.xml": b"<p/>", "a.xml": CONTENT})
    corrupt = _corrupt_local_header(raw, "a.xml", kind)
    expected_msg = {"magic": "Bad magic number", "differ": "differ", "overlap": "Overlapped entries"}[kind]
    with zipfile.ZipFile(io.BytesIO(corrupt)) as zf:
        with pytest.raises(zipfile.BadZipFile, match=expected_msg):
            zf.open("a.xml")

    with opened(corrupt) as archive:
        for how in ("read", "stream"):
            with pytest.raises(ReadError, match="book.xlsx: a.xml is damaged") as error:
                archive.read("a.xml") if how == "read" else archive.open("a.xml")
            assert error.value.kind == "damaged"


@pytest.mark.parametrize("kind", ["magic", "differ", "overlap"])
def test_xlsx_docx_and_ods_raise_damaged_on_corrupt_local_headers_in_read_and_resolve(kind: str) -> None:
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    xl_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    office_ns = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    table_ns = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
    text_ns = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"

    raw_xlsx = zipped({
        "[Content_Types].xml": b"<Types/>",
        "xl/workbook.xml": (f'<workbook xmlns="{xl_main}" xmlns:r="{r_ns}">'
                            '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>').encode("utf-8"),
        "xl/_rels/workbook.xml.rels": (f'<Relationships xmlns="{pkg_rel}">'
                                       f'<Relationship Id="rId1" Type="{r_ns}/worksheet" '
                                       'Target="worksheets/sheet1.xml"/></Relationships>').encode("utf-8"),
        "xl/worksheets/sheet1.xml": (f'<worksheet xmlns="{xl_main}"><sheetData>'
                                     '<row r="1"><c r="A1" t="inlineStr"><is><t>Oak</t></is></c></row>'
                                     "</sheetData></worksheet>").encode("utf-8"),
        "unused.xml": b"<u/>",
    })
    raw_docx = zipped({
        "_rels/.rels": (f'<Relationships xmlns="{pkg_rel}">'
                        f'<Relationship Id="rId1" Type="{r_ns}/officeDocument" Target="word/document.xml"/>'
                        "</Relationships>").encode("utf-8"),
        "word/document.xml": (f'<w:document xmlns:w="{w_ns}"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p>'
                              "</w:body></w:document>").encode("utf-8"),
        "unused.xml": b"<u/>",
    })
    raw_ods = zipped({
        "mimetype": b"application/vnd.oasis.opendocument.spreadsheet",
        "content.xml": (f'<office:document-content xmlns:office="{office_ns}" xmlns:table="{table_ns}" '
                        f'xmlns:text="{text_ns}"><office:body><office:spreadsheet>'
                        '<table:table table:name="S1"><table:table-row>'
                        '<table:table-cell office:value-type="string"><text:p>Elm</text:p></table:table-cell>'
                        "</table:table-row></table:table></office:spreadsheet></office:body>"
                        "</office:document-content>").encode("utf-8"),
        "unused.xml": b"<u/>",
    })

    cases = [
        (XLSX, _corrupt_local_header(raw_xlsx, "xl/worksheets/sheet1.xml", kind), "book.xlsx", SheetRow("S1", 1)),
        (DOCX, _corrupt_local_header(raw_docx, "word/document.xml", kind), "doc.docx", Line(1)),
        (ODS, _corrupt_local_header(raw_ods, "content.xml", kind), "book.ods", SheetRow("S1", 1)),
    ]
    for spec, bad, name, loc in cases:
        inp = given(bad, name)
        with pytest.raises(ReadError) as err_read:
            list(spec.read(inp, DEFAULTS))
        assert err_read.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            spec.resolve(inp, loc, DEFAULTS)
        assert err_res.value.kind == "damaged"


def test_safezip_translates_zlib_eof_and_not_implemented_errors() -> None:
    raw = zipped({"a.xml": CONTENT})
    local_pos, payload_pos, cd_pos = _local_span(raw, "a.xml")

    bad_zlib = bytearray(raw)
    bad_zlib[payload_pos:payload_pos + 4] = b"\xff\xff\xff\xff"
    with opened(bytes(bad_zlib)) as archive, pytest.raises(ReadError) as err_z:
        archive.read("a.xml")
    assert err_z.value.kind == "damaged"

    eof_inp = _range_fault_input(raw, "eof.zip", payload_pos, cd_pos, b"")
    with SafeZip(eof_inp, DEFAULTS) as archive, pytest.raises(ReadError) as err_eof:
        archive.read("a.xml")
    assert err_eof.value.kind == "damaged"

    ver99 = bytearray(raw)
    ver99[cd_pos + 6:cd_pos + 8] = (99).to_bytes(2, "little")
    with pytest.raises(ReadError, match="uses a zip feature no reader knows") as err_ver:
        opened(bytes(ver99))
    assert err_ver.value.kind == "unsupported"

    patched_flags = patched(raw, "flags", 0x20)
    assert local_pos == 0
    with opened(patched_flags) as archive, pytest.raises(ReadError) as err_flag5:
        archive.open("a.xml")
    assert err_flag5.value.kind == "unsupported"


def test_safezip_and_readers_propagate_disk_oserror_while_keeping_bzip2_damaged() -> None:
    eio = OSError(errno.EIO, "Input/output error")

    raw_def = zipped({"a.xml": CONTENT}, zipfile.ZIP_DEFLATED)
    _, _, cd_pos = _local_span(raw_def, "a.xml")
    init_eio = _range_fault_input(raw_def, "init.zip", cd_pos, cd_pos + 1, eio)
    with pytest.raises(OSError) as err_init:
        SafeZip(init_eio, DEFAULTS)
    assert err_init.value.errno == errno.EIO

    raw_open = zipped({"a.xml": CONTENT}, zipfile.ZIP_DEFLATED)
    lpos, ppos, cd_pos_open = _local_span(raw_open, "a.xml")
    open_eio = _range_fault_input(raw_open, "open.zip", lpos, ppos, eio)
    with SafeZip(open_eio, DEFAULTS) as archive, pytest.raises(OSError) as err_open:
        archive.open("a.xml")
    assert err_open.value.errno == errno.EIO
    assert cd_pos_open > ppos

    for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
        raw_m = zipped({"a.xml": CONTENT}, method)
        _, m_payload, m_cd = _local_span(raw_m, "a.xml")
        inp_m = _range_fault_input(raw_m, "m.zip", m_payload, m_cd, eio)
        with SafeZip(inp_m, DEFAULTS) as archive:
            with pytest.raises(OSError) as err_read:
                archive.read("a.xml")
            assert err_read.value.errno == errno.EIO
            with pytest.raises(OSError) as err_stream:
                archive.open("a.xml").read()
            assert err_stream.value.errno == errno.EIO

    no_errno_inp = _range_fault_input(raw_def, "noerrno.zip", _local_span(raw_def, "a.xml")[1], cd_pos,
                                      OSError("stream broken"))
    with SafeZip(no_errno_inp, DEFAULTS) as archive, pytest.raises(OSError, match="stream broken") as err_ne:
        archive.read("a.xml")
    assert err_ne.value.errno is None

    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    xl_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    office_ns = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    table_ns = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
    text_ns = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"

    raw_xlsx = _mixed_method_zip(
        ("xl/worksheets/sheet1.xml", (f'<worksheet xmlns="{xl_main}"><sheetData>'
                                      '<row r="1"><c r="A1" t="inlineStr"><is><t>' + ("Oak " * 40) +
                                      "</t></is></c></row></sheetData></worksheet>").encode("utf-8"),
         zipfile.ZIP_BZIP2),
        {
            "[Content_Types].xml": b"<Types/>",
            "xl/workbook.xml": (f'<workbook xmlns="{xl_main}" xmlns:r="{r_ns}">'
                                '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>'
                                ).encode("utf-8"),
            "xl/_rels/workbook.xml.rels": (f'<Relationships xmlns="{pkg_rel}">'
                                           f'<Relationship Id="rId1" Type="{r_ns}/worksheet" '
                                           'Target="worksheets/sheet1.xml"/></Relationships>').encode("utf-8"),
        },
    )
    _, xp, xcd = _local_span(raw_xlsx, "xl/worksheets/sheet1.xml")
    with pytest.raises(OSError) as err_x:
        list(XLSX.read(_range_fault_input(raw_xlsx, "bad.xlsx", xp, xcd, eio), DEFAULTS))
    assert err_x.value.errno == errno.EIO

    raw_docx = zipped({
        "_rels/.rels": (f'<Relationships xmlns="{pkg_rel}">'
                        f'<Relationship Id="rId1" Type="{r_ns}/officeDocument" Target="word/document.xml"/>'
                        "</Relationships>").encode("utf-8"),
        "word/document.xml": (f'<w:document xmlns:w="{w_ns}"><w:body><w:p><w:r><w:t>' + ("Park " * 40) +
                              "</t></w:r></w:p></w:body></w:document>").encode("utf-8"),
    })
    _, dp, dcd = _local_span(raw_docx, "word/document.xml")
    with pytest.raises(OSError) as err_d:
        list(DOCX.read(_range_fault_input(raw_docx, "bad.docx", dp, dcd, eio), DEFAULTS))
    assert err_d.value.errno == errno.EIO

    raw_ods = zipped({
        "mimetype": b"application/vnd.oasis.opendocument.spreadsheet",
        "content.xml": (f'<office:document-content xmlns:office="{office_ns}" xmlns:table="{table_ns}" '
                        f'xmlns:text="{text_ns}"><office:body><office:spreadsheet>'
                        '<table:table table:name="S1"><table:table-row>'
                        '<table:table-cell office:value-type="string"><text:p>' + ("Elm " * 40) +
                        "</text:p></table:table-cell></table:table-row></table:table>"
                        "</office:spreadsheet></office:body></office:document-content>").encode("utf-8"),
    })
    _, op, ocd = _local_span(raw_ods, "content.xml")
    with pytest.raises(OSError) as err_o:
        list(ODS.read(_range_fault_input(raw_ods, "bad.ods", op, ocd, eio), DEFAULTS))
    assert err_o.value.errno == errno.EIO


def test_safezip_errors_carry_no_chained_context() -> None:
    raw = zipped({"p0.xml": b"<p/>", "a.xml": CONTENT})
    cd_pos = _local_span(raw, "a.xml")[2]
    ver99 = bytearray(raw)
    ver99[cd_pos + 6:cd_pos + 8] = (99).to_bytes(2, "little")

    for bad in (b"not-a-zip", bytes(ver99)):
        with pytest.raises(ReadError) as err_init:
            SafeZip(given(bad, "bad.zip"), DEFAULTS)
        assert err_init.value.__context__ is None and err_init.value.__cause__ is None

    with SafeZip(given(_corrupt_local_header(raw, "a.xml", "magic"), "badhdr.zip"), DEFAULTS) as archive:
        with pytest.raises(ReadError) as err_open:
            archive.open("a.xml")
        assert err_open.value.__context__ is None and err_open.value.__cause__ is None

    with SafeZip(given(patched(raw, "method", 9), "m9.zip"), DEFAULTS) as archive:
        with pytest.raises(ReadError) as err_m9:
            archive.open("p0.xml")
        assert err_m9.value.__context__ is None and err_m9.value.__cause__ is None

    bad_def = bytearray(raw)
    p_def = _local_span(raw, "a.xml")[1]
    bad_def[p_def:p_def + 4] = b"\xff\xff\xff\xff"
    bad_bz2 = _corrupt_first_payload(zipped({"a.xml": CONTENT}, zipfile.ZIP_BZIP2), "a.xml", zipfile.ZIP_BZIP2)
    for bad_stream in (bytes(bad_def), bad_bz2):
        with SafeZip(given(bad_stream, "badstream.zip"), DEFAULTS) as archive:
            with pytest.raises(ReadError) as err_read:
                archive.read("a.xml")
            assert err_read.value.__context__ is None and err_read.value.__cause__ is None


def test_safezip_header_offset_boundaries_and_utf8_or_value_errors(tmp_path: Path) -> None:
    raw = zipped({"ok.xml": b"<a/>", "second.xml": b"<b/>"})
    with opened(raw) as ok_archive:
        infos = ok_archive.infolist()
        assert infos[0].header_offset == 0
        assert 0 < infos[1].header_offset < len(raw)

    eocd = raw.rfind(b"PK\x05\x06")
    cd_off = int.from_bytes(raw[eocd + 16:eocd + 20], "little")
    neg_off = bytearray(raw)
    neg_off[eocd + 16:eocd + 20] = (cd_off + 1).to_bytes(4, "little")
    assert zipfile.ZipFile(io.BytesIO(bytes(neg_off))).infolist()[0].header_offset == -1

    c1 = raw.find(CENTRAL)
    c2 = raw.find(CENTRAL, c1 + 4)
    at_size = bytearray(raw)
    at_size[c2 + 42:c2 + 46] = len(raw).to_bytes(4, "little")
    past_size = bytearray(raw)
    past_size[c2 + 42:c2 + 46] = (len(raw) + 50).to_bytes(4, "little")

    bad_utf8_cd = bytearray(raw)
    bad_utf8_cd[c1 + 8:c1 + 10] = (0x800).to_bytes(2, "little")
    bad_utf8_cd[c1 + 46] = 0xFF

    for idx, blob in enumerate((bytes(neg_off), bytes(at_size), bytes(past_size), bytes(bad_utf8_cd))):
        disk = tmp_path / f"bad_{idx}.zip"
        disk.write_bytes(blob)
        for inp in (given(blob, f"bad_{idx}.xlsx"), Input.from_path(disk)):
            with pytest.raises(ReadError) as err:
                SafeZip(inp, DEFAULTS)
            assert err.value.kind == "damaged"
            assert err.value.__context__ is None and err.value.__cause__ is None

    l1 = raw.find(LOCAL)
    bad_utf8_local = bytearray(raw)
    bad_utf8_local[l1 + 6:l1 + 8] = (0x800).to_bytes(2, "little")
    bad_utf8_local[l1 + 30] = 0xFF
    with opened(bytes(bad_utf8_local)) as archive:
        with pytest.raises(ReadError) as err_lopen:
            archive.open("ok.xml")
        assert err_lopen.value.kind == "damaged"
        assert err_lopen.value.__context__ is None and err_lopen.value.__cause__ is None
        with pytest.raises(ReadError) as err_lread:
            archive.read("ok.xml")
        assert err_lread.value.kind == "damaged"

    raw_single = zipped({"a.xml": CONTENT})
    cd_single = _local_span(raw_single, "a.xml")[2]
    val_err_inp = _range_fault_input(raw_single, "seek_val.xlsx", cd_single, cd_single + 1, ValueError("bad seek"))
    with pytest.raises(ReadError) as err_val:
        SafeZip(val_err_inp, DEFAULTS)
    assert err_val.value.kind == "damaged"
    assert err_val.value.__context__ is None and err_val.value.__cause__ is None
