"""Streamed ZIP archive reader over SafeZip and existing source readers (#653, 19.11.2026).

Checks every central-directory entry through SafeZip before unpacking (including each STORED nested archive's own
entry and size), replaces expanded nested-archive entries with their inner members in the cumulative budget up to
`settings.max_zip_depth` levels deep, validates member paths against traversal, drive letters, backslashes, duplicates,
and uncitable names, streams members lazily so only one whole-read member is held in memory at a time, fails the whole
archive as `damaged` when container structure or member transport fails (bad CRC, wrong size, truncated or broken
compressed stream, invalid local header) and as `too_large` when any member is `too_large`, emits
`"skipped member"` or `"partially read member"` notes at `Member(path, Pointer())` when a member is encrypted, uses an
unknown compression method, or cannot be read by its format reader, resolves only the cited member, and cites every
piece with `Member(path, inner_locator)`.
"""

import io
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import BinaryIO

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Line, Locator, Member, Pointer, can_format
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.ziplimits import ENCRYPTED, SafeZip

_WHOLE_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"SQLite format 3\x00", b"%PDF-")


@dataclass
class _PathRegistry:
    explicit: set[str] = field(default_factory=set)
    files: set[str] = field(default_factory=set)
    ancestors: set[str] = field(default_factory=set)


@dataclass
class _Budget:
    """Cumulative archive limits across the outer archive and expanded nested ZIPs; each archive also passes SafeZip's
    own checks first, so a STORED nested archive still counts toward its container's limits."""

    members: int = 0
    total_bytes: int = 0

    def add_archive(
        self, infos: list[zipfile.ZipInfo], settings: ReaderSettings, archive_name: str,
        *, replaced_size: int | None = None,
    ) -> None:
        if replaced_size is not None:
            self.members -= 1
            self.total_bytes -= replaced_size
        self.members += len(infos)
        if self.members > settings.max_zip_members:
            raise ReadError("too_large", f"{archive_name} has {self.members} members, over the limit of "
                                         f"{settings.max_zip_members}.")
        self.total_bytes += sum(info.file_size for info in infos)
        if self.total_bytes > settings.max_zip_total_bytes:
            raise ReadError("too_large", f"{archive_name} unpacks to {self.total_bytes} bytes, over the limit of "
                                         f"{settings.max_zip_total_bytes}.")


def _validate_rel_path(orig_name: str, raw_name: str, is_dir: bool, size: int, archive_name: str) -> str:
    if is_dir and size != 0:
        raise ReadError("damaged", f"{archive_name} has a non-empty directory entry.")
    if "\\" in orig_name or "\x00" in orig_name:
        raise ReadError("damaged", f"{archive_name} has an unsafe member path.")
    rel = raw_name[:-1] if is_dir else raw_name
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ReadError("damaged", f"{archive_name} has an unsafe member path.")
    first = parts[0]
    if len(first) >= 2 and first[1] == ":" and first[0].isascii() and first[0].isalpha():
        raise ReadError("damaged", f"{archive_name} has an unsafe member path.")
    if not can_format(Member(rel, Line(1))):
        raise ReadError("damaged", f"{archive_name} has an uncitable member name.")
    return rel


def _register_path(registry: _PathRegistry, prefix: str, rel_path: str, is_dir: bool, archive_name: str) -> str:
    full_path = f"{prefix}/{rel_path}" if prefix else rel_path
    if full_path in registry.explicit or full_path in registry.ancestors:
        raise ReadError("damaged", f"{archive_name} has duplicate or conflicting member paths.")
    parts = rel_path.split("/")
    for idx in range(1, len(parts)):
        sub = "/".join(parts[:idx])
        anc = f"{prefix}/{sub}" if prefix else sub
        if anc in registry.files:
            raise ReadError("damaged", f"{archive_name} has duplicate or conflicting member paths.")
        registry.ancestors.add(anc)
    registry.explicit.add(full_path)
    if not is_dir:
        registry.files.add(full_path)
    return full_path


def _detect_member(inp: Input, settings: ReaderSettings) -> tuple[ReaderSpec | None, tuple[str, str] | None]:
    from genai_skopje.readers.dispatch import choose_reader

    too_large_msg: str | None = None
    try:
        return choose_reader(inp, settings), None
    except ReadError as err:
        if err.kind != "too_large":
            return None, (err.kind, str(err))
        too_large_msg = str(err)
    raise ReadError("too_large", too_large_msg)


class _ArchiveTransportError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message


class _TransportStream(io.BufferedIOBase):
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        transport_msg: str | None = None
        try:
            return self._stream.read(size)
        except ReadError as err:
            transport_msg = str(err)
        raise _ArchiveTransportError(transport_msg)

    read1 = read

    def close(self) -> None:
        self._stream.close()
        super().close()


def _open_member_stream(package: SafeZip, info: zipfile.ZipInfo) -> BinaryIO:
    transport_msg: str | None = None
    member_err: tuple[str, str] | None = None
    stream: BinaryIO | None = None
    try:
        stream = package.open(info.filename)
    except ReadError as err:
        if err.kind == "damaged" and not (info.flag_bits & ENCRYPTED):
            transport_msg = str(err)
        else:
            member_err = (err.kind, str(err))
    if transport_msg is not None:
        raise _ArchiveTransportError(transport_msg)
    if member_err is not None:
        raise ReadError(*member_err)
    assert stream is not None
    return _TransportStream(stream)


def _validate_archive_infos(
    package: SafeZip, settings: ReaderSettings, prefix: str, registry: _PathRegistry, budget: _Budget,
    *, replaced_size: int | None = None,
) -> list[tuple[zipfile.ZipInfo, str]]:
    infos = package.infolist()
    budget.add_archive(infos, settings, package.inp.name, replaced_size=replaced_size)
    files: list[tuple[zipfile.ZipInfo, str]] = []
    for info in infos:
        rel_path = _validate_rel_path(info.orig_filename, info.filename, info.is_dir(), info.file_size,
                                      package.inp.name)
        full_path = _register_path(registry, prefix, rel_path, info.is_dir(), package.inp.name)
        if not info.is_dir():
            files.append((info, full_path))
    return files


def _prepare_member(
    package: SafeZip, info: zipfile.ZipInfo, full_path: str, settings: ReaderSettings,
) -> tuple[Input, ReaderSpec | None, bool, str | None]:
    from genai_skopje.readers.dispatch import MAGIC_HEAD_BYTES

    stream_inp = Input(full_path, info.file_size, lambda p=package, i=info: _open_member_stream(p, i))
    try:
        head = stream_inp.head(max(settings.sniff_bytes, MAGIC_HEAD_BYTES))
    except ReadError as err:
        return stream_inp, None, False, str(err)
    if head.startswith(_WHOLE_MAGICS):
        raw = package.read(info.filename)
        assert raw is not None
        member_inp = Input.from_bytes(raw, full_path)
    else:
        member_inp = stream_inp
    spec, err_info = _detect_member(member_inp, settings)
    if err_info is None:
        return member_inp, None if spec is ZIP else spec, spec is ZIP, None
    return member_inp, None, False, err_info[1]


def _deep_archive_message(full_path: str, max_depth: int) -> str:
    unit = "level" if max_depth == 1 else "levels"
    return f"{full_path} nests a zip archive deeper than {max_depth} {unit}."


def _member_note(message: str, *, partial: bool) -> str:
    prefix = "partially read member: " if partial else "skipped member: "
    return prefix + " ".join(message.split())


def _chunked(locator: Locator, text: str, limit: int) -> Iterator[Piece]:
    for start in range(0, len(text), limit):
        yield Piece(locator, text[start:start + limit], (), start > 0)


def _read_member_pieces(
    full_path: str, member_inp: Input, spec: ReaderSpec | None, note: str | None, settings: ReaderSettings,
) -> Iterator[Piece]:
    if note is not None:
        yield from _chunked(Member(full_path, Pointer()), _member_note(note, partial=False),
                            settings.max_chunk_chars)
        return
    assert spec is not None
    partial = False
    failed: tuple[str, str] | None = None
    try:
        for piece in spec.read(member_inp, settings):
            partial = True
            yield Piece(Member(full_path, piece.locator), piece.text, piece.fields, piece.continued)
    except ReadError as read_err:
        failed = (read_err.kind, str(read_err))
    if failed is not None:
        kind, message = failed
        if kind == "too_large":
            raise ReadError("too_large", message)
        yield from _chunked(Member(full_path, Pointer()), _member_note(message, partial=partial),
                            settings.max_chunk_chars)


def _iter_entry(
    package: SafeZip, info: zipfile.ZipInfo, full_path: str, settings: ReaderSettings, *,
    depth: int, registry: _PathRegistry, budget: _Budget,
) -> Iterator[Piece]:
    member_inp, spec, nested, note = _prepare_member(package, info, full_path, settings)
    if nested:
        if depth >= settings.max_zip_depth:
            yield from _chunked(Member(full_path, Pointer()),
                                _member_note(_deep_archive_message(full_path, settings.max_zip_depth), partial=False),
                                settings.max_chunk_chars)
            return
        with SafeZip(member_inp, settings) as nested_pkg:
            inner_files = _validate_archive_infos(nested_pkg, settings, full_path, registry, budget,
                                                  replaced_size=info.file_size)
            yield from _iter_archive(nested_pkg, inner_files, settings, depth=depth + 1, registry=registry,
                                     budget=budget)
        return
    yield from _read_member_pieces(full_path, member_inp, spec, note, settings)


def _iter_archive(
    package: SafeZip, files: list[tuple[zipfile.ZipInfo, str]], settings: ReaderSettings, *,
    depth: int, registry: _PathRegistry, budget: _Budget,
) -> Iterator[Piece]:
    for info, full_path in files:
        yield from _iter_entry(package, info, full_path, settings, depth=depth, registry=registry, budget=budget)


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    registry, budget = _PathRegistry(), _Budget()
    damaged_msg: str | None = None
    try:
        with SafeZip(inp, settings) as package:
            files = _validate_archive_infos(package, settings, "", registry, budget)
            yield from _iter_archive(package, files, settings, depth=0, registry=registry, budget=budget)
    except _ArchiveTransportError as transport:
        damaged_msg = transport.message
    if damaged_msg is not None:
        raise ReadError("damaged", damaged_msg)


def _resolve_note(message: str, inner: Locator, limit: int) -> str | None:
    if isinstance(inner, Pointer) and not inner.tokens:
        return _member_note(message, partial=False)[:limit]
    return None


def _note_piece(full_path: str, member_inp: Input, spec: ReaderSpec, settings: ReaderSettings) -> str | None:
    for piece in _read_member_pieces(full_path, member_inp, spec, None, settings):
        if piece.locator == Member(full_path, Pointer()):
            return piece.text
    return None


def _resolve_prepared(
    full_path: str, member_inp: Input, spec: ReaderSpec | None, note: str | None, inner: Locator,
    settings: ReaderSettings,
) -> str | None:
    if note is not None:
        return _resolve_note(note, inner, settings.max_chunk_chars)
    assert spec is not None
    is_top_pointer = isinstance(inner, Pointer) and not inner.tokens
    failed: tuple[str, str] | None = None
    resolved: str | None = None
    try:
        resolved = spec.resolve(member_inp, inner, settings)
    except ReadError as resolve_err:
        failed = (resolve_err.kind, str(resolve_err))
    if failed is not None:
        kind, message = failed
        if kind == "too_large":
            raise ReadError("too_large", message)
    if resolved is None and is_top_pointer:
        return _note_piece(full_path, member_inp, spec, settings)
    return resolved


def _resolve_in_archive(
    package: SafeZip, files: list[tuple[zipfile.ZipInfo, str]], want_member: str, inner: Locator,
    settings: ReaderSettings, *, depth: int, registry: _PathRegistry, budget: _Budget,
) -> str | None:
    direct = next(((info, fp) for info, fp in files if fp == want_member), None)
    if direct is not None:
        info, full_path = direct
        member_inp, spec, nested, note = _prepare_member(package, info, full_path, settings)
        if nested:
            if depth >= settings.max_zip_depth:
                return _resolve_note(_deep_archive_message(full_path, settings.max_zip_depth),
                                     inner, settings.max_chunk_chars)
            with SafeZip(member_inp, settings) as nested_pkg:
                _validate_archive_infos(nested_pkg, settings, full_path, registry, budget,
                                        replaced_size=info.file_size)
            return None
        return _resolve_prepared(full_path, member_inp, spec, note, inner, settings)
    if depth >= settings.max_zip_depth:
        return None
    parent = next(((info, fp) for info, fp in files if want_member.startswith(fp + "/")), None)
    if parent is None:
        return None
    info, full_path = parent
    member_inp, _, nested, _ = _prepare_member(package, info, full_path, settings)
    if not nested:
        return None
    with SafeZip(member_inp, settings) as nested_pkg:
        inner_files = _validate_archive_infos(nested_pkg, settings, full_path, registry, budget,
                                              replaced_size=info.file_size)
        return _resolve_in_archive(nested_pkg, inner_files, want_member, inner, settings,
                                   depth=depth + 1, registry=registry, budget=budget)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    registry, budget = _PathRegistry(), _Budget()
    damaged_msg: str | None = None
    try:
        with SafeZip(inp, settings) as package:
            files = _validate_archive_infos(package, settings, "", registry, budget)
            if not isinstance(locator, Member):
                return None
            return _resolve_in_archive(package, files, locator.member, locator.locator, settings,
                                       depth=0, registry=registry, budget=budget)
    except _ArchiveTransportError as transport:
        damaged_msg = transport.message
    raise ReadError("damaged", damaged_msg)


ZIP = ReaderSpec("zip", 1, _read, _resolve, None)
