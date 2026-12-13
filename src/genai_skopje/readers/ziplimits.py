"""The limits of a zip package such as a workbook (package B1b, 15.11.2026).

The central directory is checked before anything is unpacked: the number of members, the size of each and of all,
and the compression ratio of the members above zip_ratio_min_bytes; over a limit is too_large. Members are read in
memory or as a stream, never written to the disk, so a member named "../x" goes nowhere. A member that is encrypted,
or whose data does not fit its stated size or checksum, is damaged.
"""

from collections.abc import Callable
import io
import lzma
import zipfile
import zlib
from typing import BinaryIO, TypeVar

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input, ReadError

ENCRYPTED = 0x1
# What zipfile and its decompressors raise on corrupt structure, truncated streams, broken data, bad seeks, or UTF-8.
_ZIP_DATA_ERRORS = (zipfile.BadZipFile, EOFError, zlib.error, lzma.LZMAError, ValueError)
_T = TypeVar("_T")


def _zip_call(
    action: Callable[[], _T], damaged_message: str, unsupported_message: str, *, bzip2: bool = False,
) -> _T:
    failure: tuple[str, str] | None = None
    try:
        return action()
    except NotImplementedError:
        failure = ("unsupported", unsupported_message)
    except _ZIP_DATA_ERRORS:
        failure = ("damaged", damaged_message)
    except OSError as err:
        # bz2.BZ2Decompressor raises plain OSError("Invalid data stream") with errno=None on corrupt bzip2 data;
        # real I/O failures carry an errno and non-bzip2 members must always propagate OSError to the caller.
        if bzip2 and err.errno is None:
            failure = ("damaged", damaged_message)
        else:
            raise
    raise ReadError(*failure)


class SafeZip:
    def __init__(self, inp: Input, settings: ReaderSettings) -> None:
        self.inp, self.settings = inp, settings
        self._handle = inp.open()
        try:
            self._archive = _zip_call(
                lambda: zipfile.ZipFile(self._handle),
                f"{inp.name} cannot be opened as a zip package.",
                f"{inp.name} uses a zip feature no reader knows.",
            )
        except BaseException:
            self._handle.close()
            raise
        self._members = {info.filename: info for info in self.infolist()}
        try:
            self._check()
        except ReadError:
            self.close()
            raise

    def infolist(self) -> list[zipfile.ZipInfo]:
        return self._archive.infolist()

    def _check(self) -> None:
        settings, name, infos = self.settings, self.inp.name, self.infolist()
        if len(infos) > settings.max_zip_members:
            raise ReadError("too_large", f"{name} has {len(infos)} members, over the limit of "
                                         f"{settings.max_zip_members}.")
        for info in infos:
            if info.header_offset < 0 or info.header_offset >= self.inp.size:
                raise ReadError("damaged", f"{name} has a member header outside the archive.")
            if info.file_size > settings.max_zip_member_bytes:
                raise ReadError("too_large", f"{name} has a member of {info.file_size} bytes, over the limit of "
                                             f"{settings.max_zip_member_bytes}.")
            if info.file_size > settings.zip_ratio_min_bytes and \
                    info.file_size > settings.max_zip_ratio * info.compress_size:
                raise ReadError("too_large", f"{name} has a member compressed more than {settings.max_zip_ratio} "
                                             f"times.")
        total = sum(info.file_size for info in infos)
        if total > settings.max_zip_total_bytes:
            raise ReadError("too_large", f"{name} unpacks to {total} bytes, over the limit of "
                                         f"{settings.max_zip_total_bytes}.")

    def __enter__(self) -> "SafeZip":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._archive.close()
        self._handle.close()

    def names(self) -> list[str]:
        return list(self._members)

    def has(self, member: str) -> bool:
        return member in self._members

    def open(self, member: str) -> BinaryIO:
        """A member as a stream; a missing member is damaged: the package lacks a part it names."""
        info = self._info(member)
        where = self._where(member)
        stream = _zip_call(
            lambda: self._archive.open(info),
            f"{where} is damaged: its local header does not match its directory entry.",
            f"{where} uses a compression method no reader knows.",
        )
        return _Checked(stream, where, info.file_size, bzip2=info.compress_type == zipfile.ZIP_BZIP2)

    def read(self, member: str, required: bool = True) -> bytes | None:
        """A member whole, up to max_zip_memory_bytes; None for a missing member that is not required."""
        if not required and member not in self._members:
            return None
        info = self._info(member)
        if info.file_size > self.settings.max_zip_memory_bytes:
            raise ReadError("too_large", f"{self._where(member)} has {info.file_size} bytes, over the limit of "
                                         f"{self.settings.max_zip_memory_bytes} for reading it whole.")
        with self.open(member) as stream:
            return stream.read()

    def _info(self, member: str) -> zipfile.ZipInfo:
        if member not in self._members:
            raise ReadError("damaged", f"{self.inp.name} has no part {member}.")
        info = self._members[member]
        if info.flag_bits & ENCRYPTED:
            raise ReadError("damaged", f"{self._where(member)} is encrypted.")
        return info

    def _where(self, member: str) -> str:
        return f"{self.inp.name}: {member}"


class _Checked(io.RawIOBase):
    """A member stream whose data errors are damaged read errors. zipfile stops at the stated size and checks the
    CRC there, which finds data longer than stated; data that ends before its stated size is counted here."""

    def __init__(self, stream: BinaryIO, where: str, size: int, *, bzip2: bool = False) -> None:
        self._stream, self._where, self._size, self._bzip2, self._count = stream, where, size, bzip2, 0
        self._damaged_msg = f"{where} is damaged: its data does not fit its size or checksum."

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        data = _zip_call(
            lambda: self._stream.read(size),
            self._damaged_msg,
            f"{self._where} uses a compression method no reader knows.",
            bzip2=self._bzip2,
        )
        self._count += len(data)
        if (size < 0 or (size and not data)) and self._count != self._size:
            raise ReadError("damaged", self._damaged_msg)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self) -> None:
        self._stream.close()
        super().close()
