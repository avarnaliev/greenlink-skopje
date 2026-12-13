"""The cache of pieces (package B1b, 15.11.2026): a complete read is written to <cache>/<sha256>/ and read back
instead of the source; anything incomplete, damaged or written by other code or settings is never used."""

import dataclasses
import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path

import pytest

from genai_skopje import sources
from genai_skopje.config import ENV_VAR, ReaderSettings
from genai_skopje.dataset import DataError, Source, load_manifest
from genai_skopje.locators import (Cell, Column, Header, Key, Line, Pointer, Row, SheetRow, evidence_problem,
                                   parse_locator)
from genai_skopje.readers import Piece, ReadError, cache, dispatch
from genai_skopje.readers.dispatch import read_source, resolve_source
from genai_skopje.readers.tables import TABLE
from readerfixtures import DEFAULTS, settings, source_dir
from test_readers_xlsx import book

TREES = b"name,height\nOak,12\nElm,9\n"
RECORDS = b'[{"i": 1, "f": 1.5, "b": true, "n": null, "x": NaN, "s": "\\u0428uma"}]'


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return source_dir(tmp_path, {"SRC_a": ("trees.csv", TREES), "SRC_r": ("records.json", RECORDS),
                                 "SRC_d": ("bad.csv", b"a,b\n1,2\n3,\x004\n")})


def read(data: Path, source_id: str, folder: Path | None, chosen=DEFAULTS) -> list:
    return list(read_source(data, load_manifest(data)[source_id], chosen, cache_dir=folder))


def files(folder: Path) -> list[Path]:
    """The files of pieces in a cache folder, temporary ones too; not the notes of verified sources."""
    if not folder.exists():
        return []
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.name != sources.META_FILE)


def lines(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def test_a_complete_read_is_written_to_the_cache_by_the_source_hash(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "cache"
    sha = load_manifest(data)["SRC_a"].sha256

    chunks = read(data, "SRC_a", folder)

    [written] = files(folder)
    assert written.parent == folder / sha
    assert re.fullmatch(r"table-v1-[0-9a-f]{16}\.jsonl\.gz", written.name)
    content = lines(written)
    assert content[:-1] == [{"l": "header", "t": "name; height", "f": []},
                            {"l": "row 1", "t": "name: Oak\nheight: 12", "f": [["name", "Oak"], ["height", "12"]]},
                            {"l": "row 2", "t": "name: Elm\nheight: 9", "f": [["name", "Elm"], ["height", "9"]]}]
    assert content[-1]["end"] == len(chunks) == 3


def test_a_read_closed_early_leaves_no_file_and_no_temporary_file(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "cache"
    chunks = read_source(data, load_manifest(data)["SRC_a"], DEFAULTS, cache_dir=folder)
    next(chunks)

    chunks.close()

    assert files(folder) == []


def test_a_read_error_half_way_leaves_no_file(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "cache"
    # The window shows no NUL, so the error comes in row 2, after two pieces were given.
    chunks = read_source(data, load_manifest(data)["SRC_d"], settings(sniff_bytes=8), cache_dir=folder)
    assert next(chunks).piece.text == "a; b"

    with pytest.raises(ReadError, match="SRC_d: bad.csv has a NUL character in row 2"):
        list(chunks)
    assert files(folder) == []


def test_without_a_cache_folder_nothing_is_written(data: Path, tmp_path: Path) -> None:
    # Guard: the cache is only ever used when a folder is given.
    before = files(tmp_path)

    read(data, "SRC_a", None)

    assert files(tmp_path) == before


def test_field_values_keep_their_types_in_the_file(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "cache"

    read(data, "SRC_r", folder)

    [written] = files(folder)
    fields = dict(lines(written)[0]["f"])
    assert [type(fields[k]) for k in "ifbns"] == [int, float, bool, type(None), str]
    assert fields["f"] == 1.5 and fields["b"] is True and math.isnan(fields["x"]) and fields["s"] == "Шuma"


def test_a_failed_rename_still_gives_the_read_and_leaves_no_file(data: Path, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "cache"

    def refuse(source, target):
        raise PermissionError("the file is open elsewhere")

    monkeypatch.setattr(cache.os, "replace", refuse)

    assert [c.piece for c in read(data, "SRC_a", folder)] == [c.piece for c in read(data, "SRC_a", None)]
    assert files(folder) == []


class _FailingGzip(gzip.GzipFile):
    def write(self, data) -> int:
        raise OSError("the disk is full")


@pytest.mark.parametrize("how", ["folder-is-a-file", "write-fails", "locator-cannot-be-written"])
def test_a_cache_that_cannot_be_written_leaves_the_read_as_it_was(data: Path, tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    folder = tmp_path / "cache"
    expected = [c.piece for c in read(data, "SRC_a", None)]
    if how == "folder-is-a-file":
        folder.write_bytes(b"")
    elif how == "write-fails":
        monkeypatch.setattr(cache.gzip, "GzipFile", _FailingGzip)
    else:
        spec = TABLE.__class__("table", 1, lambda inp, s: iter([Piece(Key("/x", "1"), "x")]), TABLE.resolve)
        monkeypatch.setattr(dispatch, "choose_reader", lambda inp, s: spec)
        expected = [Piece(Key("/x", "1"), "x")]

    assert [c.piece for c in read(data, "SRC_a", folder)] == expected
    assert [path for path in files(tmp_path / "cache") if path != folder] == []


class Spy:
    """A reader that counts its reads; it gives the pieces of the table reader."""

    def __init__(self, version: int = 1) -> None:
        self.reads = 0
        self.spec = TABLE.__class__("table", version, self.read, TABLE.resolve)

    def read(self, inp, chosen):
        self.reads += 1
        return TABLE.read(inp, chosen)


def spied(monkeypatch: pytest.MonkeyPatch, spy: Spy) -> None:
    monkeypatch.setattr(dispatch, "choose_reader", lambda inp, chosen: spy.spec)


def test_a_second_read_comes_from_the_cache_without_the_reader(data: Path, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    spy, folder = Spy(), tmp_path / "cache"
    spied(monkeypatch, spy)
    first = read(data, "SRC_a", folder)

    second = read(data, "SRC_a", folder)

    assert spy.reads == 1
    assert second == first and [c.piece for c in second] == [c.piece for c in read(data, "SRC_a", None)]


@pytest.mark.parametrize("change", ["version", "max_chunk_chars", "code"])
def test_another_reader_version_setting_or_code_reads_again(data: Path, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    spy, folder = Spy(), tmp_path / "cache"
    spied(monkeypatch, spy)
    read(data, "SRC_a", folder)
    chosen = DEFAULTS
    if change == "version":
        spied(monkeypatch, spy := Spy(version=2))
    elif change == "max_chunk_chars":
        chosen = settings(max_chunk_chars=DEFAULTS.max_chunk_chars + 1)
    else:
        monkeypatch.setattr(cache, "code_fingerprint", lambda: "other code")

    read(data, "SRC_a", folder, chosen)

    assert spy.reads == (1 if change == "version" else 2)
    assert len(files(folder)) == 2


def test_a_setting_that_does_not_change_the_pieces_keeps_the_cache(data: Path, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    spy, folder = Spy(), tmp_path / "cache"
    spied(monkeypatch, spy)
    read(data, "SRC_a", folder)

    read(data, "SRC_a", folder, settings(hash_block_bytes=DEFAULTS.hash_block_bytes + 1))

    assert spy.reads == 1


def other(value: object) -> object:
    if isinstance(value, str):
        return value + "0"
    if isinstance(value, float):
        return value / 2
    if isinstance(value, tuple):
        return value + ("ascii",)
    return value + 1


@pytest.mark.parametrize("name", [item.name for item in dataclasses.fields(ReaderSettings)])
def test_every_setting_is_in_the_fingerprint_unless_listed(name: str) -> None:
    changed = cache.fingerprint(settings(**{name: other(getattr(DEFAULTS, name))}))

    assert (changed == cache.fingerprint(DEFAULTS)) == (name in cache.NOT_IN_FINGERPRINT)


def test_the_ocr_models_folder_is_not_in_the_fingerprint_but_their_pin_is() -> None:
    # The pin names the models; where they lie changes no piece (round 013, 23.11.2026).
    assert cache.fingerprint(settings(ocr_models_dir="elsewhere/ocr")) == cache.fingerprint(DEFAULTS)
    assert cache.fingerprint(settings(ocr_models_sha256="ab" * 32)) != cache.fingerprint(DEFAULTS)


def rewrite(path: Path, change, digest: bool = False) -> None:
    """Changes the lines of a cache file and compresses it again: a valid gzip with other content. With `digest`
    the end line gets the digest of the new lines, as a file forged on purpose would have."""
    with gzip.open(path, "rb") as handle:
        content = change(handle.read().splitlines(keepends=True))
    if digest:
        body = b"".join(content[:-1])
        end = {"end": len(content) - 1, "sha256": hashlib.sha256(body).hexdigest()}
        content = content[:-1] + [json.dumps(end).encode() + b"\n"]
    path.write_bytes(gzip.compress(b"".join(content)))


DAMAGES = {
    "truncated-gzip": None,
    "bad-json-line": lambda lines: lines[:1] + [b'{"l": "row 1", "t": \n'] + lines[2:],
    "unknown-locator": lambda lines: [lines[0].replace(b'"header"', b'"chapter 3"')] + lines[1:],
    "missing-end": lambda lines: lines[:-1],
    "wrong-end": lambda lines: lines[:-1] + [lines[-1].replace(b'"end": 3', b'"end": 2')],
    "line-dropped": lambda lines: lines[:1] + lines[2:],
    "empty": lambda lines: [],
}


@pytest.mark.parametrize("damage", list(DAMAGES))
def test_a_damaged_cache_file_is_found_before_any_piece_and_rebuilt(data: Path, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch,
                                                                    damage: str) -> None:
    spy, folder = Spy(), tmp_path / "cache"
    spied(monkeypatch, spy)
    fresh = read(data, "SRC_a", folder)
    [written] = files(folder)
    if DAMAGES[damage] is None:
        written.write_bytes(written.read_bytes()[:-12])
    else:
        rewrite(written, DAMAGES[damage])

    assert read(data, "SRC_a", folder) == fresh
    assert spy.reads == 2
    assert read(data, "SRC_a", folder) == fresh and spy.reads == 2
    assert files(folder) == [written]


@pytest.mark.parametrize("damage", ["bad-json-line", "unknown-locator"])
def test_a_forged_cache_file_with_a_matching_digest_is_a_read_error(data: Path, tmp_path: Path,
                                                                     damage: str) -> None:
    # The digest finds a file that changed after it was written: cut, bit flips, an edited line. It does not stop a
    # file forged on purpose with a matching digest: well-formed lines of such a file are given as pieces, and only
    # a line that is not a piece line is a ReadError, as here.
    folder = tmp_path / "cache"
    read(data, "SRC_a", folder)
    [written] = files(folder)
    rewrite(written, DAMAGES[damage], digest=True)

    with pytest.raises(ReadError, match="SRC_a: the cache file .* is damaged") as error:
        read(data, "SRC_a", folder)
    assert error.value.kind == "damaged"


@pytest.fixture
def hashes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Every file whose SHA-256 is computed."""
    seen: list[Path] = []
    compute = sources.file_sha256
    monkeypatch.setattr(sources, "file_sha256", lambda path, block: seen.append(path) or compute(path, block))
    return seen


def source_file(data: Path, source_id: str) -> Path:
    return data / load_manifest(data)[source_id].file


def test_a_source_verified_before_with_the_same_size_and_time_is_not_hashed_again(data: Path, tmp_path: Path,
                                                                                    hashes: list[Path]) -> None:
    folder = tmp_path / "cache"
    read(data, "SRC_a", folder)

    read(data, "SRC_a", folder)

    assert len(hashes) == 1
    meta = json.loads((folder / load_manifest(data)["SRC_a"].sha256 / "meta.json").read_text(encoding="utf-8"))
    path = source_file(data, "SRC_a")
    assert meta == {str(path.resolve()): [path.stat().st_size, path.stat().st_mtime_ns]}


def test_a_source_with_another_time_is_hashed_again(data: Path, tmp_path: Path, hashes: list[Path]) -> None:
    folder, path = tmp_path / "cache", source_file(data, "SRC_a")
    read(data, "SRC_a", folder)
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000_000))

    read(data, "SRC_a", folder)

    assert len(hashes) == 2


def test_a_source_changed_after_it_was_verified_is_still_refused(data: Path, tmp_path: Path) -> None:
    folder, path = tmp_path / "cache", source_file(data, "SRC_a")
    read(data, "SRC_a", folder)
    old = path.stat()
    path.write_bytes(TREES.replace(b"Oak", b"Ash"))
    # A write in the same filesystem tick keeps the time; a changed file is expected to have another one.
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000_000))

    with pytest.raises(DataError, match="SRC_a: .* does not match its manifest SHA256"):
        read(data, "SRC_a", folder)


@pytest.mark.parametrize("meta", [b"{not json", b"[1, 2]", b'{"x": [1, 2]'], ids=["bad-json", "a-list", "cut"])
def test_damaged_hash_notes_are_hashed_again_and_rewritten(data: Path, tmp_path: Path, hashes: list[Path],
                                                           meta: bytes) -> None:
    folder = tmp_path / "cache"
    read(data, "SRC_a", folder)
    notes = folder / load_manifest(data)["SRC_a"].sha256 / "meta.json"
    notes.write_bytes(meta)

    read(data, "SRC_a", folder)

    assert len(hashes) == 2
    assert str(source_file(data, "SRC_a").resolve()) in json.loads(notes.read_text(encoding="utf-8"))


def test_without_a_cache_every_read_hashes_the_source(data: Path, hashes: list[Path]) -> None:
    # Guard: the notes of verified sources live in the cache only.
    read(data, "SRC_a", None)
    read(data, "SRC_a", None)

    assert len(hashes) == 2


@pytest.fixture
def workbooks(tmp_path: Path) -> Path:
    # A damaged second sheet; and two sheets whose names are cited alike, the first one first.
    damaged = book({"S1": '<row r="1"><c r="A1"><v>7</v></c></row>', "S2": '<row r="1"><c r="A1"><v>x</v></c></row>'})
    clash = book({"A|B": '<row r="1"><c r="A1"><v>1</v></c></row>', "A B": '<row r="1"><c r="A1"><v>2</v></c></row>'})
    return source_dir(tmp_path, {"SRC_d": ("damaged.xlsx", damaged), "SRC_c": ("clash.xlsx", clash)})


@pytest.mark.parametrize("folder", [None, "cache"], ids=["without-cache", "with-cache"])
def test_a_source_that_cannot_be_read_whole_still_resolves_what_the_reader_finds(workbooks: Path, tmp_path: Path,
                                                                                 folder: str | None) -> None:
    where = tmp_path / folder if folder else None
    manifest = load_manifest(workbooks)

    assert resolve(workbooks, "SRC_d", SheetRow("S1", 1), where) == "A1: 7"
    assert resolve(workbooks, "SRC_d", Cell("S1", "A1"), where) == "7"
    assert evidence_problem("SRC_d | damaged.xlsx, S1 row 1 | Seven.", manifest, workbooks, DEFAULTS,
                            cache_dir=where) is None
    assert files(tmp_path / "cache") == []


@pytest.mark.parametrize("folder", [None, "cache"], ids=["without-cache", "with-cache"])
def test_two_sheets_cited_alike_resolve_to_the_first_through_the_cache_too(workbooks: Path, tmp_path: Path,
                                                                           folder: str | None) -> None:
    where = tmp_path / folder if folder else None

    assert resolve(workbooks, "SRC_c", SheetRow("A B", 1), where) == "A1: 1"
    assert resolve(workbooks, "SRC_c", SheetRow("A B", 1), where) == "A1: 1"


def test_a_record_split_in_pieces_is_whole_and_only_the_first_record_of_a_locator_counts(tmp_path: Path) -> None:
    pieces = [Piece(Row(1), "a", (("k", "1"),)), Piece(Row(1), "b"), Piece(Row(1), "other", (("k", "2"),)),
              Piece(Row(1), "c"), Piece(Line(1), "x"), Piece(Header(), "h"), Piece(Line(1), "y")]
    spec = TABLE.__class__("fake", 1, lambda inp, s: iter(pieces), None)

    found = cache.lookup(tmp_path / "cache", "ab" * 32, spec, None, DEFAULTS, [Row(1), Line(1)])

    # Pieces without fields go with the record before them; a second record with the locator is another place.
    assert found == {Row(1): "a\nb", Line(1): "x\ny"}


LONG_LINE = b"a" * 10 + b"b" * 10 + b"c" * 5 + b"\n\nshort\n"
BIG_JSON = json.dumps([{"id": n, "name": f"tree {n}"} for n in range(40)]).encode()


@pytest.fixture
def places(tmp_path: Path) -> Path:
    return source_dir(tmp_path, {"SRC_l": ("long.txt", LONG_LINE), "SRC_j": ("big.json", BIG_JSON),
                                 "SRC_a": ("trees.csv", TREES)})


def resolve(data: Path, source_id: str, locator, folder: Path | None, chosen=DEFAULTS) -> str | None:
    return resolve_source(data, load_manifest(data)[source_id], locator, chosen, cache_dir=folder)


def test_a_piece_locator_resolves_to_all_its_pieces_untruncated(places: Path, tmp_path: Path) -> None:
    chosen = settings(max_chunk_chars=10)

    assert resolve(places, "SRC_l", Line(1), None, chosen) == "a" * 10
    # A line cut in three pieces joins again without a break (decision of 15.11.2026).
    assert resolve(places, "SRC_l", Line(1), tmp_path / "cache", chosen) == "a" * 10 + "b" * 10 + "ccccc"
    assert resolve(places, "SRC_l", Line(3), tmp_path / "cache", chosen) == "short"


DIGITS = "12345678901234567890"


@pytest.fixture
def long_values(tmp_path: Path) -> Path:
    workbook = book({"S": f'<row r="1"><c r="A1" t="inlineStr"><is><t>{DIGITS}</t></is></c></row>'})
    return source_dir(tmp_path, {"SRC_x": ("long.xlsx", workbook),
                                 "SRC_t": ("long.csv", f"id,value\n1,{DIGITS}\n".encode()),
                                 "SRC_p": ("long.md", f"# Title\n{DIGITS}\nnext line\n".encode())})


@pytest.mark.parametrize("source_id, locator, text", [
    ("SRC_x", SheetRow("S", 1), f"A1: {DIGITS}"),
    ("SRC_t", Row(1), f"id: 1\nvalue: {DIGITS}"),
    ("SRC_p", parse_locator('section "Title" (lines 2-2)'), DIGITS),
], ids=["xlsx-row", "csv-row", "markdown-section"])
def test_a_value_cut_at_the_chunk_limit_resolves_unbroken_through_the_cache(long_values: Path, tmp_path: Path,
                                                                            source_id: str, locator,
                                                                            text: str) -> None:
    chosen = settings(max_chunk_chars=12)
    found = [c.piece for c in read(long_values, source_id, None, chosen)]
    assert len([p for p in found if p.locator == locator]) > 1 and any(p.continued for p in found)

    assert resolve(long_values, source_id, locator, tmp_path / "cache", chosen) == text


def cut_places(data: Path, source: Source, folder: Path) -> list[tuple[str, str]]:
    """(the whole text of each cut piece, as its pieces give it; the text the cache resolves at its locator)."""
    try:
        pieces = [c.piece for c in read_source(data, source, DEFAULTS, cache_dir=folder)]
    except ReadError:
        return []
    runs: list[list] = []
    for piece in pieces:
        if piece.continued:
            runs[-1][1] += piece.text
        else:
            runs.append([piece.locator, piece.text])
    first: dict[object, str] = {}
    for locator, whole in runs:
        first.setdefault(locator, whole)
    cut = {piece.locator for piece in pieces if piece.continued}
    return [(first[locator], resolve_source(data, source, locator, DEFAULTS, cache_dir=folder)) for locator in cut]


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_the_cut_pieces_of_the_train_sources_resolve_unbroken(tmp_path: Path) -> None:
    # Train sources only, by the manifest (CLAUDE.md); counts only, no Train text in the test.
    data = Path(os.environ[ENV_VAR])
    train = [s for s in load_manifest(data).values() if s.source_set == "Train"]

    places = [place for source in train for place in cut_places(data, source, tmp_path / "cache")]

    assert len(places) > 0
    assert sum(whole not in resolved for whole, resolved in places) == 0


def test_a_continuation_is_marked_in_the_cache_file(long_values: Path, tmp_path: Path) -> None:
    folder = tmp_path / "cache"
    read(long_values, "SRC_x", folder, settings(max_chunk_chars=12))

    [written] = files(folder)
    assert [line.get("c", 0) for line in lines(written)[:-1]] == [0, 1]
    assert [c.piece.continued for c in read(long_values, "SRC_x", folder, settings(max_chunk_chars=12))] == [
        False, True]


def test_another_cache_format_reads_again(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spy, folder = Spy(), tmp_path / "cache"
    spied(monkeypatch, spy)
    read(data, "SRC_a", folder)
    monkeypatch.setattr(cache, "CACHE_FORMAT", cache.CACHE_FORMAT + 1)

    read(data, "SRC_a", folder)

    assert spy.reads == 2


def test_json_over_the_size_limit_resolves_from_the_cache(places: Path, tmp_path: Path) -> None:
    chosen = settings(max_json_bytes=100)
    with pytest.raises(ReadError, match="SRC_j: big.json has .* bytes, over the limit") as error:
        resolve(places, "SRC_j", Pointer(("7",)), None, chosen)
    assert error.value.kind == "too_large"

    assert resolve(places, "SRC_j", Pointer(("7",)), tmp_path / "cache", chosen) == "id: 7\nname: tree 7"


@pytest.mark.parametrize("locator, text", [(Key("name", "Elm"), "name: Elm\nheight: 9"), (Column("height"), "height"),
                                           (Line(1), None), (Row(9), None)],
                         ids=["key", "column", "another-form", "absent-row"])
def test_a_locator_that_is_no_piece_locator_is_resolved_by_the_reader(places: Path, tmp_path: Path, locator,
                                                                      text: str | None) -> None:
    # Guard: what the cache does not hold, the reader resolves as it did before.
    assert resolve(places, "SRC_a", locator, tmp_path / "cache") == text == resolve(places, "SRC_a", locator, None)


def test_a_cache_that_cannot_be_written_leaves_resolving_to_the_reader(places: Path, tmp_path: Path) -> None:
    folder = tmp_path / "cache"
    folder.write_bytes(b"")

    assert resolve(places, "SRC_l", Line(1), folder, settings(max_chunk_chars=10)) == "a" * 10


def test_several_locators_are_looked_up_in_one_pass(places: Path, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    folder, source = tmp_path / "cache", load_manifest(places)["SRC_a"]
    inp = dispatch.source_input(places, source, DEFAULTS)
    wanted = [Header(), Row(2), Row(9), Key("/x", "1")]
    found = cache.lookup(folder, source.sha256, TABLE, inp, DEFAULTS, wanted)
    opened: list[object] = []
    open_gzip = cache.gzip.open
    monkeypatch.setattr(cache.gzip, "open", lambda *args, **kw: opened.append(args) or open_gzip(*args, **kw))

    again = cache.lookup(folder, source.sha256, TABLE, inp, DEFAULTS, wanted)

    assert found == again == {Header(): "name; height", Row(2): "name: Elm\nheight: 9"}
    # One pass to check the file is whole, one to look the locators up.
    assert len(opened) == 2
    assert cache.lookup(None, source.sha256, TABLE, inp, DEFAULTS, wanted) is None


def test_evidence_is_checked_through_the_cache(places: Path, tmp_path: Path) -> None:
    line = "SRC_j | big.json, /7 | Tree 7."
    chosen, manifest = settings(max_json_bytes=100), load_manifest(places)

    assert "over the limit" in evidence_problem(line, manifest, places, chosen)
    assert evidence_problem(line, manifest, places, chosen, cache_dir=tmp_path / "cache") is None


@pytest.mark.parametrize("sha", ["ab" * 31, "AB" * 32, "../" + "ab" * 31, "ab" * 32 + "/x"])
def test_a_hash_that_is_not_64_hex_digits_names_no_cache_folder(tmp_path: Path, sha: str) -> None:
    assert sources.cache_folder(tmp_path, sha) is None
    assert sources.cache_folder(tmp_path, "ab" * 32) == tmp_path / ("ab" * 32)
    assert sources.cache_folder(None, "ab" * 32) is None


def test_a_forged_cache_file_is_a_read_error_when_a_locator_is_looked_up(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "cache"
    read(data, "SRC_a", folder)
    [written] = files(folder)
    rewrite(written, DAMAGES["bad-json-line"], digest=True)

    with pytest.raises(ReadError, match="SRC_a: the cache file .* is damaged"):
        resolve(data, "SRC_a", Row(1), folder)


def test_the_code_fingerprint_covers_the_reader_modules() -> None:
    assert re.fullmatch(r"[0-9a-f]{64}", cache.code_fingerprint())
    assert {path.name for path in cache.code_files()} >= {"cache.py", "dispatch.py", "tables.py", "locators.py",
                                                         "sheets.py"}
