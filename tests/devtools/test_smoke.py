"""The smoke run of the readers prints aggregates only: it may run on the Test sources, whose content and file
names never reach the output (package B1a plan, 15.11.2026)."""

import dataclasses
import io
import runpy
import sys
from pathlib import Path

import pytest

import smoke
from devfixtures import hashed_data
from genai_skopje.config import CACHE_ENV_VAR, ENV_VAR
from genai_skopje.locators import Key, Line
from genai_skopje.readers import Piece, ReaderSpec, ReadError
from genai_skopje.readers.encoding import detect_encoding
from pdffixtures import text_pdf

MARKER = "ZZ-SECRET-7f3a"


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return hashed_data(tmp_path, {
        "SRC_c": ("stops.csv", f"stop_id,name\n1,{MARKER}\n2,Aerodrom\n".encode(), "Test"),
        "SRC_t": ("notes.txt", f"{MARKER} first paragraph.\n\nSecond one.\n".encode(), "Test"),
        "SRC_j": (f"{MARKER}.json", b'{"a": ', "Test"),
        "SRC_p": ("plan.tif", b"II*\x00" + MARKER.encode(), "Test"),
        "SRC_n": ("noext", b"Plain words.\n", "Test"),
        "SRC_r": ("train.csv", b"a,b\n1,2\n", "Train"),
    })


def run(data: Path, *args: str, cache: Path | None = None) -> tuple[int, str]:
    out = io.StringIO()
    environ = {ENV_VAR: str(data)} | ({CACHE_ENV_VAR: str(cache)} if cache else {})
    code = smoke.main(list(args), environ, data / "absent.toml", out)
    return code, out.getvalue()


def table(output: str) -> dict[str, dict[str, str]]:
    """The rows of the reader table by reader, each by column name."""
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("reader "))
    header = lines[start].split()
    rows = {}
    for line in lines[start + 1:]:
        if line.startswith("Crashes"):
            break
        rows[line.split()[0]] = dict(zip(header, line.split()))
    return rows


class Counted:
    """Wraps the chosen reader so its reads and resolves are counted."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reads, self.resolves = 0, 0
        choose = smoke.choose_reader
        monkeypatch.setattr(smoke, "choose_reader", lambda inp, chosen: self.wrap(choose(inp, chosen)))

    def wrap(self, spec: ReaderSpec) -> ReaderSpec:
        def read(inp, chosen):
            self.reads += 1
            return spec.read(inp, chosen)

        def resolve(inp, locator, chosen):
            self.resolves += 1
            return spec.resolve(inp, locator, chosen)

        return dataclasses.replace(spec, read=read, resolve=resolve)


def test_a_second_run_reads_every_source_from_the_cache(data: Path, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    counted, cache = Counted(monkeypatch), tmp_path / "cache"
    code, cold = run(data, "--set", "Test", cache=cache)
    reads, resolves = counted.reads, counted.resolves
    assert code == 0, cold
    assert (reads, table(cold)["table"]["cached"], table(cold)["text"]["cached"]) == (5, "0", "0")
    assert resolves > 0

    code, warm = run(data, "--set", "Test", cache=cache)

    assert code == 0, warm
    # The damaged JSON and the damaged TIFF are read again: only a complete read is kept.
    assert counted.reads - reads == 2 and counted.resolves == resolves
    assert table(warm)["table"]["cached"] == "1" and table(warm)["text"]["cached"] == "2"
    assert all(table(warm)[name]["resolve-fail"] == "0" for name in ("table", "text"))
    assert table(warm)["table"]["pieces"] == table(cold)["table"]["pieces"]


def test_pieces_from_the_cache_are_not_checked_for_round_trip_again(data: Path, tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    # Decision of 15.11.2026: format_locator checked the round trip when the cache was written.
    checked: list[object] = []
    round_trips = smoke._round_trips
    monkeypatch.setattr(smoke, "_round_trips", lambda locator: checked.append(locator) or round_trips(locator))
    cache = tmp_path / "cache"
    run(data, "--set", "Test", cache=cache)
    cold = len(checked)

    code, warm = run(data, "--set", "Test", cache=cache)

    assert code == 0, warm
    # Cold: the table's 3 pieces and the two text sources' 2 and 1; warm: none of them again.
    assert cold == 6 and len(checked) == cold
    assert table(warm)["table"]["round-trip"] == "0" and table(warm)["table"]["pieces"] == "3"


def test_no_cache_reads_every_source_again_and_writes_nothing(data: Path, tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    counted, cache = Counted(monkeypatch), tmp_path / "cache"
    run(data, "--set", "Test", "--no-cache", cache=cache)

    code, output = run(data, "--set", "Test", "--no-cache", cache=cache)

    assert code == 0 and counted.reads == 10 and not cache.exists()
    assert table(output)["text"]["cached"] == "0"


def test_a_cached_place_that_is_empty_is_a_resolve_failure(data: Path, tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ReaderSpec("text", 1, lambda inp, settings: iter([Piece(Line(1), " "), Piece(Line(2), "x")]),
                      lambda inp, locator, settings: "x", detect_encoding)
    monkeypatch.setattr(smoke, "choose_reader", lambda inp, settings: spec if inp.name == "notes.txt" else
                        ReaderSpec("text", 1, lambda i, s: iter(()), None))
    cache = tmp_path / "cache"

    for _ in range(2):
        code, output = run(data, "--set", "Test", cache=cache)
        assert code == 1 and table(output)["text"]["resolve-fail"] == "1"


def test_a_cache_that_cannot_be_written_leaves_the_run_to_the_readers(data: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.write_bytes(b"")

    code, output = run(data, "--set", "Test", cache=cache)

    assert code == 0, output
    assert table(output)["text"]["cached"] == "0" and table(output)["text"]["resolve-fail"] == "0"


def test_the_cache_folder_inside_the_data_folder_is_refused(data: Path) -> None:
    code, output = run(data, "--set", "Test", cache=data / "cache")

    assert code == 2 and "is inside the data folder" in output


def test_the_run_prints_a_table_per_reader_and_the_extensions(data: Path) -> None:
    code, output = run(data, "--set", "Test")

    assert code == 0, output
    assert "5 sources of the Test set" in output
    rows = {line.split()[0]: line.split()[1:] for line in output.splitlines() if line.startswith(("table ", "text "))}
    # files, pieces, ok, damaged, encoding, too_large, unsupported, source, crashes, round-trip
    assert rows["table"][:10] == ["1", "3", "1", "0", "0", "0", "0", "0", "0", "0"]
    assert rows["text"][:3] == ["2", "3", "2"]
    assert any(line.split()[:4] == ["geotiff", "1", "0", "0"] and line.split()[4] == "1"
               for line in output.splitlines())
    assert ".csv  table  1" in output and "(none)  text  1" in output and ".tif  geotiff  1" in output
    assert "Crashes by exception class: none" in output


def test_the_other_set_is_left_alone(data: Path) -> None:
    code, output = run(data, "--set", "Train")

    assert code == 0
    assert "1 sources of the Train set" in output


def test_no_content_and_no_error_message_reaches_the_output_or_the_details(data: Path, tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(inp, settings):
        raise RuntimeError(f"{MARKER} in a crash message")

    choose = smoke.choose_reader
    monkeypatch.setattr(smoke, "choose_reader", lambda inp, settings: ReaderSpec("text", 1, boom, None,
                                                                                detect_encoding)
                        if inp.name == "noext" else choose(inp, settings))
    details = tmp_path / "out" / "details.tsv"

    for run_number in (1, 2):
        # Cold, then warm from the cache: neither shows content or names.
        code, output = run(data, "--set", "Test", "--details", str(details), cache=tmp_path / "cache")

        assert code == 1
        assert "Crashes by exception class: RuntimeError 1" in output
        written = details.read_text(encoding="utf-8")
        for text in (output, written):
            assert MARKER not in text
            assert "stops.csv" not in text and "Aerodrom" not in text
        assert written.splitlines()[0] == ("source_id\treader\tencoding\tpieces\terror\tresolve_failures\tcached"
                                           "\tseconds")
        cached = "1" if run_number == 2 else "0"
        assert [line.split("\t")[:7] for line in written.splitlines()[1:]] == [
            ["SRC_c", "table", "utf-8", "3", "", "0", cached], ["SRC_t", "text", "utf-8", "2", "", "0", cached],
            ["SRC_j", "json", "utf-8", "0", "damaged", "0", "0"], ["SRC_p", "geotiff", "", "0", "damaged", "0", "0"],
            ["SRC_n", "text", "utf-8", "0", "crash:RuntimeError", "0", "0"]]


def test_a_locator_that_does_not_round_trip_fails_the_run(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = ReaderSpec("text", 1, lambda inp, settings: iter([Piece(Key("/x", "1"), "x")]), None)
    monkeypatch.setattr(smoke, "choose_reader", lambda inp, settings: bad)

    code, output = run(data, "--set", "Test")

    assert code == 1
    assert [line.split()[10] for line in output.splitlines() if line.startswith("text ")] == ["5"]


def test_the_encoding_of_each_text_source_is_counted(tmp_path: Path) -> None:
    # Numbers only: whether the cp1252 fallback ever happens (review, 15.11.2026).
    data = hashed_data(tmp_path, {
        "SRC_u": ("a.txt", "Шума\n".encode(), "Test"), "SRC_b": ("b.txt", "﻿Шума\n".encode(), "Test"),
        "SRC_w": ("c.txt", "Café\n".encode("cp1252"), "Test"), "SRC_s": ("d.txt", "﻿Шума\n".encode("utf-16-le"),
                                                                           "Test"),
        "SRC_p": ("e.pdf", text_pdf([["A page of text."]]), "Test")})

    code, output = run(data, "--set", "Test")

    assert code == 0
    assert "Encodings of the text sources: utf-8 1, cp1252 1, utf-16 1, utf-8-sig 1" in output
    # The PDF reader reads binary files: it has no encoding to count (#670, 19.11.2026).
    assert table(output)["pdf"]["files"] == "1" and table(output)["pdf"]["ok"] == "1"


def test_a_reader_of_binary_files_has_no_encoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bytes that no configured encoding decodes; a binary reader must not be asked for one (package B1b plan,
    # 15.11.2026).
    data = hashed_data(tmp_path, {"SRC_x": ("book.bin", b"\x81\x8d\x8f\x90\x9d" * 4, "Test")})
    spec = ReaderSpec("binary", 1, lambda inp, settings: iter([Piece(Line(1), "x")]),
                      lambda inp, locator, settings: "x")
    monkeypatch.setattr(smoke, "choose_reader", lambda inp, settings: spec)
    details = tmp_path / "out" / "details.tsv"

    code, output = run(data, "--set", "Test", "--details", str(details))

    assert code == 0, output
    assert details.read_text(encoding="utf-8").splitlines()[1].split("\t")[:5] == ["SRC_x", "binary", "", "1", ""]
    assert "Encodings of the text sources: utf-8 0, cp1252 0" in output


def test_every_piece_resolves_back_to_its_place(data: Path) -> None:
    code, output = run(data, "--set", "Test", "--resolve-sample", "0")

    assert code == 0, output
    rows = {line.split()[0]: line.split()[1:] for line in output.splitlines() if line.startswith(("table ", "text "))}
    # round-trip, resolve-fail, resolve-skip
    assert rows["table"][9:12] == ["0", "0", "0"] and rows["text"][9:12] == ["0", "0", "0"]


@pytest.mark.parametrize("resolve, failed, skipped", [
    (lambda inp, locator, settings: None, "3", "0"),
    (lambda inp, locator, settings: "  ", "3", "0"),
    (lambda inp, locator, settings: (_ for _ in ()).throw(RuntimeError("x")), "3", "0"),
    (lambda inp, locator, settings: (_ for _ in ()).throw(ReadError("damaged", "x")), "3", "0"),
    (lambda inp, locator, settings: (_ for _ in ()).throw(ReadError("too_large", "x")), "0", "3"),
], ids=["none", "blank", "crash", "damaged", "too-large"])
def test_a_piece_whose_locator_does_not_resolve_is_counted(data: Path, monkeypatch: pytest.MonkeyPatch, resolve,
                                                           failed: str, skipped: str) -> None:
    spec = ReaderSpec("text", 1, lambda inp, settings: iter([Piece(Line(n), "x") for n in (1, 2, 3)]), resolve)
    monkeypatch.setattr(smoke, "choose_reader", lambda inp, settings: spec if inp.name == "notes.txt" else
                        ReaderSpec("text", 1, lambda i, s: iter(()), None))

    code, output = run(data, "--set", "Test")

    assert code == (1 if failed != "0" else 0)
    assert [line.split()[11:13] for line in output.splitlines() if line.startswith("text ")] == [[failed, skipped]]


@pytest.mark.parametrize("sample, calls", [("2", 2), ("0", 10)])
def test_resolve_is_checked_on_a_sample_of_the_pieces(data: Path, monkeypatch: pytest.MonkeyPatch, sample: str,
                                                      calls: int) -> None:
    seen: list[object] = []
    spec = ReaderSpec("text", 1, lambda inp, settings: iter([Piece(Line(n), "x") for n in range(1, 11)]),
                      lambda inp, locator, settings: seen.append(locator) or "x")
    monkeypatch.setattr(smoke, "choose_reader", lambda inp, settings: spec if inp.name == "notes.txt" else
                        ReaderSpec("text", 1, lambda i, s: iter(()), None))

    assert run(data, "--set", "Test", "--resolve-sample", sample)[0] == 0
    assert len(seen) == calls == len(set(seen))


def test_a_source_whose_hash_differs_is_counted_as_a_source_error(data: Path) -> None:
    (data / "sources" / "SRC_n__noext").write_bytes(b"Other words.\n")

    code, output = run(data, "--set", "Test")

    assert code == 0
    assert any(line.split()[0] == "(none)" and line.split()[8] == "1" for line in output.splitlines())


@pytest.mark.parametrize("where", ["data", "repo"])
def test_details_inside_the_data_or_the_repo_are_refused(data: Path, where: str) -> None:
    folder = data if where == "data" else Path(smoke.__file__).resolve().parents[2]
    target = folder / "smoke-details.tsv"

    code, output = run(data, "--set", "Test", "--details", str(target))

    assert code == 2
    assert "Error: --details must be outside the repository and the data folder" in output
    assert not target.exists()


def test_a_missing_data_folder_exits_with_2(tmp_path: Path) -> None:
    out = io.StringIO()

    assert smoke.main(["--set", "Test"], {}, tmp_path / "no.toml", out) == 2
    assert out.getvalue().startswith("Error: Set the data folder")


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--set", "Train"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(smoke.__file__)), run_name="__main__")

    assert exit_info.value.code == 2
