"""A smoke run of the readers over every source of one set (package B1a, 15.11.2026).

It prints aggregates only: per reader the files, pieces, sources read to the end, errors by kind, crashes,
locators that do not read back, sampled pieces whose locator does not resolve to a non-empty place (or that a large
file cannot resolve yet), sources served from the cache, and seconds; which reader each file extension went to; and
the encoding of the text sources. It never prints content, file names or error messages, so it may run on the Test
sources: reading them to answer is allowed, looking into them is not (CLAUDE.md). --details writes one line per
source (source ID, reader, encoding, pieces, error kind, resolve failures, cached, seconds) to a file outside the
repository and the data folder.

Each resolve reads the file again, so only a sample of each source's pieces is resolved (--resolve-sample, 0 for
every piece; review, 15.11.2026). With the cache folder of the configuration (package B1b, 15.11.2026) the pieces
come from the cache when it holds them and the sample is resolved through it, as the evidence check does; the
reader's own resolve runs too for a source read cold in this run. A source served from the cache was checked that
way when its cache was written, by the same code: the code is in the cache key. Its locators are not checked for
round trip again either: the cache writes a piece only when format_locator reads its locator back (decision of
15.11.2026). --no-cache reads every source again.

Exit codes: 0 no crash, every locator reads back and resolves, 1 otherwise, 2 a configuration or data error.
"""

import argparse
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import TextIO

from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, ReaderSettings, load_reader_settings,
                                 resolve_cache_dir, resolve_data_dir)
from genai_skopje.dataset import DataError, Source, load_manifest
from genai_skopje.locators import Locator, LocatorError, format_locator, parse_locator
from genai_skopje.readers import READ_ERROR_KINDS, Input, ReaderSpec, ReadError
from genai_skopje.readers.cache import lookup, open_pieces
from genai_skopje.readers.dispatch import choose_reader, source_input

REPO = Path(__file__).resolve().parents[2]
SETS = ("Test", "Train")
NO_READER = "(none)"
NO_EXTENSION = "(none)"
# A source that cannot be opened as its manifest says: path, size or SHA256.
SOURCE_ERROR = "source"
ERROR_KINDS = READ_ERROR_KINDS + (SOURCE_ERROR,)
COLUMNS = ("reader", "files", "pieces", "ok") + ERROR_KINDS + ("crashes", "round-trip", "resolve-fail",
                                                             "resolve-skip", "cached", "seconds")
DEFAULT_RESOLVE_SAMPLE = 20


class SmokeError(Exception):
    """The run was asked for something it must not do."""


@dataclass
class Outcome:
    source_id: str
    extension: str
    reader: str = NO_READER
    encoding: str = ""
    pieces: int = 0
    round_trip_failures: int = 0
    resolve_failures: int = 0
    resolve_skipped: int = 0
    cached: bool = False
    error: str = ""
    crash: str = ""
    seconds: float = 0.0


@dataclass
class Totals:
    files: int = 0
    pieces: int = 0
    ok: int = 0
    errors: Counter = field(default_factory=Counter)
    crashes: int = 0
    round_trip: int = 0
    resolve_fail: int = 0
    resolve_skip: int = 0
    cached: int = 0
    seconds: float = 0.0


def _round_trips(locator: Locator) -> bool:
    try:
        return parse_locator(format_locator(locator)) == locator
    except LocatorError:
        return False


def _check_resolve(outcome: Outcome, spec: ReaderSpec, inp: Input, locators: list[Locator],
                   settings: ReaderSettings) -> None:
    for locator in locators:
        try:
            text = spec.resolve(inp, locator, settings)
        except ReadError as error:
            if error.kind != "too_large":
                outcome.resolve_failures += 1
            # Resolving in a file too large to read whole is a later step (review, 15.11.2026).
            outcome.resolve_skipped += error.kind == "too_large"
            continue
        except Exception:  # noqa: BLE001 - counted, never shown
            outcome.resolve_failures += 1
            continue
        outcome.resolve_failures += text is None or not text.strip()


def _check_cached(outcome: Outcome, cache_dir: Path, source: Source, spec: ReaderSpec, inp: Input,
                  locators: list[Locator], settings: ReaderSettings) -> None:
    # The production path: the evidence check resolves through the cache too (package B1b, 15.11.2026).
    found = lookup(cache_dir, source.sha256, spec, inp, settings, locators)
    if found is not None:
        outcome.resolve_failures += sum(not (found.get(locator) or "").strip() for locator in locators)


def run_source(data_dir: Path, source: Source, settings: ReaderSettings, sample: int = DEFAULT_RESOLVE_SAMPLE,
               cache_dir: Path | None = None) -> Outcome:
    outcome = Outcome(source.source_id, PurePath(source.original_file).suffix.lower() or NO_EXTENSION)
    start = time.perf_counter()
    try:
        inp = source_input(data_dir, source, settings, cache_dir)
        spec = choose_reader(inp, settings)
        outcome.reader = spec.name
        # The encoding of a text source is counted, never the content (review, 15.11.2026); a reader of binary
        # files has none (package B1b, 15.11.2026).
        outcome.encoding = spec.encoding(inp, settings) if spec.encoding else ""
        # A fixed sample per source, the same on every run.
        chosen: list[Locator] = []
        draw = random.Random(source.source_id)
        pieces, outcome.cached = open_pieces(cache_dir, source.sha256, spec, inp, settings)
        for index, piece in enumerate(pieces):
            outcome.pieces += 1
            # A piece from the cache read back when it was written: format_locator checks that (decision of
            # 15.11.2026, after the warm run missed its time).
            if not outcome.cached:
                outcome.round_trip_failures += not _round_trips(piece.locator)
            if sample == 0 or len(chosen) < sample:
                chosen.append(piece.locator)
            elif (slot := draw.randrange(index + 1)) < sample:
                chosen[slot] = piece.locator
        if cache_dir is not None:
            _check_cached(outcome, cache_dir, source, spec, inp, chosen, settings)
        if not outcome.cached:
            _check_resolve(outcome, spec, inp, chosen, settings)
    except ReadError as error:
        outcome.error = error.kind
    except DataError:
        outcome.error = SOURCE_ERROR
    except Exception as error:  # noqa: BLE001 - a crash is counted by its class, its message is never shown
        outcome.crash = type(error).__name__
    outcome.seconds = time.perf_counter() - start
    return outcome


def _details_path(raw: str, data_dir: Path) -> Path:
    path = Path(raw).expanduser().resolve()
    if path.is_relative_to(REPO) or path.is_relative_to(data_dir.resolve()):
        raise SmokeError(f"--details must be outside the repository and the data folder, not {path}.")
    return path


def report(outcomes: list[Outcome], set_name: str, out: TextIO, settings_encodings: tuple[str, ...] = ()) -> None:
    totals: dict[str, Totals] = {}
    for item in outcomes:
        row = totals.setdefault(item.reader, Totals())
        row.files += 1
        row.pieces += item.pieces
        row.ok += not item.error and not item.crash
        row.errors[item.error] += bool(item.error)
        row.crashes += bool(item.crash)
        row.round_trip += item.round_trip_failures
        row.resolve_fail += item.resolve_failures
        row.resolve_skip += item.resolve_skipped
        row.cached += item.cached
        row.seconds += item.seconds
    seconds = sum(item.seconds for item in outcomes)
    print(f"Smoke run of the readers: {len(outcomes)} sources of the {set_name} set, {seconds:.1f} s.", file=out)
    widths = [max(len(c), 9) for c in COLUMNS]
    print("  ".join(c.rjust(w) if i else c.ljust(w) for i, (c, w) in enumerate(zip(COLUMNS, widths))), file=out)
    for reader in sorted(totals, key=lambda name: (name == NO_READER, name)):
        row = totals[reader]
        cells = [reader, row.files, row.pieces, row.ok, *(row.errors[k] for k in ERROR_KINDS), row.crashes,
                 row.round_trip, row.resolve_fail, row.resolve_skip, row.cached, f"{row.seconds:.2f}"]
        print("  ".join(str(v).rjust(w) if i else str(v).ljust(w) for i, (v, w) in enumerate(zip(cells, widths))),
              file=out)
    crashes = Counter(item.crash for item in outcomes if item.crash)
    listed = ", ".join(f"{name} {count}" for name, count in sorted(crashes.items())) or "none"
    print(f"Crashes by exception class: {listed}", file=out)
    print("Extension -> reader (files):", file=out)
    for (extension, reader), count in sorted(Counter((i.extension, i.reader) for i in outcomes).items()):
        print(f"{extension}  {reader}  {count}", file=out)
    # The configured encodings always show, so a fallback that never happened shows 0.
    encodings = Counter(item.encoding for item in outcomes if item.encoding)
    names = list(settings_encodings) + sorted(set(encodings) - set(settings_encodings))
    print(f"Encodings of the text sources: {', '.join(f'{name} {encodings[name]}' for name in names)}", file=out)


def write_details(path: Path, outcomes: list[Outcome]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["source_id\treader\tencoding\tpieces\terror\tresolve_failures\tcached\tseconds"] + [
        f"{i.source_id}\t{i.reader}\t{i.encoding}\t{i.pieces}\t{i.error or (f'crash:{i.crash}' if i.crash else '')}"
        f"\t{i.resolve_failures}\t{int(i.cached)}\t{i.seconds:.3f}" for i in outcomes]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/smoke.py")
    parser.add_argument("--set", required=True, choices=SETS)
    parser.add_argument("--details", help="a file outside the repository and the data folder")
    parser.add_argument("--resolve-sample", type=int, default=DEFAULT_RESOLVE_SAMPLE,
                        help="pieces per source whose locator is resolved again; 0 for every piece")
    parser.add_argument("--no-cache", action="store_true", help="read every source again, without the cache")
    args = parser.parse_args(argv)
    try:
        data_dir = resolve_data_dir(environ, config_file)
        settings = load_reader_settings(config_file)
        cache_dir = None if args.no_cache else resolve_cache_dir(environ, config_file, data_dir)
        details = _details_path(args.details, data_dir) if args.details else None
        sources = [s for s in load_manifest(data_dir).values() if s.source_set.strip().lower() == args.set.lower()]
    except (ConfigError, DataError, SmokeError) as error:
        print(f"Error: {error}", file=out)
        return 2
    outcomes = [run_source(data_dir, source, settings, args.resolve_sample, cache_dir) for source in sources]
    report(outcomes, args.set, out, settings.text_encodings)
    if details is not None:
        write_details(details, outcomes)
    return 1 if any(i.crash or i.round_trip_failures or i.resolve_failures for i in outcomes) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
