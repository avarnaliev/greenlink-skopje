"""Measurement of retrieval on Train and the dev set (package V1, 15.11.2026).

For each question, retrieve() runs over its own sources and each item of its gold evidence is looked for among the
hits. An evidence item is read leniently: it is cut at ";", each part starts with the file of one of the question's
sources (a part without one goes with the file before it), and the rest is a locator; of "field=value, more words"
the value is what comes before the comma. A gold is found by the rule of its kind:

- Key: a hit whose fields hold that value of that field (case-blind), or that cites the same key;
- Line, Lines, Section: a hit whose lines overlap the gold's;
- Page, PageLine, PageLines: a hit on the same page whose lines overlap the gold's; a whole page holds all its lines
  (#670, 19.11.2026);
- Row, Feature, Header, SheetRow, TableHeader, TableRow, Entity, Member: the same locator; Pointer: prefix match;
- Cell AC9: a hit on row 9 of its sheet with a line "AC9: " (a continuation of the row counts); Note 7: a hit on a
  row r of the notes sheet with the line "A<r>: 7" (package V2, 16.11.2026);
- Column: not ranked; counted when the column is in the source map;
- no locator: unparsed; all the gold's sources unreadable: source not indexed.

A segment "T02b row 4 and cells B30:C30" is that row and each cell of the range, in the row's sheet.

It prints recall@1/3/5/10/20 and MRR by kind and by case, how many questions have all their ranked gold in the
hits, the coverage of the sources and the evidence, and the seconds. The default run reads Train.csv and dev.csv;
--holdout reads holdout.csv only and is for the go/no-go decision, never for tuning. --show adds one line per
question: its ID, its case and the rank or status of each gold. For workbook evidence it also counts the golds
whose sheet is among the hits (a hit in that source and sheet), in the report and as "sheets k/n" per question.

--test-index builds (or reopens) the index of every Test source of the manifest and prints counts only: indexes
full and large, problems by kind, crashes by exception class, pieces, index size, seconds, and with a cache folder
the time to reopen them all. Test.csv is never opened, and no source ID, file name, content or error message is
printed.

Exit codes: 0 done, 1 a crash in the Test index check, 2 a configuration or data error.
"""

import argparse
import math
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, load_reader_settings, resolve_cache_dir,
                                 resolve_data_dir)
from genai_skopje.dataset import DataError, Source, TrainExample, load_dev, load_manifest, load_train
from genai_skopje.locators import (Cell, Column, Entity, Feature, Header, Key, Line, Lines, Locator, LocatorError,
                                   Member, Note, Page, PageLine, PageLines, Pointer, Row, Section, SheetRow,
                                   TableHeader, TableRow, parse_locator)
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.index import value_text
from genai_skopje.retrieval.rank import Hit, RetrievalResult, retrieve
from genai_skopje.readers import READ_ERROR_KINDS
from genai_skopje.readers.xlsx import column_letters, column_number
from genai_skopje.retrieval.store import SOURCE_ERROR, IndexStore, SourceProblem
from genai_skopje.tools.config import load_tool_settings

REPO = Path(__file__).resolve().parents[2]
DEV_DIR = REPO / "dev"
DEV_FILE = "dev.csv"
HOLDOUT_FILE = "holdout.csv"
KS = (1, 3, 5, 10, 20)
RANKED, COLUMN, UNPARSED, NOT_INDEXED = ("ranked", "column", "unparsed", "source not indexed")
STATUSES = (RANKED, COLUMN, UNPARSED, NOT_INDEXED)
ERROR_KINDS = READ_ERROR_KINDS + (SOURCE_ERROR,)
_LINES = (Line, Lines, Section)
_SAME = (Row, Feature, Header, SheetRow, TableHeader, TableRow, Entity, Member)
_WORKBOOK = (Cell, SheetRow, Note)
_PAGES = (Page, PageLine, PageLines)
# A gold range of more cells is unparsed: no evidence item of the sets cites that many (package V2, 16.11.2026).
RANGE_MAX_CELLS = 50
_CELL = r"[A-Z]{1,3}[1-9]\d*"
_CELLS = re.compile(rf"cells? (?P<first>{_CELL})(?::(?P<last>{_CELL}))?")
_AND_CELLS = re.compile(r" and (?=cells? )")


@dataclass(frozen=True)
class Gold:
    locator: Locator | None
    # The question's sources with the cited file name.
    source_ids: tuple[str, ...]

    @property
    def kind(self) -> str:
        return UNPARSED if self.locator is None else type(self.locator).__name__


def _cites(item: str, name: str) -> bool:
    # As dataset._cites: the name ends at a comma, white space or the end (review, 15.11.2026).
    rest = item[len(name):]
    return item.startswith(name) and (not rest or rest[0] == "," or rest[0].isspace())


def _lenient(rest: str) -> Locator | None:
    locator = None
    for text in (rest, rest.split(", ")[0]):
        try:
            locator = parse_locator(text.strip())
            break
        except LocatorError:
            continue
    if isinstance(locator, Key) and "," in locator.value:
        locator = Key(locator.field, locator.value.split(",")[0].strip())
    return locator


def _cells(match: re.Match, sheet: str) -> list[Cell] | None:
    """The cells of "cells B30:C31", row by row; a range is read in either order. None over RANGE_MAX_CELLS."""
    first, last = match["first"], match["last"] or match["first"]
    (row_a, col_a), (row_b, col_b) = _position(first), _position(last)
    rows, columns = range(min(row_a, row_b), max(row_a, row_b) + 1), range(min(col_a, col_b), max(col_a, col_b) + 1)
    if len(rows) * len(columns) > RANGE_MAX_CELLS:
        return None
    return [Cell(sheet, f"{column_letters(column)}{row}") for row in rows for column in columns]


def _position(ref: str) -> tuple[int, int]:
    letters = ref.rstrip("0123456789")
    return int(ref[len(letters):]), column_number(letters)


def _locators(rest: str) -> list[Locator | None]:
    """The locators of a segment: "T02b row 4 and cells B30:C30" is a row and the cells of its sheet (package
    V2, 16.11.2026). Only " and cell(s)" splits: "start_date and end_date" stays one key."""
    found: list[Locator | None] = []
    sheet = None
    for part in _AND_CELLS.split(rest):
        match = _CELLS.fullmatch(part.strip())
        if match and sheet is not None:
            found.extend(_cells(match, sheet) or [None])
            continue
        locator = _lenient(part)
        sheet = getattr(locator, "sheet", None)
        found.append(locator)
    return found


def parse_evidence(item: str, sources: Sequence[Source]) -> list[Gold]:
    names: dict[str, list[str]] = {}
    for source in sources:
        if source.original_file:
            names.setdefault(source.original_file.lower(), []).append(source.source_id)
    golds, previous = [], ()
    for segment in (part.strip() for part in item.split(";")):
        if not segment:
            continue
        name = next((n for n in sorted(names, key=len, reverse=True) if _cites(segment.lower(), n)), None)
        if name is not None:
            previous, segment = tuple(names[name]), segment[len(name):].lstrip(", ")
        golds.extend(Gold(locator, previous) for locator in (_locators(segment) if previous else [None]))
    return golds


def _span(locator: Locator) -> tuple[int, int] | None:
    match locator:
        case Line(line):
            return line, line
        case Lines(first, last) | Section(_, first, last):
            return first, last
    return None


def _page_span(locator: Page | PageLine | PageLines) -> tuple[int, int | None, int | None]:
    """(page, first line, last line) of a PDF locator; the lines are None for a whole page (#670, 19.11.2026)."""
    match locator:
        case PageLine(page, line):
            return page, line, line
        case PageLines(page, first, last):
            return page, first, last
    return locator.page, None, None


def _found(hit: Hit, gold: Gold) -> bool:
    piece, wanted = hit.chunk.piece, gold.locator
    if hit.source_id not in gold.source_ids:
        return False
    match wanted:
        case Key(field, value):
            return hit.locator == wanted or any(
                name == field and (value_text(v) or "").casefold() == value.casefold() for name, v in piece.fields)
        case Pointer(tokens) if isinstance(piece.locator, Pointer):
            # The top level is the parent of everything; it matches only itself (review, 15.11.2026).
            if not tokens or not piece.locator.tokens:
                return tokens == piece.locator.tokens
            shorter = min(len(tokens), len(piece.locator.tokens))
            return tokens[:shorter] == piece.locator.tokens[:shorter]
        case Cell(sheet, ref):
            row = int(ref.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
            return piece.locator == SheetRow(sheet, row) and _has_line(piece.text, f"{ref}: ", prefix=True)
        case Note(sheet, note) if isinstance(piece.locator, SheetRow) and piece.locator.sheet == sheet:
            return _has_line(piece.text, f"A{piece.locator.row}: {note}", prefix=False)
    if isinstance(wanted, _LINES):
        have, want = _span(piece.locator), _span(wanted)
        return have is not None and have[0] <= want[1] and want[0] <= have[1]
    if isinstance(wanted, _PAGES):
        if not isinstance(piece.locator, _PAGES):
            return False
        have, want = _page_span(piece.locator), _page_span(wanted)
        if have[0] != want[0]:
            return False
        # A whole page, on either side, holds every line of it.
        if have[1] is None or want[1] is None:
            return True
        return have[1] <= want[2] and want[1] <= have[2]
    return isinstance(wanted, _SAME) and piece.locator == wanted


def _has_line(text: str, line: str, *, prefix: bool) -> bool:
    """Whether a line of a row's text is `line` (or starts with it): a continuation of the row counts (package V2,
    16.11.2026)."""
    lines = text.split("\n")
    return any(item.startswith(line) for item in lines) if prefix else line in lines


def first_rank(hits: Sequence[Hit], gold: Gold) -> int | None:
    return next((rank for rank, hit in enumerate(hits, start=1) if _found(hit, gold)), None)


def recall_at(ranks: Sequence[int | None], k: int) -> float:
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks) if ranks else 0.0


def mrr(ranks: Sequence[int | None]) -> float:
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks) if ranks else 0.0


def percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)] if ordered else 0.0


@dataclass(frozen=True)
class Measured:
    gold: Gold
    status: str
    rank: int | None = None
    in_map: bool = False
    # A workbook gold: whether a hit is in its source and sheet; None for any other gold (package V2, 16.11.2026).
    sheet_hit: bool | None = None


def _sheet_hit(hits: Sequence[Hit], gold: Gold) -> bool | None:
    if not isinstance(gold.locator, _WORKBOOK):
        return None
    return any(hit.source_id in gold.source_ids and getattr(hit.chunk.piece.locator, "sheet", None)
               == gold.locator.sheet for hit in hits)


def sheet_hits(measured: Sequence[Measured]) -> tuple[int, int]:
    """(workbook golds whose sheet is among the hits, workbook golds)."""
    marked = [m.sheet_hit for m in measured if m.sheet_hit is not None]
    return sum(marked), len(marked)


def measure(example: TrainExample, sources: Mapping[str, Source], result: RetrievalResult) -> list[Measured]:
    own = [sources[s] for s in example.question.source_ids]
    unreadable = {problem.source_id for problem in result.problems}
    columns = {(m.source_id, c.name.casefold()) for m in result.maps for c in m.columns}
    measured = []
    for item in example.evidence:
        for gold in parse_evidence(item, own):
            if gold.locator is None:
                measured.append(Measured(gold, UNPARSED))
            elif all(s in unreadable for s in gold.source_ids):
                measured.append(Measured(gold, NOT_INDEXED))
            elif isinstance(gold.locator, Column):
                measured.append(Measured(gold, COLUMN, in_map=any((s, gold.locator.name.casefold()) in columns
                                                                  for s in gold.source_ids)))
            else:
                measured.append(Measured(gold, RANKED, first_rank(result.hits, gold),
                                         sheet_hit=_sheet_hit(result.hits, gold)))
    return measured


def _table(title: str, groups: dict[str, list[int | None]], out: TextIO) -> None:
    width = max([len(title)] + [len(name) for name in groups])
    print(f"{title.ljust(width)}  {'n':>4}" + "".join(f"  {f'r@{k}':>5}" for k in KS) + f"  {'MRR':>6}", file=out)
    for name, ranks in groups.items():
        print(f"{name.ljust(width)}  {len(ranks):>4}" + "".join(f"  {recall_at(ranks, k):>5.2f}" for k in KS)
              + f"  {mrr(ranks):>6.3f}", file=out)


def report(label: str, rows: list[tuple[TrainExample, RetrievalResult, list[Measured]]], store: IndexStore,
           seconds: float, top_k: int, out: TextIO) -> None:
    print(f"Retrieval on {label}: {len(rows)} questions, {seconds:.1f} s.", file=out)
    indexed, problems = {}, {}
    for _, result, _ in rows:
        indexed |= {m.source_id: m.full for m in result.maps}
        problems |= {p.source_id: p.kind for p in result.problems}
    kinds = Counter(problems.values())
    listed = ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())) or "none"
    print(f"Sources: {len(indexed)} indexed (full {sum(indexed.values())}, large "
          f"{len(indexed) - sum(indexed.values())}); problems: {listed}", file=out)
    measured = [m for _, _, items in rows for m in items]
    statuses = Counter(m.status for m in measured)
    print(f"Evidence: {len(measured)} items: " + ", ".join(f"{s} {statuses[s]}" for s in STATUSES), file=out)
    columns = [m for m in measured if m.status == COLUMN]
    print(f"Column evidence in the source map: {sum(m.in_map for m in columns)} of {len(columns)}", file=out)
    found, books = sheet_hits(measured)
    print(f"Workbook evidence whose sheet is among the hits: {found} of {books}", file=out)
    ranked = [(example, m) for example, _, items in rows for m in items if m.status == RANKED]
    by_kind: dict[str, list[int | None]] = {}
    by_case: dict[str, list[int | None]] = {}
    for example, m in ranked:
        by_kind.setdefault(m.gold.kind, []).append(m.rank)
        by_case.setdefault(example.question.case_id, []).append(m.rank)
    _table("kind", dict(sorted(by_kind.items())) | {"all": [m.rank for _, m in ranked]}, out)
    _table("case", by_case, out)
    with_ranked = [items for _, _, items in rows if any(m.status == RANKED for m in items)]
    complete = sum(all(m.rank is not None for m in items if m.status == RANKED) for items in with_ranked)
    print(f"All ranked evidence of a question in the top {top_k}: {complete} of {len(with_ranked)} questions",
          file=out)
    per_question = [result.seconds for _, result, _ in rows]
    print(f"Seconds: build {sum(store.build_seconds):.2f} ({store.builds} indexes), per question p50 "
          f"{percentile(per_question, 0.5):.3f}, p95 {percentile(per_question, 0.95):.3f}", file=out)


def show(rows: list[tuple[TrainExample, RetrievalResult, list[Measured]]], out: TextIO) -> None:
    for example, result, items in rows:
        golds = " ".join(f"{m.gold.kind}:{m.rank or '-'}" if m.status == RANKED else
                         f"{m.gold.kind}:{'map' if m.in_map else 'no-map'}" if m.status == COLUMN else
                         f"{m.gold.kind}:{m.status.replace(' ', '-')}" for m in items)
        found, books = sheet_hits(items)
        sheets = f"{found}/{books}" if books else "-"
        print(f"{example.question.id} {example.question.case_id} hits {len(result.hits)} sheets {sheets} "
              f"{golds}".rstrip(), file=out)


def _examples(data_dir: Path, dev_dir: Path, manifest: dict[str, Source], holdout: bool) -> list[TrainExample]:
    if holdout:
        return load_dev(dev_dir / HOLDOUT_FILE, manifest)
    return load_train(data_dir, manifest) + load_dev(dev_dir / DEV_FILE, manifest)


@dataclass
class Indexed:
    """What the check of one Test source keeps: counts, never its ID, name or content."""
    full: bool | None = None
    pieces: int = 0
    problem: str = ""
    crash: str = ""
    seconds: float = 0.0
    path: Path | None = None
    size: int = 0


def check_test_index(sources: list[Source], store: IndexStore) -> list[Indexed]:
    checked = []
    for source in sources:
        item, start = Indexed(), time.perf_counter()
        try:
            index = store.get(source)
            if isinstance(index, SourceProblem):
                item.problem = index.kind
            else:
                # The size now: a temporary index is gone once the store is closed.
                item.full, item.pieces, item.path = index.full, index.pieces, index.path
                item.size = index.path.stat().st_size
        except Exception as error:  # noqa: BLE001 - a crash is counted by its class, its message is never shown
            item.crash = type(error).__name__
        item.seconds = time.perf_counter() - start
        checked.append(item)
    return checked


def report_test_index(checked: list[Indexed], store: IndexStore, reopen: tuple[int, float, int] | None,
                      out: TextIO) -> None:
    indexed = [item for item in checked if item.full is not None]
    full = [item for item in indexed if item.full]
    problems = Counter(item.problem for item in checked if item.problem)
    print(f"Index check of the Test sources: {len(checked)} sources, {sum(i.seconds for i in checked):.1f} s.",
          file=out)
    print(f"Indexes: full {len(full)}, large {len(indexed) - len(full)}; problems: "
          + ", ".join(f"{kind} {problems[kind]}" for kind in ERROR_KINDS), file=out)
    crashes = Counter(item.crash for item in checked if item.crash)
    print("Crashes by exception class: "
          + (", ".join(f"{name} {count}" for name, count in sorted(crashes.items())) or "none"), file=out)
    print(f"Pieces: full {sum(i.pieces for i in full)}, large {sum(i.pieces for i in indexed if not i.full)}",
          file=out)
    # Two Test sources with the same content share one index.
    sizes = [size / 2 ** 20 for size in {i.path: i.size for i in indexed}.values()]
    print(f"Index size: total {sum(sizes):.2f} MB, largest {max(sizes, default=0.0):.2f} MB", file=out)
    seconds = [item.seconds for item in checked]
    print(f"Seconds: build total {sum(store.build_seconds):.2f} ({store.builds} indexes), per source p50 "
          f"{percentile(seconds, 0.5):.3f}, longest {max(seconds, default=0.0):.3f}", file=out)
    if reopen is None:
        print("Reopen: not measured (no cache folder)", file=out)
    else:
        print(f"Reopen: {reopen[0]} indexes in {reopen[1]:.2f} s, {reopen[2]} built again", file=out)


def run_test_index(data_dir: Path, manifest: dict[str, Source], readers, settings, cache_dir: Path | None,
                   out: TextIO, tools) -> int:
    """The indexes of the Test sources, from the manifest only: Test.csv is never opened. Reading the Test sources
    to answer is allowed, looking into them is not (CLAUDE.md), so only counts are printed."""
    sources = [s for s in manifest.values() if s.source_set.strip().lower() == "test"]
    with IndexStore(data_dir, readers, settings, cache_dir, tools) as store:
        checked = check_test_index(sources, store)
    reopen = None
    if cache_dir is not None:
        with IndexStore(data_dir, readers, settings, cache_dir, tools) as again:
            start = time.perf_counter()
            opened = check_test_index([s for s, i in zip(sources, checked) if i.full is not None], again)
            reopen = (len(opened), time.perf_counter() - start, again.builds)
    report_test_index(checked, store, reopen, out)
    return 1 if any(item.crash for item in checked) else 0


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO, dev_dir: Path = DEV_DIR) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/retrieval_eval.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--holdout", action="store_true", help="the holdout questions only, for go/no-go")
    mode.add_argument("--test-index", action="store_true", help="build the indexes of the Test sources; counts only")
    parser.add_argument("--show", action="store_true", help="one line per question")
    args = parser.parse_args(argv)
    if args.test_index and args.show:
        parser.error("--show prints questions; the Test index check prints counts only.")
    try:
        data_dir = resolve_data_dir(environ, config_file)
        readers, settings = load_reader_settings(config_file), load_retrieval_settings(config_file)
        tools = load_tool_settings(config_file)
        cache_dir = resolve_cache_dir(environ, config_file, data_dir)
        manifest = load_manifest(data_dir)
        if args.test_index:
            return run_test_index(data_dir, manifest, readers, settings, cache_dir, out, tools)
        examples = _examples(data_dir, dev_dir, manifest, args.holdout)
    except (ConfigError, DataError) as error:
        print(f"Error: {error}", file=out)
        return 2
    start = time.perf_counter()
    with IndexStore(data_dir, readers, settings, cache_dir, tools) as store:
        rows = []
        for example in examples:
            result = retrieve(example.question, manifest, data_dir, store=store, settings=settings)
            rows.append((example, result, measure(example, manifest, result)))
        if args.holdout:
            print("The holdout set: for the go/no-go decision only, not for tuning.", file=out)
        report("holdout" if args.holdout else "train + dev", rows, store, time.perf_counter() - start,
               settings.top_k, out)
    if args.show:
        show(rows, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
