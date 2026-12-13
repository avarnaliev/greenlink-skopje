"""Measurement of packing on Train and the dev set (package V2, 16.11.2026).

For each question, retrieve() and pack() run over its own sources; no model is called and no cloud session is used. It
prints aggregates only: the tokens of the packed evidence (source list, overviews and hits) at p50, p95 and the
largest, the largest guides, the evidence items included, dropped and cut, and how many gold workbook cells got a
cell label (E<n>:<COL>) in the pack, which is what the model can cite without a follow-up. The gold evidence is read
as retrieval_eval reads it. The default run reads Train.csv and dev.csv; --holdout reads holdout.csv only, for the
go/no-go decision, never for tuning.

Exit codes: 0 done, 2 a configuration or data error.
"""

import argparse
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, load_reader_settings, resolve_cache_dir,
                                 resolve_data_dir)
from genai_skopje.dataset import DataError, Source, TrainExample, load_manifest
from genai_skopje.locators import Cell
from genai_skopje.packing import Packed, load_packing_settings, pack
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.rank import retrieve
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.tools.config import load_tool_settings
from retrieval_eval import DEV_DIR, _examples, parse_evidence, percentile


def gold_cells(example: TrainExample, sources: Mapping[str, Source], packed: Packed) -> tuple[int, int]:
    """(gold cells with a cell label in the pack, gold cells)."""
    own = [sources[s] for s in example.question.source_ids]
    labelled = {(label.source_id, label.locator) for label in packed.labels.values()
                if isinstance(label.locator, Cell)}
    golds = [gold for item in example.evidence for gold in parse_evidence(item, own) if isinstance(gold.locator, Cell)]
    found = sum(any((source_id, gold.locator) in labelled for source_id in gold.source_ids) for gold in golds)
    return found, len(golds)


def report(label: str, rows: list[tuple[TrainExample, Packed, tuple[int, int]]], seconds: float, out: TextIO) -> None:
    print(f"Packing on {label}: {len(rows)} questions, {seconds:.1f} s.", file=out)
    tokens = [packed.counts.evidence_tokens for _, packed, _ in rows]
    print(f"Evidence tokens: p50 {percentile(tokens, 0.5):.0f}, p95 {percentile(tokens, 0.95):.0f}, max "
          f"{max(tokens, default=0)}", file=out)
    print(f"Guide tokens: max {max((packed.counts.guide_tokens for _, packed, _ in rows), default=0)}", file=out)
    counts = [packed.counts for _, packed, _ in rows]
    print(f"Evidence items: included {sum(c.included for c in counts)}, dropped {sum(c.dropped for c in counts)}, "
          f"cut {sum(c.cut for c in counts)}", file=out)
    print(f"Gold workbook cells with a cell label: {sum(found for _, _, (found, _) in rows)} of "
          f"{sum(total for _, _, (_, total) in rows)}", file=out)


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO, dev_dir: Path = DEV_DIR) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/packing_eval.py")
    parser.add_argument("--holdout", action="store_true", help="the holdout questions only, for go/no-go")
    args = parser.parse_args(argv)
    try:
        data_dir = resolve_data_dir(environ, config_file)
        readers, settings = load_reader_settings(config_file), load_retrieval_settings(config_file)
        packing = load_packing_settings(config_file)
        tools = load_tool_settings(config_file)
        cache_dir = resolve_cache_dir(environ, config_file, data_dir)
        manifest = load_manifest(data_dir)
        examples = _examples(data_dir, dev_dir, manifest, args.holdout)
    except (ConfigError, DataError) as error:
        print(f"Error: {error}", file=out)
        return 2
    start = time.perf_counter()
    rows = []
    with IndexStore(data_dir, readers, settings, cache_dir, tools) as store:
        for example in examples:
            result = retrieve(example.question, manifest, data_dir, store=store, settings=settings)
            packed = pack(example.question, result, manifest, store=store, settings=packing)
            rows.append((example, packed, gold_cells(example, manifest, packed)))
    report("holdout" if args.holdout else "train + dev", rows, time.perf_counter() - start, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
