"""The sheets of a family of facts for questions, without a model: which kinds the program is sure of for each part of
a question and which facts they give (the sentences the model would be shown).

    python dev/tools/family_sheets.py --config config.local.toml --ids ids.txt --out sheets.jsonl [--family codetables]
    python dev/tools/family_sheets.py --config config.local.toml --all --out overlap.jsonl

For each question id of the Test set (one per line in the --ids file, "#" starts a comment) the tool lets the family
recognise the question (the family flag is forced on), splits the question into parts (families/parts.py), asks the
kinds the program is sure of for each part (families/by_part.py) and computes the facts of each of them and the sheet
of the part (the kinds by turns, as the generic part writes it). No model is called. One JSON line per question:

    {"id", "recognized", "code", "parts": [{"n", "kinds", "facts": {kind: [sentences]}, "sheet": [sentences]}],
     "seconds"}

`code` is the reason the family gave when it did not recognise the question. The text of the question is never
written. With --all every Test question is recognised and only {"id", "recognized", "code", "seconds"} is written, for
checking which questions two families both recognise. The last line printed is a one-line summary.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TextIO

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from genai_skopje.answering.config import RunSettings, load_run_settings  # noqa: E402
from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, resolve_cache_dir,  # noqa: E402
                                 resolve_data_dir)
from genai_skopje.dataset import DataError, Question, load_manifest, load_test  # noqa: E402
from genai_skopje.families.by_part import part_facts, sure_kinds_of  # noqa: E402
from genai_skopje.families.parts import split_parts  # noqa: E402
from genai_skopje.families.provider import FamilyProvider, Menu, NotRecognized  # noqa: E402

FAMILIES = ("codetables", "gtfs")
UNKNOWN = "not_recognized"
CRASH = "crash"


def provider_of(name: str) -> tuple[FamilyProvider, str]:
    """The provider called `name` and the setting that turns it on."""
    if name == "codetables":
        from genai_skopje.codetables.provider import CodeTablesProvider
        return CodeTablesProvider(), "family_codetables"
    from genai_skopje.gtfs.provider import GtfsProvider
    return GtfsProvider(), "family_gtfs"


def read_ids(path: Path) -> list[str]:
    lines = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line]


def sheet_of(provider: FamilyProvider, question: Question, sources: Mapping[str, object], data_dir: Path,
             settings: RunSettings, cache_dir: Path | None, with_parts: bool) -> dict[str, object]:
    """The record of one question; the time is added by the caller."""
    record: dict[str, object] = {"id": question.id, "recognized": False, "code": ""}
    try:
        found = provider.recognize(question, sources, data_dir, (), settings, cache_dir)  # type: ignore[arg-type]
    except NotRecognized as error:
        record["code"] = error.code
        return record
    except Exception as error:  # noqa: BLE001 - a crash is a result of the run, not the end of it
        record["code"] = f"{CRASH}:{type(error).__name__}"
        return record
    if found is None:
        record["code"] = UNKNOWN
        return record
    record["recognized"] = True
    if not with_parts:
        return record
    cfg = settings.answering
    parts: list[dict[str, object]] = []
    if isinstance(found, Menu):
        texts = split_parts(question.question, cfg.family_parts_max, cfg.family_abbreviations)
        ids = [kind.id for kind in found.kinds()]
        sure = sure_kinds_of(found, texts, ids)
        for number, (text, kinds) in enumerate(zip(texts, sure), 1):
            by_kind = {kind: [fact.sentence for fact in found.facts_for(kind, text, None, cfg.family_part_facts)]
                       for kind in kinds}
            sheet = [fact.sentence for fact in part_facts(found, text, kinds, None, cfg)]  # type: ignore[arg-type]
            parts.append({"n": number, "kinds": kinds, "facts": by_kind, "sheet": sheet})
    record["parts"] = parts
    return record


def run(questions: Sequence[Question], sources: Mapping[str, object], data_dir: Path, settings: RunSettings,
        cache_dir: Path | None, family: str, with_parts: bool, out: TextIO) -> tuple[int, int, float]:
    """Writes one line per question to `out`; (questions, recognised, seconds)."""
    provider, flag = provider_of(family)
    forced = replace(settings, answering=replace(settings.answering, **{flag: True}))
    recognised, started = 0, time.perf_counter()
    for question in questions:
        begun = time.perf_counter()
        record = sheet_of(provider, question, sources, data_dir, forced, cache_dir, with_parts)
        record["seconds"] = round(time.perf_counter() - begun, 3)
        recognised += bool(record["recognized"])
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()
    return len(questions), recognised, time.perf_counter() - started


def main(argv: Sequence[str], environ: Mapping[str, str], out: TextIO) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/family_sheets.py")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_FILE), help="the local settings file")
    parser.add_argument("--ids", help="a file with a Test question id on each line")
    parser.add_argument("--all", action="store_true", help="every Test question; only id, recognized, code, seconds")
    parser.add_argument("--out", required=True, help="the JSON lines file to write")
    parser.add_argument("--family", default="codetables", choices=FAMILIES)
    args = parser.parse_args(list(argv))
    if bool(args.ids) == args.all:
        print("Error: give --ids or --all, not both and not neither.", file=out)
        return 2
    config_file = Path(args.config)
    try:
        data_dir = resolve_data_dir(environ, config_file)
        settings = load_run_settings(config_file if config_file.is_file() else None)
        cache_dir = resolve_cache_dir(environ, config_file, data_dir)
        manifest = load_manifest(data_dir)
        questions = load_test(data_dir, manifest)
        if args.ids:
            wanted = read_ids(Path(args.ids))
            by_id = {question.id: question for question in questions}
            missing = [item for item in wanted if item not in by_id]
            if missing:
                print(f"Error: {len(missing)} id(s) are not Test questions, the first is {missing[0]}.", file=out)
                return 2
            questions = [by_id[item] for item in wanted]
    except (ConfigError, DataError, OSError) as error:
        print(f"Error: {error}", file=out)
        return 2
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        count, recognised, seconds = run(questions, manifest, data_dir, settings, cache_dir, args.family,
                                         not args.all, handle)
    print(f"{args.family}: {recognised} of {count} questions recognised in {seconds:.1f} s", file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, sys.stdout))
