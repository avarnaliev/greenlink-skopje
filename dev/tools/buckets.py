"""The failure buckets of a dev run (#679, 19.11.2026).

    python dev/tools/buckets.py PREDICTIONS RUN_LOG [--dev FILE] [--spec FILE] [--show]

Each dev question of a run's predictions.json and run.jsonl goes into the first bucket whose rule holds:

- OK: the fair score is 1;
- R1 source unreadable: a gold target whose every source the index cannot read;
- R2 gold not reached: a gold target that the pack does not label (gold.reached);
- E1 evidence: every answer element is right, the evidence is not;
- F1 format: a wrong number of the reference that the answer holds with another sign, rounded to fewer (but some)
  decimals, or scaled by 100 or 1/100 (near), or a format failure in the run; another number, such as any whole
  number of the answer, is not near (review round 1, 20.11.2026);
- C1 computation: the answer has a number and its recipe computes (every recipe but "marker");
- M1 model: everything else.

The pack is built again with retrieve() and pack(), as packing_eval does; no model is called and no cloud session is
used. A pack whose counts differ from the run's counters is flagged pack_mismatch, a question with follow-up rounds
follow_up (the pack built again is the first one only), and a question without an answer record no_answer_record.
With a pack mismatch the run's pack is not known, so R2 is uncertain: the report says so, and --show marks such an R2
row "R2?" (review round 1, 20.11.2026).
The points a question lost are 1 minus its score, and its share of the overall score: its weight in score_dev's mean
of domains of cases of questions. Prints the table of buckets, fair and v1, and with --show one line per question.
With --show each line also gives the model calls and generated tokens of its question's answer record, and a last line
their maximum and total per question; a question without them shows "–", never 0 (#681, 20.11.2026).
Only dev questions are read; holdout only when --dev names it.

Exit codes: 0 done, 2 a configuration, data or input error.
"""

import argparse
import json
import os
import re
import sys
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, load_reader_settings, resolve_cache_dir,
                                 resolve_data_dir)
from genai_skopje.dataset import DataError, TrainExample, load_dev, load_manifest
from genai_skopje.packing import load_packing_settings, pack
from genai_skopje.packing.model import Counts, Label
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.rank import retrieve
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.scoring import (Element, Number, ScoringSettings, answer_elements, element_correctness,
                                  load_scoring_settings, score_question)
from genai_skopje.submission import Answer, PredictionsError, parse_predictions
from genai_skopje.tools.config import load_tool_settings
from gold import Target, reached, targets
from retrieval_eval import DEV_DIR, DEV_FILE

BUCKETS = ("R1", "R2", "C1", "M1", "F1", "E1", "OK")
# The recipes whose answer is read, not computed.
NO_COMPUTATION = ("marker",)
SPEC_FILE = "questions.toml"
# The counts of a pack that the run's answer record keeps.
_PACK_COUNTS = ("included", "dropped", "cut", "evidence_tokens")
# A number as scoring reads one.
_NUMBER = re.compile(r"(?<![\w.,/])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
_SAME = 1e-9
# The scales of a number written as a percent of a fraction, or the other way round, with the decimals they add.
_SCALES = ((100, 0), (0.01, 2))
# What --show writes for calls or tokens the run log does not give.
UNKNOWN = "–"


class BucketError(Exception):
    """A run log or spec that cannot be read."""


@dataclass(frozen=True)
class Facts:
    answered: bool
    fair: float
    v1: float
    # The fair correctness of each element of the reference answer.
    correct: tuple[float, ...]
    targets: int
    unreadable: int
    unreached: int
    near: bool
    format_failures: bool
    computed: bool


@dataclass(frozen=True)
class Row:
    question_id: str
    bucket: str
    facts: Facts
    weight: float
    flags: tuple[str, ...]
    # The model calls and generated tokens of its answer record; None without them (#681, 20.11.2026).
    calls: int | None = None
    tokens: int | None = None


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def read_run(text: str) -> tuple[str | None, dict[str, dict], dict[str, tuple[int, int]]]:
    """(the run's commit, the counters of each answer record, its calls and tokens when it has them as whole numbers;
    the last record of an ID wins)."""
    commit, counters, usage = None, {}, {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise BucketError(f"run log line {number} is not JSON: {error}.") from error
        if not isinstance(record, dict):
            raise BucketError(f"run log line {number} is not a record.")
        if record.get("type") == "run":
            commit = record.get("commit")
        elif record.get("type") == "answer":
            if not isinstance(record.get("id"), str) or not isinstance(record.get("counters"), dict):
                raise BucketError(f"run log line {number}: an answer record needs an id and counters.")
            counters[record["id"]] = record["counters"]
            used = (record.get("calls"), record.get("tokens"))
            if all(_whole(value) for value in used):
                usage[record["id"]] = used
            else:
                usage.pop(record["id"], None)
    return commit, counters, usage


def read_recipes(text: str) -> dict[str, str]:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise BucketError(f"the spec is not valid TOML: {error}") from error
    return {item["id"]: item["recipe"] for item in raw.get("question", [])}


def pack_flags(counts: Counts, counters: Mapping | None) -> tuple[str, ...]:
    if counters is None:
        return ("no_answer_record",)
    flags = ("pack_mismatch",) if any(getattr(counts, name) != counters.get(name) for name in _PACK_COUNTS) else ()
    return flags + (("follow_up",) if counters.get("rounds") else ())


def _near(found: float, decimals: int, element: Number) -> bool:
    """Whether a number of the prediction (its magnitude and decimals) is the element's value with another sign or
    more decimals, rounded to fewer but some decimals, or scaled by 100 or 1/100."""
    wanted, digits = abs(element.value), element.decimals
    if abs(round(found, digits) - wanted) < _SAME:
        return True
    if 0 < decimals < digits and abs(round(wanted, decimals) - found) < _SAME:
        return True
    # A hundredth is compared at two more decimals, else every small whole number would round to it (review
    # round 2, 20.11.2026).
    return any(abs(round(found, digits + shift) - round(wanted * scale, digits + shift)) < _SAME
               for scale, shift in _SCALES)


def near(elements: Sequence[Element], correct: Sequence[float], prediction: str) -> bool:
    """A wrong number of the reference that the prediction holds in another form (_near)."""
    found = [(abs(float(m.group().replace(",", ""))), len(m.group().partition(".")[2]))
             for m in _NUMBER.finditer(prediction)]
    return any(isinstance(element, Number) and credit < 1 and any(_near(value, decimals, element)
                                                                   for value, decimals in found)
               for element, credit in zip(elements, correct))


def facts(example: TrainExample, prediction: Answer | None, golds: Sequence[Target], labels: Iterable[Label],
          unreadable: set[str], recipe: str | None, counters: Mapping | None, settings: ScoringSettings) -> Facts:
    q = example.question
    asked = f"{q.question}\n{q.context}"
    elements = answer_elements(example.answer, asked, fair=True, settings=settings)
    labels = list(labels)
    text = prediction.text if prediction else ""
    correct = tuple(element_correctness(e, text, fair=True, settings=settings, asked=asked) if prediction else 0.0
                    for e in elements)
    fair = score_question(example.answer, example.evidence, prediction, asked, fair=True,
                          settings=settings) if prediction else 0.0
    v1 = score_question(example.answer, example.evidence, prediction) if prediction else 0.0
    return Facts(
        answered=prediction is not None, fair=fair, v1=v1, correct=correct, targets=len(golds),
        unreadable=sum(bool(g.source_ids) and all(s in unreadable for s in g.source_ids) for g in golds),
        unreached=sum(not reached(g, labels) for g in golds), near=near(elements, correct, text),
        format_failures=bool(counters and counters.get("format_failures")),
        computed=recipe not in NO_COMPUTATION and any(isinstance(e, Number) for e in elements))


def bucket(found: Facts) -> str:
    if found.answered and found.fair >= 1:
        return "OK"
    if found.unreadable:
        return "R1"
    if found.unreached:
        return "R2"
    if found.correct and all(c >= 1 for c in found.correct):
        return "E1"
    if found.near or found.format_failures:
        return "F1"
    return "C1" if found.computed else "M1"


def weights(examples: Iterable[TrainExample]) -> dict[str, float]:
    """Each question's weight in the overall score: score_dev averages questions per case, cases per domain, then
    domains."""
    tree: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for example in examples:
        tree[example.question.domain][example.question.case_id].append(example.question.id)
    return {qid: 1 / (len(tree) * len(cases) * len(ids))
            for cases in tree.values() for ids in cases.values() for qid in ids}


def totals(rows: Iterable[Row]) -> dict[str, tuple[int, float, float, float, float]]:
    """Per bucket: (questions, lost fair, lost v1, share of the overall fair score lost, of the v1 score)."""
    sums = {name: [0, 0.0, 0.0, 0.0, 0.0] for name in BUCKETS}
    for row in rows:
        lost_fair, lost_v1 = 1 - row.facts.fair, 1 - row.facts.v1
        for index, value in enumerate((1, lost_fair, lost_v1, row.weight * lost_fair, row.weight * lost_v1)):
            sums[row.bucket][index] += value
    return {name: tuple(values) for name, values in sums.items()}


def report(rows: list[Row], commit: str | None, others: int, show: bool, out: TextIO) -> None:
    flags = [flag for row in rows for flag in row.flags]
    print(f"Buckets of {len(rows)} dev questions, run at {commit or 'unknown'}: pack mismatches "
          f"{flags.count('pack_mismatch')}, follow-up rounds {flags.count('follow_up')}, no answer record "
          f"{flags.count('no_answer_record')}, predictions of other questions {others}.", file=out)
    mismatched = [row for row in rows if "pack_mismatch" in row.flags]
    if mismatched:
        print(f"R2 is uncertain: {len(mismatched)} pack(s) built again differ from the run's "
              f"({sum(row.bucket == 'R2' for row in mismatched)} of them in R2); the run's packs are not known.",
              file=out)
    print(f"{'':<4}{'questions':>9}{'lost fair':>11}{'of overall':>12}{'lost v1':>9}{'of overall':>12}", file=out)
    for name, (count, lost_fair, lost_v1, share_fair, share_v1) in totals(rows).items():
        print(f"{name:<4}{count:>9}{lost_fair:>11.3f}{share_fair:>12.3f}{lost_v1:>9.3f}{share_v1:>12.3f}", file=out)
    fair = sum(row.weight * row.facts.fair for row in rows)
    v1 = sum(row.weight * row.facts.v1 for row in rows)
    print(f"Overall: fair {fair:.3f}, v1 {v1:.3f}; lost fair {1 - fair:.3f}, v1 {1 - v1:.3f}.", file=out)
    for row in rows if show else []:
        found = row.facts
        mark = "?" if row.bucket == "R2" and "pack_mismatch" in row.flags else ""
        print(f"{row.question_id} {row.bucket}{mark} fair {found.fair:.3f} v1 {found.v1:.3f} reached "
              f"{found.targets - found.unreached}/{found.targets} {' '.join(row.flags) or '-'} calls "
              f"{_known(row.calls)} tokens {_known(row.tokens)}", file=out)
    if show:
        calls = _most_and_all([row.calls for row in rows if row.calls is not None])
        tokens = _most_and_all([row.tokens for row in rows if row.tokens is not None])
        print(f"Per question: calls at most {calls[0]}, {calls[1]} in all; tokens at most {tokens[0]}, {tokens[1]} in "
              f"all.", file=out)


def _known(value: int | None) -> str:
    """A count of the run log, or "–" when the log does not give it."""
    return UNKNOWN if value is None else str(value)


def _most_and_all(values: list[int]) -> tuple[str, str]:
    """The largest of the counts and their sum, or "–" for both without any."""
    return (str(max(values)), str(sum(values))) if values else (UNKNOWN, UNKNOWN)


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/buckets.py")
    parser.add_argument("predictions", type=Path, help="the run's predictions.json")
    parser.add_argument("run_log", type=Path, help="the run's run.jsonl")
    parser.add_argument("--dev", type=Path, default=DEV_DIR / DEV_FILE, help="the dev questions of the run")
    parser.add_argument("--spec", type=Path, default=DEV_DIR / SPEC_FILE, help="the spec with each recipe")
    parser.add_argument("--show", action="store_true", help="one line per question")
    args = parser.parse_args(argv)
    try:
        predictions = parse_predictions(args.predictions.read_text(encoding="utf-8-sig"))
        commit, counters, usage = read_run(args.run_log.read_text(encoding="utf-8"))
        recipes = read_recipes(args.spec.read_text(encoding="utf-8"))
        data_dir = resolve_data_dir(environ, config_file)
        readers, settings = load_reader_settings(config_file), load_retrieval_settings(config_file)
        packing, scoring = load_packing_settings(config_file), load_scoring_settings(config_file)
        tools, cache_dir = load_tool_settings(config_file), resolve_cache_dir(environ, config_file, data_dir)
        manifest = load_manifest(data_dir)
        examples = load_dev(args.dev, manifest)
    except (OSError, ConfigError, DataError, PredictionsError, BucketError) as error:
        print(f"Error: {error}", file=out)
        return 2
    weight = weights(examples)
    rows = []
    with IndexStore(data_dir, readers, settings, cache_dir, tools) as store:
        for example in examples:
            q = example.question
            packed = pack(q, retrieve(q, manifest, data_dir, store=store, settings=settings), manifest, store=store,
                          settings=packing)
            unreadable = {s for s in q.source_ids if isinstance(store.get(manifest[s]), SourceProblem)}
            found = facts(example, predictions.get(q.id), targets(example, manifest), packed.labels.values(),
                          unreadable, recipes.get(q.id), counters.get(q.id), scoring)
            rows.append(Row(q.id, bucket(found), found, weight[q.id], pack_flags(packed.counts, counters.get(q.id)),
                            *usage.get(q.id, (None, None))))
    others = len(set(predictions) - set(weight))
    report(rows, commit, others, args.show, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
