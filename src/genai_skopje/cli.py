"""Command line.

  validate SUBMISSION                         check a finished Submission.md
  score-dev PREDICTIONS [--dev FILE]...       score predictions on the Train examples and our dev files, v1 and fair
  answer (--train | --dev FILE | --holdout)... | --test --out DIR [--limit N]
                                              answer with the model into DIR/run.jsonl and DIR/predictions.json
                                              (package D2, 16.11.2026); a stopped run resumes from them
  write-submission PREDICTIONS --out FILE     Submission.md in Test order, then checked as validate does
  calibration-report RUN_LOG                  the prompt estimate against the server's counts; changes nothing

Exit codes: 0 fine; 1 the submission has problems, a question of `answer` failed, or the report found no first call;
2 a usage or data error; 3 the model server is unavailable (`answer`).
"""

import argparse
import os
import platform
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TextIO

from genai_skopje.answering.calibration import SCALE_DECIMALS, calibrate
from genai_skopje.answering.agent import TRACE
from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import PromptError, load_prompts
from genai_skopje.answering.run import PREDICTIONS, RUN_LOG, RunInputs, run_questions
from genai_skopje.config import ConfigError, resolve_cache_dir, resolve_data_dir
from genai_skopje.dataset import (DataError, Question, Source, TrainExample, load_dev, load_manifest, load_test,
                                  load_train)
from genai_skopje.model.config import ModelSettings, load_model_settings
from genai_skopje.model.server import ModelServer
from genai_skopje.scoring import ScoringSettings, load_scoring_settings, score_dev
from genai_skopje.submission import (PredictionsError, SubmissionError, check_submission, parse_predictions,
                                     write_submission)

REPO = Path(__file__).resolve().parents[2]
DEV_DIR = REPO / "dev"
HOLDOUT_FILE = "holdout.csv"
# What the run line records when it cannot be known here.
UNKNOWN = "unknown"
# The suffix of a Submission.md before it has passed its checks.
TEMPORARY = ".tmp"
# After the overall scores of score-dev.
APPROXIMATE = "(approximate: see genai_skopje.scoring)"


class UsageError(Exception):
    """A file given on the command line is missing or malformed, or the arguments do not fit together."""


def main(argv: Sequence[str], environ: Mapping[str, str], config_file: Path, out: TextIO, *,
         server_factory: Callable[[ModelSettings], ModelServer] = ModelServer,
         sleep: Callable[[float], None] = time.sleep, dev_dir: Path = DEV_DIR) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai_skopje")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="check a finished Submission.md").add_argument("submission", type=Path)
    # "v1 and fair" early, so the help never wraps between them.
    score = commands.add_parser("score-dev", help="score predictions, v1 and fair, on the Train examples and any "
                                                  "--dev files (see genai_skopje.scoring)")
    score.add_argument("predictions", type=Path)
    score.add_argument("--dev", type=Path, action="append", default=[], metavar="FILE",
                       help="also score a dev CSV with the Train columns (repeatable)")
    answer = commands.add_parser("answer", help="answer questions with the model")
    answer.add_argument("--train", action="store_true", help="the Train questions")
    answer.add_argument("--dev", type=Path, action="append", default=[], metavar="FILE",
                        help="the questions of a dev CSV (repeatable)")
    answer.add_argument("--holdout", action="store_true", help="dev/holdout.csv: for the decision to submit only")
    answer.add_argument("--test", action="store_true", help="the Test questions, never with another set")
    answer.add_argument("--out", type=Path, required=True, help="the folder of run.jsonl and predictions.json")
    answer.add_argument("--limit", type=int, metavar="N", help="the first N questions only")
    writing = commands.add_parser("write-submission", help="Submission.md from predictions, in Test order")
    writing.add_argument("predictions", type=Path)
    writing.add_argument("--out", type=Path, required=True, metavar="FILE")
    commands.add_parser("calibration-report", help="the prompt estimate against the server's counts").add_argument(
        "run_log", type=Path)
    args = parser.parse_args(list(argv))
    try:
        if args.command == "calibration-report":
            return _calibration(args.run_log, load_model_settings(config_file).estimate_scale, out)
        if args.command == "answer":
            _check_answer(args)
        data_dir = resolve_data_dir(environ, config_file)
        manifest = load_manifest(data_dir)
        if args.command == "validate":
            return _validate(args.submission, [q.id for q in load_test(data_dir, manifest)], set(manifest), out)
        if args.command == "write-submission":
            return _write_submission(args.predictions, args.out, [q.id for q in load_test(data_dir, manifest)],
                                     set(manifest), out)
        if args.command == "answer":
            questions = _answer_questions(args, data_dir, manifest, dev_dir)
            settings = load_run_settings(config_file)
            if settings.answering.trace and args.test:
                raise UsageError("[answering] trace is for Train and dev runs; a Test run with it on is refused "
                                 "(the owner's decision of 20.11.2026).")
            inputs = RunInputs(data_dir, resolve_cache_dir(environ, config_file, data_dir), manifest, settings,
                               load_prompts(), _commit(), UNKNOWN, platform.platform(),
                               args.out / TRACE if settings.answering.trace else None)
            return run_questions(questions, inputs, server_factory(settings.model), args.out / RUN_LOG,
                                 args.out / PREDICTIONS, out, sleep=sleep)
        sets = [("train", load_train(data_dir, manifest))] + [(p.name, load_dev(p, manifest)) for p in args.dev]
        return _score_dev(args.predictions, sets, load_scoring_settings(config_file), out)
    except (ConfigError, DataError, UsageError, PredictionsError, PromptError) as error:
        print(f"Error: {error}", file=out)
        return 2


def _check_answer(args: argparse.Namespace) -> None:
    others = args.train or args.dev or args.holdout
    if not (others or args.test):
        raise UsageError("Choose the questions: --train, --dev FILE, --holdout, or --test.")
    if args.test and others:
        raise UsageError("--test goes alone: the Test questions are never mixed with another set.")
    if args.limit is not None and args.limit < 1:
        raise UsageError(f"--limit must be 1 or more, not {args.limit}.")


def _answer_questions(args: argparse.Namespace, data_dir: Path, manifest: dict[str, Source],
                      dev_dir: Path) -> list[Question]:
    if args.test:
        questions = load_test(data_dir, manifest)
    else:
        sets = (([("train", load_train(data_dir, manifest))] if args.train else [])
                + [(path.name, load_dev(path, manifest)) for path in args.dev]
                + ([(HOLDOUT_FILE, load_dev(dev_dir / HOLDOUT_FILE, manifest))] if args.holdout else []))
        questions = [example.question for example in _all_examples(sets)]
    return questions if args.limit is None else questions[:args.limit]


def _commit() -> str:
    """The commit of the code that runs, with "-dirty" when it has changes; UNKNOWN outside a git checkout."""
    try:
        done = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=40"],
                              capture_output=True, text=True, check=False)
    except OSError:
        return UNKNOWN
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else UNKNOWN


def _validate(path: Path, question_ids: list[str], sources: set[str], out: TextIO) -> int:
    # Plain utf-8, so a BOM stays visible and check_submission reports it.
    problems = check_submission(_read(path, "utf-8"), question_ids, sources)
    for problem in problems:
        print(problem, file=out)
    if problems:
        return 1
    print(f"OK: {len(question_ids)} questions, every check passed.", file=out)
    return 0


def _write_submission(path: Path, target: Path, question_ids: list[str], sources: set[str], out: TextIO) -> int:
    """Submission.md in Test order, then the checks of validate on the file written (package D2, 16.11.2026). It is
    written next to the target first and replaces it only when it passes: a file that fails is never left behind
    (review round 1, 16.11.2026)."""
    predictions = parse_predictions(_read(path, "utf-8-sig"))
    temporary = target.with_name(target.name + TEMPORARY)
    try:
        write_submission(temporary, question_ids, predictions)
        code = _validate(temporary, question_ids, sources, out)
        if code == 0:
            os.replace(temporary, target)
        return code
    except SubmissionError as error:
        print(f"Failed: {error}", file=out)
        return 1
    finally:
        temporary.unlink(missing_ok=True)


def _calibration(path: Path, scale: float, out: TextIO) -> int:
    found = calibrate(_read(path, "utf-8"), scale)
    if found is None:
        print(f"No first call with a prompt count in {path.name}.", file=out)
        return 1
    print(f"First calls with a prompt count: {found.count}", file=out)
    print(f"Prompt tokens counted by the server per estimated token: p50 {found.p50:.3f}, p95 {found.p95:.3f}",
          file=out)
    print(f"Suggested estimate_scale: {found.suggested_scale:.{SCALE_DECIMALS}f} (now {scale:.{SCALE_DECIMALS}f}). "
          f"Nothing was changed; set it under [model] in config.local.toml.", file=out)
    return 0


def _score_dev(path: Path, sets: list[tuple[str, list[TrainExample]]], settings: ScoringSettings,
               out: TextIO) -> int:
    """Score Train and each dev file; with dev files, overall lines per set and for all (15.11.2026). Every score is
    given twice: v1, the scorer before package P1, and fair (17.11.2026)."""
    predictions = parse_predictions(_read(path, "utf-8-sig"))
    examples = _all_examples(sets)
    known = {example.question.id for example in examples}
    questions = "Train question" if len(sets) == 1 else "Train or dev question"
    for qid in (q for q in predictions if q not in known):
        print(f"Warning: no {questions} {qid}; its prediction is ignored.", file=out)
    v1 = score_dev(examples, predictions)
    fair = score_dev(examples, predictions, fair=True, settings=settings)
    rows = [(qid, [_cell("v1", value), _cell("fair", fair.per_question[qid])])
            for qid, value in v1.per_question.items()]
    rows += [(domain, [_cell("v1", value), _cell("fair", fair.by_domain[domain])])
             for domain, value in v1.by_domain.items()]
    label = "overall"
    if len(sets) > 1:
        for name, set_examples in sets:
            set_fair = score_dev(set_examples, predictions, fair=True, settings=settings)
            rows += [(f"overall {name}", [_cell("v1", score_dev(set_examples, predictions).overall)]),
                     (f"overall {name}", [_cell("fair", set_fair.overall)])]
        label = "overall all"
    rows += [(label, [_cell("v1", v1.overall), APPROXIMATE]), (label, [_cell("fair", fair.overall), APPROXIMATE])]
    # The labels are padded to the longest, so the scores line up (review round 1, 17.11.2026).
    width = max(len(left) for left, _ in rows)
    for left, cells in rows:
        print("  ".join([left.ljust(width), *cells]), file=out)
    return 0


def _cell(mode: str, value: float) -> str:
    return f"{mode:<4} {value:.3f}"


def _all_examples(sets: list[tuple[str, list[TrainExample]]]) -> list[TrainExample]:
    # One ID in two sets would be scored twice and its prediction could not tell them apart.
    owner: dict[str, str] = {}
    for name, examples in sets:
        for qid in (example.question.id for example in examples):
            if qid in owner:
                raise DataError(f"{qid} is in both {owner[qid]} and {name}.")
            owner[qid] = name
    return [example for _, examples in sets for example in examples]


def _read(path: Path, encoding: str) -> str:
    if not path.is_file():
        raise UsageError(f"{path} not found.")
    try:
        return path.read_bytes().decode(encoding)
    except UnicodeDecodeError as error:
        # `>` in Windows PowerShell 5.1 writes UTF-16 (review, 15.11.2026).
        raise UsageError(f"{path} is not UTF-8 text ({error.reason}); save it as UTF-8.") from error
