"""The runner of a cloud job (package D2, 16.11.2026). dev/tools/remote_vm.py answer-bg starts it on the machine as

    python -m genai_skopje.answering.remote --root ROOT --job ROOT/inbox/job.json --out ROOT/results/run.jsonl

It answers the job's set (dev, Train or Test) from ROOT/data, with the cache in ROOT/cache, under the settings of the
job: its model pins over [model], and the local tables of [answering], [packing], [retrieval] and [readers] that
prepare took from config.local.toml (job.json "settings"; the owner's decision of 16.11.2026), and [tools] since #680
(20.11.2026), read by the same loaders as a local config. It writes the typed run log at --out and predictions.json
next to it, and with [answering] trace on the agent's trace.jsonl too, never for a Test job: remote_vm.py status reads
the log, pack-results takes them all. Exit codes as run_questions; 2 also for a job or data that cannot be used.
"""

import argparse
import json
import platform
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import TextIO

from genai_skopje.answering.agent import TRACE
from genai_skopje.answering.config import RunSettings, config_text, load_run_settings
from genai_skopje.answering.prompts import PromptError, load_prompts
from genai_skopje.answering.run import EXIT_REFUSED, PREDICTIONS, RunInputs, run_questions
from genai_skopje.config import ConfigError
from genai_skopje.dataset import DataError, Question, Source, load_dev, load_manifest, load_test, load_train
from genai_skopje.model.config import ModelSettings
from genai_skopje.model.server import ModelServer

# The folders of a job on the machine, as remote_vm.py lays them out.
DATA, CACHE, CODE = "data", "cache", "code"
# The run line's GPU: the runner does not ask the machine for it.
GPU_UNKNOWN = "unknown"


def _questions(spec: dict, root: Path, data: Path, manifest: dict[str, Source]) -> list[Question]:
    kind = spec["set"]
    if kind == "Test":
        return load_test(data, manifest)
    if kind == "Train":
        examples = load_train(data, manifest)
    elif kind == "dev":
        examples = load_dev(root.joinpath(CODE, *PurePosixPath(spec["dev_file"]).parts), manifest)
    else:
        raise DataError(f"The job's set {kind!r} is not dev, Train or Test.")
    return [example.question for example in examples]


def job_settings(spec: dict) -> RunSettings:
    """The settings of a job: its tables written into a config file, read and checked by the loaders, and its model
    pins over [model]."""
    with tempfile.TemporaryDirectory(prefix="genai-skopje-job-") as folder:
        path = Path(folder) / "job.toml"
        path.write_text(config_text(spec.get("settings", {})), encoding="utf-8")
        return load_run_settings(path, spec["model"])


def main(argv: Sequence[str], out: TextIO, *, server_factory: Callable[[ModelSettings], ModelServer] = ModelServer,
         sleep: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai_skopje.answering.remote")
    parser.add_argument("--root", required=True, type=Path, help="the job's folder on this machine")
    parser.add_argument("--job", required=True, type=Path, help="the job's job.json")
    parser.add_argument("--out", required=True, type=Path, help="the run log; predictions.json goes next to it")
    args = parser.parse_args(list(argv))
    try:
        spec = json.loads(args.job.read_text(encoding="utf-8"))
        settings = job_settings(spec)
        data = args.root / DATA
        manifest = load_manifest(data)
        if settings.answering.trace and spec["set"] == "Test":
            raise ValueError("[answering] trace is for Train and dev jobs; a Test job with it on is refused (the "
                             "owner's decision of 20.11.2026).")
        questions = _questions(spec, args.root, data, manifest)
        inputs = RunInputs(data, args.root / CACHE, manifest, settings, load_prompts(), str(spec["commit"]),
                           GPU_UNKNOWN, platform.platform(),
                           args.out.with_name(TRACE) if settings.answering.trace else None)
    except (OSError, ValueError, KeyError, TypeError, ConfigError, DataError, PromptError) as error:
        print(f"Error: {type(error).__name__}: {error}", file=out)
        return EXIT_REFUSED
    return run_questions(questions, inputs, server_factory(settings.model), args.out,
                         args.out.with_name(PREDICTIONS), out, sleep=sleep)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], sys.stdout))
