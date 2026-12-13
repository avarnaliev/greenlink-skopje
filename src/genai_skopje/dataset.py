"""Reads the challenge's question files and source manifest into typed records, failing loudly on bad input."""

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

MANIFEST_FILE = "SourceManifest.csv"
TEST_FILE = "Test.csv"
TRAIN_FILE = "Train.csv"
_TRAIN_SET = "train"
_QUESTION_COLUMNS = ("ID", "Case_ID", "Domain", "Question", "Context", "Source_IDs")
_MANIFEST_COLUMNS = ("Source_ID", "File", "Source_Set", "Original_File", "Publisher", "Licence", "Bytes", "SHA256")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class DataError(Exception):
    """A challenge file is missing or does not have the expected shape."""


@dataclass(frozen=True)
class Source:
    source_id: str
    file: str
    source_set: str
    original_file: str
    publisher: str
    licence: str
    bytes: int
    # Lower-case hex; the readers check the file against it before reading (package B1a, 15.11.2026).
    sha256: str


@dataclass(frozen=True)
class Question:
    id: str
    case_id: str
    domain: str
    question: str
    context: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class TrainExample:
    question: Question
    answer: str
    evidence: tuple[str, ...]


def load_manifest(data_dir: Path) -> dict[str, Source]:
    manifest: dict[str, Source] = {}
    for row in _read_rows(data_dir / MANIFEST_FILE, _MANIFEST_COLUMNS):
        source_id = row["Source_ID"].strip()
        if not source_id:
            raise DataError(f"{MANIFEST_FILE}: a row has an empty Source_ID.")
        if source_id in manifest:
            raise DataError(f"{MANIFEST_FILE}: duplicate Source_ID {source_id}.")
        size = row["Bytes"].strip()
        if not (size.isascii() and size.isdecimal()):
            raise DataError(f"{MANIFEST_FILE}: {source_id} has Bytes '{size}', not a whole number.")
        digest = row["SHA256"].strip().lower()
        if not _SHA256.fullmatch(digest):
            raise DataError(f"{MANIFEST_FILE}: {source_id} has SHA256 '{digest}', not 64 hexadecimal digits.")
        manifest[source_id] = Source(source_id, row["File"].strip(), row["Source_Set"].strip(),
                                     row["Original_File"].strip(), row["Publisher"].strip(),
                                     row["Licence"].strip(), int(size), digest)
    return manifest


def load_test(data_dir: Path, manifest: dict[str, Source]) -> list[Question]:
    return [_question(row, manifest, TEST_FILE)
            for row in _unique_ids(_read_rows(data_dir / TEST_FILE, _QUESTION_COLUMNS), TEST_FILE)]


def load_train(data_dir: Path, manifest: dict[str, Source]) -> list[TrainExample]:
    return _examples(data_dir / TRAIN_FILE, manifest)


def load_dev(path: Path, manifest: dict[str, Source]) -> list[TrainExample]:
    """Our own development questions: the Train columns, from the Train sources only (15.11.2026)."""
    examples = _examples(path, manifest)
    if not examples:
        raise DataError(f"{path.name} has no questions.")
    for example in examples:
        _check_dev(example, manifest, path.name)
    return examples


def _check_dev(example: TrainExample, manifest: dict[str, Source], file: str) -> None:
    # The challenge forbids building anything from the Test sources (rules, 15.11.2026).
    q = example.question
    outside = [s for s in q.source_ids if manifest[s].source_set.strip().lower() != _TRAIN_SET]
    if outside:
        raise DataError(f"{file}: {q.id} names source(s) outside the Train set: {', '.join(outside)}.")
    # Train may leave evidence empty; a dev row is our own and must say where its answer comes from (15.11.2026).
    if not example.answer:
        raise DataError(f"{file}: {q.id} has an empty Answer.")
    if not example.evidence:
        raise DataError(f"{file}: {q.id} has no Evidence.")
    # Without the empty names: "x".startswith("") is True and would let any evidence through.
    names = tuple(name for name in (manifest[s].original_file.lower() for s in q.source_ids) if name)
    wrong = [item for item in example.evidence if not any(_cites(item.lower(), name) for name in names)]
    if wrong:
        raise DataError(f"{file}: {q.id} has evidence that does not start with {' or '.join(names)}: {wrong[0]}")


def _cites(item: str, name: str) -> bool:
    # The name must end there, at a comma or white space: "plan.pdfx" or "plan.pdf.bak" is another file (review,
    # 15.11.2026).
    rest = item[len(name):]
    return item.startswith(name) and (not rest or rest[0] == "," or rest[0].isspace())


def _examples(path: Path, manifest: dict[str, Source]) -> list[TrainExample]:
    rows = _unique_ids(_read_rows(path, _QUESTION_COLUMNS + ("Answer", "Evidence")), path.name)
    return [TrainExample(_question(row, manifest, path.name), row["Answer"].strip(),
                         _string_list(row, "Evidence", path.name, allow_empty=True))
            for row in rows]


def _read_rows(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise DataError(f"{path.name} not found in {path.parent}.")
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in columns if c not in (reader.fieldnames or [])]
            if missing:
                raise DataError(f"{path.name} is missing the column(s): {', '.join(missing)}.")
            return [_whole_row(row, path.name, reader.line_num) for row in reader]
    except UnicodeDecodeError as error:
        raise DataError(f"{path.name} is not UTF-8 text ({error.reason}).") from error


def _whole_row(row: dict, file: str, line: int) -> dict[str, str]:
    # csv puts extra cells under the key None and fills missing ones with None (review, 15.11.2026).
    if None in row:
        raise DataError(f"{file}: line {line} has more columns than the header.")
    if any(value is None for value in row.values()):
        raise DataError(f"{file}: line {line} has fewer columns than the header.")
    return row


def _unique_ids(rows: list[dict[str, str]], file: str) -> list[dict[str, str]]:
    seen: set[str] = set()
    for row in rows:
        qid = row["ID"].strip()
        if not qid:
            raise DataError(f"{file}: a row has an empty ID.")
        if qid in seen:
            raise DataError(f"{file}: duplicate ID {qid}.")
        seen.add(qid)
    return rows


def _question(row: dict[str, str], manifest: dict[str, Source], file: str) -> Question:
    sources = _string_list(row, "Source_IDs", file, allow_empty=False)
    unknown = [s for s in sources if s not in manifest]
    if unknown:
        raise DataError(f"{file}: {row['ID'].strip()} names unknown source(s): {', '.join(unknown)}.")
    return Question(row["ID"].strip(), row["Case_ID"].strip(), row["Domain"].strip(), row["Question"].strip(),
                    row["Context"].strip(), sources)


def _string_list(row: dict[str, str], column: str, file: str, *, allow_empty: bool) -> tuple[str, ...]:
    qid = row["ID"].strip()
    try:
        value = json.loads(row[column])
    except json.JSONDecodeError as error:
        raise DataError(f"{file}: {qid} has {column} that is not JSON: {error}.") from error
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value) or (not value and not allow_empty):
        raise DataError(f"{file}: {qid} has {column} that is not a non-empty list of strings.")
    return tuple(v.strip() for v in value)
