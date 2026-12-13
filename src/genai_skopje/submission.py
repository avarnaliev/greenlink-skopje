"""Writes `Submission.md` exactly in the sample's format, and checks a finished file before it is sent; reads and
writes the predictions file it is made from."""

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

TITLE = "# Submission"
EVIDENCE_HEADING = "### Evidence"


class SubmissionError(ValueError):
    """The answers cannot form a valid submission."""


@dataclass(frozen=True)
class Answer:
    text: str
    evidence: tuple[str, ...]


def render_submission(question_ids: Sequence[str], answers: Mapping[str, Answer]) -> str:
    expected = set(question_ids)
    missing = [qid for qid in question_ids if qid not in answers]
    if missing:
        raise SubmissionError(f"Answers are missing for: {', '.join(missing)}.")
    unknown = [qid for qid in answers if qid not in expected]
    if unknown:
        raise SubmissionError(f"Answers for unknown questions: {', '.join(unknown)}.")
    chunks = [TITLE + "\n"]
    for qid in question_ids:
        text, evidence = _clean(qid, answers[qid])
        chunks.append(f"\n## {qid}\n\n{text}\n\n{EVIDENCE_HEADING}\n" + "\n".join(f"- {e}" for e in evidence) + "\n")
    return "".join(chunks)


def write_submission(path: Path, question_ids: Sequence[str], answers: Mapping[str, Answer]) -> Path:
    # Bytes, not text mode: Windows would otherwise turn LF into CRLF.
    path.write_bytes(render_submission(question_ids, answers).encode("utf-8"))
    return path


def check_submission(text: str, question_ids: Sequence[str], known_sources: Collection[str]) -> list[str]:
    """Every problem found in a finished submission; an empty list means it is valid."""
    problems: list[str] = []
    if text.startswith("﻿"):
        problems.append("The file starts with a BOM.")
        text = text[1:]
    if "\r" in text:
        problems.append("The file uses CRLF line endings; it must use LF.")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if lines[0] != TITLE:
        problems.append(f"The title '{TITLE}' must be the first line.")
    sections = _sections(lines)
    problems += _check_ids([qid for qid, _ in sections], question_ids)
    for qid, body in sections:
        problems += _check_section(qid, body, known_sources)
    return problems


def _clean(qid: str, answer: Answer) -> tuple[str, tuple[str, ...]]:
    text = answer.text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise SubmissionError(f"{qid}: the answer is empty.")
    if any(line.lstrip().startswith("#") for line in text.split("\n")):
        raise SubmissionError(f"{qid}: the answer contains a heading line, which would break the format.")
    if any("\n" in item or "\r" in item for item in answer.evidence):
        raise SubmissionError(f"{qid}: an evidence item contains a line break.")
    for item in answer.evidence:
        # Same rule as check_submission, so we never write a file the check rejects (review, 15.11.2026).
        problem = _evidence_shape_problem(item)
        if problem:
            raise SubmissionError(f"{qid}: the evidence item '{item.strip()}' {problem}.")
    return text, tuple(item.strip() for item in answer.evidence)


def _evidence_shape_problem(item: str) -> str | None:
    parts = [part.strip() for part in item.split("|")]
    if len(parts) != 3:
        return "does not have three parts"
    if not all(parts):
        return "has an empty part"
    return None


def _sections(lines: list[str]) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    for line in lines:
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)
    return sections


def _check_ids(found: list[str], expected: Sequence[str]) -> list[str]:
    problems = [f"{qid} appears more than once." for qid in sorted({q for q in found if found.count(q) > 1})]
    expected_set, found_set = set(expected), set(found)
    problems += [f"{qid} is missing." for qid in expected if qid not in found_set]
    problems += [f"{qid} is not a question in Test.csv." for qid in found if qid not in expected_set]
    first_seen = list(dict.fromkeys(q for q in found if q in expected_set))
    if first_seen != [q for q in expected if q in found_set]:
        problems.append("The questions are not in Test.csv order.")
    return problems


def _check_section(qid: str, body: list[str], known_sources: Collection[str]) -> list[str]:
    if EVIDENCE_HEADING not in body:
        return [f"{qid} has no '{EVIDENCE_HEADING}' heading."]
    split = body.index(EVIDENCE_HEADING)
    problems = [] if "\n".join(body[:split]).strip() else [f"{qid} has an empty answer."]
    for line in (line for line in body[split + 1:] if line.strip()):
        if not line.startswith("- "):
            problems.append(f"{qid}: the evidence line '{line}' does not start with '- '.")
            continue
        shape = _evidence_shape_problem(line[2:])
        source_id = line[2:].split("|")[0].strip()
        if shape:
            problems.append(f"{qid}: the evidence item '{line[2:]}' {shape}.")
        elif source_id not in known_sources:
            problems.append(f"{qid}: the evidence names unknown source {source_id}.")
    return problems


class PredictionsError(ValueError):
    """A predictions file is not JSON, names a question twice, or an entry is not {answer, evidence}."""


def parse_predictions(text: str) -> dict[str, Answer]:
    """`{id: {"answer": ..., "evidence": [...]}}`, the file of score-dev, answer and write-submission. An ID named
    twice is an error: JSON would keep the last one silently (package D2, 16.11.2026)."""
    try:
        raw = json.loads(text, object_pairs_hook=_once)
    except json.JSONDecodeError as error:
        raise PredictionsError(f"The predictions file is not JSON: {error}.") from error
    if not isinstance(raw, dict):
        raise PredictionsError("The predictions file must map question IDs to {answer, evidence}.")
    predictions: dict[str, Answer] = {}
    for qid, item in raw.items():
        answer, evidence = (item.get("answer"), item.get("evidence", [])) if isinstance(item, dict) else (None, None)
        if (not isinstance(answer, str) or not isinstance(evidence, list)
                or not all(isinstance(e, str) for e in evidence)):
            raise PredictionsError(f"The predictions entry for {qid} needs a text answer and a list of evidence "
                                   f"strings.")
        predictions[qid] = Answer(answer, tuple(evidence))
    return predictions


def render_predictions(answers: Mapping[str, Answer]) -> str:
    return json.dumps({qid: {"answer": answer.text, "evidence": list(answer.evidence)}
                       for qid, answer in answers.items()}, ensure_ascii=False) + "\n"


def _once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found: dict[str, object] = {}
    for key, value in pairs:
        if key in found:
            raise PredictionsError(f"The predictions file names {key} twice.")
        found[key] = value
    return found
