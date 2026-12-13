"""Helpers for the dev-set tool tests: a small challenge folder with Train sources, and spec files."""

import hashlib
import json
from pathlib import Path

from conftest import MANIFEST_COLUMNS, TRAIN_COLUMNS, manifest_row, question_row, write_csv
from genai_skopje.dataset import load_manifest, load_train
from test_sheets import build_xlsx

TRAIN_QUESTION = "How much did the total energy use of the region rise from 2023 to 2024 in GWh?"
TRAIN_EVIDENCE = ["book.xlsx, sheet Data, cell C3", "book.xlsx, sheet Data, cell B3"]
# Row 2: 2023 in B, 2024 in C; row 3: a part of row 2; row 4: text and an empty cell.
XLSX_ROWS = ('<row r="2"><c r="B2"><v>200</v></c><c r="C2"><v>250.5</v></c></row>'
             '<row r="3"><c r="B3"><v>50</v></c><c r="C3"><v>100.2</v></c><c r="D3"><v>0</v></c></row>'
             '<row r="4"><c r="A4" t="inlineStr"><is><t>Total</t></is></c></row>')


def make_data(root: Path, files: dict[str, tuple[str, bytes]],
              test_files: dict[str, tuple[str, bytes]] | None = None) -> Path:
    """A challenge folder: `files` are Train sources and `test_files` Test sources, as {id: (original, content)};
    Train.csv holds one example of case-e, whose sources are all the Train sources."""
    data = root / "data"
    (data / "sources").mkdir(parents=True)
    rows = []
    for source_set, group in (("Train", files), ("Test", test_files or {})):
        for source_id, (original, content) in group.items():
            (data / "sources" / f"{source_id}__{original}").write_bytes(content)
            rows.append(manifest_row(source_id, original, len(content), source_set=source_set))
    write_csv(data / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    train = question_row("t1", list(files), case="case-e", domain="buildings_energy")
    train |= {"Question": TRAIN_QUESTION, "Answer": "The regional total grew by 50.50 GWh.",
              "Evidence": json.dumps(TRAIN_EVIDENCE)}
    write_csv(data / "Train.csv", TRAIN_COLUMNS, [train])
    return data


def hashed_data(root: Path, sources: dict[str, tuple[str, bytes, str]]) -> Path:
    """A data folder for the readers: {id: (original, content, source set)} with each source's real SHA256."""
    data = root / "hashed"
    (data / "sources").mkdir(parents=True)
    rows = []
    for source_id, (original, content, source_set) in sources.items():
        (data / "sources" / f"{source_id}__{original}").write_bytes(content)
        rows.append(manifest_row(source_id, original, len(content), source_set, hashlib.sha256(content).hexdigest()))
    write_csv(data / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    return data


def xlsx_bytes(tmp: Path) -> bytes:
    return build_xlsx(tmp / "built.xlsx", {"Data": XLSX_ROWS}).read_bytes()


def loaded(data: Path) -> tuple[dict, list]:
    manifest = load_manifest(data)
    return manifest, load_train(data, manifest)


def toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {toml_value(v)}" for k, v in value.items()) + " }"
    return json.dumps(value, ensure_ascii=False)


def dev_question(qid: str = "dev-001", **overrides: object) -> dict:
    """A valid question on the Train workbook SRC_x: the rise from B2 to C2."""
    question = {"id": qid, "case_id": "case-e", "domain": "buildings_energy",
                "question": f"By how many GWh did consumption in the test region change ({qid})?",
                "context": "Use stored values.", "source_ids": ["SRC_x"], "split": "tune",
                "answer": "It rose by {difference:,.2f} GWh.", "recipe": "difference",
                "params": {"source": "SRC_x", "sheet": "Data", "new": "C2", "old": "B2"}}
    return question | overrides


def write_spec(path: Path, questions: list[dict], cases: dict[str, str] | None = None, **settings: object) -> Path:
    lines = [f"{key} = {toml_value(value)}"
             for key, value in ({"similarity_threshold": 0.35, "min_kinds": 1} | settings).items()]
    for case, mode in (cases if cases is not None else {"case-e": "stored"}).items():
        lines += ["", f"[cases.{json.dumps(case)}]", f"values = {toml_value(mode)}"]
    for question in questions:
        lines += ["", "[[question]]"] + [f"{key} = {toml_value(value)}" for key, value in question.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
