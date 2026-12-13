import csv
import json
from pathlib import Path

import pytest

MANIFEST_COLUMNS = ["Source_ID", "File", "Source_Set", "Original_File", "Publisher", "Licence", "Licence_URL",
                    "Bytes", "SHA256"]
TEST_COLUMNS = ["ID", "Case_ID", "Domain", "Question", "Context", "Source_IDs"]
TRAIN_COLUMNS = TEST_COLUMNS + ["Answer", "Evidence"]


def write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    # utf-8-sig on purpose: the challenge files start with a byte order mark.
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def manifest_row(source_id: str, original: str = "table.csv", size: int = 4, source_set: str = "Test",
                 sha256: str | None = None) -> dict[str, str]:
    # A fake hash by default: only the readers check it, and their tests pass the real one (15.11.2026).
    return {"Source_ID": source_id, "File": f"sources/{source_id}__{original}", "Source_Set": source_set,
            "Original_File": original, "Publisher": "City", "Licence": "CC BY 4.0",
            "Licence_URL": "https://creativecommons.org/licenses/by/4.0/", "Bytes": str(size),
            "SHA256": "ab" * 32 if sha256 is None else sha256}


def question_row(qid: str, sources: list[str], case: str = "case-1", domain: str = "urban_greenery") -> dict[str, str]:
    return {"ID": qid, "Case_ID": case, "Domain": domain, "Question": f"Question {qid}?",
            "Context": "Report to two decimals.", "Source_IDs": json.dumps(sources)}


def dev_row(qid: str, sources: list[str] | None = None, answer: str = "It is 2.5 hectares.",
            evidence: list[str] | None = None) -> dict[str, str]:
    """A valid dev row on the Train source SRC_b (plan.pdf) of the data_dir fixture."""
    row = question_row(qid, sources or ["SRC_b"], case="dev-case", domain="transport")
    return row | {"Answer": answer, "Evidence": json.dumps(["plan.pdf, page 3"] if evidence is None else evidence)}


def write_dev(path: Path, rows: list[dict[str, str]]) -> Path:
    write_csv(path, TRAIN_COLUMNS, rows)
    return path


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """A small, valid challenge folder: two sources, two Test questions, one Train example."""
    write_csv(tmp_path / "SourceManifest.csv", MANIFEST_COLUMNS,
              [manifest_row("SRC_a"), manifest_row("SRC_b", "plan.pdf", source_set="Train")])
    write_csv(tmp_path / "Test.csv", TEST_COLUMNS, [question_row("q2", ["SRC_a"]), question_row("q1", ["SRC_a"])])
    train = question_row("t1", ["SRC_b"], case="case-9", domain="transport")
    train |= {"Answer": "It is 3.48 hectares.", "Evidence": json.dumps(["plan.pdf, page 2"])}
    write_csv(tmp_path / "Train.csv", TRAIN_COLUMNS, [train])
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "SRC_a__table.csv").write_bytes(b"a,b\n")
    (sources / "SRC_b__plan.pdf").write_bytes(b"%PDF")
    return tmp_path
