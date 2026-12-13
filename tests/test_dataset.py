import json
import os
from pathlib import Path

import pytest

from conftest import (MANIFEST_COLUMNS, TEST_COLUMNS, TRAIN_COLUMNS, dev_row, manifest_row, question_row, write_csv,
                      write_dev)
from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import DataError, load_dev, load_manifest, load_test, load_train


def test_manifest_is_read_by_source_id(data_dir: Path) -> None:
    manifest = load_manifest(data_dir)

    assert set(manifest) == {"SRC_a", "SRC_b"}
    source = manifest["SRC_b"]
    assert (source.file, source.original_file, source.source_set, source.bytes) == (
        "sources/SRC_b__plan.pdf", "plan.pdf", "Train", 4)
    assert source.licence == "CC BY 4.0"


def test_test_questions_keep_the_file_order(data_dir: Path) -> None:
    questions = load_test(data_dir, load_manifest(data_dir))

    assert [q.id for q in questions] == ["q2", "q1"]
    assert questions[0].source_ids == ("SRC_a",)
    assert (questions[0].case_id, questions[0].domain) == ("case-1", "urban_greenery")
    assert questions[0].context == "Report to two decimals."


def test_train_examples_carry_answer_and_evidence(data_dir: Path) -> None:
    [example] = load_train(data_dir, load_manifest(data_dir))

    assert example.question.id == "t1"
    assert example.answer == "It is 3.48 hectares."
    assert example.evidence == ("plan.pdf, page 2",)


def test_a_missing_file_is_named(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="SourceManifest.csv"):
        load_manifest(tmp_path)


def test_a_missing_column_is_named(data_dir: Path) -> None:
    write_csv(data_dir / "Test.csv", TEST_COLUMNS[:-1], [{c: "x" for c in TEST_COLUMNS[:-1]}])

    with pytest.raises(DataError, match="Source_IDs"):
        load_test(data_dir, load_manifest(data_dir))


def test_a_duplicate_question_id_is_an_error(data_dir: Path) -> None:
    write_csv(data_dir / "Test.csv", TEST_COLUMNS, [question_row("q1", ["SRC_a"]), question_row("q1", ["SRC_a"])])

    with pytest.raises(DataError, match="q1"):
        load_test(data_dir, load_manifest(data_dir))


def test_an_empty_question_id_is_an_error(data_dir: Path) -> None:
    write_csv(data_dir / "Test.csv", TEST_COLUMNS, [question_row("  ", ["SRC_a"])])

    with pytest.raises(DataError, match="empty ID"):
        load_test(data_dir, load_manifest(data_dir))


@pytest.mark.parametrize("value", ["not json", json.dumps("SRC_a"), json.dumps([1]), json.dumps([])])
def test_source_ids_must_be_a_non_empty_list_of_strings(data_dir: Path, value: str) -> None:
    row = question_row("q1", ["SRC_a"]) | {"Source_IDs": value}
    write_csv(data_dir / "Test.csv", TEST_COLUMNS, [row])

    with pytest.raises(DataError, match="q1.*Source_IDs"):
        load_test(data_dir, load_manifest(data_dir))


def test_an_unknown_source_is_an_error(data_dir: Path) -> None:
    write_csv(data_dir / "Test.csv", TEST_COLUMNS, [question_row("q1", ["SRC_zzz"])])

    with pytest.raises(DataError, match="SRC_zzz"):
        load_test(data_dir, load_manifest(data_dir))


def test_train_evidence_must_be_a_list_of_strings(data_dir: Path) -> None:
    row = question_row("t1", ["SRC_b"]) | {"Answer": "x", "Evidence": json.dumps({"a": 1})}
    write_csv(data_dir / "Train.csv", TRAIN_COLUMNS, [row])

    with pytest.raises(DataError, match="t1.*Evidence"):
        load_train(data_dir, load_manifest(data_dir))


def test_a_duplicate_source_id_is_an_error(data_dir: Path) -> None:
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS, [manifest_row("SRC_a"), manifest_row("SRC_a")])

    with pytest.raises(DataError, match="SRC_a"):
        load_manifest(data_dir)


def test_a_short_row_in_the_manifest_is_named(data_dir: Path) -> None:
    (data_dir / "SourceManifest.csv").write_text(",".join(MANIFEST_COLUMNS) + "\nSRC_a,sources/SRC_a__t.csv\n",
                                                 encoding="utf-8")

    with pytest.raises(DataError, match="SourceManifest.csv.*line 2.*fewer columns"):
        load_manifest(data_dir)


def test_a_long_row_is_named(data_dir: Path) -> None:
    header = ",".join(TEST_COLUMNS)
    (data_dir / "Test.csv").write_text(f'{header}\nq1,c,d,Q,C,"[""SRC_a""]",extra\n', encoding="utf-8")

    with pytest.raises(DataError, match="Test.csv.*line 2.*more columns"):
        load_test(data_dir, load_manifest(data_dir))


def test_a_short_row_in_the_questions_is_named(data_dir: Path) -> None:
    (data_dir / "Test.csv").write_text(",".join(TEST_COLUMNS) + "\nq1,c,d,Q\n", encoding="utf-8")

    with pytest.raises(DataError, match="Test.csv.*line 2.*fewer columns"):
        load_test(data_dir, load_manifest(data_dir))


def test_a_file_that_is_not_utf8_is_named(data_dir: Path) -> None:
    (data_dir / "Test.csv").write_bytes(",".join(TEST_COLUMNS).encode() + "\nq1,c,d,Шума,C,[]\n".encode("cp1251"))

    with pytest.raises(DataError, match="Test.csv is not UTF-8"):
        load_test(data_dir, load_manifest(data_dir))


def test_an_empty_source_id_is_an_error(data_dir: Path) -> None:
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS, [manifest_row("  ")])

    with pytest.raises(DataError, match="empty Source_ID"):
        load_manifest(data_dir)


@pytest.mark.parametrize("size", ["", "x", "-1", "²"])
def test_source_bytes_must_be_a_whole_number(data_dir: Path, size: str) -> None:
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS, [manifest_row("SRC_a") | {"Bytes": size}])

    with pytest.raises(DataError, match="SRC_a.*Bytes"):
        load_manifest(data_dir)


def test_the_manifest_hash_is_read_in_lower_case(data_dir: Path) -> None:
    # The readers check each source against it before reading (package B1a, 15.11.2026).
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS, [manifest_row("SRC_a") | {"SHA256": " " + "AB" * 32}])

    assert load_manifest(data_dir)["SRC_a"].sha256 == "ab" * 32


@pytest.mark.parametrize("value", ["ab" * 31 + "a", "ab" * 32 + "a", "zz" * 32, ""],
                         ids=["63-chars", "65-chars", "not-hex", "empty"])
def test_a_hash_that_is_not_sha256_names_the_source(data_dir: Path, value: str) -> None:
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS, [manifest_row("SRC_a") | {"SHA256": value}])

    with pytest.raises(DataError, match="SRC_a has SHA256 .*not 64 hexadecimal digits"):
        load_manifest(data_dir)


def test_a_dev_file_loads_like_train(data_dir: Path, tmp_path: Path) -> None:
    path = write_dev(tmp_path / "dev.csv", [dev_row("d2"), dev_row("d1")])

    examples = load_dev(path, load_manifest(data_dir))

    assert [e.question.id for e in examples] == ["d2", "d1"]
    assert examples[0].question.source_ids == ("SRC_b",)
    assert (examples[0].answer, examples[0].evidence) == ("It is 2.5 hectares.", ("plan.pdf, page 3",))


def test_a_dev_file_with_only_a_header_is_an_error(data_dir: Path, tmp_path: Path) -> None:
    path = write_dev(tmp_path / "dev.csv", [])

    with pytest.raises(DataError, match="dev.csv.*no questions"):
        load_dev(path, load_manifest(data_dir))


def test_a_missing_dev_file_is_an_error(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(DataError, match="dev.csv not found"):
        load_dev(tmp_path / "dev.csv", load_manifest(data_dir))


@pytest.mark.parametrize("content, message", [
    (",".join(TRAIN_COLUMNS[:-1]) + "\n", "missing the column.*Evidence"),
    (None, "duplicate ID d1"),
    (",".join(TRAIN_COLUMNS).encode() + "\nd1,c,d,Шума,C,[],A,[]\n".encode("cp1251"), "dev.csv is not UTF-8"),
    (",".join(TRAIN_COLUMNS) + '\nd1,c,d,Q,C,"[""SRC_b""]",A,[],extra\n', "line 2 has more columns"),
    (",".join(TRAIN_COLUMNS) + "\nd1,c,d,Q\n", "line 2 has fewer columns"),
], ids=["missing-column", "duplicate-id", "not-utf8", "long-row", "short-row"])
def test_a_dev_file_is_checked_like_train(data_dir: Path, tmp_path: Path, content: str | bytes | None,
                                          message: str) -> None:
    # Guard: the dev reader reuses the Train checks (15.11.2026).
    path = tmp_path / "dev.csv"
    if content is None:
        write_dev(path, [dev_row("d1"), dev_row("d1")])
    else:
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))

    with pytest.raises(DataError, match=message):
        load_dev(path, load_manifest(data_dir))


@pytest.mark.parametrize("sources", [["SRC_a"], ["SRC_b", "SRC_a"]], ids=["test-source", "one-of-two"])
def test_a_dev_question_may_use_only_train_sources(data_dir: Path, tmp_path: Path, sources: list[str]) -> None:
    path = write_dev(tmp_path / "dev.csv", [dev_row("d1", sources)])

    with pytest.raises(DataError, match="dev.csv: d1 .*outside the Train set: SRC_a"):
        load_dev(path, load_manifest(data_dir))


@pytest.mark.parametrize("source_set", [" train ", "TRAIN"])
def test_the_train_set_name_ignores_spaces_and_case(data_dir: Path, tmp_path: Path, source_set: str) -> None:
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS,
              [manifest_row("SRC_b", "plan.pdf", source_set=source_set)])
    path = write_dev(tmp_path / "dev.csv", [dev_row("d1")])

    assert [e.question.id for e in load_dev(path, load_manifest(data_dir))] == ["d1"]


def test_a_dev_question_with_an_unknown_source_is_an_error(data_dir: Path, tmp_path: Path) -> None:
    # Guard: the shared reader already refuses unknown sources (15.11.2026).
    path = write_dev(tmp_path / "dev.csv", [dev_row("d1", ["SRC_zzz"])])

    with pytest.raises(DataError, match="dev.csv: d1 names unknown source"):
        load_dev(path, load_manifest(data_dir))


@pytest.mark.parametrize("answer", ["", "   "])
def test_a_dev_answer_must_not_be_empty(data_dir: Path, tmp_path: Path, answer: str) -> None:
    path = write_dev(tmp_path / "dev.csv", [dev_row("d1", answer=answer)])

    with pytest.raises(DataError, match="dev.csv: d1 has an empty Answer"):
        load_dev(path, load_manifest(data_dir))


def test_a_dev_question_must_cite_evidence(data_dir: Path, tmp_path: Path) -> None:
    path = write_dev(tmp_path / "dev.csv", [dev_row("d1", evidence=[])])

    with pytest.raises(DataError, match="dev.csv: d1 has no Evidence"):
        load_dev(path, load_manifest(data_dir))


def test_train_may_still_have_empty_evidence(data_dir: Path) -> None:
    # Guard: only dev rows must cite evidence; Train is read as before (15.11.2026).
    row = question_row("t1", ["SRC_b"]) | {"Answer": "x", "Evidence": "[]"}
    write_csv(data_dir / "Train.csv", TRAIN_COLUMNS, [row])

    assert load_train(data_dir, load_manifest(data_dir))[0].evidence == ()


@pytest.mark.parametrize("item", ["other.pdf, page 3", "page 3 of plan.pdf", "plan.pdfx, page 3", "plan.pdf.bak",
                                  "plan.pdf_old page 3"])
def test_dev_evidence_must_start_with_a_file_of_the_question(data_dir: Path, tmp_path: Path, item: str) -> None:
    path = write_dev(tmp_path / "dev.csv", [dev_row("d1", evidence=["plan.pdf, page 1", item])])

    with pytest.raises(DataError, match="dev.csv: d1 has evidence that does not start with .*plan.pdf"):
        load_dev(path, load_manifest(data_dir))


def test_dev_evidence_may_cite_any_source_of_the_question_in_any_case(data_dir: Path, tmp_path: Path) -> None:
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS,
              [manifest_row("SRC_b", "plan.pdf", source_set="Train"),
               manifest_row("SRC_c", "Zones.geojson", source_set="Train")])
    path = write_dev(tmp_path / "dev.csv",
                     [dev_row("d1", ["SRC_b", "SRC_c"], evidence=["PLAN.PDF, page 3", "zones.GEOJSON, id=7"])])

    assert load_dev(path, load_manifest(data_dir))[0].evidence == ("PLAN.PDF, page 3", "zones.GEOJSON, id=7")


@pytest.mark.parametrize("item", ["plan.pdf", "plan.pdf, page 3", "plan.pdf page 3", "plan.pdf\tpage 3"],
                         ids=["end", "comma", "space", "tab"])
def test_the_file_name_in_evidence_ends_at_a_boundary(data_dir: Path, tmp_path: Path, item: str) -> None:
    # Guard: the boundary check must still accept the end, a comma or white space after the name (15.11.2026).
    path = write_dev(tmp_path / "dev.csv", [dev_row("d1", evidence=[item])])

    assert load_dev(path, load_manifest(data_dir))[0].evidence == (item,)


def test_an_empty_original_file_matches_no_evidence(data_dir: Path, tmp_path: Path) -> None:
    # "x".startswith("") is True, so an empty name would let any evidence through (15.11.2026).
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS, [manifest_row("SRC_b", "", source_set="Train")])
    path = write_dev(tmp_path / "dev.csv", [dev_row("d1")])

    with pytest.raises(DataError, match="dev.csv: d1 has evidence that does not start with"):
        load_dev(path, load_manifest(data_dir))


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_the_real_challenge_files_load() -> None:
    data = Path(os.environ[ENV_VAR])
    manifest = load_manifest(data)

    assert len(manifest) == 188
    assert len(load_test(data, manifest)) == 600
    assert len(load_train(data, manifest)) == 9
