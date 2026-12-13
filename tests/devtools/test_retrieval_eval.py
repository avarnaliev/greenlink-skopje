"""The measurement of retrieval on Train and the dev set: where the gold evidence ranks among the hits (package V1
plan, 15.11.2026)."""

import io
import json
import runpy
import sys
from pathlib import Path

import pytest

import retrieval_eval
from conftest import TRAIN_COLUMNS, question_row, write_csv
from devfixtures import hashed_data
from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import Source
from genai_skopje.locators import (Cell, Column, Entity, Feature, Key, Line, Lines, Member, Note, Page, PageLine,
                                   PageLines, Pointer, Row, Section, SheetRow, TableHeader, TableRow)
from genai_skopje.readers import Chunk, Piece
from genai_skopje.retrieval.rank import Hit, ScoreParts
from retrieval_eval import Gold, first_rank, mrr, parse_evidence, recall_at

TREES = (b"reference,species,remark\nLMP451,Oak,plain\nLMP452,Ash,plain\nLMP453,Sodium vapour,plain\n"
         b"LMP454,Elm,made confirmed tree near the school\n")


def src(source_id: str, original: str) -> Source:
    return Source(source_id, f"sources/{source_id}__{original}", "Train", original, "City", "CC BY 4.0", 1, "ab" * 32)


SOURCES = (src("SRC_a", "a.csv"), src("SRC_b", "b.gpkg"), src("SRC_c", "a.csv"), src("SRC_w", "book.xlsx"))


@pytest.mark.parametrize("item, expected", [
    ("a.csv, reference=LMP453, start_date and end_date", [Gold(Key("reference", "LMP453"), ("SRC_a", "SRC_c"))]),
    ("a.csv, reference column; b.gpkg, x", [Gold(Column("reference"), ("SRC_a", "SRC_c")), Gold(None, ("SRC_b",))]),
    ("book.xlsx, sheet Data, cell C3", [Gold(retrieval_eval.parse_locator("sheet Data, cell C3"), ("SRC_w",))]),
    ("A.CSV, row 3", [Gold(Row(3), ("SRC_a", "SRC_c"))]),
    ("a.csv, lines 2-4, the second part", [Gold(Lines(2, 4), ("SRC_a", "SRC_c"))]),
    ("a.csv, row 3; row 5", [Gold(Row(3), ("SRC_a", "SRC_c")), Gold(Row(5), ("SRC_a", "SRC_c"))]),
    ("other.csv, row 3", [Gold(None, ())]),
    ("a.csvx, row 3", [Gold(None, ())]),
    ("a.csv; ; b.gpkg, row 1", [Gold(None, ("SRC_a", "SRC_c")), Gold(Row(1), ("SRC_b",))]),
])
def test_evidence_is_parsed_leniently(item: str, expected: list[Gold]) -> None:
    assert parse_evidence(item, SOURCES) == expected


WORKBOOKS = (src("SRC_w", "book.xlsx"), src("SRC_n", "notes.ods"))


@pytest.mark.parametrize("item, expected", [
    ("book.xlsx, Data row 3 and cells B30:C30",
     [SheetRow("Data", 3), Cell("Data", "B30"), Cell("Data", "C30")]),
    ("book.xlsx, Data row 3 and cells B30:C31",
     [SheetRow("Data", 3), Cell("Data", "B30"), Cell("Data", "C30"), Cell("Data", "B31"), Cell("Data", "C31")]),
    ("book.xlsx, Data row 3 and cells C30:B30", [SheetRow("Data", 3), Cell("Data", "B30"), Cell("Data", "C30")]),
    ("book.xlsx, Data row 3 and cell B30", [SheetRow("Data", 3), Cell("Data", "B30")]),
    ("book.xlsx, Data row 3 and cells A1:Z100", [SheetRow("Data", 3), None]),
    ("book.xlsx, Data row 3 and cells B30:", [SheetRow("Data", 3), None]),
    ("book.xlsx, Data row 3 and cells B30:C30; Notes, note 7",
     [SheetRow("Data", 3), Cell("Data", "B30"), Cell("Data", "C30"), Note("Notes", 7)]),
], ids=["row-and-range", "2d-range", "reversed", "one-cell", "over-bound", "open-range", "note-after-file"])
def test_workbook_evidence_is_parsed_into_rows_cells_and_notes(item: str, expected: list) -> None:
    golds = parse_evidence(item, WORKBOOKS)

    assert [gold.locator for gold in golds] == expected
    assert all(gold.source_ids == ("SRC_w",) for gold in golds)


def test_cells_without_a_sheet_before_them_are_unparsed() -> None:
    assert parse_evidence("book.xlsx, cells B30:C30", WORKBOOKS) == [Gold(None, ("SRC_w",))]


def test_a_source_without_a_file_name_is_never_cited() -> None:
    assert parse_evidence("row 3", (src("SRC_e", ""),)) == [Gold(None, ())]


def test_the_kind_of_a_gold_names_its_locator() -> None:
    assert [Gold(Row(1), ()).kind, Gold(None, ()).kind] == ["Row", "unparsed"]


def hit(source_id: str, piece: Piece, locator=None) -> Hit:
    parts = ScoreParts(None, None, None, False, 0, False, 0.0)
    return Hit(Chunk(source_id, "a.csv", piece), locator or piece.locator, 0.0, parts, ())


@pytest.mark.parametrize("gold, hits, rank", [
    (Gold(Key("reference", "LMP453"), ("SRC_a",)),
     [hit("SRC_a", Piece(Row(1), "x", (("reference", "LMP1"),))),
      hit("SRC_a", Piece(Row(3), "x", (("reference", "lmp453"),)))], 2),
    (Gold(Key("reference", "LMP453"), ("SRC_a",)), [hit("SRC_a", Piece(Row(3), "x"), Key("reference", "LMP453"))], 1),
    (Gold(Key("reference", "LMP453"), ("SRC_a",)), [hit("SRC_c", Piece(Row(3), "x", (("reference", "LMP453"),)))],
     None),
    (Gold(Key("id", "7"), ("SRC_a",)), [hit("SRC_a", Piece(Feature(1), "x", (("id", 7),)))], 1),
    (Gold(Lines(3, 5), ("SRC_a",)), [hit("SRC_a", Piece(Lines(1, 2), "x")), hit("SRC_a", Piece(Line(5), "x"))], 2),
    (Gold(Line(4), ("SRC_a",)), [hit("SRC_a", Piece(Section("T", 2, 6), "x"))], 1),
    (Gold(Section("T", 2, 3), ("SRC_a",)), [hit("SRC_a", Piece(Lines(4, 9), "x"))], None),
    (Gold(Lines(1, 3), ("SRC_a",)), [hit("SRC_a", Piece(Row(2), "x"))], None),
    (Gold(Row(3), ("SRC_a",)), [hit("SRC_a", Piece(Row(2), "x")), hit("SRC_a", Piece(Row(3), "x"))], 2),
    (Gold(Row(3), ("SRC_a",)), [hit("SRC_a", Piece(Lines(3, 3), "x"))], None),
    (Gold(Feature(2), ("SRC_a",)), [hit("SRC_a", Piece(Feature(2), "x"))], 1),
    (Gold(Pointer(("a", "b")), ("SRC_a",)), [hit("SRC_a", Piece(Pointer(("a",)), "x"))], 1),
    (Gold(Pointer(("a",)), ("SRC_a",)), [hit("SRC_a", Piece(Pointer(("a", "b", "c")), "x"))], 1),
    (Gold(Pointer(("a", "b")), ("SRC_a",)), [hit("SRC_a", Piece(Pointer(("x",)), "x")),
                                             hit("SRC_a", Piece(Row(1), "x"))], None),
    (Gold(Pointer(("a", "b")), ("SRC_a",)), [hit("SRC_a", Piece(Pointer(()), "x"))], None),
    (Gold(Pointer(()), ("SRC_a",)), [hit("SRC_a", Piece(Pointer(("a",)), "x"))], None),
    (Gold(Pointer(()), ("SRC_a",)), [hit("SRC_a", Piece(Pointer(("a",)), "x")), hit("SRC_a", Piece(Pointer(()), "x"))],
     2),
    (Gold(TableHeader("stops"), ("SRC_a",)), [hit("SRC_a", Piece(TableHeader("stops"), "id; name"))], 1),
    (Gold(TableRow("stops", 3), ("SRC_a",)), [hit("SRC_a", Piece(TableRow("stops", 3), "id: 3"))], 1),
    (Gold(Entity(42), ("SRC_a",)), [hit("SRC_a", Piece(Entity(42), "wall"))], 1),
    (Gold(Member("stops.txt", Row(4)), ("SRC_a",)),
     [hit("SRC_a", Piece(Member("stops.txt", Row(4)), "stop: Center"))], 1),
], ids=["key-field", "key-locator", "other-source", "key-number", "lines-overlap", "line-in-section",
        "no-overlap", "lines-not-row", "row", "row-not-lines", "feature", "pointer-parent", "pointer-child",
        "pointer-other", "root-hit", "root-gold", "root-both", "table-header", "table-row", "entity", "member"])
def test_a_gold_is_found_by_its_kind_rule(gold: Gold, hits: list[Hit], rank: int | None) -> None:
    assert first_rank(hits, gold) == rank


# A PDF gold (#670, 19.11.2026): a page matches any hit on that page; lines of a page match a hit on the same page
# whose lines overlap them, or the whole page.
@pytest.mark.parametrize("gold, hits, rank", [
    (Gold(Page(2), ("SRC_a",)), [hit("SRC_a", Piece(PageLine(1, 3), "x")),
                                 hit("SRC_a", Piece(PageLines(2, 4, 6), "x"))], 2),
    (Gold(Page(2), ("SRC_a",)), [hit("SRC_a", Piece(Page(2), "x"))], 1),
    (Gold(Page(2), ("SRC_a",)), [hit("SRC_a", Piece(PageLine(2, 9), "x"))], 1),
    (Gold(PageLines(2, 3, 5), ("SRC_a",)), [hit("SRC_a", Piece(PageLines(2, 6, 9), "x")),
                                           hit("SRC_a", Piece(PageLine(2, 5), "x"))], 2),
    (Gold(PageLine(2, 6), ("SRC_a",)), [hit("SRC_a", Piece(PageLines(2, 6, 9), "x"))], 1),
    (Gold(PageLines(2, 3, 5), ("SRC_a",)), [hit("SRC_a", Piece(PageLines(2, 1, 3), "x"))], 1),
    (Gold(PageLines(2, 3, 5), ("SRC_a",)), [hit("SRC_a", Piece(Page(2), "x"))], 1),
    (Gold(PageLines(2, 3, 5), ("SRC_a",)), [hit("SRC_a", Piece(PageLines(2, 1, 2), "x")),
                                           hit("SRC_a", Piece(PageLines(2, 6, 7), "x"))], None),
    (Gold(PageLines(2, 3, 5), ("SRC_a",)), [hit("SRC_a", Piece(PageLines(3, 3, 5), "x")),
                                           hit("SRC_a", Piece(Page(1), "x"))], None),
    (Gold(Page(2), ("SRC_a",)), [hit("SRC_c", Piece(Page(2), "x"))], None),
    (Gold(PageLines(2, 3, 5), ("SRC_a",)), [hit("SRC_a", Piece(Lines(3, 5), "x"))], None),
    (Gold(Page(2), ("SRC_a",)), [hit("SRC_a", Piece(Line(2), "x")), hit("SRC_a", Piece(Row(2), "x"))], None),
    (Gold(Lines(3, 5), ("SRC_a",)), [hit("SRC_a", Piece(PageLines(1, 3, 5), "x"))], None),
    (Gold(Member("doc.pdf", Page(2)), ("SRC_a",)), [hit("SRC_a", Piece(Member("doc.pdf", Page(2)), "x"))], 1),
], ids=["page-any-line", "page-page", "page-line", "lines-overlap-last", "line-first", "lines-overlap-first",
        "lines-in-page", "lines-just-outside", "other-page", "other-source", "lines-not-pages", "page-not-line-or-row",
        "lines-gold-not-page-hit", "member-page"])
def test_a_pdf_gold_is_found_on_its_page(gold: Gold, hits: list[Hit], rank: int | None) -> None:
    assert first_rank(hits, gold) == rank


def test_pdf_evidence_is_parsed_into_pages() -> None:
    sources = (src("SRC_d", "doc.pdf"),)

    assert parse_evidence("doc.pdf, page 2, lines 3-5; page 4", sources) == [Gold(PageLines(2, 3, 5), ("SRC_d",)),
                                                                          Gold(Page(4), ("SRC_d",))]
    assert parse_evidence("doc.pdf, page 2, line 7", sources) == [Gold(PageLine(2, 7), ("SRC_d",))]


ROW_9 = "A9: Total\nY9: 23,? (stored 23.5)\nAC9: 4,763 (stored 4762.815394)"


@pytest.mark.parametrize("gold, hits, rank", [
    (Gold(Cell("Data", "AC9"), ("SRC_w",)),
     [hit("SRC_w", Piece(SheetRow("Data", 8), "AC8: 1")), hit("SRC_w", Piece(SheetRow("Data", 9), ROW_9))], 2),
    (Gold(Cell("Data", "A9"), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Data", 9), ROW_9))], 1),
    (Gold(Cell("Data", "AC9"), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Data", 9), "AC9: 4,763", continued=True))],
     1),
    (Gold(Cell("Data", "Y9"), ("SRC_w", "SRC_v")), [hit("SRC_v", Piece(SheetRow("Data", 9), ROW_9))], 1),
    (Gold(SheetRow("Data", 9), ("SRC_w",)),
     [hit("SRC_w", Piece(SheetRow("Data", 19), ROW_9)), hit("SRC_w", Piece(SheetRow("Data", 9), ROW_9))], 2),
    (Gold(Note("Notes", 7), ("SRC_w",)),
     [hit("SRC_w", Piece(SheetRow("Notes", 6), "A6: 70\nB6: other")),
      hit("SRC_w", Piece(SheetRow("Notes", 7), "A7: 7\nB7: Libraries in the centre"))], 2),
], ids=["cell", "cell-a", "continuation", "same-file-source", "sheet-row", "note"])
def test_a_workbook_gold_is_found_in_the_row_hits_of_its_sheet(gold: Gold, hits: list[Hit], rank: int | None) -> None:
    assert first_rank(hits, gold) == rank


@pytest.mark.parametrize("gold, hits", [
    (Gold(Cell("Data", "AC9"), ("SRC_w",)), [hit("SRC_x", Piece(SheetRow("Data", 9), ROW_9))]),
    (Gold(Cell("Data", "AB9"), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Data", 9), ROW_9))]),
    (Gold(Cell("Data", "A9"), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Data", 9), "BA9: 1\nZA9: 2"))]),
    (Gold(Cell("Data", "AC9"), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Other", 9), ROW_9))]),
    (Gold(Cell("Data", "AC9"), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Data", 19), "AC19: 1"))]),
    (Gold(SheetRow("Data", 9), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Other", 9), ROW_9))]),
    (Gold(Note("Notes", 7), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Notes", 6), "A6: 70\nB6: other"))]),
    (Gold(Note("Notes", 7), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Data", 7), "A7: 7\nB7: other"))]),
    (Gold(Note("Notes", 7), ("SRC_w",)), [hit("SRC_w", Piece(SheetRow("Notes", 7), "B7: 7"))]),
], ids=["other-source", "no-such-column", "column-a-not-ba", "other-sheet", "other-row", "row-other-sheet",
        "note-70", "note-other-sheet", "note-not-in-a"])
def test_a_workbook_gold_is_not_found_elsewhere(gold: Gold, hits: list[Hit]) -> None:
    assert first_rank(hits, gold) is None


@pytest.mark.parametrize("k, recall", [(3, 0.5), (2, 0.25)])
def test_recall_counts_a_rank_up_to_k(k: int, recall: float) -> None:
    assert recall_at([1, 3, None, 4], k) == recall


def test_mrr_is_the_mean_reciprocal_rank_with_0_for_a_miss() -> None:
    assert mrr([1, 4, None, 2]) == pytest.approx((1 + 0.25 + 0 + 0.5) / 4)
    assert mrr([]) == 0.0 and recall_at([], 1) == 0.0


# The command line on a small challenge folder.

def evidence_row(qid: str, text: str, source_ids: list[str], evidence: list[str], case: str = "case-t") -> dict:
    return question_row(qid, source_ids, case=case) | {"Question": text, "Answer": "An answer.",
                                                        "Evidence": json.dumps(evidence)}


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    data = hashed_data(tmp_path, {"SRC_t": ("trees.csv", TREES, "Train"),
                                  "SRC_p": ("plan.tif", b"II*\x00" + bytes(8), "Train"),
                                  "SRC_x": ("secret.csv", b"a,b\n1,2\n", "Test")})
    write_csv(data / "Train.csv", TRAIN_COLUMNS, [
        evidence_row("t1", "When was LMP453 started?", ["SRC_t"], ["trees.csv, reference=LMP453, start_date"]),
        evidence_row("t2", "What does the plan say?", ["SRC_p", "SRC_t"], ["plan.tif, lines 1-2"]),
        evidence_row("t3", "Which columns?", ["SRC_t"], ["trees.csv, reference column; trees.csv, sheet A, cell B2",
                                                    "trees.csv, somewhere odd"]),
        evidence_row("t4", "No evidence", ["SRC_t"], [])])
    dev = tmp_path / "dev"
    dev.mkdir()
    write_csv(dev / "dev.csv", TRAIN_COLUMNS, [
        evidence_row("d1", "Which tree was made near the school?", ["SRC_t"], ["trees.csv, row 4"], case="case-d")])
    write_csv(dev / "holdout.csv", TRAIN_COLUMNS, [
        evidence_row("h1", "Which tree is Sodium vapour?", ["SRC_t"], ["trees.csv, row 3"], case="case-h")])
    return data, dev


def run(folders: tuple[Path, Path], *args: str, environ: dict | None = None) -> tuple[int, str]:
    data, dev = folders
    out = io.StringIO()
    code = retrieval_eval.main(list(args), {ENV_VAR: str(data)} | (environ or {}), data / "absent.toml", out, dev)
    return code, out.getvalue()


def test_the_measurement_reports_recall_and_mrr_by_kind_and_case(folders: tuple[Path, Path]) -> None:
    code, output = run(folders)

    assert code == 0, output
    assert "Retrieval on train + dev: 5 questions" in output
    rows = {line.split()[0]: line.split()[1:] for line in output.splitlines() if line[:1].isalpha()}
    # n, r@1, r@3, r@5, r@10, r@20, MRR
    assert rows["Key"] == ["1", "1.00", "1.00", "1.00", "1.00", "1.00", "1.000"]
    assert rows["Row"][:2] == ["1", "1.00"]
    # The workbook cell of t3 is ranked since package V2 (16.11.2026): trees.csv has no sheet, so it is a miss.
    assert rows["Cell"] == ["1", "0.00", "0.00", "0.00", "0.00", "0.00", "0.000"]
    assert rows["all"][0] == "3"
    assert rows["case-t"][0] == "2" and rows["case-d"][0] == "1"
    assert "Evidence: 6 items: ranked 3, column 1, unparsed 1, source not indexed 1" in output
    assert "Column evidence in the source map: 1 of 1" in output
    assert "All ranked evidence of a question in the top 20: 2 of 3 questions" in output
    assert "Sources: 1 indexed (full 1, large 0); problems: damaged 1" in output
    assert "Seconds: build" in output and "per question p50" in output
    assert "holdout" not in output.lower() and "secret" not in output


def test_show_prints_a_line_per_question(folders: tuple[Path, Path]) -> None:
    code, output = run(folders, "--show")

    assert code == 0
    lines = [line for line in output.splitlines() if line.startswith(("t1 ", "d1 "))]
    assert lines[0].split()[:2] == ["t1", "case-t"] and "Key:1" in lines[0]
    assert "Row:1" in lines[1]


def test_the_report_counts_workbook_evidence_whose_sheet_is_among_the_hits(folders: tuple[Path, Path]) -> None:
    code, output = run(folders, "--show")

    assert code == 0
    assert "Workbook evidence whose sheet is among the hits: 0 of 1" in output
    lines = {line.split()[0]: line for line in output.splitlines() if line.startswith(("t1 ", "t3 "))}
    assert " sheets 0/1 " in lines["t3"] and " sheets - " in lines["t1"]


def test_measure_marks_the_sheet_of_each_workbook_gold() -> None:
    from genai_skopje.dataset import Question, TrainExample
    from genai_skopje.retrieval.query import Query
    from genai_skopje.retrieval.rank import RetrievalResult

    question = Question("q", "case", "domain", "What is the total?", "", ("SRC_w",))
    example = TrainExample(question, "A.", ("book.xlsx, sheet Data, cell C3", "book.xlsx, Other row 3",
                                            "book.xlsx, Notes, note 2", "book.xlsx, row 3"))
    hits = (hit("SRC_w", Piece(SheetRow("Data", 4), "A4: Total")), hit("SRC_w", Piece(Cell("Notes", "A2"), "A2: 2")))
    result = RetrievalResult("q", Query("q", (), (), ()), hits, (), (), (), 0.0)

    measured = retrieval_eval.measure(example, {"SRC_w": src("SRC_w", "book.xlsx")}, result)

    assert [m.sheet_hit for m in measured] == [True, False, True, None]
    assert retrieval_eval.sheet_hits(measured) == (2, 3)


def test_holdout_reads_only_the_holdout_file(folders: tuple[Path, Path]) -> None:
    data, dev = folders
    (dev / "dev.csv").write_text("not a dev file", encoding="utf-8")
    (data / "Train.csv").unlink()

    code, output = run(folders, "--holdout")

    assert code == 0, output
    assert "Retrieval on holdout: 1 questions" in output
    assert "for the go/no-go decision only, not for tuning" in output


def test_the_default_run_does_not_read_the_holdout_file(folders: tuple[Path, Path]) -> None:
    (folders[1] / "holdout.csv").write_text("not a holdout file", encoding="utf-8")

    assert run(folders)[0] == 0


@pytest.mark.parametrize("broken", ["data", "dev"])
def test_a_missing_folder_or_file_exits_with_2(folders: tuple[Path, Path], broken: str) -> None:
    if broken == "dev":
        (folders[1] / "dev.csv").unlink()
        code, output = run(folders)
    else:
        out = io.StringIO()
        code = retrieval_eval.main([], {}, folders[0] / "absent.toml", out, folders[1])
        output = out.getvalue()

    assert code == 2 and output.startswith("Error: ")


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["retrieval_eval.py"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(retrieval_eval.__file__)), run_name="__main__")

    assert exit_info.value.code == 2


# --test-index: the indexes of the Test sources, aggregates only (step 10 of the package V1 plan, 15.11.2026).

MARKER = "ZZ-SECRET-7f3a"


@pytest.fixture
def test_data(tmp_path: Path) -> Path:
    data = hashed_data(tmp_path, {
        "SRC_c": (f"{MARKER}.csv", f"stop_id,name\n1,{MARKER}\n2,Aerodrom\n".encode(), "Test"),
        "SRC_t": ("notes.txt", f"{MARKER} first paragraph.\n\nSecond one.\n".encode(), "Test"),
        "SRC_j": ("broken.json", b'{"a": ', "Test"),
        "SRC_p": ("plan.tif", b"II*\x00" + MARKER.encode(), "Test"),
        "SRC_r": ("train.csv", b"a,b\n1,2\n", "Train")})
    assert not (data / "Test.csv").exists() and not (data / "Train.csv").exists()
    return data


def check(data: Path, environ: dict | None = None) -> tuple[int, str]:
    out = io.StringIO()
    code = retrieval_eval.main(["--test-index"], {ENV_VAR: str(data)} | (environ or {}), data / "absent.toml", out,
                               data / "no-dev")
    return code, out.getvalue()


def no_secrets(output: str) -> None:
    for secret in (MARKER, "SRC_", "notes.txt", "broken.json", "plan.tif", "Aerodrom", "stop_id", "train.csv"):
        assert secret not in output


def test_the_test_index_check_prints_counts_only(test_data: Path) -> None:
    code, output = check(test_data)

    assert code == 0, output
    assert "Index check of the Test sources: 4 sources" in output
    assert "Indexes: full 2, large 0; problems: damaged 2, encoding 0, too_large 0, unsupported 0, source 0" in output
    assert "Crashes by exception class: none" in output
    assert "Pieces: full 5, large 0" in output
    assert "Index size: total" in output and "Seconds: build total" in output
    assert "Reopen: not measured (no cache folder)" in output
    no_secrets(output)


def test_with_a_cache_the_indexes_are_reopened_without_a_build(test_data: Path, tmp_path: Path) -> None:
    environ = {"GENAI_SKOPJE_CACHE_DIR": str(tmp_path / "cache")}

    code, output = check(test_data, environ)

    assert code == 0, output
    assert "Reopen: 2 indexes" in output and "0 built again" in output
    assert len(list((tmp_path / "cache").rglob("*.sqlite"))) == 2
    no_secrets(output)


def test_a_large_test_source_is_counted_as_large(test_data: Path, tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[retrieval]\nfull_index_max_pieces = 2\n", encoding="utf-8")
    out = io.StringIO()

    assert retrieval_eval.main(["--test-index"], {ENV_VAR: str(test_data)}, config, out, test_data) == 0
    assert "Indexes: full 1, large 1;" in out.getvalue() and "Pieces: full 2, large 3" in out.getvalue()


def test_a_crash_counts_its_class_and_never_prints_its_message(test_data: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.retrieval import read

    real = read.read_source

    def crashing(data_dir, source, settings):
        if source.source_id == "SRC_t":
            raise RuntimeError(f"{MARKER} in a crash message")
        return real(data_dir, source, settings)

    monkeypatch.setattr(read, "read_source", crashing)

    code, output = check(test_data)

    assert code == 1
    assert "Crashes by exception class: RuntimeError 1" in output
    assert "Indexes: full 1, large 0;" in output
    no_secrets(output)


def test_without_a_cache_the_temporary_folder_is_removed(test_data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.retrieval import store

    made: list[str] = []
    mkdtemp = store.tempfile.mkdtemp
    monkeypatch.setattr(store.tempfile, "mkdtemp", lambda **kwargs: made.append(mkdtemp(**kwargs)) or made[-1])

    assert check(test_data)[0] == 0
    assert len(made) == 1 and not Path(made[0]).exists()


def test_show_and_holdout_do_not_go_with_the_test_index_check(test_data: Path) -> None:
    with pytest.raises(SystemExit):
        retrieval_eval.main(["--test-index", "--show"], {ENV_VAR: str(test_data)}, test_data / "absent.toml",
                            io.StringIO(), test_data)
