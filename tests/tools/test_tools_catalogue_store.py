"""Tests for caching workbook catalogues in IndexStore, fingerprint invalidation and SourceCatalogue
provider behaviour (#683, 19.11.2026). Invented workbooks only."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from cataloguefixtures import READERS, data_folder, make_ods, make_xlsx, settings
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.tools import catalogue as catalogue_module
from genai_skopje.tools.catalogue import (WorkbookCatalogue, decode_workbook_catalogue, encode_workbook_catalogue,
                                          make_catalogue)
from genai_skopje.tools.contract import ColumnLabel, NoteEntry, RowLabel, SheetBlock, SheetCatalogue, SourceCatalogue
from genai_skopje.tools.registry import ToolContext, load_toolset

RETRIEVAL = load_retrieval_settings()


def test_encode_and_decode_workbook_catalogue_round_trip_and_rejects_corruption() -> None:
    wb = WorkbookCatalogue(
        sheets=(
            SheetCatalogue(
                "Results",
                "Annual report",
                5,
                (
                    SheetBlock(
                        (1, 2),
                        "City",
                        (ColumnLabel("A", ("City",)), ColumnLabel("B", ("2024", "Total"), "GWh")),
                        (RowLabel(3, "Skopje"), RowLabel(5, "Total")),
                        "GWh",
                        rows_cut=1,
                    ),
                ),
                complete=True,
                markers=("[z]", ".."),
            ),
            SheetCatalogue("Notes", "", 2, (), complete=True, markers=()),
            SheetCatalogue("Huge", "", 999, (), complete=False, markers=()),
        ),
        notes_sheet="Notes",
        notes=(NoteEntry(1, "Estimated values"),),
        cut=2,
    )
    blob = encode_workbook_catalogue(wb)
    assert isinstance(blob, bytes)
    assert decode_workbook_catalogue(blob) == wb

    with pytest.raises(ValueError):
        decode_workbook_catalogue(b"not-zlib-bytes")


def test_index_store_caches_workbook_catalogue_and_reuses_without_reparsing(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    xlsx_bytes = make_xlsx(
        {
            "Energy": {
                1: [None, "Consumption (GWh)", None],
                2: ["Sector", "2023", "2024"],
                3: ["Heating", 10, "[z]"],
            },
            "Notes": {1: ["Notes"], 2: [1, "Not applicable"]},
        },
        merges={"Energy": ["B1:C1"]},
    )
    ods_bytes = make_ods({"Bus": {1: ["Area", "2025"], 2: ["Centar", 40]}})
    data, sources = data_folder(
        tmp_path,
        {
            "SRC_x": ("energy.xlsx", xlsx_bytes),
            "SRC_o": ("bus.ods", ods_bytes),
            "SRC_t": ("guide.txt", b"Plain text guide."),
            "SRC_bad": ("broken.xlsx", b"PK\x03\x04corrupted"),
        },
    )
    cache = tmp_path / "cache"
    cfg = settings()

    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as store:
        cat_x = store.catalogue(sources["SRC_x"], "S1")
        cat_o = store.catalogue(sources["SRC_o"], "S2")
        cat_t = store.catalogue(sources["SRC_t"], "S3")
        cat_bad = store.catalogue(sources["SRC_bad"], "S4")
        assert store.builds == 3  # SRC_bad fails before build
        assert cat_x.alias == "S1" and cat_x.kind == "workbook"
        assert cat_x.sheets[0].markers == ("[z]",)
        assert cat_x.sheets[0].blocks[0].header_rows == (1, 2)
        assert cat_x.notes_sheet == "Notes" and cat_x.notes == (NoteEntry(1, "Not applicable"),)
        assert cat_o.kind == "workbook" and cat_o.sheets[0].blocks[0].rows == (RowLabel(2, "Centar"),)
        assert cat_t == SourceCatalogue("S3", "SRC_t", "guide.txt", "text")
        assert cat_bad == SourceCatalogue("S4", "SRC_bad", "broken.xlsx", "unreadable", problem="damaged")

    # Fresh IndexStore reuses the cached SQLite index without re-mapping the workbook.
    def fail_map(*args: object, **kwargs: object) -> object:
        raise AssertionError("rebuilt workbook catalogue on warm cache")

    monkeypatch.setattr(catalogue_module, "map_workbook_catalogue", fail_map)
    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as warm:
        warm_x = warm.catalogue(sources["SRC_x"], "S1")
        assert warm.builds == 0 and warm_x == cat_x


def test_index_store_catalogue_rebuilds_on_catalogue_settings_and_handles_corrupt_or_missing_cache(
        tmp_path: Path) -> None:
    xlsx_bytes = make_xlsx({
        "Data": {1: ["Item", "2024"], 2: ["Alpha", 10], 3: ["Beta", 20]},
        "Notes": {1: ["Notes"], 2: [1, "First note exceeding ten chars"]},
    })
    data, sources = data_folder(tmp_path, {"SRC_1": ("book.xlsx", xlsx_bytes)})
    cache = tmp_path / "cache"

    with IndexStore(data, READERS, RETRIEVAL, cache, settings(catalogue_note_chars=20)) as store:
        c1 = store.catalogue(sources["SRC_1"], "S1")
        assert store.builds == 1

    # Changing a budget/plan-only setting does NOT rebuild the index.
    with IndexStore(data, READERS, RETRIEVAL, cache,
                    settings(catalogue_note_chars=20, catalogue_max_tokens=100, plan_max_steps=4)) as store:
        c2 = store.catalogue(sources["SRC_1"], "S1")
        assert store.builds == 0 and c2 == c1

    # Changing a catalogue-shaping setting DOES rebuild the index.
    with IndexStore(data, READERS, RETRIEVAL, cache, settings(catalogue_note_chars=10)) as store:
        c3 = store.catalogue(sources["SRC_1"], "S1")
        assert store.builds == 1
        assert c3.notes == (NoteEntry(1, "First not…"),)

    # Corrupting the catalogue table inside the cached SQLite forces a clean rebuild.
    db_path = next(cache.rglob("*.sqlite"))
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE catalogue SET data = ?", (b"corrupt",))
    conn.close()
    with IndexStore(data, READERS, RETRIEVAL, cache, settings(catalogue_note_chars=10)) as store:
        c4 = store.catalogue(sources["SRC_1"], "S1")
        assert store.builds == 1 and c4 == c3

    # Without a cache directory, temporary index works and cleans up on close.
    with IndexStore(data, READERS, RETRIEVAL, None, settings(sheet_max_cells=2)) as store:
        c_small = store.catalogue(sources["SRC_1"], "S1")
        assert c_small.sheets[0].complete is False


def test_make_catalogue_factory_uses_tool_context_and_populates_cache(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.retrieval import store as store_module

    xlsx_bytes = make_xlsx({
        "Results": {1: ["Sector", "2024"], 2: ["Housing", 100]},
        "Notes": {1: ["Notes"], 2: [1, "Measured figure"]},
    })
    data, sources = data_folder(tmp_path, {"SRC_p": ("report.xlsx", xlsx_bytes)})
    cache = tmp_path / "cache"
    cfg = settings()

    # Without an open index store, make_catalogue returns None and Toolset leaves catalogue unset.
    no_index = ToolContext(data, READERS, cfg, cache, sources, None)
    assert make_catalogue(no_index) is None
    assert load_toolset(no_index).catalogue is None

    def fail_new_store(*args: object, **kwargs: object) -> object:
        raise AssertionError("make_catalogue must not open its own IndexStore")

    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as store:
        mismatched = ToolContext(data, READERS, settings(catalogue_note_chars=cfg.catalogue_note_chars + 1),
                                 cache, sources, store)
        with pytest.raises(ValueError, match="tool_settings|tool settings"):
            make_catalogue(mismatched)

        monkeypatch.setattr(store_module, "IndexStore", fail_new_store)
        ctx = ToolContext(data, READERS, cfg, cache, sources, store)
        provider = make_catalogue(ctx)
        assert provider is not None
        provided = provider(sources["SRC_p"], "S1")
        assert store.builds == 1
        assert provided.alias == "S1" and provided.kind == "workbook"
        assert provided.notes_sheet == "Notes" and provided.notes == (NoteEntry(1, "Measured figure"),)
        assert provider(sources["SRC_p"], "S1") == provided
        assert store.builds == 1
        re_aliased = provider(sources["SRC_p"], "S2")
        assert re_aliased.alias == "S2" and re_aliased.sheets == provided.sheets
    monkeypatch.undo()
    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as warm:
        assert warm.catalogue(sources["SRC_p"], "S1") == provided
        assert warm.builds == 0


def test_catalogue_errors_are_isolated_from_index_while_read_error_propagates(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.readers import ReadError
    from genai_skopje.retrieval.store import CATALOGUE_ERROR, Index, SourceProblem

    xlsx_meta = make_xlsx({"Energy": {1: ["Sector", "2024"], 2: ["Heating", 10]}})
    xlsx_piece = make_xlsx({"Energy": {1: ["Sector", "2024"], 2: ["Cooling", 10]}})
    xlsx_enc = make_xlsx({"Energy": {1: ["Sector", "2024"], 2: ["Transit", 10]}})
    xlsx_read = make_xlsx({"Energy": {1: ["Sector", "2024"], 2: ["Water", 10]}})
    data, sources = data_folder(tmp_path, {
        "SRC_meta": ("meta.xlsx", xlsx_meta),
        "SRC_piece": ("piece.xlsx", xlsx_piece),
        "SRC_enc": ("enc.xlsx", xlsx_enc),
        "SRC_read": ("read.xlsx", xlsx_read),
    })
    cfg = settings()
    cache = tmp_path / "cache"

    # 1. Fault inside workbook_meta
    def boom_meta(*args: object, **kwargs: object) -> object:
        raise RuntimeError("meta bug")

    monkeypatch.setattr(catalogue_module, "workbook_meta", boom_meta)
    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as store:
        idx = store.get(sources["SRC_meta"])
        assert isinstance(idx, Index) and idx.pieces == 2
        assert idx.catalogue() is None and idx.catalogue_problem == CATALOGUE_ERROR
        assert idx.bm25("Heating", 5) == [2]
        assert store.catalogue(sources["SRC_meta"], "S1") == SourceCatalogue(
            "S1", "SRC_meta", "meta.xlsx", "unreadable", problem=CATALOGUE_ERROR)
    monkeypatch.undo()

    # Warm reopen still remembers catalogue_problem without crashing or rebuilding.
    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as warm:
        assert warm.builds == 0
        assert warm.catalogue(sources["SRC_meta"], "S1").problem == CATALOGUE_ERROR

    # 2. Fault inside WorkbookCollector.add_piece
    def boom_piece(*args: object, **kwargs: object) -> None:
        raise RuntimeError("piece bug")

    monkeypatch.setattr(catalogue_module.WorkbookCollector, "add_piece", boom_piece)
    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as store:
        idx_p = store.get(sources["SRC_piece"])
        assert isinstance(idx_p, Index) and idx_p.bm25("Cooling", 5) == [2]
        assert store.catalogue(sources["SRC_piece"], "S1").problem == CATALOGUE_ERROR
    monkeypatch.undo()

    # 3. Fault inside encode_workbook_catalogue
    def boom_encode(*args: object, **kwargs: object) -> bytes:
        raise ValueError("encode bug")

    monkeypatch.setattr(catalogue_module, "encode_workbook_catalogue", boom_encode)
    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as store:
        idx_e = store.get(sources["SRC_enc"])
        assert isinstance(idx_e, Index) and idx_e.bm25("Transit", 5) == [2]
        assert store.catalogue(sources["SRC_enc"], "S1").problem == CATALOGUE_ERROR
    monkeypatch.undo()

    # 4. ReadError inside workbook_meta becomes SourceProblem, NOT catalogue_problem.
    def read_fail(*args: object, **kwargs: object) -> object:
        raise ReadError("damaged", "broken workbook xml")

    monkeypatch.setattr(catalogue_module, "workbook_meta", read_fail)
    with IndexStore(data, READERS, RETRIEVAL, cache, cfg) as store:
        assert store.get(sources["SRC_read"]) == SourceProblem("SRC_read", "damaged")
