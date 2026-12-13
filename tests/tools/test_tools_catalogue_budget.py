"""Tests for question-level workbook catalogue token formatting, sizing and budget fitting (#683, 19.11.2026)."""

from dataclasses import replace
from pathlib import Path

from genai_skopje.config import load_reader_settings
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.tools import catalogue as catalogue_module
from genai_skopje.tools.catalogue import (SizedCatalogues, catalogue_tokens, fit_catalogues, fit_source_catalogues,
                                          make_catalogue, make_executors, make_fit, source_catalogue_tokens)
from genai_skopje.tools.config import ToolSettings, load_tool_settings
from genai_skopje.tools.contract import (ColumnLabel, FieldCatalogue, NoteEntry, RowLabel, SheetBlock, SheetCatalogue,
                                         SourceCatalogue, TableCatalogue)
from genai_skopje.tools.registry import Fitted, ToolContext, load_toolset
from genai_skopje.tools.text import catalogue_text


def _settings(**changes: object) -> ToolSettings:
    return replace(load_tool_settings(), **changes)


def _unit_settings(max_tokens: int) -> ToolSettings:
    return _settings(chars_per_token=1.0, token_margin=0.0, catalogue_max_tokens=max_tokens)


def _workbook(alias: str, source_id: str, file: str, sheets: tuple[SheetCatalogue, ...],
              *, notes_sheet: str | None = None, notes: tuple[NoteEntry, ...] = (), cut: int = 0) -> SourceCatalogue:
    return SourceCatalogue(alias, source_id, file, "workbook", sheets=sheets, cut=cut,
                           notes_sheet=notes_sheet, notes=notes)


def _block(rows: list[str], *, header_rows: tuple[int, ...] = (1,), label: str = "Sector",
           unit: str = "GWh") -> SheetBlock:
    cols = (ColumnLabel("A", ("Sector",)), ColumnLabel("B", ("2024",), unit))
    row_labels = tuple(RowLabel(idx, text) for idx, text in enumerate(rows, header_rows[-1] + 1 if header_rows else 1))
    return SheetBlock(header_rows, label, cols, row_labels, unit=unit)


def test_catalogue_tokens_counts_digits_separately_and_rounds_float_edge() -> None:
    cfg = _settings(chars_per_token=4.0, token_margin=0.1)
    assert catalogue_tokens("", cfg) == 0
    # 2 digits -> 2 tokens; 3 non-digits at 1/4 -> 0.75; (2 + 0.75) * 1.1 = 3.025 -> ceil 4.
    assert catalogue_tokens("abc12", cfg) == 4
    # 7 / 0.7 in IEEE 754 is 10.000000000000002; rounding before ceil prevents adding a spurious token.
    edge_cfg = _settings(chars_per_token=0.7, token_margin=0.0)
    assert catalogue_tokens("abcdefg", edge_cfg) == 10
    # 100 digits * 1.15 in IEEE 754 is 114.99999999999999 -> rounds cleanly to 115.
    margin_cfg = _settings(chars_per_token=4.0, token_margin=0.15)
    assert catalogue_tokens("0" * 100, margin_cfg) == 115


def test_format_and_per_source_tokens_cover_workbook_table_text_and_unreadable() -> None:
    wb = SourceCatalogue(
        "S1",
        "SRC_WB",
        "energy.xlsx",
        "workbook",
        sheets=(
            SheetCatalogue(
                "Summary",
                "Energy consumption",
                25,
                (
                    SheetBlock(
                        (2, 3),
                        "Sector",
                        (ColumnLabel("A", ("Sector",)),
                         ColumnLabel("B", ("2024", "Total"), "GWh"),
                         ColumnLabel("C", ("Share",), "%"),
                         ColumnLabel("D", (), "")),
                        (RowLabel(4, "North District"), RowLabel(5, "South District")),
                        unit="GWh",
                        rows_cut=2,
                    ),
                    SheetBlock(
                        (6,),
                        "Next",
                        (ColumnLabel("A", ("Sector",)),
                         ColumnLabel("B", ("2024", "Total"), "GWh"),
                         ColumnLabel("C", ("Share",), "%"),
                         ColumnLabel("D", (), "")),
                        (RowLabel(7, "East District"),),
                        unit="GWh",
                    ),
                    SheetBlock((), "", (), (), unit="", rows_cut=1),
                    SheetBlock((8,), "Only", (ColumnLabel("A", ("Only",)),), ()),
                ),
                complete=True,
                markers=("[z]", ".."),
            ),
            SheetCatalogue("Huge", "", 50000, (), complete=False),
            SheetCatalogue("Notes", "", 4, ()),
        ),
        cut=1,
        notes_sheet="Notes",
        notes=(NoteEntry(1, "Estimate from municipal survey"), NoteEntry(4, "Revised figure")),
    )
    tbl = SourceCatalogue(
        "S2",
        "SRC_TBL",
        "parcels.gpkg",
        "table",
        tables=(
            TableCatalogue(
                "parcels",
                12,
                (FieldCatalogue("ref", "text", 12, 12, True, ("P1", "P2")),
                 FieldCatalogue("area", "number", 12, 10, False, ("100",), unit="m2")),
                geometry="Polygon",
                crs="EPSG:27700",
            ),
            TableCatalogue(None, 3, (FieldCatalogue("note", "text", 3, 2, False, ()),), geometry=None, crs=None),
        ),
    )
    txt = SourceCatalogue("S3", "SRC_TXT", "report.pdf", "text")
    bad = SourceCatalogue("S4", "SRC_BAD", "broken.zip", "unreadable", problem="unsupported")

    cfg = _settings()
    assert not hasattr(catalogue_module, "format_source_catalogue")
    assert not hasattr(catalogue_module, "_format_block")
    wb_empty_notes = replace(wb, alias="S5", source_id="SRC_EMP",
                             notes=(NoteEntry(1, ""), NoteEntry(4, "")))
    all_cats = (wb, tbl, txt, bad, wb_empty_notes)
    for cat in all_cats:
        assert source_catalogue_tokens(cat, cfg) == catalogue_tokens(catalogue_text(cat), cfg)

    fitted_full = fit_source_catalogues(all_cats, _settings(catalogue_max_tokens=100000))
    for item in fitted_full:
        assert item.tokens == catalogue_tokens(catalogue_text(item.catalogue), cfg)

    tight = _settings(catalogue_max_tokens=60)
    fitted_tight = fit_source_catalogues([wb, wb_empty_notes], tight)
    for item in fitted_tight:
        assert item.tokens == catalogue_tokens(catalogue_text(item.catalogue), tight)
    assert sum(item.tokens for item in fitted_tight) == fit_catalogues([wb, wb_empty_notes], tight).total_tokens


def test_fit_catalogues_exact_boundary_and_empty_input() -> None:
    empty = fit_catalogues((), _unit_settings(100))
    assert empty == SizedCatalogues((), {}, 0)

    s1 = _workbook("S1", "SRC_1", "a.xlsx", (
        SheetCatalogue("Main", "Report A", 12, (_block([f"Municipality Row {i:02d}" for i in range(1, 9)]),)),
    ))
    s2 = _workbook("S2", "SRC_2", "b.xlsx", (
        SheetCatalogue("Data", "Report B", 12, (_block([f"Category Item {i:02d}" for i in range(1, 9)]),)),
    ))
    base = _unit_settings(100000)
    t1 = source_catalogue_tokens(s1, base)
    t2 = source_catalogue_tokens(s2, base)
    exact = t1 + t2

    at_limit = fit_catalogues([s1, s2], _unit_settings(exact))
    assert at_limit.total_tokens == exact
    assert at_limit.tokens_by_source == {"SRC_1": t1, "SRC_2": t2}
    assert all(b.rows_cut == 0 for c in at_limit.catalogues for s in c.sheets for b in s.blocks)
    assert all(c.cut == 0 for c in at_limit.catalogues)

    below_limit = fit_catalogues([s1, s2], _unit_settings(exact - 1))
    assert below_limit.total_tokens <= exact - 1
    assert sum(below_limit.tokens_by_source.values()) == below_limit.total_tokens
    assert any(b.rows_cut > 0 for c in below_limit.catalogues for s in c.sheets for b in s.blocks)


def test_fit_catalogues_waterfills_large_blocks_keeping_head_tail_small_blocks_and_notes() -> None:
    large = _block([f"District Measurement Area {i:02d}" for i in range(1, 31)])
    small = _block([f"Short Item {i}" for i in range(1, 4)])
    s1 = _workbook(
        "S1",
        "SRC_1",
        "big.xlsx",
        (
            SheetCatalogue("Large", "Big table", 32, (large,)),
            SheetCatalogue("Small", "Tiny table", 5, (small,)),
            SheetCatalogue("Notes", "", 5, ()),
        ),
        notes_sheet="Notes",
        notes=(NoteEntry(1, "First methodology note"), NoteEntry(2, "Second methodology note"),
               NoteEntry(3, "Third methodology note")),
    )
    s2 = _workbook("S2", "SRC_2", "small.xlsx", (
        SheetCatalogue("Other", "Four rows", 6, (_block([f"Region {i}" for i in range(1, 5)]),)),
    ))
    base = _unit_settings(100000)
    target_large = replace(large, rows=large.rows[:6] + large.rows[-6:], rows_cut=18)
    s1_mid = replace(s1, sheets=(replace(s1.sheets[0], blocks=(target_large,)), s1.sheets[1], s1.sheets[2]))
    budget = source_catalogue_tokens(s1_mid, base) + source_catalogue_tokens(s2, base)

    fitted = fit_catalogues([s1, s2], _unit_settings(budget))
    assert fitted.total_tokens <= budget
    assert sum(fitted.tokens_by_source.values()) == fitted.total_tokens
    f_large = fitted.catalogues[0].sheets[0].blocks[0]
    f_small = fitted.catalogues[0].sheets[1].blocks[0]
    f_other = fitted.catalogues[1].sheets[0].blocks[0]
    assert f_large.rows_cut == 30 - len(f_large.rows) > 0
    assert f_large.rows[0] == large.rows[0] and f_large.rows[-1] == large.rows[-1]
    assert f_small.rows == small.rows and f_small.rows_cut == 0
    assert fitted.catalogues[0].notes == s1.notes and fitted.catalogues[0].notes_sheet == "Notes"
    assert f_other.rows == s2.sheets[0].blocks[0].rows and f_other.rows_cut == 0


def test_fit_catalogues_fine_grained_plus_one_waterfill() -> None:
    b1 = _block([f"Alpha Label {i:02d}" for i in range(1, 11)])
    b2 = _block([f"Beta Label {i:02d}" for i in range(1, 11)])
    s1 = _workbook("S1", "SRC_1", "a.xlsx", (SheetCatalogue("A", "", 12, (b1,)),))
    s2 = _workbook("S2", "SRC_2", "b.xlsx", (SheetCatalogue("B", "", 12, (b2,)),))
    base = _unit_settings(100000)

    c1_6 = replace(s1, sheets=(replace(s1.sheets[0], blocks=(replace(b1, rows=b1.rows[:3] + b1.rows[-3:],
                                                                    rows_cut=4),)),))
    c2_5 = replace(s2, sheets=(replace(s2.sheets[0], blocks=(replace(b2, rows=b2.rows[:3] + b2.rows[-2:],
                                                                    rows_cut=5),)),))
    budget = source_catalogue_tokens(c1_6, base) + source_catalogue_tokens(c2_5, base)

    fitted = fit_catalogues([s1, s2], _unit_settings(budget))
    assert fitted.total_tokens == budget
    assert len(fitted.catalogues[0].sheets[0].blocks[0].rows) == 6
    assert len(fitted.catalogues[1].sheets[0].blocks[0].rows) == 5


def test_fit_catalogues_tight_budget_protects_notes_and_titles_counts_cuts_and_flags_over_budget() -> None:
    notes = tuple(
        NoteEntry(i, f"Detailed explanatory methodology adjustment note for municipal indicator series {i}.")
        for i in range(1, 6)
    )
    notes_mixed = (*notes, NoteEntry(6, "Brief tag"))
    sheets_3 = (
        SheetCatalogue("Notes", "", 7, ()),
        SheetCatalogue("Data1", "Main stats", 2, (_block([]),)),
        SheetCatalogue("Data2", "Secondary stats", 2, (_block([]),)),
    )
    wb3 = _workbook("S1", "SRC_N", "notes.xlsx", sheets_3, notes_sheet="Notes", notes=notes_mixed)
    base = _unit_settings(100000)

    # Stage 2: shorten note texts by word cap (binary search) before clearing titles or dropping data sheets.
    seven_notes = (*tuple(
        NoteEntry(i, "Detailed explanatory methodology adjustment note for municipal\u2026") for i in range(1, 6)
    ), NoteEntry(6, "Brief tag"))
    seven_wb = replace(wb3, notes=seven_notes)
    b_seven = source_catalogue_tokens(seven_wb, base)
    fitted_seven = fit_catalogues([wb3], _unit_settings(b_seven))
    assert fitted_seven.over_budget is False and fitted_seven.total_tokens <= b_seven
    assert fitted_seven.catalogues[0].notes == seven_notes
    assert [s.name for s in fitted_seven.catalogues[0].sheets] == ["Notes", "Data1", "Data2"]
    assert fitted_seven.catalogues[0].sheets[1].title == "Main stats"
    assert fitted_seven.catalogues[0].sheets[2].title == "Secondary stats"
    assert fitted_seven.catalogues[0].cut == 0

    # catalogue_min_note_words controls the Stage 2 floor (2 words fits with titles kept; 4 words clears title).
    two_notes = (*tuple(NoteEntry(i, "Detailed explanatory\u2026") for i in range(1, 6)), NoteEntry(6, "Brief tag"))
    two_wb = replace(wb3, notes=two_notes)
    b_two = source_catalogue_tokens(two_wb, base)
    fit_min2 = fit_catalogues([wb3], _settings(
        chars_per_token=1.0, token_margin=0.0, catalogue_max_tokens=b_two, catalogue_min_note_words=2))
    assert fit_min2.over_budget is False and fit_min2.catalogues[0].notes == two_notes
    assert fit_min2.catalogues[0].cut == 0 and fit_min2.catalogues[0].sheets[1].title == "Main stats"
    fit_min4_same = fit_catalogues([wb3], _unit_settings(b_two))
    assert fit_min4_same.catalogues[0].cut >= 1
    assert all(not s.title for s in fit_min4_same.catalogues[0].sheets)

    # Stage 3: clear longest sheet title after notes reach catalogue_min_note_words (Data2 still intact).
    four_notes = (*tuple(
        NoteEntry(i, "Detailed explanatory methodology adjustment\u2026") for i in range(1, 6)
    ), NoteEntry(6, "Brief tag"))
    title_first_target = replace(
        wb3,
        notes=four_notes,
        sheets=(sheets_3[0], sheets_3[1], SheetCatalogue("Data2", "", 2, (_block([]),))),
        cut=1,
    )
    b_title_first = source_catalogue_tokens(title_first_target, base)
    fitted_title_first = fit_catalogues([wb3], _unit_settings(b_title_first))
    assert fitted_title_first.over_budget is False and fitted_title_first.catalogues[0] == title_first_target

    # Stage 4: drop trailing non-notes sheet Data2 only after all titles are cleared.
    two_sheets_target = replace(
        wb3,
        notes=four_notes,
        sheets=(sheets_3[0], SheetCatalogue("Data1", "", 2, (_block([]),))),
        cut=3,
    )
    b_two_sheets = source_catalogue_tokens(two_sheets_target, base)
    fitted_two = fit_catalogues([wb3], _unit_settings(b_two_sheets))
    assert fitted_two.catalogues[0] == two_sheets_target and fitted_two.over_budget is False

    # Stage 5a (minimal skeleton note texts -> ""): keeps remaining block when stripping note texts makes budget fit.
    empty_notes = tuple(NoteEntry(i, "") for i in range(1, 7))
    skel_5a_target = replace(two_sheets_target, notes=empty_notes)
    b_5a = source_catalogue_tokens(skel_5a_target, base)
    assert b_5a == catalogue_tokens(catalogue_text(skel_5a_target), base)
    fitted_5a = fit_catalogues([wb3], _unit_settings(b_5a))
    assert fitted_5a.over_budget is False and fitted_5a.catalogues[0] == skel_5a_target
    assert fitted_5a.total_tokens == catalogue_tokens(catalogue_text(fitted_5a.catalogues[0]), base)

    # Stage 5b: strip blocks partway across multiple sources when stripping one block fits budget.
    s_a = _workbook("S1", "SRC_A", "a.xlsx", (SheetCatalogue("One", "", 2, (_block([]),)),))
    s_b = _workbook("S2", "SRC_B", "b.xlsx", (SheetCatalogue("Two", "", 2, (_block([]),)),))
    s_a_stripped = replace(s_a, sheets=(SheetCatalogue("One", "", 2, ()),), cut=1)
    part_budget = source_catalogue_tokens(s_a_stripped, base) + source_catalogue_tokens(s_b, base)
    fitted_part = fit_catalogues([s_a, s_b], _unit_settings(part_budget))
    assert fitted_part.over_budget is False
    assert fitted_part.catalogues[0].sheets[0].blocks == () and fitted_part.catalogues[0].cut == 1
    assert fitted_part.catalogues[1].sheets[0].blocks == s_b.sheets[0].blocks

    # Impossible tiny budget exhausts minimal skeleton (sheets + note numbers only) and reports over_budget=True.
    tiny = fit_catalogues([wb3], _unit_settings(5))
    assert [s.name for s in tiny.catalogues[0].sheets] == ["Notes", "Data1"]
    assert all(s.blocks == () and s.title == "" for s in tiny.catalogues[0].sheets)
    assert tiny.catalogues[0].notes == empty_notes
    assert tiny.catalogues[0].cut == 4 and tiny.over_budget is True and tiny.total_tokens > 5

    one_short_row = _workbook("S1", "SRC_SHORT", "tiny.xlsx", (
        SheetCatalogue("Only", "", 2, (_block(["x"]),)),
    ))
    tiny_short = fit_catalogues([one_short_row], _unit_settings(5))
    assert len(tiny_short.catalogues[0].sheets) == 1 and tiny_short.over_budget is True

    # Stacked blocks + long title: shortens notes (Stage 2), clears title (Stage 3), then drops second block (Stage 4).
    long_title = "Detailed explanatory regional overview " * 4
    b_a = _block([], label="FirstBlock")
    b_b = _block([], label="SecondBlock")
    wb_blocks = _workbook(
        "S1",
        "SRC_BLK",
        "blocks.xlsx",
        (SheetCatalogue("One", long_title, 10, (b_a, b_b)), SheetCatalogue("Notes", "", 6, ())),
        notes_sheet="Notes",
        notes=notes[:2],
    )
    one_blk_target = replace(
        wb_blocks,
        sheets=(SheetCatalogue("One", "", 10, (b_a,)), wb_blocks.sheets[1]),
        notes=four_notes[:2],
        cut=2,
    )
    one_blk_budget = source_catalogue_tokens(one_blk_target, base)
    fitted_blk = fit_source_catalogues([wb_blocks], _unit_settings(one_blk_budget))
    assert fitted_blk[0].catalogue == one_blk_target and fitted_blk[0].cut == 2

    # 13-source question with 170 notes across budgets 6000, 1500, and 200 produces 3 distinct results.
    sources_13: list[SourceCatalogue] = []
    remaining_notes = 170
    for idx in range(1, 14):
        n_cnt = 13 if idx < 13 else remaining_notes
        remaining_notes -= n_cnt
        src_notes = tuple(
            NoteEntry(k, f"Footnote {k} explaining regional methodology adjustment across reporting periods in survey")
            for k in range(1, n_cnt + 1)
        )
        rows = [f"Area district row number {r} overview" for r in range(1, 26)]
        s_main = SheetCatalogue(
            "Data1",
            f"Source {idx} main sheet overview title",
            30,
            (_block(rows, label=f"BlkA{idx}"),),
        )
        s_extra = SheetCatalogue("Data2", f"Source {idx} extra breakdown title", 30, (_block(rows),))
        sources_13.append(_workbook(
            f"S{idx}", f"SRC_{idx}", f"book{idx}.xlsx",
            (s_main, s_extra, SheetCatalogue("Notes", "", n_cnt + 1, ())),
            notes_sheet="Notes", notes=src_notes,
        ))
    assert sum(len(c.notes) for c in sources_13) == 170
    full_13 = fit_catalogues(sources_13, _settings(catalogue_max_tokens=100000))
    assert full_13.total_tokens > 6000

    fit_6000 = fit_catalogues(sources_13, _settings(catalogue_max_tokens=6000))
    fit_1500 = fit_catalogues(sources_13, _settings(catalogue_max_tokens=1500))
    fit_200 = fit_catalogues(sources_13, _settings(catalogue_max_tokens=200))

    assert fit_6000.over_budget is False and fit_6000.total_tokens <= 6000
    assert all([s.name for s in c.sheets] == ["Data1", "Data2", "Notes"] for c in fit_6000.catalogues)
    assert all(c.sheets[0].title and c.sheets[1].title for c in fit_6000.catalogues)
    assert fit_1500.over_budget is False and fit_1500.total_tokens <= 1500
    assert fit_200.over_budget is True and fit_200.total_tokens > 200
    assert all(not s.blocks for c in fit_200.catalogues for s in c.sheets)
    assert all(sum(len(c.notes) for c in fit.catalogues) == 170 for fit in (fit_6000, fit_1500, fit_200))
    assert fit_6000.total_tokens > fit_1500.total_tokens > fit_200.total_tokens
    assert fit_6000.catalogues != fit_1500.catalogues != fit_200.catalogues

    # Exact over_budget threshold at minimal skeleton tokens.
    exact_min = fit_200.total_tokens
    assert fit_catalogues(sources_13, _settings(catalogue_max_tokens=exact_min)).over_budget is False
    assert fit_catalogues(sources_13, _settings(catalogue_max_tokens=exact_min - 1)).over_budget is True


def test_fit_catalogues_waterfills_largest_blocks_first_across_sources() -> None:
    small_first = _block([f"Item {i:02d}" for i in range(1, 9)])
    large_second = _block([f"Item {i:02d}" for i in range(1, 21)])
    c1 = _workbook("S1", "SRC_1", "a.xlsx", (SheetCatalogue("A", "", 10, (small_first,)),))
    c2 = _workbook("S2", "SRC_2", "b.xlsx", (SheetCatalogue("B", "", 22, (large_second,)),))
    base = _unit_settings(100000)

    c1_4 = replace(c1, sheets=(replace(c1.sheets[0], blocks=(replace(
        small_first, rows=small_first.rows[:2] + small_first.rows[-2:], rows_cut=4),)),))
    c2_5 = replace(c2, sheets=(replace(c2.sheets[0], blocks=(replace(
        large_second, rows=large_second.rows[:3] + large_second.rows[-2:], rows_cut=15),)),))
    budget = source_catalogue_tokens(c1_4, base) + source_catalogue_tokens(c2_5, base)

    fitted = fit_catalogues([c1, c2], _unit_settings(budget))
    assert fitted.over_budget is False and fitted.total_tokens == budget
    assert len(fitted.catalogues[0].sheets[0].blocks[0].rows) == 4
    assert len(fitted.catalogues[1].sheets[0].blocks[0].rows) == 5


def test_registry_fit_and_toolset_integration(tmp_path: Path) -> None:
    assert not any(hasattr(catalogue_module, name) for name in ("EXECUTORS", "CATALOGUE", "FIT"))
    tools = load_tool_settings()
    no_index = ToolContext(tmp_path, load_reader_settings(), tools, None, {}, None)
    toolset_no_index = load_toolset(no_index)
    assert dict(make_executors(no_index)) == {}
    assert toolset_no_index.catalogue is None and callable(toolset_no_index.fit)

    with IndexStore(tmp_path, load_reader_settings(), load_retrieval_settings(), None, tools) as store:
        ctx = ToolContext(tmp_path, load_reader_settings(), tools, None, {}, store)
        toolset = load_toolset(ctx)
        assert callable(toolset.catalogue) and callable(toolset.fit)
        assert dict(make_executors(ctx)) == {}

    pre_cut_block = replace(_block([f"Item {i}" for i in range(1, 5)]), rows_cut=2)
    s1 = _workbook("S1", "SRC_1", "a.xlsx", (SheetCatalogue("Main", "", 8, (pre_cut_block,)),))
    s2 = _workbook("S2", "SRC_2", "b.xlsx", (
        SheetCatalogue("Other", "", 6, (_block([f"City {i}" for i in range(1, 4)]),)),
    ))
    base = _unit_settings(100000)
    t1, t2 = source_catalogue_tokens(s1, base), source_catalogue_tokens(s2, base)

    no_cut = toolset.fit([s1, s2], _unit_settings(t1 + t2))
    assert no_cut == (Fitted(s1, t1, 0), Fitted(s2, t2, 0))

    trimmed = fit_source_catalogues([s1, s2], _unit_settings(t1 + t2 - 1))
    assert sum(item.tokens for item in trimmed) <= t1 + t2 - 1
    assert sum(item.cut for item in trimmed) >= 1

    # Stage 2 drops Data2 after Data1 lost 2 rows while keeping all notes -> cut = 2 rows + 1 sheet = 3.
    notes_pair = (NoteEntry(1, "First note text"), NoteEntry(2, "Second note text"))
    wb = _workbook(
        "S1",
        "SRC_3",
        "multi.xlsx",
        (
            SheetCatalogue("Data1", "", 4, (_block(["District Alpha", "District Beta"]),)),
            SheetCatalogue("Data2", "", 4, (_block(["Secondary Gamma", "Secondary Delta"]),)),
            SheetCatalogue("Notes", "", 3, ()),
        ),
        notes_sheet="Notes",
        notes=notes_pair,
    )
    target = replace(
        wb,
        sheets=(
            SheetCatalogue("Data1", "", 4, (replace(wb.sheets[0].blocks[0], rows=(), rows_cut=2),)),
            SheetCatalogue("Notes", "", 3, ()),
        ),
        notes=notes_pair,
        cut=1,
    )
    budget = source_catalogue_tokens(target, base)
    stage2 = make_fit(ctx)([wb], _unit_settings(budget))
    assert len(stage2) == 1
    assert stage2[0].catalogue == target
    assert stage2[0].tokens == budget
    assert stage2[0].cut == 3
