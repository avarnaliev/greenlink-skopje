"""CTDD unit tests for Round 010: document passage retrieval (PDF, Markdown/text, workbook notes,
mixed ZIP members) with Round 008 BM25 + Cyrillic/Latin/accent/code folding, exact page+line/section
locator narrowing, deterministic numeric verification, document conventions (edition, unit, excluded
records), and edge cases (damaged PDF, PDF without text layer, empty doc, oversized doc).

Every test follows strict 1-behavior = 1-test with separate guard tests.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import (
    Line,
    Member,
    PageLine,
    Section,
    SheetRow,
    evidence_problem,
    format_locator,
)
from genai_skopje.packing import SourceAlias, load_packing_settings
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.sql.documents import (
    DocumentCitation,
    DocumentConfig,
    DocumentPassage,
    extract_document_conventions,
    format_document_passages,
    narrow_passage_locator,
    search_document_passages,
    verify_document_answer,
)
from genai_skopje.sql.engine import SqlResult
from genai_skopje.sql.multipart import (
    ContextConventions,
    apply_conventions_to_sql_result,
    merge_conventions,
)
from genai_skopje.sql.store import SourceSql, SqlStore
from genai_skopje.tools.config import load_tool_settings
from packing.packingfixtures import xlsx
from pdffixtures import text_pdf


def _write_src(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel = f"sources/{name}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return Source(sid, rel, "test", name, "pub", "CC0", len(raw), sha)


def _open_stores(tmp_path: Path):
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers = load_reader_settings()
    retrieval = load_retrieval_settings()
    tools = load_tool_settings()
    packing = load_packing_settings()
    istore = IndexStore(data_dir, readers, retrieval, cache_dir, tools)
    sstore = SqlStore(data_dir, readers, tools, cache_dir)
    return data_dir, packing, readers, istore, sstore


def _aliases_and_mats(sources: list[Source], sstore: SqlStore, *, guide_ids: set[str] | None = None):
    gids = guide_ids or set()
    aliases: list[SourceAlias] = []
    mats: dict[str, SourceSql] = {}
    for idx, src in enumerate(sources, start=1):
        aliases.append(SourceAlias(f"S{idx}", src.source_id, src.original_file, None, None, ()))
        if src.source_id not in gids:
            try:
                mats[src.source_id] = sstore.materialize(src)
            except Exception:
                pass
    return tuple(aliases), mats


# --- Step 1: Document passage search with Round 008 BM25 + Cyrillic/Latin/accents/codes ---

def test_r010_step1_search_pdf_passages_by_page_with_bm25_and_cyrillic_latin(tmp_path: Path) -> None:
    data_dir, packing, readers, istore, sstore = _open_stores(tmp_path)
    pdf_bytes = text_pdf([
        ["Annual Municipal Budget Report 2023", "General introduction and administrative scope."],
        [
            "Green Cadastre Summary 2024",
            "Total park povrsina in Skopje reached 412.5 ha in 2024.",
            "Zone Code | Area (ha)",
            "ZN-04 | 145.2",
        ],
    ])
    s_pdf = _write_src(data_dir, "cadastre_report.pdf", pdf_bytes, "S_PDF")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_pdf], sstore)
        res = search_document_passages(
            "Колкава е вкупната површина во 2024 за код ZN-04?",
            aliases, mats, {s_pdf.source_id: s_pdf}, istore, packing,
        )
    assert len(res.passages) >= 1
    top = res.passages[0]
    assert top.label == "D1"
    assert top.source_id == "S_PDF"
    assert "412.5" in top.text and "ZN-04" in top.text
    assert format_locator(top.locator).startswith("page 2")
    assert evidence_problem(
        f"S_PDF | {s_pdf.original_file}, {format_locator(top.locator)} | summary",
        {"S_PDF": s_pdf}, data_dir, readers,
    ) is None


def test_r010_step1_search_markdown_and_text_by_heading_and_paragraph(tmp_path: Path) -> None:
    data_dir, packing, readers, istore, sstore = _open_stores(tmp_path)
    md = (
        "# Overview\nGeneral background text without numbers.\n\n"
        "# Units and Flags\nAll area measurements are expressed in hectares (ha).\n\n"
        "Flag [z] marks not applicable entries.\n"
    ).encode("utf-8")
    txt = (
        "First paragraph about parking zones.\n\n"
        "Second paragraph: maximum transit headway limit is 15 minutes.\n"
    ).encode("utf-8")
    s_md = _write_src(data_dir, "dictionary.md", md, "S_MD")
    s_txt = _write_src(data_dir, "policy.txt", txt, "S_TXT")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_md, s_txt], sstore)
        res = search_document_passages(
            "What does flag [z] mean and what are the units?",
            aliases, mats, {s_md.source_id: s_md, s_txt.source_id: s_txt}, istore, packing,
        )
    assert len(res.passages) >= 2
    assert all(p.source_id == "S_MD" and isinstance(p.locator, Section) and p.locator.title == "Units and Flags"
               for p in res.passages[:2])
    assert any("[z]" in p.text for p in res.passages[:2])
    assert evidence_problem(
        f"S_MD | {s_md.original_file}, {format_locator(res.passages[0].locator)} | flag z",
        {"S_MD": s_md}, data_dir, readers,
    ) is None


def test_r010_step1_search_workbook_notes_sheet_passages(tmp_path: Path) -> None:
    data_dir, packing, readers, istore, sstore = _open_stores(tmp_path)
    wb = xlsx({
        "Parks": {1: ["District", "Trees"], 2: ["Centar", 120], 3: ["Karpos", 95]},
        "Notes": {
            1: ["Note", "Description"],
            2: ["1", "Edition 2024 supersedes all preliminary 2023 counts."],
            3: ["2", "Exclude records with status 'draft' from municipal totals."],
        },
    })
    s_wb = _write_src(data_dir, "parks_book.xlsx", wb, "S_WB")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_wb], sstore)
        res = search_document_passages(
            "Which records are excluded from municipal totals?",
            aliases, mats, {s_wb.source_id: s_wb}, istore, packing,
        )
    assert len(res.passages) >= 1
    assert all(isinstance(p.locator, SheetRow) and p.locator.sheet == "Notes" for p in res.passages)
    assert any("draft" in p.text.lower() for p in res.passages)
    assert evidence_problem(
        f"S_WB | {s_wb.original_file}, {format_locator(res.passages[0].locator)} | note",
        {"S_WB": s_wb}, data_dir, readers,
    ) is None


def test_r010_step1_search_mixed_zip_document_members(tmp_path: Path) -> None:
    data_dir, packing, readers, istore, sstore = _open_stores(tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("metrics.csv", "district,trees\nNorth,50\n")
        zf.writestr("docs/methodology.md", "# Methodology\nSurvey threshold is 250 trees per sector.\n")
    s_zip = _write_src(data_dir, "bundle.zip", buf.getvalue(), "S_ZIP")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_zip], sstore)
        res = search_document_passages(
            "What is the survey threshold per sector?",
            aliases, mats, {s_zip.source_id: s_zip}, istore, packing,
        )
    assert len(res.passages) == 1
    p = res.passages[0]
    assert isinstance(p.locator, Member)
    assert p.locator.member == "docs/methodology.md"
    assert "250" in p.text
    assert evidence_problem(
        f"S_ZIP | {s_zip.original_file}, {format_locator(p.locator)} | threshold",
        {"S_ZIP": s_zip}, data_dir, readers,
    ) is None


def test_r010_step1_guard_limits_max_passages_chars_and_tokens(tmp_path: Path) -> None:
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    paras = "\n\n".join(
        f"Paragraph {i}: municipal green area indicator value is {100 + i} ha " + ("detail " * 40)
        for i in range(1, 10)
    ).encode("utf-8")
    s_txt = _write_src(data_dir, "long_notes.txt", paras, "S_LONG")
    cfg = DocumentConfig(max_passages=2, max_passages_per_source=2, passage_max_chars=120, max_tokens=200)
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_txt], sstore)
        res = search_document_passages(
            "municipal green area indicator value",
            aliases, mats, {s_txt.source_id: s_txt}, istore, packing, cfg=cfg,
        )
    assert 1 <= len(res.passages) <= 2
    assert all(len(p.excerpt) <= 120 for p in res.passages)


# --- Step 2: Formatting top passages alongside schema with file + page/heading locator ---

def test_r010_step2_format_document_passages_includes_labels_and_locators(tmp_path: Path) -> None:
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    pdf_bytes = text_pdf([["Page one filler."], ["Budget Allocation", "Parks received 88.4 million MKD."]])
    s_pdf = _write_src(data_dir, "budget.pdf", pdf_bytes, "S_PDF")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_pdf], sstore)
        res = search_document_passages(
            "How much did parks receive in budget allocation?",
            aliases, mats, {s_pdf.source_id: s_pdf}, istore, packing,
        )
    formatted = format_document_passages(res.passages, packing, max_tokens=600)
    assert "[D1]" in formatted
    assert "budget.pdf" in formatted
    assert "page 2" in formatted
    assert "88.4" in formatted


# --- Step 3: Exact locator narrowing (page + line/sentence) + deterministic number verification ---

def test_r010_step3_narrow_pdf_locator_to_exact_page_and_line_for_text_and_table_number(tmp_path: Path) -> None:
    data_dir, packing, readers, istore, sstore = _open_stores(tmp_path)
    pdf_bytes = text_pdf([
        ["Cover page only."],
        [
            "Table 4: Municipal Canopy Coverage 2024",
            "District | Canopy (%) | Area (ha)",
            "Aerodrom | 18.4 | 92.75",
            "Centar | 21.6 | 145.20",
        ],
    ])
    s_pdf = _write_src(data_dir, "canopy.pdf", pdf_bytes, "S_PDF")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_pdf], sstore)
        res = search_document_passages(
            "What is the canopy area of Centar in 2024?",
            aliases, mats, {s_pdf.source_id: s_pdf}, istore, packing,
        )
    passage = res.passages[0]
    ver = verify_document_answer(
        "Centar has a canopy area of 145.20 ha (21.6%).",
        (DocumentCitation("D1", "Centar canopy area is 145.20 ha"),),
        res.passages,
    )
    assert ver.verified is True
    assert ver.unverified_numbers == ()
    assert len(ver.provenance) == 1
    loc = ver.provenance[0].locator
    assert loc == PageLine(2, 4)
    assert "145.20" in ver.provenance[0].claim
    assert evidence_problem(
        f"S_PDF | {s_pdf.original_file}, {format_locator(loc)} | {ver.provenance[0].claim}",
        {"S_PDF": s_pdf}, data_dir, readers,
    ) is None


def test_r010_step3_verify_document_numbers_accepts_matching_formats_and_units() -> None:
    passage = DocumentPassage(
        label="D1",
        source_id="S1",
        source_alias="S1",
        original_file="report.pdf",
        locator=PageLine(3, 2),
        heading="page 3, line 2",
        text="Net operating surplus changed by −1.250,50 EUR (a 12.5% reduction) from 10,000 EUR.",
        excerpt="Net operating surplus changed by −1.250,50 EUR (a 12.5% reduction) from 10,000 EUR.",
        numbered_lines=((2, "Net operating surplus changed by −1.250,50 EUR (a 12.5% reduction) from 10,000 EUR."),),
        score=2.5,
    )
    ver = verify_document_answer(
        "The surplus changed by -1,250.5 EUR (-12.5%) from 10000 EUR.",
        (DocumentCitation("D1", "surplus changed by -1250.50 EUR"),),
        (passage,),
    )
    assert ver.verified is True
    assert ver.unverified_numbers == ()


def test_r010_step3_guard_rejects_hallucinated_number_not_in_cited_passage() -> None:
    passage = DocumentPassage(
        label="D1",
        source_id="S1",
        source_alias="S1",
        original_file="report.pdf",
        locator=PageLine(1, 1),
        heading="page 1, line 1",
        text="Total planted trees in 2024: 412.",
        excerpt="Total planted trees in 2024: 412.",
        numbered_lines=((1, "Total planted trees in 2024: 412."),),
        score=2.0,
    )
    ver = verify_document_answer(
        "In 2024, there were 999 planted trees.",
        (DocumentCitation("D1", "999 planted trees"),),
        (passage,),
    )
    assert ver.verified is False
    assert "999" in ver.unverified_numbers


def test_r010_step3_guard_unknown_doc_label_rejected_and_non_numeric_claim_narrows_by_overlap(tmp_path: Path) -> None:
    data_dir, packing, readers, istore, sstore = _open_stores(tmp_path)
    md = (
        "# Definitions\n"
        "Category A covers municipal parks.\n"
        "Category B covers riverfront promenades.\n"
    ).encode("utf-8")
    s_md = _write_src(data_dir, "defs.md", md, "S_MD")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_md], sstore)
        res = search_document_passages(
            "What does Category B cover?",
            aliases, mats, {s_md.source_id: s_md}, istore, packing,
        )
    bad = verify_document_answer("Category B covers riverfront promenades.", (DocumentCitation("D99", "x"),), res.passages)
    assert bad.verified is False
    assert "D99" in bad.unknown_labels

    ok = verify_document_answer(
        "Category B covers riverfront promenades.",
        (DocumentCitation("D1", "Category B covers riverfront promenades"),),
        res.passages,
    )
    assert ok.verified is True
    assert len(ok.provenance) == 1
    assert ok.provenance[0].locator == Section("Definitions", 3, 3)
    assert evidence_problem(
        f"S_MD | {s_md.original_file}, {format_locator(ok.provenance[0].locator)} | {ok.provenance[0].claim}",
        {"S_MD": s_md}, data_dir, readers,
    ) is None


# --- Step 4: Document conventions (edition, unit, excluded records) ---

def test_r010_step4_extract_document_conventions_edition_unit_and_exclusions() -> None:
    p1 = DocumentPassage(
        label="D1", source_id="S1", source_alias="S1", original_file="guide.md",
        locator=Line(1), heading="line 1",
        text=(
            "Authoritative edition: 2024. Table areas are measured in m², and all final figures "
            "must be reported in hectares (ha) rounded to 2 decimal places. "
            "Exclude records with status 'draft' or 'provisional' from all totals."
        ),
        excerpt="Authoritative edition: 2024...",
        numbered_lines=((1, "Authoritative edition: 2024."),),
        score=3.0,
    )
    conv, used_labels = extract_document_conventions((p1,))
    assert conv.edition_or_sheet == "2024"
    assert conv.unit == "ha"
    assert conv.source_unit == "m²"
    assert conv.decimals == 2
    assert "status=draft" in conv.excluded_values or "draft" in conv.excluded_values
    assert "provisional" in conv.excluded_values
    assert used_labels == ("D1",)


def test_r010_step4_merge_conventions_context_overrides_document_and_unions_exclusions() -> None:
    ctx = ContextConventions(decimals=1, unit="km²", excluded_values=("test",))
    doc = ContextConventions(
        decimals=3, unit="ha", source_unit="m²", edition_or_sheet="2024",
        excluded_values=("draft", "test"),
    )
    merged = merge_conventions(ctx, doc)
    assert merged.decimals == 1
    assert merged.unit == "km²"
    assert merged.source_unit == "m²"
    assert merged.edition_or_sheet == "2024"
    assert merged.excluded_values == ("test", "draft")


def test_r010_step4_apply_document_conventions_filters_excluded_rows_and_converts_unit_in_code() -> None:
    res = SqlResult(
        ok=True,
        columns=("name", "status", "area"),
        rows=(
            ("Park A", "active", 25000.0),
            ("Park B", "draft", 10000.0),
            ("Park C", "active", 15000.0),
        ),
    )
    conv = ContextConventions(decimals=2, unit="ha", source_unit="m²", excluded_values=("status=draft",))
    updated, note = apply_conventions_to_sql_result(res, conv)
    assert len(updated.rows) == 2
    assert updated.rows[0] == ("Park A", "active", "2.50 ha")
    assert updated.rows[1] == ("Park C", "active", "1.50 ha")
    assert "excluded 1 row" in note.lower()


def test_r010_step4_guard_plain_prose_without_convention_gives_empty_conventions() -> None:
    p = DocumentPassage(
        label="D1", source_id="S1", source_alias="S1", original_file="memo.txt",
        locator=Line(1), heading="line 1",
        text="The municipal committee met on Tuesday to discuss tree planting schedules.",
        excerpt="The municipal committee met on Tuesday...",
        numbered_lines=((1, "The municipal committee met on Tuesday to discuss tree planting schedules."),),
        score=1.0,
    )
    conv, labels = extract_document_conventions((p,))
    assert not conv.has_any()
    assert labels == ()


# --- Step 6: Edge cases (damaged PDF, PDF without text, empty doc, oversized doc) ---

def test_r010_edge_damaged_pdf_recorded_and_skipped_cleanly(tmp_path: Path) -> None:
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    s_bad = _write_src(data_dir, "broken.pdf", b"%PDF-1.7\nthis is corrupt binary garbage\n%%EOF\n", "S_BAD")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_bad], sstore)
        res = search_document_passages(
            "What is the total?", aliases, mats, {s_bad.source_id: s_bad}, istore, packing,
        )
    assert res.passages == ()
    assert any(p.source_id == "S_BAD" and p.kind == "damaged" for p in res.problems)


def test_r010_edge_pdf_without_text_layer_recorded_and_skipped_cleanly(tmp_path: Path) -> None:
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    s_scan = _write_src(data_dir, "scan_only.pdf", text_pdf([[]]), "S_SCAN")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_scan], sstore)
        res = search_document_passages(
            "What is the total?", aliases, mats, {s_scan.source_id: s_scan}, istore, packing,
        )
    assert res.passages == ()
    assert any(p.source_id == "S_SCAN" and p.kind == "unsupported" for p in res.problems)


def test_r010_edge_empty_document_returns_zero_passages_cleanly(tmp_path: Path) -> None:
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    s_empty = _write_src(data_dir, "empty.md", b"   \n\n  \n", "S_EMPTY")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_empty], sstore)
        res = search_document_passages(
            "What is the total?", aliases, mats, {s_empty.source_id: s_empty}, istore, packing,
        )
    assert res.passages == ()
    assert res.problems == ()


def test_r010_edge_oversized_document_blocked_by_bytes_and_chars_limits(tmp_path: Path) -> None:
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    big_bytes = _write_src(data_dir, "huge_bytes.txt", ("alpha beta " * 200).encode("utf-8"), "S_BIG_B")
    big_chars = _write_src(data_dir, "huge_chars.txt", ("gamma delta " * 60).encode("utf-8"), "S_BIG_C")
    cfg = DocumentConfig(max_source_bytes=1000, max_text_chars=200)
    with istore, sstore:
        aliases, mats = _aliases_and_mats([big_bytes, big_chars], sstore)
        res = search_document_passages(
            "alpha gamma", aliases, mats,
            {big_bytes.source_id: big_bytes, big_chars.source_id: big_chars},
            istore, packing, cfg=cfg,
        )
    assert res.passages == ()
    kinds = {p.source_id: p.kind for p in res.problems}
    assert kinds == {"S_BIG_B": "too_large", "S_BIG_C": "too_large"}


def test_r010_documents_and_multipart_branch_guards(tmp_path: Path) -> None:
    from genai_skopje.locators import Lines, Note, Page, PageLines, Row
    from genai_skopje.readers import Piece
    from genai_skopje.sql.documents import (
        _extract_exclusions_from_text,
        _is_doc_locator,
        _make_section_or_lines,
        _notes_sheets_for_index,
        _segment_inner_piece,
        _segment_piece,
        _trim_excerpt,
    )

    # _trim_excerpt & _make_section_or_lines edge cases
    assert _trim_excerpt("hello world", 1) == "…"
    assert _trim_excerpt("superlongtokenwithoutspaces", 8).endswith("…")
    assert _make_section_or_lines('Bad "Title"', 2, 2) == Line(2)
    assert _make_section_or_lines('Bad "Title"', 2, 5) == Lines(2, 5)

    # _segment_inner_piece / _segment_piece for long Page, PageLine, PageLines, empty Page/SheetRow, Member
    long_page = "\n".join(f"Line {i}: metric value {i * 10} ha" for i in range(1, 20))
    segs = _segment_inner_piece(Page(3), long_page, max_chars=60)
    assert len(segs) >= 2 and all(isinstance(s[0], (PageLine, PageLines)) for s in segs)
    assert _segment_inner_piece(Page(1), "   \n  ", max_chars=60) == []
    assert len(_segment_inner_piece(PageLine(2, 5), "Exact line 42.", max_chars=60)) == 1
    assert _segment_inner_piece(PageLines(2, 1, 2), "  \n  ", max_chars=60) == []
    pl_segs = _segment_inner_piece(PageLines(2, 1, 4), "Line A 10\nLine B 20\nLine C 30\nLine D 40", max_chars=25)
    assert len(pl_segs) >= 2
    assert _segment_inner_piece(SheetRow("Notes", 1), "   ", max_chars=60) == []
    assert len(_segment_inner_piece(Note("Notes", 1), "Note text", max_chars=60)) == 1
    assert _segment_piece(Piece(Member("a.md", Section('Bad "X"', 1, 2)), "Alpha\nBeta"), max_chars=60)

    # _is_doc_locator non-doc locator and workbook table skip
    assert _is_doc_locator(Row(1), notes_sheets=set(), member_tables=set()) is False
    assert _is_doc_locator(Member("a.csv", Row(1)), notes_sheets=set(), member_tables={"a.csv"}) is False

    # Workbook with no notes sheet + workbook with oversized notes + pure CSV skip + alias problem + missing source
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    wb_no_notes = _write_src(data_dir, "plain.xlsx", xlsx({"Data": {1: ["K", "V"], 2: ["A", 1]}}), "S_WB0")
    wb_big_notes = _write_src(
        data_dir, "bignotes.xlsx",
        xlsx({
            "Data": {1: ["K", "V"], 2: ["A", 1]},
            "Cover": {1: ["Intro"], 2: ["Text " * 40]},
            "Notes": {1: ["Note"], 2: ["Detail " * 40]},
        }),
        "S_WB1",
    )
    csv_only = _write_src(data_dir, "only.csv", b"a,b\n1,2\n", "S_CSV")
    md_many = _write_src(
        data_dir, "many.md",
        b"# H1\nAlpha 10\n\nAlpha 20\n\nAlpha 30\n",
        "S_MD",
    )
    with istore, sstore:
        assert _notes_sheets_for_index(istore.get(csv_only)) == set()
        aliases, mats = _aliases_and_mats([wb_no_notes, wb_big_notes, csv_only, md_many], sstore)
        extra_aliases = (
            SourceAlias("S9", "S_ERR", "bad.pdf", "pdf", "damaged", ()),
            SourceAlias("S10", "S_MISS", "gone.txt", "text", None, ()),
            *aliases,
        )
        src_map = {s.source_id: s for s in (wb_no_notes, wb_big_notes, csv_only, md_many)}
        res = search_document_passages(
            "Alpha detail", extra_aliases, mats, src_map, istore, packing,
            cfg=DocumentConfig(max_passages=4, max_passages_per_source=1, max_text_chars=180, max_tokens=200),
        )
        assert any(p.source_id == "S_ERR" and p.kind == "damaged" for p in res.problems)
        assert any(p.source_id == "S_WB1" and p.kind == "too_large" for p in res.problems)
        assert sum(1 for p in res.passages if p.source_id == "S_MD") == 1

        # Tight token budget in both search_document_passages and format_document_passages
        res_tight = search_document_passages(
            "Alpha", (aliases[-1],), mats, src_map, istore, packing,
            cfg=DocumentConfig(max_passages=4, max_tokens=25),
        )
        assert len(res_tight.passages) <= 1
        res_zero_fit = search_document_passages(
            "Alpha", (aliases[-1],), mats, src_map, istore, packing,
            cfg=DocumentConfig(max_passages=4, max_tokens=2),
        )
        assert res_zero_fit.passages == ()
        # Single long line split into continued pieces with identical locator deduplicates cleanly
        long_ln = _write_src(data_dir, "longline.txt", ("alpha " * 400).encode("utf-8"), "S_LL")
        al_ll, mat_ll = _aliases_and_mats([long_ln], sstore)
        res_ll = search_document_passages("alpha", al_ll, mat_ll, {"S_LL": long_ln}, istore, packing)
        assert len(res_ll.passages) == 1
        assert format_document_passages((), packing, max_tokens=100) == ""
        assert format_document_passages(res.passages, packing, max_tokens=1) == ""
        big_p = DocumentPassage("D1", "S1", "S1", "a.txt", Line(1), "l1", "x", "word " * 40, ((1, "x"),), 1.0)
        small_p = DocumentPassage("D2", "S1", "S1", "a.txt", Line(2), "l2", "y", "ok", ((2, "y"),), 0.9)
        assert "[D2]" in format_document_passages((big_p, small_p), packing, max_tokens=20)
        assert "[D1]" not in format_document_passages((small_p, big_p), packing, max_tokens=20)

    # Number parsing (EN thousands, EU decimal comma, decimal->percent), narrow_passage_locator, SQL allowed nums
    p_mem = DocumentPassage(
        label="D1", source_id="S1", source_alias="S1", original_file="z.zip",
        locator=Member("doc.txt", Lines(1, 2)), heading="doc.txt",
        text="Baseline 0.25; share is 0.125; area 412,5 ha; total is 1,250.50.",
        excerpt="Baseline 0.25; share is 0.125; area 412,5 ha; total is 1,250.50.",
        numbered_lines=((1, "Intro"), (2, "Baseline 0.25; share is 0.125; area 412,5 ha; total is 1,250.50.")),
        score=1.0,
    )
    ver_mix = verify_document_answer(
        "SQL gave 500, while doc share is 12.5%, area is 412.5 ha and total is 1,250.50.",
        (DocumentCitation("", ""), DocumentCitation("D1", "share 12.5%"), DocumentCitation("D1", "dup")),
        (p_mem,),
        sql_allowed_numbers=((500.0, 0, False),),
    )
    assert ver_mix.verified is True
    assert ver_mix.provenance[0].locator == Member("doc.txt", Line(2))

    p_nolines = DocumentPassage("D2", "S1", "S1", "a.txt", Lines(1, 3), "h", "v=10", "v=10", (), 1.0)
    assert narrow_passage_locator(p_nolines)[0] == Lines(1, 3)
    p_lines = DocumentPassage("D3", "S1", "S1", "a.txt", Lines(1, 2), "h", "a\nb 7", "a\nb 7", ((1, "a"), (2, "b 7")), 1.0)
    assert narrow_passage_locator(p_lines, target_numbers=((7.0, 0, False),))[0] == Line(2)

    # Exclusions: bare quoted value, bracket flag [z], bare word, and multipart row exclusion without unit formatting
    ex = _extract_exclusions_from_text(
        "Exclude provisional records, omit 'Total' rows, and ignore entries flagged [z]."
    )
    assert "provisional" in ex and "Total" in ex and "[z]" in ex
    res_excl_only = SqlResult(
        ok=True,
        columns=("id", "label", "notes"),
        rows=((1, "", "ok"), (2, "Total", "sum"), (3, "Active", "ok")),
    )
    upd, note = apply_conventions_to_sql_result(
        res_excl_only, ContextConventions(excluded_values=("", "Total")),
    )
    assert len(upd.rows) == 2 and "excluded 1 row" in note.lower()
    # Non-matching exclusion keeps result unchanged
    same, same_note = apply_conventions_to_sql_result(
        SqlResult(True, columns=("id", "label"), rows=((1, "Active"),)),
        ContextConventions(excluded_values=("status=draft",)),
    )
    assert len(same.rows) == 1 and same_note == ""


# --- Round 016: general fixes for 010 guide exclusion, 0-score cutoff, heading bias, and fair verification ---

def test_r016_010_search_excludes_guides_and_zero_score_passages(tmp_path: Path) -> None:
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    s_guide = _write_src(data_dir, "SourceGuide.txt", b"Guide: total canopy area in 2024 is documented here.\n", "S_G")
    s_doc = _write_src(data_dir, "other.txt", b"Unrelated marine shipping manifest for 1998.\n", "S_D")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_guide, s_doc], sstore, guide_ids={"S_G"})
        res = search_document_passages(
            "What is the total canopy area in 2024?",
            aliases, mats, {"S_G": s_guide, "S_D": s_doc}, istore, packing,
            guide_ids={"S_G"},
        )
    # Guide stays in companion_texts for table linking, NEVER duplicated into doc passages; 0-score doc excluded!
    assert "S_G" in res.companion_texts
    assert res.passages == ()


def test_r016_010_workbook_notes_ranking_avoids_row_number_and_cell_ref_bias(tmp_path: Path) -> None:
    data_dir, packing, _, istore, sstore = _open_stores(tmp_path)
    rows_map: dict[int, list[object]] = {1: ["Note", "Description"]}
    for r in range(2, 20):
        rows_map[r] = [f"Note {r - 4}", f"General footnote text for item {r - 4}."]
    rows_map[14] = ["Note 10", "Up to 2006 bioenergy includes waste."]
    rows_map[18] = ["Note 14", "Grid-scale battery storage sourced from the balancing mechanism."]
    wb = xlsx({
        "Data": {1: ["Year", "GWh"], 2: ["2024", 100]},
        "Notes": rows_map,
    })
    s_wb = _write_src(data_dir, "energy.xlsx", wb, "S_WB")
    with istore, sstore:
        aliases, mats = _aliases_and_mats([s_wb], sstore)
        res = search_document_passages(
            "What does note 14 say?", aliases, mats, {"S_WB": s_wb}, istore, packing,
        )
    assert len(res.passages) >= 1
    assert "Note 14" in res.passages[0].text and "battery storage" in res.passages[0].text
    assert "S_WB" not in res.companion_texts  # workbook notes must not shift table-linking companion_texts


def test_r016_010_verify_allows_question_numbers_and_half_up_rounding_while_blocking_hallucinations() -> None:
    passage = DocumentPassage(
        label="D1", source_id="S1", source_alias="S1", original_file="report.pdf",
        locator=PageLine(2, 3), heading="",
        text="Centar canopy share is 2.525% with 412 trees.",
        excerpt="Centar canopy share is 2.525% with 412 trees.",
        numbered_lines=((3, "Centar canopy share is 2.525% with 412 trees."),),
        score=2.0,
    )
    # 2024 from question + half-up 2.53 from 2.525 (where Python banker's round(2.525, 2)==2.52) -> verified!
    ok = verify_document_answer(
        "In 2024, Centar had 2.53% canopy share and 412 trees.",
        (DocumentCitation("D1", "Centar canopy 2.525% and 412 trees"),),
        (passage,),
        question_allowed_numbers=((2024.0, 0, False),),
    )
    assert ok.verified is True
    # Exact int 412 must NOT match hallucinated 413!
    bad = verify_document_answer(
        "In 2024, Centar had 413 trees.",
        (DocumentCitation("D1", "413 trees"),),
        (passage,),
        question_allowed_numbers=((2024.0, 0, False),),
    )
    assert bad.verified is False and "413" in bad.unverified_numbers


# --- Round 013 after the merge with round 010b (23.11.2026): admitted descriptions are document passages ---

DESCRIPTION = "The scanned plan shows a pond of 2.4 ha between two green areas and a path of 310 m."


def _png() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 120, 0)).save(buffer, "PNG")
    return buffer.getvalue()


def _search_described(tmp_path: Path, files: list[tuple[str, bytes, str]], described: dict[str, tuple],
                      question: str, cfg: DocumentConfig = DocumentConfig()):
    """The passages of these sources, searched inside a view that admitted `described` (by source ID)."""
    from genai_skopje.vision.view import View, admitted

    data_dir, packing, readers, istore, sstore = _open_stores(tmp_path)
    found = [_write_src(data_dir, name, raw, sid) for name, raw, sid in files]
    view = View({src.sha256: described[src.source_id] for src in found if src.source_id in described},
                readers.max_chunk_chars)
    with istore, sstore, admitted(view):
        aliases, mats = _aliases_and_mats(found, sstore)
        return search_document_passages(question, aliases, mats, {s.source_id: s for s in found}, istore, packing,
                                        cfg=cfg)


def test_r013_the_description_of_an_image_is_a_document_passage(tmp_path: Path) -> None:
    from genai_skopje.locators import Description

    res = _search_described(tmp_path, [("plan.png", _png(), "S_IMG")],
                            {"S_IMG": ((Description(None), DESCRIPTION),)}, "How large is the pond on the plan?")

    assert [(p.source_id, p.locator) for p in res.passages] == [("S_IMG", Description(None))]
    assert format_locator(res.passages[0].locator) == "description"
    assert DESCRIPTION in res.passages[0].text and DESCRIPTION in res.passages[0].excerpt
    assert res.problems == ()


def test_r013_the_description_of_a_scanned_page_is_a_passage_and_narrowing_keeps_its_locator(tmp_path: Path) -> None:
    from genai_skopje.locators import Description

    res = _search_described(tmp_path, [("scan.pdf", text_pdf([[]]), "S_SCAN")],
                            {"S_SCAN": ((Description(1), DESCRIPTION),)}, "How long is the path on the plan?")

    assert [(p.source_id, p.locator) for p in res.passages] == [("S_SCAN", Description(1))]
    assert format_locator(res.passages[0].locator) == "page 1, description"
    assert DESCRIPTION in res.passages[0].text
    assert res.problems == ()
    narrowed, _ = narrow_passage_locator(res.passages[0], target_numbers=((310.0, 0, False),), claim="path 310 m")
    assert narrowed == Description(1)


def test_r013_a_pdf_with_a_text_page_and_a_described_scanned_page_gives_both_passages(tmp_path: Path) -> None:
    from genai_skopje.locators import Description

    pdf = text_pdf([["Pond survey 2024", "The pond depth is 1.8 m."], []])
    res = _search_described(tmp_path, [("survey.pdf", pdf, "S_MIX")],
                            {"S_MIX": ((Description(2), DESCRIPTION),)}, "What are the pond depth and pond area?")

    kinds = {format_locator(p.locator).split(",")[0]: p for p in res.passages}
    assert set(kinds) == {"page 1", "page 2"}
    assert "1.8" in kinds["page 1"].text
    assert kinds["page 2"].locator == Description(2) and DESCRIPTION in kinds["page 2"].text


def test_r013_the_passage_limits_hold_for_descriptions(tmp_path: Path) -> None:
    from genai_skopje.locators import Description

    long_description = DESCRIPTION + " " + "The pond edge is planted with reeds and willows. " * 8
    pages = ((Description(1), long_description), (Description(2), DESCRIPTION))
    files = [("scans.pdf", text_pdf([[], []]), "S_SCANS")]
    question = "How large is the pond between the green areas?"

    chars = _search_described(tmp_path / "chars", files, {"S_SCANS": pages}, question,
                              DocumentConfig(passage_max_chars=120))
    one = _search_described(tmp_path / "one", files, {"S_SCANS": pages}, question,
                            DocumentConfig(max_passages_per_source=1))
    first = _search_described(tmp_path / "first", files, {"S_SCANS": pages}, question,
                              DocumentConfig(max_passages=1))
    none = _search_described(tmp_path / "none", files, {"S_SCANS": pages}, question, DocumentConfig(max_tokens=2))

    assert len(long_description) > 120
    assert {p.locator for p in chars.passages} == {Description(1), Description(2)}
    long_passage = next(p for p in chars.passages if p.locator == Description(1))
    assert len(long_passage.excerpt) <= 120 and long_passage.excerpt.endswith("…")
    assert len(one.passages) == 1 and isinstance(one.passages[0].locator, Description)
    assert len(first.passages) == 1 and isinstance(first.passages[0].locator, Description)
    assert none.passages == ()
