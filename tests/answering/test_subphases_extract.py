"""Deterministic surface literal extraction for subphases P1 and P2 (package D1-P, 27.11.2026).

Tests cover quotes, numbers, rounding phrases, mentioned sources/tables, sentence-initial yes/no auxiliaries,
both-phrases, prompt literal formatters, and every false-positive guard from Table 2.3. Synthetic inputs only.
"""

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.prompts import EMPTY
from genai_skopje.answering.subphases_extract import (
    P1Facts,
    P2Facts,
    extract_p1,
    extract_p2,
    format_date_columns,
    format_p3_literals,
    format_p4_literals,
    format_p4_ops,
)
from genai_skopje.dataset import Source
from genai_skopje.sql.engine import SessionTable
from genai_skopje.sql.store import ColumnMeta, TableMeta

LEXICON = load_lexicon()


def _source(sid: str, filename: str) -> Source:
    return Source(sid, f"sources/{filename}", "test", filename, "pub", "CC0", 100, "a" * 64)


def _table(sql_name: str, sid: str, filename: str, cols: tuple[tuple[str, str, str], ...], *,
           original_name: str = "", sheet_name: str = "") -> SessionTable:
    col_metas = (
        ColumnMeta("_row", "INTEGER", "_row", ""),
        *(ColumnMeta(name, kind, name, unit) for name, kind, unit in cols),
    )
    meta = TableMeta(sql_name, original_name or filename, "csv", 10, col_metas, sheet_name=sheet_name)
    return SessionTable(sql_name, "S1", sid, filename, meta)


def test_quotes_ignore_possessives_contractions_decades_and_overlong_spans() -> None:
    exact_80 = "x" * 80
    over_81 = "y" * 75 + " 98765"
    q = (
        "In the '90s, 120 trees' canopies exceeded parks' area in the city's and sector’s data at 5 o'clock; "
        f"don't mix ' padded ' or '{over_81}' or \"{over_81}\" with '13A', ‘14B’, \"Group\", “Metro”, „North“, "
        f"«South», 'Park', and '{exact_80}'."
    )
    facts = extract_p1(q, "", LEXICON, quote_max_chars=80)

    assert facts.quoted == ("13A", "14B", "Group", "Metro", "North", "South", "Park", exact_80)
    # 120 after '90s ... trees' and 98765 inside rejected overlong quotes are NOT masked out!
    assert facts.numbers == ("120", "5", "98765")


def test_numbers_mask_filenames_quotes_codes_and_keep_hyphenated_ranges_and_units() -> None:
    src_geo = _source("S1", "zones-2026-06-23.geojson")
    src_csv = _source("S2", "trees-dataset-2026-06-23.csv")
    q = (
        "In zones-2026-06-23.geojson, ET_5.1_SEP_26.xlsx, bus04i.ods and trees-dataset-2026-06-23.csv, "
        "check 13A, TPO453, TPO-453, 1912/A1, EPSG:6316, PM2.5, NO2, 1st, 2nd, 3rd, 4th and 'Zone 99' \"Item 77\" "
        "for 100-metre buffers, 50-hectare plots, 2023-2024, 1,234.5 and 3,5."
    )
    facts = extract_p1(q, "", LEXICON, sources=(src_geo, src_csv))

    assert facts.mentioned_sources == (
        "zones-2026-06-23.geojson",
        "trees-dataset-2026-06-23.csv",
        "ET_5.1_SEP_26.xlsx",
        "bus04i.ods",
    )
    assert facts.quoted == ("Zone 99", "Item 77")
    assert facts.numbers == ("100", "50", "2023", "2024", "1,234.5", "3,5")


def test_literal_filenames_detected_without_sources_in_question_and_context() -> None:
    q = (
        "Compare zones-2026-06-23.geojson, 2024-report.xlsx and host.local on 2025-01-15 and 13/02/2024 "
        "for threshold 250."
    )
    ctx = "Companion rasters are ortho_1.jp2, backup.7z and local.db3."
    facts = extract_p1(q, ctx, LEXICON)

    assert facts.mentioned_sources == (
        "zones-2026-06-23.geojson",
        "2024-report.xlsx",
        "ortho_1.jp2",
        "backup.7z",
        "local.db3",
    )
    assert facts.numbers == ("250",)


def test_decimals_collect_all_non_overlapping_matches_in_order_across_0_to_6() -> None:
    assert extract_p1("Walk from 1 to 2 hours, up to 2 km, using a decimal comma.", "", LEXICON) == P1Facts(
        quoted=(), mentioned_sources=(), mentioned_tables=(), numbers=("1", "2"),
        question_decimals=(), context_decimals=(), top_tables=(),
    )
    facts = extract_p1(
        "Give the count to the nearest integer, the ratio to 5 decimals, and the error to 6 d.p.",
        "Round counts to the nearest whole number and percentages to 2 decimals.",
        LEXICON,
    )
    assert facts.question_decimals == (0, 5, 6)
    assert facts.context_decimals == (0, 2)


def test_mentioned_sources_tables_and_top_tables_handle_sessions_cleanly() -> None:
    s_zones = _source("S1", "zones-2026-06-23.geojson")
    s_book = _source("S2", "energy_2024.xlsx")
    t_zones = _table("zones_2026_06_23", "S1", "zones-2026-06-23.geojson", (("zone_code", "TEXT", ""),))
    t_spend = _table("spend_2024", "S2", "energy_2024.xlsx", (("amount", "REAL", ""),),
                     original_name="Spend 2024", sheet_name="Spend 2024")
    t_permits = _table("permits", "S3", "permits.csv", (("district", "TEXT", ""),), original_name="permits")

    # Mentioning a single-table file maps to its SQL table; generic plural noun "permits" does not.
    f1 = extract_p1(
        "How many permits fall inside zones-2026-06-23.geojson?",
        "Also check sheet 'Spend 2024'.",
        LEXICON,
        sources=(s_zones, s_book),
        tables=(t_zones, t_spend, t_permits),
        top_source_ids=frozenset({"S3", "S1"}),
    )
    assert f1.mentioned_sources == ("zones-2026-06-23.geojson",)
    assert f1.mentioned_tables == ("zones_2026_06_23", "spend_2024")
    assert f1.top_tables == ("zones_2026_06_23", "permits")

    # Explicit SQL identifier with underscore or role word matches; empty top_source_ids uses leading tables.
    f2 = extract_p1("Read table permits and spend_2024.", "", LEXICON, tables=(t_spend, t_permits))
    assert f2.mentioned_tables == ("spend_2024", "permits")
    assert f2.top_tables == ("spend_2024", "permits")


def test_p2_yes_no_checks_each_question_sentence_first_word_and_polite_requests() -> None:
    assert extract_p2("What is the total area?", "", LEXICON) == P2Facts((), ())
    assert extract_p2("Tell me whether the share is above 50%?", "", LEXICON) == P2Facts((), ())
    assert extract_p2("Could you compare the two districts?", "", LEXICON) == P2Facts((), ())
    assert extract_p2("Will you list both categories?", "", LEXICON) == P2Facts((), ("list both",))
    assert extract_p2("Is this declarative.", "", LEXICON) == P2Facts((), ())

    # Multi-sentence with decimal 5.1 and abbreviation 2 d.p. in sentence 1, yes/no in sentence 2, imperative in 3.
    two_part = (
        "In table 5.1 rounded to 2 d.p., how much did total demand rise from 2023 to 2024? "
        "Did residential demand rise by the same amount? Please give both figures."
    )
    assert extract_p2(two_part, "Report both values clearly.", LEXICON) == P2Facts(
        yes_no_sentences=(2,),
        both_matched=("give both", "report both"),
    )
    assert extract_p2('"Isn’t the metropolitan rate higher?"', "", LEXICON).yes_no_sentences == (1,)
    assert extract_p2("? Can we publish a zero share for 2022? Explain why.", "", LEXICON).yes_no_sentences == (2,)


def test_literal_and_schema_formatters_cover_populated_and_empty_inputs() -> None:
    empty_p1 = extract_p1("What happened?", "", LEXICON)
    empty_p2 = extract_p2("What happened?", "", LEXICON)
    assert format_p3_literals(empty_p1, empty_p2) == EMPTY
    assert format_p4_literals(empty_p1) == EMPTY
    assert format_date_columns((), LEXICON) == EMPTY

    t_main = _table(
        "orders", "S1", "orders.csv",
        (("order_ref", "TEXT", ""), ("issued_date", "TEXT", ""), ("issued_date_iso", "TEXT", "iso_date_dmy"),
         ("calendar_year", "INTEGER", "")),
    )
    t_plain = _table("items", "S2", "items.csv", (("category", "TEXT", ""), ("amount", "REAL", "")))
    p1 = extract_p1("For 'A1' above 10 in orders.csv, give the count to 2 d.p.?", "Round to 1 d.p.", LEXICON,
                    sources=(_source("S1", "orders.csv"),), tables=(t_main, t_plain),
                    top_source_ids=frozenset({"S1"}))
    p2 = extract_p2("Is 'A1' above 10? Give both.", "", LEXICON)

    p3_txt = format_p3_literals(p1, p2)
    assert "A1" in p3_txt and "10" in p3_txt and "orders.csv" in p3_txt and "orders" in p3_txt
    assert "question decimals: 2" in p3_txt and "context decimals: 1" in p3_txt
    assert "yes/no question sentence(s): 1" in p3_txt and "give both" in p3_txt

    p4_txt = format_p4_literals(p1, (t_main, t_plain), frozenset({"S1"}))
    assert "orders(order_ref, issued_date, issued_date_iso, calendar_year)" in p4_txt
    assert "_row" not in p4_txt and "items(" not in p4_txt

    ops_txt = format_p4_ops(LEXICON)
    assert "COUNT: how many" in ops_txt and "exclude: excluding" in ops_txt and ">=: at least" in ops_txt

    date_cols = format_date_columns((t_main, t_plain), LEXICON)
    assert "orders.issued_date" in date_cols and "orders.issued_date_iso" in date_cols
    assert "orders.calendar_year" in date_cols and "order_ref" not in date_cols
