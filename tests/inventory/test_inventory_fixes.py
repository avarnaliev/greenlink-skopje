"""Tests for the K19 inventory provider fixes: coverage/overlap refusal (Point 1), compound coordinate detection and no
unverified negative conclusions (Point 2), Context entity extraction (Point 3), primary-fact ordering and Fact.keys
invariants (Point 6), and malformed/edge-case file handling."""

import json
from pathlib import Path

import pytest

from genai_skopje.families.by_part import part_facts_retried
from genai_skopje.families.provider import NotRecognized
from genai_skopje.inventory.entities import read_entities
from genai_skopje.inventory.facts import record_facts, stats_facts
from genai_skopje.inventory.provider import InventoryProvider
from genai_skopje.inventory.schema import build_inventory
from invfixtures import folder, question, recognized, settings


# Point 1: coverage check and refusal of uncomputed requests.

@pytest.mark.parametrize("text", [
    "Does the street office maintain this catalogue?",
    "Count the distinct Kind labels present in this file.",
    "Count the unique Ward entries listed.",
    "Rank Ward entries by frequency ignoring letter case and name the top group.",
    "Find the Kind category with the largest tally.",
    "Tally posts whose Kind prefix is Lant.",
    "Under the inspection screen, tally qualifying posts.",
    "How many Lantern posts are recorded? Are any marked Good in Cond?",
])
def test_guide_only_or_uncomputed_part_is_not_recognised(tmp_path: Path, text: str) -> None:
    data_dir, sources = folder(tmp_path)
    with pytest.raises(NotRecognized):
        InventoryProvider().recognize(question(text), sources, data_dir, (), settings())


def test_multipart_question_with_computed_part_and_yes_no_guide_part_is_recognised(tmp_path: Path) -> None:
    data_dir, sources = folder(tmp_path)
    q = question("Find the maximum Hgt_m recorded. May an analyst overwrite that figure without logging a note?")
    rec = InventoryProvider().recognize(q, sources, data_dir, (), settings())
    assert rec is not None
    assert rec.sure_kinds("Find the maximum Hgt_m recorded.") == ["records"]
    assert rec.sure_kinds("May an analyst overwrite that figure without logging a note?") == ["rules", "dataset"]


# Point 2: compound coordinate column names and no unverified negative conclusions.

@pytest.mark.parametrize("columns, expected", [
    ({"Point_X": 1.5, "Point_Y": 2.5}, ["Point_X", "Point_Y"]),
    ({"XCoord": 10.0, "YCoord": 20.0}, ["XCoord", "YCoord"]),
    ({"xcoord": 10.0, "ycoord": 20.0}, ["xcoord", "ycoord"]),
    ({"GPSLat": 51.5, "GPSLon": -0.1}, ["GPSLat", "GPSLon"]),
    ({"latlon": "51.5,-0.1"}, ["latlon"]),
    ({"Shape": "POINT (10 20)"}, ["Shape"]),
])
def test_compound_coordinate_column_names_and_wkt_values_are_recognised(
    tmp_path: Path, columns: dict, expected: list[str],
) -> None:
    rows = [{"Id": n, "Size": n + 0.5} | columns for n in range(24)]
    data_dir, sources = folder(tmp_path, data=rows, meta=None, doc=None)
    rec = InventoryProvider().recognize(question("What is the mean Size?", ("DATA",)), sources, data_dir, (), settings())
    facts = rec.facts_for("dataset", "do the columns hold coordinates?", None, 5)
    assert facts[0].name == "coordinate or geometry fields"
    for col in expected:
        assert col in facts[0].sentence
        assert col in facts[0].keys


@pytest.mark.parametrize("extra_col", ["Point_X", "geo_ref", "utm_zone"])
def test_ambiguous_spatial_column_emits_no_negative_coordinate_fact(tmp_path: Path, extra_col: str) -> None:
    rows = [{"Id": n, "Size": n + 0.5, extra_col: f"v{n}"} for n in range(24)]
    data_dir, sources = folder(tmp_path, data=rows, meta=None, doc=None)
    rec = InventoryProvider().recognize(question("What is the mean Size?", ("DATA",)), sources, data_dir, (), settings())
    facts = rec.facts_for("dataset", "do the columns hold coordinates?", None, 5)
    assert [fact.name for fact in facts] == ["columns of the export"]


def test_code_list_in_markdown_table_is_found_and_unverified_absence_emits_no_fact(tmp_path: Path) -> None:
    table_doc = "Band reference table:\n| Code | Meaning |\n| --- | --- |\n| 0 | fresh |\n| 1 | intact |\n| 2 | aged |\n"
    data_dir, sources = folder(tmp_path / "with_table", doc=table_doc)
    rec = InventoryProvider().recognize(question("What are the Band codes?"), sources, data_dir, (), settings())
    facts = rec.facts_for("codes", "What are the Band codes?", None, 5)
    assert any(fact.name == "code list of Band" and "0 = fresh" in fact.sentence for fact in facts)

    prose_doc = "Band values are recorded as integers during annual audits.\n"
    data_dir2, sources2 = folder(tmp_path / "no_table", doc=prose_doc)
    rec2 = InventoryProvider().recognize(question("What are the Band codes?"), sources2, data_dir2, (), settings())
    facts2 = rec2.facts_for("codes", "What are the Band codes?", None, 5)
    assert all(fact.name != "code list of Band" for fact in facts2)


# Point 3: Context entity extraction (fails if reading question.context in provider.py is removed).

def test_entities_from_context_drive_sure_kinds_and_facts(tmp_path: Path) -> None:
    data_dir, sources = folder(tmp_path)
    q = question("What is the average?", context="Restrict to Kind Lantern and measure Hgt_m.")
    rec = InventoryProvider().recognize(q, sources, data_dir, (), settings())
    assert rec.sure_kinds("What is the average?") == ["stats"]
    facts = rec.facts_for("stats", "What is the average?", None, 5)
    assert facts[0].value == "4.20"
    assert "Kind = Lantern" in facts[0].sentence and "4.20" in facts[0].keys


# Point 6: primary fact first within limit 5, no noise, and Fact.keys invariants.

def test_first_fact_ordering_and_noise_removal_within_limit_five(tmp_path: Path) -> None:
    rec = recognized(tmp_path, "Hgt_m Wid_m Band Kind Ward Cond Memo Asset_no")
    cfg = settings(family_part_facts=5).answering

    # Range on code equality: no unrequested stats mean of code field; filtered range is F1.
    part_code_range = "Filter to Band code 3 and report the range of Hgt_m."
    kinds = rec.sure_kinds(part_code_range)
    assert kinds == ["codes"]
    f_code, _ = part_facts_retried(rec, part_code_range, kinds, None, cfg)
    assert f_code[0].sentence == "Over the 6 records with Band = 3, Hgt_m ranges from 2.0 to 3.0 (5 values)."
    assert f_code[0].keys == ("6", "2.0", "3.0")

    # Keyed record lookup: record fact is F1, no codes noise ahead of it.
    part_rec = "Inspect Asset_no 14 and list Hgt_m plus Band."
    kinds = rec.sure_kinds(part_rec)
    assert kinds == ["records"]
    f_rec, _ = part_facts_retried(rec, part_rec, kinds, None, cfg)
    assert f_rec[0].sentence == "Record with Asset_no=14: Hgt_m 6.0, Band 1."
    assert f_rec[0].keys == ("6.0", "1")

    # Non-blank share request: non-blank share is F1.
    part_share = "Report the total and share of populated non-blank Cond entries."
    f_share, _ = part_facts_retried(rec, part_share, rec.sure_kinds(part_share), None, cfg)
    assert f_share[0].name == "non-blank share of Cond"
    assert f_share[0].keys == ("18", "75.00")

    # Comparison of two subsets on a numeric field: no unrequested counts removal noise.
    part_cmp = "Contrast Lantern against Bollard by mean Hgt_m."
    assert rec.sure_kinds(part_cmp) == ["stats"]
    f_cmp, _ = part_facts_retried(rec, part_cmp, ["stats"], None, cfg)
    assert f_cmp[0].name.startswith("comparison of ")
    assert f_cmp[0].keys == ("10", "7", "4.20", "0.92")

    # Two threshold comparisons: difference fact with both counts is F1.
    part_diff = "Compare the row totals satisfying Hgt_m>0 against Wid_m>0."
    assert rec.sure_kinds(part_diff) == ["counts"]
    f_diff, _ = part_facts_retried(rec, part_diff, ["counts"], None, cfg)
    assert f_diff[0].name == "difference of Hgt_m > 0 and Wid_m > 0"
    assert f_diff[0].keys == ("19", "16", "3")

    # Map/spatial question: verified coordinate check is F1.
    part_map = "Are spatial coordinates available for map plotting?"
    assert rec.sure_kinds(part_map)[0] == "dataset"
    f_map, _ = part_facts_retried(rec, part_map, rec.sure_kinds(part_map), None, cfg)
    assert f_map[0].name == "coordinate or geometry fields"
    assert f_map[0].keys == ("no coordinate or geometry",)


def test_every_computed_kind_populates_valid_fact_keys(tmp_path: Path) -> None:
    rec = recognized(tmp_path, "Hgt_m Wid_m Band Kind Ward Cond Memo Asset_no")
    cases = [
        ("stats", "What is the mean Hgt_m of Lantern?"),
        ("stats", "Compare raw and positive mean Hgt_m of Lantern."),
        ("stats", "Compare Lantern and Bollard on Hgt_m."),
        ("records", "Asset_no 14: Hgt_m and Band"),
        ("records", "What is the highest Hgt_m?"),
        ("counts", "Records with Hgt_m>0 and Wid_m>0"),
        ("counts", "Records with Hgt_m=0 and not Lantern"),
        ("counts", "Remove Lantern and Pillar from Kind"),
        ("blank", "How many Cond values are blank?"),
        ("blank", "What share of Cond is non-blank?"),
        ("blank", "Where Cond is blank, what is Memo?"),
        ("codes", "Band code 3: range of Hgt_m"),
        ("codes", "What are the Band codes?"),
        ("dataset", "Do the columns hold coordinates?"),
    ]
    for kind, part in cases:
        facts = rec.facts_for(kind, part, None, 5)
        assert facts, (kind, part)
        assert facts[0].keys, (kind, part, facts[0].sentence)
        for fact in facts:
            assert len(fact.keys) <= 4, (kind, fact)
            assert len(fact.keys) == len(set(fact.keys)), (kind, fact)
            for key in fact.keys:
                assert key and fact.sentence and key in fact.sentence, (kind, key, fact.sentence)


# Malformed, empty, truncated, deeply nested, badly encoded, and non-finite files.

@pytest.mark.parametrize("raw", [
    b"",
    b'[{"Item": 1',
    b"[" * 2000 + b"]" * 2000,
    b"\xff\xfe\x80\x81",
])
def test_malformed_empty_truncated_nested_and_bad_encoding_files_return_not_recognized(
    tmp_path: Path, raw: bytes,
) -> None:
    data_dir, sources = folder(tmp_path, meta=None, doc=None)
    (data_dir / sources["DATA"].file).write_bytes(raw)
    with pytest.raises(NotRecognized) as error:
        InventoryProvider().recognize(question("What is the mean Hgt_m?", ("DATA",)), sources, data_dir, (), settings())
    assert error.value.code == "no_records"


@pytest.mark.parametrize("token", ["Infinity", "-Infinity", "NaN"])
def test_nonfinite_numbers_in_json_return_not_recognized_without_exception(tmp_path: Path, token: str) -> None:
    rows = [{"Id": n, "Size": 1.0} for n in range(24)]
    text = json.dumps(rows).replace("1.0", token, 1)
    data_dir, sources = folder(tmp_path, meta=None, doc=None)
    (data_dir / sources["DATA"].file).write_text(text, encoding="utf-8")
    with pytest.raises(NotRecognized) as error:
        InventoryProvider().recognize(question("What is the mean Size?", ("DATA",)), sources, data_dir, (), settings())
    assert error.value.code == "no_records"


# Review A1: malformed catalogue metadata never raises TypeError or ValueError during recognize / about_facts.

@pytest.mark.parametrize("bad_meta", [
    {"success": True, "result": {"title": "Catalog", "resources": 42}},
    {"success": True, "result": {"title": "Catalog", "resources": "not-a-list"}},
    {"success": True, "result": {"title": "Catalog", "resources": None}},
    {"success": True, "result": {"title": "Catalog", "resources": [1, "x", None, ["nested"]]}},
    {"success": True, "result": {"title": "Catalog", "resources": [{"name": "r", "total_record_count": "9" * 5000}]}},
    {"success": True, "result": {"title": 12345, "notes": None, "resources": [{"name": 99, "total_record_count": True}]}},
])
def test_malformed_catalogue_metadata_never_raises_during_recognize(tmp_path: Path, bad_meta: dict) -> None:
    data_dir, sources = folder(tmp_path, meta=bad_meta)
    q = question("Find the maximum Hgt_m recorded. Are spatial coordinates available for map plotting?")
    rec = InventoryProvider().recognize(q, sources, data_dir, (), settings())
    facts = rec.facts_for("dataset", "What does the catalogue describe?", None, 5)
    assert any(fact.name == "columns of the export" for fact in facts)


# Review A2: coordinate checks cover all column roles (WKT key, GeoJSON text, number-pair text, foreign/short lat-lon)
# and avoid substring false positives on unrelated column names.

def test_distinct_wkt_in_key_column_and_geojson_text_are_detected_as_geometry(tmp_path: Path) -> None:
    wkt_rows = [{"Id": n, "Size": n + 0.5, "Outline": f"POINT ({10 + n * 0.01:.3f} {20 + n * 0.01:.3f})"}
                for n in range(24)]
    data_dir, sources = folder(tmp_path / "wkt", data=wkt_rows, meta=None, doc=None)
    rec = InventoryProvider().recognize(question("Mean of Size", ("DATA",)), sources, data_dir, (), settings())
    assert rec.inventory.role("Outline") == "key"
    facts = rec.facts_for("dataset", "Check map coordinates", None, 5)
    assert facts[0].name == "coordinate or geometry fields"
    assert "Outline" in facts[0].sentence

    gj_rows = [{"Id": n, "Size": n + 0.5,
                "Footprint": json.dumps({"type": "Point", "coordinates": [13.4 + n * 0.001, 52.5 + n * 0.001]})}
               for n in range(24)]
    data_dir2, sources2 = folder(tmp_path / "gj", data=gj_rows, meta=None, doc=None)
    rec2 = InventoryProvider().recognize(question("Mean of Size", ("DATA",)), sources2, data_dir2, (), settings())
    assert rec2.inventory.role("Footprint") == "key"
    facts2 = rec2.facts_for("dataset", "Check map coordinates", None, 5)
    assert facts2[0].name == "coordinate or geometry fields"
    assert "Footprint" in facts2[0].sentence


@pytest.mark.parametrize("extra_cols", [
    {"Position": lambda n: f"{48.85 + n * 0.001:.4f}, {2.35 + n * 0.001:.4f}"},
    {"Breite": lambda n: 52.520 + n * 0.001, "Laenge": lambda n: 13.405 + n * 0.001},
    {"A": lambda n: 41.99 + n * 0.01, "B": lambda n: 21.43 + n * 0.01},
    {"p": lambda n: 315420.5 + n, "q": lambda n: 228190.2 + n},
    {"Norte": lambda n: 40.4168 + n * 0.0005, "Oeste": lambda n: -3.7038 - n * 0.0005},
])
def test_coordinate_like_values_or_foreign_or_short_columns_emit_no_negative_fact(
    tmp_path: Path, extra_cols: dict,
) -> None:
    rows = [{"Id": n, "Size": n + 0.5} | {k: fn(n) for k, fn in extra_cols.items()} for n in range(24)]
    data_dir, sources = folder(tmp_path, data=rows, meta=None, doc=None)
    rec = InventoryProvider().recognize(question("Mean of Size", ("DATA",)), sources, data_dir, (), settings())
    facts = rec.facts_for("dataset", "Check map coordinates", None, 5)
    assert all("no coordinate or geometry" not in (fact.sentence or "") for fact in facts)


def test_unrelated_column_names_with_coordinate_substrings_are_not_flagged_positive(tmp_path: Path) -> None:
    rows = [{"Id": n, "Size": n + 0.5, "Coordinator": f"Person_{n % 4}", "Prolonged": n % 3} for n in range(24)]
    data_dir, sources = folder(tmp_path, data=rows, meta=None, doc=None)
    rec = InventoryProvider().recognize(question("Mean of Size", ("DATA",)), sources, data_dir, (), settings())
    facts = rec.facts_for("dataset", "Check map coordinates", None, 5)
    assert facts[0].name == "coordinate or geometry fields"
    assert "no coordinate or geometry" in (facts[0].sentence or "")
    assert "Coordinator" not in (facts[0].sentence or "")
    assert "Prolonged" not in (facts[0].sentence or "")

    rows2 = [{"Id": n, "Size": n + 0.5, "Long_duration": n % 5} for n in range(24)]
    data_dir2, sources2 = folder(tmp_path / "dur", data=rows2, meta=None, doc=None)
    rec2 = InventoryProvider().recognize(question("Mean of Size", ("DATA",)), sources2, data_dir2, (), settings())
    facts2 = rec2.facts_for("dataset", "Check map coordinates", None, 5)
    assert all("Long_duration" not in (fact.sentence or "") or fact.name == "columns of the export" for fact in facts2)
    assert all("look like coordinate or geometry fields" not in (fact.sentence or "") for fact in facts2)


def test_yes_no_record_question_adds_dataset_after_rules(tmp_path: Path) -> None:
    rec = recognized(tmp_path / "r1", "Does record 5 prove municipal access?")
    assert rec.sure_kinds("Does record 5 prove municipal access?") == ["records", "rules", "dataset"]
    rec_code = recognized(tmp_path / "r2", "Does Band=0 prove a newly installed lamp?")
    assert rec_code.sure_kinds("Does Band=0 prove a newly installed lamp?") == ["rules", "codes"]


def test_rules_unasked_filter_sentence_yields_to_general_paragraph_rule(tmp_path: Path) -> None:
    doc_text = (
        "Wattage summaries keep all logged entries, including zero, unless a positive-only subset is asked. "
        "Keep the stored numeric value without altering readings or assuming undocumented grade-code meanings.\n"
    )
    meta = {
        "result": {
            "title": "Street Lamp Register",
            "notes": "Archive snapshot for reference only, not a certified active lamp count.",
            "resources": [],
        }
    }
    rec = recognized(tmp_path, "What is the largest Wattage? Should we alter it to 5?",
                     data=[{"Lamp_id": i, "Zone": "North", "Kind": "Lantern", "Wattage": float(i), "Grade": i % 3}
                           for i in range(1, 25)],
                     doc=doc_text, meta=meta)
    p2_facts = rec.facts_for("rules", "Should we alter it to 5?", None, 5)
    assert p2_facts
    assert "without altering" in p2_facts[0].sentence
    assert p2_facts[0].value is not None
    assert "without altering" in p2_facts[0].keys
    assert "grade-code" in p2_facts[0].keys
    assert all(k in p2_facts[0].sentence for k in p2_facts[0].keys)
    # When the part actually asks about positive/zero filtering, the filter rule stays first.
    pos_facts = rec.facts_for("rules", "Does keeping positive Wattage values show zero readings are invalid?", None, 5)
    assert "positive-only" in pos_facts[0].sentence
    assert "including zero" in pos_facts[0].keys
    # Catalogue description also carries a non-None value and extracts negation phrase keys.
    about = rec.facts_for("dataset", "Is this a certified active lamp count?", None, 5)
    assert about[0].topic == "about"
    assert about[0].value is not None
    assert "not a certified active lamp" in about[0].keys


def test_stats_positive_only_breakdown_reports_removed_values_and_categories() -> None:
    cfg = settings().answering
    rows = [
        {"Lamp_id": i, "Zone": "East", "Kind": "Pole" if i < 2 else "Lantern",
         "Wattage": 0.0 if i < 3 else (-1.0 if i == 3 else 10.0)}
        for i in range(22)
    ]
    inv = build_inventory(rows, cfg.inventory_code_max_values, cfg.inventory_key_words, cfg.inventory_blank_strip_chars)
    part = "For East, compare mean Wattage with positive Wattage and report how many drop out."
    ents = read_entities(inv, part, cfg)
    facts = stats_facts(inv, ents, 5, part, cfg)
    assert facts
    assert "including zero" in facts[0].sentence
    assert "3 with value 0" in facts[0].sentence
    assert "1 below 0" in facts[0].sentence
    assert "top Kind among removed: Lantern 2, Pole 2" in facts[0].sentence
    # Works cleanly when there is no extra non-filter text column.
    minimal_rows = [{"Lamp_id": i, "Wattage": 0.0 if i < 2 else 8.0} for i in range(22)]
    inv2 = build_inventory(minimal_rows, cfg.inventory_code_max_values, cfg.inventory_key_words,
                           cfg.inventory_blank_strip_chars)
    part2 = "Compare mean Wattage with positive Wattage and count removed items."
    facts2 = stats_facts(inv2, read_entities(inv2, part2, cfg), 5, part2, cfg)
    assert "2 with value 0" in facts2[0].sentence
    assert "top " not in facts2[0].sentence


def test_record_facts_without_named_fields_keys_matched_text_not_echoed_input_id() -> None:
    cfg = settings().answering
    rows = [
        {"Lamp_id": 500 + i, "Place": "Rear alley beside depot" if i == 0 else "Main road", "Wattage": 12.0}
        for i in range(22)
    ]
    inv = build_inventory(rows, cfg.inventory_code_max_values, cfg.inventory_key_words, cfg.inventory_blank_strip_chars)
    part = "Record 500 sits in a rear alley beside the depot. Does listing prove access?"
    ents = read_entities(inv, part, cfg)
    facts = record_facts(inv, ents, 5, part, cfg.family_stop_words)
    assert facts
    assert facts[0].keys == ("Rear alley beside depot",)
    # When no text field overlaps the part, fall back to the record key.
    part_plain = "Inspect record 500."
    facts_plain = record_facts(inv, read_entities(inv, part_plain, cfg), 5, part_plain, cfg.family_stop_words)
    assert facts_plain[0].keys == ("500",)
