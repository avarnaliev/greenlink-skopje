"""Synthetic tests for the record-table family (1.12.2026): every question kind, recognition boundaries,
disabled-flag equivalence, and evidence locators, using invented municipal bench/lamp data."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from answering.answerfixtures import chat, folder, packed_for, question as make_question, ready, run_settings
from genai_skopje.answering import config
from genai_skopje.answering.config import families_on
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, read_predictions, run_questions
from genai_skopje.families.by_part import part_facts_retried
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import NotRecognized
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.locators import Line, format_locator
from genai_skopje.model.server import ModelServer
from genai_skopje.records.mentions import Cond, has_phrase
from genai_skopje.records.provider import RecordsProvider
from genai_skopje.retrieval.store import IndexStore
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

# Invented municipal lamp-post tables (Northward = NWD, Southward = SWD) with distinct values from any real dataset.
NWD_ROWS = [
    {"_id": 1, "AssetTag": "L-101", "Grade": "Worn (Needs Paint)", "Zone": "OAK LANE", "Span": "4-8m (Width)",
     "Elevation": "00 to 04m", "Kind": "Cast Iron", "Maturity": "Vintage (Pre-1970)"},
    {"_id": 2, "AssetTag": "L-102", "Grade": "Worn (Needs Paint)", "Zone": "Oak Lane", "Span": "4-8m (Width)",
     "Elevation": "12 to 16m", "Kind": "Cast Iron", "Maturity": "Vintage (Pre-1970)"},
    {"_id": 3, "AssetTag": "X000Z", "Grade": "Sound (No Defects)", "Zone": "OAK LANE", "Span": "4-8m (Width)",
     "Elevation": "12 to 16m", "Kind": "Alloy Mast", "Maturity": "Recent (Under 3 years)"},
    {"_id": 4, "AssetTag": "X000Z", "Grade": "Worn (Needs Paint)", "Zone": "CEDAR WAY", "Span": "8-12m (Width)",
     "Elevation": "Over 16m", "Kind": "Alloy Tube", "Maturity": "Aged (Late service)"},
    {"_id": 5, "AssetTag": "L-105", "Grade": "Worn (Needs Paint)", "Zone": "CEDAR WAY", "Span": "8-12m (Width)",
     "Elevation": "Over 16m", "Kind": "Alloy Mast", "Maturity": "Aged (Late service)"},
    {"_id": 6, "AssetTag": "L-106", "Grade": "Broken", "Zone": "CEDAR WAY", "Span": "Up to 4m (Width)",
     "Elevation": None, "Kind": "Empty Socket", "Maturity": None},
    {"_id": 7, "AssetTag": "L-107", "Grade": "Sound (No Defects)", "Zone": "MAPLE ROW", "Span": "Up to 4m (Width)",
     "Elevation": "04 to 08m", "Kind": "Empty Socket", "Maturity": "Recent (Under 3 years)"},
    {"_id": 8, "AssetTag": "L-108", "Grade": "Removed", "Zone": "Maple Row", "Span": None,
     "Elevation": "08 to 12m", "Kind": "Empty Socket", "Maturity": None},
    {"_id": 9, "AssetTag": "L-109", "Grade": "Worn (Needs Paint)", "Zone": None, "Span": "4-8m (Width)",
     "Elevation": None, "Kind": None, "Maturity": "Vintage (Pre-1970)"},
    {"_id": 10, "AssetTag": "L-110", "Grade": None, "Zone": "OAK LANE", "Span": "8-12m (Width)",
     "Elevation": "04 to 08m", "Kind": "Timber Post", "Maturity": "Recent (Under 3 years)"},
]

SWD_ROWS = [
    {"_id": 1, "Code": 10, "Label": "Steel Pole", "Elevation": 1, "Maturity": 0},
    {"_id": 2, "Code": 11, "Label": "Steel Pole", "Elevation": 2, "Maturity": 0},
    {"_id": 3, "Code": 12, "Label": "Wood Pole", "Elevation": 3, "Maturity": 1},
    {"_id": 4, "Code": 13, "Label": " ", "Elevation": 0, "Maturity": 2},
]

NWD_META = {
    "success": True,
    "result": {
        "title": "Northward Lamp Posts",
        "issued": "2023-06-15",
        "updated": "2023-07-20",
        "notes": "This dataset lists municipal lamp posts in Northward with AssetTag, Grade, Zone and Elevation.",
    },
}

NOTES_MD = (
    "# Handbook\n\n"
    "Copy every AssetTag verbatim and leave nulls as nulls. Zone names are compared without regard to English "
    "letter case.\n\n"
    "Priority filter: keep posts where Grade = \"Worn (Needs Paint)\"; Elevation is one of \"12 to 16m\", "
    "\"Over 16m\"; Kind is not \"Empty Socket\".\n\n"
    "A blank Elevation means nobody recorded it, so it must never be read as zero height.\n\n"
    "The Span measure gives the diameter of a lamp base, in metres.\n\n"
    "Lower-edge averages cover just those records whose band is present. Circle exercises derive a round shape "
    "from the stated Span band; they never yield a surveyed outline.\n"
)

SYNTH_FILES = {
    "SRC_nwd": ("NWD.json", json.dumps(NWD_ROWS).encode("utf-8")),
    "SRC_swd": ("SWD.json", json.dumps({"result": {"records": SWD_ROWS}}).encode("utf-8")),
    "SRC_meta": ("NWD_metadata.json", json.dumps(NWD_META).encode("utf-8")),
    "SRC_doc": ("Handbook.md", NOTES_MD.encode("utf-8")),
}


def _sheets(tmp_path: Path, text: str, sids: tuple[str, ...] = ("SRC_nwd", "SRC_meta", "SRC_doc"),
            files: dict | None = None) -> list[list[str]]:
    data, sources = folder(tmp_path, SYNTH_FILES if files is None else files)
    settings = run_settings(family_records=True)
    q = make_question(source_ids=sids, text=text)
    rec = RecordsProvider().recognize(q, sources, data, [], settings)
    cfg = settings.answering
    parts = split_parts(q.question, cfg.family_parts_max, cfg.family_abbreviations)
    out = []
    for part in parts:
        p = rec.part(part)
        facts, _ = part_facts_retried(rec, part, p.kinds, None, cfg)
        for fact in facts:
            for ref in fact.refs:
                assert rec.locate(ref) is not None
        out.append([fact.sentence for fact in facts])
    return out


def test_top_and_case_folding(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "Which NWD Zone holds the largest number of records after case normalisation? Why does OAK LANE give less?")
    joined = " ".join(sheets[0])
    assert '"OAK LANE" with 4 records' in joined
    assert '"OAK LANE" 3' in joined and '"Oak Lane" 1' in joined


def test_fold_named_value(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "Counting Maple Row without case sensitivity, what is the combined total across its spellings?")
    joined = " ".join(sheets[0])
    assert "2" in joined and '"MAPLE ROW" 1' in joined and '"Maple Row" 1' in joined


def test_value_and_two_denominators(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "Report the count of NWD items graded Worn plus percentages over total rows and over recorded Grade entries.")
    joined = " ".join(sheets[0])
    assert "5 (50.00% of all 10 records)" in joined
    assert "9; Grade = \"Worn (Needs Paint)\" is 55.56% of them" in joined


def test_fields_and_missing_count(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "Are coordinates or longitude fields present in NWD? What count of entries has null Zone?")
    assert "no coordinate field" in " ".join(sheets[0])
    assert "1 of 10 (10.00% of all records)" in " ".join(sheets[1])


def test_cross_carried_condition(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "How many NWD entries carry Empty Socket? Among those, are any marked Sound?")
    assert "3 of 10 records" in " ".join(sheets[0])
    assert "1 of the 3" in " ".join(sheets[1])


def test_rule_top_and_overall_comparison(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, RANKING)
    joined0 = " ".join(sheets[0])
    assert '"CEDAR WAY" with 2 records' in joined0
    assert "3 of 10 NWD records pass the Priority filter" in joined0
    assert '"OAK LANE" (4 records); it has 1 records that pass the Priority filter' in " ".join(sheets[1])


def test_rule_nonblank_followup(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "How many NWD entries satisfy the Priority filter? Which portion of those carries nonblank Zone values?")
    assert "3 of 10 NWD records pass" in " ".join(sheets[0])
    assert "3 have non-blank Zone text and 0 have Zone blank or null" in " ".join(sheets[1])


def test_circular_area_and_count(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "Take a circular footprint whose diameter falls in NWD Span 4-8m. Give the area interval and matching count.")
    joined = " ".join(sheets[0])
    assert "12.57 to 50.27 square m" in joined
    assert "4." in joined


def test_bands_lower_edge_mean_and_open_bound(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "For NWD rows carrying an Elevation band, what are the usable count and lower-edge mean? Do those bands have an upper limit?")
    joined0 = " ".join(sheets[0])
    assert "8 (2 have no band)" in joined0
    # Lower edges: 0 + 12 + 12 + 16 + 16 + 4 + 8 + 4 = 72 / 8 = 9.00
    assert "9.00 m" in joined0
    assert '"Over 16m" has no upper edge' in " ".join(sheets[1])


def test_duplicates_and_exact_code_value(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "What are total NWD entries, unique AssetTag strings, and repeated AssetTag counts? What count would deduplication remove?")
    joined0 = " ".join(sheets[0])
    assert "10 records, 9 distinct AssetTag values, and 1 AssetTag values held by two or more records" in joined0
    assert "discard 1 records" in " ".join(sheets[1])

    code_sheets = _sheets(tmp_path, "How many NWD entries carry AssetTag X000Z?")
    assert 'AssetTag = "X000Z": 2 of 10 records' in " ".join(code_sheets[0])


def test_prefix_cross_and_percentage(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "Select entries where Kind starts with Alloy then a space; state total count, Worn count, and Worn share.")
    joined = " ".join(sheets[0])
    assert 'Kind starting with "Alloy ": 3.' in joined
    assert "2 of the 3" in joined and "66.67%" in joined


def test_cross_missing_and_multiple_values(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "How many Worn NWD entries have no Elevation value?")
    assert "1 of the 5" in " ".join(sheets[0])

    multi = _sheets(tmp_path, "Give separate NWD counts for Broken and Removed.")
    joined = " ".join(multi[0])
    assert 'Grade = "Broken": 1' in joined and 'Grade = "Removed": 1' in joined


def test_cross_table_distinct_and_profile(tmp_path: Path) -> None:
    sids = ("SRC_nwd", "SRC_swd", "SRC_meta", "SRC_doc")
    sheets = _sheets(tmp_path, "NWD uses Kind while SWD uses Label. State the distinct non-null values in each table.", sids)
    joined = " ".join(sheets[0])
    assert "NWD Kind: 5 distinct non-null values" in joined
    assert "SWD Label: 3 distinct non-null values (2 without blank text)" in joined

    age = _sheets(tmp_path, "What are the counts for SWD Maturity code 0 and NWD Recent (Under 3 years)? Can we compare them?", sids)
    joined0 = " ".join(age[0])
    assert "SWD records with Maturity = 0: 2" in joined0
    assert 'NWD records with Maturity = "Recent (Under 3 years)": 3' in joined0
    assert "whole numbers from 0 to 2" in " ".join(age[1])


def test_metadata_dates_and_no_date_field(tmp_path: Path) -> None:
    sheets = _sheets(tmp_path, "Does NWD store an individual survey date per item? Might the portal updated timestamp replace it?")
    assert "no date field" in " ".join(sheets[0])
    joined1 = " ".join(sheets[1])
    assert "issued 2023-06-15" in joined1 and "updated 2023-07-20" in joined1


def test_not_recognized_for_other_files_and_geojson(tmp_path: Path) -> None:
    data, sources = folder(tmp_path, {"SRC_geo": ("map.json", b'{"type": "FeatureCollection", "features": []}')})
    settings = run_settings(family_records=True)
    with pytest.raises(NotRecognized):
        RecordsProvider().recognize(make_question(source_ids=("SRC_geo",)), sources, data, [], settings)

    data2, sources2 = folder(tmp_path, {"SRC_csv": ("items.csv", b"a,b\n1,2\n")})
    with pytest.raises(NotRecognized):
        RecordsProvider().recognize(make_question(source_ids=("SRC_csv",)), sources2, data2, [], settings)


def test_off_by_default_keeps_run_hash_identical(tmp_path: Path) -> None:
    settings = run_settings()
    assert not settings.answering.family_records
    assert not families_on(settings.answering)
    changed = replace(settings, answering=replace(settings.answering, family_records_decimals=4))
    assert settings.run_hash({}) == changed.run_hash({})


def test_no_records_setting_nor_its_flag_is_hashed_while_another_family_is_on(
        monkeypatch: pytest.MonkeyPatch) -> None:
    hashed: list[dict] = []

    def capture(sections: dict) -> str:
        hashed.append(sections["answering"])
        return "x"

    monkeypatch.setattr(config, "settings_hash", capture)
    settings = run_settings(family_gtfs=True, family_records=False)
    settings.run_hash({})
    replace(settings, answering=replace(settings.answering, family_records_decimals=4)).run_hash({})
    assert hashed[0] == hashed[1]
    assert hashed[0]["family_gtfs"] is True
    assert not [name for name in hashed[0] if name.startswith("family_records")]


def test_end_to_end_family_run_with_fake_server(tmp_path: Path, fake: FakeServer) -> None:
    data, sources = folder(tmp_path, SYNTH_FILES)
    ready(fake,
          chat(json.dumps({"answer": "There are 3 NWD records with Kind Empty Socket.", "facts": ["F1"]})))
    settings = run_settings(fake.url, family_records=True, family_kinds_call_when_sure=False)
    q = make_question(source_ids=("SRC_nwd", "SRC_meta", "SRC_doc"),
                      text="How many NWD rows are Empty Socket?")
    out = tmp_path / "out"
    out.mkdir()
    inputs = RunInputs(data, None, sources, settings, load_prompts(), "test", "test", "test", None)
    assert run_questions([q], inputs, ModelServer(settings.model), out / "run.jsonl", out / "pred.json",
                         open(out / "log.txt", "w", encoding="utf-8")) == 0
    preds = read_predictions(out / "pred.json")
    assert "3" in preds[q.id].text
    assert preds[q.id].evidence


# ----- conclusions follow from the numbers, areas only for diameters, null keys, loader and provider boundaries
DTL_ROWS = [
    {"_id": 1, "Surveyed": "2023-01-02", "Foot_Diameter": "1-2m (Foot)", "Tag": "D-1"},
    {"_id": 2, "Surveyed": "2023-01-03", "Foot_Diameter": "1-2m (Foot)", "Tag": "D-2"},
    {"_id": 3, "Surveyed": "2023-01-04", "Foot_Diameter": "2-4m (Foot)", "Tag": "D-3"},
]
DTL_META = {"result": {"title": "Dated Lamp Feet", "updated": "2023-08-01"}}
DTL_FILES = SYNTH_FILES | {
    "SRC_dtl": ("DTL.json", json.dumps(DTL_ROWS).encode("utf-8")),
    "SRC_dtl_meta": ("DTL_metadata.json", json.dumps(DTL_META).encode("utf-8")),
}
RANKING = "Which Zone has the most Priority filter records? Does the largest Zone overall also lead here?"
AREA_ASK = "Take a circular footprint whose diameter falls in NWD Span 4-8m. Give the area interval."


def _with_nwd(rows: list[dict]) -> dict:
    return SYNTH_FILES | {"SRC_nwd": ("NWD.json", json.dumps(rows).encode("utf-8"))}


def _lamp(index: int, zone: str | None, grade: str = "Worn (Needs Paint)", tag: str | None = None) -> dict:
    return {"_id": index, "AssetTag": tag if tag is not None else f"T-{index}", "Grade": grade, "Zone": zone,
            "Span": "4-8m (Width)", "Elevation": "Over 16m", "Kind": "Cast Iron", "Maturity": None}


def test_ranking_verdict_when_the_biggest_zone_leads(tmp_path: Path) -> None:
    rows = [_lamp(1, "AAA"), _lamp(2, "AAA"), _lamp(3, "AAA"), _lamp(4, "BBB"), _lamp(5, "BBB", "Broken")]
    joined = " ".join(_sheets(tmp_path, RANKING, files=_with_nwd(rows))[1])
    assert '"AAA" (3 records); it has 3 records that pass the Priority filter' in joined
    assert "it leads this ranking" in joined and "does not lead" not in joined


def test_ranking_verdict_when_the_biggest_zone_ranks_lower(tmp_path: Path) -> None:
    rows = [_lamp(1, "AAA", "Broken"), _lamp(2, "AAA", "Broken"), _lamp(3, "AAA"), _lamp(4, "BBB"), _lamp(5, "BBB")]
    joined = " ".join(_sheets(tmp_path, RANKING, files=_with_nwd(rows))[1])
    assert "it has 1 records that pass the Priority filter" in joined
    assert "it ranks 2 in this ranking and does not lead" in joined and "leads this" not in joined


def test_ranking_verdict_for_a_tie_is_not_a_loss(tmp_path: Path) -> None:
    rows = [_lamp(1, "BBB"), _lamp(2, "BBB"), _lamp(3, "AAA"), _lamp(4, "AAA"), _lamp(5, "AAA", "Broken"),
            _lamp(6, "AAA", "Broken")]
    joined = " ".join(_sheets(tmp_path, RANKING, files=_with_nwd(rows))[1])
    assert "does not lead" not in joined and "ties for the largest number of records" in joined


def test_exact_spelling_sentence_states_counts_without_a_cause(tmp_path: Path) -> None:
    joined = " ".join(" ".join(sheet) for sheet in _sheets(
        tmp_path, "Which NWD Zone holds the largest number of records, and what does an exact OAK LANE search find?"))
    assert "because" not in joined
    assert "finds 3 of the 4 records; the other 1 are written with different letter case or spacing" in joined


def test_area_sentence_makes_no_claim_about_what_is_measured(tmp_path: Path) -> None:
    joined = " ".join(_sheets(tmp_path, AREA_ASK)[0])
    assert "12.57 to 50.27 square m" in joined
    assert "canopy" not in joined and "not a measured" not in joined


def test_open_band_sentence_states_only_the_missing_upper_edge(tmp_path: Path) -> None:
    joined = " ".join(_sheets(tmp_path, "Do the NWD Elevation bands have an upper limit?")[0])
    assert '"Over 16m" has no upper edge, so the bands have no highest value.' in joined
    assert "observed" not in joined


def test_metadata_dates_are_called_dataset_level_only_for_a_table_without_a_date_field(tmp_path: Path) -> None:
    ask = "Does {} store an individual survey date per item? Might the portal updated timestamp replace it?"
    without = " ".join(_sheets(tmp_path, ask.format("NWD"), files=DTL_FILES)[1])
    assert "NWD has no date field of its own" in without
    with_date = " ".join(_sheets(tmp_path, ask.format("DTL"), ("SRC_dtl", "SRC_dtl_meta"), files=DTL_FILES)[1])
    assert "updated 2023-08-01" in with_date
    assert "no date field" not in with_date and "not a date per record" not in with_date


def test_profile_says_no_text_mentions_a_field_only_when_that_is_true(tmp_path: Path) -> None:
    sids = ("SRC_nwd", "SRC_swd", "SRC_meta", "SRC_doc")
    mentioned = " ".join(_sheets(tmp_path, "Can SWD Elevation and NWD Elevation be compared?", sids)[0])
    assert "SWD Elevation holds whole numbers from 0 to 3" in mentioned
    assert "mentions Elevation" not in mentioned
    silent = " ".join(_sheets(tmp_path, "Can SWD Maturity and NWD Maturity be compared?", sids)[0])
    assert "SWD Maturity holds whole numbers from 0 to 2 (3 distinct values); no document or metadata text mentions " \
           "Maturity" in silent
    assert "unit or code meaning" not in silent


def test_area_needs_a_diameter_field(tmp_path: Path) -> None:
    height = " ".join(_sheets(tmp_path, "Take a circle whose diameter falls in NWD Elevation 12 to 16m. Give the area.")[0])
    assert "square" not in height and "area of a circle" not in height
    named = " ".join(_sheets(tmp_path, "Take a circle whose diameter falls in DTL 1-2m. Give the area.",
                             ("SRC_dtl", "SRC_dtl_meta"), files=DTL_FILES)[0])
    assert "0.79 to 3.14 square m" in named
    documented = " ".join(_sheets(tmp_path, AREA_ASK)[0])
    assert "12.57 to 50.27 square m" in documented


def test_area_is_left_out_when_no_text_calls_the_field_a_diameter(tmp_path: Path) -> None:
    changed = NOTES_MD.replace("gives the diameter of", "gives the reach of")
    assert changed != NOTES_MD
    files = SYNTH_FILES | {"SRC_doc": ("Handbook.md", changed.encode("utf-8"))}
    assert "square" not in " ".join(_sheets(tmp_path, AREA_ASK, files=files)[0])


def test_null_and_empty_keys_are_not_duplicates(tmp_path: Path) -> None:
    rows = [_lamp(1, "A", tag="K-1"), _lamp(2, "A", tag="K-1"), _lamp(3, "A", tag="K-2")]
    rows = [_lamp(index, "A", tag=f"P-{index}") for index in range(10, 60)] + rows
    rows += [{**_lamp(4, "A"), "AssetTag": None}, {**_lamp(5, "A"), "AssetTag": " "}, {**_lamp(6, "A"), "AssetTag": []}]
    ask = "How many NWD AssetTag values are held by two or more records, and what would deduplication remove?"
    joined = " ".join(_sheets(tmp_path, ask, files=_with_nwd(rows))[0])
    assert "56 records, of which 3 have no AssetTag value (null or empty)" in joined
    assert "52 distinct AssetTag values, and 1 AssetTag values held by two or more records" in joined
    assert "discard 1 records" in joined
    assert 'The most repeated AssetTag value in NWD is "K-1" with 2 records' in joined


def _recognize(tmp_path: Path, files: dict, ids: tuple[str, ...], text: str = "What is the number of NWD rows?",
               **answering: object):
    data, sources = folder(tmp_path, files)
    settings = run_settings(family_records=True, **answering)
    rec = RecordsProvider().recognize(make_question(source_ids=ids, text=text), sources, data, [], settings)
    return rec, settings


def _refused(tmp_path: Path, files: dict, ids: tuple[str, ...], **answering: object) -> str:
    with pytest.raises(NotRecognized) as raised:
        _recognize(tmp_path, files, ids, **answering)
    return raised.value.code


def test_a_geojson_file_beside_a_table_is_not_of_this_family(tmp_path: Path) -> None:
    files = SYNTH_FILES | {"SRC_geo": ("map.json", b'{"type": "FeatureCollection", "features": []}')}
    assert _refused(tmp_path, files, ("SRC_nwd", "SRC_geo")) == "records_other_files"


def test_a_damaged_json_file_is_not_recognised(tmp_path: Path) -> None:
    broken = SYNTH_FILES | {"SRC_bad": ("broken.json", b'[{"a": 1}, {"a": ')}
    assert _refused(tmp_path, broken, ("SRC_nwd", "SRC_bad")) == "records_unreadable"
    binary = SYNTH_FILES | {"SRC_bad": ("bad.json", b"\xff\xfe\x00\x80")}
    assert _refused(tmp_path / "second", binary, ("SRC_bad",)) == "records_unreadable"


def test_a_file_over_the_size_setting_is_not_read(tmp_path: Path) -> None:
    size = len(SYNTH_FILES["SRC_nwd"][1])
    assert _refused(tmp_path, SYNTH_FILES, ("SRC_nwd",), family_records_max_bytes=size - 1) == "records_too_large"
    rec, _ = _recognize(tmp_path / "second", SYNTH_FILES, ("SRC_nwd",), family_records_max_bytes=size)
    assert rec.files.table("NWD") is not None


def test_an_unknown_source_or_a_failed_read_is_not_recognised(tmp_path: Path) -> None:
    assert _refused(tmp_path, SYNTH_FILES, ("SRC_nwd", "SRC_nope")) == "records_unreadable"
    data, sources = folder(tmp_path / "second", SYNTH_FILES)
    (data / "sources" / "SRC_nwd__NWD.json").unlink()
    with pytest.raises(NotRecognized) as gone:
        RecordsProvider().recognize(make_question(source_ids=("SRC_nwd",)), sources, data, [], run_settings(family_records=True))
    assert gone.value.code == "records_unreadable"


ALL_FILES = ("SRC_nwd", "SRC_meta", "SRC_doc")
COMPUTED_PART = "How many NWD entries carry Empty Socket?"
GUIDE_PART = "How should the Span measure be read?"
NO_FACT_PART = "What is the glimmering zorblax quotient?"


def test_a_question_with_every_part_computed_is_recognised(tmp_path: Path) -> None:
    # guard: a question whose parts all have a computed fact was accepted before the rule too
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_FILES, COMPUTED_PART + " Which NWD Zone holds the largest number of records?")
    assert len(rec.parts) == 2


def test_a_part_with_no_fact_of_a_sure_kind_refuses_the_question(tmp_path: Path) -> None:
    plain = SYNTH_FILES | {"SRC_doc": ("Handbook.md", b"# Handbook\n\nThe survey was done by hand on dry days.\n")}
    with pytest.raises(NotRecognized) as raised:
        _recognize(tmp_path, plain, ALL_FILES, COMPUTED_PART + " " + NO_FACT_PART)
    assert raised.value.code == "records_part_2_has_no_fact_of_a_sure_kind"


def test_a_guide_part_is_covered_by_a_computed_part_unless_the_setting_is_off(tmp_path: Path) -> None:
    ask = COMPUTED_PART + " " + GUIDE_PART
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_FILES, ask)
    guide = rec.part(GUIDE_PART)
    assert guide.kinds[-1] == "docs" and rec.facts_of.of("docs", guide)
    assert not any(rec.facts_of.of(kind, guide) for kind in guide.kinds if kind != "docs")
    with pytest.raises(NotRecognized) as raised:
        _recognize(tmp_path / "second", SYNTH_FILES, ALL_FILES, ask, family_records_accept_guide_parts=False)
    assert raised.value.code == "records_part_2_has_no_fact_of_a_sure_kind"


@pytest.mark.parametrize("accept", [True, False])
def test_a_question_of_guide_parts_alone_is_never_recognised(tmp_path: Path, accept: bool) -> None:
    with pytest.raises(NotRecognized):
        _recognize(tmp_path, SYNTH_FILES, ALL_FILES, GUIDE_PART, family_records_accept_guide_parts=accept)


def test_facts_of_a_recognised_set_are_computed_unique_and_located(tmp_path: Path) -> None:
    ask = "How many NWD entries carry Empty Socket? Among those, are any marked Sound?"
    rec, settings = _recognize(tmp_path, SYNTH_FILES, ("SRC_nwd", "SRC_meta", "SRC_doc"), ask)
    found = rec.facts(None)
    assert len(rec.parts) == 2
    assert any("3 of 10 records" in item.sentence for item in found)
    assert any("1 of the 3" in item.sentence for item in found)
    assert len(found) == len({(item.name, item.value, item.sentence) for item in found})
    assert all(rec.locate(ref) is not None for item in found for ref in item.refs)
    assert len(found) <= sum(len(part.kinds) for part in rec.parts.values()) * settings.answering.family_part_facts


# ----- the fact kinds are merged: no kind serves only one narrow question shape (step 1 of the fix)
def _kinds_of(tmp_path: Path, text: str, sids: tuple[str, ...] = ("SRC_nwd", "SRC_meta", "SRC_doc")) -> list[str]:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, sids, text)
    return [kind for part in rec.parts.values() for kind in part.kinds]


def test_the_provider_has_exactly_eleven_kinds(tmp_path: Path) -> None:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ("SRC_nwd", "SRC_doc"))
    assert [kind.id for kind in rec.kinds()] == ["rule", "fold", "cross", "value", "missing", "distinct", "rows", "bands",
                                               "fields", "profile", "docs"]


def test_distinct_values_come_with_the_summary_of_repeated_values(tmp_path: Path) -> None:
    ask = "How many unique AssetTag values does NWD have?"
    joined = " ".join(_sheets(tmp_path, ask)[0])
    assert "NWD AssetTag: 9 distinct non-null values" in joined
    assert "1 AssetTag values held by two or more records" in joined and "discard 1 records" in joined
    assert joined.index("distinct non-null values") < joined.index("held by two or more records")
    assert "distinct" in _kinds_of(tmp_path, ask) and "duplicates" not in _kinds_of(tmp_path, ask)


def test_duplicate_words_put_the_duplicate_summary_first(tmp_path: Path) -> None:
    ask = "How many NWD AssetTag values are repeated, and how many are unique?"
    joined = " ".join(_sheets(tmp_path, ask)[0])
    assert "NWD AssetTag: 9 distinct non-null values" in joined
    assert joined.index("held by two or more records") < joined.index("distinct non-null values")
    kinds = _kinds_of(tmp_path, ask)
    assert "distinct" in kinds and "duplicates" not in kinds and "rows" not in kinds


def test_area_of_a_named_diameter_band_gives_no_lower_edge_mean(tmp_path: Path) -> None:
    # Guard test for the sentences: the area facts passed before the merge too.
    joined = " ".join(_sheets(tmp_path, AREA_ASK)[0])
    assert "12.57 to 50.27 square m" in joined and "Mean of the lower edges" not in joined
    kinds = _kinds_of(tmp_path, AREA_ASK)
    assert "bands" in kinds and "area" not in kinds and "value" not in kinds


def test_area_and_lower_edge_together_give_both(tmp_path: Path) -> None:
    ask = "Take a circular footprint whose diameter falls in NWD Span 4-8m. Give the area interval and the lower edge mean."
    joined = " ".join(_sheets(tmp_path, ask)[0])
    assert "12.57 to 50.27 square m" in joined and "Mean of the lower edges of the Span bands" in joined
    assert "area" not in _kinds_of(tmp_path, ask)


def test_metadata_words_get_the_dates_through_the_fields_kind(tmp_path: Path) -> None:
    ask = "What dates does the portal metadata of NWD give?"
    assert "issued 2023-06-15" in " ".join(_sheets(tmp_path, ask)[0])
    kinds = _kinds_of(tmp_path, ask)
    assert "fields" in kinds and "meta" not in kinds


def test_coordinates_only_get_no_metadata_date_fact(tmp_path: Path) -> None:
    # Guard test: the metadata dates were left out before the merge too.
    ask = "Does NWD have coordinate fields?"
    joined = " ".join(_sheets(tmp_path, ask)[0])
    assert "no coordinate field" in joined and "gives these dates" not in joined


def test_most_records_and_a_named_value_go_through_the_fold_kind(tmp_path: Path) -> None:
    ask = "Which NWD Zone holds the largest number of records, and how many records are Maple Row ignoring case?"
    joined = " ".join(" ".join(sheet) for sheet in _sheets(tmp_path, ask))
    assert '"OAK LANE" with 4 records' in joined
    assert 'ignoring letter case: 2, split by spelling as "MAPLE ROW" 1 and "Maple Row" 1' in joined
    kinds = _kinds_of(tmp_path, ask)
    assert "fold" in kinds and "top" not in kinds


# ----- the word list holds single general words, compared in a simple base form (step 2 of the fix)
def _prefix_conds(tmp_path: Path, text: str, **answering: object) -> list[str]:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ("SRC_nwd", "SRC_meta", "SRC_doc"), text, **answering)
    return [cond.text() for part in rec.parts.values() for cond in part.conds if cond.op == "prefix"]


def test_a_plural_matches_a_singular_entry_and_the_other_way_round() -> None:
    assert has_phrase("Which columns does it hold?", ["column"])
    assert has_phrase("Which column does it hold?", ["columns"])
    assert not has_phrase("Which class does it hold?", ["clas"])
    assert not has_phrase("This holds a bus", ["bu"])


def test_a_plural_of_a_word_of_the_list_gets_its_kind(tmp_path: Path) -> None:
    kinds = _kinds_of(tmp_path, "Do the NWD lamps carry timestamps?")
    assert "fields" in kinds
    assert "fields" not in _kinds_of(tmp_path, "How many NWD lamps are there?")


def test_a_prefix_with_the_verb_and_the_link_word_gives_the_condition(tmp_path: Path) -> None:
    assert _prefix_conds(tmp_path, "Count the NWD lamps whose Kind begin with Alloy.") == ['Kind starting with "Alloy"']
    assert _prefix_conds(tmp_path, "Count the NWD lamps whose Kind begins with Alloy.") == ['Kind starting with "Alloy"']


def test_a_prefix_with_the_verb_alone_gives_the_condition(tmp_path: Path) -> None:
    assert _prefix_conds(tmp_path, "Count the NWD lamps with a Kind starting Alloy.") == ['Kind starting with "Alloy"']


def test_only_the_link_word_of_the_setting_may_stand_before_the_prefix(tmp_path: Path) -> None:
    by = {"family_records_prefix_links": ("by",)}
    assert _prefix_conds(tmp_path, "Count the NWD lamps with a Kind starting by Alloy.", **by) == ['Kind starting with "Alloy"']
    assert _prefix_conds(tmp_path, "Count the NWD lamps with a Kind starting with Alloy.", **by) == []
    assert _prefix_conds(tmp_path, "Count the NWD lamps with a Kind starting Alloy.", **by) == ['Kind starting with "Alloy"']


def test_a_date_for_each_lamp_gets_the_metadata_dates_without_a_word_for_metadata(tmp_path: Path) -> None:
    ask = "Does NWD give a date for each lamp?"
    joined = " ".join(_sheets(tmp_path, ask)[0])
    assert "no date field" in joined
    assert "issued 2023-06-15" in joined and "updated 2023-07-20" in joined
    assert joined.index("no date field: no record") < joined.index("gives these dates")
    assert "fields" in _kinds_of(tmp_path, ask)


def test_the_single_word_repeat_gets_the_summary_of_repeats(tmp_path: Path) -> None:
    joined = " ".join(_sheets(tmp_path, "Do any NWD AssetTag values repeat?")[0])
    assert "1 AssetTag values held by two or more records" in joined


def test_the_single_word_repeated_gets_the_summary_of_repeats(tmp_path: Path) -> None:
    # Guard test: "repeated" was a word of the list before too.
    joined = " ".join(_sheets(tmp_path, "How many repeated AssetTag values does NWD have?")[0])
    assert "1 AssetTag values held by two or more records" in joined


def test_locate_is_none_for_an_unknown_source_or_place(tmp_path: Path) -> None:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ("SRC_nwd", "SRC_doc"))
    assert rec.locate(RowRef("SRC_nwd", None, "")) is None
    assert rec.locate(RowRef("SRC_other", None, format_locator(Line(2)))) is None
    assert rec.locate(RowRef("SRC_swd", 3, format_locator(Line(2)))) is None
    assert rec.locate(RowRef("SRC_nwd", 3, "not a locator")) is None
    assert rec.locate(RowRef("SRC_doc", None, format_locator(Line(2)))) is not None


# ----- rules are read with general patterns: a field, an operator and its values (step 3 of the fix)
KSK_ROWS = [
    {"_id": 1, "Load": 14, "Tier": "Gold", "Color": "Red"},
    {"_id": 2, "Load": 10, "Tier": "Gold", "Color": "Blue"},
    {"_id": 3, "Load": 12, "Tier": "Silver", "Color": "Red"},
    {"_id": 4, "Load": "heavy", "Tier": "Gold", "Color": "Red"},
    {"_id": 5, "Load": None, "Tier": "Bronze", "Color": "Green"},
    {"_id": 6, "Load": 20, "Tier": "Bronze", "Color": "Red"},
    {"_id": 7, "Load": 11.5, "Tier": "Silver", "Color": "Blue"},
]
STD_ROWS = [{"_id": 1, "Height": 5, "Material": "Oak"}, {"_id": 2, "Height": 9, "Material": "Pine"}]


def _ksk(text: str, with_stand: bool = False) -> tuple[dict, tuple[str, ...]]:
    files = {"SRC_ksk": ("KSK.json", json.dumps(KSK_ROWS).encode("utf-8")),
             "SRC_pol": ("Policy.md", text.encode("utf-8"))}
    sids = ("SRC_ksk", "SRC_pol")
    if with_stand:
        files["SRC_std"] = ("STD.json", json.dumps(STD_ROWS).encode("utf-8"))
        sids += ("SRC_std",)
    return files, sids


def _rules_of(tmp_path: Path, text: str, with_stand: bool = False, **answering: object) -> list:
    files, sids = _ksk(text, with_stand)
    rec, _ = _recognize(tmp_path, files, sids, **answering)
    return rec.reader.rules


def _count_line(tmp_path: Path, doc: str, ask: str) -> str:
    files, sids = _ksk(doc)
    return " ".join(_sheets(tmp_path, ask, sids, files)[0])


def test_a_rule_with_an_equals_sign_and_a_quoted_list_is_read(tmp_path: Path) -> None:
    doc = "The Alpha rule keeps records with Tier = \"Gold\" or \"Silver\".\n"
    (rule,) = _rules_of(tmp_path, doc)
    assert rule.name == "Alpha"
    assert rule.conds == (Cond("KSK", "Tier", "in", ("Gold", "Silver")),)
    assert "5 of 7 KSK records pass the Alpha rule" in _count_line(tmp_path, doc, "How many KSK rows pass the Alpha rule?")


def test_a_filter_with_numeric_operators_and_a_negated_condition_is_read(tmp_path: Path) -> None:
    doc = "The Beta filter keeps Load at least 11 and Load below 15, excluding Color is \"Blue\".\n"
    (rule,) = _rules_of(tmp_path, doc)
    assert rule.name == "Beta"
    assert rule.conds == (Cond("KSK", "Load", "ge", (11,)), Cond("KSK", "Load", "lt", (15,)),
                          Cond("KSK", "Color", "ne", ("Blue",)))
    assert "2 of 7 KSK records pass the Beta filter" in _count_line(tmp_path, doc, "How many KSK rows pass the Beta filter?")


def test_a_criterion_for_a_name_with_between_and_one_of_is_read(tmp_path: Path) -> None:
    doc = "Criterion for sturdy kiosks: Load between 10 and 12.5; Tier is one of \"Gold\", \"Silver\".\n"
    (rule,) = _rules_of(tmp_path, doc)
    assert rule.name == "sturdy kiosks"
    assert rule.conds == (Cond("KSK", "Load", "between", (10, 12.5)), Cond("KSK", "Tier", "in", ("Gold", "Silver")))
    line = _count_line(tmp_path, doc, "How many KSK rows meet the sturdy kiosks criterion?")
    assert "3 of 7 KSK records pass the sturdy kiosks criterion" in line
    assert "Load between 10 and 12.5" in line


def test_is_not_is_a_not_equal_and_a_list_after_it_is_a_not_in(tmp_path: Path) -> None:
    (single,) = _rules_of(tmp_path, "The Delta rule: Color is not \"Red\".\n")
    assert single.conds == (Cond("KSK", "Color", "ne", ("Red",)),)
    (many,) = _rules_of(tmp_path, "The Echo rule: Color is not \"Red\" or \"Blue\".\n")
    assert many.conds == (Cond("KSK", "Color", "notin", ("Red", "Blue")),)
    assert "3 of 7 KSK records pass the Delta rule" in _count_line(
        tmp_path, "The Delta rule: Color is not \"Red\".\n", "How many KSK rows pass the Delta rule?")


def test_a_negation_word_turns_every_operator_around(tmp_path: Path) -> None:
    doc = ("The Fox rule: not Load at least 13; except Load above 99; without Load at most 1; remove Load below 2; "
           "excludes Tier is \"Gold\"; exclude Tier is one of \"Gold\"; excluding Tier is not \"Gold\"; "
           "not Load between 1 and 2.\n")
    (rule,) = _rules_of(tmp_path, doc)
    assert [(cond.field, cond.op) for cond in rule.conds] == [
        ("Load", "lt"), ("Load", "le"), ("Load", "gt"), ("Load", "ge"), ("Tier", "ne"), ("Tier", "notin"),
        ("Tier", "eq"), ("Load", "notbetween")]
    assert "3 of 7 KSK records pass the Gamma filter" in _count_line(
        tmp_path, "The Gamma filter: Tier is one of \"Gold\", \"Silver\"; not Load at least 13.\n",
        "How many KSK rows pass the Gamma filter?")


def test_a_field_without_an_operator_and_value_is_not_a_condition(tmp_path: Path) -> None:
    (rule,) = _rules_of(tmp_path, "The Zeta rule: Load is mentioned, Color in metres, Tier = \"Gold\".\n")
    assert rule.conds == (Cond("KSK", "Tier", "eq", ("Gold",)),)


def test_a_rule_word_without_a_condition_is_not_a_rule(tmp_path: Path) -> None:
    assert _rules_of(tmp_path, "The Omega screen was reviewed by the staff. Load is a measure.\n") == []
    assert _rules_of(tmp_path, "The Omega rule: Load is mentioned, Tier unknown.\n") == []


def test_a_name_comes_after_a_rule_word_with_of_or_for(tmp_path: Path) -> None:
    (rule,) = _rules_of(tmp_path, "Filter of heavy load: Load > 12.\n")
    assert rule.name == "heavy load" and rule.conds == (Cond("KSK", "Load", "gt", (12,)),)


def test_a_numeric_compare_never_passes_text_null_or_a_bool() -> None:
    for op, values, passing in [("lt", (12,), 11.5), ("le", (12,), 12), ("gt", (12,), 12.5), ("ge", (12,), 12),
                                ("between", (4, 8), 8), ("notbetween", (4, 8), 9)]:
        cond = Cond("T", "Load", op, values)
        assert cond.test({"Load": passing})
        assert not any(cond.test({"Load": other}) for other in ("5", "", None, True))
        assert not cond.test({})
    assert not Cond("T", "Load", "lt", (12,)).test({"Load": 12})
    assert not Cond("T", "Load", "between", (4, 8)).test({"Load": 8.5})


def test_the_new_conditions_read_as_text() -> None:
    assert Cond("T", "Load", "lt", (12,)).text() == "Load < 12"
    assert Cond("T", "Load", "le", (12,)).text() == "Load at most 12"
    assert Cond("T", "Load", "gt", (12,)).text() == "Load > 12"
    assert Cond("T", "Load", "ge", (12,)).text() == "Load at least 12"
    assert Cond("T", "Load", "between", (4, 8)).text() == "Load between 4 and 8"
    assert Cond("T", "Load", "notbetween", (4, 8)).text() == "Load not between 4 and 8"


def test_only_the_conditions_of_the_first_table_are_kept(tmp_path: Path) -> None:
    doc = "The Theta rule: Tier = \"Gold\" and Height at least 5 and Color is \"Red\".\n"
    (rule,) = _rules_of(tmp_path, doc, with_stand=True)
    assert rule.conds == (Cond("KSK", "Tier", "eq", ("Gold",)), Cond("KSK", "Color", "eq", ("Red",)))
    (other,) = _rules_of(tmp_path, "The Theta rule: Height at least 5 and Tier = \"Gold\".\n", with_stand=True)
    assert other.conds == (Cond("STD", "Height", "ge", (5,)),)


def test_the_rule_words_and_operators_of_the_settings_are_used(tmp_path: Path) -> None:
    doc = "The Iota policy: Tier matches \"Gold\".\n"
    assert _rules_of(tmp_path, doc) == []
    custom = {"family_records_rule_words": ("policy",), "family_records_rule_operators": ("eq:matches",)}
    (rule,) = _rules_of(tmp_path, doc, **custom)
    assert rule.name == "Iota" and rule.conds == (Cond("KSK", "Tier", "eq", ("Gold",)),)
    assert _rules_of(tmp_path, "The Kappa policy: Tier is \"Gold\".\n", **custom) == []
    assert _rules_of(tmp_path, "The Kappa rule: Tier matches \"Gold\".\n", **custom) == []


def test_operators_with_a_leading_is_and_not_in_are_read(tmp_path: Path) -> None:
    doc = "The Lambda rule: Load is at least 12; Color not in \"Red\", \"Blue\"; Load is below 30.\n"
    (rule,) = _rules_of(tmp_path, doc)
    assert rule.conds == (Cond("KSK", "Load", "ge", (12,)), Cond("KSK", "Color", "notin", ("Red", "Blue")),
                          Cond("KSK", "Load", "lt", (30,)))
    (between,) = _rules_of(tmp_path, "The Mu rule: Load is between 10 and 12; Tier is not one of \"Gold\", \"Silver\".\n")
    assert between.conds == (Cond("KSK", "Load", "between", (10, 12)), Cond("KSK", "Tier", "notin", ("Gold", "Silver")))


def test_the_sentence_names_the_rule_word_the_document_used(tmp_path: Path) -> None:
    doc = "The Nu screen keeps Tier = \"Gold\".\n"
    (rule,) = _rules_of(tmp_path, doc)
    assert rule.word == "screen"
    line = _count_line(tmp_path, doc, "How many KSK rows pass the Nu screen?")
    assert "3 of 7 KSK records pass the Nu screen (" in line and "Nu rule" not in line


# ----- limits and words are settings with the old values as defaults (step 4 of the fix)
def _all_sentences(tmp_path: Path, text: str, **answering: object) -> str:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ("SRC_nwd", "SRC_meta", "SRC_doc"), text, **answering)
    return " ".join(item.sentence for item in rec.facts(None))


def test_the_number_of_banded_fields_with_facts_is_a_setting(tmp_path: Path) -> None:
    ask = "Give the lower edge mean of the NWD Span and Elevation bands."
    both = _all_sentences(tmp_path, ask)
    assert "lower edges of the Span bands" in both and "lower edges of the Elevation bands" in both
    one = _all_sentences(tmp_path / "second", ask, family_records_band_fields=1)
    assert "lower edges of the Span bands" in one and "lower edges of the Elevation bands" not in one


def test_the_window_after_a_prefix_for_the_space_word_is_a_setting(tmp_path: Path) -> None:
    ask = "Select entries where Kind starts with Alloy then a space; state the total count."
    assert _prefix_conds(tmp_path, ask) == ['Kind starting with "Alloy "']
    assert _prefix_conds(tmp_path, ask, family_records_prefix_window_chars=5) == ['Kind starting with "Alloy"']


def test_the_depth_of_the_metadata_dates_is_a_setting(tmp_path: Path) -> None:
    ask = "What dates does the portal metadata of NWD give?"
    assert "issued 2023-06-15" in _all_sentences(tmp_path, ask)
    assert "gives these dates" not in _all_sentences(tmp_path / "second", ask, family_records_meta_depth=1)


def test_the_records_checked_for_flat_objects_are_a_setting(tmp_path: Path) -> None:
    mixed = [{"a": 1}, {"a": 2}, {"a": {"n": 1}}]
    files = {"SRC_mix": ("MIX.json", json.dumps(mixed).encode("utf-8"))}
    assert _refused(tmp_path, files, ("SRC_mix",)) == "records_other_files"
    rec, _ = _recognize(tmp_path / "second", files, ("SRC_mix",), family_records_flat_check_records=2)
    assert rec.files.table("MIX") is not None


def test_the_words_between_a_numeric_field_and_its_number_are_a_setting(tmp_path: Path) -> None:
    ask = "How many SWD records have Code number 11?"
    rec, _ = _recognize(tmp_path, SYNTH_FILES | {"SRC_swd": ("SWD.json", json.dumps(SWD_ROWS).encode("utf-8"))},
                        ("SRC_swd",), ask)
    assert [cond.text() for part in rec.parts.values() for cond in part.conds] == []
    rec, _ = _recognize(tmp_path / "second", SYNTH_FILES | {"SRC_swd": ("SWD.json", json.dumps(SWD_ROWS).encode("utf-8"))},
                        ("SRC_swd",), ask, family_records_number_links=("number",))
    assert [cond.text() for part in rec.parts.values() for cond in part.conds] == ["Code = 11"]


def test_the_defaults_of_the_record_limits_are_the_values_they_replaced(tmp_path: Path) -> None:
    # Guard test: a name of 3 characters and a code of 4 are read as before.
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ("SRC_nwd",), "How many NWD entries carry AssetTag X000Z?")
    assert [cond.text() for part in rec.parts.values() for cond in part.conds] == ['AssetTag = "X000Z"']


# ----- the docs kind gives sentences related to the part: anchors, other files, lists of columns (step 5 of the fix)
def _docs_facts(tmp_path: Path, handbook: str, ask: str, meta: bool = False, **answering: object) -> list[str]:
    files = {"SRC_nwd": SYNTH_FILES["SRC_nwd"], "SRC_doc": ("Handbook.md", handbook.encode("utf-8"))}
    ids = ("SRC_nwd", "SRC_doc")
    if meta:
        files["SRC_meta"] = SYNTH_FILES["SRC_meta"]
        ids += ("SRC_meta",)
    # these tests read the sentences of the documents, not the acceptance of the question: the rule is switched off
    with patch("genai_skopje.records.provider._uncovered_part", return_value=None):
        rec, _ = _recognize(tmp_path, files, ids, ask, **answering)
    return [fact.sentence for fact in rec.facts_of.of("docs", next(iter(rec.parts.values())))]


def test_a_sentence_naming_another_file_is_not_given_but_one_naming_an_own_file_is(tmp_path: Path) -> None:
    ask = "Which Zone has the most NWD lamp posts?"
    other = "Repaint prices for every Zone are kept in repaint-costs.csv by the finance team."
    assert _docs_facts(tmp_path, other, ask) == []
    own = "Repaint prices for every Zone are kept in NWD.json by the finance team."
    assert _docs_facts(tmp_path / "second", own, ask) == [f'The document Handbook says: "{own}"']


def test_a_sentence_listing_many_field_names_gets_no_field_weight(tmp_path: Path) -> None:
    ask = "What do Grade, Zone and Elevation hold in NWD?"
    handbook = "A blank Elevation means nobody recorded it, so it must never be read as zero height.\n"
    found = _docs_facts(tmp_path, handbook, ask, meta=True)
    assert len(found) == 1 and found[0].startswith("The document Handbook says")
    raised = _docs_facts(tmp_path / "second", handbook, ask, meta=True, family_records_docs_list_fields=10)
    assert raised[0].startswith("The metadata says") and len(raised) == 2


def test_two_ordinary_shared_words_are_not_enough(tmp_path: Path) -> None:
    handbook = "Lamp posts stand beside streets in every district.\n"
    assert _docs_facts(tmp_path, handbook, "Which lamp posts stand beside streets?") == []


def test_one_asked_word_is_enough(tmp_path: Path) -> None:
    handbook = "Percentage figures are rounded to two decimals.\n"
    found = _docs_facts(tmp_path, handbook, "Give the percentage of lamp posts that are tall.")
    assert found == [f'The document Handbook says: "{handbook.strip()}"']


def test_a_value_is_an_anchor_only_as_a_whole_phrase(tmp_path: Path) -> None:
    ask = "How many NWD records have Kind Cast Iron?"
    partial = "Iron gates are stored beside the depot.\n"
    assert _docs_facts(tmp_path, partial, ask) == []
    whole = "Cast Iron poles are heavy to move.\n"
    assert _docs_facts(tmp_path / "second", whole, ask) == [f'The document Handbook says: "{whole.strip()}"']


def test_the_head_of_a_value_before_a_note_in_brackets_is_an_anchor(tmp_path: Path) -> None:
    ask = "How many NWD records have Maturity Aged (Late service)?"
    assert _docs_facts(tmp_path, "Late arrivals are logged each week.\n", ask) == []
    head = "Aged poles are repainted every spring.\n"
    assert _docs_facts(tmp_path / "second", head, ask) == [f'The document Handbook says: "{head.strip()}"']


def test_the_table_name_alone_is_not_an_anchor_but_it_still_scores(tmp_path: Path) -> None:
    ask = "How many NWD records have Kind Cast Iron?"
    assert _docs_facts(tmp_path, "The NWD depot opens early in spring.\n", ask) == []
    handbook = "The NWD depot stores Cast Iron poles.\nCast Iron poles are heavy to move.\n"
    found = _docs_facts(tmp_path / "second", handbook, ask)
    assert [item.split('"')[1] for item in found] == ["The NWD depot stores Cast Iron poles.",
                                                     "Cast Iron poles are heavy to move."]


def test_a_refer_word_is_not_an_anchor_but_an_asked_word_is(tmp_path: Path) -> None:
    ask = "Give the percentage of such lamp posts."
    assert _docs_facts(tmp_path, "Such depots close early in winter.\n", ask) == []
    handbook = "Percentage figures are rounded to two decimals.\n"
    assert _docs_facts(tmp_path / "second", handbook, ask) == [f'The document Handbook says: "{handbook.strip()}"']


def test_the_anchor_weights_decide_the_order(tmp_path: Path) -> None:
    handbook = "Zone labels are typed by hand.\nBroken pieces were poured before 1970.\n"
    ask = "How many NWD records have Grade Broken in Zone?"
    by_field = _docs_facts(tmp_path, handbook, ask)
    assert [item.split('"')[1] for item in by_field] == ["Zone labels are typed by hand.",
                                                         "Broken pieces were poured before 1970."]
    by_value = _docs_facts(tmp_path / "second", handbook, ask,
                           family_records_docs_anchor_weights=("field:2.0", "value:3.0", "asked:1.5", "table:1.0"))
    assert [item.split('"')[1] for item in by_value] == ["Broken pieces were poured before 1970.",
                                                         "Zone labels are typed by hand."]


# ----- the key values of a fact (1.12.2026): the main fact of every computed kind carries the values the part asks for
ALL_SIDS = ("SRC_nwd", "SRC_swd", "SRC_meta", "SRC_doc")
BAND_ASK = ("For NWD rows carrying an Elevation band, what are the usable count and lower-edge mean? Do those bands "
            "have an upper limit?")
KEY_CASES = [
    ("rows", "What is the number of NWD rows?", 0, "10"),
    ("value", "Report the count of NWD items graded Worn plus percentages over total rows and over recorded Grade "
              "entries.", 0, "50.00%"),
    ("missing", "What count of entries has null Zone?", 0, "10.00%"),
    ("distinct", "State the distinct non-null values of NWD Kind.", 0, "5"),
    ("distinct", "What are total NWD entries, unique AssetTag strings, and repeated AssetTag counts? What count would "
                 "deduplication remove?", 1, "1"),
    ("fold", "Which NWD Zone holds the largest number of records after case normalisation? Why does OAK LANE give "
             "less?", 0, "OAK LANE"),
    ("fold", "Counting Maple Row without case sensitivity, what is the combined total across its spellings?", 0, "2"),
    ("rule", "How many NWD entries satisfy the Priority filter? Which portion of those carries nonblank Zone "
             "values?", 0, "3"),
    ("rule", "How many NWD entries satisfy the Priority filter? Which portion of those carries nonblank Zone "
             "values?", 1, "3"),
    ("cross", "How many NWD entries carry Empty Socket? Among those, are any marked Sound?", 1, "1"),
    ("cross", "Select entries where Kind starts with Alloy then a space; state total count, Worn count, and Worn "
              "share.", 0, "3"),
    ("bands", BAND_ASK, 0, "8"),
    ("bands", "Take a circular footprint whose diameter falls in NWD Span 4-8m. Give the area interval and matching "
              "count.", 0, "12.57"),
    # The list of fields comes first, so its keys are the first fields when the table has no coordinate or date field.
    ("fields", "Are coordinates or longitude fields present in NWD? What count of entries has null Zone?", 0, "_id"),
    ("profile", "What are the counts for SWD Maturity code 0 and NWD Recent (Under 3 years)? Can we compare them?", 1,
     "3"),
]
DATE_ASK = "Does NWD store an individual survey date per item? Might the portal updated timestamp replace it?"


def _keyed(tmp_path: Path, kind: str, text: str, index: int):
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, text)
    part = list(rec.parts)[index]
    assert kind in rec.parts[part].kinds, (kind, rec.parts[part].kinds)
    return rec.facts_for(kind, part, None, 10)


@pytest.mark.parametrize(("kind", "text", "index", "wanted"), KEY_CASES)
def test_the_main_fact_of_every_computed_kind_has_keys_each_written_in_its_sentence(
        tmp_path: Path, kind: str, text: str, index: int, wanted: str) -> None:
    facts = _keyed(tmp_path, kind, text, index)
    assert facts, kind
    main = facts[0]
    assert 1 <= len(main.keys) <= 4 and all(key in main.sentence for key in main.keys), (main.keys, main.sentence)
    assert any(wanted in key for key in main.keys), (main.keys, main.sentence)


def test_the_keys_of_the_row_count_value_and_ranking_are_the_numbers_asked(tmp_path: Path) -> None:
    assert _keyed(tmp_path, "rows", "What is the number of NWD rows?", 0)[0].keys == ("10",)
    value = _keyed(tmp_path, "value", KEY_CASES[1][1], 0)
    assert value[0].keys == ("5", "50.00%") and value[1].keys == ("9", "55.56%")
    fold = _keyed(tmp_path, "fold", KEY_CASES[5][1], 0)[0]
    assert fold.keys == ("OAK LANE", "4")


def test_the_keys_of_a_bands_fact_say_an_open_band_in_the_words_of_its_sentence(tmp_path: Path) -> None:
    first = {fact.name: fact for fact in _keyed(tmp_path, "bands", BAND_ASK, 0)}
    assert first["NWD records with a Elevation band"].keys == ("8",)
    assert first["mean of the Elevation band lower edges in NWD"].keys == ("9.00",)
    second = {fact.name: fact for fact in _keyed(tmp_path, "bands", BAND_ASK, 1)}
    assert second["open Elevation bands in NWD"].keys == ("no upper edge",)


def test_the_keys_of_the_fields_kind_say_none_in_the_words_of_the_sentence_and_list_the_dates(tmp_path: Path) -> None:
    facts = {fact.name: fact for fact in _keyed(tmp_path, "fields", DATE_ASK, 0)}
    assert facts["coordinate fields of NWD"].keys == ()
    assert facts["date fields of NWD"].keys == ("no date field",)
    coordinates = {fact.name: fact for fact in _keyed(tmp_path, "fields", "Does NWD have coordinates or a longitude?", 0)}
    assert coordinates["coordinate fields of NWD"].keys == ("no coordinate field",)
    dates = [fact for fact in _keyed(tmp_path, "fields", DATE_ASK, 1) if fact.name.startswith("dates of the metadata")]
    assert dates[0].keys == ("2023-06-15", "2023-07-20")


def _fields_keys(tmp_path: Path, text: str) -> dict[str, tuple[str, ...]]:
    return {fact.name: fact.keys for fact in _keyed(tmp_path, "fields", text, 0)}


def test_only_the_date_facts_carry_keys_when_the_part_asks_for_a_date_column(tmp_path: Path) -> None:
    keys = _fields_keys(tmp_path, "Does SWD store an individual survey date per item?")
    assert keys["date fields of SWD"] == ("no date field",)
    assert keys["coordinate fields of SWD"] == () and keys["fields of SWD"] == ()
    first_keyed = next(name for name, found in keys.items() if found)
    assert first_keyed == "date fields of SWD"


def test_only_the_coordinate_fact_carries_keys_when_the_part_asks_about_coordinates(tmp_path: Path) -> None:
    keys = _fields_keys(tmp_path, "Does SWD have coordinates or a longitude?")
    assert keys["coordinate fields of SWD"] == ("no coordinate field",)
    assert keys["date fields of SWD"] == () and keys["fields of SWD"] == ()


def test_docs_facts_have_no_keys(tmp_path: Path) -> None:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, "How is a blank Elevation read?")
    part = rec.parts[next(iter(rec.parts))]
    facts = rec.facts_of.of("docs", part)
    assert facts and all(fact.keys == () for fact in facts)


@pytest.mark.parametrize("text", [case[1] for case in KEY_CASES] + [DATE_ASK, RANKING, AREA_ASK])
def test_every_key_of_every_fact_of_a_sample_question_is_written_in_its_sentence(tmp_path: Path, text: str) -> None:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, text)
    found = rec.facts(None)
    assert found
    assert any(fact.keys for fact in found)
    assert all(len(fact.keys) <= 4 and all(key in fact.sentence for key in fact.keys) for fact in found)


# ----- a part is taken only when a fact computes the quantity it asks for (1.12.2026)
MEASURE_REFUSED = [
    "Give the mean Elevation of the SWD poles labelled Steel Pole.",
    "How many SWD records have a nonblank Label after trimming, and what share of the whole table does that make?",
    "How many SWD records are zero-valued in Elevation, and how many are not Steel Pole?",
    "Remove Steel Pole from Label and give the records left.",
]
MEASURE_TAKEN = [
    BAND_ASK,
    "Report the count of NWD items graded Worn plus percentages over total rows and over recorded Grade entries.",
    "How many SWD records have Elevation 0, and what is the count of Steel Pole?",
    "How many NWD entries are left after the Priority filter?",
]


@pytest.mark.parametrize("text", MEASURE_REFUSED)
def test_a_part_asking_a_quantity_no_fact_computes_is_not_taken(tmp_path: Path, text: str) -> None:
    with pytest.raises(NotRecognized):
        _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, text)


@pytest.mark.parametrize("text", MEASURE_TAKEN)
def test_a_part_asking_a_quantity_a_fact_computes_is_taken(tmp_path: Path, text: str) -> None:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, text)
    assert rec.parts


def test_a_yes_no_sentence_with_a_measure_word_does_not_refuse_a_computed_part(tmp_path: Path) -> None:
    ask = COMPUTED_PART + " Would it make sense to take the mean of those Label values?"
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, ask)
    assert rec.parts


def test_a_measure_in_a_sentence_that_is_not_yes_no_is_read(tmp_path: Path) -> None:
    with pytest.raises(NotRecognized):
        _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, COMPUTED_PART + " Give the average of those labels.")


def test_the_yes_no_words_are_a_setting(tmp_path: Path) -> None:
    ask = COMPUTED_PART + " Would it make sense to take the mean of those Label values?"
    with pytest.raises(NotRecognized):
        _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, ask, family_records_yes_no_words=())


# ----- three more shapes no kind computes: a compare symbol with no condition, an extreme of a number, joint missing
SHAPE_REFUSED = [
    "Count the SWD rows where Elevation>0 and those where Maturity>0. Give both counts.",
    "How many SWD records have Maturity >= 1?",
    "For the SWD records at the maximum Elevation, which Label is present?",
    "Among NWD rows with blank Zone, how many also have blank Elevation? Give both counts.",
]
SHAPE_TAKEN = [
    "How many SWD records have Elevation 0?",
    "Which NWD Zone holds the largest number of records?",
    "How many NWD rows have blank Zone?",
]


@pytest.mark.parametrize("text", SHAPE_REFUSED)
def test_a_part_with_a_shape_no_kind_computes_is_not_taken(tmp_path: Path, text: str) -> None:
    with pytest.raises(NotRecognized):
        _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, text)


@pytest.mark.parametrize("text", SHAPE_TAKEN)
def test_a_part_with_a_shape_a_kind_computes_is_taken(tmp_path: Path, text: str) -> None:
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, text)
    assert rec.parts


def test_a_comparison_in_a_yes_no_sentence_is_read(tmp_path: Path) -> None:
    # the old case "Is Elevation>0 for every pole ..." (a yes/no sentence that must not refuse) is removed: the
    # measure-words intent stays covered by the "Would it make sense to take the mean ..." test above
    ask = "Do Elevation>0 and Maturity>0 keep different numbers of SWD rows? Give both counts."
    with pytest.raises(NotRecognized):
        _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, ask)


def test_the_compare_symbols_are_a_setting(tmp_path: Path) -> None:
    ask = "How many SWD records have Maturity >= 1?"
    rec, _ = _recognize(tmp_path, SYNTH_FILES, ALL_SIDS, ask, family_records_compare_symbols=())
    assert rec.parts
