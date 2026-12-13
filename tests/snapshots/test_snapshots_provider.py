"""The snapshots provider: recognition, the kinds it is sure of for a part, the places of the evidence, and the flag, on
invented data."""

from dataclasses import asdict
from pathlib import Path

import pytest

from answering.answerfixtures import run_settings
from snapshots.snapfixtures import recognize
from genai_skopje.answering.config import families_on, load_answering_settings, load_run_settings
from genai_skopje.families.provider import NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.snapshots.provider import (KIND_IDS, MISSING_YEAR, MODE_KIND, MODES, NO_SNAPSHOTS, NO_SURE_KIND,
                                              TOO_MANY_ROWS, UNREADABLE_SOURCE, SnapshotsProvider)

TABLES = ("S31", "S33", "S35", "D2")
WITH_EPOCH = ("S31", "S33", "S35", "D")
WIDE = ("W", "D2")


def code_of(tmp_path: Path, text: str, ids: tuple[str, ...], files: dict | None = None) -> str:
    with pytest.raises(NotRecognized) as raised:
        recognize(tmp_path, text, ids, files)
    return raised.value.code


# Recognition.

def test_snapshots_with_one_set_of_columns_and_distinct_years_are_recognised(tmp_path: Path) -> None:
    rec, _ = recognize(tmp_path, "Count rows per snapshot.", TABLES)
    assert rec is not None and "blank cell is empty" in rec.notes


def test_a_wide_table_with_year_columns_is_recognised_alone(tmp_path: Path) -> None:
    rec, _ = recognize(tmp_path, "Fill count of 2031?", ("W",))
    assert rec is not None


def test_one_table_is_not_enough(tmp_path: Path) -> None:
    assert code_of(tmp_path, "Count the rows.", ("S31", "D2")) == NO_SNAPSHOTS


def test_a_csv_and_a_geojson_file_of_the_same_year_are_one_snapshot(tmp_path: Path) -> None:
    assert code_of(tmp_path, "Count the rows.", ("S33", "G33")) == NO_SNAPSHOTS


def test_tables_with_other_columns_are_not_snapshots_of_each_other(tmp_path: Path) -> None:
    files = {"A": ("a-2031.csv", "Code,Place,Grade\n1,North Depot,B1\n2,Mill Court,C1\n"),
             "B": ("b-2033.csv", "Code,Site,Grade\n1,North Depot,B1\n2,Mill Court,C1\n")}
    assert code_of(tmp_path, "Count the rows.", ("A", "B"), files) == NO_SNAPSHOTS


def test_a_table_without_a_column_of_unique_names_is_not_a_snapshot(tmp_path: Path) -> None:
    files = {"A": ("a-2031.csv", "Code,Place\n1,North Depot\n2,North Depot\n"),
             "B": ("b-2033.csv", "Code,Place\n1,North Depot\n2,Mill Court\n")}
    assert code_of(tmp_path, "Count the rows.", ("A", "B"), files) == NO_SNAPSHOTS


def test_a_file_name_without_a_year_gives_no_snapshot(tmp_path: Path) -> None:
    files = {"A": ("first.csv", "Code,Place\n1,North Depot\n2,Mill Court\n"),
             "B": ("second.csv", "Code,Place\n1,North Depot\n2,Mill Court\n")}
    assert code_of(tmp_path, "Count the rows.", ("A", "B"), files) == NO_SNAPSHOTS


def test_a_table_with_one_year_column_is_not_a_wide_table(tmp_path: Path) -> None:
    files = {"A": ("w.csv", ",2031,note\nMon,1,x\nTue,2,y\n")}
    assert code_of(tmp_path, "Fill count of 2031?", ("A",), files) == NO_SNAPSHOTS


def test_snapshots_are_not_recognised_when_no_part_gets_a_sure_kind(tmp_path: Path) -> None:
    assert code_of(tmp_path, "Is the weather nice today?", TABLES) == NO_SURE_KIND


def test_a_question_without_files_of_the_family_is_not_recognised(tmp_path: Path) -> None:
    assert code_of(tmp_path, "Count the rows.", ("D", "D2")) == NO_SNAPSHOTS


def test_corrupt_csv_deep_json_and_out_of_range_serial_give_not_recognized(tmp_path: Path) -> None:
    import csv
    from snapshots.snapfixtures import FILES
    overlong = {"A": ("a-2031.csv", "Code,Place\n1," + "x" * (csv.field_size_limit() + 5) + "\n"),
                "B": ("b-2033.csv", "Code,Place\n1,North Depot\n")}
    assert code_of(tmp_path, "Count the rows.", ("A", "B"), overlong) == UNREADABLE_SOURCE
    nested = {"G": ("layer-2031.geojson", "[" * 2000 + "]" * 2000)}
    assert code_of(tmp_path, "Count the features.", ("G",), nested) == UNREADABLE_SOURCE
    huge = "999999999999"
    altered = FILES | {"S33": ("grid-2033.csv", FILES["S33"][1].replace("20500", huge))}
    assert code_of(tmp_path, f"Turn {huge} under Renewal into a date.", WITH_EPOCH, altered) == NO_SURE_KIND


def test_three_snapshots_with_one_damaged_never_recognise_partial_group(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import csv
    import hashlib
    from genai_skopje.dataset import Source
    from genai_skopje.snapshots import read as snap_read
    from snapshots.snapfixtures import CSV_2031, CSV_2033, CSV_2035, FILES, HEADER, build, question

    prompts = [
        "Report the difference for North Depot between 2031 and 2033 in Band.",
        "Count rows per snapshot and how large is the common cohort?",
    ]

    # 1. Empty snapshot file (3 snapshots: 2031, 2033 empty, 2035).
    empty_files = FILES | {"S33": ("grid-2033.csv", "")}
    for text in prompts:
        assert code_of(tmp_path / "empty", text, TABLES, empty_files) == UNREADABLE_SOURCE

    # 2. Header-only snapshot file.
    header_only = FILES | {"S33": ("grid-2033.csv", HEADER + "\n")}
    for text in prompts:
        assert code_of(tmp_path / "header_only", text, TABLES, header_only) == UNREADABLE_SOURCE

    # 3. Truncated CSV (unclosed quote mid-row) and truncated GeoJSON.
    truncated_csv = FILES | {"S33": ("grid-2033.csv", f'{HEADER}\n10,"North Depot,B2,1000\n')}
    for text in prompts:
        assert code_of(tmp_path / "trunc_csv", text, TABLES, truncated_csv) == UNREADABLE_SOURCE
    truncated_geo = FILES | {"G35": ("grid-2035.geojson", '{"type":"FeatureCollection","features":[')}
    assert code_of(tmp_path / "trunc_geo", "Count rows per snapshot.", ("S31", "S33", "G35"),
                   truncated_geo) == UNREADABLE_SOURCE

    # 4. Bad UTF-8 bytes in one of three snapshots.
    utf8_dir = tmp_path / "bad_utf8"
    utf8_sources = build(utf8_dir, {"S31": ("grid-2031.csv", CSV_2031), "S35": ("grid-2035.csv", CSV_2035)})
    bad_bytes = b"\xff\xfe\x80\x81"
    bad_rel = "sources/S33__grid-2033.csv"
    (utf8_dir / bad_rel).write_bytes(bad_bytes)
    utf8_sources["S33"] = Source("S33", bad_rel, "Test", "grid-2033.csv", "p", "l", len(bad_bytes),
                                 hashlib.sha256(bad_bytes).hexdigest())
    for text in prompts:
        with pytest.raises(NotRecognized) as raised:
            SnapshotsProvider().recognize(question(text, ("S31", "S33", "S35")), utf8_sources, utf8_dir, (),
                                          run_settings(family_snapshots=True))
        assert raised.value.code == UNREADABLE_SOURCE

    # 5. Bad SHA-256 on disk in one of three snapshots.
    sha_dir = tmp_path / "bad_sha"
    sha_sources = build(sha_dir, {"S31": ("grid-2031.csv", CSV_2031), "S33": ("grid-2033.csv", CSV_2033),
                                  "S35": ("grid-2035.csv", CSV_2035)})
    (sha_dir / sha_sources["S33"].file).write_bytes(b"x" * sha_sources["S33"].bytes)
    for text in prompts:
        with pytest.raises(NotRecognized) as raised:
            SnapshotsProvider().recognize(question(text, ("S31", "S33", "S35")), sha_sources, sha_dir, (),
                                          run_settings(family_snapshots=True))
        assert raised.value.code == UNREADABLE_SOURCE

    # 6. Overlong CSV cell (csv.Error) in one of three snapshots.
    overlong_cell = FILES | {"S33": ("grid-2033.csv",
                                     f"{HEADER}\n10,North Depot,B2,1000,55,110,190,20500,"
                                     + "z" * (csv.field_size_limit() + 10) + "\n")}
    for text in prompts:
        assert code_of(tmp_path / "overlong_cell", text, TABLES, overlong_cell) == UNREADABLE_SOURCE

    # 7. Over byte limit (MAX_FILE_BYTES) in one of three snapshots.
    big_csv = CSV_2033 + ("15,Extra Site,B2,1000,55,110,190,20500,B2\n" * 10)
    over_bytes = FILES | {"S33": ("grid-2033.csv", big_csv)}
    with monkeypatch.context() as mp:
        mp.setattr(snap_read, "MAX_FILE_BYTES", max(len(CSV_2031.encode()), len(CSV_2035.encode())) + 10)
        for text in prompts:
            assert code_of(tmp_path / "over_bytes", text, TABLES, over_bytes) == UNREADABLE_SOURCE

    # 8. Over row limit (MAX_ROWS) in one of three snapshots.
    with monkeypatch.context() as mp:
        mp.setattr(snap_read, "MAX_ROWS", 4)  # S31 and S33 have 4 rows (ok); S35 has 5 rows (over limit).
        for text in prompts:
            assert code_of(tmp_path / "over_rows", text, TABLES) == TOO_MANY_ROWS


def test_question_naming_a_missing_snapshot_year_raises_not_recognized(tmp_path: Path) -> None:
    # Only 2031 and 2035 supplied, question asks about 2031 vs 2033 -> must NOT substitute 2031 vs 2035.
    assert code_of(tmp_path, "Report the difference for North Depot between 2031 and 2033 in Band.",
                   ("S31", "S35", "D2")) == MISSING_YEAR
    # All three supplied (2031, 2033, 2035), question names 2034 -> NotRecognized.
    assert code_of(tmp_path, "Show Band for Harbour Hall in 2034.", TABLES) == MISSING_YEAR
    # Wide table (2031, 2033), question names 2034 -> NotRecognized.
    assert code_of(tmp_path, "Fill count of 2034?", WIDE) == MISSING_YEAR


def test_a_table_exceeding_the_row_limit_is_not_recognised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.snapshots import read as snap_read
    monkeypatch.setattr(snap_read, "MAX_ROWS", 3)
    # Wide table has 5 rows (exceeds limit 3): refused rather than silently truncated.
    assert code_of(tmp_path, "Fill count of 2031?", WIDE) == TOO_MANY_ROWS
    # Snapshot group has 4+ rows: refused rather than silently truncated.
    assert code_of(tmp_path, "Count rows per snapshot.", TABLES) == TOO_MANY_ROWS
    # GeoJSON with 4 features (> 3): refused rather than silently truncated.
    assert code_of(tmp_path, "Count the features.", ("G33", "GA")) == TOO_MANY_ROWS


# The kinds a part is sure of: two different shapes of question for each kind.

SURE = [
    ("record", "Show Fuel and Band for Mill Court, 2031.", TABLES),
    ("record", "Which Ref is Quay Annex under, every snapshot?", TABLES),
    ("change", "How has Mill Court moved from 2031 to 2035?", TABLES),
    ("change", "Difference for Dock Shed between 2033 and 2035.", TABLES),
    ("proxy", "Annualised Fuel plus Lighting proxy for Dock Shed in 2033.", TABLES),
    ("proxy", "Annual proxy from Fuel, Mill Court.", TABLES),
    ("rank", "Which site is highest in Fuel in 2035?", TABLES),
    ("rank", "Which has the smallest annualised Lighting amount, at 5%?", TABLES),
    ("cohort", "Count rows per snapshot.", TABLES),
    ("cohort", "How large is the common cohort?", TABLES),
    ("aggregate", "Mean Lighting for 2031.", TABLES),
    ("aggregate", "Sum of the Fuel proxy for 2035 and 2031.", TABLES),
    ("blank", "Count the sites whose Zone code cell is empty.", TABLES),
    ("blank", "Zone code missing for which sites?", TABLES),
    ("column", "Add the 2031 column.", WIDE),
    ("column", "Fill count of 2033?", WIDE),
    ("peak", "Which row is largest in 2031?", WIDE),
    ("peak", "Smallest cell in 2033?", WIDE),
    ("range", "Add Mon through Tue for 2031.", WIDE),
    ("range", "Tue to Thu sum for 2033.", WIDE),
    ("geometry", "Map readiness of the supplied layers.", ("GA", "GB")),
    ("geometry", "Count the features.", ("GA", "GB")),
    ("units", "Which unit does Fuel use?", TABLES),
    ("units", "Which unit do the 2031 values have?", WIDE),
    ("serial_date", "What date is the Renewal value 21000 of 2035?", WITH_EPOCH),
    ("serial_date", "Turn 20000 under Renewal into a date.", WITH_EPOCH),
]


@pytest.mark.parametrize(("mode", "text", "ids"), SURE)
def test_the_mode_and_the_kind_are_chosen_in_the_program_from_the_entities_and_the_general_words(
        tmp_path: Path, mode: str, text: str, ids: tuple[str, ...]) -> None:
    rec, _ = recognize(tmp_path, text, ids)
    assert rec.select(rec.signals(text))[0] == mode
    assert rec.sure_kinds(text)[0] == MODE_KIND[mode]


def test_the_menu_has_six_kinds_and_every_kind_is_the_kind_of_modes_with_two_shapes_of_question() -> None:
    assert len(KIND_IDS) == len(set(KIND_IDS)) == 6
    assert {mode for mode, _, _ in SURE} == set(MODES)
    shapes = {kind: sum(1 for mode, _, _ in SURE if MODE_KIND[mode] == kind) for kind in KIND_IDS}
    assert all(count >= 2 for count in shapes.values())


def test_a_unit_symbol_after_a_number_or_a_unit_word_makes_a_part_about_units(tmp_path: Path) -> None:
    rec, _ = recognize(tmp_path, "Is 5 kg of Fuel the same as 5 t?", TABLES)
    assert rec.sure_kinds("Is 5 kg of Fuel the same as 5 t?") == ["column_meaning"]


def test_a_part_without_words_of_its_own_takes_the_kinds_of_the_whole_question(tmp_path: Path) -> None:
    text = "Empty Zone code rows in 2033. Explain why."
    rec, _ = recognize(tmp_path, text, TABLES)
    assert rec.sure_kinds("Explain why.") == ["blank"]


def test_a_part_with_a_word_of_its_own_does_not_take_the_words_of_the_whole(tmp_path: Path) -> None:
    text = "Which unit applies to 2031? Count the rows."
    rec, _ = recognize(tmp_path, text, WIDE)
    assert rec.sure_kinds("Which unit applies to 2031?") == ["column_meaning"]


def test_an_entity_makes_the_kind_a_record_even_with_a_blank_word(tmp_path: Path) -> None:
    text = "Is Zone code empty for Quay Annex?"
    rec, _ = recognize(tmp_path, text, TABLES)
    assert rec.sure_kinds(text) == ["entity"]


def test_a_part_that_says_nothing_the_family_knows_gets_the_kinds_of_the_whole_question(tmp_path: Path) -> None:
    rec, _ = recognize(tmp_path, "Count the rows. Is the weather nice?", TABLES)
    assert rec.sure_kinds("Is the weather nice?") == ["rows"]
    assert rec.sure_kinds("Hello.") == ["rows"]


# Where a fact comes from.

def locate(rec, sources, file: str, row: int | None = None):
    found = rec.locate(RowRef(file, row))
    assert found is not None
    source, text = found
    assert source is sources[file]
    return text


def test_a_csv_row_is_a_data_record_and_the_whole_file_is_its_header(tmp_path: Path) -> None:
    rec, sources = recognize(tmp_path, "Count the rows.", TABLES)
    assert locate(rec, sources, "S33", 2) == "row 2"
    assert locate(rec, sources, "S33") == "header"


def test_a_geojson_feature_is_counted_from_one_and_the_whole_file_is_the_top_level(tmp_path: Path) -> None:
    ids = ("S31", "S33", "G33", "GA", "D")
    rec, sources = recognize(tmp_path, "Count the rows.", ids)
    assert locate(rec, sources, "G33", 3) == "feature 3"
    assert locate(rec, sources, "GA") == "top level"


def test_a_line_of_a_document_and_a_row_of_a_wide_table(tmp_path: Path) -> None:
    rec, sources = recognize(tmp_path, "Fill count of 2031?", ("W", "D"))
    assert locate(rec, sources, "D", 3) == "line 3"
    assert locate(rec, sources, "W", 4) == "row 4"


def test_a_file_that_is_not_one_of_the_question_has_no_place(tmp_path: Path) -> None:
    rec, _ = recognize(tmp_path, "Count the rows.", TABLES)
    assert rec.locate(RowRef("nothing", 1)) is None


def test_every_ref_of_every_fact_has_a_place(tmp_path: Path) -> None:
    cases = [
        ("Show Band for North Depot, every snapshot.", TABLES, ("entity",)),
        ("Count the rows. Difference of Band for Mill Court between 2031 and 2035.", TABLES,
         ("entity", "rows", "blank")),
        ("Units of Fuel, the Carbon score, and Plan area?", TABLES, ("column_meaning",)),
        ("Convert the Renewal figure 20500 from the 2033 file to a date.", WITH_EPOCH, ("column_meaning",)),
        ("Do these layers allow a map? Features, geometries?", ("GA", "GB"), ("geometry",)),
        ("Mon through Wed in 2031 and 2033.", WIDE, ("wide_column",)),
        ("Units of the 2033 numbers?", WIDE, ("column_meaning",)),
    ]
    for text, ids, kinds in cases:
        rec, _ = recognize(tmp_path, text, ids)
        for kind in kinds:
            for item in rec.facts_for(kind, text, None, 8):
                assert item.refs, (kind, item.name, item.sentence)
                assert all(rec.locate(ref) is not None for ref in item.refs), (kind, item.name, item.refs)


# The flag.

def test_the_provider_is_enabled_only_by_its_flag() -> None:
    provider = SnapshotsProvider()
    assert provider.enabled(run_settings(family_snapshots=False).answering) is False
    assert provider.enabled(run_settings(family_snapshots=True).answering) is True


def test_the_flag_is_off_in_the_default_settings_and_the_provider_is_in_the_registry() -> None:
    assert load_answering_settings(None).family_snapshots is False
    assert not families_on(load_answering_settings(None))
    names = [provider.name for provider in providers()]
    assert "snapshots" in names
    assert names.index("snapshots") < names.index("tables")


def test_the_facts_of_the_family_do_not_call_the_model(tmp_path: Path) -> None:
    rec, _ = recognize(tmp_path, "Count rows per snapshot.", TABLES)
    assert rec.facts(None)[0].sentence.startswith("Snapshot row counts:")


def test_the_run_hash_holds_the_flag_only_when_it_is_on() -> None:
    from genai_skopje.answering import config
    assert config.PROVIDER_PREFIXES.get("family_snapshots") == "snapshots_"
    base = load_run_settings(None)
    prefixes = (config.AUDIT_NOTES_PREFIX, config.FAMILY_PREFIX, *config.PROVIDER_PREFIXES.values())
    without = {name: value for name, value in asdict(base.answering).items()
               if not name.startswith(prefixes) and name not in config.PROVIDER_PREFIXES}
    expected = config.settings_hash({"model": base.model, "answering": without, "packing": base.packing,
                                     "retrieval": base.retrieval, "readers": base.readers, "tools": base.tools,
                                     "prompts": base.prompt_hashes({}), "vision": base.vision})
    assert base.run_hash({}) == expected
    on = run_settings(family_snapshots=True)
    assert on.run_hash({}) != run_settings(family_snapshots=False).run_hash({})


def test_a_run_with_the_gtfs_family_on_keeps_the_hash_it_had_without_the_flag_of_the_other_family() -> None:
    from genai_skopje.answering import config
    on = run_settings(family_gtfs=True)
    off_flags = {flag for flag in config.PROVIDER_PREFIXES if flag != "family_gtfs"}
    off_prefixes = (config.AUDIT_NOTES_PREFIX, *(f"{f}_" for f in off_flags),
                    *(config.PROVIDER_PREFIXES[f] for f in off_flags))
    without = {name: value for name, value in asdict(on.answering).items()
               if not name.startswith(off_prefixes) and name not in off_flags
               and name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note")}
    expected = config.settings_hash({"model": on.model, "answering": without, "packing": on.packing,
                                     "retrieval": on.retrieval, "readers": on.readers, "tools": on.tools,
                                     "prompts": on.prompt_hashes({}), "vision": on.vision})
    assert on.run_hash({}) == expected
