"""The facts of every kind of the snapshots family, each with a point exactly on a boundary (a tie, a blank cell, a
percentage of exactly 0, the lowest against the highest), on invented data."""

from pathlib import Path

import pytest

from snapshots.snapfixtures import FILES, recognize

TABLE_IDS = ("S31", "S33", "S35", "D2")
WITH_EPOCH = ("S31", "S33", "S35", "D")
GEO_IDS = ("GA", "GB")


def facts(rec, kind: str, part: str | None = None, limit: int = 8) -> list[str]:
    return [fact.sentence for fact in rec.facts_for(kind, part or rec.question.question, None, limit)]


@pytest.fixture
def grid(tmp_path: Path):
    def make(text: str, ids: tuple[str, ...] = TABLE_IDS):
        return recognize(tmp_path, text, ids)[0]
    return make


def test_record_gives_the_id_and_the_mentioned_columns_of_the_entity(grid) -> None:
    rec = grid("Show Band and Fuel for Harbour Hall, 2033.")
    assert facts(rec, "entity") == [
        "Harbour Hall, 2033 snapshot (csv, row 2): Ref: 11; Band: C1; Fuel MWh/m2/yr: 50."]


def test_record_says_blank_for_an_empty_cell_and_not_listed_for_an_absent_entity(grid) -> None:
    blank = grid("Show Zone code for Harbour Hall, 2033.")
    assert facts(blank, "entity")[0].endswith("Ref: 11; Zone code: blank.")
    absent = grid("Show Band for Quay Annex, 2033.")
    assert facts(absent, "entity") == ["Quay Annex does not appear in the 2033 snapshot."]


def test_record_shows_an_id_that_differs_between_snapshots(grid) -> None:
    rec = grid("Show Band for North Depot, every snapshot.")
    found = facts(rec, "entity")
    assert len(found) == 4
    assert found[-1] == "The Ref value of North Depot differs between snapshots (2031: 10, 2033: 10, 2035: 99)."


def test_record_keeps_the_area_column_with_the_mentioned_ones_when_the_part_speaks_of_size(grid) -> None:
    rec = grid("Band of Mill Court in 2031, with its size.")
    assert facts(rec, "entity")[0] == "Mill Court, 2031 snapshot (csv, row 3): Ref: 12; Band: D1; Plan area m2: 500."


def test_change_gives_earlier_later_difference_and_percentage(grid) -> None:
    rec = grid("Report the difference for North Depot between 2031 and 2035 in Band and Lighting.")
    found = facts(rec, "entity")
    assert found[0].startswith("North Depot from the 2031 snapshot to the 2035 snapshot: Band: B1 -> B2; "
                               "Lighting MWh/m2/yr: 200 -> 190")
    assert found[1].endswith("Band, 2031 snapshot to 2035 snapshot: B1 -> B2.")
    assert "difference -10 MWh/m2/yr; percentage change -5.00% of the earlier value" in found[2]


def test_change_is_exactly_zero_when_the_value_does_not_move(grid) -> None:
    rec = grid("Fuel difference, Harbour Hall, 2031 vs 2033.")
    found = facts(rec, "entity")
    assert "50 MWh/m2/yr -> 50 MWh/m2/yr; difference 0 MWh/m2/yr; percentage change 0.00%" in found[1]


def test_change_without_years_uses_the_earliest_and_the_latest_snapshot(grid) -> None:
    rec = grid("Lighting difference for Mill Court.")
    assert "from the 2031 snapshot to the 2035 snapshot" in facts(rec, "entity")[0]


def test_change_says_not_listed_for_an_entity_missing_in_one_of_the_snapshots(grid) -> None:
    rec = grid("Lighting difference for Quay Annex, 2031 vs 2033.")
    assert facts(rec, "entity") == ["Quay Annex does not appear in the 2033 snapshot."]


def test_proxy_is_area_times_the_sum_of_the_columns_and_its_change_is_zero_when_it_is(grid) -> None:
    rec = grid("For North Depot, work out the proxy from Fuel plus Lighting, 2031 then 2033.")
    found = facts(rec, "entity")
    assert found[0] == ("North Depot, annual proxy of Fuel MWh/m2/yr + Lighting MWh/m2/yr, per snapshot: "
                        "2031: 300000.00 MWh/yr; 2033: 300000.00 MWh/yr; percentage change from 2031 to 2033: 0.00% "
                        "of the earlier snapshot.")
    assert found[1] == ("North Depot, 2031 snapshot: Plan area m2 1000; Fuel MWh/m2/yr 100 MWh/m2/yr, Lighting "
                        "MWh/m2/yr 200 MWh/m2/yr; annual proxy (Plan area m2 x sum of these columns) = "
                        "300000.00 MWh/yr.")


def test_proxy_percentage_uses_the_earlier_snapshot_as_the_base(grid) -> None:
    rec = grid("Harbour Hall, 2031 and 2033: annual proxy, Fuel and Lighting.")
    assert facts(rec, "entity")[0].endswith("2031: 200000.00 MWh/yr; 2033: 220000.00 MWh/yr; percentage change from "
                                           "2031 to 2033: +10.00% of the earlier snapshot.")


def test_proxy_with_a_percentage_gives_that_share_of_the_proxy(grid) -> None:
    rec = grid("Compute 20% of an annual Fuel proxy for Mill Court in 2031.")
    assert facts(rec, "entity")[0].endswith("annual proxy (Plan area m2 x sum of these columns) = 150000.00 MWh/yr; "
                                           "20% of the proxy = 30000.00 MWh/yr.")


def test_proxy_reads_the_format_the_question_names(grid) -> None:
    rec = grid("Proxy for North Depot, 2033, per year, from the geojson file; Fuel and Lighting.",
               ("S31", "S33", "G33", "D2"))
    assert "= 887000.00 MWh/yr" in facts(rec, "entity")[0]


def test_proxy_of_a_row_with_a_blank_cell_is_not_computed_and_says_so(tmp_path: Path) -> None:
    blanked = FILES | {"S33": ("grid-2033.csv", FILES["S33"][1].replace("1000,55,110,190", "1000,55,,190"))}
    rec = recognize(tmp_path, "Yearly proxy, North Depot, 2033, Fuel and Lighting.", TABLE_IDS, blanked)[0]
    assert facts(rec, "entity") == ["North Depot has a blank cell among Plan area m2 and Fuel MWh/m2/yr + Lighting "
                                   "MWh/m2/yr in the 2033 snapshot, so no proxy is computed (a blank is not zero)."]


def test_rank_gives_the_top_by_the_reduction_then_the_top_by_the_plain_intensity(grid) -> None:
    rec = grid("Top 2033 annual Lighting proxy at 25%.")
    found = facts(rec, "rows")
    assert found[0].endswith("is 56250.00 MWh/yr, at Dock Shed.")
    assert found[1] == "2033 snapshot: the largest Lighting MWh/m2/yr is 190.00 MWh/m2/yr, at North Depot."
    assert "place 2 by annual proxy 25% of the (Plan area m2 x Lighting MWh/m2/yr)" in found[2]
    assert "North Depot with 47500.00 MWh/yr" in found[2]


def test_rank_names_every_row_of_a_tie_and_the_first_in_the_file_leads(grid) -> None:
    rec = grid("Peak Fuel by site in 2033.")
    assert facts(rec, "rows")[0] == ("2033 snapshot: the largest Fuel MWh/m2/yr is 300.00 MWh/m2/yr, at Mill Court "
                                     "(tied with Dock Shed).")


def test_rank_lowest_is_the_other_end_of_the_same_column(grid) -> None:
    low = facts(grid("Smallest Lighting, 2033."), "rows")[0]
    high = facts(grid("Greatest Lighting, 2033."), "rows")[0]
    assert low.endswith("smallest Lighting MWh/m2/yr is 25.00 MWh/m2/yr, at Dock Shed.")
    assert high.endswith("largest Lighting MWh/m2/yr is 190.00 MWh/m2/yr, at North Depot.")


def test_rank_without_a_year_takes_the_latest_snapshot(grid) -> None:
    assert facts(grid("Smallest Fuel."), "rows")[0].startswith("2035 snapshot:")


def test_rank_with_two_years_ranks_in_each_of_them(grid) -> None:
    found = facts(grid("Greatest Lighting in 2031 and 2035."), "rows")
    assert found[0] == "2031 snapshot: the largest Lighting MWh/m2/yr is 200.00 MWh/m2/yr, at North Depot."
    assert found[3] == "2035 snapshot: the largest Lighting MWh/m2/yr is 190.00 MWh/m2/yr, at North Depot."


def test_a_part_without_words_of_its_own_ranks_by_the_plain_column_not_the_proxy(grid) -> None:
    rec = grid("Top site by 2033 annual Lighting proxy at 25%? What about the raw column?")
    follow = "What about the raw column?"
    assert rec.sure_kinds(follow) == ["rows"]
    assert facts(rec, "rows", follow)[0].endswith("is 190.00 MWh/m2/yr, at North Depot.")


def test_cohort_counts_rows_the_common_names_and_the_names_in_only_some_snapshots(grid) -> None:
    rec = grid("Count rows per snapshot and the names common to every snapshot. Where does Quay Annex appear?")
    found = facts(rec, "rows")
    assert found[0] == ("Snapshot row counts: 2031 (csv): 4 rows; 2033 (csv): 4 rows; 2035 (csv): 5 rows; "
                        "3 names appear in every one of the 3 snapshots (the common cohort); "
                        "2 names appear in only some snapshots.")
    assert found[1:4] == ["The 2031 snapshot (csv) lists 4 rows.", "The 2033 snapshot (csv) lists 4 rows.",
                          "The 2035 snapshot (csv) lists 5 rows."]
    assert found[4] == "3 names appear in every one of the 3 snapshots (the common cohort)."
    assert found[5].startswith("2 names are present in only some of the snapshots; a few: Quay Annex (2031, 2035)")
    assert found[6] == "Quay Annex appears in the snapshots of 2031, 2035; not in 2033."


def test_the_common_cohort_is_over_the_snapshots_given_and_a_gap_in_one_leaves_the_name_out(grid) -> None:
    from genai_skopje.snapshots import tablefacts
    rec = grid("Count rows per snapshot.")
    both = [f.sentence for f in tablefacts.cohort(rec.snap, rec.signals("x"), 8, over=(2031, 2035))]
    gap = [f.sentence for f in tablefacts.cohort(rec.snap, rec.signals("x"), 8, over=(2031, 2033, 2035))]
    assert "4 names appear in every one of the 2 snapshots (the common cohort)." in both
    assert "3 names appear in every one of the 3 snapshots (the common cohort)." in gap


def test_aggregate_means_start_with_the_cohort_and_a_mean_that_does_not_move_is_exactly_zero(grid) -> None:
    rec = grid("Common cohort average of Lighting across 2031 and 2035.")
    found = facts(rec, "rows")
    assert found[0] == ("Means of Lighting MWh/m2/yr, the common cohort: 2031 (3 rows): simple 116.67 MWh/m2/yr, "
                        "weighted by Plan area m2 100.00 MWh/m2/yr; 2035 (3 rows): simple 116.67 MWh/m2/yr, "
                        "weighted by Plan area m2 102.86 MWh/m2/yr; percentage change from the 2031 snapshot to the "
                        "2035 snapshot: simple mean 0.00%; mean weighted by Plan area m2 +2.86% "
                        "(earlier snapshot as the base).")
    assert "all listed rows: 2031 (4 rows): simple 92.50 MWh/m2/yr, weighted by Plan area m2 85.12 MWh/m2/yr" in found[1]
    assert found[2] == ("2031 snapshot, the common cohort (3 rows): simple mean of Lighting MWh/m2/yr = 116.67 "
                        "MWh/m2/yr; mean weighted by Plan area m2 = 100.00 MWh/m2/yr; 0 rows skipped for a blank cell.")


def test_aggregate_sums_the_proxy_over_all_rows_and_over_the_common_cohort(grid) -> None:
    rec = grid("Sum the Fuel and Lighting proxy over all rows, 2031 and 2035.")
    found = facts(rec, "rows")
    assert found[0] == ("Annual proxy sum (Plan area m2 x Fuel MWh/m2/yr + Lighting MWh/m2/yr), all listed rows: "
                        "2031 (4 rows): 724000.00 MWh/yr; 2035 (5 rows): 3679000.00 MWh/yr; percentage change from "
                        "the 2031 snapshot to the 2035 snapshot: +408.15% (earlier snapshot as the base).")
    assert found[1] == ("Annual proxy sum (Plan area m2 x Fuel MWh/m2/yr + Lighting MWh/m2/yr), the common cohort: "
                        "2031 (3 rows): 700000.00 MWh/yr; 2035 (3 rows): 730000.00 MWh/yr; percentage change from "
                        "the 2031 snapshot to the 2035 snapshot: +4.29% (earlier snapshot as the base).")
    assert [f.split(": sum")[0] for f in found[2:4]] == ["2031 snapshot, all listed rows (4 rows)",
                                                          "2035 snapshot, all listed rows (5 rows)"]


def test_blank_names_the_row_with_the_empty_cell_and_where_it_is_listed(grid) -> None:
    found = facts(grid("Count the sites whose Zone code cell is empty in 2033."), "blank")
    assert found[0] == ("Harbour Hall (Ref 11) has an empty Zone code cell in the 2033 snapshot (a blank is not "
                        "zero); it appears in the snapshots of 2031, 2033, 2035.")
    assert found[1] == "1 of 4 rows of the 2033 snapshot have an empty Zone code cell."


def test_blank_in_a_snapshot_without_an_empty_cell_gives_a_zero_count(grid) -> None:
    assert facts(grid("Is any Zone code cell empty for 2031?"), "blank") == [
        "0 of 4 rows of the 2031 snapshot have an empty Zone code cell."]


def test_serial_date_turns_the_number_of_the_question_into_a_date_by_the_epoch_of_the_document(grid) -> None:
    rec = grid("Convert the Renewal figure 20500 from the 2033 file to a date.", WITH_EPOCH)
    found = facts(rec, "column_meaning")
    assert found[0] == ("The number 20500 read as a serial date is 2026-02-16 (16 February 2026): the epoch "
                        "1970-01-01 plus 20500 days.")
    assert found[1].startswith("In the 2031 snapshot the Renewal column holds these distinct values, as serial dates: "
                               "20000 = 2024-10-04")
    assert found[3].endswith("21000 = 2027-07-01.")


def test_a_number_that_is_no_value_or_a_missing_epoch_gives_no_date_fact(tmp_path: Path) -> None:
    text = "Count rows per snapshot. Convert the Renewal figure 20501 from the 2033 file to a date."
    rec = recognize(tmp_path, text, WITH_EPOCH)[0]
    assert not [s for s in facts(rec, "column_meaning") if s.startswith("The number")]
    plain = recognize(tmp_path, text.replace("20501", "20500"), TABLE_IDS)[0]
    assert not [s for s in facts(plain, "column_meaning") if s.startswith("The number")]


def test_geometry_counts_features_and_non_null_geometries_and_the_crs_member(grid) -> None:
    rec = grid("Do these layers allow a map? Features, geometries?", GEO_IDS)
    assert facts(rec, "geometry") == [
        "GeoJSON files: 2031 has 3 features (2 with non-null geometry, crs present); "
        "2035 has 2 features (0 with non-null geometry, crs absent).",
        "The 2031 GeoJSON file has 3 features, of which 2 have a non-null geometry; a crs member is present.",
        "The 2035 GeoJSON file has 2 features, of which 0 have a non-null geometry; a crs member is absent."]


def test_units_says_what_the_header_holds_and_never_a_ready_verdict(grid) -> None:
    rec = grid("Units of Fuel, the Carbon score, and Plan area?")
    assert facts(rec, "column_meaning") == [
        'The header "Fuel MWh/m2/yr" holds the unit-like token MWh/m2/yr and has the rate denominator /m2/yr; the '
        'other numeric headers of the table have the denominators /m2/yr.',
        'The header "Carbon gCO2e score" holds the unit-like token gCO2e and has no rate denominator (no "/"); the '
        'other numeric headers of the table have the denominators /m2/yr.',
        'The header "Plan area m2" holds the unit-like token m2 and has no rate denominator (no "/"); the other '
        'numeric headers of the table have the denominators /m2/yr.']


def test_a_header_without_any_unit_like_token_is_reported_as_the_result_of_the_computation(grid) -> None:
    found = facts(grid("Units of Band?"), "column_meaning")
    assert found[0].startswith('The header "Band" holds no unit-like token (no measurement unit, no '
                               'letters-and-digits token, no "/")')


def test_an_unknown_kind_and_a_kind_with_nothing_give_no_facts(grid) -> None:
    rec = grid("Show Band and Fuel for Harbour Hall, 2033.")
    assert facts(rec, "nonsense") == []
    assert facts(rec, "wide_column") == []
    assert facts(rec, "geometry") == []


def test_a_kind_the_words_do_not_choose_gives_the_facts_of_its_modes_in_a_fixed_order(grid) -> None:
    rec = grid("Show Band for Harbour Hall, 2033.")
    found = facts(rec, "rows")
    assert found[0].startswith("Snapshot row counts: 2031 (csv): 4 rows; 2033 (csv): 4 rows; 2035 (csv): 5 rows;")


def test_no_kind_gives_more_facts_than_the_limit(grid) -> None:
    rec = grid("Count rows per snapshot.")
    assert len(facts(rec, "rows", limit=2)) == 2


def test_the_decimals_of_the_document_are_the_decimals_of_every_computed_value(grid) -> None:
    rec = grid("Report the difference for North Depot between 2031 and 2035 in Lighting.", WITH_EPOCH)
    assert "percentage change -5.000% of the earlier value" in facts(rec, "entity")[1]


def test_a_mean_says_how_many_rows_it_skipped_for_a_blank_cell(tmp_path: Path) -> None:
    blanked = FILES | {"S31": ("grid-2031.csv", FILES["S31"][1].replace("800,40,10,20,20000", "800,40,10,,20000"))}
    rec = recognize(tmp_path, "Give the mean Lighting for 2031 and 2035.", TABLE_IDS, blanked)[0]
    found = facts(rec, "rows")
    assert found[2] == ("2031 snapshot, all listed rows (3 rows): simple mean of Lighting MWh/m2/yr = 116.67 "
                        "MWh/m2/yr; mean weighted by Plan area m2 = 100.00 MWh/m2/yr; 1 rows skipped for a blank cell.")
    assert found[3].endswith("0 rows skipped for a blank cell.")


def test_every_snapshot_kind_populates_literal_keys_up_to_four(grid) -> None:
    cases = [
        ("entity", "Show Band and Fuel for Harbour Hall, 2033.", TABLE_IDS, ("C1", "50")),
        ("entity", "Report the difference for North Depot between 2031 and 2035 in Band and Lighting.", TABLE_IDS,
         ("B1", "B2", "200", "190")),
        ("entity", "Harbour Hall, 2031 and 2033: annual proxy, Fuel and Lighting.", TABLE_IDS,
         ("200000.00", "220000.00", "10.00")),
        ("rows", "Peak Fuel by site in 2033.", TABLE_IDS, ("Mill Court", "300.00")),
        ("rows", "Count rows per snapshot.", TABLE_IDS, ("4",)),
        ("rows", "Common cohort average of Lighting across 2031 and 2035.", TABLE_IDS,
         ("116.67", "100.00", "102.86")),
        ("blank", "Count the sites whose Zone code cell is empty in 2033.", TABLE_IDS, ("Harbour Hall",)),
        ("column_meaning", "Convert the Renewal figure 20500 from the 2033 file to a date.", WITH_EPOCH,
         ("2026-02-16",)),
        ("column_meaning", "Units of Band?", TABLE_IDS, ("no unit-like token",)),
        ("geometry", "Do these layers allow a map? Features, geometries?", GEO_IDS, ("3", "2")),
    ]
    for kind, text, ids, expected_subset in cases:
        rec = grid(text, ids)
        got = rec.facts_for(kind, text, None, 5)
        assert got and got[0].keys, (kind, text)
        for item in got:
            assert len(item.keys) <= 4
            assert all(key in item.sentence for key in item.keys)
        for expected in expected_subset:
            assert expected in got[0].keys, (kind, expected, got[0].keys)


def test_out_of_range_serial_date_gives_no_fact_and_never_raises(tmp_path: Path) -> None:
    huge = "999999999999"
    altered = FILES | {"S33": ("grid-2033.csv", FILES["S33"][1].replace("20500", huge))}
    rec = recognize(tmp_path, f"Count rows per snapshot. Convert Renewal {huge} to a date.", WITH_EPOCH, altered)[0]
    assert not [s for s in facts(rec, "column_meaning") if huge in s]
    # Even a valid queried serial skips out-of-range distinct values in another snapshot without raising.
    rec2 = recognize(tmp_path, "Convert Renewal 20000 to a date.", WITH_EPOCH, altered)[0]
    got = facts(rec2, "column_meaning")
    assert got[0].startswith("The number 20000 read as a serial date is 2024-10-04")
    assert all(huge not in s for s in got)


def test_pair_never_substitutes_other_years_when_a_named_year_is_missing(grid) -> None:
    from genai_skopje.snapshots import tablefacts
    rec = grid("Count rows per snapshot.", ("S31", "S35", "D2"))
    sig = rec.snap.scan("Report the difference for North Depot between 2031 and 2033 in Band.")
    assert sig.missing_years == (2033,)
    assert tablefacts.change(rec.snap, sig, 8, 2) == []


def test_eighty_digit_number_in_numeric_column_never_raises_invalid_operation(tmp_path: Path) -> None:
    from genai_skopje.families.provider import NotRecognized
    huge80 = "9" * 80
    altered = FILES | {"S33": ("grid-2033.csv", FILES["S33"][1].replace(",110,", f",{huge80},"))}
    for text, kind in [
        ("Peak Fuel by site in 2033.", "rows"),
        ("Give the mean Fuel for 2031 and 2035.", "rows"),
        ("Annual proxy from Fuel, North Depot, 2033.", "entity"),
        ("Fuel difference, North Depot, 2031 vs 2033.", "entity"),
        ("Show Fuel for North Depot, 2033.", "entity"),
    ]:
        try:
            rec = recognize(tmp_path, text, TABLE_IDS, altered)[0]
        except NotRecognized:
            continue
        # When recognised (e.g. text-mode record/change), fact computation must complete without raising.
        rec.facts_for(kind, text, None, 5)
    # Wide table with an 80-digit cell also refuses cleanly without raising.
    wide_huge = FILES | {"W": ("weekly.csv", FILES["W"][1].replace("Mon,10,20", f"Mon,{huge80},20"))}
    with pytest.raises(NotRecognized):
        recognize(tmp_path / "wide80", "Fill count of 2031?", ("W", "D2"), wide_huge)
    # Large valid 28-digit cells whose product exceeds 55 digits compute facts without raising InvalidOperation.
    big28 = "9" * 28
    large_valid = FILES | {
        "S31": ("grid-2031.csv", FILES["S31"][1].replace(",1000,", f",{big28},").replace(",100,", f",{big28},")),
        "S33": ("grid-2033.csv", FILES["S33"][1].replace(",1000,", f",{big28},").replace(",110,", f",{big28},")),
    }
    rec_big = recognize(tmp_path / "big28", "Peak Fuel by site in 2033.", TABLE_IDS, large_valid)[0]
    assert facts(rec_big, "rows")
    rec_mean = recognize(tmp_path / "big28m", "Give the mean Fuel for 2031 and 2033.", TABLE_IDS, large_valid)[0]
    assert facts(rec_mean, "rows")


def test_record_includes_header_unit_note_and_keys_when_part_asks_about_units(grid) -> None:
    rec = grid("North Depot has 50 under Carbon score in 2035; convert it with its size into tonnes.")
    got = rec.facts_for("entity", rec.question.question, None, 5)
    assert got
    assert 'header "Carbon gCO2e score" holds the unit-like token gCO2e and has no rate denominator' in got[0].sentence
    assert "1000" in got[0].keys and "unit" in got[0].keys and "no rate denominator" in got[0].keys
    # A number already given in the question is not placed in keys so the guard checks the answer, not an echo.
    assert "50" not in got[0].keys
    assert got[0].refs and all(rec.locate(r) is not None for r in got[0].refs)


def test_proxy_leads_with_combined_comparison_when_two_entities_are_named(grid) -> None:
    rec = grid("In 2033, compare the annual Fuel proxy of North Depot and Mill Court; which is larger?")
    got = rec.facts_for("entity", rec.question.question, None, 5)
    assert got
    assert got[0].sentence.startswith("2033 snapshot annual proxy comparison (Plan area m2 x Fuel MWh/m2/yr): "
                                      "Mill Court has the larger annual proxy (150000.00 MWh/yr)")
    for key in ("150000.00", "110000.00", "300", "110"):
        assert key in got[0].keys
    assert len(got[0].refs) == 4 and all(rec.locate(r) is not None for r in got[0].refs)


def test_aggregate_leads_with_combined_fact_when_both_all_rows_and_common_cohort_are_requested(grid) -> None:
    rec = grid("Compare the annual Fuel and Lighting proxy using every row and the common cohort, 2031 to 2035.")
    got = rec.facts_for("rows", rec.question.question, None, 5)
    assert got
    assert "all listed rows:" in got[0].sentence and "the common cohort:" in got[0].sentence
    assert "3679000.00" in got[0].keys and "408.15" in got[0].keys
    assert "730000.00" in got[0].keys and "4.29" in got[0].keys
    assert got[0].refs and all(rec.locate(r) is not None for r in got[0].refs)
