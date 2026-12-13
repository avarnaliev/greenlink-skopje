"""The first fact of each kind, exactly, over the invented extract (all values are invented)."""

from pathlib import Path

import pytest

from genai_skopje.georeg.provider import GeoregProvider
from georeg.georegfixtures import IDS, by_function, extract_sources, question, settings

A, B, C, D = IDS[0], IDS[1], IDS[2], IDS[3]


def recognized(tmp_path: Path, text: str = "Tell me about the extract.", context: str = "", **parts):
    sources = extract_sources(tmp_path, **parts)
    return GeoregProvider().recognize(question(sources, text, context), sources, tmp_path, [], settings(family_georeg=True))


@pytest.fixture
def rec(tmp_path: Path):
    return recognized(tmp_path)


def sentences(rec, kind: str, part: str, limit: int = 8) -> list[str]:
    """The sentences of the function behind a kind (names of the helpers of facts.py and measures.py)."""
    return by_function(rec, {"meaning": "guide"}.get(kind, kind), part, limit)


def test_record_gives_the_marker_as_written_then_the_outline_and_the_status(rec) -> None:
    got = sentences(rec, "record", f"Longitude and latitude of {A}?")
    assert got == [
        f"The marker of building {A} (field point, WGS84) is at longitude 5.0 and latitude 45.1.",
        f"The outline of building {A} is the field shape of Test_Records.json, with geometry type Polygon; in "
        f"Test_Buildings.geojson it is the geometry of the feature.",
        f"Building {A} has status constructed and is_active true."]


def test_record_puts_the_outline_first_when_the_part_asks_for_the_outline_field(rec) -> None:
    assert sentences(rec, "record", f"Which field holds the outline of {A}?")[0].startswith(
        f"The outline of building {A} is the field shape")


def test_record_combines_marker_and_outline_field_when_part_asks_for_both(rec) -> None:
    facts = rec.facts_for("building", f"Report the coordinates and outline field of {A}.", None, 8)
    assert facts[0].sentence == (
        f"The marker of building {A} (field point, WGS84) is at longitude 5.0 and latitude 45.1; "
        f"the outline field is shape of Test_Records.json, with geometry type Polygon; in "
        f"Test_Buildings.geojson it is the geometry of the feature.")
    assert facts[0].keys == ("5.0", "45.1", "shape", "Polygon")
    assert all(rec.locate(ref) is not None for ref in facts[0].refs)


def test_overview_counts_records_distinct_ids_repeats_and_geometry_types(rec) -> None:
    got = sentences(rec, "overview", "How many records, and does an id repeat?")
    assert got[0] == ("The records file Test_Records.json has 6 building records and 6 distinct rnb_id values; "
                      "no rnb_id repeats.")
    assert "Geometry types of the shape field in Test_Records.json: Polygon 4, MultiPolygon 1, Point 1." in got


def test_overview_names_an_id_that_repeats_in_a_file(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path, details=False, features=False, collection=False, guide=False)
    from georeg.georegfixtures import buildings, js, write
    rows = [{k: v for k, v in row.items() if k != "plots"} for row in buildings()]
    rows.append(dict(rows[0]))
    sources["S1"] = write(tmp_path, "S1", "Test_Records.json", js(rows))
    found = GeoregProvider().recognize(question(sources), sources, tmp_path, [], settings(family_georeg=True))
    assert sentences(found, "overview", "any repeats?")[0] == (
        f"The records file Test_Records.json has 7 building records and 6 distinct rnb_id values; 1 rnb_id "
        f"repeats: {A}.")


def test_addresses_gives_the_totals_then_each_link(rec) -> None:
    got = sentences(rec, "addresses", f"How many address links does {A} have?")
    assert got[0] == f"Building {A} has 2 address links; by source: srcalpha 1, srcbeta 1; 1 without ban_id."
    assert got[1] == f"The address ids of building {A} are: ADDR-A1, ADDR-A2."
    assert got[2] == (f"Address link 1 of building {A}: 12 Rue des Ormes, postal code 99001, address id ADDR-A1, "
                      f"ban_id BAN1, source srcalpha.")
    assert got[3].endswith("address id ADDR-A2, ban_id none, source srcbeta.")
    assert sentences(rec, "addresses", f"{C}'s address links")[0] == (
        f"Building {C} has 0 address links; by source: srcalpha 0, srcbeta 0; 0 without ban_id.")


def test_address_lookup_gives_buildings_a_shared_building_and_different_buildings(rec) -> None:
    got = sentences(rec, "address_lookup", "Which buildings hold 12 and 12 TER Rue des Ormes?")
    assert got[0] == (f"12 Rue des Ormes is linked to buildings {A} (address id ADDR-A1), {B} (address id "
                      f"ADDR-A1b), {IDS[5]} (address id ADDR-A1).")
    assert f"12 TER Rue des Ormes is linked to building {A} (address id ADDR-A2)." in got
    assert (f"12 Rue des Ormes is linked to 3 different buildings ({A}, {B}, {IDS[5]}).") in got
    assert (f"Both 12 Rue des Ormes and 12 TER Rue des Ormes belong to building {A} "
            f"(address ids ADDR-A1 and ADDR-A2).") in got
    first = sentences(rec, "address_lookup", "Verify whether 12 Rue des Ormes and 12 TER Rue des Ormes share a building.")[0]
    assert first.startswith("Both 12 Rue des Ormes and 12 TER Rue des Ormes belong to building")


def test_address_stats_counts_over_the_extract_with_the_condition_of_the_part(rec) -> None:
    got = sentences(rec, "address_stats", "Total records carrying more than 1 link.")
    assert got[0] == "3 buildings have more than 1 address link, with 7 address links among them."
    every = sentences(rec, "address_stats", "No address?")
    assert "1 building has no address link." in every
    assert ("There are 9 address link rows with 8 distinct address ids; 1 address id appears in more than one "
            "row.") in every
    assert "The distinct nonblank postal codes are: 99001, 99002, 99003 (3 codes); 1 address link has a blank " \
           "postal code." in every
    assert "The distinct commune INSEE codes are: 99100 (1 code)." in every
    assert "Address links by source: srcalpha 6, srcbeta 3." in every
    assert sentences(rec, "address_stats", "which postal codes occur?")[0].startswith("The distinct nonblank postal")


def test_ext_ids_name_the_time_the_link_was_created_and_put_the_named_source_first(rec) -> None:
    got = sentences(rec, "ext_ids", f"The Reg Beta reference of {A}: id, version and creation time?")
    assert got[0] == (f"Building {A} has an external reference from Reg Beta: id Y-1, source_version v2, "
                      f"created_at 2032-05-04T10:00:00.000000+00:00.")
    assert got[1].startswith(f"Building {A} has an external reference from Topo Alpha")
    assert sentences(rec, "ext_ids", f"References of {A}")[0] == (
        f"Building {A} has 2 external references, from the sources Topo Alpha, Reg Beta.")


def test_ext_stats_counts_buildings_with_one_source_and_without_another(rec) -> None:
    got = sentences(rec, "ext_stats", "Buildings with a Topo Alpha reference but no Reg Beta reference?")
    assert got[0] == ("2 buildings have an external reference from Topo Alpha but none from Reg Beta: "
                      f"{C}, {IDS[5]}.")
    assert "Buildings with an external reference, by source: Reg Beta 3, Topo Alpha 4; 1 building has no external " \
           "reference." in got
    only = sentences(rec, "ext_stats", "How many buildings have a reference?")
    assert only[0].startswith("Buildings with an external reference, by source:")


def test_plots_give_the_ratio_of_a_named_parcel_the_largest_and_the_sum_without_an_interpretation(rec) -> None:
    got = sentences(rec, "plots", f"What share of {A} does parcel PLOT-B cover?")
    assert got[0] == f"Parcel PLOT-B of building {A}: bdg_cover_ratio 0.3 = 30.00%."
    assert (f"The parcel with the largest bdg_cover_ratio for building {A} is PLOT-A: bdg_cover_ratio 0.6 = "
            f"60.00%.") in got
    assert f"The bdg_cover_ratio values of the 2 parcels of building {A} add up to 90.00%." in got
    assert sentences(rec, "plots", f"How many parcels does {A} have?")[0] == f"Building {A} has 2 parcel links."


def test_plots_need_the_details_file(tmp_path: Path) -> None:
    assert sentences(recognized(tmp_path, details=False), "plots", f"parcels of {A}") == []


def test_join_rows_multiply_the_list_lengths_of_one_building(rec) -> None:
    got = sentences(rec, "join_rows", f"How many rows do I get when the addresses are combined with the ext_ids of {A}, keyed on rnb_id?")
    assert got == [f"Building {A}, list lengths: addresses 2, ext_ids 2; joined on rnb_id: 2 × 2 = 4 rows, with 1 "
                   f"distinct rnb_id."]
    several = sentences(rec, "join_rows", f"The addresses and ext_ids of {A} and {D}.")
    assert several[-1] == ("For the 2 buildings named, the joins of addresses and ext_ids on rnb_id give 7 rows in "
                           "all, with 2 distinct rnb_ids.")
    whole = sentences(rec, "join_rows", "The addresses and ext_ids of the extract.")
    assert whole == ["Over the 6 buildings the joins of addresses and ext_ids on rnb_id give 11 rows in all, with 4 "
                     "distinct rnb_ids."]
    assert sentences(rec, "join_rows", f"The addresses of {A}.") == []


def test_collection_puts_the_field_with_a_value_the_part_writes_first(rec) -> None:
    got = sentences(rec, "collection", "Is the download complete for Testville?")
    assert got[0] == ("Collection record: area_scope.label is Testville; its boolean fields: drawn_at_random false, "
                      "area_fully_covered true, more_pages_exist false.")
    assert "Collection field licence: Open licence." in sentences(rec, "collection", "which licence?")
    plain = sentences(rec, "collection", "How was it acquired?")
    assert plain[0].startswith("Boolean fields of the collection record")


def test_meaning_gives_guide_sentences_and_the_spread_of_a_named_field(rec) -> None:
    got = sentences(rec, "meaning", "Does the status field tell us about ownership?")
    assert got[0] == ("Guide, line 2: The status field records the lifecycle stage of a building. "
                      "Values of status over the 6 buildings: constructed 3, demolished 3.")
    owner = sentences(rec, "meaning", "Can the owner be read from the file?")
    assert owner[0] == ("Guide, line 3: A building with ownership data may be listed twice, so ownership cannot be "
                        "read from the file.")
    spread = sentences(rec, "meaning", "What does `status` hold?")
    assert "Values of status over the 6 buildings: constructed 3, demolished 3." in spread[0]
    assert sentences(rec, "meaning", "is_active?")[0] == "Values of is_active over the 6 buildings: false 3, true 3."


def test_meaning_breaks_ties_by_earliest_mention_and_extracts_negation_caveat_keys(tmp_path: Path) -> None:
    from georeg.georegfixtures import write
    guide_text = (
        "Schema notes\n"
        "The zone tag marks a survey band, not a tax class. "
        "Boundary links are geometric overlaps, not tenure records.\n"
    )
    sources = extract_sources(tmp_path, guide=False)
    sources["S5"] = write(tmp_path, "S5", "Test_SourceGuide.txt", guide_text.encode())
    found = GeoregProvider().recognize(
        question(sources, "Can tenure be inferred from the zone links?"),
        sources, tmp_path, [], settings(family_georeg=True),
    )
    facts_list = found.facts_for("guide_notes", "Can tenure be inferred from the zone links?", None, 8)
    assert facts_list[0].sentence == "Guide, line 2: Boundary links are geometric overlaps, not tenure records."
    assert facts_list[0].keys == ("not tenure records",)
    zone_facts = found.facts_for("guide_notes", "Does zone mark a tax class?", None, 8)
    assert zone_facts[0].keys == ("not a tax class",)


def test_costs_write_every_factor_and_the_total_and_the_per_row_alternative(rec) -> None:
    part = "Charge €50 per building and €7 per address link, but only for buildings that carry at least 2 address links."
    got = sentences(rec, "costs", part)
    assert got[0] == ("3 buildings × €50.00 + 7 address links × €7.00 = €199.00 (among "
                      "buildings with at least 2 address links).")
    assert got[1] == ("The set has 3 buildings and 7 address links (6 distinct address ids) (among buildings with "
                      "at least 2 address links).")
    other = sentences(rec, "costs", part + " Compare with one per row.")
    assert other[0] == ("3 buildings × €50.00 + 7 address links × €7.00 = €199.00 (among buildings with at least "
                        "2 address links); per address link row: 7 address links × €50.00 + 7 address links × €7.00 "
                        "= €399.00, €200.00 more than the first total.")


def test_costs_define_a_noun_by_one_per_distinct_thing(rec) -> None:
    got = sentences(rec, "costs", "Assign one audit per distinct building priced at 35 EUR per audit alongside 6 EUR per address link.")
    assert got[0] == "6 buildings × 35.00 EUR + 9 address links × 6.00 EUR = 264.00 EUR."


def test_costs_per_row_with_distinct_noun_and_multiple_nouns(rec) -> None:
    # In the fixture: 6 buildings, 9 address link rows, 8 distinct address ids (ADDR-A1 repeats).
    part = ("Send one notice per different address at $3.50 per notice plus $10 per building, "
            "compared against billing per row.")
    got = sentences(rec, "costs", part)
    assert got[0] == ("8 distinct addresses × $3.50 + 6 buildings × $10.00 = $88.00; per address link row: "
                      "9 address links × $3.50 + 9 address links × $10.00 = $121.50, $33.50 more than the first total.")


def test_costs_per_row_zero_difference_states_no_difference(tmp_path: Path) -> None:
    from georeg.georegfixtures import buildings, js, write
    rows = [{k: v for k, v in row.items() if k != "plots"} for row in buildings()[:2]]
    # First two buildings have 3 unique address ids across 3 rows (no duplicate ids).
    sources = {"S1": write(tmp_path, "S1", "Test_Records.json", js(rows))}
    found = GeoregProvider().recognize(question(sources), sources, tmp_path, [], settings(family_georeg=True))
    got = sentences(found, "costs", "One card per distinct address at $4 per card versus one per address row.")
    assert got[0] == ("3 distinct addresses × $4.00 = $12.00; per address link row: "
                      "3 address links × $4.00 = $12.00, no difference ($0.00) from the first total.")


def test_plural_handles_sibilants() -> None:
    from genai_skopje.georeg.render import plural
    assert plural(1, "distinct address") == "1 distinct address"
    assert plural(2, "distinct address") == "2 distinct addresses"
    assert plural(0, "match") == "0 matches"


def test_costs_resolve_general_rate_unit_aliases_and_per_line_alternatives(rec) -> None:
    part = "Issue a badge for each building at £12 per badge, compared against billing for every record."
    got = sentences(rec, "costs", part)
    assert got[0] == ("6 buildings × £12.00 = £72.00; per address link row: "
                      "9 address links × £12.00 = £108.00, £36.00 more than the first total.")


def test_the_decimals_of_the_context_are_used_with_exactly_that_many_digits(tmp_path: Path) -> None:
    found = recognized(tmp_path, context="Give percentages to three decimals.")
    assert "90.000%" in " ".join(sentences(found, "plots", f"sum of the parcels of {A}"))


def test_the_menu_has_nine_kinds_each_with_a_function(rec) -> None:
    from genai_skopje.georeg.kinds import DISPATCH
    ids = [kind.id for kind in rec.kinds()]
    assert ids == ["building", "addresses", "extract", "footprint", "parcels", "distances", "selection", "rates",
                   "guide_notes"]
    assert set(ids) == set(DISPATCH)
    assert rec.facts_for("unknown", "x", None, 8) == []


def test_a_kind_that_needs_a_building_gives_nothing_without_one(rec) -> None:
    assert sentences(rec, "record", "Which building?") == []


def test_the_facts_hold_no_more_than_the_limit(rec) -> None:
    assert len(rec.facts_for("addresses", f"{D}", None, 2)) == 2


def test_address_stats_follow_the_order_the_part_names_them_on_equal_scores(rec) -> None:
    postal = sentences(rec, "address_stats", "Which postal codes and commune codes appear?")
    assert postal[0].startswith("The distinct nonblank postal codes")
    assert postal[1].startswith("The distinct commune INSEE codes")
    commune = sentences(rec, "address_stats", "Which commune codes and postal codes appear?")
    assert commune[0].startswith("The distinct commune INSEE codes")
    assert commune[1].startswith("The distinct nonblank postal codes")


def test_meaning_keeps_sentences_scoring_half_of_the_best_and_skips_title_lines(tmp_path: Path) -> None:
    from georeg.georegfixtures import buildings, js, write
    guide = ("Occupancy notes for the set\nA flag for occupancy about who lives there is never filled in.\n"
             "Nobody lives in the building yard.\n")
    sources = extract_sources(tmp_path, guide=False)
    sources["S5"] = write(tmp_path, "S5", "Test_SourceGuide.txt", guide.encode())
    part = "Does the occupancy flag say who lives there?"
    found = GeoregProvider().recognize(question(sources, part), sources, tmp_path, [], settings(family_georeg=True))
    assert [item.sentence for item in found.facts_for("guide_notes", part, None, 8)] == [
        "Guide, line 2: A flag for occupancy about who lives there is never filled in."]


# the nine kinds: what each merges and which facts come first


def kind(tmp_path: Path, name: str, part: str, context: str = "Work in EPSG:2154.") -> list[str]:
    found = recognized(tmp_path, part, context)
    return [item.sentence for item in found.facts_for(name, part, None, 8)]


def test_building_takes_the_record_the_references_and_the_product_of_list_lengths_in_turns(tmp_path: Path) -> None:
    got = kind(tmp_path, "building", f"The addresses and ext_ids of {A}, and its Reg Beta reference.")
    assert got[0] == (f"Building {A}, list lengths: addresses 2, ext_ids 2; joined on rnb_id: 2 × 2 = 4 rows, with 1 "
                      f"distinct rnb_id.")
    assert got[1].startswith(f"Building {A} has an external reference from Reg Beta")
    assert got[2].startswith(f"The marker of building {A}")
    assert kind(tmp_path, "building", f"Longitude of {A}?")[0].startswith(f"The marker of building {A}")


def test_addresses_put_the_house_number_lookup_first_when_the_part_writes_one(tmp_path: Path) -> None:
    assert kind(tmp_path, "addresses", f"Who has 12 Rue des Ormes, and what are the address links of {A}?")[0] == (
        f"12 Rue des Ormes is linked to buildings {A} (address id ADDR-A1), {B} (address id ADDR-A1b), "
        f"{IDS[5]} (address id ADDR-A1).")
    assert kind(tmp_path, "addresses", f"The address links of {A}.")[0].startswith(f"Building {A} has 2 address links")


def test_extract_covers_counts_filters_and_the_collection_record_with_the_part_choosing_the_lead(tmp_path: Path) -> None:
    assert kind(tmp_path, "extract", "How many records?")[0].startswith("The records file Test_Records.json has 6")
    assert kind(tmp_path, "extract", "Is it complete for Testville?")[0] == (
        "Collection record: area_scope.label is Testville; its boolean fields: drawn_at_random false, area_fully_covered "
        "true, more_pages_exist false.")
    assert kind(tmp_path, "extract", "How many buildings have an external reference from Topo Alpha?")[0].startswith(
        "Buildings with an external reference, by source")
    assert kind(tmp_path, "extract", "How many buildings have more than 1 address links?")[0].startswith(
        "3 buildings have more than 1 address link")


def test_selection_is_a_group_under_a_cap_or_the_buildings_that_meet_the_conditions(tmp_path: Path) -> None:
    group = kind(tmp_path, "selection", "Which two buildings stay at most 90000 m² together?")
    assert group[0].startswith("Highest-area pair not exceeding 90000 m²")
    meet = kind(tmp_path, "selection", "Which buildings have more than 1 address links and at most 90000 m²?")
    assert meet[0].startswith("3 buildings meet more than 1 address link and at most 90000 m² of footprint")


def test_rates_apply_money_to_counts_and_a_chain_to_a_footprint(tmp_path: Path) -> None:
    money = kind(tmp_path, "rates", "Pay €5 for each building.")
    assert money[0].startswith("6 buildings × €5.00 = €30.00")
    chain = kind(tmp_path, "rates", f"Compute annual solar output for {A} at 0.16 kWp/m² and 1050 kWh/kWp.")
    assert chain[0].startswith(f"Solar screen of building {A}: footprint ")
    assert chain[0].endswith(" kWh per year.")


def test_a_follow_up_about_rows_gets_the_join_fact_first_from_the_list_fields_of_the_question(tmp_path: Path) -> None:
    text = f"Does {D} carry both ext_ids and addresses? What joined row count results from combining them?"
    found = recognized(tmp_path, text)
    part = "What joined row count results from combining them?"
    assert found.sure_kinds(part) == ["building", "addresses", "guide_notes"]
    assert found.facts_for("building", part, None, 8)[0].sentence == (
        f"Building {D}, list lengths: addresses 3, ext_ids 1; joined on rnb_id: 3 × 1 = 3 rows, with 1 distinct "
        f"rnb_id.")


def test_a_follow_up_about_buildings_represented_gets_its_own_first_fact(tmp_path: Path) -> None:
    part1 = f"Calculate the Cartesian product size for {D} across ext_ids and addresses."
    part2 = "State the building count behind the resulting lines."
    found = recognized(tmp_path, f"{part1} {part2}")
    f1 = found.facts_for("building", part1, None, 8)[0]
    f2 = found.facts_for("building", part2, None, 8)[0]
    assert f1.sentence != f2.sentence
    assert f2.sentence == f"The 3 joined rows of building {D} represent 1 building (1 distinct rnb_id: {D})."
    assert f2.keys == ("1", "1 building", D)


def test_collection_puts_non_boolean_fields_ahead_of_duplicate_booleans(rec) -> None:
    got = sentences(rec, "collection", "Is the download complete for Testville?")
    assert got[0].startswith("Collection record: area_scope.label is Testville; its boolean fields:")
    assert not got[1].startswith("Collection field drawn_at_random:")
    assert any(line.startswith("Collection field licence:") for line in got[1:5])
