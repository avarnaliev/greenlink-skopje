"""Synthetic tests for the general fact-sheet, key-value, multi-part ordering, and sure-kind refinements of the
codetables provider. Fictional tables, columns, and questions only."""

from dataclasses import replace

from codetablesfixtures import BENCHES, DICTIONARY, PLOT_FILES, recognized, settings, via_provider

from genai_skopje.codetables.menu import _keys_in
from genai_skopje.families.by_part import part_facts, sure_kinds_of
from genai_skopje.gtfs.facts import RowRef


def test_keys_in_matches_whole_tokens_so_zero_never_matches_inside_larger_numbers():
    sentence = "In crates.csv (40 records), WEIGHT is positive in 30 of 40 records."
    assert _keys_in(sentence, ["0", "30", "40"]) == ("30", "40")
    with_zero = "In crates.csv (40 records), WEIGHT is blank in 0 records and 30 of 40 positive."
    assert _keys_in(with_zero, ["0", "30", "40"]) == ("0", "30", "40")


def test_values_fact_includes_zero_breakdown_in_keys_when_no_blanks(tmp_path):
    files = {"lamps.csv": b"LAMP_ID;WATT\n1;40\n2;0\n3;60\n4;0\n5;80\n"}
    found = recognized(tmp_path, "Are all WATT values positive in lamps.csv?", files, codetables_small_table_rows=0)
    facts = found.facts_for("values", "Are all WATT values positive in lamps.csv?", None, 5)
    assert len(facts) == 1
    assert "3 of 5 positive" in facts[0].sentence
    assert facts[0].keys == ("2 zero",)
    assert facts[0].refs == (RowRef("S1", None, "WATT"),)


def test_format_fact_reports_only_named_decimal_column_and_keeps_codec_as_primary_keys(tmp_path):
    payload = "TITLE;MASS_KG;TALL_CM;WIDE_CM\nRésumé;2,75;31,40;22,10\nAtlas;4,10;28,00;19,50\n".encode("cp1252")
    files = {"books.csv": payload}
    text = "Check the character encoding of books.csv and whether MASS_KG uses decimal commas like 2,75."
    found = recognized(tmp_path, text, files, codetables_small_table_rows=0)
    facts = found.facts_for("format", text, None, 5)
    assert len(facts) == 1
    assert "MASS_KG:" in facts[0].sentence and "2.75" in facts[0].sentence
    assert "TALL_CM:" not in facts[0].sentence and "WIDE_CM:" not in facts[0].sentence
    assert facts[0].keys == ("cp1252", "31")


def test_counts_labels_fact_highlights_named_label_in_first_fact_and_keys(tmp_path):
    rows = ["SHIP_ID;CARRIER"] + [f"{i};FASTCO" for i in range(10)] + [f"{10 + i};AIRBOX" for i in range(8)] + [
        f"{18 + i};PENDING" for i in range(4)] + ["22;SEAHAWK", "23;RAILWAY", "24;COURIER"]
    files = {"parcels.csv": ("\n".join(rows) + "\n").encode()}
    text = "List CARRIER labels in parcels.csv, specifically noting PENDING."
    found = recognized(tmp_path, text, files, codetables_small_table_rows=0, codetables_top_labels=2)
    facts = found.facts_for("counts", text, None, 5)
    assert facts and "including 'PENDING' on 4 records" in facts[0].sentence
    assert "4" in facts[0].keys and "PENDING" in facts[0].keys and "6" in facts[0].keys


def test_pairs_fact_combines_multiple_explicitly_named_coordinate_pairs_in_first_fact(tmp_path):
    text = "Give complete LAT/LON pairs and complete EAST_M/NORTH_M pairs in benches.csv."
    found = recognized(tmp_path, text)
    facts = found.facts_for("pairs", text, None, 5)
    assert len(facts) == 1
    assert "LAT/LON is complete in 3 records" in facts[0].sentence
    assert "EAST_M/NORTH_M is complete in 5 records" in facts[0].sentence
    assert facts[0].keys == ("3", "5", "LAT/LON", "EAST_M/NORTH_M")
    assert len(facts[0].refs) == 4


def test_link_gives_distinct_first_facts_for_join_part_and_named_non_key_part(tmp_path):
    part1 = "Which columns connect inspections.csv with plots.csv?"
    part2 = "Does WARD uniquely match rows across both tables?"
    found = recognized(tmp_path, f"{part1} {part2}", PLOT_FILES, codetables_small_table_rows=0)
    f1 = found.facts_for("link", part1, None, 5)
    f2 = found.facts_for("link", part2, None, 5)
    assert f1[0].sentence.startswith("To link inspections.csv to plots.csv, match STREET = STREET and PLOT = PLOT")
    assert f1[0].keys == ("STREET = STREET", "PLOT = PLOT")
    assert f2[0].sentence.startswith("WARD is not a key in plots.csv:")
    assert f2[0].refs == (RowRef("S2", None, "WARD"),)


def test_link_count_question_puts_overlap_numbers_in_keys_and_suppresses_doc_only_values(tmp_path):
    files = {
        **PLOT_FILES,
        "notes.md": b"PLOT : numeric registration number of the plot.\nWARD : ward name. N = North, S = South.\n",
    }
    text = "Check key matching across registered entries in inspections.csv and plots.csv for valid records."
    found = recognized(tmp_path, text, files, codetables_small_table_rows=0)
    sure = found.sure_kinds(text)
    assert sure == ["link"]
    facts = found.facts_for("link", text, None, 5)
    assert facts and facts[0].keys == ("1",)


def test_multi_column_keys_suppresses_noisy_counts_and_followup_count_part_inherits_keys(tmp_path):
    part1 = "Count distinct SEAT_NO and DISTRICT_NO entries in benches.csv."
    part2 = "Does that total give a single-item count?"
    found = recognized(tmp_path, f"{part1} {part2}", {"benches.csv": BENCHES.encode()})
    assert found.sure_kinds(part1) == ["keys"]
    assert found.sure_kinds(part2) == ["keys"]
    cfg = replace(settings().answering, family_part_facts=5)
    s1 = part_facts(found, part1, found.sure_kinds(part1), None, cfg)
    s2 = part_facts(found, part2, found.sure_kinds(part2), None, cfg)
    assert s1[0].topic == "keys" and s2[0].topic == "keys"


def test_entity_small_table_row_absorbs_big_table_absence_fact_and_descriptive_key(tmp_path):
    small = b"ZONE_ID;ZONE_NAME;INCLUDED;STATUS\n1;Northbrook;yes;updated weekly\n2;Southgate;yes;updated weekly\n3;Westmoor;no;not yet supplied\n"
    big = ("ZONE_NAME;ITEM\n" + "".join(f"Northbrook;A{i}\n" for i in range(15))
           + "".join(f"Southgate;B{i}\n" for i in range(15))).encode()
    files = {"zones.csv": small, "items.csv": big}
    found = recognized(tmp_path, "Is Westmoor absent from items.csv?", files, codetables_small_table_rows=25)
    facts = found.facts_for("entity", "Is Westmoor absent from items.csv?", None, 5)
    assert len(facts) == 1
    assert "row 3 (Westmoor)" in facts[0].sentence and "0 of 30 records" in facts[0].sentence
    assert facts[0].keys == ("not yet supplied",)
    assert len(facts[0].refs) == 2


def test_codes_absent_from_big_table_keeps_missing_code_numbers_in_keys(tmp_path):
    small = b"ZONE_ID;ZONE_NAME\n11;Northbrook\n12;Southgate\n13;Westmoor\n14;Eastwood\n"
    big = ("ZONE_ID;ITEM\n" + "".join(f"{11 + (i % 3)};A{i}\n" for i in range(30))).encode()
    files = {"zones.csv": small, "items.csv": big}
    found = recognized(tmp_path, "Is code for Eastwood present in items.csv?", files, codetables_small_table_rows=25)
    facts = found.facts_for("codes", "Is code for Eastwood present in items.csv?", None, 5)
    assert facts and facts[0].keys == ("14",)


def test_doc_only_entity_matching_named_table_stem_is_suppressed_when_another_kind_is_sure(tmp_path):
    files = {
        "riverside.csv": BENCHES.encode(),
        "dictionary.md": DICTIONARY.encode(),
    }
    text = "In riverside.csv, how many complete LAT and LON pairs exist?"
    found = via_provider(tmp_path, text, files, codetables_small_table_rows=0)
    assert found.sure_kinds(text) == ["pairs"]
