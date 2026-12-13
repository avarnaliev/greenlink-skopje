"""The kinds of facts of the codetables family on invented files: a register of park benches, a table of districts, the
dictionary of the register, and two tables of street plots. Kinds are also checked on other data than the benches, so
that no kind serves one set of files only."""

from pdffixtures import text_pdf
from codetablesfixtures import BENCHES, PLOT_FILES, recognized, sentences

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.codetables.menu import KINDS, SURE_ORDER

BENCH = "In benches.csv, "


def facts(tmp_path, kind, text, files=None, limit=8, **answering):
    found = recognized(tmp_path, text, files, **answering)
    return found.facts_for(kind, text, None, limit)


def test_the_menu_has_the_nine_kinds_and_the_sure_order_names_each_once():
    assert [kind.id for kind in KINDS] == ["format", "values", "keys", "pairs", "counts", "link", "codes", "entity",
                                           "define"]
    assert sorted(SURE_ORDER) == sorted(kind.id for kind in KINDS)
    assert all(kind.description and "bench" not in kind.description for kind in KINDS)


def test_an_unknown_kind_and_a_zero_limit_give_nothing(tmp_path):
    found = recognized(tmp_path, "Which encoding does benches.csv use?")
    assert found.facts_for("bogus", "x", None, 5) == []
    assert found.facts_for("format", "Which encoding does benches.csv use?", None, 0) == []


# ---------------------------------------------------------------------------------------------------- format


def test_format_of_a_utf8_file_with_a_decimal_comma_column(tmp_path):
    found = facts(tmp_path, "format", "Which encoding does benches.csv use, and how does DEPTH_M write numbers?")
    assert sentences(found) == [
        "benches.csv decodes completely as UTF-8. DEPTH_M: 4 of 5 values are a number with a comma followed by one "
        "or two digits, and 0 values have a comma followed by three digits; the first value '12,50' read with a "
        "decimal comma is 12.50."]
    assert found[0].refs == (RowRef("S1", None, ""), RowRef("S1", None, "DEPTH_M"))


def test_format_of_a_file_that_is_not_utf8_names_the_codec_and_the_first_bad_byte(tmp_path):
    files = {"cafes.csv": "NAME;N\nCafé;1\n".encode("cp1252")}
    found = facts(tmp_path, "format", "Which encoding does the file use?", files)
    assert sentences(found) == ["cafes.csv does not decode as UTF-8 (the first invalid byte is at offset 10); it "
                                "decodes completely as cp1252 (Windows-1252, Western European); the first "
                                "non-ASCII word reads 'Café'."]
    assert found[0].value == 10


def test_a_number_pattern_in_the_question_adds_every_decimal_comma_column(tmp_path):
    found = facts(tmp_path, "format", "Is 12,00 a number in benches.csv?")
    assert "DEPTH_M: 4 of 5 values are a number with a comma followed by one or two digits" in found[0].sentence
    plain = facts(tmp_path, "format", "Which encoding does benches.csv use?")
    assert "decimal comma" not in plain[0].sentence


def test_format_names_the_named_table_only_and_all_when_none_is_named(tmp_path):
    named = facts(tmp_path, "format", "Which encoding does districts.csv use?")
    assert [item.sentence.split()[0] for item in named] == ["districts.csv"]
    every = facts(tmp_path, "format", "Which encoding do the csv files use?")
    assert [item.sentence.split()[0] for item in every] == ["benches.csv", "districts.csv"]


# ---------------------------------------------------------------------------------------------------- values


def test_values_of_a_named_column_in_every_table_that_has_it_the_named_table_first(tmp_path):
    found = facts(tmp_path, "values", "How many records of WIDTH_CM are blank in benches.csv?")
    assert sentences(found) == [
        "In benches.csv (8 records), WIDTH_CM is blank in 1 record and present in 7; zero or negative: 2 (1 zero, "
        "1 negative); 4 of 8 positive; 1 not numeric."]
    both = facts(tmp_path, "values", "How many records of DISTRICT_NO are blank in districts.csv?")
    assert [item.sentence.split(",")[0] for item in both] == ["In districts.csv (3 records)",
                                                              "In benches.csv (8 records)"]
    assert both[0].value == 0 and both[0].unit == "count"


def test_values_by_the_documents_when_the_part_names_no_column(tmp_path):
    found = facts(tmp_path, "values", "How many records are blank, counted in centimetres?")
    assert found[0].sentence.startswith("In benches.csv (8 records), WIDTH_CM is blank in 1 record")


# ------------------------------------------------------------------------------------------------------ keys


def test_keys_count_distinct_combinations_and_the_codetables_that_repeat_one(tmp_path):
    found = facts(tmp_path, "keys", "Does benches.csv repeat a SEAT_NO and DISTRICT_NO combination?")
    assert sentences(found)[0] == (
        "In benches.csv, 8 records hold 7 distinct SEAT_NO/DISTRICT_NO combinations: 1 record repeats a combination "
        "(1 combination appears more than once); 0 records have a blank part.")
    assert found[0].value == 7


def test_keys_with_no_repeat_and_with_a_blank_part_on_other_data(tmp_path):
    files = {"stock.csv": b"SHELF,ITEM\nA1,bolt\nA2,nut\nA3,\n"}
    found = facts(tmp_path, "keys", "Are SHELF and ITEM unique in stock.csv?", files)
    assert sentences(found) == ["In stock.csv, 3 records hold 3 distinct SHELF/ITEM combinations: no combination "
                                "appears twice (0 duplicates); 1 record has a blank part."]


# ----------------------------------------------------------------------------------------------------- pairs


def test_pairs_named_first_then_the_other_coordinate_pairs(tmp_path):
    found = facts(tmp_path, "pairs", "In benches.csv, how many records have LAT and LON?")
    assert sentences(found) == [
        "In benches.csv (8 records), LAT/LON is complete in 3 records; only LAT in 1, only LON in 1, both blank in 3.",
        "In benches.csv (8 records), EAST_M/NORTH_M is complete in 5 records; only EAST_M in 2, only NORTH_M in 0, "
        "both blank in 1."]


def test_pairs_without_a_named_pair_lists_every_pair_in_header_order(tmp_path):
    found = facts(tmp_path, "pairs", "How complete are the coordinates in benches.csv?")
    assert [item.sentence.split(", ")[1].split(" is")[0] for item in found] == ["EAST_M/NORTH_M", "LAT/LON"]


def test_pairs_on_other_names_and_a_named_pair_that_is_not_a_known_partner(tmp_path):
    files = {"wells.csv": b"PT_X,PT_Y,DEPTH\n1,2,3\n4,,5\n,,6\n"}
    found = facts(tmp_path, "pairs", "How many wells have PT_X and PT_Y?", files)
    assert sentences(found) == ["In wells.csv (3 records), PT_X/PT_Y is complete in 1 record; only PT_X in "
                                "1, only PT_Y in 0, both blank in 1."]
    odd = {"wells.csv": b"LAT,EAST,DEPTH\n1,2,3\n"}
    found = facts(tmp_path, "pairs", "How many wells have LAT and EAST?", odd)
    assert sentences(found)[0].startswith("In wells.csv (1 record), LAT/EAST is complete in 1 record")


# ----------------------------------------------------------------------------------------------------- split


def test_split_of_a_named_coded_column_gives_the_meaning_of_each_code(tmp_path):
    found = facts(tmp_path, "counts", "How many records of KIND are there in benches.csv?")
    assert sentences(found) == [f"{BENCH}KIND over 8 records: S (Simple) 5; D (Double) 3; blank 0; total 8."]


def test_split_finds_the_coded_column_itself_when_none_is_named(tmp_path):
    found = facts(tmp_path, "counts", "Split the records of benches.csv by code.")
    assert sentences(found)[0] == f"{BENCH}KIND over 8 records: S (Simple) 5; D (Double) 3; blank 0; total 8."
    # Only a column whose values are codes of a list is taken: no other table gives one.
    assert len(found) == 1


def test_split_of_an_all_blank_column_says_there_is_no_value(tmp_path):
    files = {"regs.csv": b"CODE;NOTE\n;a\n;b\n"}
    found = facts(tmp_path, "counts", "How many records of CODE are there in regs.csv?", files)
    assert sentences(found) == ["In regs.csv, CODE is blank in all 2 records: there is no value to split by."]


# ---------------------------------------------------------------------------------------------------- labels


def test_labels_of_a_named_text_column_and_of_a_named_label(tmp_path):
    found = facts(tmp_path, "counts", "How many labels does DISTRICT have in benches.csv, and how many benches are "
                                      "in Upper Ford?")
    assert sentences(found)[0] == (f"{BENCH}DISTRICT has 3 distinct labels over 8 records (including 'Upper Ford' on "
                                   "2 records); the most common are Riverside (3), Old Mill (3), Upper Ford (2).")
    assert f"{BENCH}the label 'Upper Ford' of DISTRICT is on 2 records." in sentences(found)


def test_labels_listed_are_cut_at_the_setting_and_a_column_over_the_cap_says_so(tmp_path):
    found = facts(tmp_path, "counts", "Which labels does DISTRICT have in benches.csv?", codetables_top_labels=1)
    assert sentences(found)[0].endswith("the most common are Riverside (3).")
    capped = facts(tmp_path, "counts", "Which labels does DISTRICT have in benches.csv?", codetables_distinct_cap=2)
    assert not any("DISTRICT" in sentence for sentence in sentences(capped))


def test_a_named_label_alone_gives_its_count_from_the_column_that_holds_it(tmp_path):
    found = facts(tmp_path, "counts", "How many benches carry the label Old Mill?")
    assert sentences(found) == [f"{BENCH}the label 'Old Mill' of DISTRICT is on 3 records."]


# ------------------------------------------------------------------------------------------- join and overlap


def test_link_gives_the_key_with_its_overlap_in_one_sentence_then_the_columns_that_are_not_keys(tmp_path):
    found = facts(tmp_path, "link", "How do I link inspections.csv to plots.csv?", PLOT_FILES)
    assert sentences(found) == [
        "To link inspections.csv to plots.csv, match STREET = STREET and PLOT = PLOT (STREET/PLOT is unique in "
        "plots.csv: 5 records, 5 distinct); inspections.csv has 4 distinct STREET/PLOT combinations over 5 records; "
        "4 are in both, 0 only in inspections.csv and 1 only in plots.csv.",
        "WARD is not a key in plots.csv: 2 distinct values over 5 records; the most common is on 3 records."]
    assert found[0].value == 4


def test_link_names_the_table_where_the_key_is_unique_second(tmp_path):
    found = facts(tmp_path, "link", "How do I link plots.csv to inspections.csv?", PLOT_FILES)
    assert found[0].sentence.startswith("To link inspections.csv to plots.csv, match STREET = STREET and PLOT = PLOT")


def test_link_on_a_single_column_and_without_a_key(tmp_path):
    found = facts(tmp_path, "link", "How do I link benches.csv to districts.csv?", codetables_small_table_rows=2)
    assert sentences(found) == [
        "To link benches.csv to districts.csv, match DISTRICT = DISTRICT (DISTRICT is unique in districts.csv: "
        "3 records, 3 distinct); benches.csv has 3 distinct DISTRICT combinations over 8 records; 3 are in both, 0 "
        "only in benches.csv and 0 only in districts.csv."]
    files = {"first.csv": b"CITY,X\nalpha,1\nalpha,2\nbeta,3\n", "second.csv": b"CITY,Y\nalpha,1\nbeta,2\nbeta,3\n"}
    found = facts(tmp_path, "link", "How do I link first.csv to second.csv?", files, codetables_small_table_rows=2)
    assert sentences(found) == ["CITY is not a key in second.csv: 2 distinct values over 3 records; the most common "
                                "is on 2 records."]


def test_link_gives_nothing_for_tables_that_share_nothing(tmp_path):
    files = {"first.csv": b"CITY,X\nalpha,1\n", "second.csv": b"TOWN,Y\ngamma,1\n"}
    assert facts(tmp_path, "link", "How do I link first.csv to second.csv?", files, codetables_small_table_rows=0) == []


# ------------------------------------------------------------------------------------------------------ codes


def test_codes_compare_the_document_with_a_small_table_and_look_in_the_big_table(tmp_path):
    found = facts(tmp_path, "codes", "What are the codes of Riverside, Old Mill and Hilltop?")
    assert sentences(found) == [
        "The code of Riverside is 1 in dictionary.md (where Upper Ford also has 1) and 1 in districts.csv (column "
        "DISTRICT_NO): they agree.",
        "The code of Old Mill is 2 in dictionary.md and 5 in districts.csv (column DISTRICT_NO): they differ.",
        "In benches.csv, DISTRICT_NO has 3 records with code 1 (Riverside in dictionary.md), 3 with code 2 (Old Mill "
        "in dictionary.md) and none with code 4 (Hilltop in dictionary.md): 6 of 8 records carry one of these "
        "codes; the codes present are 1, 2, 3."]
    assert found[0].refs[0] == RowRef("S3", 13, "#line")


def test_codes_absent_from_every_record(tmp_path):
    found = facts(tmp_path, "codes", "What is the code of Hilltop?")
    assert sentences(found) == ["In benches.csv, DISTRICT_NO has no record with code 4 (Hilltop in dictionary.md): "
                                "not present in any of 8 records; the codes present are 1, 2, 3."]


# ----------------------------------------------------------------------------------------------------- entity


def test_entity_rows_of_small_tables_first_then_counts_in_big_tables(tmp_path):
    found = facts(tmp_path, "entity", "What does the register say about Riverside?")
    assert sentences(found) == [
        "In districts.csv, row 1 (Riverside): DISTRICT_NO = 1; DISTRICT = Riverside; AREA_HA = 15.",
        f"{BENCH}DISTRICT = 'Riverside' on 3 of 8 records."]
    assert found[0].refs == (RowRef("S2", 1, ""),) and found[1].value == 3


def test_entity_on_other_data_and_the_limit(tmp_path):
    files = {"gadgets.csv": b"MODEL,HEIGHT\nZorbix,12\nZorbix,15\nQuelm,9\nQuelm,10\nVantor unit,30\n"}
    found = facts(tmp_path, "entity", "How many Quelm are in gadgets.csv?", files)
    assert sentences(found) == ["In gadgets.csv, MODEL = 'Quelm' on 2 of 5 records."]
    both = facts(tmp_path, "entity", "How many Quelm and Zorbix are in gadgets.csv?", files)
    assert len(both) == 2 and len(facts(tmp_path, "entity", "How many Quelm and Zorbix are in gadgets.csv?", files,
                                        limit=1)) == 1


# ----------------------------------------------------------------------------------------------------- define


def test_define_the_named_fields_in_the_order_of_mention(tmp_path):
    found = facts(tmp_path, "define", "What do Depth_m and Width_cm mean?")
    assert sentences(found) == [
        "dictionary.md defines Depth_m: depth of the seat, in metres, written with a decimal comma.",
        "dictionary.md defines Width_cm: width of the seat in centimetres."]
    assert found[0].refs == (RowRef("S3", 10, "#line"),)


def test_define_cuts_a_long_definition_at_a_word(tmp_path):
    found = facts(tmp_path, "define", "What does Width_cm mean?", codetables_definition_chars=20)
    assert sentences(found) == ["dictionary.md defines Width_cm: width of the seat in"]


def test_define_lists_the_named_codes(tmp_path):
    found = facts(tmp_path, "define", "What do the codes S and D stand for?")
    assert sentences(found) == ["dictionary.md lists the codes of KIND: S = Simple; D = Double."]


def test_define_with_no_field_named_gives_the_general_description(tmp_path):
    found = facts(tmp_path, "define", "What does dictionary.md say about the register as a whole?")
    assert sentences(found) == ["dictionary.md defines Description: A register of the park benches of the city.",
                                "dictionary.md defines Scope: Benches on public land"]


def test_define_over_a_pdf_dictionary_cites_the_page(tmp_path):
    pages = [["Cover page"], ["Colour : paint colour of the bench.", "Height_cm : height in centimetres."]]
    files = {"benches.csv": BENCHES.encode(), "lexicon.pdf": text_pdf(pages)}
    found = facts(tmp_path, "define", "What does Height_cm mean?", files)
    assert sentences(found) == ["lexicon.pdf defines Height_cm: height in centimetres."]
    assert found[0].refs == (RowRef("S2", 2, "#page"),)
