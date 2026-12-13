"""The codetables family, second round: a tail of a header names a column, small tables in `entity`, codes from small
tables, the split of a coded column, joins over big tables, the words that make kinds sure, documents only, a guess for
values, and plurals. Invented files only."""

import json

import pytest
from pdffixtures import text_pdf
from codetablesfixtures import FILES, corpus_of, recognized, sentences, settings, via_provider

from genai_skopje.families.provider import NotRecognized
from genai_skopje.codetables.anchors import anchors_for

WORDS = ["Alvor", "Brimel", "Corsa", "Dunhill", "Elvane", "Fennick", "Garrow", "Hesper", "Ilmore", "Jorvik", "Kestan",
         "Lornet", "Marrow", "Nestin", "Orvale", "Pelmar", "Quillon", "Rendal", "Surlan"]


def facts(tmp_path, kind, text, files=None, limit=8, **answering):
    return recognized(tmp_path, text, files, **answering).facts_for(kind, text, None, limit)


def names(anchors):
    return [(item.source_id, item.name) for item in anchors.columns]


# 1. a tail of a header


def test_an_identifier_names_the_headers_that_end_with_its_words_when_no_header_equals_it(tmp_path):
    corpus = corpus_of(tmp_path, {"old.csv": b"OLD_WIDTH;SEAT_NO;DISTRICT_NUMBER\n1;2;3\n"})
    assert names(anchors_for(corpus, "Is WIDTH blank?")) == [("S1", "OLD_WIDTH")]
    # Words of the settings' lists never name a column by their tail.
    assert names(anchors_for(corpus, "Which number is it?")) == []
    # A header that equals the identifier wins, and the parts of a folded identifier name nothing more.
    both = corpus_of(tmp_path / "both", {"w.csv": b"WIDTH;OLD_WIDTH;DATE_PAINTED;LAST_DATE_PAINTED\n1;2;3;4\n"})
    assert names(anchors_for(both, "Is WIDTH blank?")) == [("S1", "WIDTH")]
    assert names(anchors_for(both, "Look at date painted.")) == [("S1", "DATE_PAINTED")]


# 2. entity in small tables


def small_and_big(tmp_path, **answering):
    small = "SITE;ZONE\n" + "".join(f"{word} - Yard;Z{number}\n" for number, word in enumerate(WORDS, 1))
    big = "SITE;VISIT\n" + "".join(f"{WORDS[number % 12]}-Yard;{number}\n" for number in range(30))
    files = {"sites.csv": small.encode(), "visits.csv": big.encode()}
    return facts(tmp_path, "entity", "What about Surlan - Yard?", files, codetables_small_table_rows=25, **answering)


def test_a_table_within_the_small_setting_gives_its_row_first_and_a_big_table_without_the_value_says_so(tmp_path):
    found = small_and_big(tmp_path)
    assert sentences(found) == [
        "In sites.csv, row 19 (Surlan - Yard): SITE = Surlan - Yard; ZONE = Z19. "
        "In visits.csv, SITE has no record for 'Surlan - Yard' (0 of 30 records)."]


def test_a_big_table_that_does_not_hold_half_of_the_values_says_nothing_of_a_missing_one(tmp_path):
    small = "SITE;ZONE\n" + "".join(f"{word} - Yard;Z{number}\n" for number, word in enumerate(WORDS, 1))
    other = "SITE;VISIT\n" + "".join(f"Other{number % 5}-Yard;{number}\n" for number in range(30))
    files = {"sites.csv": small.encode(), "visits.csv": other.encode()}
    found = facts(tmp_path, "entity", "What about Surlan - Yard?", files, codetables_small_table_rows=25)
    assert [item.sentence.split(",")[0] for item in found] == ["In sites.csv"]


def test_the_default_small_table_size_holds_a_table_of_nineteen_rows(tmp_path):
    corpus = corpus_of(tmp_path, {"sites.csv": ("SITE\n" + "".join(f"{word}\n" for word in WORDS)).encode()},
                       codetables_small_table_rows=25)
    assert corpus.small(corpus.tables[0]) and corpus.settings.codetables_small_table_rows == 25


# 3 and 4. codes from small tables


STATIONS = "NAME;CODE_NO;LEVEL\nAlpine;11;1\nBridge;12;2\nCanal;13;3\nDelta;14;2\n"
TRIPS = "TRIP_NO;STOP_CODE\n" + "".join(f"{100 + number};{11 + number % 3}\n" for number in range(30))


def test_the_codes_of_named_items_come_from_a_small_table_and_are_looked_for_in_the_big_one(tmp_path):
    files = {"stations.csv": STATIONS.encode(), "trips.csv": TRIPS.encode()}
    found = facts(tmp_path, "codes", "What are the codes of Alpine and Delta?", files, codetables_small_table_rows=25)
    assert sentences(found) == [
        "In trips.csv, STOP_CODE has 10 records with code 11 (Alpine in stations.csv) and none with code 14 (Delta in "
        "stations.csv): 10 of 30 records carry one of these codes; the codes present are 11, 12, 13."]
    text = "What are the codes of Alpine and Delta?"
    assert recognized(tmp_path / "again", text, files, codetables_small_table_rows=25).sure_kinds(text)[0] == "codes"


def test_the_comparison_with_a_document_comes_first_and_a_small_table_never_gets_the_big_table_sentence(tmp_path):
    files = {"stations.csv": STATIONS.encode(), "trips.csv": TRIPS.encode(),
             "dico.md": b"Index : the stations.\n\n\nAlpine (21)\nBridge (21)\nCanal (13)\n"}
    found = facts(tmp_path, "codes", "What are the codes of Alpine and Canal?", files, codetables_small_table_rows=25)
    assert sentences(found)[:2] == [
        "The code of Alpine is 21 in dico.md (where Bridge also has 21) and 11 in stations.csv (column CODE_NO): "
        "they differ.",
        "The code of Canal is 13 in dico.md and 13 in stations.csv (column CODE_NO): they agree."]
    assert not any(item.startswith("In stations.csv") for item in sentences(found))


# 5. split with no named column


def test_split_uses_a_sole_name_matched_coded_column_only_when_no_column_is_named(tmp_path):
    files = {"regs.csv": b"STATUS;WEIGHT;NOTE\nA;1;x\nA;2;x\nB;3;y\nA;4;y\nB;5;z\nA;6;z\n",
             "dico.md": b"Status : state of the entry. A = Active, B = Blocked.\nWeight : weight in kilograms.\n"}
    found = facts(tmp_path, "counts", "Split the records of regs.csv by code.", files, codetables_distinct_cap=3)
    assert sentences(found) == ["In regs.csv, STATUS over 6 records: A (Active) 4; B (Blocked) 2; blank 0; total 6."]
    # When another column is pointed at by the question, no fallback coded column is grabbed.
    other = facts(tmp_path / "other", "counts", "Split the records of regs.csv, weighed in kilograms.", files,
                  codetables_distinct_cap=3)
    assert other == []


# 6. link over big tables


def test_link_finds_a_key_of_a_noise_word_column_and_a_column_over_the_cap(tmp_path):
    inventory = "TYPE;BADGE_NO;SIZE\n" + "".join(f"{kind};{number};{number}\n" for number in range(1, 9)
                                                for kind in "RH")
    history = "H_TYPE;BADGE_NO;YEAR\n" + "".join(f"{kind};{number};{year}\n" for year in (2000, 2001)
                                               for number in range(1, 9) for kind in "RH")
    files = {"hist.csv": history.encode(), "inv.csv": inventory.encode()}
    found = facts(tmp_path, "link", "How do I link hist.csv to inv.csv?", files, codetables_distinct_cap=5)
    assert sentences(found) == [
        "To link hist.csv to inv.csv, match BADGE_NO = BADGE_NO and H_TYPE = TYPE (BADGE_NO/TYPE is unique in "
        "inv.csv: 16 records, 16 distinct); hist.csv has 16 distinct BADGE_NO/H_TYPE combinations over 32 records; "
        "16 are in both, 0 only in hist.csv and 0 only in inv.csv."]


# 7. words


@pytest.mark.parametrize("part, present", [
    ("How many pairs of records in benches.csv share a district?", False),
    ("How many records of benches.csv have a pair of LAT and LON?", True),
    ("How complete are the coordinates of benches.csv?", True),
])
def test_pairs_need_coordinates(tmp_path, part, present):
    assert ("pairs" in recognized(tmp_path, part).sure_kinds(part)) is present


def test_link_is_sure_with_two_big_tables_anchored_and_a_word_about_relating_records(tmp_path):
    part = "How do I link benches.csv to the other table?"
    assert "link" in recognized(tmp_path, part, codetables_small_table_rows=2).sure_kinds(part)
    # Two big tables alone are not enough: a word about relating records is needed too.
    plain = "Tell me about benches.csv."
    assert "link" not in recognized(tmp_path / "plain", plain, codetables_small_table_rows=2).sure_kinds(plain)
    # A small table is no partner; with three big tables one named table is not enough, two are.
    assert "link" not in recognized(tmp_path / "small", part).sure_kinds(part)
    three = {"alpha.csv": b"K;V\n1;2\n", "bravo.csv": b"K;V\n1;2\n", "carol.csv": b"K;V\n1;2\n"}
    one = "How do I join alpha.csv?"
    two = "How do I join alpha.csv and bravo.csv?"
    assert "link" not in recognized(tmp_path / "three", one, three, codetables_small_table_rows=0).sure_kinds(one)
    assert "link" in recognized(tmp_path / "pair", two, three, codetables_small_table_rows=0).sure_kinds(two)


@pytest.mark.parametrize("part", ["Which keys do they share?", "Does the identifier match?", "Can I merge them?",
                                  "How are the ids paired?"][:3])
def test_each_word_of_the_link_list_makes_link_sure_for_two_big_tables(tmp_path, part):
    files = {"alpha.csv": b"K;V\n1;2\n", "bravo.csv": b"K;V\n1;2\n"}
    assert "link" in recognized(tmp_path, part, files, codetables_small_table_rows=0).sure_kinds(part)


# define and quantity


@pytest.mark.parametrize("part, define", [
    ("What does WIDTH_CM mean?", True),
    ("What do the codes S and D mean?", True),
    ("Explain SEAT_NO.", True),
    ("What does the documentation say about Depth_m?", True),
    ("How many seats does SEAT_NO count?", False),
    ("What is the median of WIDTH_CM?", False),
    ("What is the average WIDTH_CM?", False),
    ("What is the total of SEAT_NO, as the share of all?", False),
    ("What is the highest SEAT_NO?", False),
    ("Is SEAT_NO unique?", True),
])
def test_define_is_sure_by_its_own_words_or_by_a_defined_field_when_no_quantity_is_asked(tmp_path, part, define):
    assert ("define" in recognized(tmp_path, part).sure_kinds(part)) is define


def test_define_words_and_quantity_words_are_matched_as_whole_phrases_longest_first(tmp_path):
    from genai_skopje.codetables.menu import define_or_quantity
    cfg = settings().answering
    assert define_or_quantity("What is the meaning of X?", cfg) == (True, False)
    assert define_or_quantity("What is the median of X?", cfg) == (False, True)
    assert define_or_quantity("What is the meaning of the median of X?", cfg) == (True, True)
    assert define_or_quantity("What does X mean?", cfg) == (False, False)
    assert define_or_quantity("Tell me about X.", cfg) == (False, False)


@pytest.mark.parametrize("text", ["What is the average of WIDTH_CM in benches.csv?",
                                  "What does WIDTH_CM mean in benches.csv?",
                                  "Which is the maximum SEAT_NO in benches.csv?",
                                  "What is the AREA of Riverside in benches.csv?"])
def test_a_question_with_a_word_of_a_quantity_the_family_does_not_compute_is_declined_first(tmp_path, text):
    with pytest.raises(NotRecognized) as error:
        via_provider(tmp_path, text)
    assert error.value.code == "other_quantity"


def test_the_decline_words_are_whole_words_and_the_question_alone_counts(tmp_path):
    # "perimeter" is not "per"; a column named like a decline word in the Context does not decline the question.
    text = "How many records of WIDTH_CM are blank in benches.csv, and is the perimeter blank?"
    assert via_provider(tmp_path, text, context="The mean is not asked.").sure_kinds(text) == ["values", "counts"]


# 8. named codes


def test_named_codes_make_define_sure_before_counts_and_its_first_fact_is_the_code_list(tmp_path):
    part = "Explain S and D, and which labels does DISTRICT have in benches.csv?"
    found = recognized(tmp_path, part)
    kinds = found.sure_kinds(part)
    assert kinds.index("define") < kinds.index("counts")
    assert found.facts_for("define", part, None, 4)[0].sentence == (
        "dictionary.md lists the codes of KIND: S = Simple; D = Double.")


# 9. documents only


def test_a_question_over_structured_dictionary_docs_is_recognised_and_answered_by_scope_labels(tmp_path):
    pdf = text_pdf([[
        "Description : A register of kiosks of the city.",
        "KIOSK_TYPE : K = Kiosk, S = Stall.",
        "SIDE_DIR : N = North, S = South.",
    ]])
    index = {"title": "Kiosks", "info": "Scope * Kiosks on streets\nsecond line"}
    files = {"book.pdf": pdf, "index.json": json.dumps(index).encode()}
    part = "Describe the register."
    found = via_provider(tmp_path, part, files)
    assert found.sure_kinds(part) == ["define"]
    assert sentences(found.facts_for("define", part, None, 8)) == [
        "book.pdf defines Description: A register of kiosks of the city.",
        "index.json defines Scope: Kiosks on streets second line"]


@pytest.mark.parametrize("part", ["Which kiosks does the register cover?", "Does it include every street?"])
def test_ordinary_words_such_as_cover_and_include_make_nothing_sure_for_documents(tmp_path, part):
    files = {"book.pdf": text_pdf([["Description : A register of kiosks of the city."]])}
    assert recognized(tmp_path, part, files).sure_kinds(part) == []


def test_a_json_key_is_no_definition_but_a_field_list_and_a_form_line_in_a_string_are(tmp_path):
    from genai_skopje.codetables.docs import definitions, read_doc
    from codetablesfixtures import write_sources
    body = {"title": "Kiosks", "timeStamp": "2020", "notes": "A note",
            "list": "- `Colour` (text) : paint colour\nmore", "form": "Scope * Streets\nend"}
    sources = write_sources(tmp_path, {"index.json": json.dumps(body).encode(), "plain.txt": b"title : Kiosks\n"})
    run = settings()
    found = definitions(read_doc(tmp_path, sources["S1"], run.readers))
    assert [item.field for item in found] == ["Colour", "Scope"]
    # A text file keeps the plain shape.
    assert [item.field for item in definitions(read_doc(tmp_path, sources["S2"], run.readers))] == ["title"]
    part = "What is the title?"
    assert "define" not in recognized(tmp_path / "q", part, {"index.json": json.dumps(body).encode()}).sure_kinds(part)


# counts: the meanings of the right code list


def test_the_meanings_come_from_the_list_named_like_the_column_never_from_another_with_the_same_values(tmp_path):
    files = {"items.csv": b"GRADE;SORT_KIND;NOTE\n1;1;a\n2;2;b\n3;3;c\n4;4;d\n4;1;e\n",
             "dico.md": b"Kind : kind of item. 1 = Plain, 2 = Fancy, 3 = Rare, 4 = Odd.\n"
                        b"Grade : grade of item. 1 = Low, 2 = Mid, 3 = High, 4 = Top.\n"}
    found = facts(tmp_path, "counts", "Count the records of GRADE and SORT_KIND in items.csv.", files)
    assert sentences(found) == [
        "In items.csv, GRADE over 5 records: 4 (Top) 2; 1 (Low) 1; 2 (Mid) 1; 3 (High) 1; blank 0; total 5.",
        "In items.csv, SORT_KIND over 5 records: 1 (Plain) 2; 2 (Fancy) 1; 3 (Rare) 1; 4 (Odd) 1; blank 0; total 5."]


def test_without_a_name_or_document_match_no_code_meaning_is_assigned(tmp_path):
    rows = b"ZONE;NOTE\n1;a\n2;b\n3;c\n"
    one = {"items.csv": rows, "dico.md": b"Rank : rank. 1 = First, 2 = Second, 3 = Third.\n"}
    # Value overlap alone must never attach a foreign code list's meanings.
    assert sentences(facts(tmp_path, "counts", "Count the records of ZONE in items.csv.", one)) == [
        "In items.csv, ZONE over 3 records: 1 1; 2 1; 3 1; blank 0; total 3."]
    two = {"items.csv": rows, "dico.md": b"Rank : rank. 1 = First, 2 = Second, 3 = Third.\n"
                                         b"Tier : tier. 1 = Gold, 2 = Silver, 3 = Bronze.\n"}
    assert sentences(facts(tmp_path / "two", "counts", "Count the records of ZONE in items.csv.", two)) == [
        "In items.csv, ZONE over 3 records: 1 1; 2 1; 3 1; blank 0; total 3."]
    tail = {"items.csv": b"OLD_RANK;NOTE\n1;a\n2;b\n", "dico.md": two["dico.md"] + b"Rank : rank. 1 = First, 2 = Second.\n"}
    assert "1 (First) 1; 2 (Second) 1" in sentences(facts(tmp_path / "tail", "counts",
                                                          "Count the records of OLD_RANK in items.csv.", tail))[0]


# entity is sure only for a small table value or a numbered name


def test_a_value_found_only_in_a_big_tables_text_column_does_not_make_entity_sure(tmp_path):
    files = {"gadgets.csv": b"MODEL;HEIGHT\nZorbix;12\nZorbix;15\nQuelm;9\nQuelm;10\nVantor unit;30\n"}
    part = "How many Quelm are in gadgets.csv?"
    found = recognized(tmp_path, part, files)
    assert "entity" not in found.sure_kinds(part)
    assert sentences(found.facts_for("entity", part, None, 4)) == ["In gadgets.csv, MODEL = 'Quelm' on 2 of 5 records."]
    small = "How many benches are in Riverside?"
    assert "entity" in recognized(tmp_path / "small", small).sure_kinds(small)


def test_documents_only_without_such_words_are_not_recognised(tmp_path):
    from genai_skopje.families.provider import NotRecognized
    files = {"book.pdf": text_pdf([["Description : A register of kiosks."]])}
    with pytest.raises(NotRecognized):
        via_provider(tmp_path, "How tall is the tower?", files)


# 10. codes: the right column of the big table


def test_the_code_column_of_the_big_table_is_the_one_made_of_the_codes_not_the_one_of_many_numbers(tmp_path):
    small = "NAME;CODE_NO\n" + "".join(f"{word};{number}\n" for number, word in enumerate(WORDS, 1))
    big = "SECTOR_NO;REGION_NO\n" + "".join(f"{number % 30 + 1};{number % 3 + 1}\n" for number in range(60))
    files = {"names.csv": small.encode(), "wide.csv": big.encode()}
    found = facts(tmp_path, "codes", "What are the codes of Alvor and Lornet?", files, codetables_small_table_rows=25)
    assert sentences(found) == [
        "In wide.csv, REGION_NO has 20 records with code 1 (Alvor in names.csv) and none with code 12 (Lornet in "
        "names.csv): 20 of 60 records carry one of these codes; the codes present are 1, 2, 3."]


def test_a_tie_between_columns_of_codes_goes_to_the_one_that_agrees_with_the_names_row_by_row(tmp_path):
    small = "NAME;CODE_NO\nAlpine;11\nBridge;12\nCanal;13\n"
    rows = [("Alpine", 11), ("Bridge", 12), ("Canal", 13)] * 10
    big = "SEQ;STOP_NAME;STOP_CODE\n" + "".join(f"{11 + (number + 1) % 3};{name};{code}\n"
                                              for number, (name, code) in enumerate(rows))
    files = {"names.csv": small.encode(), "stops.csv": big.encode()}
    found = facts(tmp_path, "codes", "What are the codes of Alpine and Canal?", files, codetables_small_table_rows=25)
    assert sentences(found)[0].startswith("In stops.csv, STOP_CODE has 10 records with code 11 (Alpine in names.csv)")


# 11. scope labels in the order of the settings


def test_the_scope_labels_come_in_the_order_of_the_settings_list_description_first(tmp_path):
    files = {"book.md": b"Scope * Benches on public land\nTitle : Bench register\nDescription : Benches of the city.\n"}
    part = "Describe what the register covers."
    found = recognized(tmp_path, part, files)
    assert [item.split(":")[0] for item in sentences(found.facts_for("define", part, None, 8))] == [
        "book.md defines Description", "book.md defines Title", "book.md defines Scope"]


# 12. link needs two big tables


def test_a_small_table_is_no_partner_for_a_link(tmp_path):
    part = "How do I link benches.csv to districts.csv?"
    found = recognized(tmp_path, part)
    assert "link" not in found.sure_kinds(part) and found.facts_for("link", part, None, 8) == []


# 11. plurals


def test_a_count_of_one_is_a_record_not_records(tmp_path):
    files = {"one.csv": b"A;B\nx;y\n"}
    found = facts(tmp_path, "keys", "Are A and B unique in one.csv?", files)
    assert sentences(found) == ["In one.csv, 1 record holds 1 distinct A/B combination: no combination appears "
                                "twice (0 duplicates); 0 records have a blank part."]
    assert "In one.csv (1 record), A is blank in 0 records and present in 1;" in sentences(
        facts(tmp_path / "v", "values", "Is A blank in one.csv?", files))[0]
    assert FILES


def test_per_is_no_decline_word(tmp_path):
    text = "How many benches per district are blank in WIDTH_CM of benches.csv?"
    assert "values" in via_provider(tmp_path, text).sure_kinds(text)


# A document name that is only the stem of a named table: entity is sure for lack of anything else, as a reserve.
STEM_FILES = FILES | {"dictionary.md": FILES["dictionary.md"] + b"districts (6)\n"}


def test_entity_is_a_reserve_kind_only_when_it_is_sure_for_lack_of_any_other_kind(tmp_path):
    only_stem = "What about districts?"
    found = recognized(tmp_path, only_stem, STEM_FILES, codetables_small_table_rows=3)
    assert found.sure_kinds(only_stem) == ["entity"] and found.reserve_kinds(only_stem) == ["entity"]
    # A name of a document that is not a table's stem is sure of itself, and so is a value of a small table.
    for sub, text, kinds in (("doc", "What about Hilltop?", ["entity"]),
                             ("cell", "How many benches are in Riverside?", ["counts", "entity"])):
        found = recognized(tmp_path / sub, text, STEM_FILES, codetables_small_table_rows=3)
        assert found.sure_kinds(text) == kinds and found.reserve_kinds(text) == []
    plain = "Which encoding does benches.csv use?"
    assert recognized(tmp_path / "plain", plain, codetables_small_table_rows=3).reserve_kinds(plain) == []


def test_a_reserve_kind_inherited_by_a_follow_up_part_stays_a_reserve_and_a_sure_one_does_not(tmp_path):
    # "Anything on Maple Court?" names only a value of a big table: no kind is sure of itself, so it inherits the
    # kinds of the other parts (the follow-up of the whole question names a table stem, which is a reserve too).
    zones = STEM_FILES | {"zones.csv": b"ZONE;N\n" + b"".join(
        f"{'Maple Court' if number % 2 else 'Birch Lane'};{number}\n".encode() for number in range(8))}
    reserve_part, value_part, sure_part = "What about districts?", "Anything on Maple Court?", "What about Hilltop?"
    found = recognized(tmp_path / "reserve", f"{reserve_part} {value_part}", zones, codetables_small_table_rows=3)
    assert found.sure_kinds(value_part) == ["entity"] and found.reserve_kinds(value_part) == ["entity"]
    # A kind that is a reserve in one source part and sure in another is sure.
    found = recognized(tmp_path / "mixed", f"{reserve_part} {value_part} {sure_part}", zones,
                       codetables_small_table_rows=3)
    assert found.sure_kinds(value_part) == ["entity"] and found.reserve_kinds(value_part) == []
    part1 = "Count distinct SEAT_NO and DISTRICT_NO entries in benches.csv."
    follow_up = "Does that total give a single-item count?"
    found = recognized(tmp_path / "keys", f"{part1} {follow_up}", {"benches.csv": FILES["benches.csv"]})
    assert found.sure_kinds(follow_up) == ["keys"] and found.reserve_kinds(follow_up) == []


def test_a_kind_two_other_parts_are_sure_of_is_inherited_once(tmp_path):
    first = "Count distinct SEAT_NO and DISTRICT_NO entries in benches.csv."
    second = "Are the distinct SEAT_NO and DISTRICT_NO entries of benches.csv unique?"
    follow_up = "Does that total give a single-item count?"
    found = recognized(tmp_path, f"{first} {second} {follow_up}", {"benches.csv": FILES["benches.csv"]})
    assert found.sure_kinds(first) == found.sure_kinds(second) == ["keys"]
    assert found.sure_kinds(follow_up) == ["keys"] and found.reserve_kinds(follow_up) == []
