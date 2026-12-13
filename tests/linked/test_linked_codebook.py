"""The codebook reader (F03, step 1): synthetic workbook and CSV, generic invented names."""

import time
import tracemalloc
from dataclasses import replace

import pytest
from codebookfixtures import WORKBOOK_NAME, workbook, workbook_bytes, workbook_of_xml
from genai_skopje.config import load_reader_settings
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.codebook import (LABEL_SEPARATOR, Codebook, CodeEntry, CodebookSettings, codebook_facts, codebook_from_rows,
                                          read_codebook, table_names)
from genai_skopje.readers import Input
from genai_skopje.readers.tables import _records

READER = load_reader_settings()


@pytest.fixture(scope="module")
def book():
    return read_codebook(Input.from_bytes(workbook_bytes(), WORKBOOK_NAME), READER)


def test_every_sheet_is_read_and_the_one_without_header_is_skipped(book):
    assert book.source == "survey_2019"
    assert book.skipped == ("Readme",)
    assert {entry.sheet for entry in book.entries} == {"Codes 2021", "Codes 2018"}
    assert len(book.entries) == 11 + 2


def test_header_on_the_third_row_and_sheet_year_differs_from_file_year(book):
    first = book.entries[0]
    assert (first.table, first.field, first.code, first.label, first.sheet, first.row) == (
        "loan", "kind", "1", "Novel", "Codes 2021", 4)
    assert book.ref(first) == RowRef(file="survey_2019:Codes 2021", row=4, field="")


def test_header_beyond_the_allowed_rows_is_skipped():
    limited = read_codebook(Input.from_bytes(workbook_bytes(), WORKBOOK_NAME), READER,
                            CodebookSettings(max_header_rows=2))
    assert set(limited.skipped) == {"Codes 2021", "Readme"}
    assert {entry.sheet for entry in limited.entries} == {"Codes 2018"}


def test_codes_are_canonical_numbers_and_versions_are_never_merged(book):
    versions = [e for e in book.entries if e.field == "kind" and e.code == "2"]
    assert [(e.sheet, e.label, e.note) for e in versions] == [
        ("Codes 2021", "Essay", ""), ("Codes 2018", "Essay or article", "version 2018")]
    assert book.codes("loan", "kind") == {"1": "Novel", "2": "Essay | Essay or article", "3": "Poetry",
                                           "4": "Other"}


def test_conflicts_list_the_two_labels_and_where_they_come_from(book):
    (conflict,) = book.conflicts
    assert (conflict.table, conflict.field, conflict.code) == ("loan", "kind", "2")
    assert conflict.labels == ("Essay", "Essay or article")
    assert [(e.sheet, e.row) for e in conflict.entries] == [("Codes 2021", 5), ("Codes 2018", 2)]
    assert book.conflicts_of("loan", "return_state") == ()


def test_no_data_code_is_found_by_its_label_not_its_number(book):
    assert book.missing("loan", "return_state") == frozenset({"7"})
    assert book.missing("loan", "kind") == frozenset()
    assert book.missing("book", "audience") == frozenset()


def test_field_for_every_table_applies_to_any_table_and_a_blank_field_continues_the_one_above(book):
    expected = {"1": "Monday", "2": "Tuesday", "8": "Not applicable"}
    assert book.codes("loan", "dow") == expected
    assert book.codes("anything_else", "dow") == expected
    assert book.missing("book", "dow") == frozenset({"8"})


def test_unknown_table_or_field_gives_nothing_and_does_not_raise(book):
    assert book.codes("loan", "nope") == {}
    assert book.codes("book", "kind") == {}
    assert book.codes("", "kind") == {}
    assert book.missing("loan", "nope") == frozenset()
    assert codebook_facts(book, "loan", "nope", 5) == []


def test_field_and_table_names_ignore_case_and_blanks(book):
    assert book.codes(" LOAN ", " Return_State ") == {"1": "Overdue", "2": "Returned on time", "7": "Not recorded"}


def test_table_matching_is_exact_first_then_one_contains_the_other():
    assert table_names("loan", ["loan", "loan_log"]) == {"loan"}
    assert table_names("loan_log_2020", ["loan", "book"]) == {"loan"}
    assert table_names("lo", ["loan", "book"]) == {"loan"}
    assert table_names("reader", ["loan", "book"]) == set()
    assert table_names("", ["loan"]) == set()


def test_table_of_the_codebook_replaces_the_shared_entry_for_the_same_code():
    rows = {"s": [(1, ["Table", "Field", "Code", "Label"]), (2, ["", "kind", "1", "Shared"]),
                  (3, ["", "kind", "2", "Shared two"]), (4, ["loan", "kind", "1", "Own"])]}
    book = codebook_from_rows("c", rows)
    assert book.codes("loan_log", "kind") == {"1": "Own", "2": "Shared two"}
    assert book.codes("book", "kind") == {"1": "Shared", "2": "Shared two"}
    assert book.conflicts == ()


def test_codebook_without_table_column_and_optional_note_column():
    rows = {"s": [(1, ["variable", "value", "description"]), (2, ["kind", "1", "Novel"]),
                  (3, ["kind", "9", "Unknown"]), (4, ["kind", "", "no code"]), (5, ["", "", ""])]}
    book = codebook_from_rows("c", rows)
    assert [(e.table, e.code, e.note) for e in book.entries] == [("", "1", ""), ("", "9", "")]
    assert book.codes("any", "kind") == {"1": "Novel", "9": "Unknown"}
    assert book.missing("any", "kind") == frozenset({"9"})


def test_the_same_label_twice_is_not_a_conflict():
    rows = {"a": [(1, ["field", "code", "label"]), (2, ["kind", "1", "Essay"])],
            "b": [(1, ["field", "code", "label"]), (2, ["kind", "1", "  essay "])]}
    book = codebook_from_rows("c", rows)
    assert len(book.entries) == 2 and book.conflicts == ()
    assert book.codes("t", "kind") == {"1": "Essay"}


@pytest.mark.parametrize("label, is_missing", [
    ("Unknown", True), ("not known", True), ("Missing value", True), ("No data", True), ("N/A", True),
    ("Out of range", True), ("INVALID", True), ("Not stated", True), ("Don't know", True),
    ("Known", False), ("Unknowable thing", False), ("Data", False), ("Range", False)])
def test_missing_phrases_match_whole_words_of_the_label(label, is_missing):
    book = codebook_from_rows("c", {"s": [(1, ["field", "code", "label"]), (2, ["f", "5", label])]})
    assert book.missing("t", "f") == (frozenset({"5"}) if is_missing else frozenset())


def test_missing_phrases_come_from_the_settings():
    rows = {"s": [(1, ["field", "code", "label"]), (2, ["f", "5", "Skipped by respondent"]), (3, ["f", "6", "Unknown"])]}
    custom = CodebookSettings(missing_phrases=("skipped",))
    assert codebook_from_rows("c", rows, custom).missing("t", "f") == frozenset({"5"})


def test_header_words_come_from_the_settings():
    rows = {"s": [(1, ["colonne", "chiffre", "texte"]), (2, ["f", "1", "One"])]}
    assert codebook_from_rows("c", rows).entries == ()
    custom = replace(CodebookSettings(), field_words=("colonne",), code_words=("chiffre",), label_words=("texte",))
    assert codebook_from_rows("c", rows, custom).codes("t", "f") == {"1": "One"}


def test_a_header_cell_with_extra_words_still_finds_its_role():
    rows = {"s": [(1, ["Variable name", "Code value", "Label text", "Table name"]), (2, ["f", "1", "One", "tt"])]}
    book = codebook_from_rows("c", rows)
    assert [(e.table, e.field, e.code, e.label) for e in book.entries] == [("tt", "f", "1", "One")]


def test_csv_codebook_with_semicolons_bom_and_header_below_a_title():
    text = "﻿Code lists\nTable;Field;Code;Label;Note\nloan;kind;01;Novel;\nloan;kind;9;Unknown;v2\n"
    book = read_codebook(Input.from_bytes(text.encode("utf-8"), "Lists.CSV"), READER)
    assert book.source == "lists"
    assert book.codes("loan", "kind") == {"1": "Novel", "9": "Unknown"}
    assert book.missing("loan", "kind") == frozenset({"9"})
    assert book.ref(book.entries[1]) == RowRef(file="lists", row=3, field="")  # the rows of the table reader: the title is row 0
    assert book.entries[1].note == "v2"


def test_csv_codebook_rows_skip_blank_lines_and_empty_records_as_the_table_reader_does():
    text = "table,field,code,label\n\nloan,kind,1,Novel\n,,,\nloan,kind,9,Unknown\n"
    inp = Input.from_bytes(text.encode("utf-8"), "lists.csv")
    book = read_codebook(inp, READER)
    assert [entry.row for entry in book.entries] == [1, 2]
    records = dict(_records(inp, READER))
    assert [records[entry.row][3] for entry in book.entries] == ["Novel", "Unknown"]


def test_a_csv_codebook_in_cp1251_keeps_its_labels():
    text = "table,field,code,label\nloan,kind,1,Роман\nloan,kind,2,Поезија\nloan,kind,9,Непознато\n"
    book = read_codebook(Input.from_bytes(text.encode("cp1251"), "lists.csv"),
                         replace(READER, text_encodings=("utf-8", "cp1251")))
    assert book.codes("loan", "kind") == {"1": "Роман", "2": "Поезија", "9": "Непознато"}


def test_empty_csv_and_damaged_workbook_give_an_empty_codebook_and_say_why():
    empty = read_codebook(Input.from_bytes(b"", "none.csv"), READER)
    assert empty.entries == () and empty.skipped == ("",)
    damaged = read_codebook(Input.from_bytes(b"this is not a zip file", "broken.xlsx"), READER)
    assert damaged.entries == () and damaged.skipped[0].startswith("unreadable")


def test_workbook_with_only_a_title_is_skipped():
    data = workbook({"Sheet1": {1: ["Just a title"]}})
    book = read_codebook(Input.from_bytes(data, "titles.xlsx"), READER)
    assert book.skipped == ("Sheet1",) and book.entries == ()


def test_facts_list_codes_missing_and_conflicts_with_refs(book):
    facts = codebook_facts(book, "loan", "kind", 10)
    names = [fact.name for fact in facts]
    assert names == [
        "number of codes of field kind of table loan",
        "label of code 1 of field kind of table loan", "label of code 2 of field kind of table loan",
        "label of code 3 of field kind of table loan", "label of code 4 of field kind of table loan",
        "conflicting labels of code 2 of field kind of table loan"]
    assert {fact.topic for fact in facts} == {"codebook"}
    assert (facts[0].value, facts[0].unit) == (4, "count")
    assert facts[1].value == "Novel"
    assert facts[1].refs == (RowRef("survey_2019:Codes 2021", 4, ""),)
    assert facts[2].value == "Essay | Essay or article" and facts[2].note == "version 2018"
    assert facts[2].refs == (RowRef("survey_2019:Codes 2021", 5, ""), RowRef("survey_2019:Codes 2018", 2, ""))
    assert facts[-1].value == "Essay | Essay or article"
    assert facts[-1].note == "the codebook says different things in: Codes 2021, Codes 2018"


def test_facts_name_the_no_data_codes_and_cut_to_the_limit(book):
    facts = codebook_facts(book, "loan", "return_state", 2)
    assert [f.name for f in facts] == [
        "number of codes of field return_state of table loan", "label of code 1 of field return_state of table loan",
        "label of code 2 of field return_state of table loan",
        "codes of field return_state of table loan whose label means no data"]
    assert facts[0].value == 3
    assert facts[-1].value == "7"
    assert facts[-1].refs == (RowRef("survey_2019:Codes 2021", 9, ""),)
    assert [f.name for f in codebook_facts(book, "loan", "return_state", 0)][1:] == [
        "codes of field return_state of table loan whose label means no data"]


def test_facts_of_a_shared_field_say_any_table_and_sort_numbers_numerically():
    rows = {"s": [(1, ["field", "code", "label"]), (2, ["f", "10", "Ten"]), (3, ["f", "9", "Nine"]),
                  (4, ["f", "b", "Bee"]), (5, ["f", "-1", "Minus"])]}
    facts = codebook_facts(codebook_from_rows("c", rows), "", "f", 10)
    assert [f.name.split(" of field")[0] for f in facts][1:] == [
        "label of code -1", "label of code 9", "label of code 10", "label of code b"]
    assert facts[0].name == "number of codes of field f of table (any)"



def test_labels_of_one_code_are_joined_by_the_documented_separator(book):
    assert LABEL_SEPARATOR == " | "
    assert book.codes("loan", "kind")["2"].split(LABEL_SEPARATOR) == ["Essay", "Essay or article"]


def test_a_row_with_one_far_right_cell_does_not_widen_every_row():
    header = '<row r="1">' + "".join(
        f'<c r="{col}1" t="inlineStr"><is><t>{text}</t></is></c>'
        for col, text in zip("ABC", ["Field", "Code", "Label"], strict=True)) + '<c r="ZZZ1"><v>1</v></c></row>'
    rows = "".join(f'<row r="{n}"><c r="A{n}" t="inlineStr"><is><t>kind</t></is></c><c r="B{n}"><v>{n}</v></c>'
                   f'<c r="C{n}" t="inlineStr"><is><t>L{n}</t></is></c><c r="ZZZ{n}"><v>1</v></c></row>'
                   for n in range(2, 3001))
    data = workbook_of_xml(header + rows)
    started = time.perf_counter()
    book = read_codebook(Input.from_bytes(data, "wide.xlsx"), READER)
    seconds = time.perf_counter() - started
    assert len(book.entries) == 2999 and book.codes("t", "kind")["2999"] == "L2999"
    assert seconds < 3
    tracemalloc.start()
    read_codebook(Input.from_bytes(data, "wide.xlsx"), READER)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 50_000_000


def test_a_blank_field_cell_continues_the_table_and_the_field_above_and_a_blank_table_means_every_table():
    rows = {"s": [(1, ["Table", "Field", "Code", "Label"]), (2, ["alpha", "kind", "1", "A"]),
                  (3, ["", "", "2", "B"]), (4, ["beta", "kind", "1", "U"])]}
    book = codebook_from_rows("c", rows)
    assert book.codes("beta", "kind") == {"1": "U"}
    assert book.codes("alpha", "kind") == {"1": "A", "2": "B"}
    shared = codebook_from_rows("c", {"s": [(1, ["Table", "Field", "Code", "Label"]), (2, ["alpha", "kind", "1", "A"]),
                                            (3, ["", "other", "1", "Z"])]})
    assert shared.codes("beta", "other") == {"1": "Z"}
    assert shared.codes("beta", "kind") == {}


def test_a_blank_field_with_its_own_table_takes_only_the_field_from_above():
    rows = {"s": [(1, ["Table", "Field", "Code", "Label"]), (2, ["event", "kind", "1", "A"]),
                  (3, ["unit", "", "2", "B"]), (4, ["", "", "3", "C"])]}
    book = codebook_from_rows("c", rows)
    assert book.codes("unit", "kind") == {"2": "B", "3": "C"}  # a row with both blank continues the row above it
    assert book.codes("event", "kind") == {"1": "A"}


def test_a_csv_field_over_the_parser_limit_gives_an_unreadable_codebook_and_does_not_raise():
    text = "field,code,label\nkind,1," + "x" * (READER.max_csv_field_chars + 1) + "\n"
    book = read_codebook(Input.from_bytes(text.encode("utf-8"), "huge.csv"), READER)
    assert book.entries == () and book.skipped[0].startswith("unreadable")


def test_a_file_over_the_size_limit_is_not_read_and_says_why():
    data = workbook_bytes()
    small = read_codebook(Input.from_bytes(data, WORKBOOK_NAME), READER, CodebookSettings(max_bytes=len(data) - 1))
    assert small.entries == () and small.skipped[0].startswith("unreadable") and "limit" in small.skipped[0]
    exact = read_codebook(Input.from_bytes(data, WORKBOOK_NAME), READER, CodebookSettings(max_bytes=len(data)))
    assert len(exact.entries) == 13


def test_codebook_fact_sentences_give_the_meaning_of_each_code(book):
    facts = codebook_facts(book, "loan", "kind", 10)
    assert facts[0].sentence == "The codebook lists 4 codes for field kind of table loan."
    assert facts[1].sentence == "In field kind of table loan, code 1 means Novel."
    assert facts[2].sentence == ("In field kind of table loan, code 2 means Essay | Essay or article "
                                 "(version 2018).")
    assert facts[-1].sentence == ("In field kind of table loan, code 2 has conflicting labels (Essay versus Essay or "
                                  "article): the codebook says different things in Codes 2021, Codes 2018.")
    missing = codebook_facts(book, "loan", "return_state", 0)[1]
    assert missing.sentence.startswith("In field return_state of table loan, the codes that mean no data (by their "
                                       "label) are: 7 (")


# A field whose entries name a table that is no table of the question (adapted).

def _entries(*rows):
    return tuple(CodeEntry(table, "kind", code, label, "", "Codes", number)
                 for number, (table, code, label) in enumerate(rows, 2))


def test_the_codes_of_a_field_naming_one_foreign_table_go_to_every_table_that_has_the_column():
    book = Codebook("book", _entries(("incident", "1", "Alpha"), ("incident", "2", "Beta")))
    tables = {"event": ["id", "kind"], "unit": ["id", "kind"], "member": ["id"]}
    adapted = book.adapted(tables)
    assert adapted.codes("event", "kind") == {"1": "Alpha", "2": "Beta"}
    assert adapted.codes("unit", "kind") == {"1": "Alpha", "2": "Beta"}
    assert adapted.codes("member", "kind") == {}
    # The new entries keep the place of the codebook row they copy.
    assert adapted.entries_of("event", "kind")["2"][0].row == 3 and adapted.source == "book"


def test_a_field_whose_table_matches_a_table_of_the_question_is_left_as_it_is():
    book = Codebook("book", _entries(("event", "1", "Alpha"), ("event", "2", "Beta")))
    adapted = book.adapted({"event": ["kind"], "unit": ["kind"]})
    assert adapted is book and adapted.codes("unit", "kind") == {}


def test_a_field_with_an_entry_for_every_table_is_left_as_it_is():
    book = Codebook("book", _entries(("", "1", "Alpha"), ("incident", "2", "Beta")))
    assert book.adapted({"event": ["kind"]}) is book


def test_with_several_foreign_tables_the_one_sharing_most_words_with_the_csv_name_gives_its_codes():
    book = Codebook("book", _entries(("wave1_form", "1", "Alpha"), ("wave2_form", "1", "Beta")))
    adapted = book.adapted({"wave2_event": ["kind"]})
    assert adapted.codes("wave2_event", "kind") == {"1": "Beta"}


def test_with_several_foreign_tables_a_tie_or_no_shared_word_gives_no_codes():
    book = Codebook("book", _entries(("alpha_form", "1", "Alpha"), ("beta_form", "1", "Beta")))
    assert book.adapted({"gamma_form": ["kind"]}).codes("gamma_form", "kind") == {}  # one word each: a tie
    assert book.adapted({"event": ["kind"]}).codes("event", "kind") == {}  # no word shared


def test_the_borrowed_codes_are_found_in_the_missing_codes_too():
    book = Codebook("book", _entries(("incident", "1", "Alpha"), ("incident", "9", "Unknown")))
    assert book.adapted({"event": ["kind"]}).missing("event", "kind") == frozenset({"9"})
