"""Tests for the review fixes of the codetables family: narrow recognition (Question-only kinds, structured dictionary,
same-part values, source_ids isolation, no fallback column), strict code meanings, neutral notes, first-fact ordering,
Fact.keys across all nine kinds, and malformed/corrupt file resilience. Invented synthetic data only."""

import json
import time
from dataclasses import replace

import pytest
from codetablesfixtures import BENCHES, DICTIONARY, DISTRICTS, FILES, PLOT_FILES, question_of, recognized, settings, via_provider, write_sources
from pdffixtures import text_pdf

from genai_skopje.answering.config import PROVIDER_PREFIXES
from genai_skopje.codetables.menu import code_meanings
from genai_skopje.codetables.provider import CodeTablesProvider
from genai_skopje.codetables.recognized import NOTES
from genai_skopje.codetables.table import open_table
from genai_skopje.dataset import Question
from genai_skopje.families.by_part import part_facts, sure_kinds_of
from genai_skopje.families.provider import NotRecognized


# --------------------------------------------------------------------------------- Point 1: narrow recognition


def test_context_never_triggers_recognition_or_sure_kinds(tmp_path):
    # Question itself asks nothing of the family; Context has column names, entities and steering words.
    with pytest.raises(NotRecognized) as error:
        via_provider(tmp_path, "Give a brief summary.", context="Check blank WIDTH_CM in Riverside and explain KIND.")
    assert error.value.code == "no_anchor"


def test_context_entity_in_small_table_never_triggers_entity_kind(tmp_path):
    # Question mentions no entity; Context names a small-table cell ("Old Mill").
    found = recognized(tmp_path, "How is the project going?", context="Focus on Old Mill and Riverside.")
    assert found.sure_kinds("How is the project going?") == []


def test_values_kind_requires_numeric_column_and_values_word_in_the_same_part(tmp_path):
    part1 = "What is the meaning of WIDTH_CM in benches.csv?"
    part2 = "Are any entries blank?"
    text = f"{part1} {part2}"
    found = recognized(tmp_path, text)
    # Neither part has both WIDTH_CM and a values word in the same part.
    assert "values" not in found.sure_kinds(part1)
    assert "values" not in found.sure_kinds(part2)
    same = "Are any WIDTH_CM entries blank in benches.csv?"
    assert "values" in recognized(tmp_path / "same", same).sure_kinds(same)


def test_unsupported_source_formats_are_declined_before_reading(tmp_path):
    files = {"benches.csv": BENCHES.encode(), "report.html": b"<html><body>Note</body></html>"}
    with pytest.raises(NotRecognized) as error:
        via_provider(tmp_path, "How many records of WIDTH_CM are blank in benches.csv?", files)
    assert error.value.code == "unsupported_source"


def test_plain_documents_without_structured_dictionary_are_declined(tmp_path):
    files = {"benches.csv": BENCHES.encode(), "readme.md": b"Note : exported weekly.\nSource : city office.\n"}
    with pytest.raises(NotRecognized) as error:
        via_provider(tmp_path, "How many records of WIDTH_CM are blank in benches.csv?", files)
    assert error.value.code == "no_dictionary"


def test_docs_only_narrative_pdf_without_identifier_fields_is_declined(tmp_path):
    pdf = text_pdf([["Note : summary of quarterly visits.", "Source : regional office.", "A = 1, B = 2."]])
    with pytest.raises(NotRecognized) as error:
        via_provider(tmp_path, "Describe the documentation.", {"report.pdf": pdf})
    assert error.value.code == "no_dictionary"


def test_provider_reads_only_question_source_ids_never_whole_manifest(tmp_path):
    sources = write_sources(tmp_path, {
        "benches.csv": BENCHES.encode(),
        "extra_unrelated.csv": b"OTHER_COL\n1\n2\n",
        "forbidden.xlsx": b"not a real workbook",
    })
    # Question references only S1 (benches.csv), not S2 or S3 in the manifest.
    q = Question("q1", "c1", "greenery", "How many records of WIDTH_CM are blank?", "", ("S1",))
    found = CodeTablesProvider().recognize(q, sources, tmp_path, [], settings())
    assert [t.source_id for t in found.corpus.tables] == ["S1"]
    assert "S2" not in found.corpus.sources and "S3" not in found.corpus.sources


def test_counts_never_picks_ambiguous_fallback_coded_column(tmp_path):
    files = {
        "crates.csv": b"MAT_CODE;SIZE_CODE\nW;L\nM;S\n",
        "dico.md": b"MAT_CODE : material. W = Wood, M = Metal.\nSIZE_CODE : size. L = Large, S = Small.\n",
    }
    found = recognized(tmp_path, "Split crates.csv by type.", files, codetables_small_table_rows=0)
    assert found.facts_for("counts", "Split crates.csv by type.", None, 5) == []


# --------------------------------------------------------------------------------- Point 2: strict code meanings


def test_code_meanings_rejects_arbitrary_value_overlap_for_integers_and_text(tmp_path):
    files = {
        "crates.csv": b"TIER;FLAG\n1;A\n2;B\n",
        "dico.md": b"PRIORITY : priority level. 1 = Urgent, 2 = Normal.\nSTATUS : item status. A = Active, B = Closed.\n",
    }
    found = recognized(tmp_path, "Count TIER and FLAG in crates.csv.", files, codetables_small_table_rows=0)
    table = found.corpus.tables[0]
    assert code_meanings(found.corpus, table, "TIER", table.profiles["TIER"]) == {}
    assert code_meanings(found.corpus, table, "FLAG", table.profiles["FLAG"]) == {}


def test_code_meanings_matches_abbreviated_column_and_defined_field(tmp_path):
    files = {
        "crates.csv": b"CAT_TYPE;ALIAS_COL;OLD_KIND\nW;P;S\nM;Q;D\n",
        "dico.md": (
            b"Category : Type of material. W = Wood, M = Metal.\n"
            b"ALIAS_COL : Export slot code. P = Primary, Q = Secondary.\n"
            b"Kind : Crate kind. S = Simple, D = Double.\n"
        ),
    }
    found = recognized(tmp_path, "Count CAT_TYPE, ALIAS_COL and OLD_KIND in crates.csv.", files,
                       codetables_small_table_rows=0)
    table = found.corpus.tables[0]
    assert code_meanings(found.corpus, table, "CAT_TYPE", table.profiles["CAT_TYPE"]) == {"W": "Wood", "M": "Metal"}
    assert code_meanings(found.corpus, table, "ALIAS_COL", table.profiles["ALIAS_COL"]) == {
        "P": "Primary", "Q": "Secondary"}
    assert code_meanings(found.corpus, table, "OLD_KIND", table.profiles["OLD_KIND"]) == {"S": "Simple", "D": "Double"}


def test_code_meanings_rejects_column_name_appearing_as_word_in_foreign_definition(tmp_path):
    # A1: column LEVEL (values 1/2) appears as a plain word inside PRIORITY's definition, and SPAN / LANE appear inside
    # other fields' prose descriptions. None of them may inherit a foreign code list.
    files = {
        "crates.csv": b"LEVEL;SPAN;LANE;PRIORITY\n1;45;Oak;1\n2;60;Elm;2\n",
        "dico.md": (
            b"PRIORITY : urgency level for dispatch. 1 = Urgent, 2 = Normal.\n"
            b"BADGE : special crate based on SPAN. Y = Yes, N = No.\n"
            b"ROUTE : off lane or on LANE. H = Off lane, R = On lane.\n"
        ),
    }
    found = recognized(tmp_path, "Count LEVEL and PRIORITY in crates.csv.", files, codetables_small_table_rows=0)
    table = found.corpus.tables[0]
    assert code_meanings(found.corpus, table, "LEVEL", table.profiles["LEVEL"]) == {}
    assert code_meanings(found.corpus, table, "SPAN", table.profiles["SPAN"]) == {}
    assert code_meanings(found.corpus, table, "LANE", table.profiles["LANE"]) == {}
    assert code_meanings(found.corpus, table, "PRIORITY", table.profiles["PRIORITY"]) == {
        "1": "Urgent", "2": "Normal"}
    level_facts = found.facts_for("counts", "Count LEVEL in crates.csv.", None, 5)
    assert level_facts and "Urgent" not in level_facts[0].sentence and "Normal" not in level_facts[0].sentence
    assert "1 1; 2 1" in level_facts[0].sentence


# --------------------------------------------------------------------------------- Point 5 & 6: notes and rename


def test_notes_carry_no_context_copied_header_or_string_identifier_rules():
    low = NOTES.lower()
    assert "excluding headers" not in low and "header excluded" not in low
    assert "preserve identifiers" not in low and "'007'" not in low


def test_provider_name_and_prefix_are_codetables():
    assert CodeTablesProvider.name == "codetables"
    assert PROVIDER_PREFIXES["family_codetables"] == "codetables_"


# --------------------------------------------------------------------------------- Point 7: ordering and Fact.keys


def test_values_fact_comes_first_even_when_question_mentions_an_entity_or_coded_table(tmp_path):
    text = "In Riverside, how many WIDTH_CM values are blank or zero in benches.csv?"
    found = via_provider(tmp_path, text)
    cfg = replace(settings().answering, family_part_facts=5)
    kinds = sure_kinds_of(found, [text], [k.id for k in found.kinds()])[0]
    sheet = part_facts(found, text, kinds, None, cfg)
    assert sheet and sheet[0].topic == "values" and "WIDTH_CM is blank" in sheet[0].sentence


def test_single_column_distinct_label_question_puts_counts_first_not_keys(tmp_path):
    text = "How many distinct DISTRICT labels are in benches.csv?"
    found = via_provider(tmp_path, text)
    cfg = replace(settings().answering, family_part_facts=5)
    kinds = sure_kinds_of(found, [text], [k.id for k in found.kinds()])[0]
    sheet = part_facts(found, text, kinds, None, cfg)
    assert kinds[0] == "counts" and sheet[0].topic == "counts"


def test_all_nine_kinds_populate_valid_literal_keys_up_to_four(tmp_path):
    cases = [
        ("format", "Which encoding does benches.csv use?", FILES, {}),
        ("values", "How many WIDTH_CM values are blank in benches.csv?", FILES, {}),
        ("keys", "Are SEAT_NO and DISTRICT_NO unique in benches.csv?", FILES, {}),
        ("pairs", "How many complete LAT and LON pairs are in benches.csv?", FILES, {}),
        ("counts", "Which labels does DISTRICT have in benches.csv?", FILES, {}),
        ("link", "How do I link inspections.csv to plots.csv?", PLOT_FILES, {"codetables_small_table_rows": 0}),
        ("codes", "What is the code of Old Mill?", FILES, {}),
        ("entity", "What does districts.csv say for Old Mill?", FILES, {}),
        ("define", "Explain S and D in the dictionary.", FILES, {}),
    ]
    for kind, text, files, extra in cases:
        found = recognized(tmp_path / kind, text, files, **extra)
        facts = found.facts_for(kind, text, None, 5)
        assert facts, f"expected at least one fact for {kind}"
        main = facts[0]
        assert 1 <= len(main.keys) <= 4, f"{kind} keys out of range: {main.keys}"
        for key in main.keys:
            assert key in main.sentence, f"{kind} key {key!r} not literal in {main.sentence!r}"


# --------------------------------------------------------------------------------- Malformed / corrupt files


@pytest.mark.parametrize("name, payload", [
    ("empty.csv", b""),
    ("spaces.csv", b"   \n\n"),
    ("truncated.csv", b'COL_A,COL_B\n"unterminated,1\n'),
    ("bad_enc.csv", b"COL_A\n" + bytes(range(128, 256))),
    ("broken.pdf", b"%PDF-1.4\n%%truncated garbage\x00\xff"),
    ("broken.json", b"{not valid json"),
    ("deep.json", (b'{"a":' * 120) + b"1" + (b"}" * 120)),
])
def test_malformed_empty_truncated_deep_or_badly_encoded_files_return_not_recognized(tmp_path, name, payload):
    run = settings(codetables_fallback_encodings=())
    sources = write_sources(tmp_path, {name: payload})
    with pytest.raises(NotRecognized):
        CodeTablesProvider().recognize(question_of("How many records are blank?", sources), sources, tmp_path, [], run)


@pytest.mark.parametrize("cell, expected_sample", [
    ("a" * 200_000, ""),
    ("1" * 200_000 + "x", ""),
    ("a" * 200_000 + "é", "a" * 40),
])
def test_overlong_non_spaced_cell_completes_in_under_one_second(tmp_path, cell, expected_sample):
    # A2: a 200 KB cell without spaces must scan in linear time without quadratic regex backtracking.
    payload = f"CODE,BLOB\n1,{cell}\n".encode("utf-8")
    csv_path = tmp_path / "long_cell.csv"
    csv_path.write_bytes(payload)
    started = time.perf_counter()
    table = open_table(csv_path, "S1", "long_cell.csv", max_bytes=1_000_000)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0, f"open_table took {elapsed:.2f}s on 200 KB non-spaced cell"
    assert table.rows == 1
    assert table.encoding.sample_word == expected_sample
    sources = write_sources(tmp_path / "prov", {"long_cell.csv": payload})
    started = time.perf_counter()
    found = CodeTablesProvider().recognize(question_of("How many records of CODE are blank in long_cell.csv?", sources),
                                           sources, tmp_path / "prov", [], settings())
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0, f"recognize took {elapsed:.2f}s on 200 KB non-spaced cell"
    assert found.corpus.tables[0].rows == 1
