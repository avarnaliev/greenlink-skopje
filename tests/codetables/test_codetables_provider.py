"""The codetables family: what a question names (anchors), the recognition, the kinds the program is sure of, the places of
the facts, the flag, the settings and the run end to end with the fake server. Invented files only."""

import io
import json
from dataclasses import replace
from pathlib import Path

import pytest
from pdffixtures import text_pdf
from codetablesfixtures import BENCHES, DICTIONARY, DISTRICTS, FILES, corpus_of, recognized, settings, via_provider

from answering.answerfixtures import chat, question as make_question, ready, run_settings
from genai_skopje.answering.config import families_on
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, read_predictions, run_questions
from genai_skopje.families import answer as answer_module
from genai_skopje.families.by_part import part_facts, sure_kinds_of
from genai_skopje.families.provider import Menu, NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.model.server import ModelServer
from genai_skopje.codetables.anchors import anchors_for, coordinate_partners, has_words, merged, named_first
from genai_skopje.codetables.provider import CodeTablesProvider
from model.fakeserver import FakeServer, fake  # noqa: F401 - a fixture
from packing.packingfixtures import data_folder


def names(anchors):
    return [(item.source_id, item.name) for item in anchors.columns]


# ------------------------------------------------------------------------------------------------- anchors


def test_a_file_is_named_by_the_words_of_its_stem_and_a_type_word_names_the_files_of_that_type(tmp_path):
    corpus = corpus_of(tmp_path)
    assert anchors_for(corpus, "Look at districts.csv.").tables == ("S2",)
    assert anchors_for(corpus, "The Benches file").tables == ("S1",)
    # "csv" at the end of a file name is no type word; "the csv files" is; "dictionary" names the document.
    assert anchors_for(corpus, "Look at benches.csv.").tables == ("S1",)
    assert anchors_for(corpus, "Compare the CSV files.").tables == ("S1", "S2")
    assert anchors_for(corpus, "What does dictionary.md say?").docs == ("S3",)
    assert anchors_for(corpus, "Read the md file.").docs == ("S3",)
    assert anchors_for(corpus, "Look at the bench register.").tables == ()


def test_a_lone_table_is_the_table_of_the_question_without_being_named(tmp_path):
    corpus = corpus_of(tmp_path, {"benches.csv": BENCHES.encode()})
    anchors = anchors_for(corpus, "How many records are there?")
    assert anchors.tables == () and not anchors.any()
    assert [item.file for item in named_first(corpus, anchors)] == ["benches.csv"]
    assert named_first(corpus_of(tmp_path / "two"), anchors) == []


def test_a_column_is_named_as_written_or_after_folding_in_the_order_of_mention(tmp_path):
    corpus = corpus_of(tmp_path, {"benches.csv": BENCHES.encode()})
    anchors = anchors_for(corpus, "Compare width_cm with the seat no, then Depth M and east_m.")
    assert names(anchors) == [("S1", "WIDTH_CM"), ("S1", "SEAT_NO"), ("S1", "DEPTH_M"), ("S1", "EAST_M")]
    assert names(anchors_for(corpus, "Is DISTRICT_NO or kind named?")) == [("S1", "DISTRICT_NO"), ("S1", "KIND")]
    # A part of an identifier is not a column: DISTRICT is inside DISTRICT_NO.
    assert names(anchors_for(corpus, "Only DISTRICT_NO here.")) == [("S1", "DISTRICT_NO")]


def test_a_header_written_as_it_is_wins_over_a_header_equal_after_folding(tmp_path):
    corpus = corpus_of(tmp_path, {"pairs.csv": b"DATE PAINTED,DATE_PAINTED,NAME\n1,2,x\n"})
    assert names(anchors_for(corpus, "Look at DATE_PAINTED.")) == [("S1", "DATE_PAINTED")]
    assert names(anchors_for(corpus, "Look at date painted.")) == [("S1", "DATE PAINTED")]
    assert names(anchors_for(corpus, "Look at date-painted.")) == [("S1", "DATE PAINTED"), ("S1", "DATE_PAINTED")]
    assert names(anchors_for(corpus, "Look at DatePainted.")) == [("S1", "DATE PAINTED"), ("S1", "DATE_PAINTED")]


def test_a_header_of_one_or_two_letters_is_named_only_in_the_same_case(tmp_path):
    corpus = corpus_of(tmp_path, {"coords.csv": b"X,Y,NAME\n1,2,a\n"})
    assert names(anchors_for(corpus, "Is X or Y blank?")) == [("S1", "X"), ("S1", "Y")]
    assert names(anchors_for(corpus, "Is x or y blank in a file?")) == []


def test_a_column_is_found_by_the_definitions_of_the_documents(tmp_path):
    corpus = corpus_of(tmp_path)
    anchors = anchors_for(corpus, "How many seats are wider, measured in centimetres?")
    assert anchors.columns == () and [(item.source_id, item.name) for item in anchors.doc_columns] == [
        ("S1", "WIDTH_CM")]
    # Cognates across languages: an English word and the French form of a definition.
    french = {"benches.csv": BENCHES.encode(),
              "registre.md": "Largeur_cm : largeur du banc en centimètres.\n".replace("Largeur_cm", "WIDTH_CM")
              .encode()}
    anchors = anchors_for(corpus_of(tmp_path / "fr", french), "Which benches measure centimetres?")
    assert [item.name for item in anchors.doc_columns] == ["WIDTH_CM"]
    # A word that steers the program names no column.
    assert anchors_for(corpus, "Which records are duplicated or missing?").doc_columns == ()


def test_a_column_is_found_by_the_code_list_of_a_definition_when_no_header_has_its_name(tmp_path):
    files = {"benches.csv": BENCHES.encode(), "dico.md": b"Categorie_banc : categorie du banc. S pour Simple, "
                                                          b"D pour Double.\n"}
    anchors = anchors_for(corpus_of(tmp_path, files), "Which categories exist?")
    assert [(item.source_id, item.name) for item in anchors.doc_columns] == [("S1", "KIND")]


def test_a_named_value_is_found_in_documents_small_tables_and_text_columns_never_in_a_header(tmp_path):
    corpus = corpus_of(tmp_path)
    anchors = anchors_for(corpus, "Compare Riverside with Hilltop and the district Old Mill.")
    assert [item.name for item in anchors.entities] == ["Riverside", "Hilltop", "Old Mill"]
    places = {item.name: [(p.kind, p.source_id, p.column) for p in item.places] for item in anchors.entities}
    assert places["Riverside"] == [("doc", "S3", ""), ("column", "S1", "DISTRICT"), ("cell", "S2", "DISTRICT")]
    assert places["Hilltop"] == [("doc", "S3", "")]
    # A header is no value, and a short word is not one.
    assert anchors_for(corpus, "What about the DISTRICT column and the kind S?").entities == ()


def test_a_text_column_with_too_many_distinct_values_names_nothing(tmp_path):
    corpus = corpus_of(tmp_path, {"benches.csv": BENCHES.encode()}, codetables_entity_max_distinct=2)
    assert anchors_for(corpus, "How many in Upper Ford?").entities == ()
    corpus = corpus_of(tmp_path / "more", {"benches.csv": BENCHES.encode()})
    assert [item.name for item in anchors_for(corpus, "How many in Upper Ford?").entities] == ["Upper Ford"]


def test_codes_of_a_list_are_named_when_two_of_them_or_a_named_field_are_in_the_text(tmp_path):
    corpus = corpus_of(tmp_path)
    anchors = anchors_for(corpus, "Do S and D differ?")
    assert [(item.code, item.meaning, item.field) for item in anchors.codes] == [("S", "Simple", "KIND"),
                                                                                  ("D", "Double", "KIND")]
    assert anchors_for(corpus, "Is S enough?").codes == ()
    assert [item.code for item in anchors_for(corpus, "In KIND, S is common.").codes] == ["S"]


def test_a_field_is_named_when_a_document_defines_it(tmp_path):
    anchors = anchors_for(corpus_of(tmp_path), "What are Depth_m and the seat no?")
    assert [item.name for item in anchors.fields] == ["Depth_m", "SEAT_NO"]


def test_what_a_part_does_not_name_falls_back_to_the_whole_question(tmp_path):
    corpus = corpus_of(tmp_path)
    whole = anchors_for(corpus, "In benches.csv, how many SEAT_NO and Riverside? Is it so?")
    part = anchors_for(corpus, "Is it so?")
    both = merged(part, whole)
    assert both.tables == ("S1",) and names(both) == [("S1", "SEAT_NO")]
    assert [item.name for item in both.entities] == ["Riverside"]
    own = merged(anchors_for(corpus, "And WIDTH_CM?"), whole)
    assert names(own) == [("S1", "WIDTH_CM")] and own.tables == ("S1",)


def test_coordinate_partners_by_the_settings(tmp_path):
    cfg = settings().answering
    assert coordinate_partners("LAT", "LON", cfg) and coordinate_partners("lon", "lat", cfg)
    assert coordinate_partners("Pt_X", "Pt_Y", cfg) and coordinate_partners("EAST_M", "NORTH_M", cfg)
    assert not coordinate_partners("EAST_M", "NORTH_KM", cfg) and not coordinate_partners("LAT", "NORTH_M", cfg)


def test_words_are_compared_folded_and_as_whole_words():
    assert has_words("Is it UTF-8 or not?", ["utf-8"]) and has_words("a Decimal Comma here", ["decimal comma"])
    assert not has_words("blanks", ["blank"]) and not has_words("anything", [])


# --------------------------------------------------------------------------------------------- recognition


def test_a_question_with_tables_and_an_anchor_is_recognised_with_a_menu_and_notes(tmp_path):
    found = via_provider(tmp_path, "How many records of WIDTH_CM are blank in benches.csv?")
    assert isinstance(found, Menu) and len(found.kinds()) == 9
    assert "computed directly" in found.notes.lower() and "blank" in found.notes.lower()
    assert [item.file for item in found.corpus.tables] == ["benches.csv", "districts.csv"]


def test_a_question_without_any_csv_or_document_is_not_recognised(tmp_path):
    from codetablesfixtures import question_of, write_sources
    from answering.answerfixtures import BOOK
    sources = write_sources(tmp_path, {"budget.xlsx": BOOK})
    with pytest.raises(NotRecognized) as error:
        CodeTablesProvider().recognize(question_of("What is in the photo?", sources), sources, tmp_path, [], settings())
    assert error.value.code == "unsupported_source"


def test_a_question_that_names_nothing_of_several_tables_is_not_recognised(tmp_path):
    with pytest.raises(NotRecognized) as error:
        via_provider(tmp_path, "How many were there?")
    assert error.value.code == "no_anchor"


def test_a_lone_table_is_enough_and_a_reading_guide_is_not_a_document(tmp_path):
    from codetablesfixtures import question_of, write_sources
    from genai_skopje.retrieval.guides import Guide
    files = {"benches.csv": BENCHES.encode(), "guide.md": b"Guide : read the table with care.\n"}
    sources = write_sources(tmp_path, files)
    guide = Guide("S2", "guide.md", True, ())
    found = CodeTablesProvider().recognize(question_of("How many records of WIDTH_CM are blank?", sources), sources, tmp_path,
                                        [guide], settings())
    assert [item.file for item in found.corpus.tables] == ["benches.csv"] and found.corpus.docs == []


def test_a_table_that_cannot_be_read_is_left_out(tmp_path):
    files = {"benches.csv": BENCHES.encode(), "empty.csv": b"\n\n"}
    found = recognized(tmp_path, "How many records of WIDTH_CM are in benches.csv?", files)
    assert [item.file for item in found.corpus.tables] == ["benches.csv"]
    big = recognized(tmp_path / "big", "How many records of WIDTH_CM are in benches.csv?", FILES,
                     codetables_max_file_bytes=300)
    assert [item.file for item in big.corpus.tables] == ["districts.csv"]


# ------------------------------------------------------------------------------------------- sure kinds


@pytest.mark.parametrize("part, kinds", [
    ("Which encoding does benches.csv use?", ["format"]),
    ("Are SEAT_NO and DISTRICT_NO unique in benches.csv?", ["keys", "define"]),
    ("How many records of benches.csv have a pair of LAT and LON?", ["pairs"]),
    ("How many distinct LAT and LON combinations does benches.csv hold?", ["pairs"]),
    ("How many records have a blank WIDTH_CM?", ["values", "counts"]),
    ("How do I link benches.csv to districts.csv?", ["link"]),
    ("Which keys are in both benches.csv and districts.csv?", ["link"]),
    ("Split benches.csv by code.", ["counts"]),
    ("Which labels does DISTRICT have in benches.csv?", ["counts"]),
    ("How many benches are in Riverside?", ["counts", "entity"]),
    ("What is the code of Old Mill?", ["codes", "entity"]),
    ("What does the dictionary say about KIND?", ["define"]),
])
def test_the_kinds_the_program_is_sure_of(tmp_path, part, kinds):
    small = 2 if "link" in kinds else 3
    assert recognized(tmp_path, part, codetables_small_table_rows=small).sure_kinds(part) == kinds


def test_a_part_with_no_word_of_a_kind_has_no_sure_kind_even_with_a_table_named(tmp_path):
    part = "Tell me about benches.csv."
    assert recognized(tmp_path, part).sure_kinds(part) == []


def test_a_part_with_no_sure_kind_takes_the_kinds_of_the_whole_question(tmp_path):
    found = recognized(tmp_path, "Which encoding does benches.csv use? And anything else?")
    assert found.sure_kinds("And anything else?") == found.sure_kinds("Which encoding does benches.csv use?") == [
        "format"]


def test_the_kinds_are_tried_in_the_fixed_order(tmp_path):
    text = "What is the code of Riverside and how is SEAT_NO unique, blank and how to link benches.csv to districts.csv?"
    found = recognized(tmp_path, text, codetables_small_table_rows=2)
    assert found.sure_kinds(text) == ["codes", "link", "keys", "values", "entity", "define"]


def test_the_generic_part_reads_the_sure_kinds_and_the_facts_by_turns(tmp_path):
    text = "Which encoding does benches.csv use? How many records of WIDTH_CM are blank?"
    found = recognized(tmp_path, text)
    assert sure_kinds_of(found, [text], [kind.id for kind in found.kinds()]) == [["format", "values", "counts"]]
    cfg = settings().answering
    sheet = part_facts(found, text, ["format", "values"], None, cfg)
    assert [item.topic for item in sheet][:2] == ["format", "values"]


def test_the_one_sheet_path_gives_the_facts_of_the_sure_kinds(tmp_path):
    text = "Which encoding does benches.csv use?"
    found = recognized(tmp_path, text)
    assert [item.topic for item in found.facts(None)] == ["format"]


# ------------------------------------------------------------------------------------------------ locate


def test_a_fact_is_located_in_its_source(tmp_path):
    from genai_skopje.locators import parse_locator
    files = {"benches.csv": BENCHES.encode(), "lexicon.pdf": text_pdf([["x"], ["Colour : paint colour."]]),
             "notes.md": DICTIONARY.encode(), "index_bancs.json": json.dumps({"title": "Benches"}).encode()}
    found = recognized(tmp_path, "How many records of KIND are in benches.csv?", files)
    sources = found.corpus.sources
    table, pdf, text, catalogue = sources["S1"], sources["S2"], sources["S3"], sources["S4"]
    assert found.locate(RowRef("S1", None, "KIND")) == (table, "KIND column")
    assert found.locate(RowRef("S1", None, "")) == (table, "header")
    assert found.locate(RowRef("S1", 3, "")) == (table, "row 3")
    assert found.locate(RowRef("S2", 2, "#page")) == (pdf, "page 2")
    assert found.locate(RowRef("S3", 7, "#line")) == (text, "line 7")
    assert found.locate(RowRef("S4", None, "#doc")) == (catalogue, "top level")
    for place in (found.locate(RowRef("S1", 3, "")), found.locate(RowRef("S2", 2, "#page"))):
        assert parse_locator(place[1])
    # Nothing is located for a source that is not there, a document as a table, or a name that breaks a locator.
    assert found.locate(RowRef("S9", 1, "")) is None and found.locate(RowRef("S3", 1, "")) is None
    assert found.locate(RowRef("S1", None, "A, B")) is None


# ------------------------------------------------------------------------------------- the flag and settings


def test_the_provider_is_in_the_registry_after_gtfs_and_on_only_with_its_flag():
    found = providers()
    names = [item.name for item in found]
    assert "codetables" in names and names.index("gtfs") < names.index("codetables")
    off = run_settings().answering
    assert not off.family_codetables and not families_on(off)
    assert [item.name for item in found if item.enabled(off)] == []
    on = replace(off, family_codetables=True)
    assert [item.name for item in found if item.enabled(on)] == ["codetables"] and families_on(on)


def test_the_settings_of_the_family_are_off_by_default_and_checked():
    cfg = run_settings().answering
    assert cfg.family_codetables is False and cfg.codetables_small_table_rows == 25 and cfg.codetables_stem_chars == 6
    assert cfg.codetables_fallback_encodings == ("cp1252",) and "x:y" in cfg.codetables_coordinate_pairs
    assert "scope" in cfg.codetables_scope_labels and "utf" in cfg.codetables_format_words


def test_with_the_flag_off_no_codetables_setting_is_part_of_the_run_hash():
    base = run_settings()
    other = replace(base, answering=replace(base.answering, codetables_top_labels=9, codetables_keys_words=("zzz",)))
    prompts = {"agent_system": "a" * 64}
    assert base.run_hash(prompts) == other.run_hash(prompts)
    # With the GTFS family on and the codetables family off the records settings are still left out.
    gtfs = replace(base, answering=replace(base.answering, family_gtfs=True))
    gtfs_other = replace(other, answering=replace(other.answering, family_gtfs=True))
    assert gtfs.run_hash(prompts) == gtfs_other.run_hash(prompts) != base.run_hash(prompts)


def test_with_the_flag_on_the_codetables_settings_are_part_of_the_run_hash_and_no_prompt_is_added():
    base = run_settings(family_codetables=True)
    other = replace(base, answering=replace(base.answering, codetables_top_labels=9))
    prompts = {"agent_system": "a" * 64, "family_part": "b" * 64}
    assert base.run_hash(prompts) != other.run_hash(prompts)
    off = run_settings()
    assert base.prompt_hashes(prompts).keys() >= off.prompt_hashes(prompts).keys()
    assert not any(name.startswith("codetables") for name in base.prompt_hashes(prompts))


# -------------------------------------------------------------------------------------- the run end to end


def test_the_run_answers_each_part_from_its_sheet_and_cites_the_files(tmp_path: Path, fake: FakeServer,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    data, sources = data_folder(tmp_path, {"S1": ("benches.csv", BENCHES.encode()),
                                           "S2": ("districts.csv", DISTRICTS.encode()),
                                           "S3": ("dictionary.md", DICTIONARY.encode())})
    text = "Which encoding does benches.csv use? How many records of WIDTH_CM are blank in benches.csv?"
    ready(fake, chat(json.dumps({"answer": "benches.csv decodes as UTF-8.", "facts": ["F1"]})),
          chat(json.dumps({"answer": "WIDTH_CM is blank in 1 record.", "facts": ["F2"]})))
    monkeypatch.setattr(answer_module, "default_providers", lambda: (CodeTablesProvider(),))
    run = run_settings(fake.url, family_codetables=True, family_kinds_call_when_sure=False)
    out_dir = tmp_path / "out"
    inputs = RunInputs(data, None, sources, run, load_prompts(), "c" * 40, "gpu", "p", out_dir / "trace.jsonl")
    out = io.StringIO()
    code = run_questions([make_question(("S1", "S2", "S3"), text)], inputs, ModelServer(run.model),
                         out_dir / "run.jsonl", out_dir / "predictions.json", out, sleep=lambda seconds: None)
    assert code == 0, out.getvalue()
    answer = read_predictions(out_dir / "predictions.json")["q1"]
    assert answer.text == "benches.csv decodes as UTF-8. WIDTH_CM is blank in 1 record."
    assert any("benches.csv, header" in line for line in answer.evidence)
    assert any("benches.csv, WIDTH_CM column" in line for line in answer.evidence)
    log = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    counters = next(e for e in log if e["type"] == "answer")["counters"]
    assert counters["family_name"] == ["codetables"] and counters["family_kinds"] == ["p1_format", "p2_values", "p2_counts"]
    prompts = [body["messages"][1]["content"] for body in fake.bodies("/api/chat")]
    assert "F1 benches.csv decodes completely as UTF-8." in prompts[0]
    assert "F2 In benches.csv (8 records), WIDTH_CM is blank in 1 record" in prompts[1]
    assert "Each fact below is computed directly" in prompts[0]


def test_with_the_flag_off_the_run_never_recognises_a_question(tmp_path: Path, fake: FakeServer,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class Spy(CodeTablesProvider):
        def recognize(self, *args, **kwargs):
            seen.append("recognize")
            return super().recognize(*args, **kwargs)

    data, sources = data_folder(tmp_path, {"S1": ("benches.csv", BENCHES.encode())})
    ready(fake, chat(json.dumps({"answer": "ok", "facts": []})))
    monkeypatch.setattr(answer_module, "default_providers", lambda: (Spy(),))
    run = run_settings(fake.url)
    out_dir = tmp_path / "out"
    inputs = RunInputs(data, None, sources, run, load_prompts(), "c" * 40, "gpu", "p", out_dir / "trace.jsonl")
    out = io.StringIO()
    run_questions([make_question(("S1",), "How many records of WIDTH_CM are in benches.csv?")], inputs,
                  ModelServer(run.model), out_dir / "run.jsonl", out_dir / "predictions.json", out,
                  sleep=lambda seconds: None)
    log = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert seen == [] and not any(key.startswith("family") for e in log for key in e.get("counters", {}))
