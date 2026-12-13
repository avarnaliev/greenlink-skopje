import json
from dataclasses import asdict, replace

import pytest

import series.seriesfixtures as sf
from answering.answerfixtures import run_settings
from genai_skopje.answering.config import (AUDIT_NOTES_PREFIX, FAMILY_FLAGS, FAMILY_PREFIX, PROVIDER_PREFIXES,
                                           families_on, load_run_settings)
from genai_skopje.budget import settings_hash
from genai_skopje.families.provider import Menu, NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.locators import Cell, Line, Page, Pointer, SheetRow, format_locator, parse_locator
from genai_skopje.readers.dispatch import resolve_source
from genai_skopje.series.load import clear_cache
import genai_skopje.series.provider as provider_module
from genai_skopje.series.provider import NOT_SERIES, SeriesProvider
from genai_skopje.tables.provider import TablesProvider
from pdffixtures import text_pdf

SETTINGS = run_settings(family_series=True)


@pytest.fixture
def world(tmp_path):
    clear_cache()
    data, found = sf.sources(tmp_path)
    guides = [sf.guide_of(found["S_G"])]
    return data, found, guides


def recognize(world, text="State intake volume for 2043/2044.", keep=None, extra=None):
    data, found, guides = world
    chosen = {k: v for k, v in found.items() if keep is None or k in keep}
    return SeriesProvider().recognize(sf.question(text), chosen, data, guides if "S_G" in chosen else [], SETTINGS)


def code_of(world, keep, extra_files=None):
    with pytest.raises(NotRecognized) as raised:
        recognize(world, keep=keep)
    return raised.value.code


# ---------------------------------------------------------------- the flag and the registry

def test_the_provider_is_on_only_with_its_flag():
    provider = SeriesProvider()
    assert provider.name == "series"
    assert provider.enabled(run_settings().answering) is False
    assert provider.enabled(run_settings(family_series=True).answering) is True
    assert provider.enabled(run_settings(family_gtfs=True).answering) is False


def test_the_registry_includes_series_before_tables():
    found = [type(item) for item in providers()]
    assert SeriesProvider in found and TablesProvider in found
    assert found.index(SeriesProvider) < found.index(TablesProvider)


def test_the_default_settings_have_the_flag_off_and_a_flag_per_family():
    settings = load_run_settings(None).answering
    assert settings.family_series is False and "family_series" in FAMILY_FLAGS
    assert not families_on(settings)
    assert families_on(replace(settings, family_series=True))


def test_with_the_flag_off_the_run_hash_is_the_one_without_the_setting():
    """The run hash holds no family_series setting: with every family off nor any family or provider setting, and with
    the GTFS family on only its own."""
    base = run_settings()
    prompts = {}
    all_prefixes = (AUDIT_NOTES_PREFIX, FAMILY_PREFIX, *PROVIDER_PREFIXES.values())
    names = {key: value for key, value in asdict(base.answering).items()
             if not key.startswith(all_prefixes) and key not in PROVIDER_PREFIXES}
    expected = settings_hash({"model": base.model, "answering": names, "packing": base.packing,
                              "retrieval": base.retrieval, "readers": base.readers, "tools": base.tools,
                              "prompts": base.prompt_hashes(prompts), "vision": base.vision})
    assert base.run_hash(prompts) == expected
    gtfs = run_settings(family_gtfs=True)
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    other_prefixes = (AUDIT_NOTES_PREFIX, *others.values(), *(f"{flag}_" for flag in others))
    without = {key: value for key, value in asdict(gtfs.answering).items()
               if key not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note", *others) and not key.startswith(other_prefixes)}
    assert "family_series" not in without
    assert gtfs.run_hash(prompts) == settings_hash({
        "model": gtfs.model, "answering": without, "packing": gtfs.packing, "retrieval": gtfs.retrieval,
        "readers": gtfs.readers, "tools": gtfs.tools, "prompts": gtfs.prompt_hashes(prompts), "vision": gtfs.vision})


def test_with_the_flag_on_the_run_hash_changes_and_holds_the_flag():
    prompts = {}
    off, on = run_settings(), run_settings(family_series=True)
    assert on.run_hash(prompts) != off.run_hash(prompts)
    assert run_settings(family_series=True, family_gtfs=True).run_hash(prompts) != on.run_hash(prompts)
    assert on.run_hash(prompts) == run_settings(family_series=True).run_hash(prompts)


# ---------------------------------------------------------------- recognition

def test_the_files_of_a_series_are_recognised(world):
    found = recognize(world)
    assert isinstance(found, Menu)
    assert [kind.id for kind in found.kinds()] == ["values", "changes", "ratios", "select", "catalogue", "doc"]
    assert "stored as a fraction" in found.notes


def test_the_dictionary_alone_is_enough_and_so_is_the_catalogue_alone(world):
    assert recognize(world, keep={"S_A", "S_B", "S_D"}) is not None
    assert recognize(world, keep={"S_A", "S_C"}) is not None


def test_workbooks_without_a_dictionary_or_a_catalogue_are_not_a_series(world):
    assert code_of(world, {"S_A", "S_B"}) == NOT_SERIES == "not_series"


def test_documents_without_a_workbook_are_not_a_series(world):
    assert code_of(world, {"S_C", "S_D"}) == NOT_SERIES


def test_a_workbook_with_one_numeric_column_is_not_a_series(world, tmp_path):
    assert code_of(world, {"S_B", "S_C", "S_D"}) == NOT_SERIES


def test_a_workbook_with_four_periods_is_not_a_series(tmp_path):
    clear_cache()
    short = sf.simple_book(sf.HEADER_A, sf.ROWS_A[:4], "A1:H5")
    data, found = sf.sources(tmp_path, {"S_A": ("canal-flow-ledger.xlsx", short)})
    with pytest.raises(NotRecognized) as raised:
        SeriesProvider().recognize(sf.question("State intake volume."), {k: found[k] for k in ("S_A", "S_C", "S_D")},
                                   data, [], SETTINGS)
    assert raised.value.code == NOT_SERIES


def test_exactly_five_periods_are_a_series(tmp_path):
    clear_cache()
    five = sf.simple_book(sf.HEADER_A, sf.ROWS_A[:5], "A1:H6")
    data, found = sf.sources(tmp_path, {"S_A": ("canal-flow-ledger.xlsx", five)})
    keep = {k: found[k] for k in ("S_A", "S_C")}
    assert SeriesProvider().recognize(sf.question("State intake volume."), keep, data, [], SETTINGS) is not None


def test_a_guide_among_the_sources_is_not_read_as_data(world):
    data, found, guides = world
    assert recognize(world, keep={"S_A", "S_D", "S_G"}) is not None


def test_nothing_readable_is_not_a_series(tmp_path):
    clear_cache()
    data, found = sf.sources(tmp_path)
    (data / "sources" / "S_A__canal-flow-ledger.xlsx").write_bytes(b"x" * found["S_A"].bytes)
    with pytest.raises(NotRecognized):
        SeriesProvider().recognize(sf.question("q"), {"S_A": found["S_A"], "S_C": found["S_C"]}, data, [], SETTINGS)


# ---------------------------------------------------------------- the facts of a recognised question

def test_the_sure_kinds_and_the_facts_for_a_part_come_through_the_provider(world):
    part = "Track how intake volume changed from 2042/2043 to 2044/2045."
    found = recognize(world, part)
    assert found.sure_kinds(part) == ["changes"]
    facts = found.facts_for("changes", part, None, 8)
    assert facts[0].sentence.endswith("rose, +22, +10.00% relative to 2042/2043.")


def test_the_one_sheet_path_gives_the_facts_of_the_sure_kinds(world):
    found = recognize(world, "Find the fiscal term with the highest active sluices.")
    facts = found.facts(None)
    assert facts[0].sentence == ("In the canal flow ledger file, the highest Active sluices is 66, in 2047/2048; "
                                 "7 periods have a value.")


def test_a_question_with_no_sure_kind_falls_back_to_values_and_documents(world):
    facts = recognize(world, "Tell me about this.").facts(None)
    assert facts and facts[0].topic == "coverage"


# ---------------------------------------------------------------- locate

def located(world, ref, **options):
    data, found, _ = world
    recognized = recognize(world, **options)
    place = recognized.locate(ref)
    assert place is not None
    source, text = place
    resolved = resolve_source(data, source, parse_locator(text), SETTINGS.readers)
    return source.source_id, text, resolved


def test_a_row_of_a_workbook_is_a_sheet_row(world):
    source, text, resolved = located(world, RowRef("S_A", 4, ""))
    assert (source, text) == ("S_A", "Flows row 4")
    assert resolved.startswith("A4: 2043/2044")


def test_a_cell_of_a_workbook_is_a_cell(world):
    source, text, resolved = located(world, RowRef("S_A", 4, "B"))
    assert (source, text) == ("S_A", "sheet Flows, cell B4")
    assert resolved == "50"


def test_a_fact_about_a_whole_table_points_at_its_header_row(world):
    source, text, resolved = located(world, RowRef("S_B", None, ""))
    assert (source, text) == ("S_B", "Locks row 1") and resolved.startswith("A1: Cycle")


def test_a_page_of_the_dictionary_is_a_page(world):
    source, text, resolved = located(world, RowRef("S_D", 1, ""))
    assert (source, text) == ("S_D", "page 1") and "Pump efficiency" in resolved
    assert located(world, RowRef("S_D", None, ""))[1] == "page 1"


def test_a_field_of_the_catalogue_is_a_pointer_under_result(world):
    source, text, resolved = located(world, RowRef("S_C", None, "resources/1"))
    assert (source, text) == ("S_C", "/result/resources/1") and "Lock passages" in resolved
    assert located(world, RowRef("S_C", None, "notes"))[1] == "/result/notes"
    assert located(world, RowRef("S_C", None, "resources.2.name"))[1] == "/result/resources/2/name"


def test_a_catalogue_at_the_top_level_is_a_pointer_without_result(tmp_path):
    clear_cache()
    flat = json.dumps(sf.CATALOGUE["result"]).encode("utf-8")
    data, found = sf.sources(tmp_path, {"S_C": ("registry.json", flat)})
    keep = {k: found[k] for k in ("S_A", "S_C")}
    recognized = SeriesProvider().recognize(sf.question("q"), keep, data, [], SETTINGS)
    source, text = recognized.locate(RowRef("S_C", None, "notes"))
    assert text == "/notes" and resolve_source(data, source, parse_locator(text), SETTINGS.readers).startswith("Rebates apply")
    assert recognized.locate(RowRef("S_C", None, ""))[1] == format_locator(Pointer(()))


def test_a_line_of_the_guide_is_the_chunk_it_numbers(world):
    data, found, _ = world
    recognized = recognize(world)
    source, text = recognized.locate(RowRef("S_G", 2, ""))
    assert (source.source_id, text) == ("S_G", format_locator(Line(2)))
    assert recognized.locate(RowRef("S_G", 99, ""))[1] == "line 1"
    assert recognized.locate(RowRef("S_G", None, ""))[1] == "line 1"


def test_every_form_of_locator_is_one_the_readers_resolve(world):
    forms = [(SheetRow("Flows", 3), "S_A"), (Cell("Flows", "B3"), "S_A"), (Page(1), "S_D"), (Pointer(("result", "notes")), "S_C")]
    data, found, _ = world
    for locator, key in forms:
        assert resolve_source(data, found[key], parse_locator(format_locator(locator)), SETTINGS.readers)


def test_a_file_that_is_not_of_the_series_has_no_place(world):
    recognized = recognize(world)
    assert recognized.locate(RowRef("S_Z", 1, "A")) is None


# ---------------------------------------------------------------- where a threshold rule comes from

RULE_PART = "Check a depot holding 240 kL per week."


def rule_fact(recognized, source_word):
    facts = [f for f in recognized.facts_for("doc", RULE_PART, None, 8) if f.topic == "rule"]
    return next(f for f in facts if f.note.startswith(source_word))


def test_a_rule_of_the_catalogue_notes_is_placed_at_the_notes_field(world):
    data, found, _ = world
    recognized = recognize(world, RULE_PART)
    fact = rule_fact(recognized, "catalogue notes")
    assert fact.refs == (RowRef("S_C", None, "notes"),)
    source, text = recognized.locate(fact.refs[0])
    assert text == "/result/notes"
    assert resolve_source(data, source, parse_locator(text), SETTINGS.readers).startswith("Rebates apply")


def test_a_rule_of_a_catalogue_resource_is_placed_at_the_resource(tmp_path):
    clear_cache()
    record = {"result": {"title": "t", "notes": "Nothing here.", "resources": [
        {"name": "First", "description": "Open to all.", "format": "XLSX", "url": "http://e.test/a.xlsx"},
        {"name": "Second", "description": "Depots qualify when storing at most 260 kL per week.",
         "format": "XLSX", "url": "http://e.test/b.xlsx"}]}}
    data, found = sf.sources(tmp_path, {"S_C": ("registry.json", json.dumps(record).encode("utf-8"))})
    recognized = SeriesProvider().recognize(sf.question(RULE_PART), found, data, [sf.guide_of(found["S_G"])], SETTINGS)
    fact = rule_fact(recognized, "catalogue resource Second")
    assert fact.refs == (RowRef("S_C", None, "resources/1"),)
    source, text = recognized.locate(fact.refs[0])
    assert text == "/result/resources/1"
    assert "at most 260 kL" in resolve_source(data, source, parse_locator(text), SETTINGS.readers)


def test_a_rule_of_the_guide_is_placed_at_its_own_line(tmp_path):
    clear_cache()
    lines = ["Each line of the flow ledger records one fiscal term.",
             "Depots qualify when storing at most 260 kL per week.",
             "Seepage is logged at the main weir."]
    guide_file = ("NotesGuide.txt", chr(10).join(lines).encode("utf-8"))
    data, found = sf.sources(tmp_path, {"S_G": guide_file})
    recognized = SeriesProvider().recognize(sf.question(RULE_PART), found, data, [sf.guide_of(found["S_G"], lines)],
                                            SETTINGS)
    fact = rule_fact(recognized, "guide")
    assert fact.refs == (RowRef("S_G", 2, ""),)
    source, text = recognized.locate(fact.refs[0])
    assert text == format_locator(Line(2))
    assert "at most 260 kL" in resolve_source(data, source, parse_locator(text), SETTINGS.readers)


def test_a_rule_of_the_dictionary_is_placed_at_the_page_of_its_entry(tmp_path):
    clear_cache()
    page_one = sf.DICTIONARY_LINES[:4]
    page_two = [*sf.DICTIONARY_LINES[4:6], "Pump efficiency numeric Mechanical efficiency. Depots qualify when "
                "storing less than 260 kL per week.", sf.DICTIONARY_LINES[7]]
    data, found = sf.sources(tmp_path, {"S_D": ("canal-dictionary.pdf", text_pdf([page_one, page_two]))})
    recognized = SeriesProvider().recognize(sf.question(RULE_PART), found, data, [sf.guide_of(found["S_G"])], SETTINGS)
    fact = rule_fact(recognized, "dictionary entry of Pump efficiency")
    assert fact.refs == (RowRef("S_D", 2, ""),)
    source, text = recognized.locate(fact.refs[0])
    assert text == "page 2"
    assert "less than 260 kL" in resolve_source(data, source, parse_locator(text), SETTINGS.readers)


# ---------------------------------------------------------------- the size of the sheet

def test_the_sheet_holds_at_most_sheet_facts_facts_and_the_limit_is_exact(world, monkeypatch):
    recognized = recognize(world, "Tell me about this.")
    count = len(recognized.facts(None))
    assert 1 < count <= provider_module.SHEET_FACTS
    monkeypatch.setattr(provider_module, "SHEET_FACTS", count)
    assert len(recognized.facts(None)) == count
    monkeypatch.setattr(provider_module, "SHEET_FACTS", count - 1)
    assert len(recognized.facts(None)) == count - 1


def test_the_line_of_a_guide_is_counted_within_that_guide_when_there_are_two(tmp_path):
    clear_cache()
    second = ["Nothing to see.", "Depots qualify when storing at most 260 kL per week.", "Closing words."]
    extra = {"S_H": ("SecondGuide.txt", chr(10).join(second).encode("utf-8"))}
    data, found = sf.sources(tmp_path, extra)
    guides = [sf.guide_of(found["S_G"]), sf.guide_of(found["S_H"], second)]
    recognized = SeriesProvider().recognize(sf.question(RULE_PART), found, data, guides, SETTINGS)
    fact = rule_fact(recognized, "guide")
    assert fact.refs == (RowRef("S_H", 2, ""),)
    source, text = recognized.locate(fact.refs[0])
    assert source.source_id == "S_H" and text == format_locator(Line(2))
    assert "at most 260 kL" in resolve_source(data, source, parse_locator(text), SETTINGS.readers)


def test_resources_with_the_same_name_are_told_apart_by_their_index(tmp_path):
    clear_cache()
    record = {"result": {"title": "t", "notes": "Nothing here.", "resources": [
        {"name": "Sheet", "description": "Open to all.", "format": "XLSX", "url": "http://e.test/a.xlsx"},
        {"name": "Sheet", "description": "Depots qualify when storing at most 260 kL per week.",
         "format": "XLSX", "url": "http://e.test/b.xlsx"}]}}
    data, found = sf.sources(tmp_path, {"S_C": ("registry.json", json.dumps(record).encode("utf-8"))})
    recognized = SeriesProvider().recognize(sf.question(RULE_PART), found, data, [sf.guide_of(found["S_G"])], SETTINGS)
    assert rule_fact(recognized, "catalogue resource Sheet").refs == (RowRef("S_C", None, "resources/1"),)
    docs = recognized.facts_for("catalogue", "Which resources are listed?", None, 8)
    assert [f.refs[0].field for f in docs if f.name == "catalogue resource Sheet"] == ["resources/0", "resources/1"]


# ---------------------------------------------------------------- manifest isolation (A1) and JSON safety (A6)

def test_full_manifest_ignores_sources_not_on_the_question(tmp_path):
    clear_cache()
    extra = {
        "S_X1": ("notes.txt", b"Plain text note unrelated to any spreadsheet."),
        "S_X2": ("other.json", json.dumps({"items": [1, 2, 3]}).encode("utf-8")),
    }
    data, manifest = sf.sources(tmp_path, extra)
    foreign = sf.question("What does the note say?", ids=("S_X1", "S_X2"))
    with pytest.raises(NotRecognized) as raised:
        SeriesProvider().recognize(foreign, manifest, data, [], SETTINGS)
    assert raised.value.code == NOT_SERIES
    subset = sf.question("Check the log.", ids=("S_A", "S_C"))
    recognized = SeriesProvider().recognize(subset, manifest, data, [], SETTINGS)
    assert [t.key for t in recognized.loaded.tables] == ["S_A"]
    assert recognized.loaded.entries == ()


@pytest.mark.parametrize("payload", [
    ("[" * (SETTINGS.readers.max_json_depth + 2) + "0" + "]" * (SETTINGS.readers.max_json_depth + 2)).encode("utf-8"),
    ("[" * 2000 + "0" + "]" * 2000).encode("utf-8"),
    b'{"result": [unterminated',
    b"   \n\t ",
    b"\xff\xfe\x80\x81\x82",
])
def test_bad_or_deeply_nested_json_gives_not_recognized(tmp_path, payload):
    clear_cache()
    data, found = sf.sources(tmp_path, {"S_C": ("catalogue.json", payload)})
    question = sf.question("Check the catalogue.", ids=("S_A", "S_C"))
    with pytest.raises(NotRecognized) as raised:
        SeriesProvider().recognize(question, found, data, [], SETTINGS)
    assert raised.value.code == NOT_SERIES
