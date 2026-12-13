"""The inventory provider: recognition (yes and no), the sources of the question only, the evidence locators, the kinds
the program is sure of for each case, and the flag."""

import json
from pathlib import Path

import pytest

from genai_skopje.families.answer import attempt_family
from genai_skopje.families.provider import Kind, NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.inventory.provider import InventoryProvider
from invfixtures import META, folder, question, records, recognized, settings

MANY = [{"Item": f"A{n}", "Size": n * 1.5} for n in range(30)]


def refused(root: Path, text: str, **kwargs: object) -> str:
    with pytest.raises(NotRecognized) as error:
        recognized(root, text, **kwargs)
    return error.value.code


@pytest.fixture(scope="module")
def rec(tmp_path_factory: pytest.TempPathFactory):
    return recognized(tmp_path_factory.mktemp("lamps"), "Hgt_m of Lantern")


# Recognition.

def test_a_question_with_a_record_array_and_a_named_column_is_recognised(rec) -> None:
    assert rec.data.source_id == "DATA" and rec.meta[0].source_id == "META"
    assert [doc.source.source_id for doc in rec.docs] == ["DOC"]
    assert len(rec.inventory.records) == 24


def test_the_metadata_and_the_documents_are_optional(tmp_path: Path) -> None:
    found = recognized(tmp_path, "the Hgt_m", meta=None, doc=None)
    assert found.meta is None and found.docs == []
    assert [fact.topic for fact in found.facts_for("dataset", "what is it", None, 8)] == ["fields", "fields"]
    assert found.facts_for("rules", "what is it", None, 8) == []


@pytest.mark.parametrize("document", [
    {"result": {"records": MANY}},
    {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"Item": n}} for n in range(30)]},
    MANY[:19],
    [{"Item": n, "Inner": {"a": 1}} for n in range(30)],
])
def test_a_file_that_is_not_an_array_of_enough_flat_records_is_not_recognised(tmp_path: Path, document) -> None:
    assert refused(tmp_path, "the Item", data=document) == "no_records"


def test_a_file_over_the_byte_limit_is_not_recognised(tmp_path: Path) -> None:
    data_dir, sources = folder(tmp_path)
    size = sources["DATA"].bytes
    provider = InventoryProvider()
    assert provider.recognize(question("Hgt_m"), sources, data_dir, (), settings(inventory_max_bytes=size))
    with pytest.raises(NotRecognized) as error:
        provider.recognize(question("Hgt_m"), sources, data_dir, (), settings(inventory_max_bytes=size - 1))
    assert error.value.code == "no_records"


def test_a_question_that_names_no_column_of_the_file_and_no_record_is_not_recognised(tmp_path: Path) -> None:
    assert refused(tmp_path, "How tall are the tallest lamp posts of the city?") == "no_entities"
    assert refused(tmp_path, "What is the _row of the oldest post?") == "no_entities"
    assert refused(tmp_path, "What is in record 70?") == "no_entities"


def test_a_column_named_in_the_context_is_used_for_recognition_and_facts(tmp_path: Path) -> None:
    data_dir, sources = folder(tmp_path)
    found = InventoryProvider().recognize(
        question("What is the average?", context="Compute over Hgt_m for Lantern."),
        sources, data_dir, (), settings(),
    )
    assert found is not None
    assert found.sure_kinds("What is the average?") == ["stats"]
    facts = found.facts_for("stats", "What is the average?", None, 5)
    assert facts and "4.20" in facts[0].sentence and "Kind = Lantern" in facts[0].sentence


def test_a_record_number_that_a_key_column_holds_is_enough(tmp_path: Path) -> None:
    assert recognized(tmp_path, "What is in record 7?") is not None
    assert recognized(tmp_path / "b", "What is in record 26?") is not None


def test_a_column_name_inside_a_longer_word_is_no_entity(tmp_path: Path) -> None:
    assert refused(tmp_path, "The Hgt_mean of the posts.") == "no_entities"


# The sources of the question only.

def test_only_the_sources_of_the_question_count_when_the_manifest_holds_others(tmp_path: Path) -> None:
    other = [{"Hgt_m": n * 1.0, "Colour": f"c{n}"} for n in range(30)]
    extra = {"OTHERDATA": ("other.json", json.dumps(other).encode()),
             "OTHERDOC": ("other.md", b"Hgt_m is measured in feet and counts every spaces blank rule.\n")}
    data_dir, sources = folder(tmp_path, extra=extra)
    ours = InventoryProvider().recognize(question("Hgt_m of Lantern"), sources, data_dir, (), settings())
    assert ours.data.source_id == "DATA" and [doc.source.source_id for doc in ours.docs] == ["DOC"]
    assert "Colour" not in [column.name for column in ours.inventory.columns]
    found = ours.facts_for("rules", "Does Hgt_m count spaces as blank?", None, 8)
    assert [fact.sentence for fact in found] == [
        "The documents say: The Cond field is typed by hand and may hold only spaces."]


def test_a_data_file_that_is_in_the_manifest_but_not_in_the_question_is_not_used(tmp_path: Path) -> None:
    data_dir, sources = folder(tmp_path)
    with pytest.raises(NotRecognized) as error:
        InventoryProvider().recognize(question("Hgt_m", ("META", "DOC")), sources, data_dir, (), settings())
    assert error.value.code == "no_records"


def test_two_data_files_of_records_in_the_question_are_not_recognised(tmp_path: Path) -> None:
    extra = {"SECOND": ("second.json", json.dumps(records({1: {"Kind": "Plinth"}})).encode())}
    data_dir, sources = folder(tmp_path, extra=extra)
    with pytest.raises(NotRecognized) as error:
        InventoryProvider().recognize(question("Hgt_m", ("SECOND", "DATA")), sources, data_dir, (), settings())
    assert error.value.code == "several_record_files"
    found = InventoryProvider().recognize(question("Hgt_m", ("SECOND", "META")), sources, data_dir, (), settings())
    assert found.data.source_id == "SECOND"


def test_the_metadata_of_another_question_is_not_used(tmp_path: Path) -> None:
    other = {"result": {"title": "Another dataset", "resources": [{"total_record_count": 7}]}}
    data_dir, sources = folder(tmp_path, extra={"OTHERMETA": ("o.json", json.dumps(other).encode())})
    found = InventoryProvider().recognize(question("Hgt_m"), sources, data_dir, (), settings())
    assert found.facts_for("dataset", "what", None, 8)[0].sentence.startswith("The catalogue describes the dataset: Lamp")
    assert found.meta[1] == META["result"]


# The locators.

def test_a_record_is_located_by_a_key_a_field_by_its_column_the_catalogue_by_a_pointer_a_document_by_a_line(rec
                                                                                                          ) -> None:
    data, meta, doc = rec.data, rec.meta[0], rec.docs[0].source
    assert rec.locate(RowRef("data", 10, "Asset_no")) == (data, "Asset_no=14")
    assert rec.locate(RowRef("data", 10, "Ref_code")) == (data, "Ref_code=LP-010")
    assert rec.locate(RowRef("data", 10, "")) == (data, "Asset_no=14")
    assert rec.locate(RowRef("data", 10, "Hgt_m")) == (data, "Asset_no=14")
    assert rec.locate(RowRef("agg", 2, "Hgt_m")) == (data, "/1/Hgt_m")
    assert rec.locate(RowRef("agg", 25, "Hgt_m")) is None
    assert rec.locate(RowRef("agg", 1, "Missing")) is None
    assert rec.locate(RowRef("key", None, "KindLantern")) == (data, "Kind=Lantern")
    assert rec.locate(RowRef("data", None, "")) == (data, "top level")
    assert rec.locate(RowRef("meta", None, "result/notes")) == (meta, "/result/notes")
    assert rec.locate(RowRef("doc:DOC", 4)) == (doc, "line 4")
    assert rec.locate(RowRef("code_list", 3)) is None
    assert rec.locate(RowRef("doc:OTHER", 4)) is None


def test_a_place_that_is_not_there_has_no_locator(rec) -> None:
    assert rec.locate(RowRef("data", 25, "Asset_no")) is None
    assert rec.locate(RowRef("data", 0, "Asset_no")) is None
    assert rec.locate(RowRef("meta", None, "")) is None
    assert rec.locate(RowRef("doc:DOC", None)) is None
    assert rec.locate(RowRef("nothing", 1)) is None


def test_a_key_that_cannot_be_written_in_a_locator_falls_to_the_next_key_column(tmp_path: Path) -> None:
    rows = [{"Id": n, "Tag": f"a|{n}", "Size": n + 0.5} for n in range(25)]
    data_dir, sources = folder(tmp_path, data=rows, meta=None, doc=None)
    found = InventoryProvider().recognize(question("Size", ("DATA",)), sources, data_dir, (), settings())
    assert found.locate(RowRef("data", 3, "Tag")) == (found.data, "Id=2")
    rows = [{"Tag": f"a|{n}", "Size": n + 0.5} for n in range(25)]
    data_dir, sources = folder(tmp_path / "b", data=rows, meta=None, doc=None)
    found = InventoryProvider().recognize(question("Size", ("DATA",)), sources, data_dir, (), settings())
    assert found.locate(RowRef("data", 3, "Tag")) is None


# The menu and the kinds the program is sure of.

def test_the_menu_has_seven_kinds_with_unique_ids_and_plain_descriptions(rec) -> None:
    kinds = rec.kinds()
    assert [kind.id for kind in kinds] == ["stats", "records", "counts", "blank", "codes", "dataset", "rules"]
    assert all(isinstance(kind, Kind) and kind.description for kind in kinds)
    assert rec.facts_for("nothing", "x", None, 8) == []


@pytest.mark.parametrize("part, kinds", [
    ("What is in Asset_no 14?", ["records"]),
    ("Show record 7.", ["records"]),
    ("What is the highest Hgt_m?", ["records"]),
    ("Which post has the smallest Wid_m?", ["records"]),
    ("How many Cond values are blank?", ["blank"]),
    ("Is any Memo missing?", ["blank", "rules"]),
    ("How many records are left after excluding Lantern?", ["counts"]),
    ("How many Lantern and Pillar posts are there?", ["counts"]),
    ("How many Lantern posts are there?", ["counts"]),
    ("How many records have Hgt_m>0?", ["counts"]),
    ("Count the items showing a positive Hgt_m.", ["counts"]),
    ("How many records have Hgt_m>0 and how many Wid_m=0?", ["counts"]),
    ("What is the mean Hgt_m?", ["stats"]),
    ("What is the mean Hgt_m of the records with Hgt_m>0?", ["stats", "counts"]),
    ("What is the range of Wid_m?", ["stats"]),
    ("Hgt_m of Lantern", ["stats"]),
    ("Which Band code 3 posts have what Hgt_m range?", ["codes"]),
    ("Do the export columns include geometry?", ["dataset", "rules"]),
    ("Does the inventory show that the street office keeps the list?", ["rules", "dataset"]),
])
def test_the_kinds_the_program_is_sure_of_come_from_the_entities_and_general_words(rec, part: str, kinds) -> None:
    assert rec.sure_kinds(part) == kinds


def test_an_interpretation_adds_the_record_and_the_codes_of_the_question(tmp_path: Path) -> None:
    found = recognized(tmp_path, "Compare Asset_no 14 with the codes of Band. Does this show a pattern?")
    assert found.sure_kinds("Does this show a pattern?") == ["rules", "dataset", "records", "codes"]
    assert found.sure_kinds("What is Asset_no 14?") == ["records"]


def test_a_part_without_entities_takes_those_of_the_whole_question(tmp_path: Path) -> None:
    found = recognized(tmp_path, "Compare Lantern and Pillar on Hgt_m. What is the highest? And the average?")
    assert found.sure_kinds("What is the highest?") == ["records"]
    assert found.sure_kinds("And the average?") == ["stats"]


def test_a_numeric_field_alone_is_stats_and_an_uncovered_text_field_alone_is_refused(tmp_path: Path) -> None:
    found = recognized(tmp_path, "Hgt_m", meta=None, doc=None)
    assert found.sure_kinds("Hgt_m") == ["stats"]
    assert refused(tmp_path / "b", "Kind", meta=None, doc=None) == "inventory_part_1_has_no_fact_of_a_sure_kind"


# The facts of the whole question, the notes and the flag.

def test_the_notes_say_what_the_facts_mean(rec) -> None:
    assert rec.notes == settings().answering.inventory_notes
    assert rec.notes == "The files are an export of records."


def test_the_one_sheet_path_takes_the_first_facts_of_the_sure_kinds_by_turns(tmp_path: Path) -> None:
    found = recognized(tmp_path, "What is the highest Hgt_m?")
    sheet = found.facts(None)
    assert [fact.sentence[:20] for fact in sheet] == ["Maximum Hgt_m over a", "Record with Asset_no"]


def test_the_flag_is_off_by_default_and_turns_the_provider_on() -> None:
    off = settings(family_inventory=False).answering
    assert InventoryProvider().enabled(off) is False
    assert InventoryProvider().enabled(settings().answering) is True


def test_the_provider_comes_after_gtfs_in_the_registry() -> None:
    names = [item.name for item in providers()]
    assert "gtfs" in names and "inventory" in names and names.index("gtfs") < names.index("inventory")


def test_with_the_flag_off_the_provider_is_not_tried(tmp_path: Path) -> None:
    class Spy(InventoryProvider):
        tried = 0

        def recognize(self, *args, **kwargs):
            Spy.tried += 1
            return super().recognize(*args, **kwargs)

    data_dir, sources = folder(tmp_path)
    off = settings(family_inventory=False)
    for registry in ((Spy(),), (Spy(), *providers())):
        done = attempt_family(question("Hgt_m"), None, None, sources=sources, data_dir=data_dir, cache_dir=None,
                              settings=off, prompts=None, server=None, budget=None, log=None, trace=None,
                              registry=registry)
        assert done is None
    assert Spy.tried == 0
