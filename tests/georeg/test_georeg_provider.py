"""The provider: the flag, recognition, the one-sheet path, the places of the facts and the run hash."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import FAMILY_FLAGS, load_answering_settings, load_run_settings
from genai_skopje.families.provider import NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.budget import settings_hash
from genai_skopje.georeg.render import RowRef
from genai_skopje.locators import parse_locator
from genai_skopje.georeg.provider import GeoregProvider
from georeg.georegfixtures import IDS, extract_sources, js, question, settings, write

A = IDS[0]


def make(tmp_path: Path, text: str = "Tell me about the extract.", context: str = ""):
    sources = extract_sources(tmp_path)
    return sources, GeoregProvider().recognize(question(sources, text, context), sources, tmp_path, [],
                                            settings(family_georeg=True))


def test_the_flag_is_off_by_default_and_the_provider_is_listed_but_not_enabled() -> None:
    answering = load_answering_settings(None)
    assert answering.family_georeg is False and "family_georeg" in FAMILY_FLAGS
    names = [item.name for item in providers()]
    assert "georeg" in names and "gtfs" in names
    assert not any(item.enabled(answering) for item in providers())
    assert GeoregProvider().enabled(replace(answering, family_georeg=True))


def test_the_georeg_words_are_not_settings_of_the_run() -> None:
    names = set(vars(load_answering_settings(None)))
    assert not {name for name in names if name.startswith("georeg")}


def test_with_every_family_off_the_run_hash_ignores_the_family_settings() -> None:
    base = load_run_settings(None)
    changed = replace(base, answering=replace(base.answering, family_max_calls=3))
    assert base.run_hash({}) == changed.run_hash({})


def test_the_georeg_flag_changes_the_hash_and_the_gtfs_settings_stay_out_with_it_on() -> None:
    base = load_run_settings(None)
    on = replace(base, answering=replace(base.answering, family_georeg=True))
    assert on.run_hash({}) != base.run_hash({})
    other = replace(on, answering=replace(on.answering, gtfs_pick_max_tokens=base.answering.gtfs_pick_max_tokens + 1))
    assert other.run_hash({}) == on.run_hash({})


def test_a_question_without_a_register_is_not_recognized(tmp_path: Path) -> None:
    other = {"T1": write(tmp_path, "T1", "trees.json", js([{"type": "oak"}]))}
    with pytest.raises(NotRecognized):
        GeoregProvider().recognize(question(other), other, tmp_path, [], settings(family_georeg=True))


def test_the_notes_say_the_values_were_computed_and_hold_no_data_value(tmp_path: Path) -> None:
    _, rec = make(tmp_path)
    assert "computed by the program" in rec.notes and "Test" not in rec.notes
    assert "trailing zeros" in rec.notes and "thousands commas" in rec.notes


def test_the_one_sheet_path_gives_the_facts_of_the_sure_kinds_of_the_whole_question(tmp_path: Path) -> None:
    _, rec = make(tmp_path, f"Which parcels cover {A}, and what share does PLOT-B hold?")
    facts = rec.facts(None)
    assert facts[0].sentence.startswith("Parcel PLOT-B of building")
    assert 1 < len(facts) <= 8


def test_a_fact_carries_its_main_value_and_the_places_it_comes_from(tmp_path: Path) -> None:
    sources, rec = make(tmp_path)
    first = rec.facts_for("addresses", f"address links of {A}", None, 3)[2]
    assert first.value == "ADDR-A1"
    assert first.refs == (RowRef("S1", 1, "addresses/0"),)


def test_locate_gives_a_pointer_a_feature_a_line_and_a_collection_field(tmp_path: Path) -> None:
    sources, rec = make(tmp_path)
    source, text = rec.locate(RowRef("S1", 12, "addresses/1"))
    assert source is sources["S1"] and text == "/11/addresses/1"
    assert parse_locator(text).tokens == ("11", "addresses", "1")
    assert rec.locate(RowRef("S2", 3))[1] == "/2"
    assert rec.locate(RowRef("S3", 2))[0] is sources["S3"]
    assert rec.locate(RowRef("S3", 2))[1] == "feature 2"
    assert rec.locate(RowRef("S5", 2)) == (sources["S5"], "line 2")
    assert rec.locate(RowRef("S4", None, "area_scope.label")) == (sources["S4"], "/area_scope/label")
    assert rec.locate(RowRef("S1"))[0] is sources["S1"]
    assert rec.locate(RowRef("nope", 1)) is None


def test_every_fact_of_every_kind_has_places_the_locator_can_write(tmp_path: Path) -> None:
    _, rec = make(tmp_path, context="Work in EPSG:2154.")
    cases = (("building", A), ("addresses", A), ("extract", "How many records across the extract?"),
             ("parcels", f"parcels of {A}"), ("guide_notes", "ownership status"), ("footprint", A),
             ("distances", f"closest to {A}"), ("selection", "more than 1 address links and fewer than 9 parcel links"),
             ("rates", "€5 per building"))
    for kind, part in cases:
        found = rec.facts_for(kind, part, None, 8)
        assert found, kind
        for item in found:
            assert item.refs, (kind, item.sentence)
            for ref in item.refs:
                assert rec.locate(ref) is not None, (kind, ref)


def test_a_fact_without_places_is_about_the_records_file_as_a_whole_and_places_are_capped(tmp_path: Path) -> None:
    _, rec = make(tmp_path, context="Work in EPSG:2154.")
    selected = rec.facts_for("selection", "more than 0 address links and more than 0 parcel links", None, 8)[0]
    assert len(selected.refs) == rec.settings.answering.family_refs_per_fact
    assert rec.facts_for("rates", "Pay €5 for each building.", None, 8)[0].refs == (RowRef("S1"),)


def test_the_locator_of_each_kind_of_place_on_a_missing_or_malformed_reference(tmp_path: Path) -> None:
    sources, rec = make(tmp_path)
    assert rec.locate(RowRef("S2", 3, "plots/0"))[1] == "/2/plots/0"
    assert rec.locate(RowRef("S3", None))[1] == "top level"
    assert rec.locate(RowRef("S5", None))[1] == "top level"
    assert rec.locate(RowRef("S4", None, ""))[1] == "top level"
    assert rec.locate(RowRef("S1", 1, "a b"))[0] is sources["S1"]


def test_with_gtfs_on_and_georeg_off_the_hash_is_the_one_without_the_georeg_flag() -> None:
    base = load_run_settings(None)
    gtfs = replace(base, answering=replace(base.answering, family_gtfs=True))
    both = replace(gtfs, answering=replace(gtfs.answering, family_georeg=True))
    assert both.run_hash({}) != gtfs.run_hash({})
    # With family_georeg off, its flag is absent from the hashed answering settings.
    assert gtfs.run_hash({}) == replace(base, answering=replace(base.answering, family_gtfs=True, family_georeg=False)).run_hash({})


def test_every_data_kind_main_fact_populates_literal_keys_capped_at_four(tmp_path: Path) -> None:
    _, rec = make(tmp_path, context="Work in EPSG:2154.")
    cases = (
        ("building", f"Longitude and latitude of {A}?"),
        ("addresses", f"Address links of {A}?"),
        ("extract", "How many records across the extract?"),
        ("parcels", f"Parcels of {A}?"),
        ("footprint", f"Footprint of {A}?"),
        ("distances", f"Closest marker to {A}?"),
        ("selection", "Buildings with more than 1 address link and fewer than 9 parcel links?"),
        ("rates", "Pay €5 per building."),
        ("guide_notes", "What values does `status` take?"),
    )
    for kind, part in cases:
        found = rec.facts_for(kind, part, None, 8)
        assert found, kind
        if kind != "guide_notes":
            assert found[0].keys, (kind, found[0].sentence)
        else:
            assert any(item.keys for item in found), (kind, [item.sentence for item in found])
        for item in found:
            assert len(item.keys) <= 4, (kind, item.keys)
            for key in item.keys:
                assert key in item.sentence, (kind, key, item.sentence)
