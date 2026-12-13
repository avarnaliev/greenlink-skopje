"""Reading the files of the family `geocat` (GeoJSON, hits XML, catalogue JSON, guide), recognising the family by the
structure of its sources, the id field, and locating the sources of a fact."""

import hashlib
import json
from dataclasses import replace

import pytest

from answering.answerfixtures import run_settings
from genai_skopje.answering.config import families_on
from genai_skopje.dataset import Source
from genai_skopje.families.provider import Menu, NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.geocat.load import find_sources, year_of
from genai_skopje.geocat.provider import GeocatProvider
from genai_skopje.gtfs.facts import RowRef
from geocatfixtures import GEOGRAPHIC, HITS_COUNT, PROJECTED, build, recognized, with_ledger

ASK = "How many records does the ledger file hold?"
CORE = ("S_reg", "S_cat")


@pytest.fixture
def rec(tmp_path):
    return recognized(tmp_path, ASK)


# --- the readers -------------------------------------------------------------------------------------------------

def test_geojson_reader_keeps_features_geometry_kind_and_z(rec) -> None:
    by_label = {c.label: c for c in rec.world.collections}
    assert (by_label["S_reg"].n, by_label["S_reg"].geom_kind, by_label["S_reg"].has_z) == (30, "point", False)
    assert (by_label["S_outline"].n, by_label["S_outline"].geom_kind, by_label["S_outline"].has_z) == (4, "polygon", False)
    assert (by_label["S_parts"].n, by_label["S_parts"].has_z) == (3, True)


def test_geojson_reader_takes_the_declared_crs_name_and_the_bbox_member(tmp_path) -> None:
    def mutate(docs_):
        docs_["Ledger_Points.geojson"]["crs"] = {"type": "name", "properties": {"name": GEOGRAPHIC}}
        docs_["Ledger_Points.geojson"]["bbox"] = [7.0, 46.0, 8.0, 47.0]
    found = recognized(tmp_path, ASK, mutate=mutate)
    reg = next(c for c in found.world.collections if c.label == "S_reg")
    inv = next(c for c in found.world.collections if c.label == "S_inv")
    assert reg.crs_name == GEOGRAPHIC and reg.bbox() == (7.0, 46.0, 8.0, 47.0)
    assert inv.crs_name is None and inv.bbox()[0] == pytest.approx(7.4401)


def test_hits_reader_takes_the_count_and_the_type_name(rec) -> None:
    (hit,) = rec.world.hits
    assert (hit.count, hit.type_name) == (HITS_COUNT, "ns:parts_example")


def test_catalogue_reader_keeps_the_short_fields_and_the_texts(rec) -> None:
    (cat,) = rec.world.catalogues
    assert cat.title == "Example listing" and dict(cat.fields)["updateInterval"] == "quarterly"
    assert any("pelorix" in text for _, text in cat.texts)


def test_guide_text_is_read_line_by_line(rec) -> None:
    ((label, text),) = rec.world.guide_texts
    assert label == "S_guide" and text.splitlines()[1].startswith("Do not fill")


def test_a_source_is_parsed_once_per_run(tmp_path) -> None:
    q, sources, data, guides, settings = build(tmp_path, question=ASK)
    a = find_sources(q, sources, data, guides, settings.readers, settings.retrieval)
    b = find_sources(q, sources, data, guides, settings.readers, settings.retrieval)
    assert a.collections[0].features is b.collections[0].features


def test_an_oversize_collection_is_streamed_to_the_same_features(tmp_path) -> None:
    q, sources, data, guides, settings = build(tmp_path, question=ASK)
    whole = find_sources(q, sources, data, guides, settings.readers, settings.retrieval)
    other = tmp_path / "other"
    q2, s2, d2, g2, st2 = build(other, question=ASK, mutate=with_ledger(lambda f: None))
    docs_json = json.loads((other / s2["S_reg"].file).read_text(encoding="utf-8"))
    docs_json["crs"] = {"type": "name", "properties": {"name": GEOGRAPHIC}}
    (other / s2["S_reg"].file).write_text(json.dumps(docs_json), encoding="utf-8")
    s2["S_reg"] = replace(s2["S_reg"], bytes=(other / s2["S_reg"].file).stat().st_size, sha256=_sha(other / s2["S_reg"].file))
    streamed = find_sources(q2, s2, d2, g2, replace(st2.readers, max_json_bytes=1000), st2.retrieval)
    reg = next(c for c in streamed.collections if c.label == "S_reg")
    assert reg.n == 30 and reg.features == whole.collections[0].features
    assert reg.crs_name == GEOGRAPHIC
    assert len(streamed.catalogues) == 1 and len(streamed.hits) == 1


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_an_oversize_json_that_is_not_a_feature_collection_is_left_out(tmp_path) -> None:
    q, sources, data, guides, settings = build(tmp_path, question=ASK)
    assert sources["S_cat"].bytes > 100
    found = find_sources(q, sources, data, guides, replace(settings.readers, max_json_bytes=100), settings.retrieval)
    assert "S_cat" not in found.files
    assert [c.label for c in found.collections if c.label == "S_reg"] == ["S_reg"]


def test_a_source_with_a_wrong_hash_is_left_out(tmp_path) -> None:
    q, sources, data, guides, settings = build(tmp_path, question=ASK)
    sources["S_reg"] = replace(sources["S_reg"], sha256="0" * 64)
    found = find_sources(q, sources, data, guides, settings.readers, settings.retrieval)
    assert "S_reg" not in found.files
    assert "S_inv" in found.files


def test_the_id_field_is_the_unique_string_field_with_the_highest_fill(rec) -> None:
    ids = {c.label: c.id_field for c in rec.world.collections}
    assert ids == {"S_reg": "tree_no", "S_inv": "inv_id", "S_outline": "tree_no", "S_parts": "tree_no"}


def test_a_year_is_a_whole_number_between_the_bounds_only() -> None:
    assert [year_of(v) for v in (1700, 2100, "1999", 2000.0)] == [1700, 2100, 1999, 2000]
    assert [year_of(v) for v in (1699, 2101, True, "19x9", 2000.5, None)] == [None] * 6


# --- recognition by structure ------------------------------------------------------------------------------------

def test_the_menu_has_eight_kinds_with_unique_ids(rec) -> None:
    assert isinstance(rec, Menu)
    ids = [kind.id for kind in rec.kinds()]
    assert ids == ["overview", "record_counts", "id_keys", "distance", "shapes", "record_lookup", "catalogue", "doc"]


def test_points_with_an_id_and_a_year_column_and_a_catalogue_are_recognized(tmp_path) -> None:
    assert recognized(tmp_path, ASK, only=CORE) is not None


def test_a_catalogue_is_required(tmp_path) -> None:
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, ASK, only=("S_reg", "S_guide"))
    assert error.value.code == "not_geocat"


def test_points_with_a_gml_an_xsd_and_a_guide_but_no_catalogue_are_not_recognized(tmp_path) -> None:
    q, sources, data, guides, settings = build(tmp_path, question=ASK, only=("S_reg", "S_guide"))
    for name, text in (("Layer.gml", "<?xml version='1.0'?><gml:FeatureCollection xmlns:gml='urn:x'/>"),
                       ("Layer.xsd", "<?xml version='1.0'?><xs:schema xmlns:xs='urn:y'/>")):
        path = tmp_path / "sources" / name
        path.write_text(text, encoding="utf-8")
        sources[name] = Source(name, f"sources/{name}", "Test", name, "city", "CC BY 4.0", path.stat().st_size,
                               _sha(path))
    q = replace(q, source_ids=tuple(sources))
    with pytest.raises(NotRecognized) as error:
        GeocatProvider().recognize(q, sources, data, guides, settings)
    assert error.value.code == "not_geocat"


def test_a_catalogue_alone_without_points_is_not_recognized(tmp_path) -> None:
    with pytest.raises(NotRecognized):
        recognized(tmp_path, ASK, only=("S_cat", "S_outline", "S_guide"))


def test_points_without_a_year_like_column_are_not_recognized(tmp_path) -> None:
    def mutate(docs_):
        for feature in docs_["Ledger_Points.geojson"]["features"]:
            feature["properties"]["plant_year"] = "unknown"
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, ASK, mutate=mutate, only=CORE)
    assert error.value.code == "not_geocat"


def test_points_without_an_id_field_are_not_recognized(tmp_path) -> None:
    def mutate(docs_):
        for feature in docs_["Ledger_Points.geojson"]["features"]:
            feature["properties"]["tree_no"] = "same"
    with pytest.raises(NotRecognized):
        recognized(tmp_path, ASK, mutate=mutate, only=CORE)


def test_nineteen_points_are_too_few(tmp_path) -> None:
    def mutate(docs_):
        docs_["Ledger_Points.geojson"]["features"] = docs_["Ledger_Points.geojson"]["features"][:19]
    with pytest.raises(NotRecognized):
        recognized(tmp_path, ASK, mutate=mutate, only=CORE)

    def exactly_twenty(docs_):
        docs_["Ledger_Points.geojson"]["features"] = docs_["Ledger_Points.geojson"]["features"][:20]
    assert recognized(tmp_path / "b", ASK, mutate=exactly_twenty, only=CORE) is not None


def test_a_question_that_names_nothing_of_the_data_has_no_entities(tmp_path) -> None:
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, "What is the weather like in the city?")
    assert error.value.code == "no_entities"


def test_the_flag_is_off_by_default_and_the_hash_is_that_of_before() -> None:
    off = run_settings("http://127.0.0.1:9")
    assert off.answering.family_geocat is False and not families_on(off.answering)
    assert not GeocatProvider().enabled(off.answering)
    on = replace(off, answering=replace(off.answering, family_geocat=True))
    assert GeocatProvider().enabled(on.answering) and families_on(on.answering)
    assert "geocat" in [p.name for p in providers()]
    gtfs_only = replace(off, answering=replace(off.answering, family_gtfs=True))
    assert gtfs_only.run_hash({}) != off.run_hash({})
    assert gtfs_only.run_hash({}) == replace(gtfs_only, answering=replace(
        gtfs_only.answering, family_geocat=False)).run_hash({})


def test_the_hash_with_only_gtfs_on_is_the_hash_over_the_sections_without_the_geocat_flag() -> None:
    from dataclasses import asdict
    from genai_skopje.answering.config import AUDIT_NOTES_PREFIX, PROVIDER_PREFIXES
    from genai_skopje.budget import settings_hash
    gtfs_only = run_settings("http://127.0.0.1:9", family_gtfs=True)
    assert gtfs_only.answering.family_geocat is False
    off_flags = {flag for flag in PROVIDER_PREFIXES if flag != "family_gtfs"}
    off_prefixes = tuple(f"{flag}_" for flag in off_flags) + tuple(PROVIDER_PREFIXES[flag] for flag in off_flags)
    answering = {name: value for name, value in asdict(gtfs_only.answering).items()
                 if name not in off_flags and not name.startswith(off_prefixes)
                 and not name.startswith(AUDIT_NOTES_PREFIX)
                 and name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note")}
    expected = settings_hash({"model": gtfs_only.model, "answering": answering, "packing": gtfs_only.packing,
                              "retrieval": gtfs_only.retrieval, "readers": gtfs_only.readers,
                              "tools": gtfs_only.tools, "prompts": gtfs_only.prompt_hashes({}),
                              "vision": gtfs_only.vision})
    assert gtfs_only.run_hash({}) == expected
    both = run_settings("http://127.0.0.1:9", family_gtfs=True, family_geocat=True)
    assert both.run_hash({}) != expected


def test_the_notes_count_records() -> None:
    from genai_skopje.geocat.provider import NOTES
    assert "records" in NOTES


# --- locate ------------------------------------------------------------------------------------------------------

def test_locate_a_feature_by_row(rec) -> None:
    assert rec.locate(RowRef("S_reg", 7, "street")) == (rec.world.files["S_reg"], "feature 7")


def test_locate_a_collection_without_a_row_gives_the_first_feature(rec) -> None:
    assert rec.locate(RowRef("S_reg", None, ""))[1] == "feature 1"


def test_locate_a_catalogue_pointer_with_escaped_tokens(rec) -> None:
    assert rec.locate(RowRef("S_cat", None, "/result/notes"))[1] == "/result/notes"
    assert rec.locate(RowRef("S_cat", None, "/a~1b/c~0d"))[1] == "/a~1b/c~0d"


def test_locate_a_guide_line(rec) -> None:
    assert rec.locate(RowRef("S_guide", 3, ""))[1] == "line 3"


def test_locate_a_guide_without_a_line_gives_nothing(rec) -> None:
    assert rec.locate(RowRef("S_guide", None, "")) is None


def test_locate_the_hits_document_is_the_top_level(rec) -> None:
    assert rec.locate(RowRef("S_hits", None, "numberOfFeatures"))[1] == "top level"


def test_locate_an_unknown_source_gives_nothing(rec) -> None:
    assert rec.locate(RowRef("absent", 1, "")) is None


def test_the_projected_crs_of_the_context_is_found_through_the_verified_table(rec) -> None:
    assert rec.world.project is not None
    assert rec.world.crs == PROJECTED


# --- malformed files return NotRecognized, never raise -----------------------------------------------------------

def _overwrite_source(tmp_path, sources, sid: str, raw: bytes) -> None:
    path = tmp_path / sources[sid].file
    path.write_bytes(raw)
    sources[sid] = replace(sources[sid], bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def test_malformed_properties_as_list_returns_not_recognized(tmp_path) -> None:
    def mutate(docs_):
        docs_["Ledger_Points.geojson"]["features"][0]["properties"] = ["not", "a", "mapping"]
    with pytest.raises(NotRecognized):
        recognized(tmp_path, ASK, mutate=mutate, only=CORE)


def test_malformed_non_utf8_bytes_returns_not_recognized(tmp_path) -> None:
    q, sources, data, guides, settings = build(tmp_path, question=ASK, only=("S_reg", "S_cat", "S_guide"))
    # UTF-8 BOM followed by invalid UTF-8 bytes triggers UnicodeDecodeError inside head_text/text_lines.
    bad_bytes = b"\xef\xbb\xbf\xff\xfe\x80\x81"
    _overwrite_source(tmp_path, sources, "S_reg", bad_bytes)
    _overwrite_source(tmp_path, sources, "S_guide", bad_bytes)
    with pytest.raises(NotRecognized):
        GeocatProvider().recognize(q, sources, data, guides, settings)


def test_malformed_coordinates_as_text_returns_not_recognized(tmp_path) -> None:
    def mutate(docs_):
        docs_["Ledger_Points.geojson"]["features"][0]["geometry"] = {"type": "Point", "coordinates": ["east", "north"]}
    with pytest.raises(NotRecognized):
        recognized(tmp_path, ASK, mutate=mutate, only=CORE)


def test_malformed_ring_of_numbers_returns_not_recognized(tmp_path) -> None:
    def mutate(docs_):
        docs_["Outline_Drawing.geojson"]["features"][0]["geometry"] = {"type": "Polygon", "coordinates": [[1, 2, 3]]}
    with pytest.raises(NotRecognized):
        recognized(tmp_path, ASK, mutate=mutate, only=("S_reg", "S_cat", "S_outline"))


@pytest.mark.parametrize("payload", [
    b"",
    b'{"type": "FeatureCollection", "features": [{"type": "Feature"',
    b"[" * 1200 + b"]" * 1200,
], ids=["empty", "truncated", "deeply_nested"])
def test_empty_truncated_and_deeply_nested_files_return_not_recognized(tmp_path, payload: bytes) -> None:
    q, sources, data, guides, settings = build(tmp_path, question=ASK, only=CORE)
    _overwrite_source(tmp_path, sources, "S_reg", payload)
    with pytest.raises(NotRecognized):
        GeocatProvider().recognize(q, sources, data, guides, settings)


def test_superscript_and_overlong_digit_strings_in_fields_never_raise(tmp_path) -> None:
    from genai_skopje.geocat import kinds
    overlong = "9" * 5000
    assert year_of("²") is None
    assert year_of(overlong) is None
    assert year_of(10**500) is None
    assert kinds._num_eq("²", 2.0) is False
    assert kinds._num_eq(overlong, 9.0) is False
    assert kinds._num_eq(10**500, 1.0) is False

    # Non-year field holding superscript and >4300-digit string does not crash recognize or lookup.
    def mutate_note(docs_):
        docs_["Ledger_Points.geojson"]["features"][0]["properties"]["odd_num"] = "²"
        docs_["Ledger_Points.geojson"]["features"][1]["properties"]["odd_num"] = overlong
        docs_["Ledger_Points.geojson"]["features"][2]["properties"]["odd_num"] = "7"
    rec_ = recognized(tmp_path / "note", ASK, mutate=mutate_note, only=CORE)
    assert rec_.facts_for("record_lookup", "Look at odd_num 7 in the ledger.", None, 5)

    # All year values replaced with superscript / overlong string -> NotRecognized (not ValueError).
    def mutate_years(docs_):
        for i, feature in enumerate(docs_["Ledger_Points.geojson"]["features"]):
            feature["properties"]["plant_year"] = "²" if i % 2 == 0 else overlong
    with pytest.raises(NotRecognized) as err:
        recognized(tmp_path / "years", ASK, mutate=mutate_years, only=CORE)
    assert err.value.code == "not_geocat"


def test_overlong_hits_record_count_returns_not_recognized(tmp_path) -> None:
    overlong = "9" * 5000
    xml = (
        f'<?xml version="1.0"?><wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
        f'numberOfFeatures="{overlong}"/>'
    ).encode("utf-8")
    q, sources, data, guides, settings = build(tmp_path, question=ASK, only=("S_reg", "S_cat", "S_hits"))
    _overwrite_source(tmp_path, sources, "S_hits", xml)
    found = find_sources(q, sources, data, guides, settings.readers, settings.retrieval)
    assert found.damaged_geojson is True and found.hits == []
    with pytest.raises(NotRecognized) as err:
        GeocatProvider().recognize(q, sources, data, guides, settings)
    assert err.value.code == "damaged_source"


@pytest.mark.parametrize("target_sid", ["S_reg", "S_cat"])
def test_overlong_json_integer_returns_not_recognized(tmp_path, target_sid: str) -> None:
    overlong_json = ('{"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"n": '
                     + ("1" * 5000) + '}, "geometry": null}]}').encode("utf-8")
    q, sources, data, guides, settings = build(tmp_path, question=ASK, only=CORE)
    _overwrite_source(tmp_path, sources, target_sid, overlong_json)
    found = find_sources(q, sources, data, guides, settings.readers, settings.retrieval)
    assert found.damaged_geojson is True
    with pytest.raises(NotRecognized) as err:
        GeocatProvider().recognize(q, sources, data, guides, settings)
    assert err.value.code == "damaged_source"


def test_overlong_crs_code_in_file_never_raises_during_fact_computation(tmp_path) -> None:
    overlong_crs = "EPSG:" + ("9" * 5000)

    def mutate(docs_):
        docs_["Ledger_Points.geojson"]["crs"] = {"type": "name", "properties": {"name": overlong_crs}}
    rec_ = recognized(tmp_path, ASK, mutate=mutate, only=CORE)
    overview_facts = rec_.facts_for("overview", ASK, None, 5)
    assert overview_facts and overview_facts[0].value == 30
    assert rec_.facts_for("distance", "Which ledger records are within 20 m of QX-110?", None, 5) == []


@pytest.mark.parametrize("exc_cls", [ValueError, RecursionError])
def test_recognize_boundary_turns_value_and_recursion_errors_into_not_recognized(tmp_path, monkeypatch, exc_cls) -> None:
    from genai_skopje.geocat import provider as geocat_provider
    q, sources, data, guides, settings = build(tmp_path, question=ASK, only=CORE)

    def boom(*_args, **_kwargs):
        raise exc_cls("malformed")
    monkeypatch.setattr(geocat_provider, "_is_geocat", boom)
    with pytest.raises(NotRecognized) as err:
        GeocatProvider().recognize(q, sources, data, guides, settings)
    assert err.value.code == "damaged_source"
