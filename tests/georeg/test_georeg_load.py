"""Recognising and reading the invented geographic building-register extract."""

from pathlib import Path

import pytest

from genai_skopje.families.provider import NotRecognized
from genai_skopje.georeg.load import COLLECTION, DETAILS, FEATURES, GUIDE, RECORDS, find_extract
from georeg.georegfixtures import IDS, extract_sources, js, question, write

BIG = 10_000_000


def test_the_files_get_their_roles_and_the_buildings_follow_the_records_order(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path)
    extract = find_extract(question(sources), sources, tmp_path, BIG)
    assert [item.role for item in extract.files] == [RECORDS, DETAILS, FEATURES, COLLECTION, GUIDE]
    assert [item.rnb_id for item in extract.buildings] == IDS
    assert extract.file(RECORDS).count == 6 and extract.file(RECORDS).ids == tuple(IDS)
    assert extract.file(DETAILS).ids == tuple(reversed(IDS))


def test_the_details_are_joined_by_rnb_id_and_the_places_name_each_file(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path)
    extract = find_extract(question(sources), sources, tmp_path, BIG)
    first = extract.by_id[IDS[0]]
    assert [plot.id for plot in first.plots] == ["PLOT-A", "PLOT-B"]
    assert first.plots[1].bdg_cover_ratio == 0.3
    assert first.places == {"S1": 1, "S2": 6, "S3": 1}
    assert extract.by_id[IDS[2]].plots == ()
    assert [a.id for a in extract.by_id[IDS[3]].addresses] == ["ADDR-C1", "ADDR-C2", "ADDR-C3"]
    assert extract.by_id[IDS[1]].ext_ids[0].created_at.startswith("2030-")


def test_the_marker_is_kept_as_written_and_the_shape_is_the_geometry(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path)
    first = find_extract(question(sources), sources, tmp_path, BIG).by_id[IDS[0]]
    assert first.point == (5.0, 45.1) and first.point_text == ("5.0", "45.1")
    assert first.shape["type"] == "Polygon" and first.feature_geometry == first.shape


def test_the_collection_is_flattened_one_level_and_the_guide_keeps_its_lines(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path)
    extract = find_extract(question(sources), sources, tmp_path, BIG)
    assert dict(extract.collection)["area_scope.label"] == "Testville"
    assert extract.collection[0] == ("issued_by", "Example Register")
    assert extract.guide[1].line == 2 and extract.guide[1].text.startswith("The status field")
    assert extract.address_sources == ("srcalpha", "srcbeta")
    assert extract.ext_sources == ("Reg Beta", "Topo Alpha")
    assert "bdg_cover_ratio" in extract.field_names and "street_rep" in extract.field_names


def test_a_file_with_plots_alone_is_the_records_view(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path, features=False, collection=False, guide=False)
    only = {"S2": sources["S2"]}
    extract = find_extract(question(only), only, tmp_path, BIG)
    assert [item.role for item in extract.files] == [RECORDS]
    assert extract.buildings[0].rnb_id == IDS[-1] and extract.has_plots


def test_without_the_details_the_plots_are_none(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path, details=False)
    extract = find_extract(question(sources), sources, tmp_path, BIG)
    assert extract.by_id[IDS[0]].plots is None and not extract.has_plots


def test_a_json_that_is_no_building_register_is_not_recognized(tmp_path: Path) -> None:
    other = {"T1": write(tmp_path, "T1", "trees.json", js([{"type": "oak", "year": "2031"}]))}
    with pytest.raises(NotRecognized) as error:
        find_extract(question(other), other, tmp_path, BIG)
    assert error.value.code == "no_georeg_records"


def test_a_file_over_the_limit_is_too_big(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path)
    with pytest.raises(NotRecognized) as error:
        find_extract(question(sources), sources, tmp_path, 100)
    assert error.value.code == "too_big"


def test_a_second_read_of_the_same_files_is_the_cached_extract(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path)
    first = find_extract(question(sources), sources, tmp_path, BIG)
    assert find_extract(question(sources), sources, tmp_path, BIG) is first


def malformed(tmp_path: Path, rows: object, name: str = "Bad_Records.json", raw: bytes | None = None):
    source = write(tmp_path, "B1", name, js(rows) if raw is None else raw)
    return {"B1": source}


def test_a_text_that_is_not_json_or_not_an_array_of_buildings_is_not_recognized(tmp_path: Path) -> None:
    for sources in (malformed(tmp_path, None, raw=b"{not json"), malformed(tmp_path, {"rnb_id": "x"}),
                    malformed(tmp_path, []), malformed(tmp_path, [1, 2, 3]),
                    malformed(tmp_path, [{"rnb_id": 5}, {"rnb_id": 6}]), malformed(tmp_path, [{"a": 1}], "notes.csv")):
        with pytest.raises(NotRecognized):
            find_extract(question(sources), sources, tmp_path, BIG)


def test_a_file_whose_bytes_do_not_match_the_recorded_sha256_is_left_out(tmp_path: Path) -> None:
    sources = malformed(tmp_path, [{"rnb_id": "X1"}])
    (tmp_path / "sources" / "B1__Bad_Records.json").write_bytes(js([{"rnb_id": "X2"}]))
    with pytest.raises(NotRecognized):
        find_extract(question(sources), sources, tmp_path, BIG)


def test_odd_values_in_a_building_row_are_read_as_missing_not_as_errors(tmp_path: Path) -> None:
    rows = [{"rnb_id": "X1", "point": {"type": "Point", "coordinates": ["a", 1]}, "shape": "x", "addresses": "no",
             "ext_ids": [1, {"id": "E"}], "plots": {"id": "P"}, "status": 3, "is_active": "yes"},
            {"rnb_id": "X1"}, {"rnb_id": "X2", "point": {"type": "Point", "coordinates": [500.0, 1.0]}}]
    sources = malformed(tmp_path, rows)
    extract = find_extract(question(sources), sources, tmp_path, BIG)
    first = extract.buildings[0]
    assert [item.rnb_id for item in extract.buildings] == ["X1", "X2"]
    assert first.point is None and first.shape == {} and first.addresses == ()
    assert [item.id for item in first.ext_ids] == ["E"] and first.status == "3" and first.is_active is None
    assert extract.file(RECORDS).count == 3 and extract.file(RECORDS).ids == ("X1", "X1", "X2")
    assert not extract.geographic  # a longitude of 500 is no longitude


def test_a_geojson_with_features_that_have_no_id_or_geometry_is_read_without_them(tmp_path: Path) -> None:
    sources = extract_sources(tmp_path, features=False, collection=False, guide=False, details=False)
    sources["B2"] = write(tmp_path, "B2", "Bad.geojson", js({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": None}, 5, {"type": "Feature", "id": IDS[0], "geometry": "x"}]}))
    extract = find_extract(question(sources), sources, tmp_path, BIG)
    assert extract.file(FEATURES).count == 3 and extract.file(FEATURES).ids == (IDS[0],)
    assert extract.by_id[IDS[0]].feature_geometry is None


@pytest.mark.parametrize("bad_props", [["a", "b"], "plain text", 42])
def test_geojson_properties_as_list_text_or_number_is_not_recognized(tmp_path: Path, bad_props: object) -> None:
    sources = extract_sources(tmp_path, features=False, collection=False, guide=False, details=False)
    sources["B2"] = write(tmp_path, "B2", "BadProps.geojson", js({"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": IDS[0], "geometry": None, "properties": bad_props}]}))
    with pytest.raises(NotRecognized) as error:
        find_extract(question(sources), sources, tmp_path, BIG)
    assert error.value.code == "georeg_unreadable"


@pytest.mark.parametrize("raw", [
    b"",
    b'[{"rnb_id": "X1"',
    b"\xff\xfe[{\"rnb_id\": \"X1\"}]",
    b"[" * 2500 + b"]" * 2500,
    b'{"a":' * 2500 + b"1" + b"}" * 2500,
])
def test_empty_truncated_bad_utf8_and_deeply_nested_json_yield_not_recognized(tmp_path: Path, raw: bytes) -> None:
    sources = malformed(tmp_path, None, name="Corrupt.json", raw=raw)
    with pytest.raises(NotRecognized):
        find_extract(question(sources), sources, tmp_path, BIG)
