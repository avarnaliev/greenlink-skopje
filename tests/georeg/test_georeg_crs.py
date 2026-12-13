"""The CRS rule: geometric facts only for a projected CRS in metres of the verified table that the Context names, and
only when every geometry of the extract is lon/lat of one geographic CRS."""

from pathlib import Path

import pytest

from genai_skopje.georeg.load import crs_key, find_extract, fits_lonlat, layer_is_lonlat
from genai_skopje.georeg.provider import GeoregProvider
from georeg.georegfixtures import js, question, settings, sources_of, write
from georeg.test_georeg_measures import G1, G2, rows

PART = f"Footprint of {G2}, plus marker distance between {G1} and {G2}?"
OK = "Work in EPSG:2154."


def recognized(tmp_path: Path, context: str, features: dict | None = None, data: list[dict] | None = None):
    sources = sources_of(tmp_path, data or rows())
    if features is not None:
        feats = [{"type": "Feature", "id": item["rnb_id"], "geometry": item["shape"], "properties": {}}
                 for item in (data or rows())]
        sources["S3"] = write(tmp_path, "S3", "Geo_Buildings.geojson",
                              js({"type": "FeatureCollection", "features": feats, **features}))
    return GeoregProvider().recognize(question(sources, PART, context), sources, tmp_path, [], settings(family_georeg=True))


def both(rec) -> tuple[list, list]:
    return rec.facts_for("footprint", PART, None, 8), rec.facts_for("distances", PART, None, 8)


def test_a_verified_projected_code_in_metres_gives_facts(tmp_path: Path) -> None:
    footprint, distances = both(recognized(tmp_path, OK))
    assert footprint and distances


@pytest.mark.parametrize("context", [
    "", "Use plain coordinates.", "Work in EPSG:99999.", "Work in EPSG:4326.", "Work in EPSG:3857.",
    "Work in EPSG:3035.",
])
def test_no_code_an_unverified_code_a_geographic_code_or_one_without_a_conic_gives_no_fact(
        tmp_path: Path, context: str) -> None:
    for kind_facts in both(recognized(tmp_path, context)):
        assert kind_facts == []


def test_a_geojson_without_a_crs_member_is_lon_lat(tmp_path: Path) -> None:
    footprint, _ = both(recognized(tmp_path, OK, features={}))
    assert footprint


def test_a_geojson_crs_member_naming_the_same_geographic_crs_is_accepted(tmp_path: Path) -> None:
    member = {"crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}}}
    footprint, _ = both(recognized(tmp_path, OK, features=member))
    assert footprint


@pytest.mark.parametrize("name", [
    "urn:ogc:def:crs:EPSG::2154", "EPSG:2154", "EPSG:99999", "something else", "urn:ogc:def:crs:EPSG::4258",
])
def test_a_geojson_crs_member_that_is_projected_unknown_or_another_geographic_crs_gives_no_fact(
        tmp_path: Path, name: str) -> None:
    member = {"crs": {"type": "name", "properties": {"name": name}}}
    assert both(recognized(tmp_path, OK, features=member)) == ([], [])


def test_a_coordinate_outside_lon_lat_gives_no_fact(tmp_path: Path) -> None:
    data = rows()
    data[1]["point"]["coordinates"] = [2.5, 91.0]
    assert both(recognized(tmp_path, OK, data=data)) == ([], [])
    data = rows()
    data[0]["shape"]["coordinates"][0][0] = [181.0, 47.3]
    assert both(recognized(tmp_path, OK, data=data)) == ([], [])


def test_the_crs_helpers() -> None:
    assert crs_key({"properties": {"name": "urn:ogc:def:crs:EPSG:6.6:4326"}}) == "EPSG:4326"
    assert crs_key({"properties": {"name": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}}) == "OGC:CRS84"
    assert crs_key({"properties": {"name": 3}}) is None and crs_key("x") is None
    assert layer_is_lonlat({"type": "FeatureCollection"}) and not layer_is_lonlat({"crs": None})
    assert fits_lonlat([[0, 0], [180, -90]]) and not fits_lonlat([[0, 0], [180.5, 0]])
    assert fits_lonlat(None) and fits_lonlat({"coordinates": [1, 2]})


def test_the_extract_remembers_whether_it_is_geographic(tmp_path: Path) -> None:
    sources = sources_of(tmp_path, rows())
    assert find_extract(question(sources), sources, tmp_path, 10_000_000).geographic
