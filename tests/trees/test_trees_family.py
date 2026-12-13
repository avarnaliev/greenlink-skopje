"""The tree-register family (K02, 1.12.2026): one synthetic test per kind of question, on an invented register of two
point layers (GeoJSON and GeoPackage), an XSD with English documentation, and a metadata XML. Every id, name, value
and number here is invented; none comes from the challenge data."""

import json
import math
import re
import sqlite3
import struct
from pathlib import Path

import pytest

from genai_skopje.answering.config import families_on, load_run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.geo import wgs84_to_utm
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.locators import Key, Line, Pointer, format_locator
from genai_skopje.trees.facts import KEY, LINE, SUBS, to_lonlat
from genai_skopje.trees.kinds import FUNCTIONS
from genai_skopje.trees.load import load_lexicon
from genai_skopje.trees.menu import KINDS
from genai_skopje.trees.load import _read_gml
from genai_skopje.trees.provider import TreesProvider, _CACHE

CRS = "urn:ogc:def:crs:EPSG::25832"
FIELDS = [("id", "Technical key", "xsd:string", True), ("gen", "Genus", "xsd:string", False),
          ("gen_de", "Genus (German)", "xsd:string", False), ("spec", "Species (botanical)", "xsd:string", False),
          ("year", "Planting year", "xsd:string", False), ("age", "Age", "xsd:double", False),
          ("crown", "Crown diameter in m", "xsd:double", False), ("trunk", "Trunk circumference in cm", "xsd:int", False),
          ("height", "Tree height in m", "xsd:double", False), ("owner", "Owner", "xsd:string", False),
          ("street", "Street", "xsd:string", False), ("treeno", "Tree no.", "xsd:string", False)]
# id, genus, local genus, species, year, age, crown, trunk, height, street, tree number, x, y
PARK = [("P-01", "Alpha", "Alfa", "Alpha major", "2001", 27, 10, 157, 12, None, "3", 500000, 5700000),
        ("P-02", "Alpha", "Alfa", "Alpha major 'Gold'", "2001", 27, 10, 90, 9, None, "4", 500006, 5700000),
        ("P-03", "Beta", None, "Beta spec.", None, 4, 0, 30, 0, None, "5", 500030, 5700000),
        ("P-04", "Beta", "Bet", "Beta minor", "2022", 6, 4, 20, 3, None, "6", 500100, 5700100),
        ("P-05", "Alpha", "Alfa", "Alpha x hybrida", "2010", 17, 6, 60, 7, None, "3", 500000, 5700015)]
STREET = [("S-01", "Alpha", "Alfa", "Alpha major", "2020", 8, 2, 25, 4, "Main Road", "1", 500006, 5699996),
          ("S-02", "Beta", "Bet", "Beta minor", "1990", 38, 3, 110, 14, "Main Road", "2", 500200, 5700200),
          ("S-03", "Alpha", "Alfa", "Alpha major", "2024", 4, 5, 15, 3, "Side Lane", "3", 500300, 5700300.5),
          ("S-04", "Gamma", "Gam", "Gamma alba", None, None, 0, 40, 5, "Main Road", "4", 500250, 5700250)]


def _props(row: tuple) -> dict:
    names = [name for name, *_ in FIELDS]
    values = [row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], "City", row[9], row[10]]
    return dict(zip(names, values))


def _geojson(path: Path, layer: str, rows: list[tuple], stamp: str) -> None:
    features = [{"type": "Feature", "id": f"{layer}.{row[0]}", "geometry": {"type": "Point", "coordinates": [row[11],
                row[12]]}, "properties": {k: v for k, v in _props(row).items() if layer != "parktrees" or k != "street"}}
                for row in rows]
    path.write_text(json.dumps({"type": "FeatureCollection", "numberMatched": len(rows), "timeStamp": stamp,
                                "crs": {"type": "name", "properties": {"name": CRS}}, "features": features}),
                    encoding="utf-8")


def _gpkg(path: Path, layer: str, rows: list[tuple]) -> None:
    db = sqlite3.connect(path)
    db.execute("create table gpkg_spatial_ref_sys (srs_id integer, organization text, organization_coordsys_id integer)")
    db.execute("insert into gpkg_spatial_ref_sys values (25832, 'EPSG', 25832)")
    db.execute("create table gpkg_contents (table_name text, data_type text, srs_id integer)")
    db.execute("insert into gpkg_contents values (?, 'features', 25832)", (layer,))
    db.execute("create table gpkg_geometry_columns (table_name text, column_name text)")
    db.execute("insert into gpkg_geometry_columns values (?, 'geom')", (layer,))
    names = [name for name, *_ in FIELDS]
    db.execute(f'create table "{layer}" (fid integer primary key, geom blob, {", ".join(names)})')
    for row in rows:
        blob = b"GP\x00\x01" + struct.pack("<i", 25832) + struct.pack("<BIdd", 1, 1, row[11], row[12])
        db.execute(f'insert into "{layer}" (geom, {", ".join(names)}) values (?, {", ".join("?" * len(names))})',
                   (blob, *_props(row).values()))
    db.commit()
    db.close()


def _xsd(path: Path) -> None:
    elements = "".join(f'<xsd:element name="{name}" minOccurs="{1 if req else 0}" nillable="{str(not req).lower()}" '
                       f'type="{kind}"><xsd:annotation><xsd:documentation>{doc}</xsd:documentation></xsd:annotation>'
                       f'</xsd:element>\n' for name, doc, kind, req in FIELDS)
    path.write_text('<?xml version="1.0"?>\n<xsd:schema xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
                    'xmlns:gml="http://www.opengis.net/gml/3.2">\n<xsd:complexType name="T"><xsd:sequence>\n'
                    f'{elements}<xsd:element name="geom" type="gml:PointPropertyType"/>\n'
                    '</xsd:sequence></xsd:complexType>\n</xsd:schema>\n', encoding="utf-8")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("trees")
    (root / "sources").mkdir()
    files = {"SRC_a": "parktrees.geojson", "SRC_b": "roadtrees.geojson", "SRC_c": "parktrees.gpkg",
             "SRC_d": "roadtrees.gpkg", "SRC_e": "trees.schema.xsd", "SRC_f": "catalogue.xml"}
    paths = {sid: root / "sources" / f"{sid}__{name}" for sid, name in files.items()}
    _geojson(paths["SRC_a"], "parktrees", PARK, "2030-05-06T07:08:09.100Z")
    _geojson(paths["SRC_b"], "roadtrees", STREET, "2030-05-06T07:08:10.200Z")
    _gpkg(paths["SRC_c"], "parktrees", PARK)
    _gpkg(paths["SRC_d"], "roadtrees", STREET)
    _xsd(paths["SRC_e"])
    paths["SRC_f"].write_text('<md>\n<a>{"id":"x","name":"Open Licence Nine","url":"https://example.org/lic9"}</a>\n'
                              '<Abstract>The data hold road trees and some park trees.</Abstract>\n</md>\n',
                              encoding="utf-8")
    manifest = {sid: Source(sid, f"sources/{sid}__{name}", "Test", name, "p", "l", paths[sid].stat().st_size,
                            "0" * 64) for sid, name in files.items()}
    _CACHE.clear()
    return root, manifest


def recognized(world, text: str):
    root, manifest = world
    question = Question("q", "c", "urban_greenery", text, "Show computed values with 2 decimal places.", tuple(manifest))
    settings = load_run_settings(None)
    return TreesProvider().recognize(question, manifest, root, [], settings, None)


def sheet(world, text: str, calculation: str | None = None) -> list[str]:
    """The sentences of a part: of the kinds the program is sure of, or of one calculation inside a kind."""
    found = recognized(world, text)
    if calculation:
        return [fact.sentence for fact in SUBS[calculation](found.ctx, text)]
    return [fact.sentence for k in found.sure_kinds(text) for fact in found.facts_for(k, text, lambda *a: None, 8)]


def test_the_flag_is_off_by_default_and_the_provider_is_registered() -> None:
    settings = load_run_settings(None)
    assert settings.answering.family_trees is False and not families_on(settings.answering)
    assert any(isinstance(item, TreesProvider) for item in providers())
    assert TreesProvider().enabled(settings.answering) is False


def test_files_without_a_point_layer_are_not_recognized(world, tmp_path) -> None:
    root, manifest = world
    question = Question("q", "c", "d", "How many?", "", ("SRC_e", "SRC_f"))
    with pytest.raises(NotRecognized):
        TreesProvider().recognize(question, manifest, root, [], load_run_settings(None), None)


def test_roles_come_from_the_documentation(world) -> None:
    reg = recognized(world, "Which genus?").register
    assert reg.roles["key"] == "id" and reg.roles["genus_latin"] == "gen" and reg.roles["genus_local"] == "gen_de"
    assert reg.roles["crown_diameter"] == "crown" and reg.roles["trunk_circumference"] == "trunk"
    assert reg.roles["street_name"] == "street" and reg.roles["tree_number"] == "treeno"
    assert {layer.kind for layer in reg.layers} == {"park", "street"}


def test_most_common_genus_with_count_and_share(world) -> None:
    lines = sheet(world, "Latin genus ranking as the most numerous across park plus street rows, and the fraction of all rows it forms?")
    assert "Alpha, 5 of 9 records (55.56%)" in lines[0]


def test_genus_share_per_layer_pooled_and_average(world) -> None:
    lines = sheet(world, "For Alpha, list its percentage in each layer, then judge if layers agree.")
    assert any("3 of its 5 records (60.00%)" in line for line in lines)
    assert any("5 of 9 records (55.56%)" in line for line in lines)
    assert any("55.00%" in line and "unweighted mean over layers" in line for line in lines)
    pooled = sheet(world, "Report the overall rate of Alpha over all rows, and why a mean of layer rates would mislead.")
    assert "pooled Alpha share is 5 of 9 records (55.56%)" in pooled[0]


def test_streets_by_count_and_share_rule(world) -> None:
    # The road layer has no kind word in its name; its street field makes it the street layer.
    lines = sheet(world, "Among streets holding no fewer than 3 trees, where Alpha makes up below 60%, which one has the "
                         "biggest Alpha fraction?")
    assert lines[0].startswith("Eligible street, highest Alpha share: Main Road, 1 of 3")


def test_street_with_most_records(world) -> None:
    lines = sheet(world, "Rank streets by tree count and name the leading one.")
    assert "Main Road, 3 of the 4 street-named records" in lines[0]


def test_distinct_labels_and_species(world) -> None:
    lines = sheet(world, "Number of different values that spec and gen hold across both layers; are the spec entries all true species names?")
    assert any("spec" in line and ": 6." in line for line in lines)
    assert any("gen (" in line and ": 3." in line for line in lines)
    assert any("1 contain a quote character" in line and "reduce to 4 distinct" in line for line in lines)


def test_nulls_and_missing_years_with_an_age(world) -> None:
    lines = sheet(world, "Tally the empty planting year cells and the empty age cells over park and street rows together.")
    assert any("null year" in line and ": 2 of 9" in line for line in lines)
    assert any("null age" in line and ": 1 of 9" in line for line in lines)
    still = sheet(world, "Rows where the planting year is blank yet an age is present: how big is that group?")
    assert "null year while age holds a value: 1 (P-03)" in still[0]
    local = sheet(world, "Compare how often the German genus is unset with how often the Latin genus is unset.")
    assert any("gen_de" in line and ": 1 of 9" in line for line in local)


def test_zero_measurements(world) -> None:
    lines = sheet(world, "Find records where both the crown diameter and the height read zero; is a removal implied?")
    assert "park tree P-03" in lines[0] and any("removal" in line for line in lines)


def test_age_against_a_reference_year(world) -> None:
    lines = sheet(world, "Does the stored age agree with 2028 minus the planting year? Count the mismatches.")
    assert "Records with both year and age: 7; age differs from 2028 minus year in 1" in lines[0]


def test_share_of_a_range_of_planting_years(world) -> None:
    lines = sheet(world, "Considering rows carrying a recorded planting year, what fraction was planted from 2005 through 2022?")
    assert "7 records hold a year value; 3 of them fall in 2005 through 2022 inclusive; share 3 / 7 = 42.86%" in lines[0]


def test_owner_labels(world) -> None:
    assert 'owner ("Owner") holds "City" in 9 of 9 records' in sheet(
        world, "Which owner entry is stored, and on what count of rows does it appear?")[0]


def test_times_with_offsets(world) -> None:
    lines = sheet(world, "Seconds apart for 14:30:00.250+01:00 and 13:30:00.700Z? Use three decimals.")
    assert "0.450 seconds apart" in lines[0]


def test_fid_join_and_the_key(world) -> None:
    lines = sheet(world, "Suppose park and road layers of the GeoPackage were joined only on fid; what count of fid values do they share?")
    assert any("fid values held by both GeoPackage files: 4" in line for line in lines)
    assert any("0 map to an identical id" in line for line in lines)


def test_exact_value_and_documented_key(world) -> None:
    lines = sheet(world, 'Count the park rows whose treeno is exactly "5"?', "value_count")
    assert lines[0].endswith('treeno exactly "5": 1.')
    key = sheet(world, "Would treeno work as a record identifier?", "key_doc")
    assert key[0].startswith('Record key field: id, documented as "Technical key"')


def test_distinct_trees_over_formats(world) -> None:
    lines = sheet(world, "How many individual trees do the GeoJSON and GeoPackage copies hold altogether?")
    assert "over all formats: 9" in lines[0] and "hold the same id sets" in lines[1]


def test_licence_from_metadata(world) -> None:
    line = sheet(world, "Name the licence of the data and the place its terms are published.")[0]
    assert "Open Licence Nine" in line and "https://example.org/lic9" in line


def test_coverage_and_geometry(world) -> None:
    lines = sheet(world, "Is the extract representative for the city or only a sample window?")
    assert "holds 9 tree records" in lines[0] and any("road trees and some park trees" in line for line in lines)
    geometry = sheet(world, "Which geometry type do the records use: points or polygons around each crown?")
    assert "9 of 9 records have a point location" in geometry[0]


def test_field_meaning_and_unit(world) -> None:
    lines = sheet(world, "For P-02, explain trunk and give the metre equivalent.", "field_meaning")
    assert "Trunk circumference in cm" in lines[0] and "90 cm = 0.90 m" in lines[0]


def test_two_crown_circles(world) -> None:
    lens = 2 * 25 * math.acos(0.6) - 0.5 * math.sqrt(4 * 6 * 6 * 16)
    both = sheet(world, "Work out the area shared by the crown circles of P-01 and P-02.")
    assert f"{lens:.2f} m²" in both[0]
    union = sheet(world, "What total area do the crown circles of P-01 and P-02 occupy altogether?")
    assert f"{2 * math.pi * 25 - lens:.2f} m²" in union[0]
    gap = sheet(world, "How much space lies between the nearest edges of the crown circles of P-04 and S-02?")
    assert f"the closest points of the two circles are {math.hypot(100, 100) - 3.5:.2f} m apart" in gap[0]


def test_disc_and_trunk(world) -> None:
    assert "area pi x 5² = 78.54 m²" in sheet(world, "Give the area of the circle that the crown of P-02 covers.")[0]
    assert "90 / pi = 28.65 cm" in sheet(world, "What diameter would a circular trunk have for P-02, given its girth?")[0]


def test_points_within_a_radius_boundary_included(world) -> None:
    lines = sheet(world, "Count the points lying within 12 m of P-01, edge included.")
    assert lines[0].endswith(": 3 (park 2, street 1).")


def test_closest_pair_with_positive_crowns(world) -> None:
    lines = sheet(world, "Nearest pair between park layer and street layer, counting only trees whose crown diameter is positive.")
    assert "park tree P-02 and street tree S-01, 4.00 m apart" in lines[0]


def test_longitude_latitude_and_crs(world) -> None:
    lines = sheet(world, "Convert P-01 to WGS84 longitude and latitude (six decimals) and report the CRS of the GeoJSON.")
    assert any("longitude 9.000000" in line for line in lines)
    assert any("ETRS89 / UTM zone 32N" in line for line in lines)
    lon, lat = to_lonlat(512345.0, 5712345.0, 32)
    x, y = wgs84_to_utm(lon, lat, 32)
    assert abs(x - 512345.0) < 1e-3 and abs(y - 5712345.0) < 1e-3


def test_box_inside_outside_and_edge(world) -> None:
    lines = sheet(world, "Which record falls beyond the rectangle 499990 <= easting <= 500250 and "
                         "5699990 <= northing <= 5700260, and on which side?")
    assert "S-03" in lines[0] and "northern edge (northing 5700260) by 40.50 m" in lines[0]
    assert any("8 of 9 records" in line for line in lines)


def test_a_named_record(world) -> None:
    lines = sheet(world, "What do the German and Latin genus fields of P-03 hold?", "tree_record")
    assert "gen_de (local-language genus label) is null" in lines[0] and "gen (Latin genus) is Beta" in lines[0]


def test_crs_name_and_utm_zone_come_from_the_verified_table():
    from genai_skopje.trees.facts import crs_name, utm_zone

    assert "UTM zone 35N" in crs_name(25835) and "projected, metres" in crs_name(25835)
    assert "UTM zone 17N" in crs_name(32617)
    assert crs_name(None) == "unknown" and crs_name(999999) == "EPSG:999999"
    assert utm_zone(25835) == 35 and utm_zone(32617) == 17 and utm_zone(32660) == 60
    assert all(utm_zone(c) == c - 25800 for c in range(25828, 25839))
    assert utm_zone(4326) is None and utm_zone(999999) is None and utm_zone(None) is None


PLANAR_KINDS = {"radius_count": "Count the points lying within 12 m of P-01, edge included.",
                "circles": "Work out the area shared by the crown circles of P-01 and P-02.",
                "nearest_pair": "Nearest pair between park layer and street layer, counting only trees whose crown diameter is positive.",
                "box": "List the records outside the rectangle 499990 <= easting <= 500250 and 5699990 <= northing <= 5700260.",
                "coverage": "Is the extract representative for the city or only a sample window?"}


def _facts(world, kind: str) -> list[str]:
    return [fact.sentence for fact in SUBS[kind](recognized(world, PLANAR_KINDS[kind]).ctx, PLANAR_KINDS[kind])]


def _set_crs(world, monkeypatch, *codes: str) -> None:
    """Gives every file of layer i the CRS codes[i % len(codes)] (only for this test)."""
    for i, layer in enumerate(recognized(world, "x").register.layers):
        for info in layer.files:
            monkeypatch.setattr(info, "crs", codes[i % len(codes)])


@pytest.mark.parametrize("kind", sorted(PLANAR_KINDS))
def test_planar_facts_exist_for_one_projected_metre_crs(world, kind) -> None:
    assert _facts(world, kind)


@pytest.mark.parametrize("kind", sorted(PLANAR_KINDS))
@pytest.mark.parametrize("codes", [("EPSG:4326",), ("EPSG:25832", "EPSG:25835"), ("EPSG:3857",), ("EPSG:99999",),
                                   ("EPSG:25832", "EPSG:4326"), ("EPSG:25832", "EPSG:99999")],
                         ids=["geographic", "two-projected", "web-mercator", "not-in-table", "mixed-geographic",
                              "mixed-unknown"])
def test_no_planar_fact_without_one_verified_metre_crs(world, monkeypatch, kind, codes) -> None:
    _set_crs(world, monkeypatch, *codes)
    assert _facts(world, kind) == []


def test_other_codes_of_one_projected_metre_system_still_need_the_same_system(world, monkeypatch) -> None:
    _set_crs(world, monkeypatch, "EPSG:3907", "EPSG:3907")
    assert _facts(world, "radius_count")


@pytest.mark.parametrize("kind", sorted(PLANAR_KINDS))
def test_a_primary_file_without_a_crs_gives_no_planar_fact_even_when_another_file_names_one(world, monkeypatch,
                                                                                            kind) -> None:
    for layer in recognized(world, "x").register.layers:
        monkeypatch.setattr(layer.primary, "crs", None)  # a GeoJSON without crs is CRS84 (RFC 7946); the GeoPackage has one
    assert _facts(world, kind) == []


def test_the_crs_of_the_primary_file_decides_not_that_of_another_file(world, monkeypatch) -> None:
    for layer in recognized(world, "x").register.layers:
        for info in layer.files:
            if info is not layer.primary:
                monkeypatch.setattr(info, "crs", "EPSG:4326")
    assert _facts(world, "radius_count")


def test_the_crs_fact_stays_for_a_geographic_crs(world, monkeypatch) -> None:
    _set_crs(world, monkeypatch, "EPSG:4326")
    text = "State the reference system of the GeoJSON file."
    assert SUBS["crs"](recognized(world, text).ctx, text)


def test_a_point_exactly_on_the_radius_is_inside(world, monkeypatch) -> None:
    reg = recognized(world, "x").register
    by_key = {r.values["id"]: r for layer in reg.layers for r in layer.records}
    monkeypatch.setattr(by_key["P-02"], "x", 500005.0)    # 5-12-13 from P-01 (500000, 5700000)
    monkeypatch.setattr(by_key["P-02"], "y", 5700012.0)
    monkeypatch.setattr(by_key["S-01"], "x", 500000.0)    # just over 5 m away
    monkeypatch.setattr(by_key["S-01"], "y", 5700013.001)
    lines = sheet(world, "Count points within 13 m of P-01, boundary included.")
    assert lines[0].endswith(": 2 (park 2, street 0).")
    assert lines[1] == "The nearest point outside the circle is 13.00 m away."


READERS = load_run_settings(None).readers
GML = """<?xml version="1.0"?>
<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" xmlns:gml="http://www.opengis.net/gml/3.2"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:t="urn:t" numberMatched="2" numberReturned="2"
 timeStamp="2030-01-02T03:04:05Z">
<wfs:member><t:Alleys gml:id="Alleys.1"><t:id>A-1</t:id><t:crown>4.5</t:crown><t:geom>
<gml:Point srsName="urn:ogc:def:crs:EPSG::25832" gml:id="g1"><gml:pos>500010 5700020</gml:pos></gml:Point></t:geom>
</t:Alleys></wfs:member>
<wfs:member><t:Alleys gml:id="Alleys.2"><t:id>A-2</t:id><t:crown xsi:nil="true"/><t:geom>
<gml:Point srsName="urn:ogc:def:crs:EPSG::25832" gml:id="g2"><gml:pos>500030 5700040</gml:pos></gml:Point></t:geom>
</t:Alleys></wfs:member>
</wfs:FeatureCollection>
"""


def _gml_source(tmp_path, text: str):
    path = tmp_path / "alleys.gml"
    path.write_text(text, encoding="utf-8")
    return path, Source("SRC_g", "sources/SRC_g__alleys.gml", "Test", "alleys.gml", "p", "l", path.stat().st_size,
                        "0" * 64)


def test_gml_reader_reads_points_crs_and_nil_fields(tmp_path) -> None:
    path, source = _gml_source(tmp_path, GML)
    [(info, records)] = _read_gml(path, source, READERS)
    assert info.type_name == "alleys" and info.crs == "urn:ogc:def:crs:EPSG::25832"
    assert info.timestamp == "2030-01-02T03:04:05Z" and info.number_matched == "2"
    assert [(r.x, r.y) for r in records] == [(500010.0, 5700020.0), (500030.0, 5700040.0)]
    assert records[0].values["id"] == "A-1" and records[0].values["crown"] == "4.5"
    assert records[1].values == {"id": "A-2", "crown_nil": "true"}  # xsi:nil: no value, the reader marks it


def test_gml_reader_ignores_other_documents_and_missing_files(tmp_path) -> None:
    path, source = _gml_source(tmp_path, "<root>no collection here</root>")
    assert _read_gml(path, source, READERS) == []
    assert _read_gml(tmp_path / "missing.gml", source, READERS) == []


def test_locate_gives_a_key_a_line_a_whole_file_or_none(world) -> None:
    found = recognized(world, "x")
    park = found.register.layers[0]
    source = found.register.sources[park.primary.source_id]
    assert found.locate(RowRef(park.primary.source_id, 2, KEY)) == (
        source, format_locator(Key("id", str(park.records[1].values["id"]))))
    assert found.locate(RowRef(park.primary.source_id, 7, LINE)) == (source, format_locator(Line(7)))
    assert found.locate(RowRef(park.primary.source_id, None, "top")) == (source, format_locator(Pointer(())))
    assert found.locate(RowRef(park.primary.source_id, 99, KEY)) is None
    assert found.locate(RowRef(park.primary.source_id, 0, KEY)) is None
    assert found.locate(RowRef("SRC_unknown", 1, KEY)) is None


# The eight kinds: each is one calculation with parameters, found from the entities of the question and from general
# single words, never from the wording of one question. Two differently worded questions per kind, with different
# values, must give the same kind and the right fact first.
def _kind_sheet(world, text: str) -> tuple[list[str], list[str]]:
    found = recognized(world, text)
    kinds = found.sure_kinds(text)
    return kinds, [fact.sentence for fact in found.facts_for(kinds[0], text, lambda *a: None, 8)]


KIND_CASES = [
    ("counts", "Name the Latin genus that appears most often across park plus street rows, with its total.",
     "Alpha, 5 of 9 records (55.56%)"),
    ("counts", "Show which street is listed most often in the street layer.", "Main Road, 3 of the 4 street-named records"),
    ("share", "Alpha as a proportion of every layer, then as one overall figure?",
     "pooled Alpha share is 5 of 9 records (55.56%)"),
    ("share", "Out of the rows dated by a planting year, what fraction went in the ground in 2005-2022?",
     "share 3 / 7 = 42.86%"),
    ("quality", "Tally the entries lacking a planting year, shown blank.", "Records with a null year (\"Planting year\"): 2 of 9"),
    ("quality", "Identify the row in which crown diameter and height both show 0 (zero).", "park tree P-03"),
    ("circle", "What is the overlapping region of the crown circles around P-01 and P-02?", "m²"),
    ("circle", "Estimate the circle covered by the crown of S-02, area only.", "area pi x 1.5² = 7.07 m²"),
    ("distance", "Count the points lying within 8 m of P-01.", ": 3 (park 2, street 1)."),
    ("distance", "List the records located outside the rectangle 499990 <= easting <= 500250 and 5699990 <= northing <= 5700260.",
     "Outside the box: street tree S-03"),
    ("record", "Convert P-01 to WGS84 coordinates.", "park tree P-01: native easting 500000.00 m"),
    ("record", "Identify the Latin genus held by record P-04.", "gen (Latin genus) is Beta"),
    ("identity", "Counting the GeoJSON and GeoPackage versions together, how many individual trees exist?", "over all formats: 9"),
    ("identity", "Joining both GeoPackage layers by fid: how many fids coincide?",
     "fid values held by both GeoPackage files: 4"),
    ("source", "Under what licence may the data be reused?", "Open Licence Nine"),
    ("source", "Seconds between 21:00:10.000+05:00 and 16:00:12.500Z?", "2.500 seconds apart"),
]


@pytest.mark.parametrize("kind,text,first", KIND_CASES, ids=[f"{k}-{i % 2 + 1}" for i, (k, _, _) in enumerate(KIND_CASES)])
def test_two_wordings_of_a_kind_give_the_same_kind_and_the_right_fact_first(world, kind, text, first) -> None:
    kinds, lines = _kind_sheet(world, text)
    assert kinds[0] == kind and len(kinds) <= 2
    assert first in lines[0]


def test_the_menu_holds_eight_kinds_and_each_serves_more_than_one_calculation() -> None:
    lexicon = load_lexicon()
    assert [kind.id for kind in KINDS] == sorted(set(lexicon.kind_of.values()), key=[k.id for k in KINDS].index)
    assert set(FUNCTIONS) == {kind.id for kind in KINDS} and len(KINDS) == 8
    for kind in KINDS:
        assert sum(1 for owner in lexicon.kind_of.values() if owner == kind.id) >= 2
    assert set(lexicon.kind_of) == set(SUBS)


def test_the_quantity_and_mode_tables_hold_single_general_words_only() -> None:
    lexicon = load_lexicon()
    for table in (lexicon.quantities, lexicon.modes, lexicon.formats):
        for name, words in table.items():
            assert words or name in lexicon.quantity_roles, name  # a calculation may be decided by a field alone
            for word in words:
                assert re.fullmatch(r"[^\W_]+", word) and word == word.lower(), (name, word)


def test_the_positive_filter_comes_from_the_field_and_a_general_word(world, monkeypatch) -> None:
    by_key = {r.values["id"]: r for layer in recognized(world, "x").register.layers for r in layer.records}
    monkeypatch.setitem(by_key["P-02"].values, "crown", 0)
    plain = sheet(world, "Nearest pair between park layer and street layer, crown diameter listed.")
    assert "park tree P-02 and street tree S-01, 4.00 m apart" in plain[0]
    positive = sheet(world, "Nearest pair between park layer and street layer, counting only trees whose crown diameter is positive.")
    assert "above 0" in positive[0] and "P-02" not in positive[0]


def test_the_crs_facts_start_with_the_format_the_question_names(world) -> None:
    assert ".gpkg" in sheet(world, "State the reference system of the GeoPackage file.", "crs")[0]
    assert ".geojson" in sheet(world, "Which CRS does the GeoJSON use?", "crs")[0]


def test_the_order_of_the_circle_facts_follows_general_words(world) -> None:
    both = sheet(world, "Give the area common to the crown circles of P-01 and P-02.")
    union = sheet(world, "How much area do the crown circles of P-01 and P-02 occupy altogether?")
    gap = sheet(world, "How much room remains between the edges of the crown circles of P-04 and S-02?")
    assert both[0].startswith("Intersection area of the two crown circles") and union[0].startswith("Union area of the two crown circles")
    assert gap[0].startswith("No overlap")
