"""GML features as records: numbering, properties, geometries as GeoJSON and srsName (round 012, 23.11.2026).
Every document is written here."""

import json

import pytest

from genai_skopje.locators import Feature
from genai_skopje.readers import ReadError
from genai_skopje.readers.gml import iter_features, normalize_srs, swap_axes
from genai_skopje.readers.xml import GML
from readerfixtures import DEFAULTS, given, settings

HEAD = ('<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
        'xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:app="urn:parks"{attrs}>')
TAIL = "</wfs:FeatureCollection>"


def collection(body: str, attrs: str = "") -> str:
    return HEAD.format(attrs=attrs) + body + TAIL


def features(text: str, name: str = "parks.gml", limits=DEFAULTS) -> list:
    return list(iter_features(given(text, name), limits))


def member(inner: str, wrapper: str = "gml:featureMember") -> str:
    return f"<{wrapper}>{inner}</{wrapper}>"


def test_numbers_are_the_feature_locators_of_the_gml_reader() -> None:
    text = collection(
        "\n  " + member('<app:Tree gml:id="T1"><app:name>Oak</app:name></app:Tree>')
        + member('<app:Zone fid="Z2"><app:name>North</app:name></app:Zone>', "wfs:member")
        + member("<app:Empty/>")
        + member('<app:Path gml:id="P4"><app:name>A</app:name></app:Path>'
                 '<app:Path gml:id="P5"><app:name>B</app:name></app:Path>', "gml:featureMembers"))

    got = features(text)
    read = [piece.locator for piece in GML.read(given(text, "parks.gml"), DEFAULTS)
            if isinstance(piece.locator, Feature)]

    assert [(f.number, f.type_name, f.id) for f in got] == [
        (1, "Tree", "T1"), (2, "Zone", "Z2"), (3, "Empty", None), (4, "Path", "P4"), (5, "Path", "P5")]
    assert read == [Feature(1), Feature(2), Feature(4), Feature(5)]


def test_a_nested_property_is_json_text() -> None:
    text = collection(member(
        "<app:Tree><app:owner><app:name>City</app:name><app:unit><app:code>7</app:code></app:unit>"
        "<app:phone>1</app:phone><app:phone>2</app:phone><app:phone>3</app:phone><app:blank/></app:owner>"
        "<app:empty><app:none/></app:empty><app:nothing/></app:Tree>"))

    (tree,) = features(text)

    assert list(tree.properties) == ["owner"]
    assert json.loads(tree.properties["owner"]) == {"name": "City", "unit": {"code": "7"}, "phone": ["1", "2", "3"]}
    assert tree.properties["owner"] == json.dumps(json.loads(tree.properties["owner"]), ensure_ascii=False,
                                                  sort_keys=True)


def test_a_repeated_simple_property_is_a_json_list() -> None:
    text = collection(member("<app:Tree><app:tag>old</app:tag><app:tag>Дрво</app:tag></app:Tree>"))

    (tree,) = features(text)

    assert tree.properties == {"tag": '["old", "Дрво"]'}


def test_attributes_of_a_simple_property_are_columns_of_their_own() -> None:
    text = collection(member(
        '<app:Tree><app:height uom="m" xmlns:x="urn:x" '
        'xsi:schemaLocation="urn:x x.xsd" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '  12.5\n </app:height><app:note>  two   words </app:note></app:Tree>'))

    (tree,) = features(text)

    assert tree.properties == {"height": "12.5", "height_uom": "m", "note": "two words"}


def test_the_geometry_property_and_bounded_by_are_not_columns() -> None:
    text = collection(member(
        '<app:Tree><gml:boundedBy><gml:Envelope srsName="EPSG:3857"><gml:lowerCorner>0 0</gml:lowerCorner>'
        '<gml:upperCorner>1 1</gml:upperCorner></gml:Envelope></gml:boundedBy><app:name>Oak</app:name>'
        '<app:where><gml:Point><gml:pos>1 2</gml:pos></gml:Point></app:where></app:Tree>'))

    (tree,) = features(text)

    assert tree.properties == {"name": "Oak"}
    assert tree.bounded_srs == "EPSG:3857"


def test_a_document_that_is_not_a_feature_collection_or_is_empty_has_no_features() -> None:
    assert features("<a><b>text</b></a>") == []
    assert features(collection("")) == []


# Geometries as GeoJSON (step 39).
def geometry(gml: str):
    (feature,) = features(collection(member(f"<app:Thing><app:geom>{gml}</app:geom></app:Thing>")))
    return feature.geometry


def coords(gml: str) -> object:
    return geometry(gml).geojson


def test_a_point_from_pos_and_its_srs() -> None:
    got = geometry('<gml:Point srsName="EPSG:3857" gml:id="p"><gml:name>p</gml:name><gml:pos>1.5 -2</gml:pos>'
                   '</gml:Point>')

    assert got.type_name == "Point" and got.srs == "EPSG:3857" and got.note is None
    assert got.geojson == {"type": "Point", "coordinates": [1.5, -2.0]}


def test_a_line_string_from_pos_list_keeps_x_and_y_of_three_dimensions() -> None:
    assert coords('<gml:LineString srsDimension="3"><gml:posList>0 0 9 3 4 9</gml:posList></gml:LineString>') == {
        "type": "LineString", "coordinates": [[0.0, 0.0], [3.0, 4.0]]}


def test_a_line_string_from_many_pos_with_their_own_dimension() -> None:
    assert coords('<gml:LineString><gml:pos srsDimension="3">0 0 9</gml:pos><gml:pos>3 4</gml:pos>'
                  '</gml:LineString>') == {"type": "LineString", "coordinates": [[0.0, 0.0], [3.0, 4.0]]}


def test_a_linear_ring_is_a_line_string_as_written() -> None:
    assert coords("<gml:LinearRing><gml:posList>0 0 4 0 4 3 0 0</gml:posList></gml:LinearRing>") == {
        "type": "LineString", "coordinates": [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 0.0]]}


def test_a_gml3_polygon_with_exterior_and_interior() -> None:
    got = coords("<gml:Polygon><gml:exterior><gml:LinearRing><gml:posList>0 0 10 0 10 10 0 0</gml:posList>"
                 "</gml:LinearRing></gml:exterior><gml:interior><gml:LinearRing>"
                 "<gml:posList>1 1 2 1 2 2 1 1</gml:posList></gml:LinearRing></gml:interior></gml:Polygon>")

    assert got == {"type": "Polygon", "coordinates": [
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 0.0]], [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 1.0]]]}


def test_a_gml2_polygon_with_outer_and_inner_boundaries_and_coordinates() -> None:
    got = coords('<gml:Polygon><gml:outerBoundaryIs><gml:LinearRing><gml:coordinates>0,0 10,0 10,10 0,0'
                 '</gml:coordinates></gml:LinearRing></gml:outerBoundaryIs><gml:innerBoundaryIs><gml:LinearRing>'
                 '<gml:coordinates decimal="," cs=";" ts="|">1,5;1|2;1,5|1,5;1|</gml:coordinates></gml:LinearRing>'
                 '</gml:innerBoundaryIs></gml:Polygon>')

    assert got == {"type": "Polygon", "coordinates": [
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 0.0]], [[1.5, 1.0], [2.0, 1.5], [1.5, 1.0]]]}


def test_coordinates_may_separate_x_and_y_by_a_space_and_tuples_by_a_comma() -> None:
    assert coords('<gml:LineString><gml:coordinates cs=" " ts=",">1 2, 3  4 ,</gml:coordinates></gml:LineString>') == {
        "type": "LineString", "coordinates": [[1.0, 2.0], [3.0, 4.0]]}


def test_coordinates_keep_x_and_y_of_each_tuple() -> None:
    assert coords("<gml:Point><gml:coordinates>1,2,3</gml:coordinates></gml:Point>") == {
        "type": "Point", "coordinates": [1.0, 2.0]}


def test_a_multi_point_from_point_member_and_point_members() -> None:
    got = coords("<gml:MultiPoint><gml:name>m</gml:name><gml:pointMember><gml:Point><gml:pos>1 2</gml:pos></gml:Point>"
                 "</gml:pointMember>"
                 "<gml:pointMembers><gml:Point><gml:pos>3 4</gml:pos></gml:Point><gml:Point><gml:pos>5 6</gml:pos>"
                 "</gml:Point></gml:pointMembers></gml:MultiPoint>")

    assert got == {"type": "MultiPoint", "coordinates": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}


def test_a_multi_line_string_and_a_multi_curve_of_line_strings() -> None:
    line = "<gml:LineString><gml:posList>0 0 1 1</gml:posList></gml:LineString>"
    expected = {"type": "MultiLineString", "coordinates": [[[0.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0]]]}

    assert coords(f"<gml:MultiLineString><gml:lineStringMember>{line}</gml:lineStringMember>"
                  f"<gml:lineStringMember>{line}</gml:lineStringMember></gml:MultiLineString>") == expected
    assert coords(f"<gml:MultiCurve><gml:curveMember>{line}</gml:curveMember>"
                  f"<gml:curveMembers>{line}</gml:curveMembers></gml:MultiCurve>") == expected


def test_a_multi_polygon_and_a_multi_surface_of_polygons() -> None:
    polygon = ("<gml:Polygon><gml:exterior><gml:LinearRing><gml:posList>0 0 1 0 1 1 0 0</gml:posList>"
               "</gml:LinearRing></gml:exterior></gml:Polygon>")
    ring = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]
    expected = {"type": "MultiPolygon", "coordinates": [[ring], [ring]]}

    assert coords(f"<gml:MultiPolygon><gml:polygonMember>{polygon}</gml:polygonMember>"
                  f"<gml:polygonMember>{polygon}</gml:polygonMember></gml:MultiPolygon>") == expected
    assert coords(f"<gml:MultiSurface><gml:surfaceMember>{polygon}</gml:surfaceMember>"
                  f"<gml:surfaceMembers>{polygon}</gml:surfaceMembers></gml:MultiSurface>") == expected


def test_an_envelope_is_the_polygon_of_its_box() -> None:
    got = geometry('<gml:Envelope srsName="EPSG:3857"><gml:lowerCorner>1 2</gml:lowerCorner>'
                   '<gml:upperCorner>4 6</gml:upperCorner></gml:Envelope>')

    assert got.type_name == "Envelope"
    assert got.geojson == {"type": "Polygon", "coordinates": [
        [[1.0, 2.0], [4.0, 2.0], [4.0, 6.0], [1.0, 6.0], [1.0, 2.0]]]}


def test_the_srs_may_be_set_inside_the_geometry() -> None:
    assert geometry('<gml:MultiPoint><gml:pointMember><gml:Point srsName="EPSG:4326"><gml:pos>1 2</gml:pos>'
                    '</gml:Point></gml:pointMember></gml:MultiPoint>').srs == "EPSG:4326"
    assert geometry("<gml:Point><gml:pos>1 2</gml:pos></gml:Point>").srs is None


def test_unsupported_geometries_keep_their_type_with_a_note_and_no_geojson() -> None:
    solid = geometry("<gml:Solid><gml:exterior><gml:Shell/></gml:exterior></gml:Solid>")
    curve = geometry("<gml:Curve><gml:segments><gml:Arc><gml:posList>0 0 1 1 2 0</gml:posList></gml:Arc>"
                     "</gml:segments></gml:Curve>")
    in_multi = geometry("<gml:MultiCurve><gml:curveMember><gml:Curve><gml:segments/></gml:Curve></gml:curveMember>"
                        "</gml:MultiCurve>")
    ring = geometry("<gml:Polygon><gml:exterior><gml:Ring><gml:curveMember/></gml:Ring></gml:exterior>"
                    "</gml:Polygon>")

    assert (solid.type_name, solid.geojson, solid.note) == ("Solid", None, "unsupported GML geometry Solid")
    assert (curve.type_name, curve.geojson, curve.note) == ("Curve", None, "unsupported GML geometry Curve")
    assert (in_multi.type_name, in_multi.note) == ("MultiCurve", "unsupported GML geometry Curve")
    assert (ring.type_name, ring.note) == ("Polygon", "unsupported GML geometry Ring")


def test_only_the_first_geometry_of_a_feature_is_read() -> None:
    (feature,) = features(collection(member(
        "<app:Thing><app:a><gml:Point><gml:pos>1 2</gml:pos></gml:Point></app:a>"
        "<app:b><gml:Point><gml:pos>3 4</gml:pos></gml:Point></app:b></app:Thing>")))

    assert feature.geometry.geojson == {"type": "Point", "coordinates": [1.0, 2.0]}
    assert json.loads(feature.properties["b"]) == {"Point": {"pos": "3 4"}}


# srsName and the order of the axes (step 40).
@pytest.mark.parametrize("raw, expected", [
    ("EPSG:2154", ("EPSG:2154", False)),
    ("epsg:4326", ("EPSG:4326", False)),
    ("http://www.opengis.net/gml/srs/epsg.xml#4326", ("EPSG:4326", False)),
    ("urn:ogc:def:crs:EPSG::4326", ("EPSG:4326", True)),
    ("URN:OGC:DEF:CRS:EPSG:6.6:4258", ("EPSG:4258", True)),
    ("urn:x-ogc:def:crs:EPSG:6.6:4326", ("EPSG:4326", True)),
    ("urn:ogc:def:crs:EPSG::3857", ("EPSG:3857", False)),
    ("http://www.opengis.net/def/crs/EPSG/0/4326", ("EPSG:4326", True)),
    ("https://www.opengis.net/def/crs/EPSG/0/6316", ("EPSG:6316", False)),
    (" urn:ogc:def:crs:OGC:1.3:CRS84 ", ("urn:ogc:def:crs:OGC:1.3:CRS84", False)),
    ("local grid", ("local grid", False)),
    ("  ", (None, False)),
    (None, (None, False)),
], ids=["epsg", "epsg-lower", "epsg-xml", "urn-4326", "urn-upper-4258", "urn-x-ogc", "urn-projected",
        "http-4326", "https-projected", "crs84", "unknown", "blank", "none"])
def test_srs_names_are_normalized_with_their_axis_order(raw, expected) -> None:
    assert normalize_srs(raw) == expected


def test_swapping_the_axes_swaps_every_position_and_keeps_the_input() -> None:
    polygon = {"type": "MultiPolygon", "coordinates": [[[[42.0, 21.0], [42.0, 22.0], [41.0, 21.0]]]]}

    assert swap_axes({"type": "Point", "coordinates": [42.0, 21.0]}) == {"type": "Point", "coordinates": [21.0, 42.0]}
    assert swap_axes(polygon) == {"type": "MultiPolygon", "coordinates": [[[[21.0, 42.0], [22.0, 42.0], [21.0, 41.0]]]]}
    assert polygon["coordinates"][0][0][0] == [42.0, 21.0]


# Broken coordinates and the limit of coordinates (step 42).
@pytest.mark.parametrize("gml", [
    "<gml:LineString><gml:posList>0 0 1</gml:posList></gml:LineString>",
    '<gml:LineString srsDimension="3"><gml:posList>0 0 0 1 1</gml:posList></gml:LineString>',
    "<gml:LineString><gml:posList> </gml:posList></gml:LineString>",
    "<gml:Point><gml:pos>1 x</gml:pos></gml:Point>",
    "<gml:Point><gml:pos>nan 1</gml:pos></gml:Point>",
    "<gml:Point><gml:pos>1e999 1</gml:pos></gml:Point>",
    "<gml:Point><gml:pos>1</gml:pos></gml:Point>",
    "<gml:Point/>",
    "<gml:Point><gml:coordinates>1,2,</gml:coordinates></gml:Point>",
    "<gml:LineString><gml:coordinates>1,2 3</gml:coordinates></gml:LineString>",
    '<gml:Point><gml:coordinates decimal="," cs=";">1.5;2</gml:coordinates></gml:Point>',
    "<gml:Polygon><gml:interior><gml:LinearRing><gml:posList>0 0 1 0 1 1 0 0</gml:posList></gml:LinearRing>"
    "</gml:interior></gml:Polygon>",
    "<gml:Polygon><gml:exterior/></gml:Polygon>",
    "<gml:Envelope><gml:lowerCorner>1 2</gml:lowerCorner></gml:Envelope>",
    "<gml:MultiPoint><gml:pointMember><gml:Point><gml:pos>1</gml:pos></gml:Point></gml:pointMember></gml:MultiPoint>",
], ids=["odd-pos-list", "not-a-multiple-of-3", "empty-pos-list", "word", "nan", "overflow", "one-number",
        "no-positions", "empty-part", "one-part", "dot-with-comma-decimal", "no-exterior", "empty-exterior",
        "one-corner", "broken-member"])
def test_broken_coordinates_keep_the_type_with_a_note_and_no_geojson(gml: str) -> None:
    got = geometry(gml)

    assert got.type_name == gml[5:].split(">")[0].split(" ")[0].rstrip("/")
    assert (got.geojson, got.note) == (None, "broken coordinates")


def test_a_broken_feature_leaves_the_others_whole() -> None:
    got = features(collection(
        member("<app:A><app:g><gml:Point><gml:pos>1 x</gml:pos></gml:Point></app:g></app:A>")
        + member("<app:B><app:g><gml:Point><gml:pos>1 2</gml:pos></gml:Point></app:g></app:B>")))

    assert [f.geometry.note for f in got] == ["broken coordinates", None]
    assert got[1].geometry.geojson == {"type": "Point", "coordinates": [1.0, 2.0]}


def test_the_coordinates_of_a_source_are_limited_together() -> None:
    text = collection(
        member('<app:A><app:g><gml:LineString srsDimension="3"><gml:posList>0 0 0 1 1 1</gml:posList>'
               "</gml:LineString></app:g></app:A>")
        + member("<app:B><app:g><gml:Point><gml:coordinates>1,2</gml:coordinates></gml:Point></app:g></app:B>"))

    assert len(features(text, limits=settings(max_gml_coordinates=8))) == 2
    with pytest.raises(ReadError, match="parks.gml has more than 7 coordinates") as error:
        features(text, limits=settings(max_gml_coordinates=7))
    assert error.value.kind == "too_large"
