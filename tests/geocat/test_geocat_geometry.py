import math
import time

import pytest

from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE
from genai_skopje.geocat.geometry import (
    CRS_TABLE,
    FAMILY_CRS_TABLE,
    distance,
    layers_crs_ok,
    load_family_crs_table,
    nearest,
    planar_area,
    point_lonlat,
    polygon_problems,
    projector,
    rings_of,
    to_lv95,
    within,
    z_span,
)


def ident(x, y):
    return (x, y)


def approx_lv95(lon, lat):
    p = (lat * 3600 - 169028.66) / 10000
    ll = (lon * 3600 - 26782.5) / 10000
    e = 2600072.37 + 211455.93 * ll - 10938.51 * ll * p - 0.36 * ll * p**2 - 44.54 * ll**3
    n = (1200147.07 + 308807.95 * p + 3745.25 * ll**2 + 76.63 * p**2
         - 194.56 * ll**2 * p + 119.79 * p**3)
    return e, n


POINTS = [(7.44, 46.95), (8.54, 47.37), (6.14, 46.20), (9.38, 47.42), (8.96, 46.00), (7.0, 46.5)]


@pytest.mark.parametrize("lon,lat", POINTS)
def test_to_lv95_matches_approximate_formula(lon, lat):
    e, n = to_lv95(lon, lat)
    ae, an = approx_lv95(lon, lat)
    assert abs(e - ae) < 1.5 and abs(n - an) < 1.5


@pytest.mark.parametrize("lon,lat", POINTS)
def test_to_lv95_local_distance_agrees(lon, lat):
    a, b = to_lv95(lon, lat), to_lv95(lon + 0.0013, lat + 0.0005)
    aa, ab = approx_lv95(lon, lat), approx_lv95(lon + 0.0013, lat + 0.0005)
    assert 90 < distance(a, b) < 130
    assert abs(distance(a, b) - distance(aa, ab)) < 0.05


def test_to_lv95_reference_point():
    e, n = to_lv95(7.438632495, 46.951082877)
    assert abs(e - 2600000) < 0.05 and abs(n - 1200000) < 0.05


def code_of(name, kind=None):
    """The table key of the first verified entry with this name (and kind), found through the table."""
    for key, entry in CRS_TABLE.items():
        if entry.name == name and (kind is None or entry.kind == kind):
            return key
    raise AssertionError(name)


LV95 = code_of("CH1903+ / LV95")
OTHER_PROJECTED = code_of("OSGB36 / British National Grid")
UNVERIFIED = "EPSG:7"  # a code that is not in the table
CRS84 = next(k for k, v in CRS_TABLE.items() if v.kind == "geographic" and v.canon != k)
GEOGRAPHIC = CRS_TABLE[CRS84].canon
OTHER_GEOGRAPHIC = next(
    k for k, v in CRS_TABLE.items()
    if v.kind == "geographic" and v.canon == k and v.canon != CRS_TABLE[CRS84].canon
)


def test_the_shared_table_does_not_hold_the_family_entry_and_the_family_lookup_finds_it():
    assert [k for k, v in VERIFIED_CRS_TABLE.items() if v.name == "CH1903+ / LV95"] == []
    assert LV95 in FAMILY_CRS_TABLE and LV95 not in VERIFIED_CRS_TABLE
    assert CRS_TABLE[LV95] is FAMILY_CRS_TABLE[LV95]
    assert all(CRS_TABLE[k] == v for k, v in VERIFIED_CRS_TABLE.items() if k not in FAMILY_CRS_TABLE)
    assert all(k in CRS_TABLE for k in VERIFIED_CRS_TABLE)


def test_the_family_table_is_the_packaged_resource_in_the_shared_format():
    from importlib import resources
    path = resources.files("genai_skopje.geocat").joinpath("epsg_crs_geocat.toml")
    assert path.is_file()
    assert load_family_crs_table(path) == FAMILY_CRS_TABLE
    assert set(FAMILY_CRS_TABLE).isdisjoint(VERIFIED_CRS_TABLE)


def test_family_crs_loader_rejects_duplicate_shared_code(tmp_path):
    shared_code = next(iter(VERIFIED_CRS_TABLE))
    shared_entry = VERIFIED_CRS_TABLE[shared_code]
    dup = tmp_path / "dup.toml"
    dup.write_text(
        f'[crs]\n"{shared_code}" = {{ kind = "{shared_entry.kind}", unit = "{shared_entry.unit}", '
        f'name = "{shared_entry.name}" }}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="already exists in the shared table"):
        load_family_crs_table(dup)


def test_table_entry_is_projected_metre():
    entry = CRS_TABLE[LV95]
    assert (entry.kind, entry.unit, entry.name) == ("projected", "metre", "CH1903+ / LV95")


def test_projector_found_through_the_table():
    assert UNVERIFIED not in CRS_TABLE
    assert projector(f"planar measures in {LV95} please") is to_lv95
    assert projector("use " + LV95.replace(":", " ").lower()) is to_lv95
    assert projector(LV95.lower()) is to_lv95
    assert projector(LV95.upper() + ".") is to_lv95
    assert projector(f"{LV95} and {LV95}") is to_lv95


def test_projector_without_a_usable_code_is_none():
    assert projector("") is None
    assert projector(None) is None
    assert projector("no code here") is None
    assert projector("epsg 0000") is None
    assert projector("EPSG:") is None
    assert projector(UNVERIFIED) is None
    assert projector(f"{LV95} and {UNVERIFIED}") is None


def test_projector_geographic_code_is_none():
    assert projector(GEOGRAPHIC) is None
    assert projector(CRS84) is None
    assert projector(f"{OTHER_GEOGRAPHIC} and {GEOGRAPHIC}") is None


def test_projector_ignores_the_data_own_geographic_code():
    assert projector(f"data in {GEOGRAPHIC}, planar measures in {LV95}") is to_lv95


def test_projector_two_different_projected_codes_is_none():
    assert projector(f"{LV95} or {OTHER_PROJECTED}") is None


def test_projector_projected_without_implementation_is_none():
    assert projector(OTHER_PROJECTED) is None


def test_layers_crs_ok():
    assert layers_crs_ok([]) is True
    assert layers_crs_ok([None, None]) is True
    assert layers_crs_ok([CRS84, None]) is True
    assert layers_crs_ok([CRS84.lower(), GEOGRAPHIC]) is True
    assert layers_crs_ok([GEOGRAPHIC.replace("EPSG:", "urn:ogc:def:crs:EPSG::")]) is True
    assert layers_crs_ok(iter([None, GEOGRAPHIC])) is True


def test_layers_crs_not_ok():
    assert layers_crs_ok([LV95]) is False
    assert layers_crs_ok([None, LV95]) is False
    assert layers_crs_ok([UNVERIFIED]) is False
    assert layers_crs_ok([OTHER_GEOGRAPHIC]) is False
    assert layers_crs_ok([GEOGRAPHIC, OTHER_GEOGRAPHIC]) is False
    assert layers_crs_ok(["not a crs"]) is False
    assert layers_crs_ok([""]) is False
    assert layers_crs_ok(["EPSG:" + "9" * 5000]) is False
    assert layers_crs_ok(["EPSG:²"]) is False
    assert projector("Use EPSG:" + "9" * 5000) is None


def test_layers_crs_ok_with_the_extents_of_the_layers():
    assert layers_crs_ok([None], [(-180.0, -90.0, 180.0, 90.0)]) is True
    assert layers_crs_ok([None], [(8.4, 47.3, 8.6, 47.4)]) is True
    assert layers_crs_ok([None, None], [None, (1.0, 2.0, 3.0, 4.0)]) is True
    assert layers_crs_ok([], []) is True
    assert layers_crs_ok([None], [(-180.0000001, 0.0, 0.0, 0.0)]) is False
    assert layers_crs_ok([None], [(0.0, 0.0, 180.0000001, 0.0)]) is False
    assert layers_crs_ok([None], [(0.0, -90.0000001, 0.0, 0.0)]) is False
    assert layers_crs_ok([None], [(0.0, 0.0, 0.0, 90.0000001)]) is False
    assert layers_crs_ok([None, None], [(0.0, 0.0, 1.0, 1.0), (2600000.0, 1200000.0, 2600100.0, 1200100.0)]) is False
    assert layers_crs_ok([GEOGRAPHIC], [(0.0, 0.0, 181.0, 1.0)]) is False
    assert layers_crs_ok([LV95], [(0.0, 0.0, 1.0, 1.0)]) is False


SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
HOLE = [[2, 2], [2, 4], [4, 4], [4, 2], [2, 2]]


def test_rings_of():
    g = {"type": "Polygon", "coordinates": [SQUARE]}
    assert rings_of(g) == [[[(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]]]
    assert rings_of({"type": "Point", "coordinates": [1, 2]}) == []
    assert rings_of(None) == []
    assert len(rings_of({"type": "MultiPolygon", "coordinates": [[SQUARE], [HOLE]]})) == 2


def test_planar_area_identity():
    assert planar_area({"type": "Polygon", "coordinates": [SQUARE, HOLE]}, ident) == 96
    multi = {"type": "MultiPolygon", "coordinates": [[SQUARE], [HOLE]]}
    assert planar_area(multi, ident) == 104


@pytest.mark.parametrize("ox,oy", [(0, 0), (2600000, 1200000)])
def test_planar_area_no_cancellation_at_large_offsets(ox, oy):
    ring = [[ox, oy], [ox + 10, oy], [ox + 10, oy + 10], [ox, oy + 10], [ox, oy]]
    assert abs(planar_area({"type": "Polygon", "coordinates": [ring]}, ident) - 100.0) < 1e-9


def test_planar_area_circle_projected():
    lon0, lat0, r = 8.5, 47.4, 50.0
    ring = []
    for i in range(72):
        a = 2 * math.pi * i / 72
        ring.append([lon0 + r * math.cos(a) / (111320 * math.cos(math.radians(lat0))),
                     lat0 + r * math.sin(a) / 110950])
    ring.append(ring[0])
    area = planar_area({"type": "Polygon", "coordinates": [ring]}, to_lv95)
    assert abs(area - math.pi * r * r) / (math.pi * r * r) < 0.01


def poly(*rings):
    return {"type": "Polygon", "coordinates": list(rings)}


def test_valid_and_duplicates():
    assert polygon_problems(poly(SQUARE), ident) == []
    dup = [[0, 0], [10, 0], [10, 0], [10, 10], [0, 10], [0, 10], [0, 0]]
    assert polygon_problems(poly(dup), ident) == []
    assert polygon_problems(poly(SQUARE, HOLE), ident) == []
    assert polygon_problems({"type": "Point", "coordinates": [1, 2]}, ident) == []


def test_bow_tie():
    bow = [[0, 0], [10, 10], [10, 0], [0, 10], [0, 0]]
    assert any("self-intersection" in p for p in polygon_problems(poly(bow), ident))


def test_spike_and_revisited_vertex():
    spike = [[0, 0], [10, 0], [10, 10], [5, 5], [10, 10], [0, 10], [0, 0]]
    assert polygon_problems(poly(spike), ident)
    aba = [[0, 0], [5, 0], [0, 0], [0, 5], [0, 0]]
    assert polygon_problems(poly(aba), ident)
    twice = [[0, 0], [4, 0], [2, 2], [4, 4], [0, 4], [2, 2], [0, 0]]
    assert any("self-intersection" in p for p in polygon_problems(poly(twice), ident))


def test_unclosed_and_too_few():
    assert any("not closed" in p for p in polygon_problems(poly(SQUARE[:4]), ident))
    assert any("fewer than 4" in p for p in polygon_problems(poly([[0, 0], [1, 1], [0, 0]]), ident))
    assert any("distinct" in p for p in polygon_problems(poly([[0, 0], [1, 1], [1, 1], [0, 0]]), ident))


def test_hole_outside_shell():
    out = [[20, 20], [20, 22], [22, 22], [22, 20], [20, 20]]
    assert any("hole" in p for p in polygon_problems(poly(SQUARE, out), ident))
    cross = [[8, 2], [8, 4], [12, 4], [12, 2], [8, 2]]
    assert any("hole" in p for p in polygon_problems(poly(SQUARE, cross), ident))


def test_multipolygon_overlap():
    a = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    b = [[5, 5], [15, 5], [15, 15], [5, 15], [5, 5]]
    c = [[20, 0], [30, 0], [30, 10], [20, 10], [20, 0]]
    inner = [[2, 2], [3, 2], [3, 3], [2, 3], [2, 2]]
    assert any("overlap" in p for p in polygon_problems({"type": "MultiPolygon", "coordinates": [[a], [b]]}, ident))
    assert any("overlap" in p for p in polygon_problems({"type": "MultiPolygon", "coordinates": [[a], [inner]]}, ident))
    assert polygon_problems({"type": "MultiPolygon", "coordinates": [[a], [c]]}, ident) == []


def test_problems_with_projection_and_speed():
    ring = []
    for i in range(400):
        a = 2 * math.pi * i / 400
        ring.append([8.5 + 0.001 * math.cos(a), 47.4 + 0.001 * math.sin(a)])
    ring.append(ring[0])
    g = poly(ring)
    t = time.time()
    for _ in range(200):
        assert polygon_problems(g, to_lv95) == []
    assert time.time() - t < 3


def test_z_span_and_point():
    g = {"type": "MultiPolygon", "coordinates": [[[[0, 0, 1.5], [1, 0, 4.0], [1, 1, 2.0], [0, 0, 1.5]]]]}
    assert z_span(g) == 2.5
    assert z_span(poly(SQUARE)) is None
    assert z_span(None) is None
    assert point_lonlat({"type": "Point", "coordinates": [8.5, 47.4, 400]}) == (8.5, 47.4)
    assert point_lonlat(poly(SQUARE)) is None
    assert point_lonlat(None) is None


def test_within_and_nearest():
    pts = [("a", 0.0, 0.0), ("b", 3.0, 4.0), ("c", 5.0, 0.0), ("d", 0.0, 6.0), ("e", 5.0, 0.0)]
    got = within((0.0, 0.0), pts, 5.0)
    assert got == [("a", 0.0), ("b", 5.0), ("c", 5.0), ("e", 5.0)]
    assert nearest("a", (0.0, 0.0), pts, k=3) == [("b", 5.0), ("c", 5.0), ("e", 5.0)]
    assert nearest("a", (0.0, 0.0), pts)[0][0] == "b"
    assert distance((0, 0), (3, 4)) == 5.0


def test_malformed_point_and_polygon_geometries_return_empty_without_raising():
    assert point_lonlat({"type": "Point", "coordinates": ["east", "north"]}) is None
    assert point_lonlat({"type": "Point", "coordinates": "8.5,47.4"}) is None
    assert point_lonlat({"type": "Point", "coordinates": [True, False]}) is None
    assert point_lonlat({"type": "Point", "coordinates": [float("nan"), 1.0]}) is None
    bad_ring = {"type": "Polygon", "coordinates": [[1, 2, 3]]}
    assert rings_of(bad_ring) == []
    assert planar_area(bad_ring, ident) == 0.0
    assert polygon_problems(bad_ring, ident) == []
    text_poly = {"type": "Polygon", "coordinates": [[["a", "b"], ["c", "d"], ["e", "f"], ["a", "b"]]]}
    assert rings_of(text_poly) == []
    assert planar_area(text_poly, ident) == 0.0
    assert polygon_problems(text_poly, ident) == []
