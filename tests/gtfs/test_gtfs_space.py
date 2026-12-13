"""Tests of gtfs/space.py on invented mini feeds (invented ids and coordinates)."""

import math

import pytest

from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.space import (WGS84_A, WGS84_F, distance_facts, geodesic_m, nearest_facts, radius_facts)


def dms(degrees: int, minutes: int, seconds: float) -> float:
    return degrees + minutes / 60 + seconds / 3600


# Flinders Peak to Buninyong, the worked example of Geoscience Australia ("Vincenty inverse formula", Geodetic
# Calculator documentation, GRS80): s = 54 972.271 m.
FLINDERS = (-dms(37, 57, 3.72030), dms(144, 25, 29.52440))
BUNINYONG = (-dms(37, 39, 10.15610), dms(143, 55, 35.38390))
GRS80_F = 1 / 298.257222101


def test_flinders_peak_to_buninyong_grs80():
    meters = geodesic_m(*FLINDERS, *BUNINYONG, a=6378137.0, f=GRS80_F)
    assert meters == pytest.approx(54972.271, abs=1e-3)


def test_equator_is_an_arc_of_the_equator():
    # On the equator the geodesic is the equator itself: a * (1 degree in radians) per degree of longitude.
    assert geodesic_m(0, 10, 0, 11) == pytest.approx(WGS84_A * math.radians(1), abs=1e-6)


def test_sphere_quarter_meridian():
    # f = 0: a quarter of a great circle, a * pi / 2.
    assert geodesic_m(0, 5, 90, 5, a=6371000.0, f=0.0) == pytest.approx(6371000.0 * math.pi / 2, abs=1e-6)


def test_meridian_arc_matches_numeric_integral():
    # Meridian arc from 0 to 45 degrees: integral of a(1-e2) / (1 - e2 sin2)^(3/2) d(phi), Simpson with 2000 steps.
    e2 = WGS84_F * (2 - WGS84_F)
    steps, top = 2000, math.radians(45)

    def integrand(phi: float) -> float:
        return WGS84_A * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5

    h = top / steps
    total = integrand(0) + integrand(top)
    total += sum((4 if i % 2 else 2) * integrand(i * h) for i in range(1, steps))
    assert geodesic_m(0, 3, 45, 3) == pytest.approx(total * h / 3, abs=1e-3)


def test_same_point_is_zero_and_symmetric():
    assert geodesic_m(41.5, 21.5, 41.5, 21.5) == 0.0
    assert geodesic_m(41.0, 21.0, 41.2, 21.3) == pytest.approx(geodesic_m(41.2, 21.3, 41.0, 21.0), abs=1e-6)


def test_nearly_antipodal_points_do_not_converge():
    with pytest.raises(ValueError):
        geodesic_m(0, 0, 0.5, 179.7)


def test_bad_input_raises():
    with pytest.raises(ValueError):
        geodesic_m(float("nan"), 0, 0, 0)
    with pytest.raises(ValueError):
        geodesic_m(91, 0, 0, 0)


STOPS = """stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
S1,Station one,41.0000,21.0000,1,
E1,Entrance one,41.0003,21.0000,2,S1
E2,Entrance two,41.0000,21.0004,2,S1
E3,Entrance three,,,2,S1
E4,Entrance four,abc,21.0,2,S1
P1,Platform one,41.0001,21.0001,0,S1
S2,Station two,41.0100,21.0100,1,
P3,Platform three,41.0101,21.0100,,S2
"""


def feed() -> Feed:
    return Feed.from_csv_texts({"stops": STOPS})


def test_distance_facts_pair_rounding_and_refs():
    # E1-S1 differ by 0.0003 degrees of latitude: about 33.2 m (a meridian degree is about 110.6 km here).
    facts = distance_facts(feed(), ["S1", "E1"], 1, 10)
    assert len(facts) == 1
    fact = facts[0]
    assert fact.topic == "distance" and fact.unit == "m"
    assert fact.value == pytest.approx(33.2, abs=0.1)
    assert fact.note == f"unrounded {geodesic_m(41.0, 21.0, 41.0003, 21.0):.3f} m"
    assert {(r.row, r.field) for r in fact.refs} == {(1, "stop_lat"), (1, "stop_lon"), (2, "stop_lat"),
                                                     (2, "stop_lon")}


def test_distance_default_decimals_and_limit():
    facts = distance_facts(feed(), ["S1", "E1", "E2"], None, 2)
    assert len(facts) == 2
    assert all(round(f.value, 2) == f.value for f in facts)


def test_distance_leaves_out_missing_damaged_unknown_and_empty():
    assert distance_facts(feed(), ["S1", "E3"], 2, 10) == []     # no coordinates
    assert distance_facts(feed(), ["S1", "E4"], 2, 10) == []     # damaged latitude
    assert distance_facts(feed(), ["S1", "NOPE"], 2, 10) == []   # not in the feed
    assert distance_facts(Feed({}), ["S1", "E1"], 2, 10) == []   # empty feed
    assert distance_facts(feed(), ["S1"], 2, 10) == []           # no pair


def test_nearest_in_the_same_station_only_with_ties_and_order():
    # From P1 (41.0001, 21.0001) to E1 (+0.0002 lat, -0.0001 lon) and E2 (-0.0001 lat, +0.0003 lon): E1 is nearer.
    facts = nearest_facts(feed(), "P1", 2, 10)
    assert facts[0].value == "E1"
    assert [f.name.split(" to ")[-1].split(" ")[0] for f in facts[1:]] == ["E1", "E2"]
    assert facts[1].value < facts[2].value
    assert all("E3" not in f.name and "E4" not in f.name for f in facts)   # no usable coordinates


def test_nearest_of_a_station_uses_its_own_id_as_key():
    assert nearest_facts(feed(), "S1", 2, 10)[0].value == "E1"


def test_nearest_tie_lists_all_tied():
    text = ("stop_id,stop_lat,stop_lon,location_type,parent_station\n"
            "S,10.0,10.0,1,\nA,10.0,10.001,2,S\nB,10.0,10.001,2,S\nC,10.0,10.002,2,S\n")
    fact = nearest_facts(Feed.from_csv_texts({"stops": text}), "S", 2, 10)[0]
    assert fact.value == "A, B" and "2 tied" in fact.note


def test_nearest_edge_cases():
    assert nearest_facts(feed(), "S2", 2, 10)[0].value is None       # no entrance in that station
    assert nearest_facts(feed(), "E3", 2, 10) == []                  # origin without coordinates
    assert nearest_facts(feed(), "NOPE", 2, 10) == []
    assert nearest_facts(feed(), "P1", 2, 0) == []
    assert len(nearest_facts(feed(), "P1", 2, 2)) == 2
    assert nearest_facts(Feed({}), "P1", 2, 10) == []


def test_radius_boundary_is_included():
    index_distance = geodesic_m(41.0, 21.0, 41.0003, 21.0)   # S1 to E1
    inside = radius_facts(feed(), "S1", index_distance, 20)
    below = radius_facts(feed(), "S1", index_distance - 1e-6, 20)
    # Within the radius: S1 itself and E1 (the boundary); P1 is at about 14 m (41.0001, 21.0001) too.
    assert inside[0].value == 3 and inside[1].value == 2
    assert below[0].value == 2 and below[1].value == 1


def test_radius_counts_per_type_and_stations():
    facts = radius_facts(feed(), "S1", 100, 20)
    by_name = {f.name: f.value for f in facts}
    assert facts[0].value == 4     # S1, E1, E2 (about 34 m), P1; S2 is about 1.4 km away
    assert by_name["locations of location_type 2 (entrance/exit) within 100 m of S1, including S1"] == 2
    assert by_name["locations of location_type 0 (stop or platform) within 100 m of S1, including S1"] == 1
    assert by_name["locations of location_type 1 (station) within 100 m of S1, including S1"] == 1
    assert facts[-1].value == 1    # every one of them belongs to station S1


def test_radius_far_reaches_the_second_station():
    facts = radius_facts(feed(), "S1", 5000, 20)
    assert facts[0].value == 6 and facts[-1].value == 2


def test_radius_edge_cases():
    assert radius_facts(feed(), "E3", 100, 20) == []
    assert radius_facts(feed(), "S1", -1, 20) == []
    assert radius_facts(feed(), "S1", float("nan"), 20) == []
    assert radius_facts(Feed({}), "S1", 100, 20) == []
    assert len(radius_facts(feed(), "S1", 100, 2)) == 2
    assert radius_facts(feed(), "S1", 100, 0) == []
    assert radius_facts(feed(), "S1", 0, 20)[0].value == 1   # only itself at distance 0


def test_nearly_antipodal_pair_that_still_converges():
    # (0, 0) to (0.5, 179.5) on WGS84: 19 936 288.579 m, the value in Karney's discussion of Vincenty's
    # non-convergence (Karney 2013, "Algorithms for geodesics", J. Geodesy 87).
    assert geodesic_m(0, 0, 0.5, 179.5) == pytest.approx(19936288.579, abs=1e-3)
