"""The geometric kinds over an invented set of buildings (squares in longitude and latitude around an invented spot).
The expected numbers come from the planar functions of geometry.py applied to the projected shapes, plus simple
arithmetic on them."""

import math
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.georeg import measures
from genai_skopje.georeg.entities import Quantity
from genai_skopje.georeg.geometry import (distance, holes_area, overlap_area, point_shape_gap, project_geometry, projection,
                                       shape_area, shape_gap)
from genai_skopje.georeg.load import find_extract
from genai_skopje.georeg.provider import GeoregProvider
from genai_skopje.georeg.words import words
from georeg.georegfixtures import by_function, question, settings, sources_of

LON, LAT = 2.2, 47.3
LAMBERT = projection("EPSG:2154")
CONTEXT = "Work in EPSG:2154."
G1, G2, G3, G4, G5 = "GEO-ONE", "GEO-TWO", "GEO-THREE", "GEO-FOUR", "GEO-FIVE"


def box(lon: float, lat: float, w: float = 0.001, h: float = 0.0006) -> list:
    return [[lon, lat], [lon + w, lat], [lon + w, lat + h], [lon, lat + h], [lon, lat]]


def poly(*rings: list) -> dict:
    return {"type": "Polygon", "coordinates": list(rings)}


def row(ident: str, shape: dict, marker: tuple[float, float], links: int, exts: int, plots: list[float]) -> dict:
    return {"rnb_id": ident, "status": "constructed", "is_active": True,
            "point": {"type": "Point", "coordinates": list(marker)}, "shape": shape,
            "addresses": [{"id": f"{ident}-A{n}", "ban_id": None, "source": "s", "street_number": str(n),
                           "street_rep": None, "street": "Rue Inventee", "city_name": "Nowhere",
                           "city_zipcode": "00000", "city_insee_code": "00000"} for n in range(links)],
            "ext_ids": [{"id": f"{ident}-X{n}", "source": "t", "created_at": "2000-01-01T00:00:00+00:00",
                         "source_version": "v"} for n in range(exts)],
            "plots": [{"id": f"{ident}-P{n}", "bdg_cover_ratio": ratio} for n, ratio in enumerate(plots)]}


def rows() -> list[dict]:
    hole = box(LON + 0.0002, LAT + 0.0001, 0.0003, 0.0002)
    return [
        row(G1, poly(box(LON, LAT), hole), (LON + 0.0005, LAT + 0.0003), 3, 1, [0.5, 0.25]),
        row(G2, poly(box(LON + 0.003, LAT)), (LON + 0.0035, LAT + 0.0003), 1, 0, [0.75]),
        row(G3, poly(box(LON + 0.0005, LAT + 0.0003)), (LON + 0.001, LAT + 0.0006), 4, 2, []),
        row(G4, {"type": "Point", "coordinates": [LON + 0.006, LAT + 0.0003]}, (LON + 0.006, LAT + 0.0003), 0, 0, []),
        row(G5, {"type": "MultiPolygon", "coordinates": [[box(LON + 0.01, LAT)], [box(LON + 0.0125, LAT)]]},
            (LON + 0.011, LAT + 0.0003), 2, 3, [0.5]),
    ]


@pytest.fixture
def data(tmp_path: Path):
    return tmp_path, sources_of(tmp_path, rows())


def rec_of(data, text: str = "Question.", context: str = ""):
    tmp_path, sources = data
    return GeoregProvider().recognize(question(sources, text, context), sources, tmp_path, [], settings(family_georeg=True))


def said(data, kind: str, part: str, context: str = CONTEXT) -> list[str]:
    """The sentences of the function behind a kind (helpers of facts.py and measures.py)."""
    return by_function(rec_of(data, part, context), {"meaning": "guide"}.get(kind, kind), part)


def shapes() -> dict:
    out = {}
    for item in rows():
        kind, shape, point = project_geometry(item["shape"], LAMBERT)
        out[item["rnb_id"]] = (kind, shape, point, LAMBERT(*item["point"]["coordinates"]))
    return out


S = shapes()


def area(ident: str) -> float:
    return shape_area(S[ident][1])


def m2(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f} m²"


def marker_distance(a: str, b: str) -> float:
    return distance(S[a][3], S[b][3])


POLYGONS = [G1, G2, G3, G5]


# footprint


def test_footprint_states_the_area_with_its_projection_shape_and_holes_excluded(data) -> None:
    got = said(data, "footprint", f"What is the footprint of {G2}?")
    assert got[0] == f"The footprint of building {G2} is {m2(area(G2))} in EPSG:2154 (shape Polygon, holes excluded)."
    assert got[-1] == f"The footprint of building {G2} is {area(G2) / 10000:.5f} ha in EPSG:2154."
    assert 5000 < area(G2) < 5100  # a 75 m by 67 m square


def test_footprint_names_the_holes_and_puts_them_first_for_a_hole_cue(data) -> None:
    holes = holes_area(S[G1][1])
    full = area(G1) + holes
    hole_fact = (f"The outline of building {G1} has 1 hole with {m2(holes)} in all; the outer ring alone gives "
                 f"{m2(full)}, {m2(holes)} more than the footprint.")
    assert said(data, "footprint", f"How large is the footprint of {G1} once its holes are taken off?")[0] == hole_fact
    plain = said(data, "footprint", f"What is the footprint of {G1}?")
    assert plain[0].startswith(f"The footprint of building {G1} is") and plain[1] == hole_fact
    assert 0 < holes < area(G1) / 5


def test_footprint_of_a_point_and_of_a_multipolygon(data) -> None:
    assert said(data, "footprint", f"Footprint of {G4}?") == [
        f"Building {G4} has a Point shape; no footprint area is computed."]
    assert said(data, "footprint", f"Footprint of {G5}?")[0] == (
        f"The footprint of building {G5} is {m2(area(G5))} in EPSG:2154 (shape MultiPolygon, holes excluded).")


def test_the_decimals_of_the_context_and_the_epsg_code_are_used(data) -> None:
    got = said(data, "footprint", f"Footprint of {G2}?", context=f"Give areas to three decimals. {CONTEXT}")
    assert got[0] == f"The footprint of building {G2} is {m2(area(G2), 3)} in EPSG:2154 (shape Polygon, holes excluded)."
    hectares = said(data, "footprint", f"Footprint of {G2}?", context=f"Give hectares to four decimals. {CONTEXT}")
    assert hectares[0].startswith(f"The footprint of building {G2} is {m2(area(G2))} in")
    assert hectares[-1] == f"The footprint of building {G2} is {area(G2) / 10000:.4f} ha in EPSG:2154."


def test_what_each_geometric_helper_gives_for_a_part_with_a_usable_code(data) -> None:
    part = f"{G1} and {G2}: more than 2 address links, at most 9000 m², pair, 30% solar?"
    assert said(data, "footprint", part)[0].startswith(f"The footprint of building {G1} is ")
    assert said(data, "footprints", part)[0].startswith("4 of the 5 buildings have a polygon shape")
    assert said(data, "distances", part)[0].startswith(f"The markers of {G1} and {G2} are ")
    assert said(data, "geometry_pair", part)[0].startswith(f"Minimum edge-to-edge distance between {G1}")
    assert said(data, "selection", part)[0].startswith(f"2 buildings meet more than 2 address links and at most 9000")
    assert said(data, "pair_cap", part)[0] == "No pair stays within the cap of 9000 m²."
    assert said(data, "pv", part)[0].startswith(f"Solar screen of building {G1}: footprint ")


def test_an_epsg_code_without_a_projection_gives_no_fact_in_any_geometric_kind(data) -> None:
    part = f"{G1} and {G2}: more than 2 address links, at most 9000 m², pair, 30% solar?"
    for kind in ("footprint", "footprints", "distances", "geometry_pair", "selection", "pair_cap", "pv"):
        assert said(data, kind, part, context="Work in EPSG:9999.") == [], kind


def test_the_projection_is_made_once_per_extract_and_code(data) -> None:
    tmp_path, sources = data
    extract = find_extract(question(sources), sources, tmp_path, 10_000_000)
    first = measures._project_all(extract, "EPSG:2154")
    assert first is measures._project_all(extract, "EPSG:2154")
    assert measures._project_all(extract, "EPSG:4326") is None
    assert set(first) == {G1, G2, G3, G4, G5}


# footprints


def test_footprints_coverage_comes_first_without_a_cue(data) -> None:
    got = said(data, "footprints", "Which buildings are left out of the measure?")
    assert got[0] == (f"4 of the 5 buildings have a polygon shape (80.00%); 1 has only a "
                      f"point shape: {G4}.")


def test_footprints_mean_total_largest_and_smallest(data) -> None:
    areas = {ident: area(ident) for ident in POLYGONS}
    total = math.fsum(areas.values())
    mean = (f"Average polygon area over 4 measured buildings: {m2(total / 4)} (divisor "
            f"4; 1 without polygon geometry excluded).")
    summed = (f"Combined polygon area across 4 measured buildings: {m2(total)} = {total / 10000:.5f} ha "
              f"(interior rings subtracted).")
    big, small = max(areas, key=areas.get), min(areas, key=areas.get)
    assert said(data, "footprints", "Compute the average area of polygons.")[0] == mean
    assert said(data, "footprints", "Sum the areas and express it in ha.")[0] == summed
    assert said(data, "footprints", "Which is the largest footprint?")[0] == (
        f"The largest footprint is building {big} with {m2(areas[big])}.")
    assert said(data, "footprints", "Which is the smallest?")[0] == (
        f"The smallest footprint is building {small} with {m2(areas[small])}.")
    assert big == G5 and small == G1
    assert len(said(data, "footprints", "Tell me about the footprints.")) == 5


# distances


def test_the_distance_between_two_markers_in_the_projection(data) -> None:
    got = said(data, "distances", f"Report the marker separation between {G1} and {G2} in metres.")
    assert got == [f"The markers of {G1} and {G2} are {marker_distance(G1, G2):.2f} m apart "
                   f"(straight line in EPSG:2154)."]
    assert 220 < marker_distance(G1, G2) < 235


def test_the_markers_within_a_radius_are_listed_with_the_next_one_outside(data) -> None:
    ranked = sorted((marker_distance(G1, other), other) for other in (G2, G3, G4, G5))
    radius = int((ranked[0][0] + ranked[1][0]) / 2)
    got = said(data, "distances", f"Which markers lie within {radius} m of {G1}?")
    assert got[0] == (f"1 other marker lies within {radius} m of the marker of {G1} (inclusive): {ranked[0][1]} "
                      f"({ranked[0][0]:.2f} m); the next one, {ranked[1][1]} ({ranked[1][0]:.2f} m), is outside.")
    wide = int(ranked[-1][0]) + 1
    every = said(data, "distances", f"Which markers lie within {wide} m of {G1}?")[0]
    assert every.startswith(f"4 other markers lie within {wide} m of the marker of {G1} (inclusive): ")
    assert every.endswith("; no other marker is outside.")


def test_the_closest_markers_come_one_by_one(data) -> None:
    ranked = sorted((marker_distance(G2, other), other) for other in (G1, G3, G4, G5))
    got = said(data, "distances", f"Which marker is the closest to {G2}?")
    assert got[0] == (f"The closest other marker to {G2} is {ranked[0][1]} at {ranked[0][0]:.2f} m "
                      f"(straight line in EPSG:2154).")
    assert got[1] == (f"The next closest marker to {G2} is {ranked[1][1]} at {ranked[1][0]:.2f} m "
                      f"(straight line in EPSG:2154).")
    assert len(got) == 3
    assert said(data, "distances", f"Distance from {G2}?")[0].startswith(f"The closest other marker to {G2}")


# geometry_pair


def test_the_gap_and_the_overlap_of_two_footprints(data) -> None:
    gap, over = shape_gap(S[G1][1], S[G2][1]), overlap_area(S[G1][1], S[G2][1])
    got = said(data, "geometry_pair", f"What is the gap between the geometries of {G1} and {G2}?")
    assert got == [f"Minimum edge-to-edge distance between {G1} and {G2}: {gap:.2f} m (EPSG:2154).",
                   f"The footprints of {G1} and {G2} overlap by {over:.2f} m²; they do not touch."]
    assert gap > 100 and over == 0


def test_an_overlap_cue_puts_the_overlap_first(data) -> None:
    over = overlap_area(S[G1][1], S[G3][1])
    assert 0 < over < min(area(G1), area(G3))
    got = said(data, "geometry_pair", f"Do {G1} and {G3} overlap?")
    assert got[0] == f"The footprints of {G1} and {G3} overlap by {over:.2f} m²."
    assert got[1] == f"Minimum edge-to-edge distance between {G1} and {G3}: 0.00 m (EPSG:2154)."
    assert said(data, "geometry_pair", f"Gap of {G1} and {G3}?")[0].startswith("Minimum edge-to-edge distance")


def test_a_point_shape_has_a_gap_by_its_point_and_no_overlap(data) -> None:
    gap = point_shape_gap(S[G4][2], S[G2][1])
    got = said(data, "geometry_pair", f"Gap between {G4} and {G2}?")
    assert got[0] == f"Minimum edge-to-edge distance between {G4} and {G2}: {gap:.2f} m (EPSG:2154)."
    assert got[1] == f"The footprints of {G4} and {G2} overlap by 0.00 m²; they do not touch."


def test_the_building_of_an_address_mention_is_the_second_anchor(data) -> None:
    gap = shape_gap(S[G2][1], S[G3][1])
    got = said(data, "geometry_pair", f"Gap between {G2} and 3 Rue Inventee?")
    assert got[0] == f"Minimum edge-to-edge distance between {G2} and {G3}: {gap:.2f} m (EPSG:2154)."
    assert said(data, "geometry_pair", f"Gap of {G2}?") == []


# selection


def test_selection_lists_the_buildings_meeting_every_condition_and_the_near_misses(data) -> None:
    limit = int(area(G1)) + 1  # more than the footprint of the first building, which has a hole
    got = said(data, "selection", f"Which buildings have more than 2 address links and an area of at least {limit} m²?")
    # More than 2 links: G1 (3) and G3 (4); at least `limit` m²: G2, G3 and G5. Both: G3 only.
    assert got[0] == f"1 building meets more than 2 address links and at least {limit} m² of footprint: {G3}."
    assert got[1] == f"Building {G3} has 4 address links and a footprint of {m2(area(G3))}."
    assert got[2] == (f"3 buildings meet all but one condition: {G5} (misses more than 2 address links with 2 address "
                      f"links), {G1} (misses at least {limit} m² of footprint with a footprint of {m2(area(G1))}), "
                      f"{G2} (misses more than 2 address links with 1 address link).")
    assert len(got) == 3


def test_selection_counts_parcel_links_and_external_references(data) -> None:
    got = said(data, "selection", "Which buildings have exactly 1 parcel link and at most 1 external reference?")
    assert got[0] == f"1 building meets exactly 1 parcel link and at most 1 external reference: {G2}."
    assert got[1] == f"Building {G2} has 1 parcel link and 0 external references."
    assert said(data, "selection", "Which buildings have more than 9 address links?") == [
        "No building meets more than 9 address links."]


def test_a_point_only_building_fails_an_area_condition(data) -> None:
    got = said(data, "selection", "Which buildings have at most 0 address links and under 100000 m²?")
    assert got[0] == "No building meets at most 0 address links and fewer than 100000 m² of footprint."
    assert f"{G4} (misses fewer than 100000 m² of footprint with no polygon)" in got[-1]


# pair_cap


def test_pair_cap_finds_the_pair_with_the_highest_total_area_under_limit(data) -> None:
    a = {ident: area(ident) for ident in POLYGONS}
    cap = int(a[G2] + a[G3] + 10)  # the two squares fit; a pair with the multipolygon does not
    pairs = sorted(((a[x] + a[y], x, y) for i, x in enumerate(POLYGONS) for y in POLYGONS[i + 1:]), reverse=True)
    inside = [item for item in pairs if item[0] <= cap]
    got = said(data, "pair_cap", f"Which two buildings together stay at most {cap} m²?")
    total, x, y = inside[0]
    assert got[0] == (f"Highest-area pair not exceeding {cap} m²: {x} ({m2(a[x])}) and "
                      f"{y} ({m2(a[y])}), total {m2(total)}.")
    total, x, y = inside[1]
    assert got[1] == (f"Next-highest pair not exceeding {cap} m²: {x} ({m2(a[x])}) and {y} ({m2(a[y])}), total "
                      f"{m2(total)}.")
    over = pairs[0]
    assert over[0] > cap
    assert got[2] == (f"The largest pair over the cap is {over[1]} ({m2(a[over[1]])}) and {over[2]} "
                      f"({m2(a[over[2]])}), together {m2(over[0])}, which exceeds the cap by {m2(over[0] - cap)}.")


def test_pair_cap_of_three_and_a_cap_that_nothing_meets(data) -> None:
    a = {ident: area(ident) for ident in POLYGONS}
    cap = int(a[G1] + a[G2] + a[G3]) + 1
    got = said(data, "pair_cap", f"Which three buildings stay at most {cap} m² combined?")
    assert got[0] == (f"Highest-area group of three not exceeding {cap} m²: "
                      f"{G1} ({m2(a[G1])}), {G2} ({m2(a[G2])}) and {G3} ({m2(a[G3])}), total "
                      f"{m2(a[G1] + a[G2] + a[G3])}.")
    assert said(data, "pair_cap", "Which pair stays at most 10 m²?")[0] == "No pair stays within the cap of 10 m²."
    assert said(data, "pair_cap", "Which four buildings stay at most 90000 m²?") == []
    assert said(data, "pair_cap", "Which pair is best?") == []


# pv


def test_the_solar_chain_from_the_footprint_the_share_the_rate_and_the_yield(data) -> None:
    a = area(G2)
    usable = a * 45 / 100
    capacity = usable * 0.18
    energy = capacity * 1250
    part = (f"Estimate solar output for {G2}: usable roof share is 45%, installed rating 0.18 kWp per usable m², "
            f"yearly yield 1250 kWh per kWp.")
    assert said(data, "pv", part) == [
        f"Solar screen of building {G2}: footprint {m2(a)} × 45% usable = {m2(usable)}; {m2(usable)} × 0.18 kWp/m² = "
        f"{capacity:.2f} kWp; {capacity:.2f} kWp × 1250 kWh/kWp = {energy:.2f} kWh per year."]


def test_the_solar_chain_stops_at_what_is_given(data) -> None:
    a = area(G2)
    assert said(data, "pv", f"Solar screen of {G2} at 50%?") == [
        f"Solar screen of building {G2}: footprint {m2(a)} × 50% usable = {m2(a / 2)}."]
    assert said(data, "pv", f"Solar for {G2} at 0.15 kWp/m²?") == [
        f"Solar screen of building {G2}: footprint {m2(a)} × 0.15 kWp/m² = {a * 0.15:.2f} kWp."]
    assert said(data, "pv", f"Solar for {G4}?") == [
        f"Building {G4} has a Point shape; no footprint area is computed."]


# plots: the footprint left outside the parcels


def test_the_parcels_leave_part_of_the_footprint_outside(data) -> None:
    a = area(G1)
    line = (f"The cover ratios of building {G1} sum to 75.00% (s = 0.75); {a:.2f} m² × (1 − s) = {a * 0.25:.2f} m² "
            f"in EPSG:2154.")
    assert said(data, "plots", f"How much of {G1} is left outside its parcels?")[0] == line
    assert said(data, "plots", f"Which parcels cover {G1}?")[-1] == line
    assert said(data, "plots", f"How many parcels does {G3} have?") == [f"Building {G3} has 0 parcel links."]


# meaning: a rare word outweighs two common ones


def test_a_rare_word_of_the_part_finds_its_guide_sentence_before_one_with_two_common_words(tmp_path: Path) -> None:
    fillers = [f"The building keeps a value for {word}." for word in
               ("lamp", "door", "roof", "wall", "floor", "stair", "yard", "gate", "tile", "beam")]
    guide = "\n".join([*fillers, "The vintage of a record is the year of its first import."])
    sources = sources_of(tmp_path, rows(), guide)
    part = "Is the building value known from its vintage?"
    found = GeoregProvider().recognize(question(sources, part), sources, tmp_path, [], settings(family_georeg=True))
    got = [item.sentence for item in found.facts_for("guide_notes", part, None, 8)]
    assert got[0] == "Guide, line 11: The vintage of a record is the year of its first import."


def test_a_cap_written_with_a_thousands_separator_is_read_whole(data) -> None:
    a = {ident: area(ident) for ident in POLYGONS}
    cap = int(a[G2] + a[G3] + 10)
    assert cap > 1000
    got = said(data, "pair_cap", f"Which two buildings together stay at most {cap:,} m²?")
    assert got[0].startswith(f"Highest-area pair not exceeding {cap} m²: ")


def test_footprints_start_with_the_aggregate_the_part_has_most_cue_words_for(data) -> None:
    first = "4 of the 5 buildings have a polygon shape"
    assert said(data, "footprints", "Which ones go into a total? Count them as a percentage of the buildings.")[0].startswith(first)
    assert said(data, "footprints", "When a record has only a point and no outline, does it go into the total?")[0].startswith(first)
    assert said(data, "footprints", "Report the average building surface.")[0].startswith("Average polygon area")
    assert said(data, "footprints", "What is the mean area?")[0].startswith("Average polygon area")
    assert said(data, "footprints", "Which are the biggest ones?")[0].startswith("The largest footprint")


def test_a_plain_field_word_of_the_context_does_not_make_a_guide_sentence_win(tmp_path: Path) -> None:
    guide = ("The status label comes straight from the register and is refreshed monthly.\n"
             "A ratio of one means the whole building lies on the parcel.\n")
    sources = sources_of(tmp_path, rows(), guide)
    part = "What does a ratio of one mean?"
    found = GeoregProvider().recognize(question(sources, part, "Leave the status unchanged."), sources, tmp_path, [],
                                    settings(family_georeg=True))
    got = [item.sentence for item in found.facts_for("guide_notes", part, None, 8)]
    assert got[0] == "Guide, line 2: A ratio of one means the whole building lies on the parcel."
    named = found.facts_for("guide_notes", "What does the status label say?", None, 8)
    assert named[0].sentence.startswith("Guide, line 1: The status label")


def test_cover_ratios_are_summed_as_they_are_with_no_threshold(tmp_path: Path) -> None:
    data_rows = rows()
    data_rows[1]["plots"] = [{"id": "P-1", "bdg_cover_ratio": 0.5}, {"id": "P-2", "bdg_cover_ratio": 0.5000000000002}]
    data_rows[2]["plots"] = [{"id": "P-3", "bdg_cover_ratio": 0.6}, {"id": "P-4", "bdg_cover_ratio": 0.6}]
    sources = sources_of(tmp_path, data_rows)
    made = (tmp_path, sources)
    a, b = area(G2), area(G3)
    # A sum a little over 1 gives a remainder that rounds to minus zero, written 0.00.
    assert said(made, "plots", f"How much of {G2} is left outside its parcels?")[0] == (
        f"The cover ratios of building {G2} sum to 100.00% (s = 1); {a:.2f} m² × (1 − s) = 0.00 m² in EPSG:2154.")
    assert said(made, "plots", f"How much of {G3} is left outside its parcels?")[0] == (
        f"The cover ratios of building {G3} sum to 120.00% (s = 1.2); {b:.2f} m² × (1 − s) = {b * -0.2:.2f} m² "
        f"in EPSG:2154.")


# points exactly on a boundary


def with_quantities(rec, part: str, *quantities: Quantity):
    """The mentions of the part with exact numbers in place of the ones read from the text."""
    return replace(rec._part(part), quantities=tuple(quantities))


def test_a_marker_exactly_at_the_radius_is_inside_and_one_just_beyond_is_outside(data) -> None:
    nearest = min((marker_distance(G1, other), other) for other in (G2, G3, G4, G5))
    part = f"Which markers lie within R m of {G1}?"
    rec = rec_of(data, part, CONTEXT)
    for radius, expected in ((nearest[0], 1), (math.nextafter(nearest[0], 0.0), 0)):
        p = with_quantities(rec, part, Quantity(radius, "m", None, "R m"))
        got = measures.distances(rec.extract, rec.q, p, part, words())[0].sentence
        assert got.startswith(f"{expected} other marker")


def test_an_area_exactly_at_the_threshold_is_out_for_more_than_and_in_for_at_least(data) -> None:
    exact = area(G2)
    part = f"buildings with more than {exact} m2"
    rec = rec_of(data, part, CONTEXT)
    greater = with_quantities(rec, part, Quantity(exact, "m2", ">", f"more than {exact} m2"))
    at_least = with_quantities(rec, part, Quantity(exact, "m2", ">=", f"more than {exact} m2"))
    out = measures.selection(rec.extract, rec.q, greater, part, words())[0].sentence
    assert G2 not in out
    kept = measures.selection(rec.extract, rec.q, at_least, part, words())[0].sentence
    assert G2 in kept


def test_a_combined_area_exactly_at_the_cap_is_inside_for_at_most_and_outside_for_under(data) -> None:
    cap = math.fsum([area(G2), area(G3)])
    part = "Which two buildings together stay at most CAP?"
    rec = rec_of(data, part, CONTEXT)
    for op, inside in (("<=", True), ("<", False)):
        p = with_quantities(rec, part, Quantity(cap, "m2", op, "at most CAP"))
        first = measures.pair_cap(rec.extract, rec.q, p, part, words())[0].sentence
        assert (f"{G2} (" in first and f"{G3} (" in first and "not exceeding" in first) is inside


def test_a_count_exactly_n_is_out_for_more_than_n_and_in_for_at_least_n(data) -> None:
    assert said(data, "selection", "Which buildings have more than 3 address links?")[0] == (
        f"1 building meets more than 3 address links: {G3}.")
    assert said(data, "selection", "Which buildings have at least 3 address links?")[0] == (
        f"2 buildings meet at least 3 address links: {G1}, {G3}.")
    assert said(data, "selection", "Which buildings have at most 3 address links?")[0] == (
        f"4 buildings meet at most 3 address links: {G5}, {G4}, {G1}, {G2}.")


# a cap with a group size, a length quantity, and two anchors


@pytest.mark.parametrize("part", [
    "With a cap of 7,500 m², name the two buildings that fit together.", "Name two buildings that, taken together, come to no more than 900 m².",
    "Give the pair not exceeding 900 m² in combined area.", "List the pair whose joint area is at most 7,500 m².",
])
def test_an_area_with_an_at_most_comparator_and_a_group_size_is_a_selection_of_the_best_group(data, part: str) -> None:
    rec = rec_of(data, part, CONTEXT)
    assert rec.sure_kinds(part)[0] == "selection"
    first = rec.facts_for("selection", part, None, 8)[0].sentence
    assert first.startswith("No pair stays within the cap of ")


def test_the_best_group_of_three_under_a_comma_written_cap_is_the_first_fact(data) -> None:
    cap = int(area(G1) + area(G2) + area(G3)) + 1
    part = f"Exactly 3 buildings capped at {cap:,} m² together?"
    rec = rec_of(data, part, CONTEXT)
    assert rec.sure_kinds(part)[0] == "selection"
    assert rec.facts_for("selection", part, None, 8)[0].sentence.startswith(
        f"Highest-area group of three not exceeding {cap} m²: {G1} (")


def test_a_length_quantity_with_a_building_is_the_entity_that_chooses_distances_and_leads_with_the_radius(data) -> None:
    ranked = sorted((marker_distance(G1, other), other) for other in (G2, G3, G4, G5))
    radius = int((ranked[0][0] + ranked[1][0]) / 2)
    part = f"Markers {radius} m from {G1}?"
    rec = rec_of(data, part, CONTEXT)
    assert rec.sure_kinds(part) == ["distances"]
    assert rec.facts_for("distances", part, None, 8)[0].sentence == (
        f"1 other marker lies within {radius} m of the marker of {G1} (inclusive): {ranked[0][1]} "
        f"({ranked[0][0]:.2f} m); the next one, {ranked[1][1]} ({ranked[1][0]:.2f} m), is outside.")


def test_a_marker_exactly_at_the_radius_is_inside_when_no_cue_word_is_written(data) -> None:
    nearest = min((marker_distance(G1, other), other) for other in (G2, G3, G4, G5))
    part = f"R m from {G1}?"
    rec = rec_of(data, part, CONTEXT)
    exact = with_quantities(rec, part, Quantity(nearest[0], "m", None, "R m"))
    from genai_skopje.georeg.kinds import _distances
    got = _distances(rec.extract, rec.q, exact, part, words())[0].sentence
    assert got.startswith(f"1 other marker lies within {nearest[0]:.10g} m of the marker of {G1} (inclusive): ")


def three_facts(data, part: str) -> list[str]:
    return [item.sentence for item in rec_of(data, part, CONTEXT).facts_for("distances", part, None, 8)]


def test_two_anchors_always_give_the_marker_distance_the_gap_and_the_overlap(data) -> None:
    got = three_facts(data, f"{G1} and {G3}?")
    assert [item.split(" of ")[0].split(" between")[0] for item in got] == [
        "The markers", "Minimum edge-to-edge distance", "The footprints"]
    assert all(G1 in item and G3 in item for item in got)
    by_address = three_facts(data, f"{G2} and 3 Rue Inventee?")
    assert len(by_address) == 3 and all(G2 in item and G3 in item for item in by_address)


def test_the_quantity_words_of_the_part_order_the_pair_the_gap_and_the_overlap(data) -> None:
    def firsts(part: str) -> str:
        return three_facts(data, part)[0]
    assert firsts(f"Straight-line distance between {G1} and {G3}?").startswith("The markers of")
    assert firsts(f"Do {G1} and {G3} overlap?").startswith("The footprints of")
    assert firsts(f"The gap of {G1} and {G3}?").startswith("Minimum edge-to-edge distance")
    # Both words written: the one written first leads.
    assert firsts(f"The overlap or the gap of {G1} and {G3}?").startswith("The footprints of")
    assert firsts(f"The gap or the overlap of {G1} and {G3}?").startswith("Minimum edge-to-edge distance")


def test_pair_distance_and_single_geometry_metric_combine_in_first_fact(data) -> None:
    dist = f"{marker_distance(G1, G2):.2f}"
    gap = f"{shape_gap(S[G1][1], S[G2][1]):.2f}"
    over = f"{overlap_area(S[G1][1], S[G3][1]):.2f}"
    part_gap = f"Check {G1} against {G2}: report both separation distance and clearance gap."
    fg = rec_of(data, part_gap, CONTEXT).facts_for("distances", part_gap, None, 8)
    assert dist in fg[0].sentence and gap in fg[0].sentence
    assert fg[0].keys == (dist, gap)
    part_over = f"For {G1} paired with {G3}, compute point separation distance plus polygon intersect area."
    fo = rec_of(data, part_over, CONTEXT).facts_for("distances", part_over, None, 8)
    dist13 = f"{marker_distance(G1, G3):.2f}"
    assert dist13 in fo[0].sentence and over in fo[0].sentence
    assert fo[0].keys == (dist13, over)


# bounded work


def test_a_pair_above_the_vertex_cap_has_no_gap_or_overlap_but_keeps_the_marker_distance(data, monkeypatch) -> None:
    from genai_skopje.georeg import provider
    part = f"Measure distance between {G1} and {G3}, including any gap or overlap."
    assert len(rec_of(data, part, CONTEXT).facts_for("distances", part, None, 8)) == 3
    real = words()
    monkeypatch.setattr(provider, "words", lambda: replace(real, max_pair_vertices=8))
    got = [item.sentence for item in rec_of(data, part, CONTEXT).facts_for("distances", part, None, 8)]
    assert len(got) == 1 and got[0].startswith(f"The markers of {G1} and {G3} are ")


def test_a_file_above_the_byte_cap_is_too_big(data, monkeypatch) -> None:
    from genai_skopje.families.provider import NotRecognized
    from genai_skopje.georeg import provider
    real = words()
    monkeypatch.setattr(provider, "words", lambda: replace(real, max_file_bytes=100))
    with pytest.raises(NotRecognized) as error:
        rec_of(data)
    assert error.value.code == "too_big"
