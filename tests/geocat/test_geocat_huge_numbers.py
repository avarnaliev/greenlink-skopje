"""Damaged numbers (an integer far outside the range of a float) must never cross the boundary of the family `geocat`."""

import pytest

from genai_skopje.families.provider import NotRecognized
from geocatfixtures import GEOGRAPHIC, build
from genai_skopje.geocat.provider import GeocatProvider

ASK = "How many records does the ledger file hold, and what is the distance to QX-110 within 20 m?"
HUGE = 10 ** 400


def _ledger_point(docs) -> None:
    docs["Ledger_Points.geojson"]["features"][3]["geometry"]["coordinates"][0] = HUGE


def _ledger_all_points(docs) -> None:
    for feature in docs["Ledger_Points.geojson"]["features"]:
        feature["geometry"]["coordinates"] = [HUGE, -HUGE]


def _ledger_bbox(docs) -> None:
    docs["Ledger_Points.geojson"]["bbox"] = [HUGE, 46.0, HUGE + 1, 47.0]


def _ledger_bbox_declared_crs(docs) -> None:
    docs["Ledger_Points.geojson"]["crs"] = {"type": "name", "properties": {"name": GEOGRAPHIC}}
    docs["Ledger_Points.geojson"]["bbox"] = [-HUGE, -HUGE, HUGE, HUGE]


def _census_point(docs) -> None:
    docs["Census_Points.geojson"]["features"][2]["geometry"]["coordinates"] = [HUGE, 46.95]


def _census_property(docs) -> None:
    docs["Census_Points.geojson"]["features"][2]["properties"]["x"] = HUGE


def _outline_ring(docs) -> None:
    docs["Outline_Drawing.geojson"]["features"][0]["geometry"]["coordinates"][0][1][0] = HUGE


def _parts_z(docs) -> None:
    docs["Parts_Solid_View.geojson"]["features"][0]["geometry"]["coordinates"][0][0][2] = HUGE


CASES = [_ledger_point, _ledger_all_points, _ledger_bbox, _ledger_bbox_declared_crs, _census_point,
         _census_property, _outline_ring, _parts_z]


@pytest.mark.parametrize("mutate", CASES, ids=lambda f: f.__name__)
def test_an_integer_outside_the_float_range_never_escapes_the_provider(tmp_path, mutate) -> None:
    q, sources, data, guides, settings = build(tmp_path, mutate, ASK)
    try:
        rec = GeocatProvider().recognize(q, sources, data, guides, settings)
    except NotRecognized:
        return
    for kind in rec.kinds():
        for part in (ASK, "Which of QX-101 and QX-103 has the larger area?", "Look at row_no 3 in each file."):
            assert isinstance(rec.facts_for(kind.id, part, None, 8), (list, tuple))
