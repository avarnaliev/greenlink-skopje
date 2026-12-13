"""Invented files of a point ledger for the tests of the family `geocat`: a ledger and a census of points, an outline
drawing (polygons), a solid parts view (polygons with Z), a hits XML, a catalogue JSON and a reading guide. Every name,
id and value here is made up for the tests. The projected CRS is found through the verified table by its official
name, never written as a code."""

import copy
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from answering.answerfixtures import run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.geocat.geometry import CRS_TABLE
from genai_skopje.geocat.geometry import layers_crs_ok, to_lv95
from genai_skopje.geocat.provider import GeocatProvider
from genai_skopje.retrieval.guides import Guide

PROJECTED = next(code for code, entry in CRS_TABLE.items() if entry.name == "CH1903+ / LV95")
GEOGRAPHIC = next(code for code, entry in CRS_TABLE.items()
                  if entry.kind == "geographic" and layers_crs_ok([code]))
LON0, LAT = 7.44, 46.95
STEP = 0.0001
CONTEXT = f"Planar measures in {PROJECTED}."
GUIDE = ("# Reading guide\n"
         "Do not fill an empty value with zero.\n"
         "The outline drawing is a CAD export; do not drop a defective polygon without saying so.\n")
CATALOGUE = {"result": {"title": "Example listing", "name": "example-listing",
                        "notes": "This made-up listing is kept by the staff of the example office and every entry was "
                                 "checked with a pelorix gauge during the invented survey.",
                        "dateLastUpdated": "2025-03-01", "updateInterval": "quarterly"}}
HITS_COUNT = 90
HITS = ('<?xml version="1.0"?><wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
        f'numberOfFeatures="{HITS_COUNT}" xsi:schemaLocation="http://www.opengis.net/wfs/2.0 '
        'https://example.org/wfs?SERVICE=WFS&amp;REQUEST=GetFeature&amp;TYPENAME=ns:parts_example"/>')
SPECIES = {"Fictusia": "brevis", "Nemora": "alta", "Zorbia": "tarda"}
LEDGER_ROWS = 30
FIRST_YEAR = 1995


def point(i: int) -> dict:
    return {"type": "Point", "coordinates": [LON0 + STEP * i, LAT]}


def projected(i: int) -> tuple[float, float]:
    return to_lv95(LON0 + STEP * i, LAT)


def genus_of(i: int) -> str:
    return "Fictusia" if i % 3 == 2 or i == 4 else "Nemora" if i % 3 == 0 else "Zorbia"


def ledger(n: int = LEDGER_ROWS) -> dict:
    """Record i has the year 1995 + i (none when i is a multiple of 10), tree number QX-(100 + i)."""
    features = []
    for i in range(1, n + 1):
        genus = genus_of(i)
        props = {"row_no": i, "tree_no": f"QX-{100 + i}", "plant_year": None if i % 10 == 0 else FIRST_YEAR + i,
                 "genus_lat": genus, "name_lat": f"{genus} {SPECIES[genus]}",
                 "street": "Example Lane 7" if i <= 12 else "Sample Road 3",
                 "kind_a": "V" if i % 2 == 0 else "W",
                 "status_b": ("V (A)" if i in (2, 4, 6) else "V") if i % 2 == 0 else "W",
                 "quality": "good" if i % 4 else "fair", "district": "North" if i < 20 else "South",
                 "height_m": 5.0 + i / 2, "geom_extra": None, "stamp": 201903041015}
        features.append({"type": "Feature", "properties": props, "geometry": point(i)})
    return {"type": "FeatureCollection", "features": features}


def census_ids() -> list[tuple[str, str]]:
    """15 ids REG_QX-111..125 (in the ledger), 5 ids REG_QX-201..205 (not in it) and 15 ids LID_QX-221..235."""
    return ([(f"REG_QX-{110 + i}", "REG_") for i in range(1, 16)] + [(f"REG_QX-{200 + i}", "REG_") for i in range(1, 6)]
            + [(f"LID_QX-{220 + i}", "LID_") for i in range(1, 16)])


def census() -> dict:
    features = []
    for n, (ident, prefix) in enumerate(census_ids(), start=1):
        x, y = projected(n)
        features.append({"type": "Feature", "properties": {
            "row_no": n, "inv_id": ident, "lot_uuid": f"u-{n:04d}" if prefix == "LID_" else None,
            "origin": "survey" if prefix == "REG_" else "laser", "genus_lat": "Zorbia" if n % 2 else "Fictusia",
            "plant_year": 2000 + n if prefix == "REG_" else None, "x": round(x, 2), "y": round(y, 2),
            "note_x": None if n <= 8 else "checked"}, "geometry": point(n)})
    return {"type": "FeatureCollection", "features": features}


def ring(lon: float, lat: float, dx: float, dy: float, z: tuple[float, float] | None = None) -> list:
    pts = [(lon, lat), (lon + dx, lat), (lon + dx, lat + dy), (lon, lat + dy), (lon, lat)]
    return [[a, b] if z is None else [a, b, z[k % 2]] for k, (a, b) in enumerate(pts)]


def drawing() -> dict:
    def feature(ident: str, geometry: dict) -> dict:
        return {"type": "Feature", "properties": {"tree_no": ident, "layer": "outline"}, "geometry": geometry}
    bowtie = [[LON0, LAT], [LON0 + STEP, LAT + STEP], [LON0 + STEP, LAT], [LON0, LAT + STEP], [LON0, LAT]]
    return {"type": "FeatureCollection", "features": [
        feature("QX-101", {"type": "Polygon", "coordinates": [ring(LON0, LAT, STEP, STEP)]}),
        feature("QX-102", {"type": "Polygon", "coordinates": [ring(LON0 + 0.001, LAT, STEP / 2, STEP / 2)]}),
        feature("QX-103", {"type": "Polygon", "coordinates": [ring(LON0 + 0.002, LAT, STEP * 2, STEP)]}),
        feature("QX-104", {"type": "Polygon", "coordinates": [bowtie]})]}


def parts() -> dict:
    def feature(ident: str, part: str, z0: float, z1: float, dx: float = STEP) -> dict:
        return {"type": "Feature", "properties": {"tree_no": ident, "part_name": part, "height_total": z1},
                "geometry": {"type": "Polygon", "coordinates": [ring(LON0, LAT + 0.01, dx, dx, (z0, z1))]}}
    return {"type": "FeatureCollection", "features": [
        feature("QX-101", "Stem", 0.0, 3.0), feature("QX-101", "Canopy", 3.0, 9.5),
        feature("QX-102", "Canopy", 2.0, 7.25)]}


def documents() -> dict[str, tuple[str, str | dict]]:
    """name of the file -> (source id, content as dict (JSON) or text)."""
    return {"Ledger_Points.geojson": ("S_reg", ledger()), "Census_Points.geojson": ("S_inv", census()),
            "Outline_Drawing.geojson": ("S_outline", drawing()), "Parts_Solid_View.geojson": ("S_parts", parts()),
            "Parts_Count.xml": ("S_hits", HITS), "Listing_Catalogue.json": ("S_cat", copy.deepcopy(CATALOGUE)),
            "SourceGuide.txt": ("S_guide", GUIDE)}


def build(tmp_path: Path, mutate: Callable[[dict], None] | None = None, question: str = "How many records does the ledger file hold?",
          context: str = CONTEXT, only: tuple[str, ...] | None = None, rename: dict | None = None):
    """Writes the files into tmp_path/sources and returns (question, sources, data_dir, guides, settings)."""
    docs = documents()
    if mutate:
        mutate({name: content for name, (_, content) in docs.items()})
    (tmp_path / "sources").mkdir(parents=True, exist_ok=True)
    sources, ids = {}, []
    for name, (source_id, content) in docs.items():
        if only is not None and source_id not in only:
            continue
        data = (content if isinstance(content, str) else json.dumps(content)).encode("utf-8")
        relative = f"sources/{source_id}__{name}"
        (tmp_path / relative).write_bytes(data)
        sources[source_id] = Source(source_id, relative, "Test", (rename or {}).get(name, name), "city", "CC BY 4.0",
                                    len(data), hashlib.sha256(data).hexdigest())
        ids.append(source_id)
    q = Question("q1", "case", "urban_greenery", question, context, tuple(ids))
    guides = [Guide("S_guide", "SourceGuide.txt", True, ())] if "S_guide" in sources else []
    return q, sources, tmp_path, guides, run_settings("http://127.0.0.1:9", family_geocat=True)


def recognized(tmp_path: Path, question: str = "How many records does the ledger file hold?", mutate=None, context: str = CONTEXT, only=None,
               rename=None):
    q, sources, data, guides, settings = build(tmp_path, mutate, question, context, only, rename)
    return GeocatProvider().recognize(q, sources, data, guides, settings)


def facts(rec, kind: str, part: str, limit: int = 8):
    return rec.facts_for(kind, part, None, limit)


def first(rec, kind: str, part: str, limit: int = 8):
    found = facts(rec, kind, part, limit)
    return found[0] if found else None


def sentences(rec, kind: str, part: str, limit: int = 8) -> list[str]:
    return [f.sentence for f in facts(rec, kind, part, limit)]


def with_ledger(change):
    def mutate(docs):
        change(docs["Ledger_Points.geojson"]["features"])
    return mutate


def with_census(change):
    def mutate(docs):
        change(docs["Census_Points.geojson"]["features"])
    return mutate
