"""Invented data for the snapshots family: three yearly snapshots of one table (2031, 2033, 2035; the 2033 one also as a
GeoJSON file with other values), a wide table, GeoJSON files without geometry, and a document with the conventions. Every
name, year and value is made up for these tests."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from answering.answerfixtures import run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.snapshots.provider import SnapshotsProvider

HEADER = "Ref,Site,Band,Plan area m2,Carbon gCO2e score,Fuel MWh/m2/yr,Lighting MWh/m2/yr,Renewal,Zone code"
CSV_2031 = f"""{HEADER}
10,North Depot,B1,1000,50.5,100,200,20000,B2
11,Harbour Hall,C1,2000,60,50,50,20000,C1
12,Mill Court,D1,500,70,300,100,20000,D1
13,Quay Annex,A3,800,40,10,20,20000,A3
"""
CSV_2033 = f"""{HEADER}
10,North Depot,B2,1000,55,110,190,20500,B1
11,Harbour Hall,C1,2000,60,50,60,20500,
12,Mill Court,D1,500,70,300,100,20500,D1
14,Dock Shed,A1,9000,30,300,25,20500,A1
"""
CSV_2035 = f"""{HEADER}
99,North Depot,B2,1000,55,120,190,21000,B2
11,Harbour Hall,C1,2000,60,50,60,21000,C1
12,Mill Court,D2,500,70,300,100,21000,D2
14,Dock Shed,A1,9000,30,300,25,21000,A1
13,Quay Annex,A3,800,40,10,20,21000,A3
"""
WIDE = """,2031,2033
Mon,10,20
Tue,30,
Wed,50,70
Thu,50,70
Total,140,150
"""
WIDE_OTHER = """,2031,2033
Alpha,1,2
Beta,3,4
Gamma,5,6
"""
DOC = ("# Reading notes\n\nDay zero of the spreadsheet serials is 1970-01-01, so a serial is that date plus its day "
       "count.\n\nRound every figure to three decimals.\n")
DOC_DEFAULT = "# Notes\n\nNames are exact strings.\n"


def geojson(rows: list[dict], geometry: list[str], crs: bool = False) -> str:
    features = [{"type": "Feature", "properties": row, "geometry": json.loads(geo)} for row, geo in zip(rows, geometry)]
    document = {"type": "FeatureCollection", "name": "layer", "features": features}
    if crs:
        document["crs"] = {"type": "name", "properties": {"name": "local"}}
    return json.dumps(document)


def table_rows(text: str) -> list[dict]:
    lines = text.strip().splitlines()
    keys = lines[0].split(",")
    return [dict(zip(keys, line.split(","))) for line in lines[1:]]


GEO_2033 = geojson([{**row, "Lighting MWh/m2/yr": "777" if row["Site"] == "North Depot" else row["Lighting MWh/m2/yr"]}
                    for row in table_rows(CSV_2033)], ["null"] * 4)
GEO_PLAIN_A = geojson([{"label": "alpha"}, {"label": "beta"}, {"label": "gamma"}],
                      ['{"type": "Point", "coordinates": [1, 2]}', "null", '{"type": "Point", "coordinates": [3, 4]}'],
                      crs=True)
GEO_PLAIN_B = geojson([{"label": "alpha"}, {"label": "beta"}], ["null", "null"])


def make_source(data_dir: Path, source_id: str, original: str, text: str) -> Source:
    raw = text.encode("utf-8")
    name = f"sources/{source_id}__{original}"
    (data_dir / "sources").mkdir(parents=True, exist_ok=True)
    (data_dir / name).write_bytes(raw)
    return Source(source_id, name, "Test", original, "p", "l", len(raw), hashlib.sha256(raw).hexdigest())


def build(tmp_path: Path, files: dict[str, tuple[str, str]]) -> dict[str, Source]:
    """Sources by id from {id: (original file name, text)}."""
    return {sid: make_source(tmp_path, sid, original, text) for sid, (original, text) in files.items()}


FILES = {"S31": ("grid-2031.csv", CSV_2031), "S33": ("grid-2033.csv", CSV_2033), "S35": ("grid-2035.csv", CSV_2035),
         "G33": ("grid-2033.geojson", GEO_2033), "W": ("weekly.csv", WIDE), "X": ("other.csv", WIDE_OTHER),
         "D": ("rules.md", DOC), "GA": ("layer-2031.geojson", GEO_PLAIN_A), "GB": ("layer-2035.geojson", GEO_PLAIN_B),
         "D2": ("notes.txt", DOC_DEFAULT)}


def question(text: str, ids: tuple[str, ...]) -> Question:
    return Question("q1", "c1", "d", text, "Supplied snapshots.", ids)


def recognize(tmp_path: Path, text: str, ids: tuple[str, ...], files: dict | None = None):
    sources = build(tmp_path, files or FILES)
    settings = run_settings(family_snapshots=True)
    return SnapshotsProvider().recognize(question(text, ids), sources, tmp_path, (), settings), sources


def with_flag(settings, flag: bool):
    return replace(settings, answering=replace(settings.answering, family_snapshots=flag))
