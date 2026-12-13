"""A hit is cited by a key only when its reader can find that key again: every Key that retrieve() gives passes
evidence_problem (review round 1 of package V1, 15.11.2026)."""

import io
import json
import sqlite3
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question, load_manifest
from genai_skopje.locators import Key, evidence_problem
from genai_skopje.retrieval.rank import retrieve
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.tools.config import load_tool_settings
from retrievalfixtures import DEFAULTS, data_folder

READERS = load_reader_settings()
TOOLS = load_tool_settings()
TREES = b"reference,remark\nTPO451,plain\nTPO452,plain\nTPO453,plain\n"
SPACED = b"reference,remark\n TPO453 ,x\nTPO454,y\n"
CITY = json.dumps({"type": "CityJSON", "version": "2.0", "vertices": [],
                   "CityObjects": {"B1": {"type": "Building"}, "B2": {"type": "Building"}}}).encode()
PERMITS = json.dumps({"permits": [{"ref": "P1"}, {"ref": "P2"}], "other": [{"ref": "Q1"}]}).encode()
RECORDS = json.dumps([{"ref": "P1", "kind": "a"}, {"ref": "P2", "kind": "b"}]).encode()
ZONES = json.dumps({"type": "FeatureCollection", "features": [
    {"type": "Feature", "id": n, "properties": {"reference": f"1912/A{n}"}, "geometry": None}
    for n in (1, 2)]}).encode()
GML_TREES = (
    '<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" xmlns:gml="http://www.opengis.net/gml/3.2" '
    'xmlns:app="urn:parks"><gml:featureMember><app:Tree gml:id="T1"><app:reference>TPO91</app:reference>'
    '</app:Tree></gml:featureMember><gml:featureMember><app:Tree gml:id="T2"><app:reference>TPO92</app:reference>'
    '</app:Tree></gml:featureMember></wfs:FeatureCollection>'
).encode()


def _sqlite_bytes(setup_fn, *, gpkg: bool = False) -> bytes:
    conn = sqlite3.connect(":memory:")
    setup_fn(conn)
    data = bytearray(conn.serialize())
    conn.close()
    if gpkg:
        data[68:72] = b"GPKG"
    return bytes(data)


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in entries.items():
            archive.writestr(name, raw)
    return buf.getvalue()


SQLITE_STOPS = _sqlite_bytes(lambda c: (
    c.execute("CREATE TABLE stops(code TEXT, elev)"),
    c.execute("INSERT INTO stops VALUES ('S1', 12.0), ('S2', 'N/A')"),
))
GPKG_PARKS = _sqlite_bytes(lambda c: (
    c.execute("CREATE TABLE gpkg_contents(table_name TEXT, data_type TEXT)"),
    c.execute("INSERT INTO gpkg_contents VALUES ('trees', 'features')"),
    c.execute("CREATE TABLE trees(reference TEXT, name TEXT)"),
    c.execute("INSERT INTO trees VALUES ('TPO71', 'Oak'), ('TPO72', 'Elm')"),
), gpkg=True)
IFC_HALL = (
    "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
    "DATA;\n"
    "#1=IFCWALL('0WallA',$,'North Wall',$,$,$,$,'W-10');\n"
    "#2=IFCWALL('0WallB',$,'South Wall',$,$,$,$,'W-20');\n"
    "ENDSEC;\nEND-ISO-10303-21;\n"
).encode()
ZIP_PACK = _zip_bytes({"trees.csv": TREES})

FILES = {"SRC_t": ("trees.csv", TREES), "SRC_s": ("spaced.csv", SPACED), "SRC_c": ("city.json", CITY),
         "SRC_p": ("permits.json", PERMITS), "SRC_r": ("records.json", RECORDS), "SRC_z": ("zones.geojson", ZONES),
         "SRC_m": ("trees.gml", GML_TREES),
         "SRC_sq": ("stops.sqlite", SQLITE_STOPS), "SRC_gp": ("parks.gpkg", GPKG_PARKS),
         "SRC_if": ("hall.ifc", IFC_HALL), "SRC_zp": ("pack.zip", ZIP_PACK),
         # Plain JSON in files named .geojson: the reader is chosen by the suffix, the content is no GeoJSON.
         "SRC_g": ("plain.geojson", PERMITS), "SRC_o": ("one.geojson", RECORDS)}


def top(data: Path, text: str, source_id: str, readers=READERS) -> str:
    question = Question("q1", "case", "domain", text, "", (source_id,))
    with IndexStore(data, readers, DEFAULTS, None, TOOLS) as store:
        return retrieve(question, load_manifest(data), data, store=store, settings=DEFAULTS).hits[0].citation


@pytest.mark.parametrize("source_id, text, citation", [
    ("SRC_t", "When was TPO453 planted?", "trees.csv, reference=TPO453"),
    ("SRC_s", "When was TPO453 planted?", "spaced.csv, row 1"),
    ("SRC_c", "What is B2?", "city.json, /CityObjects/B2"),
    ("SRC_p", "Which permit is P2?", "permits.json, /permits/1"),
    ("SRC_r", "Which permit is P2?", "records.json, ref=P2"),
    ("SRC_z", "Status of 1912/A2?", "zones.geojson, properties.reference=1912/A2"),
    ("SRC_m", "Where is TPO92?", "trees.gml, reference=TPO92"),
    ("SRC_sq", "Where is S2?", "stops.sqlite, stops.code=S2"),
    ("SRC_sq", "Elevation 12.0?", "stops.sqlite, stops.elev=12.0"),
    ("SRC_gp", "Where is TPO72?", "parks.gpkg, trees.reference=TPO72"),
    ("SRC_if", "Where is W-20?", "hall.ifc, Tag=W-20"),
    ("SRC_zp", "When was TPO453 planted?", 'pack.zip, member "trees.csv", row 3'),
    ("SRC_g", "Which permit is P2?", "plain.geojson, /permits/1"),
    ("SRC_o", "Which permit is P2?", "one.geojson, ref=P2"),
], ids=["table", "spaced-value", "cityjson", "two-arrays", "one-array", "geojson", "gml",
        "sqlite", "sqlite-float", "gpkg", "ifc", "zip-member-no-key",
        "json-as-geojson-two-arrays", "json-as-geojson-one-array"])
def test_a_key_is_given_only_where_its_reader_resolves_it(tmp_path: Path, source_id: str, text: str,
                                                          citation: str) -> None:
    assert top(data_folder(tmp_path, FILES), text, source_id) == citation


def test_a_json_file_too_large_to_read_whole_is_cited_by_its_place(tmp_path: Path) -> None:
    data = data_folder(tmp_path, FILES)

    assert top(data, "Status of 1912/A2?", "SRC_z", replace(READERS, max_json_bytes=50)) == "zones.geojson, feature 2"


def test_every_key_that_retrieve_gives_resolves(tmp_path: Path) -> None:
    data = data_folder(tmp_path, FILES)
    manifest = load_manifest(data)
    questions = ["When was TPO453 planted?", "What is B2?", "Which permit is P2 or P1 or Q1?", "Status of 1912/A1?",
                 "Which kind is a?", "TPO454 and TPO452", "Where is S2?", "Elevation 12.0?", "Where is TPO72?",
                 "Where is W-20?"]
    keys = []
    with IndexStore(data, READERS, DEFAULTS, None, TOOLS) as store:
        for n, text in enumerate(questions):
            question = Question(f"q{n}", "case", "domain", text, "", tuple(FILES))
            for hit in retrieve(question, manifest, data, store=store, settings=DEFAULTS).hits:
                if isinstance(hit.locator, Key):
                    keys.append(hit.citation)
                    assert evidence_problem(f"{hit.source_id} | {hit.citation} | a claim", manifest, data,
                                            READERS) is None, hit.citation

    assert len(keys) >= 8
