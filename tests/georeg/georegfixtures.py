"""A tiny invented geographic building-register extract for the tests: six buildings with invented ids, streets, sources, versions and
timestamps, written as a records file, a details file with plots, a GeoJSON view, a collection object and a guide.
No value of any real extract or question is used."""

import hashlib
import json
from pathlib import Path

from genai_skopje.answering.config import RunSettings, load_run_settings
from genai_skopje.dataset import Question, Source

IDS = [f"TESTBLDG000{n}" for n in range(1, 7)]
SQUARE = {"type": "Polygon", "coordinates": [[[5.0, 45.0], [5.001, 45.0], [5.001, 45.001], [5.0, 45.001], [5.0, 45.0]]]}
GUIDE_TEXT = ("Reading guide for the test extract.\n"
              "The status field records the lifecycle stage of a building. It is not a legal statement.\n"
              "A building with ownership data may be listed twice, so ownership cannot be read from the file.\n"
              "Parcels are given with a cover ratio.\n")


def address(ident, ban, source, number, rep, street, zipcode="99001"):
    return {"id": ident, "ban_id": ban, "source": source, "street_number": number, "street_rep": rep,
            "street": street, "city_name": "Testville", "city_zipcode": zipcode, "city_insee_code": "99100"}


def ext(ident, source, year, version):
    return {"id": ident, "source": source, "created_at": f"{year}-05-04T10:00:00.000000+00:00",
            "source_version": version}


def buildings() -> list[dict]:
    rows = []
    spec = [
        ([address("ADDR-A1", "BAN1", "srcalpha", "12", None, "Rue des Ormes"),
          address("ADDR-A2", None, "srcbeta", "12", "ter", "Rue des Ormes")],
         [ext("X-1", "Topo Alpha", 2031, "v7"), ext("Y-1", "Reg Beta", 2032, "v2")],
         [{"id": "PLOT-A", "bdg_cover_ratio": 0.6}, {"id": "PLOT-B", "bdg_cover_ratio": 0.3}], SQUARE),
        ([address("ADDR-A1b", "BAN2", "srcalpha", "12", None, "Rue des Ormes")],
         [ext("X-2", "Topo Alpha", 2030, "v3"), ext("Y-2", "Reg Beta", 2030, "v3")],
         [{"id": "PLOT-C", "bdg_cover_ratio": 1.0}], SQUARE),
        ([], [ext("X-3", "Topo Alpha", 2033, "v1")], [], {"type": "Point", "coordinates": [5.5, 45.5]}),
        ([address("ADDR-C1", "BAN3", "srcalpha", "4", None, "Allée des Cerisiers", "99002"),
          address("ADDR-C2", "BAN4", "srcalpha", "6", "bis", "Allée des Cerisiers", "99002"),
          address("ADDR-C3", "BAN5", "srcbeta", "8", None, "Allée des Cerisiers", "99002")],
         [ext("Y-4", "Reg Beta", 2031, "v9")], [{"id": "PLOT-D", "bdg_cover_ratio": 0.25}],
         {"type": "MultiPolygon", "coordinates": [SQUARE["coordinates"]]}),
        ([address("ADDR-D1", "BAN6", "srcbeta", "1", None, "Chemin du Lac", " ")], [], [], SQUARE),
        ([address("ADDR-E1", None, "srcalpha", "2", None, "Chemin du Lac", "99003"),
          address("ADDR-A1", "BAN1", "srcalpha", "12", None, "Rue des Ormes")],
         [ext("X-6", "Topo Alpha", 2031, "v7")], [{"id": "PLOT-A", "bdg_cover_ratio": 0.1}], SQUARE),
    ]
    for number, (addrs, exts, plots, shape) in enumerate(spec):
        rows.append({"rnb_id": IDS[number], "status": "constructed" if number % 2 == 0 else "demolished",
                     "is_active": number % 2 == 0,
                     "point": {"type": "Point", "coordinates": [5.0 + number / 100, 45.10 + number / 1000]},
                     "shape": shape, "addresses": addrs, "ext_ids": exts, "validated_by": [],
                     "plots": plots})
    return rows


def write(data_dir: Path, source_id: str, name: str, raw: bytes) -> Source:
    path = data_dir / "sources" / f"{source_id}__{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return Source(source_id, f"sources/{source_id}__{name}", "test", name, "pub", "CC0", len(raw),
                  hashlib.sha256(raw).hexdigest())


def js(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode()


def extract_sources(data_dir: Path, *, details: bool = True, features: bool = True, collection: bool = True,
                    guide: bool = True) -> dict[str, Source]:
    """The sources of the invented extract by source id."""
    rows = buildings()
    plain = [{k: v for k, v in row.items() if k != "plots"} for row in rows]
    out = {"S1": write(data_dir, "S1", "Test_Records.json", js(plain))}
    if details:
        out["S2"] = write(data_dir, "S2", "Test_BuildingDetails.json", js(rows[::-1]))
    if features:
        feats = [{"type": "Feature", "id": row["rnb_id"], "geometry": row["shape"],
                  "properties": {k: v for k, v in plain[n].items() if k not in ("rnb_id", "shape")}}
                 for n, row in enumerate(rows)]
        out["S3"] = write(data_dir, "S3", "Test_Buildings.geojson",
                          js({"type": "FeatureCollection", "features": feats}))
    if collection:
        out["S4"] = write(data_dir, "S4", "Test_Collection.json", js({
            "issued_by": "Example Register", "area_scope": {"label": "Testville", "code": "99100"},
            "drawn_at_random": False, "area_fully_covered": True, "more_pages_exist": False,
            "licence": "Open licence"}))
    if guide:
        out["S5"] = write(data_dir, "S5", "Test_SourceGuide.txt", GUIDE_TEXT.encode())
    return out


def question(sources: dict[str, Source], text: str = "Tell me about the extract.", context: str = "") -> Question:
    return Question("q1", "case", "domain", text, context, tuple(sources))


def settings(**answering: object) -> RunSettings:
    from dataclasses import replace
    base = load_run_settings(None, {"endpoint": "http://127.0.0.1:11434", "name": "m:3b", "digest": "d" * 64,
                                    "runtime_version": "0.9.1", "retry_wait_seconds": 0})
    return replace(base, answering=replace(base.answering, **answering))


def sources_of(data_dir: Path, rows: list[dict], guide: str | None = None) -> dict[str, Source]:
    """The sources of an extract made of the given building rows (a records file, a details file with the plots and
    optionally a guide)."""
    plain = [{k: v for k, v in row.items() if k != "plots"} for row in rows]
    out = {"S1": write(data_dir, "S1", "Geo_Records.json", js(plain)),
           "S2": write(data_dir, "S2", "Geo_BuildingDetails.json", js(rows))}
    if guide is not None:
        out["S5"] = write(data_dir, "S5", "Geo_SourceGuide.txt", guide.encode())
    return out


def by_function(rec, name: str, part: str, limit: int = 8) -> list[str]:
    """The sentences of one function of the family (a helper behind a kind) for a part, without the kind's merging."""
    from genai_skopje.georeg import facts, measures
    from genai_skopje.georeg.words import words
    function = getattr(facts, name, None) or getattr(measures, name)
    return [item.sentence for item in function(rec.extract, rec.q, rec._part(part), part, words())[:limit]]
