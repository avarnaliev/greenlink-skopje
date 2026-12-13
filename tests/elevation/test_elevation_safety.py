"""Safety, boundary, malformed-input, ReDoS, CRS-mismatch, LAZ-rejection, and off=identical tests for elevation."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.dataset import Question
from genai_skopje.elevation import load as elev_load
from genai_skopje.elevation.entities import extract_params, requires_laz_points
from genai_skopje.elevation.kinds import fmt_round, sure_kinds
from genai_skopje.elevation.load import (
    _ADMISSIBLE_RE,
    DocLine,
    _parse_docs_conventions,
    _wkt_outer_epsg,
    _wkt_outer_unit,
    load_packet,
    parse_wkt_crs,
    safe_decimal,
    safe_int,
    wkt_compound_info,
)
from genai_skopje.elevation.provider import ElevationProvider
from genai_skopje.families.provider import NotRecognized

from elevation.elevationfixtures import make_source, write_geojson_zones, write_geotiff, write_las_file


def _settings_on():
    base = load_run_settings()
    return replace(base, answering=replace(base.answering, family_elevation=True))


def test_laz_points_required_rejections(tmp_path):
    """Compressed-LAZ per-point queries must raise NotRecognized('laz_points_required')."""
    write_las_file(tmp_path / "scan.laz", compressed=True)
    write_geojson_zones(tmp_path / "zones.geojson", "EPSG:32634", [{
        "type": "Feature", "id": "z1", "properties": {"name": "Cedar ridge"},
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
    }])
    sources = {
        "S_LAZ": make_source(tmp_path, "scan.laz", "S_LAZ"),
        "S_GEO": make_source(tmp_path, "zones.geojson", "S_GEO"),
    }
    prov = ElevationProvider()
    settings = _settings_on()
    queries = [
        "How many points carry class 5 in this archive?",
        "What percentage of all returns are last returns?",
        "Exclude noise entries and report the median height.",
        "Which classification code appears most frequently?",
        "Find the mean Z of point records falling inside Cedar ridge.",
        "Sum all records labeled 14 and code 28.",
    ]
    for qtext in queries:
        q = Question("q1", "c1", "terrain", qtext, "", ("S_LAZ", "S_GEO"))
        with pytest.raises(NotRecognized) as exc_info:
            prov.recognize(q, sources, tmp_path, (), settings)
        assert exc_info.value.code == "laz_points_required", f"failed on: {qtext}"


def test_a1_single_general_word_never_determines_kind(tmp_path):
    """A1.1: Single general words ('when', 'reference', 'unit', 'grid', 'published') must never force a kind."""
    write_las_file(tmp_path / "scan.laz", points_count=2500, returns=(2000, 500),
                   bounds=(0, 0, 0, 20, 20, 45), creation_year=2024, creation_day=100, compressed=True)
    write_geotiff(tmp_path / "dsm.tif", [[12.0, 14.0], [10.0, 15.0]], origin_x=0.0, origin_y=4.0,
                  pixel_x=2.0, pixel_y=2.0, epsg=32634, nodata=-9999.0)
    write_geotiff(tmp_path / "dtm.tif", [[10.0, 10.0], [10.0, 10.0]], origin_x=0.0, origin_y=4.0,
                  pixel_x=2.0, pixel_y=2.0, epsg=32634, nodata=-9999.0)
    (tmp_path / "meta.json").write_text(
        json.dumps({"collection_start": "2024-04-01", "collection_end": "2024-04-10", "publication_date": "2024-06-01"}),
        encoding="utf-8",
    )
    sources = {
        "LAZ": make_source(tmp_path, "scan.laz", "LAZ"),
        "DSM": make_source(tmp_path, "dsm.tif", "DSM"),
        "DTM": make_source(tmp_path, "dtm.tif", "DTM"),
        "META": make_source(tmp_path, "meta.json", "META"),
    }
    prov = ElevationProvider()
    settings = _settings_on()
    sids = tuple(sources.keys())

    # None of these should route to survey_dates, crs_units, or grid_diff!
    non_matching = [
        "When was the bridge built?",
        "When did the inspector visit the site?",
        "When was the highest point recorded?",
        "When filtering invalid entries, what is the average elevation?",
        "What is the publication title?",
        "For reference, how many structures stand here?",
        "What is the price per unit?",
        "How many trees appear on the grid?",
        "What date did the road open?",
    ]
    for qtext in non_matching:
        q = Question("q-a11", "c", "terrain", qtext, "Threshold >= 3 m.", sids)
        with pytest.raises(NotRecognized):
            prov.recognize(q, sources, tmp_path, (), settings)

    # Genuine date question (interrogative 'when was' + survey lifecycle event) IS recognized as survey_dates.
    q_ok = Question("q-date-ok", "c", "terrain", "When was the campaign acquired?", "", sids)
    rec = prov.recognize(q_ok, sources, tmp_path, (), settings)
    assert rec is not None
    assert rec.sure_kinds(q_ok.question) == ["survey_dates"]


def test_a1_no_fallback_fact_and_reject_ununderstood_cloud_qualifiers(tmp_path):
    """A1.2: Point-cloud parts with ununderstood qualifiers or unsupported asks must raise NotRecognized (no total-count fallback)."""
    # Test on BOTH compressed .laz and uncompressed .las so rejection cannot rely on a compressed-LAZ denylist!
    write_las_file(tmp_path / "cloud_c.laz", points_count=6400, returns=(5200, 900, 300),
                   bounds=(500000.0, 4600000.0, 1.0, 500040.0, 4600040.0, 75.0),
                   compressed=True,
                   wkt='PROJCS["SynthM",GEOGCS["G",DATUM["D",SPHEROID["S",6378100,298.25]],PRIMEM["Greenwich",0],'
                       'UNIT["degree",0.0174532925]],PROJECTION["Transverse_Mercator"],'
                       'UNIT["metre",1.0,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","32634"]]')
    write_las_file(tmp_path / "cloud_u.las", points_count=6400, returns=(5200, 900, 300),
                   bounds=(500000.0, 4600000.0, 1.0, 500040.0, 4600040.0, 75.0),
                   compressed=False,
                   wkt='PROJCS["SynthM",GEOGCS["G",DATUM["D",SPHEROID["S",6378100,298.25]],PRIMEM["Greenwich",0],'
                       'UNIT["degree",0.0174532925]],PROJECTION["Transverse_Mercator"],'
                       'UNIT["metre",1.0,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","32634"]]')
    sources = {
        "LAZ": make_source(tmp_path, "cloud_c.laz", "LAZ"),
        "LAS": make_source(tmp_path, "cloud_u.las", "LAS"),
    }
    prov = ElevationProvider()
    settings = _settings_on()

    must_reject = [
        # Class named in words (pre-modifier and post-modifier)
        "How many ground points are in the cloud?",
        "Count all building points in the file.",
        "How many vegetation points are stored in the header?",
        "Count bare-earth point records in this archive.",
        "How many points are buildings?",
        "How many points in this tile represent water?",
        "How many points are classified as canopy?",
        # Return type worded differently
        "How many final returns are in the point cloud?",
        "Count the sole returns in this scan.",
        "How many second returns are recorded?",
        "What share of returns are non-first returns?",
        "Count the single returns in the cloud.",
        # Highest point without elevation/Z, location, or unsupported statistics
        "Report the highest point stored in the cloud.",
        "Where is the highest elevation point located?",
        "What is the lowest Z stored in the header?",
        "What is the average Z of the points?",
        "What is the mean intensity of all points?",
        # Numeric / spatial / attribute filters on points
        "How many points lie above 15 m?",
        "How many points have intensity greater than 200?",
        "How many points fall in the western half?",
        "How many ground points per square metre are in the tile?",
        "What is the nominal point spacing in the cloud?",
        # Non-point count, unsupported density units, filtered first returns, & unsupported header fields
        "How many trees are in the point cloud?",
        "What is the tree density across the tile?",
        "What is the maximum building height?",
        "What is the maximum ground elevation in the cloud?",
        "How many points per square foot are in the tile?",
        "How many points per hectare are in the tile?",
        "How many first returns are ground?",
        "How many first returns belong to roofs?",
        "How many ground points are in the projected CRS?",
        "What LAS version is declared in the point header?",
        "What percentage of point records are valid?",
    ]
    for sid in ("LAZ", "LAS"):
        for qtext in must_reject:
            q = Question("q-a12", "c", "terrain", qtext, "", (sid,))
            with pytest.raises(NotRecognized):
                prov.recognize(q, sources, tmp_path, (), settings)

    # Alternate density phrasing ("points per square metre") must produce DENSITY (4.00 records/m²), NOT total count!
    q_dens = Question("q-dens", "c", "terrain", "How many points per square metre are in the tile?", "", ("LAZ",))
    rec_d = prov.recognize(q_dens, sources, tmp_path, (), settings)
    assert rec_d is not None
    facts_d = rec_d.facts_for("cloud_overview", q_dens.question, lambda *a, **k: None, 5)
    assert len(facts_d) == 1
    assert "4.00 records/m²" in facts_d[0].sentence

    # Plain unfiltered total point count still succeeds explicitly.
    q_tot = Question("q-tot", "c", "terrain", "What is the total number of points in the cloud?", "", ("LAS",))
    rec_t = prov.recognize(q_tot, sources, tmp_path, (), settings)
    assert rec_t is not None
    facts_t = rec_t.facts_for("cloud_overview", q_tot.question, lambda *a, **k: None, 5)
    assert len(facts_t) == 1 and "6400" in facts_t[0].sentence


def test_a1_crs_strict_source_isolation(tmp_path):
    """A1.3: CRS fact about one source must come strictly from that source, never borrowed from another source."""
    # Case 1: LAZ has NO embedded CRS, while GeoTIFF pair HAS EPSG:32634.
    write_las_file(tmp_path / "nocrs.laz", points_count=1200, compressed=True, wkt="")
    write_geotiff(tmp_path / "dsm.tif", [[10.0, 12.0], [11.0, 13.0]], origin_x=500000.0, origin_y=4600004.0,
                  pixel_x=2.0, pixel_y=2.0, epsg=32634, nodata=-9999.0)
    write_geotiff(tmp_path / "dtm.tif", [[8.0, 8.0], [8.0, 8.0]], origin_x=500000.0, origin_y=4600004.0,
                  pixel_x=2.0, pixel_y=2.0, epsg=32634, nodata=-9999.0)
    s1 = {
        "LAZ": make_source(tmp_path, "nocrs.laz", "LAZ"),
        "DSM": make_source(tmp_path, "dsm.tif", "DSM"),
        "DTM": make_source(tmp_path, "dtm.tif", "DTM"),
    }
    prov = ElevationProvider()
    settings = _settings_on()
    sids1 = ("LAZ", "DSM", "DTM")

    for qtext in (
        "Does the LAZ carry a coordinate reference system?",
        "Does the point cloud embed a CRS?",
        "What CRS is stored in the lidar cloud?",
    ):
        q = Question("q-c1", "c", "terrain", qtext, "", sids1)
        rec = prov.recognize(q, s1, tmp_path, (), settings)
        assert rec is not None
        ks = rec.sure_kinds(qtext)
        facts = rec.facts_for(ks[0], qtext, lambda *a, **k: None, 5)
        assert facts
        assert "does not embed" in facts[0].sentence
        assert "32634" not in facts[0].sentence

    # Asking explicitly about the rasters returns EPSG:32634 from the raster layer.
    q_r = Question("q-r1", "c", "terrain", "What coordinate reference system do the rasters use?", "", sids1)
    rec_r = prov.recognize(q_r, s1, tmp_path, (), settings)
    assert rec_r is not None
    facts_r = rec_r.facts_for("crs_units", q_r.question, lambda *a, **k: None, 5)
    assert facts_r and "EPSG:32634" in facts_r[0].sentence

    # Generic source-unspecified CRS question when cloud=unknown and rasters=EPSG:32634 must reject (never borrow!).
    q_ambig = Question("q-amb", "c", "terrain", "What coordinate reference system is defined?", "", sids1)
    with pytest.raises(NotRecognized):
        prov.recognize(q_ambig, s1, tmp_path, (), settings)

    # Case 2 (reverse): LAZ HAS EPSG:32634, while GeoTIFF pair has NO CRS (include_crs=False).
    write_las_file(tmp_path / "withcrs.laz", points_count=1200, compressed=True,
                   wkt='PROJCS["SynthM",GEOGCS["G",DATUM["D",SPHEROID["S",6378100,298.25]],PRIMEM["Greenwich",0],'
                       'UNIT["degree",0.0174532925]],PROJECTION["Transverse_Mercator"],'
                       'UNIT["metre",1.0,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","32634"]]')
    write_geotiff(tmp_path / "dsm_no.tif", [[10.0, 12.0], [11.0, 13.0]], origin_x=0.0, origin_y=4.0,
                  pixel_x=2.0, pixel_y=2.0, epsg=None, include_crs=False, nodata=-9999.0)
    write_geotiff(tmp_path / "dtm_no.tif", [[8.0, 8.0], [8.0, 8.0]], origin_x=0.0, origin_y=4.0,
                  pixel_x=2.0, pixel_y=2.0, epsg=None, include_crs=False, nodata=-9999.0)
    s2 = {
        "LAZ": make_source(tmp_path, "withcrs.laz", "LAZ"),
        "DSM": make_source(tmp_path, "dsm_no.tif", "DSM"),
        "DTM": make_source(tmp_path, "dtm_no.tif", "DTM"),
    }
    q_r2 = Question("q-r2", "c", "terrain", "What CRS do the rasters define?", "", ("LAZ", "DSM", "DTM"))
    rec_r2 = prov.recognize(q_r2, s2, tmp_path, (), settings)
    assert rec_r2 is not None
    facts_r2 = rec_r2.facts_for("crs_units", q_r2.question, lambda *a, **k: None, 5)
    assert facts_r2 and "unknown" in facts_r2[0].sentence and "32634" not in facts_r2[0].sentence


def test_a2_wkt_crs_parsing_linear_on_200kb_description():
    """A2: _wkt_outer_epsg, _wkt_outer_unit, parse_wkt_crs, and wkt_compound_info must run in O(n) << 1s on 200 KB WKT."""
    # Pack ~200 KB of nested AUTHORITY and UNIT sub-blocks at depth >= 2, followed by a real depth-1 UNIT and AUTHORITY.
    nested_chunk = 'PARAMETER["p",1,UNIT["mm",0.001,AUTHORITY["EPSG","1025"]],AUTHORITY["EPSG","9999"]],'
    repeats = (200_000 // len(nested_chunk)) + 1
    big_proj = (
        'PROJCS["HugeSynth",'
        'GEOGCS["G",DATUM["D",SPHEROID["S",6378100,298.25]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925]],'
        'PROJECTION["Transverse_Mercator"],'
        + (nested_chunk * repeats)
        + 'UNIT["metre",1.0,AUTHORITY["EPSG","9001"]],'
        'AUTHORITY["EPSG","32634"]]'
    )
    big_compd = f'COMPD_CS["HugeCompd",{big_proj},AUTHORITY["EPSG","65432"]]'
    assert len(big_proj) >= 200_000

    t0 = time.perf_counter()
    assert _wkt_outer_epsg(big_proj) == 32634
    u_name, u_scale, u_epsg = _wkt_outer_unit(big_proj)
    assert u_name == "metre" and u_scale == 1.0 and u_epsg == 9001
    horiz, _ = parse_wkt_crs(big_proj)
    assert horiz is not None and horiz.epsg == 32634 and horiz.unit_scale == 1.0
    has_compd, compd_epsg = wkt_compound_info(big_compd)
    assert has_compd and compd_epsg == 65432
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"A2 WKT parser took {elapsed:.3f}s on 200 KB WKT (must be < 0.5s)"


def test_non_elevation_shapes_rejected(tmp_path):
    """JSON inventory + CSV, uint8 categorical GeoTIFF, and 3-band RGB GeoTIFF must all be rejected."""
    (tmp_path / "items.json").write_text(json.dumps([{"id": 1, "name": "Oak"}]), encoding="utf-8")
    (tmp_path / "costs.csv").write_text("name,cost\nOak,100\n", encoding="utf-8")
    write_geotiff(tmp_path / "rgb1.tif", [[1, 2], [3, 4]], bits=8, sample_format=1, bands=3)
    write_geotiff(tmp_path / "rgb2.tif", [[1, 2], [3, 4]], bits=8, sample_format=1, bands=3)
    sources = {
        "J": make_source(tmp_path, "items.json", "J"),
        "C": make_source(tmp_path, "costs.csv", "C"),
        "R1": make_source(tmp_path, "rgb1.tif", "R1"),
        "R2": make_source(tmp_path, "rgb2.tif", "R2"),
    }
    prov = ElevationProvider()
    settings = _settings_on()
    for sids in (("J", "C"), ("R1", "R2")):
        q = Question("q", "c", "other", "Count cells exceeding 5 m.", "", sids)
        with pytest.raises(NotRecognized) as exc_info:
            prov.recognize(q, sources, tmp_path, (), settings)
        assert exc_info.value.code == "no_elevation_sources"


def test_mismatched_raster_grids_and_non_projected_crs(tmp_path):
    """Mismatched grids must not pair; geographic/Mercator CRS must not produce area facts."""
    write_geotiff(tmp_path / "surface_a.tif", [[5.0, 6.0], [7.0, 8.0]], origin_x=0.0, origin_y=4.0, pixel_x=2.0, pixel_y=2.0, epsg=32634)
    write_geotiff(tmp_path / "terrain_b.tif", [[1.0, 2.0], [3.0, 4.0]], origin_x=1.0, origin_y=4.0, pixel_x=2.0, pixel_y=2.0, epsg=32634)
    write_geotiff(tmp_path / "merc_u.tif", [[5.0, 6.0], [7.0, 8.0]], origin_x=0.0, origin_y=4.0, pixel_x=2.0, pixel_y=2.0, epsg=3857)
    write_geotiff(tmp_path / "merc_l.tif", [[1.0, 2.0], [3.0, 4.0]], origin_x=0.0, origin_y=4.0, pixel_x=2.0, pixel_y=2.0, epsg=3857)
    sources = {
        "A": make_source(tmp_path, "surface_a.tif", "A"),
        "B": make_source(tmp_path, "terrain_b.tif", "B"),
        "MU": make_source(tmp_path, "merc_u.tif", "MU"),
        "ML": make_source(tmp_path, "merc_l.tif", "ML"),
    }
    prov = ElevationProvider()
    settings = _settings_on()
    # Mismatched origin -> no pair -> NotRecognized
    with pytest.raises(NotRecognized):
        prov.recognize(Question("q", "c", "t", "Count negative raster pixels.", "", ("A", "B")),
                       sources, tmp_path, (), settings)
    # Web Mercator -> pixel area NOT allowed -> NotRecognized for pixel area question
    with pytest.raises(NotRecognized):
        prov.recognize(Question("q", "c", "t", "Report single-pixel area.", "", ("MU", "ML")),
                       sources, tmp_path, (), settings)


def test_corrupt_malformed_and_oversized_inputs_raise_not_recognized(tmp_path):
    """Damaged binary files, bad UTF-8 JSON, deeply nested JSON, wrong metadata types, and size limits."""
    prov = ElevationProvider()
    settings = _settings_on()

    # 1. Corrupt LAZ
    (tmp_path / "bad.laz").write_bytes(b"NOT_A_LAS_FILE")
    s_bad_laz = make_source(tmp_path, "bad.laz", "BL")
    with pytest.raises(NotRecognized):
        prov.recognize(Question("q", "c", "t", "State the header point count.", "", ("BL",)),
                       {"BL": s_bad_laz}, tmp_path, (), settings)

    # 2. Corrupt GeoTIFF
    (tmp_path / "bad1.tif").write_bytes(b"II\x2a\x00\xff\xff\xff\xff")
    (tmp_path / "bad2.tif").write_bytes(b"II\x2a\x00\xff\xff\xff\xff")
    sources = {"T1": make_source(tmp_path, "bad1.tif", "T1"), "T2": make_source(tmp_path, "bad2.tif", "T2")}
    with pytest.raises(NotRecognized):
        prov.recognize(Question("q", "c", "t", "Count negative pixels.", "", ("T1", "T2")),
                       sources, tmp_path, (), settings)

    # 3. Bad UTF-8 in GeoJSON + deeply nested JSON + wrong metadata types
    write_las_file(tmp_path / "ok.laz", compressed=True)
    (tmp_path / "bad_utf8.geojson").write_bytes(b"\xff\xfe\xfd{invalid")
    (tmp_path / "deep.json").write_text("[" * 25000 + "0" + "]" * 25000, encoding="utf-8")
    (tmp_path / "weird_meta.json").write_text(
        json.dumps({"result": {"temporal_coverage-from": 12345, "notes": ["not", "a", "string"], "publicationDate": None}}),
        encoding="utf-8",
    )
    s_ok = make_source(tmp_path, "ok.laz", "OK")
    s_u = make_source(tmp_path, "bad_utf8.geojson", "BU")
    s_d = make_source(tmp_path, "deep.json", "DP")
    s_w = make_source(tmp_path, "weird_meta.json", "WM")
    for bad_sid, bad_src in (("BU", s_u), ("DP", s_d)):
        with pytest.raises(NotRecognized):
            prov.recognize(Question("q", "c", "t", "State the header point count.", "", ("OK", bad_sid)),
                           {"OK": s_ok, bad_sid: bad_src}, tmp_path, (), settings)
    # Wrong metadata types should not crash; header point count still works
    rec = prov.recognize(Question("q", "c", "t", "State the header point count.", "", ("OK", "WM")),
                         {"OK": s_ok, "WM": s_w}, tmp_path, (), settings)
    assert rec is not None

    # 4. File size limit exceeded -> NotRecognized('file_too_large')
    tiny_settings = replace(settings, answering=replace(settings.answering, elevation_max_file_bytes=100))
    with pytest.raises(NotRecognized) as exc_info:
        prov.recognize(Question("q", "c", "t", "State the header point count.", "", ("OK",)),
                       {"OK": s_ok}, tmp_path, (), tiny_settings)
    assert exc_info.value.code == "file_too_large"


def test_a4_csv_error_arithmetic_error_and_memory_error_caught(tmp_path, monkeypatch):
    """A4: csv.Error (200 KB single cell), ArithmeticError, and MemoryError must turn cleanly into NotRecognized."""
    write_las_file(tmp_path / "ok.laz", compressed=True)
    write_geojson_zones(tmp_path / "z.geojson", "EPSG:32634", [{
        "type": "Feature", "id": "z1", "properties": {"name": "North meadow"},
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
    }])
    # 1. CSV with a 200 KB single cell exceeds csv.field_size_limit() (128 KB default) -> csv.Error
    (tmp_path / "huge_cell.csv").write_text(f"zone,cost\n{'x' * 200_000},100\n", encoding="utf-8")
    sources = {
        "OK": make_source(tmp_path, "ok.laz", "OK"),
        "ZG": make_source(tmp_path, "z.geojson", "ZG"),
        "HC": make_source(tmp_path, "huge_cell.csv", "HC"),
    }
    prov = ElevationProvider()
    settings = _settings_on()
    q_csv = Question("q-csv", "c", "t", "State the header point count.", "", ("OK", "ZG", "HC"))
    with pytest.raises(NotRecognized) as exc_csv:
        prov.recognize(q_csv, sources, tmp_path, (), settings)
    assert exc_csv.value.code == "unreadable_source"

    # 2. ArithmeticError (ZeroDivisionError & OverflowError) during load -> NotRecognized
    q_ok = Question("q-ok", "c", "t", "State the header point count.", "", ("OK",))
    for exc_type in (ZeroDivisionError, OverflowError, MemoryError):
        def _boom(*args, _e=exc_type, **kwargs):
            raise _e("injected fault")
        monkeypatch.setattr(elev_load, "_load_packet_inner", _boom)
        with pytest.raises(NotRecognized) as exc_info:
            prov.recognize(q_ok, {"OK": sources["OK"]}, tmp_path, (), settings)
        assert exc_info.value.code == "unreadable_source"


def test_a3_admissible_regex_and_doc_parser_linear_on_200kb_digits(tmp_path):
    """A3: _ADMISSIBLE_RE and _parse_docs_conventions must complete in < 0.5s on 40 KB and 200 KB digit runs."""
    write_las_file(tmp_path / "d.laz", compressed=True)
    huge_40k = "filter " + ("9" * 40_000) + " <= h <= 30"
    huge_200k = "admissible " + ("9" * 200_000)
    (tmp_path / "long_doc.md").write_text(huge_200k + "\n" + huge_40k + "\n", encoding="utf-8")
    s_laz = make_source(tmp_path, "d.laz", "DL")
    s_doc = make_source(tmp_path, "long_doc.md", "DD")

    t0 = time.perf_counter()
    assert _ADMISSIBLE_RE.search("9" * 40_000) is None
    assert _ADMISSIBLE_RE.search("9" * 200_000) is None
    assert _ADMISSIBLE_RE.search(huge_40k) is None
    _parse_docs_conventions((DocLine(s_doc, 1, huge_200k), DocLine(s_doc, 2, huge_40k)))
    settings = _settings_on()
    pkt = load_packet(
        Question("q-redos", "c", "t", "State the header point count.", "", ("DL", "DD")),
        {"DL": s_laz, "DD": s_doc},
        tmp_path,
        settings.readers,
        settings.answering,
    )
    elapsed = time.perf_counter() - t0
    assert pkt.admissible_range is None
    assert elapsed < 0.5, f"A3 parser took {elapsed:.3f}s on 200 KB digit line"


def test_safe_number_parsing_and_redos_bounds(tmp_path):
    """Superscript digits, >4300-digit ints, Infinity/NaN, and 200 KB whitespace-free strings stay safe and fast."""
    assert safe_int("²³") is None
    assert safe_int("9" * 5000) is None
    assert safe_decimal("Infinity") is None
    assert safe_decimal("NaN") is None
    assert safe_decimal("9" * 5000) is None
    assert fmt_round(float("inf")) is None
    assert fmt_round(float("nan")) is None
    assert fmt_round(1e30) is None

    # 200 KB whitespace-free text must finish in well under 0.5s
    write_las_file(tmp_path / "fast.laz", compressed=True)
    s_f = make_source(tmp_path, "fast.laz", "F")
    settings = _settings_on()
    pkt = load_packet(Question("q", "c", "t", "Count point records.", "", ("F",)),
                      {"F": s_f}, tmp_path, settings.readers, settings.answering)
    huge = "a" * 200_000
    t0 = time.perf_counter()
    params = extract_params(huge + " 9" * 5, huge, pkt, settings.answering)
    _ = requires_laz_points(huge, pkt, settings.answering)
    _ = sure_kinds(huge, pkt, params, settings.answering)
    assert time.perf_counter() - t0 < 0.5


def test_context_does_not_choose_kind_only_parameters(tmp_path):
    """Kinds depend on Question only; Context supplies rounding/budget parameters."""
    write_las_file(tmp_path / "p.laz", points_count=1000, bounds=(0, 0, 0, 10, 10, 50), compressed=True,
                   wkt='PROJCS["P",GEOGCS["G",DATUM["D",SPHEROID["S",6378100,298.25]],PRIMEM["Greenwich",0],'
                       'UNIT["degree",0.0174532925]],PROJECTION["Transverse_Mercator"],'
                       'UNIT["metre",1.0,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","32634"]]')
    s = make_source(tmp_path, "p.laz", "P")
    settings = _settings_on()
    pkt = load_packet(Question("q", "c", "t", "?", "", ("P",)), {"P": s}, tmp_path, settings.readers, settings.answering)
    # Context mentions "budget" and "date", Question asks nothing relevant -> sure_kinds must be empty!
    params = extract_params("Unrelated text.", "Budget: 5000. Date 2024-01-01. Round to four decimals.", pkt, settings.answering)
    assert params.decimals == 4
    assert sure_kinds("Unrelated text.", pkt, params, settings.answering) == []


def test_off_equals_identical_run_hash():
    """With family_elevation = false, changing elevation_* settings does not alter run_hash; with true, it does."""
    base = load_run_settings()
    prompts = load_prompts()
    p_hashes = {k: v for k, v in prompts.hashes.items()}

    off_a = base.run_hash(p_hashes)
    off_b = replace(base, answering=replace(base.answering, elevation_default_decimals=5)).run_hash(p_hashes)
    assert off_a == off_b
    assert base.prompt_hashes(p_hashes) == replace(base, answering=replace(base.answering, elevation_default_decimals=5)).prompt_hashes(p_hashes)

    on_a = replace(base, answering=replace(base.answering, family_elevation=True)).run_hash(p_hashes)
    on_b = replace(base, answering=replace(base.answering, family_elevation=True, elevation_default_decimals=5)).run_hash(p_hashes)
    assert on_a != on_b
