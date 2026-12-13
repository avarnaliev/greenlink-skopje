"""Safety, damaged-input, limit-boundary, ReDoS, and off=identical tests for `classgrid`."""

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.classgrid.load import safe_int
from genai_skopje.classgrid.provider import ClassGridProvider
from genai_skopje.dataset import Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.gtfs.facts import RowRef
from tests.classgrid.helpers import gdal_xml, make_question, make_source, write_geotiff, write_json


def _settings(**overrides):
    base = load_run_settings()
    return replace(base, answering=replace(base.answering, family_classgrid=True, **overrides))


def test_disabled_flag_and_off_run_hash():
    base = load_run_settings()
    prompts = load_prompts()
    prov = ClassGridProvider()
    assert not prov.enabled(base.answering)
    # Changing a classgrid_* setting while family_classgrid=False must NOT alter run_hash!
    tweaked = replace(base, answering=replace(base.answering, classgrid_max_features=123))
    assert base.run_hash(prompts.hashes) == tweaked.run_hash(prompts.hashes)
    # Turning family_classgrid=True MUST include classgrid_* settings in run_hash!
    on1 = replace(base, answering=replace(base.answering, family_classgrid=True))
    on2 = replace(base, answering=replace(base.answering, family_classgrid=True, classgrid_max_features=123))
    assert on1.run_hash(prompts.hashes) != on2.run_hash(prompts.hashes)


def test_safe_int_rejects_unicode_digits_and_huge_numbers():
    assert safe_int("42") == 42
    assert safe_int("-7") == -7
    assert safe_int("\u00b2") is None  # superscript 2: isdigit() is True, isdecimal() is False!
    assert safe_int("\u0662") is None  # Arabic-Indic digit: non-ASCII
    assert safe_int("9" * 5000) is None  # > 4300 digits -> never triggers ValueError in int()


def test_refuses_corrupt_float_multiband_rotated_nolegend_and_unverified_crs(tmp_path: Path):
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    prov = ClassGridProvider()
    settings = _settings()
    leg = gdal_xml({"category_table": "1 Forest\n2 Field"})

    # 1. Corrupt/truncated TIFF
    corrupt = src_dir / "bad.tif"
    corrupt.write_bytes(b"II*\x00\xff\xff\xff")
    s_bad = make_source(tmp_path, "sources/bad.tif", "BAD")
    with pytest.raises(NotRecognized):
        prov.recognize(make_question("E1", "Forest area?", "", ["BAD"]), {"BAD": s_bad}, tmp_path, (), settings)

    # 2. Continuous float32 DEM raster
    write_geotiff(src_dir / "dem.tif", [[100.5, 102.3], [99.1, 101.0]], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=20.0, scale_y=20.0, epsg=32631, bits=32, sample_format=3, nodata="-9999", gdal_metadata=leg)
    s_dem = make_source(tmp_path, "sources/dem.tif", "DEM")
    with pytest.raises(NotRecognized) as ei:
        prov.recognize(make_question("E2", "Forest area?", "", ["DEM"]), {"DEM": s_dem}, tmp_path, (), settings)
    assert ei.value.code == "not_classified_raster"

    # 3. Multi-band integer raster
    write_geotiff(src_dir / "rgb.tif", [[1, 2], [1, 2]], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=20.0, scale_y=20.0, epsg=32631, samples_per_pixel=3, gdal_metadata=leg)
    s_rgb = make_source(tmp_path, "sources/rgb.tif", "RGB")
    with pytest.raises(NotRecognized) as ei:
        prov.recognize(make_question("E3", "Forest area?", "", ["RGB"]), {"RGB": s_rgb}, tmp_path, (), settings)
    assert ei.value.code == "not_classified_raster"

    # 4. Rotated transform
    write_geotiff(src_dir / "rot.tif", [[1, 2], [1, 2]], origin_x=0, origin_y=0, scale_x=1, scale_y=1,
                  epsg=32631, rotated_matrix=(10.0, 2.0, 0.0, 500000.0, 2.0, -10.0, 0.0, 5200000.0, 0, 0, 0, 0, 0, 0, 0, 1),
                  gdal_metadata=leg)
    s_rot = make_source(tmp_path, "sources/rot.tif", "ROT")
    with pytest.raises(NotRecognized) as ei:
        prov.recognize(make_question("E4", "Forest area?", "", ["ROT"]), {"ROT": s_rot}, tmp_path, (), settings)
    assert ei.value.code == "unsupported_raster_transform"

    # 5. No legend anywhere
    write_geotiff(src_dir / "noleg.tif", [[1, 2], [1, 2]], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=20.0, scale_y=20.0, epsg=32631, gdal_metadata=None)
    s_nl = make_source(tmp_path, "sources/noleg.tif", "NL")
    with pytest.raises(NotRecognized) as ei:
        prov.recognize(make_question("E5", "Forest area?", "", ["NL"]), {"NL": s_nl}, tmp_path, (), settings)
    assert ei.value.code == "no_class_legend"

    # 6. Unverified / missing CRS
    write_geotiff(src_dir / "nocrs.tif", [[1, 2], [1, 2]], origin_x=0.0, origin_y=40.0,
                  scale_x=20.0, scale_y=20.0, epsg=None, gdal_metadata=leg)
    s_nc = make_source(tmp_path, "sources/nocrs.tif", "NC")
    with pytest.raises(NotRecognized) as ei:
        prov.recognize(make_question("E6", "Forest area?", "", ["NC"]), {"NC": s_nc}, tmp_path, (), settings)
    assert ei.value.code == "unverified_crs"


def test_wrong_json_types_deep_nesting_and_huge_ints(tmp_path: Path):
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    prov = ClassGridProvider()
    settings = _settings()
    leg = gdal_xml({"category_table": "1 Forest\n2 Field"})
    write_geotiff(src_dir / "ok.tif", [[1, 2], [1, 2]], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=20.0, scale_y=20.0, epsg=32631, gdal_metadata=leg)
    s_ok = make_source(tmp_path, "sources/ok.tif", "OK")

    # Wrong type: features is an int instead of a list
    write_json(src_dir / "bad_feat.geojson", {"type": "FeatureCollection", "features": 42})
    s_bf = make_source(tmp_path, "sources/bad_feat.geojson", "BF")
    with pytest.raises(NotRecognized):
        prov.recognize(make_question("J1", "Forest area?", "", ["OK", "BF"]), {"OK": s_ok, "BF": s_bf}, tmp_path, (), settings)

    # Deeply nested JSON (> recursion limit)
    deep = "[" * 1500 + "1" + "]" * 1500
    (src_dir / "deep.json").write_text(deep, encoding="utf-8")
    s_dp = make_source(tmp_path, "sources/deep.json", "DP")
    with pytest.raises(NotRecognized):
        prov.recognize(make_question("J2", "Forest area?", "", ["OK", "DP"]), {"OK": s_ok, "DP": s_dp}, tmp_path, (), settings)

    # 5000-digit integer in JSON metadata -> ValueError caught cleanly by single boundary
    (src_dir / "huge.json").write_text('{"count": ' + "9" * 5000 + "}", encoding="utf-8")
    s_hg = make_source(tmp_path, "sources/huge.json", "HG")
    with pytest.raises(NotRecognized):
        prov.recognize(make_question("J3", "Forest area?", "", ["OK", "HG"]), {"OK": s_ok, "HG": s_hg}, tmp_path, (), settings)

    # 5000-digit integer in Question text -> never crashes!
    q_huge = make_question("J4", f"What is Forest area with code {'9' * 5000}?", "", ["OK"])
    rec = prov.recognize(q_huge, {"OK": s_ok}, tmp_path, (), settings)
    assert rec is not None


def test_exact_size_and_pixel_boundaries(tmp_path: Path):
    """Exact limit passes; 1 byte / 1 pixel over limit raises NotRecognized."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    prov = ClassGridProvider()
    leg = gdal_xml({"category_table": "1 Forest\n2 Field"})
    tif_path = write_geotiff(src_dir / "bnd.tif", [[1, 2], [1, 2]], origin_x=500000.0, origin_y=5200040.0,
                             scale_x=20.0, scale_y=20.0, epsg=32631, gdal_metadata=leg)
    s_b = make_source(tmp_path, "sources/bnd.tif", "B")
    exact_bytes = tif_path.stat().st_size
    q = make_question("L1", "What is the Forest area?", "", ["B"])

    # Exact byte & pixel limit (4 pixels) -> accepted
    assert prov.recognize(q, {"B": s_b}, tmp_path, (), _settings(classgrid_max_raster_bytes=exact_bytes,
                                                                 classgrid_max_raster_pixels=4)) is not None
    # 1 byte over -> refused
    with pytest.raises(NotRecognized) as ei:
        prov.recognize(q, {"B": s_b}, tmp_path, (), _settings(classgrid_max_raster_bytes=exact_bytes - 1))
    assert ei.value.code == "raster_too_large"
    # 1 pixel over -> refused
    with pytest.raises(NotRecognized) as ei:
        prov.recognize(q, {"B": s_b}, tmp_path, (), _settings(classgrid_max_raster_pixels=3))
    assert ei.value.code == "raster_too_many_pixels"


def test_redos_200kb_input_fast_and_locate_edge_cases(tmp_path: Path):
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    prov = ClassGridProvider()
    leg = gdal_xml({"category_table": "1 Forest\n2 Field"})
    write_geotiff(src_dir / "fast.tif", [[1, 2], [1, 2]], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=20.0, scale_y=20.0, epsg=32631, gdal_metadata=leg)
    s_f = make_source(tmp_path, "sources/fast.tif", "F")
    huge_cell = "a" * 200_000
    q = make_question("R1", f"What is Forest area {huge_cell}?", huge_cell, ["F"])
    t0 = time.perf_counter()
    rec = prov.recognize(q, {"F": s_f}, tmp_path, (), _settings())
    elapsed = time.perf_counter() - t0
    assert rec is not None
    assert elapsed < 0.5  # must complete well under 0.1s typically; generous ceiling for CI jitter

    # locate() returns None on unknown source or invalid ref
    assert rec.locate(RowRef("UNKNOWN", 1, "raster_info")) is None
    assert rec.locate(RowRef("F", 1, "raster_info")) == (s_f, "table raster_info, row 1")
    assert rec.locate(RowRef("F", None, "ptr:bad/key")) == (s_f, "/bad~1key")


def test_a4_overflow_corrupt_geometry_and_unknown_boundaries(tmp_path: Path):
    """A4 regressions: 400-digit coordinate OverflowError, corrupt boundary geometry, and unknown boundary names
    (with >=2 boundaries and with 1 boundary) MUST raise NotRecognized — NEVER silently return whole-raster stats."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    prov = ClassGridProvider()
    settings = _settings()
    leg = gdal_xml({"category_table": "1 Forest\n2 Field"})
    write_geotiff(src_dir / "ok.tif", [[1, 2], [1, 2]], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=20.0, scale_y=20.0, epsg=32631, gdal_metadata=leg)
    s_ok = make_source(tmp_path, "sources/ok.tif", "OK")

    # 1. 400-digit integer coordinate -> OverflowError in math.isfinite() MUST be caught and return NotRecognized!
    huge_int = "9" * 400
    huge_geojson = (
        '{"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:32631"}}, '
        '"features": [{"type": "Feature", "properties": {"zone_title": "Alpha"}, '
        f'"geometry": {{"type": "Polygon", "coordinates": [[[{huge_int}, 5200000], [500020, 5200000], '
        '[500020, 5200040], [500000, 5200040], [500000, 5200000]]]}}]}'
    )
    (src_dir / "overflow.geojson").write_text(huge_geojson, encoding="utf-8")
    s_ov = make_source(tmp_path, "sources/overflow.geojson", "OV")
    with pytest.raises(NotRecognized):
        prov.recognize(make_question("A4_1", "Compute Forest area inside Alpha.", "", ["OK", "OV"]),
                       {"OK": s_ok, "OV": s_ov}, tmp_path, (), settings)

    # 2. Corrupt boundary geometries (null geometry, bad coordinates, degenerate ring, unknown type) -> NotRecognized!
    corrupt_cases = [
        {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"zone_title": "Alpha"}, "geometry": None}]},
        {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"zone_title": "Alpha"},
                                                    "geometry": {"type": "Polygon", "coordinates": "corrupt"}}]},
        {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"zone_title": "Alpha"},
                                                    "geometry": {"type": "Polygon", "coordinates": [[[500000, 5200000], [500020, 5200000]]]}}]},
        {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"zone_title": "Alpha"},
                                                    "geometry": {"type": "WeirdShape", "coordinates": []}}]},
        {"type": "FeatureCollection", "features": []},
    ]
    for i, payload in enumerate(corrupt_cases, start=1):
        p = src_dir / f"corrupt_{i}.geojson"
        write_json(p, payload)
        sc = make_source(tmp_path, f"sources/corrupt_{i}.geojson", f"C{i}")
        with pytest.raises(NotRecognized):
            prov.recognize(make_question(f"A4_2_{i}", "Compute Forest area inside Alpha.", "", ["OK", f"C{i}"]),
                           {"OK": s_ok, f"C{i}": sc}, tmp_path, (), settings)

    # 3. Unknown boundary name with >=2 valid boundaries -> NotRecognized (NEVER whole-raster fallback!)
    write_json(src_dir / "two_zones.geojson", {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:32631"}},
        "features": [
            {"type": "Feature", "properties": {"zone_title": "Easton"},
             "geometry": {"type": "Polygon", "coordinates": [[[500000, 5200000], [500020, 5200000], [500020, 5200040], [500000, 5200040], [500000, 5200000]]]}},
            {"type": "Feature", "properties": {"zone_title": "Weston"},
             "geometry": {"type": "Polygon", "coordinates": [[[500020, 5200000], [500040, 5200000], [500040, 5200040], [500020, 5200040], [500020, 5200000]]]}},
        ],
    })
    s_tz = make_source(tmp_path, "sources/two_zones.geojson", "TZ")
    for qid, qtxt in (
        ("A4_3a", "Compute Forest area inside Phantomia."),
        ("A4_3b", "Compute Forest area in the district."),
    ):
        with pytest.raises(NotRecognized):
            prov.recognize(make_question(qid, qtxt, "", ["OK", "TZ"]),
                           {"OK": s_ok, "TZ": s_tz}, tmp_path, (), settings)

    # 4. Unknown boundary name with 1 valid boundary -> NotRecognized (NEVER silently use the unrelated boundary!)
    write_json(src_dir / "one_zone.geojson", {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:32631"}},
        "features": [
            {"type": "Feature", "properties": {"zone_title": "Easton"},
             "geometry": {"type": "Polygon", "coordinates": [[[500000, 5200000], [500020, 5200000], [500020, 5200040], [500000, 5200040], [500000, 5200000]]]}},
        ],
    })
    s_oz = make_source(tmp_path, "sources/one_zone.geojson", "OZ")
    with pytest.raises(NotRecognized):
        prov.recognize(make_question("A4_4", "Compute Forest area inside Phantomia.", "", ["OK", "OZ"]),
                       {"OK": s_ok, "OZ": s_oz}, tmp_path, (), settings)
