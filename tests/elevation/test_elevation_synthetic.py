"""Synthetic generality tests for the elevation provider across all 7 kinds.

Uses invented datasets with completely distinct names, CRS (UTM metric vs custom-WKT feet), pixel sizes,
flat JSON/XML/Markdown schemas, and independent phrasing — zero Test data, mirrors, or paraphrases.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.elevation.provider import ElevationProvider
from genai_skopje.elevation.raster import _ring_classify
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import NotRecognized
from genai_skopje.locators import parse_locator
from genai_skopje.readers.dispatch import resolve_source
from genai_skopje.readers.geotiff import Affine

from elevation.elevationfixtures import make_source, write_geojson_zones, write_geotiff, write_las_file

_SYNTH_FEET_WKT = (
    'COMPD_CS["SynthGrid / Valley (ft) + DatumV (ft)",'
    'PROJCS["SynthGrid / Valley (ft)",'
    'GEOGCS["SynthGeog",DATUM["SynthDatum",SPHEROID["SynthSphere",6378100,298.25]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925]],'
    'PROJECTION["Transverse_Mercator"],'
    'UNIT["international foot",0.3048,AUTHORITY["EPSG","9002"]],'
    'AUTHORITY["EPSG","64901"]],'
    'VERT_CS["DatumV height (ft)",'
    'VERT_DATUM["Vertical Datum V",2005],'
    'UNIT["international foot",0.3048,AUTHORITY["EPSG","9002"]],'
    'AUTHORITY["EPSG","64902"]]]'
)

_SYNTH_COMPD_WITH_CODE_WKT = (
    'COMPD_CS["SynthGrid / Valley (ft) + DatumV (ft)",'
    'PROJCS["SynthGrid / Valley (ft)",'
    'GEOGCS["SynthGeog",DATUM["SynthDatum",SPHEROID["SynthSphere",6378100,298.25]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925]],'
    'PROJECTION["Transverse_Mercator"],'
    'UNIT["international foot",0.3048,AUTHORITY["EPSG","9002"]],'
    'AUTHORITY["EPSG","64901"]],'
    'VERT_CS["DatumV height (ft)",'
    'VERT_DATUM["Vertical Datum V",2005],'
    'UNIT["international foot",0.3048,AUTHORITY["EPSG","9002"]],'
    'AUTHORITY["EPSG","64902"]],'
    'AUTHORITY["EPSG","64999"]]'
)


def _settings_on():
    base = load_run_settings()
    return replace(base, answering=replace(base.answering, family_elevation=True))


def _dummy_ask(*args, **kwargs):
    return None


@pytest.fixture()
def metric_world(tmp_path: Path) -> tuple[Path, dict[str, Source]]:
    """Invented UTM metric world: 8x8 raster (2 m pixels, 4 m²/px), 3 zones (one with hole, two overlapping),
    fee CSV, flat metadata JSON, brief rules MD, and LAZ without embedded CRS."""
    # Grid: origin (500000, 4600016), pixel 2x2 m -> X in [500000, 500016], Y in [4600000, 4600016]
    # Pixel centres: X = 500001, 500003, ..., 500015; Y = 4600015, 4600013, ..., 4600001
    terrain = [[10.0 for _ in range(8)] for _ in range(8)]
    surface = [[10.0 for _ in range(8)] for _ in range(8)]
    # Rows 0..3, cols 0..3 -> Ridge sector
    surface[0][0] = 9.0    # diff = -1.0
    surface[0][1] = 50.0   # diff = 40.0 (outlier > 25)
    for r, c in [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1)]:
        surface[r][c] = 15.0  # diff = 5.0
    surface[0][2] = -9999.0  # NoData pixel
    # Rows 0..3, cols 4..7 -> Basin sector
    surface[1][5] = 18.0   # diff = 8.0 (strictly inside hole -> excluded!)
    surface[1][6] = 19.0   # diff = 9.0 (on hole boundary -> included!)
    surface[2][5] = 16.0   # diff = 6.0
    surface[2][6] = 17.0   # diff = 7.0
    surface[3][4] = 16.0   # diff = 6.0 (in Basin & Canal strip)

    sdir = tmp_path / "sources"
    sdir.mkdir(parents=True, exist_ok=True)
    write_geotiff(sdir / "dsm_grid.tif", surface, origin_x=500000.0, origin_y=4600016.0,
                  pixel_x=2.0, pixel_y=2.0, epsg=32634, nodata=-9999.0, tiled=True, tile_size=4)
    write_geotiff(sdir / "dtm_grid.tif", terrain, origin_x=500000.0, origin_y=4600016.0,
                  pixel_x=2.0, pixel_y=2.0, epsg=32634, nodata=-9999.0, tiled=True, tile_size=4)
    write_las_file(sdir / "cloud.laz", points_count=4800, returns=(4200, 500, 100),
                   bounds=(500000.0, 4600000.0, 5.25, 500016.0, 4600016.0, 62.75),
                   scale=(0.001, 0.001, 0.001), creation_year=2024, creation_day=245, compressed=True, wkt="")

    features = [
        {
            "type": "Feature",
            "id": "z-ridge",
            "properties": {"zone_name": "Ridge sector", "note": "Synthetic planning polygon for test coverage."},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[500000.0, 4600008.0], [500007.0, 4600008.0], [500007.0, 4600016.0],
                                 [500000.0, 4600016.0], [500000.0, 4600008.0]]],
            },
        },
        {
            "type": "Feature",
            "id": "z-basin",
            "properties": {"zone_name": "Basin sector", "note": "Synthetic polygon with interior ring."},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [[500008.0, 4600008.0], [500016.0, 4600008.0], [500016.0, 4600016.0],
                     [500008.0, 4600016.0], [500008.0, 4600008.0]],
                    # Hole: x in [500010, 500013], y in [4600012, 4600014]
                    # Centre (1,5) = (500011, 4600013) is STRICTLY INSIDE hole -> excluded!
                    # Centre (1,6) = (500013, 4600013) is EXACTLY ON east hole boundary -> INCLUDED!
                    [[500010.0, 4600012.0], [500013.0, 4600012.0], [500013.0, 4600014.0],
                     [500010.0, 4600014.0], [500010.0, 4600012.0]],
                ],
            },
        },
        {
            "type": "Feature",
            "id": "z-canal",
            "properties": {"zone_name": "Canal strip", "note": "Synthetic strip overlapping adjacent sectors."},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[500004.0, 4600008.0], [500012.0, 4600008.0], [500012.0, 4600014.0],
                                 [500004.0, 4600014.0], [500004.0, 4600008.0]]],
            },
        },
    ]
    write_geojson_zones(sdir / "sectors.geojson", "EPSG:32634", features)

    (sdir / "fees.csv").write_text(
        "parcel_ref,zone_title,fee_eur\n"
        "z-ridge,Ridge sector,900.00\n"
        "z-basin,Basin sector,800.00\n"
        "z-canal,Canal strip,550.00\n",
        encoding="utf-8",
    )
    (sdir / "info.json").write_text(
        json.dumps({
            "collection_start": "2024-05-10",
            "collection_end": "2024-05-24",
            "publication_date": "2024-07-01",
            "summary": "Spring airborne campaign; nominal density 12 ppsm.",
        }),
        encoding="utf-8",
    )
    (sdir / "rules.md").write_text(
        "# Processing Rules\n"
        "Filter interval for bounded summaries: 0 <= H <= 25 m.\n"
        "Vector footprint area differs from cell-midpoint coverage along edges.\n",
        encoding="utf-8",
    )

    sources = {
        "S_DSM": make_source(tmp_path, "sources/dsm_grid.tif", "S_DSM"),
        "S_DTM": make_source(tmp_path, "sources/dtm_grid.tif", "S_DTM"),
        "S_LAZ": make_source(tmp_path, "sources/cloud.laz", "S_LAZ"),
        "S_GEO": make_source(tmp_path, "sources/sectors.geojson", "S_GEO"),
        "S_CSV": make_source(tmp_path, "sources/fees.csv", "S_CSV"),
        "S_META": make_source(tmp_path, "sources/info.json", "S_META"),
        "S_DOC": make_source(tmp_path, "sources/rules.md", "S_DOC"),
    }
    return tmp_path, sources


@pytest.fixture()
def imperial_world(tmp_path: Path) -> tuple[Path, dict[str, Source]]:
    """Invented custom-WKT feet world: 4x4 Deflate float64 grids (5 ft cells), NaN NoData, XML, JSON."""
    nan = float("nan")
    upper = [
        [112.00, 120.00, 105.00, nan],
        [130.00, 115.00, 108.00, 110.00],
        [100.00, 102.00, nan, 104.00],
        [125.00, 125.00, 125.00, 125.00],
    ]
    lower = [
        [100.04, 100.00, nan, nan],
        [110.00, nan, 100.00, 100.00],
        [100.00, 100.00, nan, nan],
        [100.00, 113.00, 113.00, 113.00],
    ]
    # Note (0,0): 112.00 - 100.04 = 11.96 (< 12.0 raw, >= 12.0 at 0.1 precision!)
    # Jointly valid cells: 11; upper valid & lower NaN: 3; >= 12 at 0.1 precision: 7 (raw >= 12: 6).
    sdir = tmp_path / "sources"
    sdir.mkdir(parents=True, exist_ok=True)
    write_geotiff(sdir / "upper_max.tif", upper, origin_x=1000.0, origin_y=2020.0,
                  pixel_x=5.0, pixel_y=5.0, epsg=64901, linear_unit_code=None,
                  nodata=nan, bits=64, compress_deflate=True)
    write_geotiff(sdir / "lower_min.tif", lower, origin_x=1000.0, origin_y=2020.0,
                  pixel_x=5.0, pixel_y=5.0, epsg=64901, linear_unit_code=None,
                  nodata=nan, bits=64, compress_deflate=True)
    write_las_file(sdir / "tile.laz", points_count=5000, returns=(4500, 400, 100),
                   bounds=(1000.0, 2000.0, -5.0, 1100.0, 2100.0, 200.0),
                   scale=(0.01, 0.01, 0.01), creation_year=2024, creation_day=200,
                   compressed=True, wkt=_SYNTH_FEET_WKT)
    (sdir / "survey.xml").write_text(
        "<survey>"
        "<pubdate>20240801</pubdate>"
        "<rngdates><begdate>20240310</begdate><enddate>20240318</enddate></rngdates>"
        "<plandu>international feet</plandu>"
        "<altdatum>Vertical Datum V</altdatum>"
        "<altunits>international feet</altunits>"
        "</survey>\n",
        encoding="utf-8",
    )
    (sdir / "record.json").write_text(json.dumps({"publication_date": "2024-09-15"}), encoding="utf-8")
    (sdir / "notes.md").write_text(
        "# Notes\nEmpty cells hold IEEE NaN values.\n",
        encoding="utf-8",
    )
    sources = {
        "I_UP": make_source(tmp_path, "sources/upper_max.tif", "I_UP"),
        "I_LO": make_source(tmp_path, "sources/lower_min.tif", "I_LO"),
        "I_LAZ": make_source(tmp_path, "sources/tile.laz", "I_LAZ"),
        "I_XML": make_source(tmp_path, "sources/survey.xml", "I_XML"),
        "I_JSON": make_source(tmp_path, "sources/record.json", "I_JSON"),
        "I_DOC": make_source(tmp_path, "sources/notes.md", "I_DOC"),
    }
    return tmp_path, sources


def _run_question(root: Path, sources: dict[str, Source], qtext: str, ctext: str,
                  sids: tuple[str, ...], cache_dir: Path | None = None):
    settings = _settings_on()
    q = Question("q-synth", "c-synth", "terrain", qtext, ctext, sids)
    rec = ElevationProvider().recognize(q, sources, root, (), settings, cache_dir)
    assert rec is not None
    parts = split_parts(qtext, settings.answering.family_parts_max, settings.answering.family_abbreviations)
    out = []
    for part in parts:
        ks = rec.sure_kinds(part)
        facts = part_facts(rec, part, ks, _dummy_ask, settings.answering)
        assert facts, f"no facts for part: {part}"
        for f in facts:
            for ref in f.refs:
                loc = rec.locate(ref)
                assert loc is not None
                src, loc_str = loc
                parsed = parse_locator(loc_str)
                assert resolve_source(root, src, parsed, settings.readers) is not None
        out.append((ks, facts))
    return rec, out


def test_metric_world_all_zone_and_cloud_kinds(metric_world, tmp_path):
    root, sources = metric_world
    sids = tuple(sources.keys())
    cache = tmp_path / "cache"

    # 1. cloud_overview: total count + no embedded CRS
    _, res = _run_question(root, sources, "State the header point count and CRS status.",
                           "Round to two decimals.", sids, cache)
    assert res[0][0] == ["cloud_overview"]
    assert "4800" in res[0][1][0].sentence and "does not embed" in res[0][1][0].sentence

    # 2. cloud_overview: max Z
    _, res = _run_question(root, sources, "State the maximum Z stored in the header.", "", sids, cache)
    assert "62.75" in res[0][1][0].sentence

    # 3. cloud_overview: tile density over paired raster extent (4800 / 256 m² = 18.75 records/m²)
    _, res = _run_question(root, sources, "Compute the point record density across the tile.",
                           "Round to two decimals.", sids, cache)
    assert "18.75" in res[0][1][0].sentence

    # 4. crs_units: exact terminating pixel area (4 m²)
    _, res = _run_question(root, sources, "Report single-pixel area.", "", sids, cache)
    assert res[0][0] == ["crs_units"]
    assert "4 m²" in res[0][1][0].sentence

    # 5. survey_dates: collection period vs header creation date and publication date
    _, res = _run_question(root, sources, "When was the survey collected and what date is in the header?",
                           "", sids, cache)
    assert res[0][0] == ["survey_dates"]
    assert "2024-05-10" in res[0][1][0].sentence and "2024-05-24" in res[0][1][0].sentence
    assert "2024-09-01" in res[0][1][0].sentence

    # 6. grid_diff: negative pixel count & share across tile (63 valid pairs, 1 NoData excluded, 1 negative)
    _, res = _run_question(root, sources, "Count negative raster differences across pixels and state their share.",
                           "Round to two decimals.", sids, cache)
    assert res[0][0] == ["grid_diff"]
    assert "1 of 63" in res[0][1][0].sentence and "1 NoData" in res[0][1][0].sentence and "1.59%" in res[0][1][0].sentence

    # 7. zone_stats: Ridge sector with explicit threshold 4.5 m (NOT any hardcoded 6.0!)
    # Diffs in Ridge sector: -1, 40, six 5s, seven 0s -> >= 4.5 m: 7 pixels (40 + six 5s) = 28.00 m²!
    # At 12 m threshold: only 1 pixel (40) = 4.00 m²!
    _, res = _run_question(root, sources, "Compute area where height difference is at or above 4.5 m in Ridge sector.",
                           "Round to two decimals.", sids, cache)
    assert res[0][0] == ["zone_stats"]
    assert "15 valid" in res[0][1][0].sentence and "1 NoData excluded" in res[0][1][0].sentence
    assert ">= 4.5 m" in res[0][1][0].sentence and "28.00 m²" in res[0][1][0].sentence

    _, res = _run_question(root, sources, "Find the area 12 m or higher inside Ridge sector.",
                           "Round to two decimals.", sids, cache)
    assert ">= 12 m" in res[0][1][0].sentence and "4.00 m²" in res[0][1][0].sentence

    # 8. A1.1 check: asking for mean/average WITHOUT a threshold produces mean stats ONLY, NEVER a threshold area!
    _, res = _run_question(root, sources,
                           "Report average raw and admissible height difference in Ridge sector to four decimals.",
                           "", sids, cache)
    sent_mean = res[0][1][0].sentence
    assert "4.6000" in sent_mean and "2.3077" in sent_mean and "2.2923" in sent_mean
    assert ">=" not in sent_mean and "6 m" not in sent_mean and "m²" not in sent_mean

    # Without an admissible guide, mean query still returns ONLY raw mean and NO threshold fact!
    sids_no_doc = tuple(k for k in sids if k != "S_DOC")
    _, res = _run_question(root, sources, "What is the average height difference in Ridge sector?",
                           "Round to two decimals.", sids_no_doc, cache)
    assert "4.60 m" in res[0][1][0].sentence and ">=" not in res[0][1][0].sentence and "m²" not in res[0][1][0].sentence

    # 9. A1.1 check: asking for thresholded share WITHOUT any threshold raises NotRecognized!
    with pytest.raises(NotRecognized):
        _run_question(root, sources, "What share of Ridge sector exceeds the threshold?",
                      "Round to two decimals.", sids, cache)

    # 10. zone_stats: Ridge sector raw max, admissibility exclusions, and admissible p95
    _, res = _run_question(root, sources,
                           "Report maximum difference, admissibility exclusions, and p95 in Ridge sector.",
                           "Round to two decimals.", sids, cache)
    assert "40.00" in res[0][1][0].sentence and "2 pixels" in res[0][1][0].sentence and "5.00" in res[0][1][0].sentence

    # 11. zone_stats: Basin sector hole interior excluded (1,5), hole boundary included (1,6) -> both zone & hole stats!
    _, res = _run_question(root, sources, "Find the >= 4 m area in Basin sector respecting its excluded hole.",
                           "Round to two decimals.", sids, cache)
    assert "16.00 m²" in res[0][1][0].sentence
    assert "6.00 m²" in res[0][1][0].sentence and "4.00 m²" in res[0][1][0].sentence

    # 12. zone_stats: vector geometry area vs selected pixel area (Ridge geom = 56 m² vs 60 m², shared EPSG:32634)
    _, res = _run_question(root, sources,
                           "Compare vector area against selected pixel area for Ridge sector.",
                           "Round to two decimals.", sids, cache)
    assert "56.00" in res[0][1][0].sentence and "60.00" in res[0][1][0].sentence and "4.00" in res[0][1][0].sentence
    assert "EPSG:32634" in res[0][1][0].sentence

    # 13. zone_compare: Ridge sector + Canal strip sum vs union vs overlap at >= 4 m
    _, res = _run_question(root, sources,
                           "Report combined total, overlap, and area at >= 4 m for Ridge sector and Canal strip.",
                           "Round to two decimals.", sids, cache)
    assert res[0][0] == ["zone_compare"]
    assert "48.00" in res[0][1][0].sentence and "40.00" in res[0][1][0].sentence and "8.00" in res[0][1][0].sentence

    # 14. zone_compare: order all zones by share >= 4 m
    _, res = _run_question(root, sources, "Identify which among the zones reaches the highest >= 4 m share.",
                           "Round to two decimals.", sids, cache)
    assert "Ridge sector" in res[0][1][0].sentence and "46.67%" in res[0][1][0].sentence

    # 15. zone_compare: two-zone comparison on admissible p95 and >= 4 m area
    _, res = _run_question(root, sources,
                           "Compare Ridge sector and Basin sector on admissible p95 and >= 4 m area.",
                           "Round to two decimals.", sids, cache)
    assert "Basin sector is higher" in res[0][1][0].sentence
    assert "Ridge sector is greater" in res[0][1][0].sentence

    # 16. zone_budget: optimal pair within budget 1500 at >= 4 m (and rejected when threshold missing!)
    _, res = _run_question(root, sources,
                           "Select the best pair within budget to maximize >= 4 m combined area.",
                           "Budget: 1,500 units; threshold >= 4 m; round to two decimals.", sids, cache)
    assert res[0][0] == ["zone_budget"]
    assert "Ridge sector" in res[0][1][0].sentence and "Canal strip" in res[0][1][0].sentence
    assert "1450.00" in res[0][1][0].sentence and "40.00" in res[0][1][0].sentence

    with pytest.raises(NotRecognized):
        _run_question(root, sources, "Select the best pair within budget.",
                      "Budget: 1,500 units; round to two decimals.", sids, cache)

    # 17. zone_budget: named pair budget check (Ridge + Basin = 1700 -> exceeds 1500 by 200)
    _, res = _run_question(root, sources,
                           "Check budget total for choosing Ridge sector and Basin sector.",
                           "Budget: 1,500 units; round to two decimals.", sids, cache)
    assert "1700.00" in res[0][1][0].sentence and "200.00" in res[0][1][0].sentence

    # 18. Uncomputable follow-up part must raise NotRecognized (no blind part inheritance!)
    with pytest.raises(NotRecognized) as exc_info:
        _run_question(root, sources,
                      "What is the mean difference in Basin sector? Who owns the parcel?",
                      "Round to two decimals.", sids, cache)
    assert exc_info.value.code == "part_not_covered"

    # Verify disk cache files were created
    assert list((cache / "elevation").glob("*.json"))


def test_imperial_world_wkt_units_precision_nodata_and_dates(imperial_world, tmp_path):
    root, sources = imperial_world
    sids = tuple(sources.keys())
    ctx = "Conversion: 1 foot = 3048/10000 metre. Round derived values to two decimals."

    # 1. cloud_overview: bounding-box area and density (929.03 m², 5.38 records/m²)
    _, res = _run_question(root, sources,
                           "Compute bounding-box extent and mean point density.",
                           ctx, sids)
    assert "929.03" in res[0][1][0].sentence and "5.38" in res[0][1][0].sentence

    # 2. cloud_overview: first returns count & share (4500 / 5000 = 90.00%)
    _, res = _run_question(root, sources, "State first-return totals alongside their percentage share.", ctx, sids)
    assert "4500" in res[0][1][0].sentence and "90.00%" in res[0][1][0].sentence

    # 3. cloud_overview: max Z converted to metres (200 * 0.3048 = 60.96 m)
    _, res = _run_question(root, sources, "Convert header maximum Z into metres.", ctx, sids)
    assert "60.96" in res[0][1][0].sentence

    # 4. crs_units: verified WKT CRS (no outer compound EPSG in _SYNTH_FEET_WKT)
    _, res = _run_question(root, sources, "List coordinate reference system and datum.", ctx, sids)
    assert "EPSG:64901" in res[0][1][0].sentence and "EPSG:64902" in res[0][1][0].sentence
    assert "no outer compound EPSG" in res[0][1][0].sentence

    # Verify opposite case: when COMPD_CS WKT DOES define an outer compound EPSG, report it!
    write_las_file(tmp_path / "sources" / "compd.laz", points_count=100, compressed=True, wkt=_SYNTH_COMPD_WITH_CODE_WKT)
    s_compd = make_source(tmp_path, "sources/compd.laz", "S_COMPD")
    _, res_c = _run_question(tmp_path, {"S_COMPD": s_compd}, "List coordinate reference system.", "", ("S_COMPD",))
    assert "EPSG:64999" in res_c[0][1][0].sentence
    assert "no outer compound" not in res_c[0][1][0].sentence

    # 5. crs_units: coordinate units & projection check (two independent single-part questions)
    _, res_u = _run_question(root, sources, "What coordinate unit is defined in the WKT?", ctx, sids)
    assert "international foot" in res_u[0][1][0].sentence

    _, res_p = _run_question(root, sources, "Are the coordinates projected or geographic?", ctx, sids)
    assert "projected" in res_p[0][1][0].sentence

    # 6. crs_units: single cell ground area (5x5 ft = 25 * 0.3048² = 2.322576 -> terminates in 6 decimals!)
    _, res = _run_question(root, sources, "Calculate single-cell ground area.", ctx, sids)
    assert "2.322576" in res[0][1][0].sentence

    # 7. survey_dates: XML collection period vs publication date
    _, res = _run_question(root, sources,
                           "Compare catalogue publication date against survey dates.",
                           ctx, sids)
    assert "2024-03-10" in res[0][1][0].sentence and "2024-03-18" in res[0][1][0].sentence and "2024-09-15" in res[0][1][0].sentence

    # 8. grid_diff: independent single-part hectares & NoData tag queries
    _, res_ha = _run_question(root, sources,
                              "How many hectares have a surface raster value while terrain is NoData?",
                              "Conversion: 1 foot = 3048/10000 metre. Round to four decimals.", sids)
    assert "0.0007" in res_ha[0][1][0].sentence and "3 cells" in res_ha[0][1][0].sentence

    _, res_nd = _run_question(root, sources,
                              "What value marks NoData in the lower grid, and is it equal to zero?",
                              ctx, sids)
    assert "GDAL NoData = NaN" in res_nd[0][1][0].sentence and "distinct from numeric 0" in res_nd[0][1][0].sentence

    # Verify opposite NoData case: when lower raster declares nodata=0.0, report equal to numeric 0!
    write_geotiff(tmp_path / "sources" / "u0.tif", [[5.0, 6.0], [7.0, 8.0]], epsg=32634, nodata=0.0)
    write_geotiff(tmp_path / "sources" / "l0.tif", [[1.0, 0.0], [2.0, 3.0]], epsg=32634, nodata=0.0)
    s_zero = {
        "U0": make_source(tmp_path, "sources/u0.tif", "U0"),
        "L0": make_source(tmp_path, "sources/l0.tif", "L0"),
    }
    _, res_z = _run_question(tmp_path, s_zero, "Does a cell NoData value equal zero?", "", ("U0", "L0"))
    assert "GDAL NoData = 0" in res_z[0][1][0].sentence and "equal to numeric 0" in res_z[0][1][0].sentence

    # 9. grid_diff: rounding-precision boundary test (112.00 - 100.04 = 11.96 -> 7 cells at 0.1 precision vs 6 raw!)
    _, res_prec = _run_question(root, sources,
                                "At 0.1 precision, count raster cells whose height difference is >= 12 ft.",
                                ctx, sids)
    assert "11 cells" in res_prec[0][1][0].sentence and "7 of those" in res_prec[0][1][0].sentence

    _, res_raw = _run_question(root, sources,
                               "Count raster cells whose height difference is >= 12 ft.",
                               ctx, sids)
    assert "11 cells" in res_raw[0][1][0].sentence and "6 of those" in res_raw[0][1][0].sentence


def test_exact_boundary_inclusion_at_large_projected_coordinates(tmp_path):
    """A5: Pixel centres exact on horizontal, vertical, and diagonal exterior edges at large projected coordinates
    (x ~ 500_000, y ~ 6_000_000) must be included; strictly outside by 1e-6 excluded; interior hole excluded."""
    # Grid: origin (500000.0, 6000010.0), pixel 0.25 x 0.25 m, 40x40 pixels
    # Pixel centre (r, c) = (500000.0 + (c + 0.5)*0.25, 6000010.0 - (r + 0.5)*0.25)
    t = Affine(0.25, 0.0, 500000.0, 0.0, -0.25, 6000010.0)
    # Construct a polygon whose edges pass EXACTLY through pixel centres:
    # - Horizontal bottom edge at y = 6000002.125 (row 31 centre) from x = 500001.125 to 500005.125
    # - Vertical right edge at x = 500005.125 (col 20 centre) from y = 6000002.125 to 6000006.125
    # - Diagonal edge from (500001.2, 6000006.2) to (500005.2, 6000002.2): wait, use non-dyadic decimal endpoints
    #   whose exact line passes through (500003.125, 6000006.125):
    #   Start (500000.3, 6000008.95) -> End (500005.95, 6000003.3): slope = -1, midpoint = (500003.125, 6000006.125)!
    #   Also test a non-45-degree diagonal with decimal endpoints:
    #   Start (500000.8, 6000008.3) -> End (500004.1, 6000005.6):
    #   dx = 3.3, dy = -2.7; at t = 1/4: (500000.8 + 0.825, 6000008.3 - 0.675) = (500001.625, 6000007.625) EXACT!
    #   Note: (500001.625, 6000007.625) = centre of col 6, row 9!
    ring = (
        (500000.8, 6000008.3),   # top-left
        (500004.1, 6000005.6),   # diagonal edge through exact pixel centre (500001.625, 6000007.625)
        (500005.125, 6000005.6),
        (500005.125, 6000002.125),  # vertical edge through col 20 centres (x = 500005.125)
        (500000.8, 6000002.125),    # horizontal edge through row 31 centres (y = 6000002.125)
        (500000.8, 6000008.3),
    )
    # Test points directly via _ring_classify:
    pts_x = np.array([[
        500001.625,         # 0: EXACT on diagonal edge (t = 1/4) -> INCLUDED
        500005.125,         # 1: EXACT on vertical edge -> INCLUDED
        500003.125,         # 2: EXACT on horizontal edge -> INCLUDED
        500001.625 + 1e-6,  # 3: strictly outside diagonal by 1e-6 -> EXCLUDED
        500005.125 + 1e-6,  # 4: strictly outside vertical by 1e-6 -> EXCLUDED
        500003.125,         # 5: strictly outside horizontal by 1e-6 -> EXCLUDED
        500002.125,         # 6: strictly inside -> INCLUDED
    ]], dtype=np.float64)
    pts_y = np.array([[
        6000007.625,
        6000004.125,
        6000002.125,
        6000007.625 + 1e-6,
        6000004.125,
        6000002.125 - 1e-6,
        6000004.125,
    ]], dtype=np.float64)
    inside, on_bdy = _ring_classify(pts_x, pts_y, ring)
    sel = inside | on_bdy
    assert bool(on_bdy[0, 0]) and bool(sel[0, 0]), "exact diagonal edge point must be included"
    assert bool(on_bdy[0, 1]) and bool(sel[0, 1]), "exact vertical edge point must be included"
    assert bool(on_bdy[0, 2]) and bool(sel[0, 2]), "exact horizontal edge point must be included"
    assert not bool(sel[0, 3]), "point outside diagonal by 1e-6 must be excluded"
    assert not bool(sel[0, 4]), "point outside vertical by 1e-6 must be excluded"
    assert not bool(sel[0, 5]), "point outside horizontal by 1e-6 must be excluded"
    assert bool(inside[0, 6]) and not bool(on_bdy[0, 6]), "interior point must be strictly inside"

    # End-to-end raster + GeoJSON test with exact diagonal exterior boundary + interior hole at large coords!
    # 16x16 grid at (500000.0, 6000009.0), 0.25m pixels -> x in [500000, 500004], y in [6000005, 6000009]
    # Col 6 centre = 500001.625, Row 5 centre = 6000007.625 -> EXACT on diagonal (500000.8, 6000008.3)->(500004.1, 6000005.6)!
    # Give ONLY pixel (row=5, col=6) a diff of 10.0, and give pixel (row=10, col=8) = (500002.125, 6000006.375) inside hole a diff of 10.0!
    lower = [[0.0 for _ in range(16)] for _ in range(16)]
    upper = [[0.0 for _ in range(16)] for _ in range(16)]
    upper[5][6] = 10.0    # exact on diagonal exterior edge -> MUST BE INCLUDED!
    upper[10][8] = 10.0   # strictly inside hole -> MUST BE EXCLUDED!
    sdir = tmp_path / "sources"
    write_geotiff(sdir / "dsm_big.tif", upper, origin_x=500000.0, origin_y=6000009.0,
                  pixel_x=0.25, pixel_y=0.25, epsg=32634, nodata=-9999.0)
    write_geotiff(sdir / "dtm_big.tif", lower, origin_x=500000.0, origin_y=6000009.0,
                  pixel_x=0.25, pixel_y=0.25, epsg=32634, nodata=-9999.0)
    write_geojson_zones(sdir / "big_zones.geojson", "EPSG:32634", [{
        "type": "Feature",
        "id": "z-big",
        "properties": {"name": "Delta terrace"},
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [[500000.8, 6000008.3], [500004.1, 6000005.6], [500000.8, 6000005.6], [500000.8, 6000008.3]],
                [[500001.8, 6000006.0], [500002.4, 6000006.0], [500002.4, 6000006.7],
                 [500001.8, 6000006.7], [500001.8, 6000006.0]],
            ],
        },
    }])
    srcs = {
        "BU": make_source(tmp_path, "sources/dsm_big.tif", "BU"),
        "BL": make_source(tmp_path, "sources/dtm_big.tif", "BL"),
        "BZ": make_source(tmp_path, "sources/big_zones.geojson", "BZ"),
    }
    _, res = _run_question(tmp_path, srcs,
                           "Find the >= 5 m area in Delta terrace.",
                           "Round to four decimals.", ("BU", "BL", "BZ"))
    # Exactly 1 qualifying pixel (the diagonal boundary pixel) * 0.0625 m² = 0.0625 m² (hole pixel excluded!)
    assert "0.0625 m²" in res[0][1][0].sentence
    assert "1 of " in res[0][1][0].sentence
