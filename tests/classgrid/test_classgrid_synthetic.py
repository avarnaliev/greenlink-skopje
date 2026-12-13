"""Generality proof for `classgrid` on completely invented synthetic datasets.

Tests projected metric CRS (uint16 codes, companion JSON legend, holes, aligned and misaligned editions, ambiguous
boundaries), geographic CRS with latitude-varying WGS84 geodesic pixel areas and 2x2-degree tiling, Mercator CRS
where area must not be computed, >=3 distinct formulations per kind, and all A1 paraphrase invariants.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.classgrid.entities import fmt_decimal
from genai_skopje.classgrid.geometry import row_pixel_areas_m2
from genai_skopje.classgrid.provider import ClassGridProvider
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.provider import NotRecognized
from genai_skopje.locators import parse_locator
from genai_skopje.readers import Input
from genai_skopje.readers.geotiff import GEOTIFF
from genai_skopje.readers.jsondoc import GEOJSON, JSON
from genai_skopje.readers.text import TEXT
from tests.classgrid.helpers import gdal_xml, make_question, make_source, write_geotiff, write_json


class _NoAsk:
    prompts = None

    def __call__(self, *args, **kwargs):
        raise AssertionError("classgrid must never invoke the model")


def _settings_on():
    base = load_run_settings()
    return replace(base, answering=replace(base.answering, family_classgrid=True, family_part_facts=5))


def _resolve_ref(data_dir: Path, rec, ref, reader_settings) -> bool:
    got = rec.locate(ref)
    if got is None:
        return False
    source, loc_str = got
    loc = parse_locator(loc_str)
    inp = Input.from_path(data_dir / source.file, source.original_file)
    sfx = Path(source.original_file).suffix.lower()
    if sfx in (".tif", ".tiff"):
        return GEOTIFF.resolve(inp, loc, reader_settings) is not None
    if sfx == ".geojson":
        return GEOJSON.resolve(inp, loc, reader_settings) is not None
    if sfx == ".json":
        return JSON.resolve(inp, loc, reader_settings) is not None
    return TEXT.resolve(inp, loc, reader_settings) is not None


@pytest.fixture()
def projected_dataset(tmp_path: Path):
    """Invented projected-CRS uint16 dataset: 20 m pixels (400 m^2 = 0.0004 km^2 each), 10x10 grid.

    Origin (500000, 5200200), x in [500000, 500200], y in [5200000, 5200200].
    Two wards (`Northward` with an interior hole, `Southward` extending east past the raster), plus two
    aligned editions (2018 & 2022) using invented metadata keys and a companion JSON legend.
    """
    src_dir = tmp_path / "sources"
    src_dir.mkdir()

    # 10x10 uint16 grid; codes: 0=nodata, 101=Orchard, 102=Quarry, 103=Pond, 104=Heath, 105=Glacier
    # Northward covers rows 0..4 (y 5200100..5200200), cols 0..9 (x 500000..500200), minus 2x2 hole (r2..3, c4..5)
    # => 50 - 4 = 46 cells inside Northward.
    # Southward covers rows 5..9 (y 5200000..5200100), cols 0..11 (x 500000..500240) => 50 inside, 10 outside east.
    grid_2018 = [
        [101, 101, 101, 101, 101, 101, 102, 102, 103, 103],
        [101, 101, 101, 101, 101, 102, 102, 102, 103, 103],
        [101, 101, 104, 104, 102, 102, 102, 102, 104, 104],
        [101, 101, 104, 104, 102, 102, 102, 102, 104, 104],
        [101, 101, 101, 101, 104, 104, 104, 104, 104, 104],
        [102, 102, 102, 102, 102, 101, 101, 101, 101, 101],
        [102, 102, 102, 102, 102, 101, 101, 101, 101, 101],
        [104, 104, 104, 104, 104, 101, 101, 101, 101, 101],
        [104, 104, 104, 104, 104, 101, 101, 101, 101, 101],
        [103, 103, 103, 103, 103, 101, 101, 101, 101, 101],
    ]
    grid_2022 = [row[:] for row in grid_2018]
    grid_2022[0][0] = 102  # 101 -> 102
    grid_2022[0][1] = 102  # 101 -> 102
    grid_2022[0][2] = 102  # 101 -> 102
    grid_2022[4][4] = 101  # 104 -> 101
    grid_2022[4][5] = 101  # 104 -> 101

    write_geotiff(
        src_dir / "survey_2018.tif",
        grid_2018,
        origin_x=500000.0,
        origin_y=5200200.0,
        scale_x=20.0,
        scale_y=20.0,
        epsg=32631,
        geographic=False,
        bits=16,
        nodata="0",
        gdal_metadata=gdal_xml({
            "obs_begin": "2018-01-01T00:00:00Z",
            "obs_finish": "2018-12-31T23:59:59Z",
            "rendered_at": "2019-06-15 08:00:00",
            "classifier_rev": "A1.0",
        }),
    )
    write_geotiff(
        src_dir / "survey_2022.tif",
        grid_2022,
        origin_x=500000.0,
        origin_y=5200200.0,
        scale_x=20.0,
        scale_y=20.0,
        epsg=32631,
        geographic=False,
        bits=16,
        nodata="0",
        gdal_metadata=gdal_xml({
            "obs_begin": "2022-01-01T00:00:00Z",
            "obs_finish": "2022-12-31T23:59:59Z",
            "rendered_at": "2023-04-10 12:30:00",
            "classifier_rev": "A2.0",
        }),
    )
    # Companion JSON legend using completely invented keys (no Test schema names!)
    ward_legend = {"101": "Orchard", "102": "Quarry", "103": "Pond", "104": "Heath", "105": "Glacier"}
    write_json(
        src_dir / "wards_meta.json",
        {
            "raster_codebooks": {"survey_2018": ward_legend, "survey_2022": ward_legend},
            "survey_vintage": "2019",
            "packaged_on": "May 03, 2024",
            "tier_kind": "Ward",
        },
    )
    write_json(
        src_dir / "wards.geojson",
        {
            "type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": "EPSG:32631"}},
            "features": [
                {
                    "type": "Feature",
                    "properties": {"ward_title": "Municipality of Northward", "serial_tag": "W01"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [[500000, 5200100], [500200, 5200100], [500200, 5200200], [500000, 5200200], [500000, 5200100]],
                            [[500080, 5200120], [500120, 5200120], [500120, 5200160], [500080, 5200160], [500080, 5200120]],
                        ],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {"ward_title": "Southward", "serial_tag": "W02"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [[500000, 5200000], [500240, 5200000], [500240, 5200100], [500000, 5200100], [500000, 5200000]],
                        ],
                    },
                },
            ],
        },
    )
    (src_dir / "notes.txt").write_text(
        "Orchard denotes cultivated fruit plots with at least 15% woody crown density.\n\n"
        "Quarry combines open extraction pits and crushed-stone yards into one categorical class.\n\n"
        "Integer class codes represent discrete categories, not posterior probabilities or object counts.\n",
        encoding="utf-8",
    )

    sources = {
        "S1": make_source(tmp_path, "sources/survey_2018.tif", "S1"),
        "S2": make_source(tmp_path, "sources/survey_2022.tif", "S2"),
        "S3": make_source(tmp_path, "sources/wards.geojson", "S3"),
        "S4": make_source(tmp_path, "sources/wards_meta.json", "S4"),
        "S5": make_source(tmp_path, "sources/notes.txt", "S5"),
    }
    return tmp_path, sources


def test_projected_class_stats_hole_and_denominators(projected_dataset):
    data_dir, sources = projected_dataset
    settings = _settings_on()
    prov = ClassGridProvider()
    sids = list(sources)

    # Northward in 2018: 46 valid cells (4 hole cells excluded); Orchard(101) = 19 cells (0.0076 -> 0.008 km^2),
    # Pond(103) = 4 cells; share incl Pond = 19/46 = 41.30%, excl Pond = 19/42 = 45.24%.
    ctx = "Ward survey 2018. Nodata is 0. Area precision 0.001 km²; share precision 0.01%."
    q = make_question("SYN01", "Find Orchard surface area and percentage inside Northward for 2018.", ctx, sids)
    rec = prov.recognize(q, sources, data_dir, (), settings)
    assert rec is not None
    facts = part_facts(rec, q.question, rec.sure_kinds(q.question), _NoAsk(), settings.answering)
    assert facts
    assert "0.008" in facts[0].sentence
    assert "41.30%" in facts[0].sentence
    assert "19" in facts[0].sentence
    assert "projected planar pixel areas" in facts[0].sentence
    assert all(_resolve_ref(data_dir, rec, r, settings.readers) for r in facts[0].refs)

    # Denominator comparison: colloquial "water" AND official legend class "Pond" must route identically!
    for idx, qtxt in enumerate((
        "Show Orchard share for Northward in 2018 with water included versus excluded.",
        "Report Northward Orchard percentage in 2018 retaining Pond versus omitting Pond.",
    ), start=1):
        q_den = make_question(f"SYN02_{idx}", qtxt, ctx, sids)
        rec2 = prov.recognize(q_den, sources, data_dir, (), settings)
        ks2 = rec2.sure_kinds(q_den.question)
        assert ks2[0] == "class_stats"
        facts2 = part_facts(rec2, q_den.question, ks2, _NoAsk(), settings.answering)
        assert "41.30%" in facts2[0].sentence
        assert "45.24%" in facts2[0].sentence
        assert "3.93" in facts2[0].sentence

    # Absent class (Glacier=105 has 0 cells)
    q_abs = make_question("SYN03", "Tally Glacier pixels within Northward during 2018.", ctx, sids)
    rec3 = prov.recognize(q_abs, sources, data_dir, (), settings)
    facts3 = part_facts(rec3, q_abs.question, rec3.sure_kinds(q_abs.question), _NoAsk(), settings.answering)
    assert "zero" in facts3[0].sentence.lower()
    assert "0" not in facts3[0].keys


def test_projected_ranking_and_coverage_east_gap(projected_dataset):
    data_dir, sources = projected_dataset
    settings = _settings_on()
    prov = ClassGridProvider()
    sids = list(sources)
    ctx = "Survey 2018. Area precision 0.001 km²; share precision 0.01%."

    # Ranking: Southward has 25/50 = 50.00% Orchard; Northward has 19/46 = 41.30%.
    q_rank = make_question("SYN04", "Order Northward and Southward by highest Orchard percentage in 2018.", ctx, sids)
    rec = prov.recognize(q_rank, sources, data_dir, (), settings)
    facts = part_facts(rec, q_rank.question, rec.sure_kinds(q_rank.question), _NoAsk(), settings.answering)
    assert facts[0].sentence.index("Southward") < facts[0].sentence.index("Northward")
    assert "50.00%" in facts[0].sentence
    assert "41.30%" in facts[0].sentence
    assert "83.33%" in facts[0].sentence  # Southward 200/240 = 83.33% covered

    # Southward coverage: 200x100 / 240x100 = 83.33%, gap to the east!
    q_cov = make_question("SYN05", "Determine the share of Southward covered by the raster footprint.", ctx, sids)
    rec_c = prov.recognize(q_cov, sources, data_dir, (), settings)
    fc = part_facts(rec_c, q_cov.question, rec_c.sure_kinds(q_cov.question), _NoAsk(), settings.answering)
    assert "83.33%" in fc[0].sentence
    assert "east" in fc[0].sentence

    q_dir = make_question("SYN06", "On which cardinal side does the uncovered gap of Southward lie?", ctx, sids)
    rec_d = prov.recognize(q_dir, sources, data_dir, (), settings)
    fd = part_facts(rec_d, q_dir.question, rec_d.sure_kinds(q_dir.question), _NoAsk(), settings.answering)
    assert fd[0].keys == ("east",)


def test_projected_transitions_gain_loss_and_alignment(projected_dataset):
    data_dir, sources = projected_dataset
    settings = _settings_on()
    prov = ClassGridProvider()
    sids = list(sources)
    ctx = "Northward 2018 versus 2022. Area precision 0.0001 km²; share precision 0.01%."

    # A1 paraphrase proof #1: EVERY transition phrasing MUST yield the exact transition (3 cells, 0.0012 km^2),
    # NEVER a two-class union sum!
    transition_phrasings = [
        "Tally Northward pixels moving from Orchard to Quarry.",
        "Measure Orchard to Quarry area in Northward across 2018 and 2022.",
        "How many Northward cells converted from Orchard to Quarry?",
        "Report Northward cells where Orchard changed to Quarry.",
        "How much Northward Orchard shifted to Quarry between 2018 and 2022?",
        "Count Northward Orchard pixels replaced by Quarry in 2022.",
        "How many Northward pixels turned from Orchard into Quarry?",
        "Identify Northward cells where Orchard became Quarry.",
        "Compute Northward cells that transitioned from Orchard to Quarry.",
        "Quantify loss of Orchard to Quarry inside Northward.",
    ]
    for i, qtxt in enumerate(transition_phrasings, start=1):
        q_tr = make_question(f"TR{i:02d}", qtxt, ctx, sids)
        rec = prov.recognize(q_tr, sources, data_dir, (), settings)
        ks = rec.sure_kinds(q_tr.question)
        assert ks[0] == "edition_change", f"Failed routing for: {qtxt}"
        ft = part_facts(rec, q_tr.question, ks, _NoAsk(), settings.answering)
        assert ft[0].name == "class_transition", f"Wrong fact {ft[0].name} for: {qtxt}"
        assert "3 cells" in ft[0].sentence, f"Wrong count in {ft[0].sentence} for: {qtxt}"
        assert "0.0012" in ft[0].sentence, f"Wrong area in {ft[0].sentence} for: {qtxt}"

    # Gain/loss for Orchard in Northward: 2 added (104->101), 3 removed (101->102), net = -1 (rewritten phrasing, A3)
    q_gl = make_question(
        "SYN08",
        "For Orchard inside Northward, break down added cells versus removed cells and compare against the net shift.",
        ctx,
        sids,
    )
    rec_gl = prov.recognize(q_gl, sources, data_dir, (), settings)
    fgl = part_facts(rec_gl, q_gl.question, rec_gl.sure_kinds(q_gl.question), _NoAsk(), settings.answering)
    assert fgl[0].name == "gain_loss_balance"
    assert "2 cells became newly labelled" in fgl[0].sentence
    assert "3 cells stopped being labelled" in fgl[0].sentence
    assert "-1" in fgl[0].sentence
    assert "matches" in fgl[0].sentence

    # Overall changed share in Northward: 5 / 46 = 10.87%
    q_ov = make_question(
        "SYN09",
        "Across Northward between 2018 and 2022, what percentage of valid pixels switched class?",
        ctx,
        sids,
    )
    rec_ov = prov.recognize(q_ov, sources, data_dir, (), settings)
    fov = part_facts(rec_ov, q_ov.question, rec_ov.sure_kinds(q_ov.question), _NoAsk(), settings.answering)
    assert fov[0].name == "overall_change_share"
    assert "10.87%" in fov[0].sentence
    assert "5 of 46" in fov[0].sentence

    # A1 paraphrase proof #2: varied grid-alignment verbs MUST route to grid_alignment, NEVER overall_change_share!
    align_phrasings = [
        "Must we align the 2018 and 2022 Northward rasters prior to comparing cells?",
        "Should we reproject the 2018 and 2022 Northward grids before cell comparison?",
        "Do we need to warp or resample the Northward layers first?",
        "Does the 2018 pixel grid match the 2022 pixel grid for Northward?",
        "Are the 2018 and 2022 Northward rasters already on the same grid?",
    ]
    for i, qtxt in enumerate(align_phrasings, start=1):
        q_al = make_question(f"AL{i:02d}", qtxt, ctx, sids)
        rec_al = prov.recognize(q_al, sources, data_dir, (), settings)
        ks_al = rec_al.sure_kinds(q_al.question)
        assert ks_al[0] == "edition_change", f"Failed routing for: {qtxt}"
        fal = part_facts(rec_al, q_al.question, ks_al, _NoAsk(), settings.answering)
        assert fal[0].name == "grid_alignment", f"Fell through to {fal[0].name} for: {qtxt}"
        assert "No resampling" in fal[0].sentence
        assert "A1.0" in fal[0].sentence and "A2.0" in fal[0].sentence


def test_mismatched_grids_forbid_pixelwise_transitions(tmp_path: Path):
    """When two editions have different pixel grids, pixel-wise transitions MUST NOT be emitted."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    leg = gdal_xml({"category_table": "10 Meadow\n20 Forest", "epoch_begin": "2018-01-01", "engine_rev": "V1"})
    leg2 = gdal_xml({"category_table": "10 Meadow\n20 Forest", "epoch_begin": "2022-01-01", "engine_rev": "V2"})
    write_geotiff(src_dir / "a_2018.tif", [[10, 10], [20, 20]], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=20.0, scale_y=20.0, epsg=32631, gdal_metadata=leg)
    # Different grid resolution (10 m instead of 20 m) and dimensions (4x4 vs 2x2)
    write_geotiff(src_dir / "b_2022.tif", [[20] * 4 for _ in range(4)], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=10.0, scale_y=10.0, epsg=32631, gdal_metadata=leg2)
    sources = {
        "A": make_source(tmp_path, "sources/a_2018.tif", "A"),
        "B": make_source(tmp_path, "sources/b_2022.tif", "B"),
    }
    settings = _settings_on()
    prov = ClassGridProvider()
    ctx = "2018 versus 2022 rasters. Area precision 0.0001 km²."

    # Pixel-wise transition must state grids do not match (never invent a transition count!)
    q_tr = make_question("MIS01", "Count pixels shifted from Meadow to Forest between 2018 and 2022.", ctx, ["A", "B"])
    rec = prov.recognize(q_tr, sources, tmp_path, (), settings)
    ft = part_facts(rec, q_tr.question, rec.sure_kinds(q_tr.question), _NoAsk(), settings.answering)
    assert "do not share an identical grid" in ft[0].sentence

    # Aggregate net delta still works and explicitly notes aggregate totals only
    q_agg = make_question("MIS02", "By how much did Forest area expand from 2018 to 2022?", ctx, ["A", "B"])
    rec2 = prov.recognize(q_agg, sources, tmp_path, (), settings)
    fa = part_facts(rec2, q_agg.question, rec2.sure_kinds(q_agg.question), _NoAsk(), settings.answering)
    assert "aggregate totals only" in fa[0].sentence
    assert "0.0008" in fa[0].sentence  # 2018=800m2 (0.0008 km2), 2022=1600m2 (0.0016 km2), diff=0.0008


def test_ambiguous_boundary_emits_no_fact(tmp_path: Path):
    """Two polygons sharing the same name must be refused as ambiguous — never pick the first."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    leg = gdal_xml({"category_table": "10 Meadow\n20 Forest", "epoch_begin": "2020-01-01"})
    write_geotiff(src_dir / "g.tif", [[10, 20], [10, 20]], origin_x=500000.0, origin_y=5200040.0,
                  scale_x=20.0, scale_y=20.0, epsg=32631, gdal_metadata=leg)
    write_json(src_dir / "dup.geojson", {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:32631"}},
        "features": [
            {"type": "Feature", "properties": {"sector_label": "Midland", "tier": "L1"},
             "geometry": {"type": "Polygon", "coordinates": [[[500000, 5200000], [500020, 5200000], [500020, 5200040], [500000, 5200040], [500000, 5200000]]]}},
            {"type": "Feature", "properties": {"sector_label": "Midland", "tier": "L2"},
             "geometry": {"type": "Polygon", "coordinates": [[[500020, 5200000], [500040, 5200000], [500040, 5200040], [500020, 5200040], [500020, 5200000]]]}},
        ],
    })
    sources = {"R": make_source(tmp_path, "sources/g.tif", "R"), "B": make_source(tmp_path, "sources/dup.geojson", "B")}
    prov = ClassGridProvider()
    q = make_question("AMB01", "Compute Meadow area inside Midland.", "", ["R", "B"])
    with pytest.raises(NotRecognized):
        prov.recognize(q, sources, tmp_path, (), _settings_on())


def test_geographic_crs_varying_pixel_area_and_northern_tile(tmp_path: Path):
    """Geographic CRS (EPSG:4326) with non-constant pixel area by latitude and 2x2-degree tile N48E006."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    # Completely invented metadata keys (A2)
    meta = gdal_xml({
        "class_map": "5 Pine\n9 Settlement",
        "survey_start": "2021-01-01",
        "sheet_code": "N48E006",
        "tiling_scheme": "2x2 degree tiling grid",
    })
    write_geotiff(src_dir / "geo.tif", [[5, 5, 9, 9], [5, 5, 9, 9], [5, 5, 9, 9], [5, 5, 9, 9]],
                  origin_x=6.0, origin_y=50.0, scale_x=0.25, scale_y=0.5,
                  epsg=4326, geographic=True, unit_code=None, gdal_metadata=meta, tiled=True, tile_size=2)
    # Boundary extends north to 50.5 (into tile N50E006!)
    write_json(src_dir / "basin.geojson", {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"basin_label": "Alder Basin"},
            "geometry": {"type": "Polygon", "coordinates": [[[6.0, 48.5], [7.0, 48.5], [7.0, 50.5], [6.0, 50.5], [6.0, 48.5]]]},
        }],
    })
    sources = {"R": make_source(tmp_path, "sources/geo.tif", "R"), "B": make_source(tmp_path, "sources/basin.geojson", "B")}
    prov = ClassGridProvider()
    settings = _settings_on()

    q_tile = make_question(
        "GEO01",
        "Identify the extra 2x2-degree tile needed to complete Alder Basin coverage.",
        "Alder Basin 2021.",
        ["R", "B"],
    )
    rec = prov.recognize(q_tile, sources, tmp_path, (), settings)
    row_areas, method = row_pixel_areas_m2(rec.dataset.rasters[0].image, rec.dataset.rasters[0].crs_info)
    assert method == "wgs84_geodesic"
    assert row_areas is not None and row_areas[0] < row_areas[-1]

    ft = part_facts(rec, q_tile.question, rec.sure_kinds(q_tile.question), _NoAsk(), settings.answering)
    assert "N50E006" in ft[0].sentence
    assert "north" in ft[0].sentence


def test_mercator_emits_counts_only_no_area(tmp_path: Path):
    """Web Mercator (EPSG:3857) must NOT compute areas — counts and count shares only."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    meta = gdal_xml({"code_table": "1 Marsh\n2 Sand", "epoch_begin": "2020-01-01"})
    write_geotiff(src_dir / "wm.tif", [[1, 1, 2, 2], [1, 2, 2, 2]],
                  origin_x=0.0, origin_y=200.0, scale_x=50.0, scale_y=50.0,
                  epsg=3857, geographic=False, unit_code=9001, gdal_metadata=meta)
    sources = {"R": make_source(tmp_path, "sources/wm.tif", "R")}
    prov = ClassGridProvider()
    q = make_question("WM01", "Tally Marsh cells and percentage in this raster.", "", ["R"])
    rec = prov.recognize(q, sources, tmp_path, (), _settings_on())
    facts = part_facts(rec, q.question, rec.sure_kinds(q.question), _NoAsk(), _settings_on().answering)
    assert "3 cells" in facts[0].sentence
    assert "37.50%" in facts[0].sentence
    assert "km²" not in facts[0].sentence


def test_meta_and_scope_and_rounding_half_up(projected_dataset):
    data_dir, sources = projected_dataset
    settings = _settings_on()
    prov = ClassGridProvider()
    sids = list(sources)

    # Known & unknown legend code lookup
    q_code = make_question("SYN11", "Does class code 102 denote a likelihood score?", "", sids)
    rec = prov.recognize(q_code, sources, data_dir, (), settings)
    fc = part_facts(rec, q_code.question, rec.sure_kinds(q_code.question), _NoAsk(), settings.answering)
    assert "Quarry" in fc[0].sentence and "102" in fc[0].keys

    q_unk = make_question("SYN12", "Look up meaning of raster code 999.", "", sids)
    rec_u = prov.recognize(q_unk, sources, data_dir, (), settings)
    fu = part_facts(rec_u, q_unk.question, rec_u.sure_kinds(q_unk.question), _NoAsk(), settings.answering)
    assert "no entry" in fu[0].sentence

    # Companion JSON metadata dates (rewritten phrasing A3, invented keys A2)
    q_bm = make_question(
        "SYN13",
        "In the companion JSON for the wards, distinguish the 2024 packaging timestamp from the survey vintage year.",
        "",
        sids,
    )
    rec_b = prov.recognize(q_bm, sources, data_dir, (), settings)
    fb = part_facts(rec_b, q_bm.question, rec_b.sure_kinds(q_bm.question), _NoAsk(), settings.answering)
    assert fb[0].name == "boundary_metadata_dates"
    assert "2019" in fb[0].sentence and "May 03, 2024" in fb[0].sentence
    assert all(_resolve_ref(data_dir, rec_b, r, settings.readers) for r in fb[0].refs)

    # Verified unavailable population data
    q_pop = make_question("SYN14", "Estimate Orchard square metres per inhabitant inside Northward.", "", sids)
    rec_p = prov.recognize(q_pop, sources, data_dir, (), settings)
    fp = part_facts(rec_p, q_pop.question, rec_p.sure_kinds(q_pop.question), _NoAsk(), settings.answering)
    assert "cannot" in fp[0].sentence.lower()
    assert "no population" in fp[0].sentence.lower()

    # Exact half-way rounding check (ROUND_HALF_UP)
    assert fmt_decimal(1.25, 1) == "1.3"
    assert fmt_decimal(1.35, 1) == "1.4"
    assert fmt_decimal(float("nan"), 2) is None
    assert fmt_decimal(float("inf"), 2) is None
    assert fmt_decimal(1e25, 2) is None


def test_uint8_transitions_nominal_broad_veg_crop_meta_and_text_legend(tmp_path: Path):
    """Covers uint8 tiled transitions, nominal vs geodesic check, broad vegetation (colloquial & official names),
    window vs boundary, TIFFTAG_DATETIME + invented metadata dates, confidence refusal, text-doc legend, and facts()."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    grid_a = [
        [1, 1, 2, 3],
        [1, 2, 2, 3],
        [4, 4, 2, 3],
        [4, 4, 5, 5],
    ]
    grid_b = [
        [1, 2, 2, 3],
        [1, 1, 2, 3],
        [4, 4, 2, 3],
        [4, 4, 5, 5],
    ]
    # Use invented keys AND GDAL standard TIFFTAG_DATETIME
    m_a = gdal_xml({"capture_from": "2019-01-01", "TIFFTAG_DATETIME": "2020:02:01 09:00:00", "model_rev": "R1"})
    m_b = gdal_xml({"capture_from": "2021-01-01", "exported_at": "2022-03-04 10:00:00", "model_rev": "R2"})
    write_geotiff(src_dir / "basin_2019.tif", grid_a, origin_x=10.0, origin_y=46.0, scale_x=0.01, scale_y=0.01,
                  epsg=4326, geographic=True, unit_code=None, bits=8, tiled=True, tile_size=2, gdal_metadata=m_a)
    write_geotiff(src_dir / "basin_2021.tif", grid_b, origin_x=10.0, origin_y=46.0, scale_x=0.01, scale_y=0.01,
                  epsg=4326, geographic=True, unit_code=None, bits=8, tiled=True, tile_size=2, gdal_metadata=m_b)
    # Legend supplied only in a companion text document mentioning both raster stems
    (src_dir / "guide.txt").write_text(
        "Documentation for basin_2019 and basin_2021.\n\n"
        "Legend:\n"
        "1 Forest\n"
        "2 Meadow\n"
        "3 Farmland\n"
        "4 Built structure\n"
        "5 Lake\n\n"
        "Single-band categorical files carry no confidence probabilities.\n"
        "Production timestamps mark file export rather than observation year.\n",
        encoding="utf-8",
    )
    # Boundary covering only top-left 2x2 cells (lon 10.0..10.02, lat 45.98..46.0)
    write_json(src_dir / "valley.geojson", {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"valley_label": "Cedar Valley"},
            "geometry": {"type": "Polygon", "coordinates": [[[10.0, 45.98], [10.02, 45.98], [10.02, 46.0], [10.0, 46.0], [10.0, 45.98]]]},
        }],
    })
    sources = {
        "A": make_source(tmp_path, "sources/basin_2019.tif", "A"),
        "B": make_source(tmp_path, "sources/basin_2021.tif", "B"),
        "G": make_source(tmp_path, "sources/guide.txt", "G"),
        "V": make_source(tmp_path, "sources/valley.geojson", "V"),
    }
    prov = ClassGridProvider()
    settings = _settings_on()
    sids = ["A", "B", "G", "V"]

    # uint8 transition on tiled rasters: (1->2: 1 cell, 2->1: 1 cell -> 2 of 4 = 50.00% changed)
    q_tr = make_question(
        "U1",
        "Across Cedar Valley from 2019 to 2021, what percentage of valid pixels changed class?",
        "Cedar Valley 2019 versus 2021.",
        sids,
    )
    rec = prov.recognize(q_tr, sources, tmp_path, (), settings)
    ft = rec.facts(_NoAsk())
    assert "50.00%" in ft[0].sentence and "2 of 4" in ft[0].sentence

    # Nominal vs geodesic check (1000000 m² nominal vs actual ~0.01 deg cells at 46N)
    q_nom = make_question(
        "U2",
        "Check Cedar Valley Forest area against a fixed 1000000 m2 per cell assumption.",
        "Cedar Valley 2021.",
        sids,
    )
    rec2 = prov.recognize(q_nom, sources, tmp_path, (), settings)
    f2 = part_facts(rec2, q_nom.question, rec2.sure_kinds(q_nom.question), _NoAsk(), settings.answering)
    assert "WGS84 geodesic pixel areas" in f2[0].sentence and "1000000 m²" in f2[0].sentence

    # A1 paraphrase proof #3 + A3 rewritten: broad vegetation with colloquial ("farm") AND official ("Farmland")
    # class names MUST route identically to broad_vegetation_totals!
    for idx, qtxt in enumerate((
        "Compute vegetative cover across Cedar Valley with farm plots omitted versus retained.",
        "Report total green foliage in Cedar Valley omitting Farmland versus retaining Farmland.",
    ), start=1):
        q_veg = make_question(f"U3_{idx}", qtxt, "Cedar Valley 2021.", sids)
        rec3 = prov.recognize(q_veg, sources, tmp_path, (), settings)
        ks3 = rec3.sure_kinds(q_veg.question)
        assert ks3[0] == "class_stats"
        f3 = part_facts(rec3, q_veg.question, ks3, _NoAsk(), settings.answering)
        assert f3[0].name == "broad_vegetation_totals"
        assert "non-crop vegetation" in f3[0].sentence and "100.00%" in f3[0].sentence

    # Window vs boundary check (A3 rewritten)
    q_crop = make_question(
        "U4",
        "Contrast the unmasked rectangular raster window total against cells inside the Cedar Valley polygon.",
        "Cedar Valley 2021.",
        sids,
    )
    rec4 = prov.recognize(q_crop, sources, tmp_path, (), settings)
    f4 = part_facts(rec4, q_crop.question, rec4.sure_kinds(q_crop.question), _NoAsk(), settings.answering)
    assert f4[0].name == "crop_vs_boundary"
    assert "16 valid cells" in f4[0].sentence and "4 valid cells" in f4[0].sentence

    # A1 paraphrase proof #4: metadata question mentioning a word matching a legend class ("Built" -> class 4,
    # "Forest" -> class 1) MUST route to raster_meta, NEVER class_stats!
    for idx, qtxt in enumerate((
        "The GeoTIFF file was built in 2022; which reference year does the raster represent?",
        "When was the Forest raster exported according to its 2022 file timestamp?",
        "Check the 2020 TIFFTAG_DATETIME production date versus observation year for basin_2019.",
    ), start=1):
        q_dt = make_question(f"U5_{idx}", qtxt, "", sids)
        rec5 = prov.recognize(q_dt, sources, tmp_path, (), settings)
        ks5 = rec5.sure_kinds(q_dt.question)
        assert ks5[0] == "raster_meta", f"Misrouted metadata question to {ks5}: {qtxt}"
        f5 = part_facts(rec5, q_dt.question, ks5, _NoAsk(), settings.answering)
        assert f5[0].name == "raster_reference_vs_creation"

    # Confidence filtering refusal (A3 rewritten)
    q_cf = make_question(
        "U6",
        "Is it possible to drop low-confidence pixels below an 85% certainty threshold using these files?",
        "",
        sids,
    )
    rec6 = prov.recognize(q_cf, sources, tmp_path, (), settings)
    f6 = part_facts(rec6, q_cf.question, rec6.sure_kinds(q_cf.question), _NoAsk(), settings.answering)
    assert "cannot" in f6[0].sentence.lower() and "single-band" in f6[0].sentence.lower()


def test_three_distinct_formulations_per_kind(projected_dataset):
    """A1 generality proof: >=3 completely distinct invented formulations for EVERY one of the 5 kinds."""
    data_dir, sources = projected_dataset
    settings = _settings_on()
    prov = ClassGridProvider()
    sids = list(sources)
    ctx_2018 = "Northward 2018. Area precision 0.001 km²; share precision 0.01%."
    ctx_pair = "Northward 2018 versus 2022. Area precision 0.0001 km²; share precision 0.01%."

    cases: list[tuple[str, str, list[tuple[str, str]]]] = [
        ("class_stats", ctx_2018, [
            ("How many hectares of Quarry exist inside Northward?", "class_area_share"),
            ("Give the percentage of Heath within Northward for 2018.", "class_area_share"),
            ("Compare Orchard share across Northward and Southward in 2018.", "multi_area_compare"),
        ]),
        ("boundary_coverage", ctx_2018, [
            ("What portion of Southward is covered by the raster extent?", "vector_coverage_pct"),
            ("Which border of Southward extends outside the raster coverage?", "gap_direction"),
            ("Does summing the whole rectangular window overstate Northward?", "crop_vs_boundary"),
        ]),
        ("edition_change", ctx_pair, [
            ("How much did Quarry expand inside Northward from 2018 to 2022?", "class_edition_delta"),
            ("Count Northward cells where Orchard became Quarry.", "class_transition"),
            ("Should we reproject the 2018 and 2022 Northward rasters before overlaying pixels?", "grid_alignment"),
        ]),
        ("raster_meta", "", [
            ("What category corresponds to integer code 104 in the raster legend?", "legend_code"),
            ("Distinguish the 2024 packaged timestamp from the ward survey vintage in the JSON metadata.", "boundary_metadata_dates"),
            ("What reference period does the 2023 rendered GeoTIFF timestamp correspond to?", "raster_reference_vs_creation"),
        ]),
        ("doc_scope", ctx_2018, [
            ("Can these rasters screen pixels by posterior reliability above 90%?", "no_confidence_data"),
            ("Compute Orchard square metres per household inside Northward.", "unsupported_external_data"),
            ("Explain the definition of the Quarry label from the accompanying notes.", "product_notes"),
        ]),
    ]

    for expected_kind, ctx, prompts in cases:
        for idx, (qtxt, expected_fact) in enumerate(prompts, start=1):
            q = make_question(f"K_{expected_kind}_{idx}", qtxt, ctx, sids)
            rec = prov.recognize(q, sources, data_dir, (), settings)
            assert rec is not None
            ks = rec.sure_kinds(q.question)
            assert ks[0] == expected_kind, f"Expected {expected_kind}, got {ks} for: {qtxt}"
            fs = part_facts(rec, q.question, ks, _NoAsk(), settings.answering)
            assert fs and fs[0].name == expected_fact, f"Expected {expected_fact}, got {fs[0].name if fs else None} for: {qtxt}"
