"""Comprehensive synthetic and robustness tests for the paged CityJSON building catalog family (`pagedcat`).

Uses completely invented CityJSON 2.0 fixtures with distinct schema names,
distinct projected CRS (EPSG:25832 from VERIFIED_CRS_TABLE), and distinct
question phrasings to prove generality and test all safety/error boundaries.
"""

import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import FAMILY_FLAGS, PROVIDER_PREFIXES, load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.dataset import Question, Source
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.provider import NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.pagedcat import load as pagedcat_load
from genai_skopje.pagedcat.geometry import polygon_area_2d, polygon_area_3d, ring_vector_area, solid_volume
from genai_skopje.pagedcat.load import SurfaceGeometry, resolve_crs, resolve_crs_units, safe_float, safe_int
from genai_skopje.pagedcat.provider import PagedcatProvider, _Recognized


def _write_source(tmp_path: Path, source_id: str, filename: str, payload: bytes | str) -> Source:
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    path = tmp_path / filename
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    return Source(source_id, filename, "test", filename, "Synthetic Org", "CC-BY-4.0", len(data), digest)


def _prism_feature(
    bld_id: str,
    width: float,
    depth: float,
    wall_h: float,
    ridge_h: float,
    *,
    scale: float = 0.01,
    translate: tuple[float, float, float] = (500000.0, 5200000.0, 0.0),
    tilt_a: float = 30.0,
    az_a: float = 135.0,
    tilt_b: float = 30.0,
    az_b: float = 315.0,
    extra_attrs: dict | None = None,
) -> dict:
    """Create a synthetic gabled-roof CityJSONFeature with exact LoD 1.2 box and LoD 2.2 pitched solid."""
    tx, ty, tz = translate
    raw_verts = [
        # Base rectangle z = 0 (indices 0..3)
        (0.0, 0.0, 0.0),
        (width, 0.0, 0.0),
        (width, depth, 0.0),
        (0.0, depth, 0.0),
        # Eaves rectangle z = wall_h (indices 4..7)
        (0.0, 0.0, wall_h),
        (width, 0.0, wall_h),
        (width, depth, wall_h),
        (0.0, depth, wall_h),
        # Ridge line along y = depth/2 at z = ridge_h (indices 8..9)
        (0.0, depth / 2.0, ridge_h),
        (width, depth / 2.0, ridge_h),
        # LoD 1.2 flat top at z = ridge_h (indices 10..13)
        (0.0, 0.0, ridge_h),
        (width, 0.0, ridge_h),
        (width, depth, ridge_h),
        (0.0, depth, ridge_h),
    ]
    q_verts = [
        [round((x - tx) / scale), round((y - ty) / scale), round((z - tz) / scale)]
        for x, y, z in raw_verts
    ]

    # LoD 1.2 closed box (0..width x 0..depth x 0..ridge_h) -> exact volume = width * depth * ridge_h
    lod12_shell = [
        [[0, 3, 2, 1]],       # ground
        [[0, 1, 11, 10]],     # south wall
        [[1, 2, 12, 11]],     # east wall
        [[2, 3, 13, 12]],     # north wall
        [[3, 0, 10, 13]],     # west wall
        [[10, 11, 12, 13]],   # flat roof
    ]
    lod12_sem = {
        "surfaces": [{"type": "GroundSurface"}, {"type": "WallSurface"}, {"type": "RoofSurface"}],
        "values": [[0, 1, 1, 1, 1, 2]],
    }

    # LoD 2.2 closed gabled prism -> exact volume = width * depth * (wall_h + (ridge_h - wall_h) / 2)
    lod22_shell = [
        [[0, 3, 2, 1]],            # ground
        [[0, 1, 5, 4]],            # south wall
        [[1, 2, 6, 9, 5]],         # east gable wall
        [[2, 3, 7, 6]],            # north wall
        [[3, 0, 4, 8, 7]],         # west gable wall
        [[4, 5, 9, 8]],            # south roof slope
        [[6, 7, 8, 9]],            # north roof slope
    ]
    lod22_sem = {
        "surfaces": [
            {"type": "GroundSurface"},
            {"type": "WallSurface"},
            {"type": "RoofSurface", "slope_deg": tilt_a, "compass_deg": az_a},
            {"type": "RoofSurface", "slope_deg": tilt_b, "compass_deg": az_b},
        ],
        "values": [[0, 1, 1, 1, 1, 2, 3]],
    }

    attrs = {
        "footprint_area": round(width * depth, 2),
        "flat_roof_area": 0.0,
        "sloped_roof_area": round(width * depth * 1.3, 2),
        "roof_min_z": wall_h,
        "roof_max_z": ridge_h,
        "crest_height": ridge_h,
        "crest_count": 1,
        "built_year": 1954,
        "registry_timestamp": "2025-02-14T11:20:00Z",
        "valid_from": "2025-02-10",
        "est_volume_lod22": round(width * depth * (wall_h + (ridge_h - wall_h) / 2.0) + 0.3, 2),
    }
    if extra_attrs:
        attrs.update(extra_attrs)

    part_id = f"{bld_id}-p0"
    return {
        "type": "CityJSONFeature",
        "id": bld_id,
        "vertices": q_verts,
        "CityObjects": {
            bld_id: {
                "type": "Building",
                "attributes": attrs,
                "children": [part_id],
                "geometry": [],
            },
            part_id: {
                "type": "BuildingPart",
                "parents": [bld_id],
                "attributes": {},
                "geometry": [
                    {"type": "Solid", "lod": "1.2", "boundaries": [lod12_shell], "semantics": lod12_sem},
                    {"type": "Solid", "lod": "2.2", "boundaries": [lod22_shell], "semantics": lod22_sem},
                ],
            },
        },
    }


def _make_page(
    features: list[dict],
    *,
    matched: int = 40,
    returned: int = 5,
    has_next: bool = True,
    crs: str = "https://www.opengis.net/def/crs/EPSG/0/25832",
    scale: float = 0.01,
    translate: tuple[float, float, float] = (500000.0, 5200000.0, 0.0),
) -> dict:
    links = [{"rel": "self", "href": "https://example.invalid/items?offset=0"}]
    if has_next:
        links.append({"rel": "next", "href": "https://example.invalid/items?offset=5"})
    return {
        "type": "FeatureCollection",
        "numberMatched": matched,
        "numberReturned": returned,
        "links": links,
        "metadata": {
            "type": "CityJSON",
            "version": "2.0",
            "transform": {"scale": [scale, scale, scale], "translate": list(translate)},
            "metadata": {"referenceSystem": crs},
            "CityObjects": {},
            "vertices": [],
        },
        "features": features,
    }


def _synth_catalog(tmp_path: Path) -> tuple[dict[str, Source], tuple[str, ...]]:
    # BLD.ALPHA.100001: 10 x 8, wall=6, ridge=9 -> LoD1.2 vol=720, LoD2.2 vol=600,
    # roof slope hypotenuse = sqrt(4^2 + 3^2) = 5 -> each slope 10*5=50, total 3D roof=100, 2D roof=80.
    f1 = _prism_feature("BLD.ALPHA.100001", 10.0, 8.0, 6.0, 9.0, tilt_a=36.87, az_a=140.0, tilt_b=36.87, az_b=320.0)
    # BLD.ALPHA.100002: duplicate on both pages! 12 x 6, wall=5, ridge=8 -> LoD1.2 vol=576, LoD2.2 vol=468
    f2_a = _prism_feature("BLD.ALPHA.100002", 12.0, 6.0, 5.0, 8.0, tilt_a=45.0, az_a=150.0, tilt_b=45.0, az_b=330.0)
    f2_b = _prism_feature("BLD.ALPHA.100002", 12.0, 6.0, 5.0, 8.0, tilt_a=45.0, az_a=150.0, tilt_b=45.0, az_b=330.0,
                          translate=(500100.0, 5200100.0, 1.0))
    # BLD.ALPHA.100003: has crest_height = null and crest_count = 0, outside screen tilt
    f3 = _prism_feature("BLD.ALPHA.100003", 8.0, 6.0, 4.0, 4.5, tilt_a=5.0, az_a=120.0, tilt_b=5.0, az_b=300.0,
                        translate=(500100.0, 5200100.0, 1.0),
                        extra_attrs={"crest_height": None, "crest_count": 0, "built_year": 1912})

    p1 = _make_page([f1, f2_a], matched=42, returned=3, has_next=True)
    p2 = _make_page([f2_b, f3], matched=39, returned=4, has_next=True, translate=(500100.0, 5200100.0, 1.0))
    s1 = _write_source(tmp_path, "SRC_p1", "catalog_page_1.json", json.dumps(p1))
    s2 = _write_source(tmp_path, "SRC_p2", "catalog_page_2.json", json.dumps(p2))
    return {"SRC_p1": s1, "SRC_p2": s2}, ("SRC_p1", "SRC_p2")


def _settings(pagedcat_on: bool = True, **overrides):
    base = load_run_settings()
    return replace(base, answering=replace(base.answering, family_pagedcat=pagedcat_on, **overrides))


def _ask(sources: dict[str, Source], sids: tuple[str, ...], question: str, context: str = "",
         tmp_path: Path | None = None, **overrides):
    q = Question("q-synth", "c1", "buildings", question, context, sids)
    st = _settings(True, **overrides)
    rec = PagedcatProvider().recognize(q, sources, tmp_path or Path("."), (), st)
    return rec, st


# ------------------------------------------------------------------ 1. Generality across all 5 kinds

def test_catalog_inventory_counts_and_completeness(tmp_path: Path) -> None:
    sources, sids = _synth_catalog(tmp_path)
    # Distinct building count across pages
    rec, st = _ask(sources, sids, "How many distinct buildings appear across these catalog pages?", "", tmp_path)
    assert rec is not None
    facts = part_facts(rec, rec.parts[0], rec.sure_kinds(rec.parts[0]), None, st.answering)
    assert facts and "3 distinct buildings" in facts[0].sentence
    assert "3" in facts[0].keys
    assert all(rec.locate(ref) is not None for ref in facts[0].refs)

    # Completeness question
    rec2, st2 = _ask(sources, sids, "Do these pages provide a complete building inventory?", "", tmp_path)
    assert rec2 is not None
    facts2 = part_facts(rec2, rec2.parts[0], rec2.sure_kinds(rec2.parts[0]), None, st2.answering)
    assert facts2 and "not a complete" in facts2[0].sentence
    assert "42" in facts2[0].keys


def test_mesh_volume_single_and_lod_comparison(tmp_path: Path) -> None:
    sources, sids = _synth_catalog(tmp_path)
    ctx = "Target structure: BLD.ALPHA.100001. Round volumes to one decimal place and shares to one decimal."

    # Single LoD volume: exact = 10 * 8 * (6 + 1.5) = 600.0 m³
    rec, st = _ask(sources, sids, "Compute the enclosed 3D volume at LoD 2.2 from the decoded coordinates.", ctx, tmp_path)
    facts = part_facts(rec, rec.parts[0], rec.sure_kinds(rec.parts[0]), None, st.answering)
    assert facts and "600.0 m³" in facts[0].sentence
    assert "catalog_page_1.json" in facts[0].sentence
    assert "600.0" in facts[0].keys

    # LoD 2.2 vs LoD 1.2: 600.0 vs 720.0 -> 120.0 m³ smaller, 16.7% reduction
    rec2, st2 = _ask(sources, sids, "Compare enclosed volume at LoD 2.2 against volume at LoD 1.2 in percent.", ctx, tmp_path)
    facts2 = part_facts(rec2, rec2.parts[0], rec2.sure_kinds(rec2.parts[0]), None, st2.answering)
    assert facts2 and "120.0 m³" in facts2[0].sentence and "16.7%" in facts2[0].sentence
    assert "600.0 m³" in facts2[0].sentence and "720.0 m³" in facts2[0].sentence
    assert "120.0" in facts2[0].keys and "16.7" in facts2[0].keys


def test_roof_surface_3d_2d_and_attributes(tmp_path: Path) -> None:
    sources, sids = _synth_catalog(tmp_path)
    ctx = "Target structure: BLD.ALPHA.100001. Give areas to one decimal place and shares to one decimal."

    # Exact 3D roof = 100.0 m², 2D top-down = 80.0 m², missed = 20.0 m² (20.0%)
    rec, st = _ask(sources, sids, "What is the 3D roof surface area in LoD 2.2? Does adding published roof area attributes match?", ctx, tmp_path)
    assert len(rec.parts) == 2
    f_p1 = part_facts(rec, rec.parts[0], rec.sure_kinds(rec.parts[0]), None, st.answering)
    assert f_p1 and "100.0 m²" in f_p1[0].sentence and "100.0" in f_p1[0].keys
    f_p2 = part_facts(rec, rec.parts[1], rec.sure_kinds(rec.parts[1]), None, st.answering)
    assert f_p2 and "104.00 m²" in f_p2[0].sentence and "4.0 m²" in f_p2[0].sentence

    # Top-down percentage shortfall
    rec2, st2 = _ask(sources, sids, "What share of the roof surface would a horizontal top-down area miss?", ctx, tmp_path)
    f_td = part_facts(rec2, rec2.parts[0], rec2.sure_kinds(rec2.parts[0]), None, st2.answering)
    assert f_td and "20.0%" in f_td[0].sentence and "20.0" in f_td[0].keys


def test_roof_screen_pv_and_energy_yield_scan(tmp_path: Path) -> None:
    sources, sids = _synth_catalog(tmp_path)
    # Screen: slope_deg 20-50 and compass_deg 100-180 -> passes south slope of BLD 1 (50.0 m²)
    # and south slope of BLD 2 (12 * sqrt(3^2 + 3^2) = 12 * 4.24264069 = 50.911688 m²); BLD 3 fails tilt=5.
    # Total passing = 100.911688 m² -> panel 50% = 50.455844 m² -> 200 Wp/m² = 10.091169 kWp -> 10.09 kWp.
    ctx = ("Deduplicate buildings across pages. Filter slope_deg 20-50 and compass_deg 100-180. "
           "Panel coverage 50%, rated 200 Wp/m². Report areas and kWp to two decimals.")

    rec, st = _ask(sources, sids, "Compute total screened roof area under the tilt/azimuth filter and resulting peak panel capacity.", ctx, tmp_path)
    facts = part_facts(rec, rec.parts[0], rec.sure_kinds(rec.parts[0]), None, st.answering)
    assert facts and "100.91 m²" in facts[0].sentence and "10.09 kWp" in facts[0].sentence
    assert "100.91" in facts[0].keys and "10.09" in facts[0].keys

    # Energy yield absent: scans keys + values, reports 0 matches + computed capacity, no unchecked claims or canned advice
    rec2, st2 = _ask(sources, sids, "Is annual electricity yield in kWh present in these catalog files?", ctx, tmp_path)
    facts2 = part_facts(rec2, rec2.parts[0], rec2.sure_kinds(rec2.parts[0]), None, st2.answering)
    assert facts2
    sent_low = facts2[0].sentence.lower()
    assert "0 fields or values" in sent_low
    assert "100.91 m²" in facts2[0].sentence and "10.09 kWp" in facts2[0].sentence
    assert "shading" not in sent_low and "performance" not in sent_low and "cannot" not in sent_low

    # Energy yield present in an attribute VALUE (not just a key) -> positive match reported
    f_yield = _prism_feature(
        "BLD.YIELD.300001", 10.0, 8.0, 6.0, 9.0,
        tilt_a=36.87, az_a=140.0, tilt_b=36.87, az_b=320.0,
        extra_attrs={"notes": "measured output 950 kWh per year"},
    )
    p_yield = _make_page([f_yield], matched=1, returned=1, has_next=False)
    s_yield = _write_source(tmp_path, "SRC_y", "yield_page.json", json.dumps(p_yield))
    rec3, st3 = _ask({"SRC_y": s_yield}, ("SRC_y",), "Is annual electricity yield in kWh present in this catalog?", ctx, tmp_path)
    facts3 = part_facts(rec3, rec3.parts[0], rec3.sure_kinds(rec3.parts[0]), None, st3.answering)
    assert facts3 and "found 1 matching" in facts3[0].sentence.lower()
    assert "BLD.YIELD.300001:notes=measured output 950 kWh per year" in facts3[0].sentence

    # Energy yield present in page metadata VALUE -> positive match reported
    f_plain = _prism_feature("BLD.META.300002", 10.0, 8.0, 6.0, 9.0, tilt_a=36.87, az_a=140.0, tilt_b=36.87, az_b=320.0)
    p_meta = _make_page([f_plain], matched=1, returned=1, has_next=False)
    p_meta["metadata"]["metadata"]["summary"] = "includes annual solar irradiance map"
    s_meta = _write_source(tmp_path, "SRC_ym", "meta_yield.json", json.dumps(p_meta))
    rec4, st4 = _ask({"SRC_ym": s_meta}, ("SRC_ym",), "Is annual electricity yield in kWh present in this catalog?", ctx, tmp_path)
    facts4 = part_facts(rec4, rec4.parts[0], rec4.sure_kinds(rec4.parts[0]), None, st4.answering)
    assert facts4 and "found 1 matching" in facts4[0].sentence.lower()
    assert "meta_yield.json:metadata_value:" in facts4[0].sentence

    # Energy yield present in surface semantics VALUE -> positive match reported
    f_surf_y = _prism_feature("BLD.SURF.300003", 10.0, 8.0, 6.0, 9.0, tilt_a=36.87, az_a=140.0, tilt_b=36.87, az_b=320.0)
    f_surf_y["CityObjects"]["BLD.SURF.300003-p0"]["geometry"][1]["semantics"]["surfaces"][2]["tag"] = "weather station"
    p_surf = _make_page([f_surf_y], matched=1, returned=1, has_next=False)
    s_surf = _write_source(tmp_path, "SRC_ys", "surf_yield.json", json.dumps(p_surf))
    rec5, st5 = _ask({"SRC_ys": s_surf}, ("SRC_ys",), "Is annual electricity yield in kWh present in this catalog?", ctx, tmp_path)
    facts5 = part_facts(rec5, rec5.parts[0], rec5.sure_kinds(rec5.parts[0]), None, st5.answering)
    assert facts5 and "found 1 matching" in facts5[0].sentence.lower()
    assert "BLD.SURF.300003:surface:tag=weather station" in facts5[0].sentence
    assert "not applicable" not in rec5.notes.lower() and "never zero" not in rec5.notes.lower()


def test_building_attributes_null_and_dates(tmp_path: Path) -> None:
    sources, sids = _synth_catalog(tmp_path)

    # Null attribute audit on BLD.ALPHA.100003 (has 2 RoofSurface faces)
    rec, st = _ask(sources, sids, "Building 100003 has a null crest value; inspect its record and roof geometry.", "", tmp_path)
    facts = part_facts(rec, rec.parts[0], rec.sure_kinds(rec.parts[0]), None, st.answering)
    assert facts and "crest_height = null" in facts[0].sentence and "crest_count = 0" in facts[0].sentence
    assert "2 RoofSurface" in facts[0].sentence
    assert "therefore" not in facts[0].sentence.lower() and "supported" not in facts[0].sentence.lower()
    assert "null" in facts[0].keys and "2 RoofSurface" in facts[0].keys

    # Null attribute audit when RoofSurface count is actually 0
    f_ref = _prism_feature("BLD.NOROOF.400001", 10.0, 8.0, 6.0, 9.0)
    f_zero_roof = _prism_feature(
        "BLD.NOROOF.400002", 8.0, 6.0, 4.0, 4.5,
        extra_attrs={"crest_height": None, "crest_count": 0},
    )
    # Remove all RoofSurface semantics from BLD.NOROOF.400002
    part_obj = f_zero_roof["CityObjects"]["BLD.NOROOF.400002-p0"]
    for g in part_obj["geometry"]:
        for surf in g["semantics"]["surfaces"]:
            if surf.get("type") == "RoofSurface":
                surf["type"] = "WallSurface"
    p_nr = _make_page([f_ref, f_zero_roof], matched=2, returned=2, has_next=False)
    s_nr = _write_source(tmp_path, "SRC_nr", "no_roof_page.json", json.dumps(p_nr))
    rec_nr, st_nr = _ask({"SRC_nr": s_nr}, ("SRC_nr",), "Building 400002 has a null crest value; inspect its record and roof geometry.", "", tmp_path)
    facts_nr = part_facts(rec_nr, rec_nr.parts[0], rec_nr.sure_kinds(rec_nr.parts[0]), None, st_nr.answering)
    assert facts_nr and "crest_height = null" in facts_nr[0].sentence
    assert "0 RoofSurface faces" in facts_nr[0].sentence
    assert "therefore" not in facts_nr[0].sentence.lower()
    assert "0 RoofSurface" in facts_nr[0].keys

    # Date vs construction year audit on BLD.ALPHA.100001
    rec2, st2 = _ask(sources, sids, "Record 100001 shows a February 2025 date; what construction year is recorded?", "", tmp_path)
    facts2 = part_facts(rec2, rec2.parts[0], rec2.sure_kinds(rec2.parts[0]), None, st2.answering)
    assert facts2 and "built_year = 1954" in facts2[0].sentence and "2025-02-14" in facts2[0].sentence
    assert "1954" in facts2[0].keys and "2025-02-14" in facts2[0].keys


# ------------------------------------------------------------------ 2. Strict refusal, CRS, malformed & boundary tests

def test_refuses_unrelated_question_even_when_pages_present(tmp_path: Path) -> None:
    sources, sids = _synth_catalog(tmp_path)
    q = Question("q-bus", "c1", "transport", "When does the next bus leave the central station?", "", sids)
    with pytest.raises(NotRecognized):
        PagedcatProvider().recognize(q, sources, tmp_path, (), _settings(True))


def test_refuses_non_cityjson_files(tmp_path: Path) -> None:
    s = _write_source(tmp_path, "SRC_g", "plain.json", json.dumps({"type": "FeatureCollection", "features": []}))
    q = Question("q-plain", "c1", "buildings", "Count distinct buildings across these catalog pages.", "", ("SRC_g",))
    with pytest.raises(NotRecognized, match="no_pagedcat_pages"):
        PagedcatProvider().recognize(q, {"SRC_g": s}, tmp_path, (), _settings(True))


def test_unverified_or_geographic_crs_blocks_metric_geometry(tmp_path: Path) -> None:
    feat = _prism_feature("BLD.GEO.200001", 10.0, 8.0, 6.0, 9.0)
    page = _make_page([feat], crs="https://www.opengis.net/def/crs/EPSG/0/4326")
    s = _write_source(tmp_path, "SRC_geo", "geo_page.json", json.dumps(page))
    q = Question("q-geo", "c1", "buildings", "Compute enclosed volume at LoD 2.2 for BLD.GEO.200001.", "", ("SRC_geo",))
    # Metric volume cannot be computed for geographic EPSG:4326 -> NotRecognized (no computed fact)
    with pytest.raises(NotRecognized, match="no_fact"):
        PagedcatProvider().recognize(q, {"SRC_geo": s}, tmp_path, (), _settings(True))


def test_non_metre_vertical_unit_rejects_3d_geometry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_table = {
        "EPSG:99991": {"kind": "projected", "unit": "metre", "vertical_unit": "foot", "name": "Synthetic metre+foot"},
        "EPSG:99992": {"kind": "projected", "unit": "metre", "name": "Synthetic missing vertical_unit"},
    }
    monkeypatch.setattr(pagedcat_load, "_extra_crs_table", lambda: fake_table)
    assert resolve_crs_units("EPSG:99991") == ("EPSG:99991", True, False)
    assert resolve_crs("EPSG:99991") == ("EPSG:99991", False)
    assert resolve_crs_units("EPSG:99992") == ("EPSG:99992", True, False)
    assert resolve_crs("EPSG:99992") == ("EPSG:99992", False)

    feat = _prism_feature("BLD.VFT.500001", 10.0, 8.0, 6.0, 9.0)
    page = _make_page([feat], crs="https://www.opengis.net/def/crs/EPSG/0/99991")
    s = _write_source(tmp_path, "SRC_vft", "vft_page.json", json.dumps(page))
    # 3D volume and 3D roof area must be rejected when vertical_unit != "metre"
    q_vol = Question("q-vft-vol", "c1", "buildings", "Compute enclosed volume at LoD 2.2 for BLD.VFT.500001.", "", ("SRC_vft",))
    with pytest.raises(NotRecognized, match="no_fact"):
        PagedcatProvider().recognize(q_vol, {"SRC_vft": s}, tmp_path, (), _settings(True))
    q_roof = Question("q-vft-roof", "c1", "buildings", "Compute 3D roof surface area at LoD 2.2 for BLD.VFT.500001.", "", ("SRC_vft",))
    with pytest.raises(NotRecognized, match="no_fact"):
        PagedcatProvider().recognize(q_roof, {"SRC_vft": s}, tmp_path, (), _settings(True))
    # Non-geometric inventory count still works on the same page
    q_inv = Question("q-vft-inv", "c1", "buildings", "Count distinct buildings across these catalog pages.", "", ("SRC_vft",))
    rec = PagedcatProvider().recognize(q_inv, {"SRC_vft": s}, tmp_path, (), _settings(True))
    assert rec is not None


@pytest.mark.parametrize("bad_payload", [
    b"{broken json",
    b"\xff\xfe\xfd",
    json.dumps({"type": "FeatureCollection", "features": [], "metadata": {"type": "CityJSON", "transform": {"scale": "bad", "translate": [0, 0, 0]}}}),
    json.dumps({"type": "FeatureCollection", "numberMatched": "9" * 5000, "features": [], "metadata": {"type": "CityJSON", "transform": {"scale": [1, 1, 1], "translate": [0, 0, 0]}}}),
    json.dumps({"type": "FeatureCollection", "links": 123, "features": [], "metadata": {"type": "CityJSON", "transform": {"scale": [1, 1, 1], "translate": [0, 0, 0]}}}),
])
def test_corrupted_or_malformed_json_returns_not_recognized(tmp_path: Path, bad_payload: bytes | str) -> None:
    s = _write_source(tmp_path, "SRC_bad", "bad.json", bad_payload)
    q = Question("q-bad", "c1", "buildings", "Count distinct buildings across these catalog pages.", "", ("SRC_bad",))
    with pytest.raises(NotRecognized):
        PagedcatProvider().recognize(q, {"SRC_bad": s}, tmp_path, (), _settings(True))


@pytest.mark.parametrize("position", [
    "coordinate",
    "transform_scale",
    "transform_translate",
    "surface_slope",
    "building_attribute_volume",
    "building_attribute_roof",
    "building_attribute_elev",
])
def test_huge_400_digit_int_in_page_returns_not_recognized(tmp_path: Path, position: str) -> None:
    """A 400-digit integer in coordinates, transform, surface slope, or building attributes must yield NotRecognized."""
    huge = 10 ** 400
    extra: dict | None = None
    if position == "building_attribute_volume":
        extra = {"est_volume_lod22": huge}
    elif position == "building_attribute_roof":
        extra = {"sloped_roof_area": huge}
    elif position == "building_attribute_elev":
        extra = {"roof_max_z": huge, "crest_height": None}

    feat = _prism_feature("BLD.OVF.900001", 10.0, 8.0, 6.0, 9.0, extra_attrs=extra)
    if position == "coordinate":
        feat["vertices"][0][0] = huge
    elif position == "surface_slope":
        feat["CityObjects"]["BLD.OVF.900001-p0"]["geometry"][1]["semantics"]["surfaces"][2]["slope_deg"] = huge

    features = [feat]
    if position == "building_attribute_elev":
        features.insert(0, _prism_feature("BLD.OVF.900000", 10.0, 8.0, 6.0, 9.0, extra_attrs={"crest_height": huge}))

    page = _make_page(features, matched=len(features), returned=len(features), has_next=False)
    if position == "transform_scale":
        page["metadata"]["transform"]["scale"][0] = huge
    elif position == "transform_translate":
        page["metadata"]["transform"]["translate"][2] = -huge

    s = _write_source(tmp_path, f"SRC_ovf_{position}", f"ovf_{position}.json", json.dumps(page))
    sources = {s.source_id: s}
    if position == "surface_slope":
        q = Question("q-ovf", "c1", "buildings",
                     "Compute total screened roof area under the tilt/azimuth filter.",
                     "Filter slope_deg 20-50 and compass_deg 100-180.", (s.source_id,))
    elif position == "building_attribute_roof":
        q = Question("q-ovf", "c1", "buildings",
                     "What is the 3D roof surface area in LoD 2.2 and published roof area for BLD.OVF.900001?",
                     "", (s.source_id,))
    elif position == "building_attribute_elev":
        q = Question("q-ovf", "c1", "buildings",
                     "Building 900001 has a null crest value; inspect its record and roof geometry.",
                     "", (s.source_id,))
    else:
        q = Question("q-ovf", "c1", "buildings",
                     "Compute enclosed volume at LoD 2.2 for BLD.OVF.900001.",
                     "", (s.source_id,))

    with pytest.raises(NotRecognized, match="pagedcat_unreadable"):
        PagedcatProvider().recognize(q, sources, tmp_path, (), _settings(True))


def test_facts_for_handles_400_digit_int_in_memory_without_overflow(tmp_path: Path) -> None:
    """Directly exercises kinds.py safe_float call sites (:227, :318, :549, :710, :740) with a 400-digit integer."""
    sources, sids = _synth_catalog(tmp_path)
    st = _settings(True)
    catalog = pagedcat_load.load_catalog(
        Question("q-mem", "c1", "buildings", "Count distinct buildings.", "", sids),
        sources, tmp_path,
        max_file_bytes=st.answering.pagedcat_max_file_bytes,
        max_features=st.answering.pagedcat_max_features,
        max_vertices=st.answering.pagedcat_max_vertices,
    )
    huge = 10 ** 400
    mutated_blds = []
    for bld in catalog.buildings:
        new_attrs = dict(bld.attributes)
        if bld.building_id == "BLD.ALPHA.100001":
            new_attrs["est_volume_lod22"] = huge
            new_attrs["sloped_roof_area"] = huge
            new_attrs["roof_max_z"] = huge
        elif bld.building_id == "BLD.ALPHA.100002":
            new_attrs["crest_height"] = huge
        elif bld.building_id == "BLD.ALPHA.100003":
            new_attrs["roof_max_z"] = huge
        new_geoms = []
        for g in bld.geometries:
            new_surfs = tuple(
                {**surf, "slope_deg": huge} if surf.get("type") == "RoofSurface" and bld.building_id == "BLD.ALPHA.100001" else surf
                for surf in g.surfaces
            )
            new_geoms.append(replace(g, surfaces=new_surfs))
        mutated_blds.append(replace(bld, attributes=new_attrs, geometries=tuple(new_geoms)))

    mutated_cat = replace(
        catalog,
        buildings=tuple(mutated_blds),
        by_id={b.building_id: b for b in mutated_blds},
    )

    cases = [
        ("mesh_volume", "Compute enclosed volume at LoD 2.2 for BLD.ALPHA.100001.", ""),
        ("roof_surface", "What is the 3D roof surface area in LoD 2.2 for BLD.ALPHA.100001?", ""),
        ("roof_screen_pv", "Compute screened roof area under the tilt/azimuth filter.",
         "Filter slope_deg 20-50 and compass_deg 100-180."),
        ("building_attributes", "Building 100003 has a null crest value; inspect its record and roof geometry.", ""),
    ]
    for kind, q_text, ctx in cases:
        q = Question(f"q-mem-{kind}", "c1", "buildings", q_text, ctx, sids)
        rec = _Recognized(mutated_cat, q, st)
        facts = rec.facts_for(kind, q_text, None, 5)  # type: ignore[arg-type]
        assert isinstance(facts, list)


def test_size_and_feature_limits_at_exact_boundary(tmp_path: Path) -> None:
    sources, sids = _synth_catalog(tmp_path)
    q = Question("q-lim", "c1", "buildings", "How many distinct buildings appear across these pages?", "", sids)
    # Exact boundary: max_features = 2 succeeds (each page has 2 features); max_features = 1 fails
    rec = PagedcatProvider().recognize(q, sources, tmp_path, (), _settings(True, pagedcat_max_features=2))
    assert rec is not None
    with pytest.raises(NotRecognized, match="pagedcat_too_large"):
        PagedcatProvider().recognize(q, sources, tmp_path, (), _settings(True, pagedcat_max_features=1))

    # Byte boundary: exact max page size succeeds; 1 byte smaller fails
    max_sz = max(sources["SRC_p1"].bytes, sources["SRC_p2"].bytes)
    assert PagedcatProvider().recognize(q, sources, tmp_path, (), _settings(True, pagedcat_max_file_bytes=max_sz)) is not None
    with pytest.raises(NotRecognized, match="pagedcat_too_large"):
        PagedcatProvider().recognize(q, sources, tmp_path, (), _settings(True, pagedcat_max_file_bytes=max_sz - 1))


def test_no_redos_on_200kb_input(tmp_path: Path) -> None:
    sources, sids = _synth_catalog(tmp_path)
    st = _settings(True)
    huge = "a" * 200_000 + " how many distinct buildings across pages " + "9" * 5000
    q = Question("q-redos", "c1", "buildings", huge, "x" * 50_000, sids)
    t0 = time.perf_counter()
    rec = PagedcatProvider().recognize(q, sources, tmp_path, (), st)
    elapsed = time.perf_counter() - t0
    assert rec is not None
    assert elapsed < 1.0


def test_safe_parsers_and_geometry_helpers() -> None:
    assert safe_int("²") is None
    assert safe_int("9" * 5000) is None
    assert safe_int(True) is None
    assert safe_int("42") == 42
    assert safe_float(float("inf")) is None
    assert safe_float(float("nan")) is None
    assert safe_float(10 ** 400) is None
    assert safe_float(-(10 ** 400)) is None
    assert safe_float("9" * 400) is None
    assert safe_float("1e400") is None
    assert safe_float(True) is None
    assert safe_float("12.5") == 12.5
    assert resolve_crs("https://www.opengis.net/def/crs/EPSG/0/7415") == ("EPSG:7415", True)
    assert resolve_crs("EPSG:25832") == ("EPSG:25832", True)
    assert resolve_crs("EPSG:4326") == ("EPSG:4326", False)
    assert resolve_crs("unknown") == ("", False)

    # Polygon with hole: 10x10 outer minus 2x2 inner = 96.0
    verts = [
        (0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0), (0.0, 10.0, 0.0),
        (2.0, 2.0, 0.0), (2.0, 4.0, 0.0), (4.0, 4.0, 0.0), (4.0, 2.0, 0.0),
    ]
    assert math.isclose(polygon_area_3d([[0, 1, 2, 3], [4, 5, 6, 7]], verts), 96.0)
    assert math.isclose(polygon_area_2d([[0, 1, 2, 3], [4, 5, 6, 7]], verts), 96.0)
    assert ring_vector_area([(0.0, 0.0, 0.0)]) == (0.0, 0.0, 0.0)
    assert solid_volume(SurfaceGeometry("2.2", "Point", (), (), ()), verts) is None


# ------------------------------------------------------------------ 3. Registration & off=identical hash

def test_provider_registration_and_off_hash_invariant() -> None:
    names = [p.name for p in providers()]
    assert "pagedcat" in names
    assert "family_pagedcat" in FAMILY_FLAGS
    assert PROVIDER_PREFIXES["family_pagedcat"] == "pagedcat_"

    base = load_run_settings()
    prompts = load_prompts()
    assert base.answering.family_pagedcat is False
    # Changing pagedcat_* while family_pagedcat is off does NOT change run_hash
    tweaked = replace(base, answering=replace(base.answering, pagedcat_default_decimals=4))
    assert base.run_hash(prompts.hashes) == tweaked.run_hash(prompts.hashes)
    # Turning family_pagedcat on changes run_hash and includes pagedcat_* settings
    on_a = replace(base, answering=replace(base.answering, family_pagedcat=True))
    on_b = replace(base, answering=replace(base.answering, family_pagedcat=True, pagedcat_default_decimals=4))
    assert on_a.run_hash(prompts.hashes) != base.run_hash(prompts.hashes)
    assert on_a.run_hash(prompts.hashes) != on_b.run_hash(prompts.hashes)
