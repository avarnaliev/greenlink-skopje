"""Generality proof & end-to-end tests for all 6 schema operations of relstore on a 4-table synthetic schema."""

import math
from pathlib import Path

import pytest

from genai_skopje.families.by_part import part_facts
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import NotRecognized
from genai_skopje.locators import Key, parse_locator
from genai_skopje.readers import Input
from genai_skopje.readers.sqlite import SQLITE
from genai_skopje.relstore.catalog import _MEM_CACHE
from genai_skopje.relstore.entities import parse_word_bank
from genai_skopje.relstore.geometry import inverse_transverse_mercator, lookup_verified_crs, ring_metrics_3d
from genai_skopje.relstore.provider import RelstoreProvider
from relstore.relstorefixtures import build_synthetic_yard, make_question, make_settings


class _NoAsk:
    prompts = None

    def __call__(self, *args, **kwargs):
        raise AssertionError("relstore must never call the model")


def _run_parts(provider, q, sources, data_dir, settings, cache_dir=None):
    rec = provider.recognize(q, sources, data_dir, (), settings, cache_dir)
    assert rec is not None
    parts = split_parts(q.question, settings.answering.family_parts_max, settings.answering.family_abbreviations)
    out = []
    for part in parts:
        sk = rec.sure_kinds(part)
        assert sk
        facts = part_facts(rec, part, sk, _NoAsk(), settings.answering)
        assert facts
        out.append((sk, facts))
    return rec, out


def test_schema_discovery_four_tables_fks_and_indexes(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()
    q = make_question("Q_DISC", "Total Basin count?", "", sids)
    rec = provider.recognize(q, sources, data_dir, (), settings)
    assert rec is not None
    sc = rec.store.schema
    assert sc.entity.table == "assets"
    assert sc.entity.pk_col == "asset_id"
    assert sc.entity.ext_id_col == "asset_code"  # Chosen over unindexed `remarks` via PRAGMA index_list
    assert sc.entity.labels_col == "kind_tags"
    assert sc.entity.props_col == "payload"
    assert sc.link is not None
    assert sc.link.table == "asset_links"
    assert sc.link.pk_col == "conn_id"
    assert sc.link.start_col == "src_asset"  # Resolved from explicit FK despite dst_asset appearing first
    assert sc.link.end_col == "dst_asset"
    assert sc.link.rel_type_col == "rel_label"  # Chosen over unindexed `comment` via PRAGMA index_list
    assert sc.link.props_col is None
    assert sc.meta is not None
    assert sc.meta.table == "meta_crs"
    assert "inspections" in sc.user_tables


def test_entity_count_plain_groupby_and_distinct(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # 1. Plain count + locator resolution back to SQLITE reader
    q1 = make_question("Q_CNT", "Total Basin count?", "", sids)
    rec1, res1 = _run_parts(provider, q1, sources, data_dir, settings)
    assert res1[0][0] == ["entity_count"]
    f1 = res1[0][1][0]
    assert "assets" in f1.sentence and "Basin has 2" in f1.sentence
    assert f1.keys == ("2",)
    loc = rec1.locate(f1.refs[0])
    assert loc is not None
    parsed = parse_locator(loc[1])
    assert isinstance(parsed, Key)
    resolved = SQLITE.resolve(Input.from_path(data_dir / sources["S_DB"].file), parsed, settings.readers)
    assert resolved is not None

    # 2. Group-by categorical property
    q2 = make_question("Q_GRP", "Group Berth entries by sector: north, south, east.", "", sids)
    _, res2 = _run_parts(provider, q2, sources, data_dir, settings)
    assert res2[0][0] == ["entity_count"]
    s2 = res2[0][1][0].sentence
    assert "north=3" in s2 and "south=2" in s2 and "east=1" in s2 and "assets" in s2

    # 3. Distinct value count of a named property (`grade` on Crane has 3 distinct values: A, B, C)
    q3 = make_question("Q_DIST_PROP", "Count distinct grade values among Crane rows.", "", sids)
    _, res3 = _run_parts(provider, q3, sources, data_dir, settings)
    assert res3[0][0] == ["entity_count"]
    f3 = res3[0][1][0]
    assert "grade has 3 distinct" in f3.sentence and "4 Crane" in f3.sentence
    assert set(f3.keys) >= {"3", "4"}


def test_property_filter_kv_tag_and_verified_zero(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # 1. Explicit key=value filter (`status=active` on Crane -> 3 of 4)
    q1 = make_question("Q_KV", "Count Crane entries with status=active.", "", sids)
    _, res1 = _run_parts(provider, q1, sources, data_dir, settings)
    assert res1[0][0] == ["property_filter"]
    f1 = res1[0][1][0]
    assert "3 of 4 Crane" in f1.sentence and "status=active" in f1.sentence
    assert "3" in f1.keys

    # 2. Categorical tag filter + subtype intersection (Berth, south, amber_flash -> 2 of 6)
    q2 = make_question("Q_TAG", "Count south Berth entries marked amber_flash.", "", sids)
    _, res2 = _run_parts(provider, q2, sources, data_dir, settings)
    assert res2[0][0] == ["property_filter"]
    f2 = res2[0][1][0]
    assert "2 of 6 Berth" in f2.sentence and "amber_flash" in f2.sentence

    # 3. Verified-zero negative (absent underscore tag -> 0 of 6, no bare "0" in keys)
    q3 = make_question("Q_ZERO", "Count Berth entries marked missing_signal_code.", "", sids)
    _, res3 = _run_parts(provider, q3, sources, data_dir, settings)
    f3 = res3[0][1][0]
    assert "0 records match" in f3.sentence and "6 Berth" in f3.sentence
    assert "0" not in f3.keys


def test_numeric_aggregate_mean_sum_min_max_and_ambiguity(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # Mean mass_kg: (14.5 + 10.5 + 25.0) / 3 = 16.67, 1 NULL omitted
    q_mean = make_question("Q_MEAN", "Mean mass across Crane items?", "", sids)
    _, r_mean = _run_parts(provider, q_mean, sources, data_dir, settings)
    assert r_mean[0][0] == ["numeric_aggregate"]
    fm = r_mean[0][1][0]
    assert "mean 16.67" in fm.sentence and "3 valid numeric" in fm.sentence and "1 without a numeric" in fm.sentence
    assert "16.67" in fm.keys

    # Sum mass_kg: 50.00
    q_sum = make_question("Q_SUM", "Sum of mass across Crane items?", "", sids)
    _, r_sum = _run_parts(provider, q_sum, sources, data_dir, settings)
    assert "sum 50.00" in r_sum[0][1][0].sentence and "50.00" in r_sum[0][1][0].keys

    # Minimum mass_kg: 10.50
    q_min = make_question("Q_MIN", "Minimum mass across Crane items?", "", sids)
    _, r_min = _run_parts(provider, q_min, sources, data_dir, settings)
    assert "minimum 10.50" in r_min[0][1][0].sentence and "10.50" in r_min[0][1][0].keys

    # Maximum mass_kg: 25.00
    q_max = make_question("Q_MAX", "Maximum mass across Crane items?", "", sids)
    _, r_max = _run_parts(provider, q_max, sources, data_dir, settings)
    assert "maximum 25.00" in r_max[0][1][0].sentence and "25.00" in r_max[0][1][0].keys

    # Ambiguous tie (`span` matches both `span_m` and `aux_span_m` equally populated) must reject cleanly!
    q_amb = make_question("Q_AMB", "Mean span across Crane items?", "", sids)
    with pytest.raises(NotRecognized, match="no_facts_for_part"):
        provider.recognize(q_amb, sources, data_dir, (), settings)


def test_relation_summary_join_share_and_fanin(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # Global join share: 3 of 4 Cranes (75.00%), 4 links, 2 targets via USES_BEACON
    q1 = make_question("Q_REL1", "Percentage of Crane items with a uses_beacon link?", "", sids)
    _, r1 = _run_parts(provider, q1, sources, data_dir, settings)
    assert r1[0][0] == ["relation_summary"]
    s1 = r1[0][1][0].sentence
    assert "asset_links" in s1 and "3 of 4" in s1 and "75.00%" in s1 and "4 total links" in s1 and "2 distinct" in s1

    # Global join cardinality (selected by schema name, NOT by row count!)
    q2 = make_question("Q_REL2", "Join summary of uses_beacon links for Crane items.", "", sids)
    _, r2 = _run_parts(provider, q2, sources, data_dir, settings)
    s2 = r2[0][1][0].sentence
    assert "4 total link rows" in s2 and "3 distinct Crane" in s2 and "2 distinct target" in s2

    # Record-level fan-in on CRN-101 -> bcn:unit/701 shared by 2 Cranes (CRN-101, CRN-102)
    q3 = make_question("Q_REL3", "Check shared uses_beacon target of CRN-101.", "Anchor CRN-101.", sids)
    _, r3 = _run_parts(provider, q3, sources, data_dir, settings)
    f3 = r3[0][1][0]
    assert "bcn:unit/701" in f3.sentence and "shared across 2 records" in f3.sentence
    assert "2" in f3.keys and "bcn:unit/701" in f3.keys


def test_record_lookup_attributes_and_dates_without_canned_verdicts(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # 1. Attribute lookup via exact compound key & attr word
    q1 = make_question("Q_ATTR", "Report mass and span_m for CRN-101.", "", sids)
    _, r1 = _run_parts(provider, q1, sources, data_dir, settings)
    assert r1[0][0] == ["record_lookup"]
    s1 = r1[0][1][0].sentence
    assert "assets" in s1 and "mass_kg=14.5 t" in s1 and "span_m=22" in s1
    assert not s1.startswith(("Yes:", "No:"))

    # 2. ISO-date fields lookup (lists ALL stored date fields verbatim, no canned verdict)
    q2 = make_question("Q_DT", "List dates on CRN-101.", "", sids)
    _, r2 = _run_parts(provider, q2, sources, data_dir, settings)
    assert r2[0][0] == ["record_lookup"]
    f2 = r2[0][1][0]
    assert "built_on=1998-09-12" in f2.sentence and "inspected_on=2024-03-15" in f2.sentence
    assert not f2.sentence.startswith(("Yes:", "No:"))
    assert set(f2.keys) == {"1998-09-12", "2024-03-15"}


def test_spatial_measure_utm_distance_envelopes_and_3d_rings(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path, crs_code="EPSG:32633")
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # 1. Coordinate transform (UTM 33N E=500020, N=5500020 -> lon 15.000277, lat 49.652723)
    q1 = make_question("Q_LL", "Longitude and latitude of CRN-101?", "", sids)
    _, r1 = _run_parts(provider, q1, sources, data_dir, settings)
    assert r1[0][0] == ["spatial_measure"]
    s1 = r1[0][1][0].sentence
    assert "15.000277" in s1 and "49.652723" in s1 and "EPSG:32633" in s1

    # 2. 2D Euclidean distance between Slipway Four (A1) and dep:bay/8842 (P1) = 500.0 m
    q2 = make_question("Q_D2D", "Straight distance between CRN-101 and dep:bay/8842?", "Round to 0.1 m.", sids)
    _, r2 = _run_parts(provider, q2, sources, data_dir, settings)
    s2 = r2[0][1][0].sentence
    assert "500.0 m" in s2 and "EPSG:32633" in s2
    assert not s2.startswith(("Yes:", "No:"))

    # 3. Bounding-box areas in hectares (Z1 uses 4-list, Z2 uses west/south/east/north -> 10.00 ha and 3.00 ha)
    q3 = make_question("Q_ENV", "Bounding box area in hectares for zones 510 and 520.", "", sids)
    _, r3 = _run_parts(provider, q3, sources, data_dir, settings)
    f3 = r3[0][1][0]
    assert "10.00 ha" in f3.sentence and "3.00 ha" in f3.sentence
    assert f3.keys == ("10.00", "3.00")

    # 4. 3D & 2D polygon surface area with geometric hole subtraction (arbitrary link names RING_ALPHA / RING_BETA)
    q4 = make_question(
        "Q_RING",
        "Polygon surface area of CRN-102 CanopyPlate?",
        "Report to one decimal.",
        sids,
    )
    _, r4 = _run_parts(provider, q4, sources, data_dir, settings)
    f4 = r4[0][1][0]
    assert "245.0 m²" in f4.sentence and "196.0 m²" in f4.sentence
    assert f4.keys == ("245.0", "196.0")


def test_unsupported_editorial_and_derived_questions_rejected(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path, crs_code="EPSG:32633")
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # Derived percentage / hypothetical scaling over 3D surface -> cleanly rejected
    q_pct = make_question("Q_NO_PCT", "At 50% coverage of CRN-102 CanopyPlate surface, what output follows?", "", sids)
    with pytest.raises(NotRecognized, match="unhandled_part"):
        provider.recognize(q_pct, sources, data_dir, (), settings)

    # Advice / policy / deletion questions -> cleanly rejected
    q_adv = make_question("Q_NO_ADV", "Should CRN-101 be retired from service?", "", sids)
    with pytest.raises(NotRecognized, match="unhandled_part"):
        provider.recognize(q_adv, sources, data_dir, (), settings)

    # Relation lookup cannot guess relation type by DB row count (4 links != relation name!)
    q_cnt_rel = make_question("Q_NO_NUMREL", "Split the 4 links for Crane items.", "", sids)
    with pytest.raises(NotRecognized, match="unhandled_part"):
        provider.recognize(q_cnt_rel, sources, data_dir, (), settings)


def test_plain_count_rejects_remaining_conditions_and_partial_filters(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # A2: generic distinct cues only (no one-off normalisation/normalization patch words)
    distinct_words = parse_word_bank().words("distinct")
    assert "normalisation" not in distinct_words and "normalization" not in distinct_words

    # Unfiltered plain count still works
    q_plain = make_question("Q_PLAIN_OK", "How many Crane rows exist?", "", sids)
    _, r_plain = _run_parts(provider, q_plain, sources, data_dir, settings)
    assert r_plain[0][0] == ["entity_count"]
    assert "Crane has 4" in r_plain[0][1][0].sentence

    # Positive multi-condition kv filter computes exact intersection (status=active AND grade=A -> 1 of 4)
    q_kv2 = make_question("Q_KV2", "Count Crane entries with status=active and grade=A.", "", sids)
    _, r_kv2 = _run_parts(provider, q_kv2, sources, data_dir, settings)
    assert r_kv2[0][0] == ["property_filter"]
    assert "1 of 4 Crane" in r_kv2[0][1][0].sentence
    assert r_kv2[0][1][0].sentence.count("status=active") == 1

    rejected_cases = [
        # (a) Condition value without underscore (multi-value col, 1-value col, unknown tagged value)
        ("Q_A1_NOUS_MULTI", "How many Crane entries are active?"),
        ("Q_A1_NOUS_SINGLE", "How many Berth entries are active?"),
        ("Q_A1_NOUS_TAG", "Count Berth entries tagged crimson."),
        # (b) Absence conditions ("missing", "no", "without") on attributes or links
        ("Q_A1_ABS_MISS", "How many Crane entries are missing mass?"),
        ("Q_A1_ABS_NO", "How many Basin entries have no west bound?"),
        ("Q_A1_ABS_WITHOUT", "Count Berth entries without signal_flag."),
        ("Q_A1_ABS_REL", "How many Crane entries have no uses_beacon link?"),
        # (c) Single categorical subtype placed in group_prop
        ("Q_A1_SUB_SOUTH", "How many south Berth entries exist?"),
        ("Q_A1_SUB_IDLE", "Count idle Crane entries."),
        # (d) "total <property>" and named-property count conditions
        ("Q_A1_TOT_MASS", "Total mass across Crane items?"),
        ("Q_A1_TOT_SPAN", "Total span_m of Crane items?"),
        ("Q_A1_TOT_WEIGHT", "Total weight across Crane items?"),
        ("Q_A1_PROP_COUNT", "Count Crane entries and yard_label codes?"),
        # Partial / multi-value filters must never silently drop a condition and return a larger count
        ("Q_A1_2VAL_NOUS", "Count north Berth entries marked active."),
        ("Q_A1_2VAL_MIX", "Count Berth entries marked amber_flash and active."),
        ("Q_A1_2VAL_UNK", "Count Berth entries marked amber_flash and crimson."),
        ("Q_A1_2VAL_SUBS", "Count north and south Berth entries."),
        ("Q_A1_2VAL_SUB_TAG", "Count north and south Berth entries marked amber_flash."),
        ("Q_A1_2VAL_KV_PROP", "Count Crane entries with status=active and grade B."),
        ("Q_A1_2VAL_OR", "Count Berth entries marked amber_flash or blue_flash."),
    ]
    for qid, text in rejected_cases:
        q = make_question(qid, text, "", sids)
        with pytest.raises(NotRecognized, match="unhandled_part"):
            provider.recognize(q, sources, data_dir, (), settings)


def test_provider_projections_toml_inverse_tm():
    crs = lookup_verified_crs("EPSG:3875")
    assert crs is not None and crs.tm is not None
    ll = inverse_transverse_mercator(21500000.0, 6650000.0, crs.tm)
    assert ll is not None
    assert abs(ll[0] - 21.0) < 1e-6
    assert 59.0 < ll[1] < 61.0
    assert ring_metrics_3d([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]) is None
    assert math.isclose(ring_metrics_3d([(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)])[0], 12.0)  # type: ignore[index]
