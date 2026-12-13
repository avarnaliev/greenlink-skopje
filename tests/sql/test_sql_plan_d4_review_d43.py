"""Review of ctdd/d4-3 (29.11.2026): D4 guesses nothing; without a verified fact it goes back to the agent. Invented
data only."""

from __future__ import annotations

import pytest
from sql.test_sql_plan_d4 import _make_session_db

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.understanding import Filter, Part, Understanding
from genai_skopje.sql.binding import bind_understanding
from genai_skopje.sql.plan_sql import PlanSqlConfig, run_plan_sql
from genai_skopje.sql.shape_notes import build_shape_notes

LEXICON = load_lexicon()
TREES = b"id,ward,species\n1,Ward 1,Oak\n2,Ward 1,Pine\n3,Ward 2,Oak\n4,Ward 3,Oak\n5,Ward 2,Lime\n"
STOCK = b"ward,species,trees_count\nWard 1,Oak,10\nWard 1,Pine,4\nWard 2,Oak,7\nWard 3,Oak,2\nWard 2,Lime,9\n"
PARKS = b"park,area_m2\nCity Park,250000\nGradski,120000\nVodno,90000\n"


def _run(tmp_path, files: dict[str, bytes], reading: Understanding, question: str):
    with _make_session_db(tmp_path, files) as session:
        bindings = bind_understanding(reading, session, list(session.tables), LEXICON)
        shape = build_shape_notes(session, question, [t.sql_name for t in session.tables], d1=reading,
                                  d1_bindings=bindings)
        return run_plan_sql(reading, bindings, (), session=session, shape=shape, lexicon=LEXICON,
                            cfg=PlanSqlConfig(enabled=True))


@pytest.mark.parametrize(("data", "column"), [
    (TREES, "ward"),
    (b"id,code,species\n1,01,Oak\n2,01,Pine\n3,02,Oak\n4,03,Oak\n5,02,Lime\n", "code"),
])
def test_a_value_of_a_text_column_that_the_data_does_not_hold_goes_back_to_the_agent(
        tmp_path, data: bytes, column: str) -> None:
    # Finding 1: "1" is no bound value of the text column, so no WHERE ward = '1' and no count of 0.
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(Filter(column, "1"),)),), "count")
    out = _run(tmp_path, {"trees.csv": data}, reading, f"How many trees are in {column} 1?")
    assert out.used_d4 is False and out.fallback_reason == "unverified_filter_value"


def test_guard_a_bound_value_of_a_text_column_still_filters(tmp_path) -> None:
    # Guard test: a value the binding found in the data keeps its filter (one row per tree_id).
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(Filter("species", "Oak"),)),), "count")
    out = _run(tmp_path, {"trees.csv": b"tree_id,species\nT1,Oak\nT2,Pine\nT3,Oak\n"}, reading,
               "How many oak trees are there?")
    assert out.used_d4 is True and out.execution is not None and out.execution.values["count"] == 2


@pytest.mark.parametrize(("entity", "filters", "count_expr", "count"), [
    ("ward", (), 'COUNT(DISTINCT "ward")', 3),
    # species = 'Oak' pins the other key column: one row per ward is left (re-review of ctdd/d4-3).
    ("ward", (Filter("species", "Oak"),), "COUNT(*)", 3),
    ("species", (), 'COUNT(DISTINCT "species")', 3),
])
def test_an_entity_of_one_column_of_a_composite_key_counts_its_distinct_values(
        tmp_path, entity: str, filters: tuple[Filter, ...], count_expr: str, count: int) -> None:
    # Finding 2: one row per (ward, species), so "how many wards" is COUNT(DISTINCT ward), never COUNT(*) over all.
    reading = Understanding((Part("COUNT", f"{entity}s", entity, filters=filters),), "count")
    out = _run(tmp_path, {"stock.csv": STOCK}, reading, f"How many {entity}s are there?")
    assert out.used_d4 is True and out.plan is not None and out.execution is not None
    assert count_expr in out.plan.sql
    assert out.execution.values["count"] == count


def test_guard_an_entity_of_a_table_with_a_one_column_key_counts_its_rows(tmp_path) -> None:
    # Guard test: one row per tree_id, so "trees" counts the rows.
    reading = Understanding((Part("COUNT", "trees", "tree"),), "count")
    out = _run(tmp_path, {"trees.csv": b"tree_id,species\nT1,Oak\nT2,Pine\nT3,Oak\n"}, reading,
               "How many trees are there?")
    assert out.used_d4 is True and out.plan is not None and "COUNT(*)" in out.plan.sql
    assert out.execution is not None and out.execution.values["count"] == 3


def test_an_entity_named_by_the_table_but_no_column_of_its_composite_key_goes_back_to_the_agent(tmp_path) -> None:
    # Re-review of ctdd/d4-3: one row per (ward, species), so the name "trees" of the table is no grain.
    reading = Understanding((Part("COUNT", "trees", "tree"),), "count")
    out = _run(tmp_path, {"trees.csv": TREES}, reading, "How many trees are there?")
    assert out.used_d4 is False and out.fallback_reason == "unknown_count_grain"


WARDS = b"ward,year,population\nW1,2020,100\nW2,2020,200\nW3,2020,300\nW1,2021,110\nW2,2021,210\nW3,2021,310\n"


@pytest.mark.parametrize("table", ["wards.csv", "ward_population.csv"])
def test_a_table_named_after_the_entity_with_a_composite_key_counts_its_distinct_values(tmp_path, table: str) -> None:
    # Re-review of ctdd/d4-3: one row per (ward, year), 6 rows for 3 wards: never COUNT(*) = 6.
    reading = Understanding((Part("COUNT", "wards", "ward"),), "count")
    out = _run(tmp_path, {table: WARDS}, reading, "How many wards are there?")
    assert out.used_d4 is True and out.plan is not None and out.execution is not None
    assert 'COUNT(DISTINCT "ward")' in out.plan.sql
    assert out.execution.values["count"] == 3


def test_guard_a_composite_key_with_every_other_column_pinned_counts_the_rows(tmp_path) -> None:
    # Guard test (passed before its rule): with year = 2020, one row per ward is left, so COUNT(*) is 3.
    reading = Understanding((Part("COUNT", "wards", "ward", filters=(Filter("year", "2020"),)),), "count")
    out = _run(tmp_path, {"wards.csv": WARDS}, reading, "How many wards were there in 2020?")
    assert out.used_d4 is True and out.plan is not None and out.execution is not None
    assert "COUNT(*)" in out.plan.sql
    assert out.execution.values["count"] == 3


@pytest.mark.parametrize(("files", "entity", "count"), [
    ({"trees.csv": b"tree_id,tree_code,species\nT1,C1,Oak\nT2,C2,Pine\nT3,C3,Oak\nT4,C4,Lime\n"}, "tree", 4),
    ({"wards.csv": b"ward_id,ward_code,name\n1,W1,Centar\n2,W2,Karposh\n3,W3,Aerodrom\n"}, "ward", 3),
])
def test_alternative_single_column_keys_count_the_rows(tmp_path, files: dict[str, bytes], entity: str,
                                                       count: int) -> None:
    # Re-review 2 of ctdd/d4-3: each key column is unique alone (D3 key_kind "alternative"), so the rows are counted.
    reading = Understanding((Part("COUNT", f"{entity}s", entity),), "count")
    out = _run(tmp_path, files, reading, f"How many {entity}s are there?")
    assert out.used_d4 is True and out.plan is not None and out.execution is not None
    assert "COUNT(*)" in out.plan.sql
    assert out.execution.values["count"] == count


@pytest.mark.parametrize(("files", "kind"), [
    ({"trees.csv": b"tree_id,species\nT1,Oak\nT2,Pine\nT3,Oak\n"}, "single"),
    ({"trees.csv": b"tree_id,tree_code,species\nT1,C1,Oak\nT2,C2,Pine\nT3,C3,Oak\nT4,C4,Lime\n"}, "alternative"),
    ({"wards.csv": WARDS}, "composite"),
])
def test_d3_records_the_kind_of_its_key(tmp_path, files: dict[str, bytes], kind: str) -> None:
    with _make_session_db(tmp_path, files) as session:
        shape = build_shape_notes(session, "q", [t.sql_name for t in session.tables])
        facts = shape.tables[0]
        assert facts.key_kind == kind and facts.to_dict()["key_kind"] == kind


def test_facts_without_a_key_kind_go_back_to_the_agent(tmp_path) -> None:
    from types import SimpleNamespace

    reading = Understanding((Part("COUNT", "trees", "tree"),), "count")
    with _make_session_db(tmp_path, {"trees.csv": b"tree_id,species\nT1,Oak\nT2,Pine\n"}) as session:
        shape = build_shape_notes(session, "q", ["trees"])
        legacy = SimpleNamespace(**{k: getattr(shape.tables[0], k) for k in vars(shape.tables[0]) if k != "key_kind"})
        old_shape = SimpleNamespace(truncated=shape.truncated, gtfs=shape.gtfs, tables=(legacy,))
        out = run_plan_sql(reading, (), (), session=session, shape=old_shape, lexicon=LEXICON,
                           cfg=PlanSqlConfig(enabled=True))
    assert out.used_d4 is False and out.fallback_reason == "missing_key_kind"


def test_a_column_named_with_a_unit_and_no_verified_unit_fact_goes_back_to_the_agent(tmp_path) -> None:
    # Finding 3: "area_m2" names a unit that D3 did not verify, so D4 does not give 460000 bare.
    reading = Understanding((Part("SUM", "area", "park"),), "decimal")
    out = _run(tmp_path, {"parks.csv": PARKS}, reading, "What is the total area of parks?")
    assert out.used_d4 is False and out.fallback_reason == "unverified_unit_fact"
