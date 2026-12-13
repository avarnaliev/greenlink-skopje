"""The measure and entity columns phase 6 chose (the owner's design of 29.11.2026) reach D4 and the Understanding block:
D4 uses a chosen column that exists in the table it resolved instead of resolving one from the words, reads the unit
from the words as before, and resolves from the words when the column does not exist there. Invented data only."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sql.test_sql_plan_d4 import LEXICON, _make_session_db, _shape, _table_facts

from genai_skopje.answering.understanding import Part, Understanding
from genai_skopje.sql.binding import render_understanding
from genai_skopje.sql.plan_sql import PlanSqlConfig, run_plan_sql

ZONES = (b"feature_id,tree_preservation_order,zone_type,area_m2\n"
         b"F1,TPO_1,Group,20000\nF2,TPO_1,Group,10000\nF3,TPO_2,Group,15000\nF4,TPO_3,Area,50000\n")
FACTS = _table_facts(
    table="zones", row_count=4, row_is="1 row per feature_id", unique_key_cols=("feature_id",),
    many_to_one_keys=(SimpleNamespace(column="tree_preservation_order", distinct_count=3),),
    units=({"column": "area_m2", "unit": "m²", "scale": "", "row_unit_map": {}},),
)


def _run(tmp_path, part: Part, answer_type: str = "decimal", decimals: int | None = 2, **cfg: object):
    with _make_session_db(tmp_path, {"zones.csv": ZONES}) as session:
        reading = Understanding((part,), answer_type, decimals)
        return run_plan_sql(reading, (), session=session, shape=_shape((FACTS,)), lexicon=LEXICON,
                            cfg=PlanSqlConfig(**cfg))


def test_d4_sums_the_chosen_measure_column_and_keeps_the_unit_of_the_words(tmp_path) -> None:
    words = Part("SUM", "surface in hectares", "feature_id")
    assert _run(tmp_path / "a", words).fallback_reason == "unknown_measure_column"

    # "surface" shares no word with area_m2: kept only with the switch of review 2 (off by default).
    out = _run(tmp_path / "b", Part("SUM", "surface in hectares", "feature_id", measure_column="area_m2"),
               allow_unshared_choice=True)
    assert out.used_d4 is True and out.execution is not None
    # 95,000 m² in hectares: the unit still comes from the words.
    assert out.execution.values["value"] == pytest.approx(9.5)
    assert out.chosen[0]["measure_column"] == "area_m2"


def test_a_chosen_measure_column_the_table_does_not_have_is_ignored(tmp_path) -> None:
    out = _run(tmp_path, Part("SUM", "area in hectares", "feature_id", measure_column="no_such_column"))
    assert out.used_d4 is True and out.execution is not None
    assert out.execution.values["value"] == pytest.approx(9.5)
    assert out.chosen[0]["measure_column"] == "area_m2"


def test_d4_counts_the_distinct_values_of_the_chosen_entity_column(tmp_path) -> None:
    words = Part("COUNT", "orders", "group of trees")
    assert _run(tmp_path / "a", words, "count", None).used_d4 is False

    out = _run(tmp_path / "b", Part("COUNT", "orders", "group of trees", entity_column="tree_preservation_order"),
               "count", None)
    assert out.used_d4 is True and out.execution is not None
    assert out.execution.values["count"] == 3


def test_d4_names_the_entity_of_a_maximum_by_the_chosen_entity_column(tmp_path) -> None:
    words = Part("MAX", "area in hectares", "site")
    assert _run(tmp_path / "a", words, "text", 1).fallback_reason == "unknown_entity_column"

    out = _run(tmp_path / "b", Part("MAX", "area in hectares", "site", entity_column="feature_id"), "text", 1,
               allow_unshared_choice=True)
    assert out.used_d4 is True and out.execution is not None
    assert out.execution.values["entity"] == "F4"
    assert out.chosen[0]["entity_column"] == "feature_id"


def test_a_part_with_notes_still_goes_back_with_chosen_columns(tmp_path) -> None:
    # Guard test: the fields never change why D4 goes back.
    part = Part("SUM", "area in hectares", "feature_id", notes=("the question says: total",), measure_column="area_m2")
    assert _run(tmp_path, part).fallback_reason == "part_notes"


def test_the_understanding_block_shows_the_chosen_columns_next_to_the_words() -> None:
    reading = Understanding((Part("SUM", "surface in hectares", "site", table="zones", measure_column="area_m2",
                                  entity_column="feature_id"), Part("COUNT", "orders", "order")), "decimal")
    lines = render_understanding(reading, ()).splitlines()
    assert lines[1] == ('(1) SUM of surface in hectares (site); table "zones"; measure: surface in hectares -> column '
                        'zones.area_m2; entity: site -> column zones.feature_id')
    assert lines[2] == "(2) COUNT of orders (order)"
