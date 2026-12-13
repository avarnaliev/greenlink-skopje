"""Review 2 of phases 5 and 6 (29.11.2026): one rule of agreement for every role (sql/agreement.py). The words win
when they name one column; a choice settles only words that name none or several, shares a word stem with them (or,
for a period, the words are only date words), and a measure keeps its rate, scale and percentage. A choice sharing no
word with words that name nothing is kept only with choose_links_allow_unshared (off: the owner's "stay safe").
Invented data only."""

from __future__ import annotations

from pathlib import Path

import pytest
from sql.test_sql_choose_links import _ask, _columns, _limits, _named, _offer
from sql.test_sql_plan_d4 import LEXICON, _make_session_db, _shape, _table_facts

from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.understanding import Filter, Part, Period, Understanding
from genai_skopje.sql.plan_sql import PlanSqlConfig, run_plan_sql

PARKS = (b"park,district,benches,population\nCity Park,Centar,12,900\nGradski,Karposh,8,400\n"
         b"Vodno,Centar,5,100\n")
PARK_FACTS = _table_facts(table="parks", row_count=3, row_is="1 row per park", unique_key_cols=("park",))
ZONES = (b"feature_id,tree_preservation_order,zone_type,area_m2\n"
         b"F1,TPO_1,Group,20000\nF2,TPO_1,Group,10000\nF3,TPO_2,Group,15000\nF4,TPO_3,Area,50000\n")
ZONE_FACTS = _table_facts(table="zones", row_count=4, row_is="1 row per feature_id", unique_key_cols=("feature_id",),
                          units=({"column": "area_m2", "unit": "m²", "scale": "", "row_unit_map": {}},))


def _d4(tmp_path: Path, files: dict[str, bytes], facts, part: Part, answer_type: str, decimals: int | None = None,
        **cfg: object):
    with _make_session_db(tmp_path, files) as session:
        return run_plan_sql(Understanding((part,), answer_type, decimals), (), session=session,
                            shape=_shape((facts,)), lexicon=LEXICON, cfg=PlanSqlConfig(**cfg))


def test_the_words_of_the_entity_win_over_a_chosen_entity_column(tmp_path: Path) -> None:
    out = _d4(tmp_path, {"parks.csv": PARKS}, PARK_FACTS,
              Part("MAX", "benches", "park", entity_column="district"), "text")
    assert out.used_d4 is False or out.execution.values["entity"] == "City Park"


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize(("words", "chosen"), [("share of shaded area", "benches"),
                                               ("share of green area", "population")])
def test_a_share_never_takes_a_plain_absolute_column(tmp_path: Path, words: str, chosen: str, allow: bool) -> None:
    out = _d4(tmp_path, {"parks.csv": PARKS}, PARK_FACTS, Part("SUM", words, "park", measure_column=chosen),
              "percentage", 2, allow_unshared_choice=allow)
    assert out.used_d4 is False and out.fallback_reason == "unknown_measure_column"


@pytest.mark.parametrize(("allow", "value"), [(False, None), (True, 9.5)])
def test_a_choice_sharing_no_word_with_words_that_name_nothing_needs_the_switch(tmp_path: Path, allow: bool,
                                                                                 value: float | None) -> None:
    out = _d4(tmp_path, {"zones.csv": ZONES}, ZONE_FACTS,
              Part("SUM", "surface in hectares", "feature_id", measure_column="area_m2"), "decimal", 2,
              allow_unshared_choice=allow)
    if value is None:
        assert out.fallback_reason == "unknown_measure_column"
    else:
        assert out.used_d4 is True and out.execution.values["value"] == pytest.approx(value)


def test_the_switch_is_off_by_default() -> None:
    assert getattr(load_run_settings(None).answering, "choose_links_allow_unshared", None) is False
    assert getattr(PlanSqlConfig(), "allow_unshared_choice", None) is False


def test_a_period_column_must_share_a_word_with_the_filter(tmp_path: Path) -> None:
    trees = b"tree_id,species,planted\nT1,Oak,2015-04-01\nT2,Pine,2016-05-02\n"
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(
        Filter("park opened", period=Period("2015-01-01", "2015-12-31")),)),), "count")
    with _make_session_db(tmp_path, {"trees.csv": trees}) as session:
        letter = next(key for key, item in _offer(session, reading).letters.items() if item.name == "trees")
        offer = _columns(session, reading, "trees")
        reply = {"parts": [{"part": 1, "measure": "none", "entity": "none", "filters": [
            {"filter": 1, "column": _named(offer.filters[0].columns, "planted")}]}]}
        found, today, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": letter}]}, reply])
    assert not any(item.column.startswith("planted") for item in found.bindings[0].readings)
    assert found.trace[0]["filters"][0]["columns"]["result"] == "disagrees"


def test_a_period_column_agrees_when_the_filter_says_only_a_date(tmp_path: Path) -> None:
    trees = b"tree_id,species,planted\nT1,Oak,2015-04-01\nT2,Pine,2016-05-02\n"
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(
        Filter("year", period=Period("2015-01-01", "2015-12-31")),)),), "count")
    with _make_session_db(tmp_path, {"trees.csv": trees}) as session:
        letter = next(key for key, item in _offer(session, reading).letters.items() if item.name == "trees")
        offer = _columns(session, reading, "trees")
        reply = {"parts": [{"part": 1, "measure": "none", "entity": "none", "filters": [
            {"filter": 1, "column": _named(offer.filters[0].columns, "planted")}]}]}
        found, _, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": letter}]}, reply],
                           limits=_limits(date_words=("year",)))
    assert found.bindings[0].readings[0].column.startswith("planted")


def test_phase_6_writes_a_measure_or_entity_column_to_the_part_only_when_it_shares_a_word(tmp_path: Path) -> None:
    from sql.test_sql_choose_links import BENCHES, PARKS as PARK_ROWS

    reply = {"parts": [{"part": 1, "measure": "other:benches", "entity": "other:district", "filters": []}]}
    with _make_session_db(tmp_path, {"parks.csv": PARK_ROWS}) as session:
        found, _, _ = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": "A"}]}, reply])
    assert (found.reading.parts[0].measure_column, found.reading.parts[0].entity_column) == ("benches", "")
    assert found.trace[0]["entity"]["result"] == "disagrees"
