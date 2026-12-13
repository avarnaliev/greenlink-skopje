"""Review 1 of phases 5 and 6 (29.11.2026), by the owner's rule "the program proposes, the model chooses, the program
validates": a choice of the model never passes a check the program applies to the words, and a choice is kept only when
it exists and agrees with the reading. Invented data only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from sql.test_sql_choose_links import (BENCHES, FEED, FILES, LEXICON, NONE_P6, PARKS, _ask, _columns, _limits, _named,
                                       _offer, _question, _valued)
from sql.test_sql_plan_d4 import _det_d4_zip, _make_session_db, _shape, _table_facts

from genai_skopje.answering.understanding import Filter, Part, Period, Understanding
from genai_skopje.budget import QuestionBudget
from genai_skopje.sql import choose_links as phases
from genai_skopje.sql.plan_sql import run_plan_sql

P5_A = {"choices": [{"part": 1, "table": "A"}]}


def _reading(*filters: Filter, op: str = "SUM", measure: str = "benches") -> Understanding:
    return Understanding((Part(op, measure, "park", filters=filters),), "count")


def _values(offer, number: int = 0) -> list[tuple[str, str]]:
    return [(item.column, item.value) for item in offer.filters[number].values.items]


def _pick(part_filters: list[dict], **roles: str) -> dict:
    return {"parts": [{"part": 1, "measure": roles.get("measure", "none"), "entity": roles.get("entity", "none"),
                       "filters": part_filters}]}


# --- 1. Only an exact value binds; a close one stays to check -------------------------------------------------------

def test_an_exact_value_is_offered_alone_and_marked_exact(tmp_path: Path) -> None:
    data = b"park,district,benches\nA,Centar,1\nB,Centar Zupa,2\nC,Karposh,3\n"
    with _make_session_db(tmp_path, {"parks.csv": data}) as session:
        assert _values(_columns(session, BENCHES, "parks")) == [("district", "Centar")]
        _, _, bodies = _ask(session, BENCHES, [P5_A, NONE_P6])
    assert "'Centar' in district (exact)" in bodies[1]["messages"][1]["content"]


def test_a_close_value_chosen_stays_closest(tmp_path: Path) -> None:
    reading = _reading(Filter("district", "Karpos"))
    data = b"park,district,benches\nA,Karposh,1\nB,Centar,2\n"
    with _make_session_db(tmp_path, {"parks.csv": data}) as session:
        offer = _columns(session, reading, "parks")
        assert _values(offer) == [("district", "Karposh")]
        letter = _valued(offer.filters[0].values, "district", "Karposh")
        found, _, bodies = _ask(session, reading, [P5_A, _pick([{"filter": 1, "column": "none", "value": letter}])])
    assert "'Karposh' in district (close)" in bodies[1]["messages"][1]["content"]
    (binding,) = found.bindings
    assert binding.value_status == "closest" and binding.values[0].value == "Karposh"


def test_a_value_that_differs_in_a_digit_is_never_close(tmp_path: Path) -> None:
    data = b"park,district,benches\nA,Karpos 2,1\nB,Centar,2\n"
    with _make_session_db(tmp_path, {"parks.csv": data}) as session:
        assert _values(_columns(session, _reading(Filter("district", "Karpos 1")), "parks")) == []


# --- 2. other: for a value only restates the reading's value --------------------------------------------------------

def test_other_for_a_value_must_be_the_reading_s_value(tmp_path: Path) -> None:
    reply = _pick([{"filter": 1, "column": "other:district", "value": "other:Karposh"}])
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, _, _ = _ask(session, BENCHES, [P5_A, reply])
    (binding,) = found.bindings
    assert [item.value for item in binding.values] == ["Centar"]
    assert found.trace[0]["filters"][0]["values"]["result"] == "other_rejected"


def test_other_for_a_value_of_the_other_polarity_is_refused(tmp_path: Path) -> None:
    reading = _reading(Filter("use", "non-residential"))
    data = b"park,use,benches\nA,Residential,1\nB,Non-residential,2\n"
    reply = _pick([{"filter": 1, "column": "other:use", "value": "other:residential"}])
    with _make_session_db(tmp_path, {"parks.csv": data}) as session:
        found, _, _ = _ask(session, reading, [P5_A, reply])
    assert found.trace[0]["filters"][0]["values"]["result"] == "other_rejected"
    assert [item.value for item in found.bindings[0].values] == ["Non-residential"]


# --- 3. D4: a chosen measure column passes the checks of the words ----------------------------------------------------

MEASURES = (b"feature_id,area_m2,green_area,area_green,trees_per_park,budget_thousands,green_pct,peak_mW\n"
            b"F1,100,1,2,5,3,10,4\nF2,200,3,4,7,4,20,5\n")
MEASURE_FACTS = _table_facts(table="measures", row_count=2, row_is="1 row per feature_id",
                             unique_key_cols=("feature_id",),
                             units=({"column": "area_m2", "unit": "m²", "scale": "", "row_unit_map": {}},))


def _d4(tmp_path: Path, part: Part):
    with _make_session_db(tmp_path, {"measures.csv": MEASURES}) as session:
        return run_plan_sql(Understanding((part,), "decimal", 2), (), session=session,
                            shape=_shape((MEASURE_FACTS,)), lexicon=LEXICON)


@pytest.mark.parametrize(("words", "chosen"), [
    ("greenery", "trees_per_park"),      # a rate for words that are none
    ("spending", "budget_thousands"),    # thousands the words do not say
    ("greenery", "green_pct"),           # a percentage for absolute words
    ("peak MW", "peak_mW"),              # milli for mega
])
def test_a_chosen_measure_column_that_disagrees_with_the_words_is_ignored(tmp_path: Path, words: str,
                                                                          chosen: str) -> None:
    out = _d4(tmp_path, Part("SUM", words, "feature_id", measure_column=chosen))
    assert out.used_d4 is False and out.fallback_reason == "unknown_measure_column"


def test_the_words_win_over_another_chosen_measure_column(tmp_path: Path) -> None:
    out = _d4(tmp_path, Part("SUM", "area", "feature_id", measure_column="green_area"))
    assert out.used_d4 is True and out.chosen[0]["measure_column"] == "area_m2"


def test_a_chosen_column_settles_words_that_name_two_columns_only_among_them(tmp_path: Path) -> None:
    among = _d4(tmp_path / "a", Part("SUM", "green area", "feature_id", measure_column="area_green"))
    assert among.used_d4 is True and among.chosen[0]["measure_column"] == "area_green"
    other = _d4(tmp_path / "b", Part("SUM", "green area", "feature_id", measure_column="area_m2"))
    assert other.fallback_reason == "ambiguous_measure_column"


# --- 4. COUNT: a chosen key counts only when its words agree --------------------------------------------------------

def test_a_chosen_many_to_one_key_counts_only_when_its_words_agree_with_the_entity(tmp_path: Path) -> None:
    from sql.test_sql_choose_links_d4 import _run

    out = _run(tmp_path, Part("COUNT", "orders", "group of parks", entity_column="tree_preservation_order"),
               "count", None)
    assert out.used_d4 is False


# --- 5. A filter's column agrees with its words; a binding in another table stays ------------------------------------

def test_a_filter_column_that_shares_no_word_with_the_filter_keeps_the_program_s_binding(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        offer = _columns(session, BENCHES, "parks")
        reply = _pick([{"filter": 1, "column": _named(offer.filters[0].columns, "park"), "value": "none"}])
        found, today, _ = _ask(session, BENCHES, [P5_A, reply])
    assert found.bindings == today
    item = found.trace[0]["filters"][0]
    assert item["columns"]["result"] == "disagrees" and item["columns"]["chosen"] is None
    # The trace shows the binding used (10).
    assert item["binding"] == {"table": "parks", "column": "district", "value": "Centar", "value_status": "bound"}


def test_a_period_takes_only_a_date_column(tmp_path: Path) -> None:
    reading = _reading(Filter("opened", period=Period("2015-01-01", "2015-12-31")))
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        offer = _columns(session, reading, "parks")
        reply = _pick([{"filter": 1, "column": _named(offer.filters[0].columns, "benches")}])
        found, _, _ = _ask(session, reading, [P5_A, reply])
    assert found.bindings[0].readings[0].column.startswith("opened")
    assert found.trace[0]["filters"][0]["columns"]["result"] == "disagrees"


def test_a_filter_bound_in_another_table_keeps_that_table(tmp_path: Path) -> None:
    reading = _reading(Filter("species", "Oak"))
    with _make_session_db(tmp_path, FILES) as session:
        letter = next(key for key, item in _offer(session, reading).letters.items() if item.name == "parks")
        found, today, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": letter}]},
                                                  _pick([{"filter": 1, "column": "none"}])])
    assert today[0].readings[0].table == "trees"
    assert found.bindings == today


# --- 6. A view offers no close values --------------------------------------------------------------------------------

def test_a_view_offers_no_close_values(tmp_path: Path) -> None:
    reading = Understanding((Part("COUNT", "trips", "trip", filters=(Filter("route short name", "13-A"),)),),
                            "count")
    with _make_session_db(tmp_path, {"feed.zip": _det_d4_zip(FEED)}) as session:
        view = next(name for name, _, _ in session.helper_views if name.endswith("gtfs_trips"))
        assert _values(_columns(session, reading, view, top_tables=10)) == []


# --- 8. A joker is spent only on a call that is sent ----------------------------------------------------------------

def test_a_joker_is_spent_only_on_a_call_that_is_sent(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, FILES) as session:
        found, _, bodies = _ask(session, BENCHES, ["{"], limits=_limits(attempts=1, jokers=1),
                                budget=QuestionBudget("q1", max_calls=1))
    assert len(bodies) == 1 and found.counters.jokers == 0
    assert found.counters.failures == ["p5_not_json", "p5_budget_exhausted"]


# --- 9. Columns of ISO dates come first for a period, also without a unit ------------------------------------------

def test_a_period_puts_columns_of_iso_dates_first_without_a_unit(tmp_path: Path) -> None:
    # The words fit another column best: only the values show the date column.
    reading = _reading(Filter("district", period=Period("2015-01-01", "2015-12-31")))
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        relation = next(item for item in _offer(session, reading).relations if item.name == "parks")
        bare = replace(relation, columns=tuple(replace(col, unit="") for col in relation.columns))
        chosen = Understanding((replace(reading.parts[0], table="parks"),), "count")
        offer = phases.offer_columns(session, chosen, {1: bare}, _question(), LEXICON, _limits())[1]
    assert offer.filters[0].columns.items[0].name.startswith("opened")


# --- 10. other: for the entity takes no numeric column ---------------------------------------------------------------

def test_other_for_the_entity_takes_no_numeric_column(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, _, _ = _ask(session, BENCHES, [P5_A, _pick([], entity="other:benches")])
    assert found.trace[0]["entity"]["result"] == "other_rejected"
    assert found.reading.parts[0].entity_column == ""
