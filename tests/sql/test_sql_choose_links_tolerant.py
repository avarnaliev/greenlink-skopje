"""Phase 6 reads a reply field by field (measurement of 30.11.2026: one wrong letter dropped a whole part). Invented
data and replies only; the fake model server answers."""

from __future__ import annotations

from pathlib import Path

from sql.test_sql_choose_links import BENCHES, NONE_P6, PARKS, _ask, _columns, _limits, _named, _valued
from sql.test_sql_plan_d4 import _make_session_db

from genai_skopje.answering.understanding import Filter, Part, Period, Understanding

TABLE = {"choices": [{"part": 1, "table": "A"}]}
DATED = Understanding((Part("SUM", "benches", "park", filters=(
    Filter("opened", period=Period("2015-01-01", "2015-12-31")),)),), "count")
ONE = {"attempts": 1, "jokers": 0}


def _reply(measure: object = "none", entity: object = "none", filters: object = None) -> dict:
    return {"parts": [{"part": 1, "measure": measure, "entity": entity,
                       "filters": [{"filter": 1, "column": "none"}] if filters is None else filters}]}


def test_one_wrong_letter_drops_only_its_own_field(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        offer = _columns(session, BENCHES, "parks")
        good = _valued(offer.filters[0].values, "district", "Centar")
        reply = _reply("Q", "none", [{"filter": 1, "column": "none", "value": good}])
        found, _, bodies = _ask(session, BENCHES, [TABLE, reply], limits=_limits(**ONE))
    assert len(bodies) == 2 and found.counters.failures == []
    assert found.counters.p6_bad_pick == 1
    part = found.trace[0]
    assert part["measure"]["result"] == "bad_pick" and part["measure"]["chosen"] is None
    assert "bad_letter" in part["measure"]["reason"]
    assert part["filters"][0]["values"]["chosen"] == {"column": "district", "value": "Centar"}
    assert found.reading.parts[0].measure_column == ""


def test_a_value_for_a_filter_without_a_list_is_none_and_the_other_picks_stay(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        offer = _columns(session, DATED, "parks")
        assert not offer.filters[0].values.letters
        reply = _reply(_named(offer.measure, "benches"), "none",
                       [{"filter": 1, "column": _named(offer.filters[0].columns, "opened"), "value": "A"}])
        found, _, _ = _ask(session, DATED, [TABLE, reply], limits=_limits(**ONE))
    assert found.counters.failures == [] and found.counters.p6_bad_pick == 1
    part = found.trace[0]
    assert part["filters"][0]["values"]["result"] == "bad_pick"
    assert part["filters"][0]["columns"]["chosen"] == "opened"
    assert part["measure"]["chosen"] == "benches"


def test_none_on_an_empty_list_is_no_bad_pick(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        reply = _reply("none", "none", [{"filter": 1, "column": "none", "value": "none"}])
        found, _, _ = _ask(session, DATED, [TABLE, reply], limits=_limits(**ONE))
    assert found.counters.failures == [] and found.counters.p6_bad_pick == 0


def test_an_unknown_filter_number_is_ignored_and_the_rest_stays(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        offer = _columns(session, BENCHES, "parks")
        reply = _reply(_named(offer.measure, "benches"), "none",
                       [{"filter": 1, "column": "none"}, {"filter": 7, "column": "A"}])
        found, today, bodies = _ask(session, BENCHES, [TABLE, reply], limits=_limits(**ONE))
    assert len(bodies) == 2 and found.counters.failures == [] and found.counters.p6_bad_pick == 0
    assert found.trace[0]["measure"]["chosen"] == "benches"
    assert found.bindings == today


def test_a_filter_written_twice_counts_only_the_entry_that_is_kept(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        reply = _reply("none", "none", [{"filter": 1, "column": "Q"}, {"filter": 1, "column": "none"}])
        found, _, _ = _ask(session, BENCHES, [TABLE, reply], limits=_limits(**ONE))
    assert found.counters.failures == [] and found.counters.p6_bad_pick == 0
    assert "bad_picks" not in found.trace[0] and "reply" not in found.trace[0]


def test_a_filter_the_part_does_not_have_is_ignored(tmp_path: Path) -> None:
    plain = Understanding((Part("SUM", "benches", "park"),), "count")
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        offer = _columns(session, plain, "parks")
        reply = _reply(_named(offer.measure, "benches"), "none", [{"filter": 1, "column": "A", "value": "A"}])
        found, _, _ = _ask(session, plain, [TABLE, reply], limits=_limits(**ONE))
    assert found.counters.failures == [] and found.reading.parts[0].measure_column == "benches"


def test_a_part_with_no_readable_field_is_invalid_and_asked_again(tmp_path: Path) -> None:
    bad = _reply("Q", "Z", [{"filter": 1, "column": "Y", "value": "X"}])
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, _, bodies = _ask(session, BENCHES, [TABLE, bad, NONE_P6], limits=_limits(jokers=0))
    assert len(bodies) == 3 and found.counters.failures == ["p6_bad_letter"]
    assert found.counters.p6_bad_pick == 0 and found.trace[0]["measure"]["result"] == "none"


def test_a_part_with_every_pick_bad_after_the_last_attempt_keeps_today(tmp_path: Path) -> None:
    bad = _reply("Q", "Z", [{"filter": 1, "column": "Y"}])
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, today, _ = _ask(session, BENCHES, [TABLE, bad], limits=_limits(**ONE))
    assert found.bindings == today and found.trace[0]["measure"]["result"] == "invalid"


def test_other_case_and_brackets_stay_readable(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        offer = _columns(session, BENCHES, "parks")
        letter = _named(offer.measure, "benches")
        for measure in (letter.lower(), f"({letter})", "other:benches", " None "):
            found, _, _ = _ask(session, BENCHES, [TABLE, _reply(measure)], limits=_limits(**ONE))
            assert found.counters.failures == [] and found.counters.p6_bad_pick == 0, measure


def test_a_whole_reply_without_parts_is_still_invalid(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, today, _ = _ask(session, BENCHES, [TABLE, {"parts": "A"}], limits=_limits(**ONE))
    assert found.counters.failures == ["p6_missing_field"] and found.bindings == today
