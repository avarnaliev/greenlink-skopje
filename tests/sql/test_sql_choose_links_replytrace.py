"""The text of a bad reply of phase 5 or 6 goes to the trace of a Train or dev run (measurement of 30.11.2026)."""

from __future__ import annotations

import json
from pathlib import Path

from sql.test_sql_choose_links import BENCHES, FILES, NONE_P6, PARKS, _ask, _limits
from sql.test_sql_plan_d4 import _make_session_db

TABLE = {"choices": [{"part": 1, "table": "A"}]}
ONE = {"attempts": 1, "jokers": 0}


def _reply(measure: object = "none", entity: object = "none", filters: object = None) -> dict:
    return {"parts": [{"part": 1, "measure": measure, "entity": entity,
                       "filters": [{"filter": 1, "column": "none"}] if filters is None else filters}]}


def test_an_invalid_reply_is_written_to_the_trace_cut_to_600_characters(tmp_path: Path) -> None:
    long = "x" * 900
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, _, _ = _ask(session, BENCHES, [TABLE, long], limits=_limits(**ONE))
    assert found.trace[0]["reply"] == long[:600]


def test_a_partly_invalid_reply_is_written_to_the_trace_and_a_clean_one_is_not(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        partly, _, _ = _ask(session, BENCHES, [TABLE, _reply("Q")], limits=_limits(**ONE))
        clean, _, _ = _ask(session, BENCHES, [TABLE, NONE_P6], limits=_limits(**ONE))
    assert json.loads(partly.trace[0]["reply"])["parts"][0]["measure"] == "Q"
    assert "reply" not in clean.trace[0]


def test_an_invalid_phase_5_reply_is_written_to_the_trace(tmp_path: Path) -> None:
    text = "not json " * 100
    with _make_session_db(tmp_path, FILES) as session:
        found, _, _ = _ask(session, BENCHES, [text], limits=_limits(**ONE))
    assert found.trace[0]["table"]["reply"] == text[:600]
