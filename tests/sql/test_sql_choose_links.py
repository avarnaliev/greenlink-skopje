"""Phases 5 and 6 of the SQL route behind sql_choose_links (the owner's design of 29.11.2026): the program offers real
tables, columns and values from the data, the model only chooses among them by letter, and the program validates
every choice. Invented data, readings and replies only; the fake model server answers."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from sql.test_sql_plan_d4 import _det_d4_zip, _make_session_db

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering import prompts as prompt_names
from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.understanding import Filter, Part, Period, Understanding
from genai_skopje.budget import QuestionBudget, check_run_log
from genai_skopje.config import ConfigError
from genai_skopje.dataset import Question
from genai_skopje.model.server import ModelServer
from genai_skopje.sql import choose_links as phases
from genai_skopje.sql.binding import bind_understanding
from model.fakeserver import FakeServer, Reply

# The names of the prompts of the two phases, read so that a missing name fails as an assertion.
CHOOSE_LINKS_PROMPTS = ("choose_table_system", "choose_table", "choose_columns_system", "choose_columns")
LEXICON = load_lexicon()
PARKS = (b"park,district,benches,opened\nCity Park,Centar,12,2015-03-01\nGradski,Karposh,8,2015-06-10\n"
         b"Vodno,Centar,5,2016-01-20\n")
TREES = b"tree_id,species,district,height_m\nT1,Oak,Centar,12.5\nT2,Pine,Karposh,8.0\nT3,Oak,Aerodrom,9.1\n"
FILES = {"parks.csv": PARKS, "trees.csv": TREES}
BENCHES = Understanding((Part("SUM", "benches", "park", filters=(Filter("district", "Centar"),)),), "count")
NONE_P6 = {"parts": [{"part": 1, "measure": "none", "entity": "none", "filters": [{"filter": 1, "column": "none"}]}]}


def _local(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(f"[answering]\n{text}\n", encoding="utf-8")
    return path


def test_the_setting_is_off_by_default_and_its_prompts_are_read() -> None:
    answering = load_run_settings(None).answering
    assert getattr(answering, "sql_choose_links", None) is False
    assert tuple(getattr(answering, f"choose_links_{name}", None) for name in ("top_tables", "attempts", "jokers")) == (
        5, 2, 1)
    assert getattr(prompt_names, "CHOOSE_LINKS_PROMPTS", ()) == CHOOSE_LINKS_PROMPTS
    assert set(CHOOSE_LINKS_PROMPTS) <= set(prompt_names.PROMPT_NAMES)
    prompts = load_prompts()
    assert prompts.fields("choose_table") == {"question", "parts", "attempt", "attempts", "previous"}
    assert prompts.fields("choose_columns") == {"question", "parts", "attempt", "attempts", "previous"}


def test_the_prompts_count_in_the_run_hash_only_when_the_phases_can_run(tmp_path: Path) -> None:
    hashes = dict(load_prompts().hashes)
    off = run_settings(agent=True, sql_agent=True, sql_understand=True).prompt_hashes(hashes)
    on = run_settings(agent=True, sql_agent=True, sql_understand=True, sql_choose_links=True).prompt_hashes(hashes)
    no_reading = run_settings(agent=True, sql_agent=True, sql_choose_links=True).prompt_hashes(hashes)
    assert not set(CHOOSE_LINKS_PROMPTS) & set(off)
    assert not set(CHOOSE_LINKS_PROMPTS) & set(no_reading)
    assert set(CHOOSE_LINKS_PROMPTS) <= set(on)


def test_the_limits_of_the_phases_are_checked(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="choose_links_attempts"):
        load_run_settings(_local(tmp_path, "choose_links_attempts = 3"))
    with pytest.raises(ConfigError, match="choose_links_jokers"):
        load_run_settings(_local(tmp_path, "choose_links_jokers = 2"))
    assert load_run_settings(_local(tmp_path, "choose_links_jokers = 0")).answering.choose_links_jokers == 0


# --- Phase 5: the table of each part -----------------------------------------------------------------------------


def _question(qid: str = "q1", text: str = "How many benches do the parks in Centar have?") -> Question:
    return Question(qid, "c1", "parks", text, "", ())


def _limits(**changes: object) -> phases.ChooseLimits:
    return phases.ChooseLimits(**changes)


def _ask(session, reading: Understanding, replies: list[object], *, qid: str = "q1",
         limits: phases.ChooseLimits | None = None, room=None, text: str | None = None, budget=None):
    """The result of the two phases for `reading` with these replies of the model, today's bindings and the chats."""
    fake = FakeServer()
    try:
        ready(fake, *[item if isinstance(item, Reply) else
                      chat(item if isinstance(item, str) else json.dumps(item, ensure_ascii=False))
                      for item in replies])
        settings = run_settings(fake.url)
        bindings = bind_understanding(reading, session, session.tables, LEXICON)
        question = _question(qid) if text is None else _question(qid, text)
        found = phases.choose_links(
            question, session, reading, bindings, LEXICON, prompts=load_prompts(), server=ModelServer(settings.model),
            budget=budget or QuestionBudget(qid), room=room or (lambda cap: cap), limits=limits or _limits(),
            rank=phases.RankInputs(), packing=settings.packing, sleep=lambda _s: None)
        return found, bindings, list(fake.bodies("/api/chat"))
    finally:
        fake.close()


def _letter(letters: dict, name: str) -> str:
    return next(letter for letter, item in letters.items() if getattr(item, "name", item) == name)


def _offer(session, reading: Understanding = BENCHES, qid: str = "q1", **limits: object):
    return phases.offer_tables(session, reading, _question(qid), phases.RankInputs(), _limits(**limits))[0]


def test_phase_5_offers_the_ranked_tables_and_takes_the_one_the_model_chooses_by_letter(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, FILES) as session:
        offer = _offer(session)
        assert offer.part == 1 and set(offer.names) == {"parks", "trees"} and offer.names[0] == "parks"
        # The model may choose another table than the program's first: its choice is kept.
        found, _, bodies = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": _letter(offer.letters, "trees")}]},
                                                   NONE_P6])
    assert found.reading.parts[0].table == "trees"
    assert found.reading.parts[0].source == "trees.csv"
    assert (found.counters.p5_calls, found.counters.p5_choices, found.counters.p5_none) == (1, 1, 0)
    first = bodies[0]
    assert first["think"] is False
    assert "parks" in first["messages"][1]["content"] and "trees" in first["messages"][1]["content"]
    trace = found.trace[0]["table"]
    assert trace["offered"] == list(offer.names) and trace["program_top"] == "parks"
    assert trace["chosen"] == "trees" and trace["result"] == "chosen"


def test_phase_5_none_keeps_the_reading_and_the_bindings_of_today(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, FILES) as session:
        found, today, bodies = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": "none"}]}])
    assert found.reading == BENCHES and found.bindings == today
    assert found.counters.p5_none == 1 and found.counters.p6_calls == 0 and len(bodies) == 1
    assert found.trace[0]["table"]["result"] == "none"


def test_the_options_are_shuffled_with_the_question_id_as_seed(tmp_path: Path) -> None:
    files = {f"t{number}.csv": b"name,benches\nA,1\n" for number in range(6)}
    with _make_session_db(tmp_path, files) as session:
        def shown(qid: str) -> tuple[str, ...]:
            offer = _offer(session, qid=qid)
            assert len(offer.names) == 5
            return tuple(offer.letters[letter].name for letter in sorted(offer.letters))

        assert shown("q1") == shown("q1")
        orders = {shown(f"q{number}") for number in range(12)}
        firsts = {_offer(session, qid=f"q{number}").names[0] for number in range(12)}
    # The program's order is the same for every ID; the shown order is not.
    assert len(firsts) == 1 and len(orders) > 1


def test_an_unusable_reply_is_asked_again_once_then_the_part_keeps_today(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, FILES) as session:
        found, today, bodies = _ask(session, BENCHES, ["not json", {"choices": [{"part": 1, "table": "Z"}]}],
                                    limits=_limits(jokers=0))
    assert len(bodies) == 2 and found.counters.p5_calls == 2
    assert found.counters.failures == ["p5_not_json", "p5_bad_letter"]
    assert found.reading == BENCHES and found.bindings == today
    assert "Previous reply problem: not_json" in bodies[1]["messages"][1]["content"]
    assert found.trace[0]["table"]["result"] == "invalid"


def test_the_joker_gives_one_more_call_for_the_question(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, FILES) as session:
        offer = _offer(session)
        found, _, bodies = _ask(session, BENCHES, ["{", "{", {"choices": [
            {"part": 1, "table": _letter(offer.letters, "parks")}]}, NONE_P6])
    assert found.counters.p5_calls == 3 and found.counters.jokers == 1
    # The prompt counts the joker among the attempts from the first call on.
    assert "Attempt 1 of 3" in bodies[0]["messages"][1]["content"]
    assert "Attempt 3 of 3" in bodies[2]["messages"][1]["content"]
    assert found.reading.parts[0].table == "parks"


def test_no_room_for_a_call_skips_the_phases(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, FILES) as session:
        found, today, bodies = _ask(session, BENCHES, ["{}"], room=lambda cap: None)
    assert bodies == [] and found.reading == BENCHES and found.bindings == today
    assert found.counters.failures == ["p5_no_room"] and found.counters.p5_calls == 0
    assert found.trace[0]["table"]["result"] == "skipped"


def test_the_views_of_a_feed_are_offered_with_its_tables(tmp_path: Path) -> None:
    feed = _det_d4_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\nR2,49,0\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\nR2,S1,T3,0\n",
        "stop_times.txt": (b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                           b"T1,08:00:00,08:00:00,ST1,1\nT2,09:00:00,09:00:00,ST1,1\nT3,10:00:00,10:00:00,ST1,1\n"),
        "calendar.txt": (b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                         b"S1,1,1,1,1,1,1,1,20261201,20261231\n"),
    })
    reading = Understanding((Part("COUNT", "scheduled trips", "trip", filters=(
        Filter("route short name", "13A"), Filter("date", period=Period("2026-12-08", "2026-12-08")))),), "count")
    with _make_session_db(tmp_path, {"feed.zip": feed}) as session:
        views = {name for name, _, _ in session.helper_views}
        offer = _offer(session, reading, top_tables=10)
    assert views and views <= set(offer.names)


# --- Phase 6: the columns and values of each part in its table -----------------------------------------------------

FEED = {
    "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\nR2,49,0\n",
    "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\nR2,S1,T3,0\n",
    "stop_times.txt": (b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                       b"T1,08:00:00,08:00:00,ST1,1\nT2,09:00:00,09:00:00,ST1,1\nT3,10:00:00,10:00:00,ST1,1\n"),
    "calendar.txt": (b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                     b"S1,1,1,1,1,1,1,1,20261201,20261231\n"),
}


def _columns(session, reading: Understanding, table: str, qid: str = "q1", **limits: object):
    """The phase 6 offer of part 1 once phase 5 chose `table` for it."""
    relation = next(item for item in _offer(session, reading, qid, top_tables=10).relations if item.name == table)
    chosen = Understanding((replace(reading.parts[0], table=table),), reading.answer_type)
    return phases.offer_columns(session, chosen, {1: relation}, _question(qid), LEXICON, _limits(**limits))[1]


def _named(choices, name: str) -> str:
    return next(letter for letter, item in choices.letters.items() if item.name == name)


def _valued(choices, column: str, value: str) -> str:
    return next(letter for letter, item in choices.letters.items() if (item.column, item.value) == (column, value))


def test_phase_6_offers_a_value_written_in_the_other_script_and_binds_the_one_chosen(tmp_path: Path) -> None:
    cyrillic = "park,district,benches\nCity Park,Центар,12\nGradski,Карпош,8\nVodno,Центар,5\n".encode()
    with _make_session_db(tmp_path, {"parks.csv": cyrillic}) as session:
        offer = _columns(session, BENCHES, "parks")
        values = offer.filters[0].values
        assert ("district", "Центар") in [(item.column, item.value) for item in values.items]
        # The measure columns put the numbers first.
        assert offer.measure.items[0].name == "benches"
        reply = {"parts": [{"part": 1, "measure": _named(offer.measure, "benches"), "entity": "none",
                            "filters": [{"filter": 1, "column": "none",
                                         "value": _valued(values, "district", "Центар")}]}]}
        found, _, bodies = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": "A"}]}, reply])
    assert len(bodies) == 2 and bodies[1]["think"] is False
    assert "Центар" in bodies[1]["messages"][1]["content"]
    (binding,) = found.bindings
    assert (binding.column_status, binding.value_status) == ("bound", "bound")
    assert [(item.table, item.column, item.value) for item in binding.values] == [("parks", "district", "Центар")]
    assert (found.counters.p6_calls, found.counters.p6_choices, found.counters.p6_none) == (1, 2, 2)
    part = found.trace[0]
    assert part["measure"]["chosen"] == "benches" and part["measure"]["result"] == "chosen"
    assert (found.reading.parts[0].measure_column, found.reading.parts[0].entity_column) == ("benches", "")
    assert part["filters"][0]["values"]["chosen"] == {"column": "district", "value": "Центар"}


def test_a_value_beyond_the_sampled_values_is_found_over_the_whole_column(tmp_path: Path) -> None:
    rows = "".join(f"P{number},{name},1\n" for number, name in enumerate(
        ["Centar", "Karposh", "Aerodrom", "Butel", "Gazi Baba"], start=1))
    reading = Understanding((Part("COUNT", "parks", "park", filters=(Filter("district", "gazi baba"),)),), "count")
    with _make_session_db(tmp_path, {"parks.csv": f"park,district,benches\n{rows}".encode()}) as session:
        offer = _columns(session, reading, "parks", scan_values=2)
    assert ("district", "Gazi Baba") in [(item.column, item.value) for item in offer.filters[0].values.items]


def test_other_is_kept_only_when_the_column_or_the_value_exists(tmp_path: Path) -> None:
    reading = Understanding((Part("SUM", "benches", "park", filters=(
        Filter("district", "Karposh"), Filter("opened", period=Period("2015-01-01", "2015-12-31")))),), "count")
    reply = {"parts": [{"part": 1, "measure": "other:Benches", "entity": "other:owner",
                        "filters": [{"filter": 1, "column": "other:district", "value": "other:karposh"},
                                    {"filter": 2, "column": "other:opening_day"}]}]}
    with _make_session_db(tmp_path, FILES) as session:
        offer = _offer(session, reading)
        found, today, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": _letter(offer.letters, "parks")}]},
                                                  reply])
    district, opened = found.bindings
    assert [(item.column, item.value) for item in district.values] == [("district", "Karposh")]
    assert district.value_status == "bound"
    # A column that does not exist is refused: the filter keeps the program's own binding in the chosen table.
    assert opened == today[1] and opened.readings[0].column.startswith("opened")
    assert found.counters.p6_other_rejected == 2
    part = found.trace[0]
    assert (part["measure"]["chosen"], part["measure"]["result"]) == ("benches", "other")
    assert (part["entity"]["chosen"], part["entity"]["result"]) == (None, "other_rejected")
    assert (found.reading.parts[0].measure_column, found.reading.parts[0].entity_column) == ("benches", "")
    assert part["filters"][1]["columns"]["result"] == "other_rejected"


def test_a_value_other_than_the_data_is_refused(tmp_path: Path) -> None:
    reply = {"parts": [{"part": 1, "measure": "none", "entity": "none",
                        "filters": [{"filter": 1, "column": "other:district", "value": "other:Nowhere"}]}]}
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, _, _ = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": "A"}]}, reply])
    (binding,) = found.bindings
    # The column chosen stays; the value is searched by the program in it, as today.
    assert binding.readings[0].column == "district" and binding.values[0].value == "Centar"
    assert found.counters.p6_other_rejected == 1
    assert found.trace[0]["filters"][0]["values"]["result"] == "other_rejected"


def test_an_unusable_phase_6_reply_keeps_the_program_s_bindings_in_the_chosen_table(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, today, bodies = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": "A"}]}, "no", "no"],
                                    limits=_limits(jokers=0))
    assert len(bodies) == 3 and found.counters.p6_calls == 2
    assert found.counters.failures == ["p6_not_json", "p6_not_json"]
    assert found.bindings == today and found.reading.parts[0].table == "parks"
    assert found.trace[0]["measure"]["result"] == "invalid"


def test_a_view_chosen_in_phase_5_offers_its_sampled_values(tmp_path: Path) -> None:
    reading = Understanding((Part("COUNT", "scheduled trips", "trip", filters=(Filter("route short name", "13A"),)),),
                            "count")
    with _make_session_db(tmp_path, {"feed.zip": _det_d4_zip(FEED)}) as session:
        view = next(name for name, _, _ in session.helper_views if name.endswith("gtfs_trips"))
        table_offer = _offer(session, reading, top_tables=10)
        offer = _columns(session, reading, view, top_tables=10)
        values = offer.filters[0].values
        reply = {"parts": [{"part": 1, "measure": "none", "entity": _named(offer.entity, "trip_id"),
                            "filters": [{"filter": 1, "column": "none",
                                         "value": _valued(values, "route_short_name", "13A")}]}]}
        found, _, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": _letter(table_offer.letters, view)}]},
                                              reply], limits=_limits(top_tables=10))
    (binding,) = found.bindings
    assert [(item.table, item.column, item.value) for item in binding.values] == [(view, "route_short_name", "13A")]
    assert found.reading.parts[0].table == view


# --- On the SQL route ----------------------------------------------------------------------------------------------

TRACE_PARKS = (b"park,district,benches,opened\nCity Park,Centar,12,2015-03-01\nGradski,Karposh,8,2015-06-10\n"
               b"Vodno,Centar,5,2016-01-20\nKej,Centar,3,2015-11-02\n")
COUNT_READING = {"parts": [{"op": "COUNT", "measure": "parks", "entity": "park",
                            "filters": [{"column": "district", "value": "Centar"},
                                        {"column": "opened", "period": {"start": "2015", "end": "2015"}}],
                            "depends_on": []}], "answer_type": "count"}
COUNT_P6 = {"parts": [{"part": 1, "measure": "none", "entity": "none",
                       "filters": [{"filter": 1, "column": "other:district", "value": "other:centar"},
                                   {"filter": 2, "column": "none"}]}]}


def _route(tmp_path: Path, replies: list[dict], **settings: object) -> tuple[dict, dict, list[dict]]:
    from sql.test_sql_plan_d4 import _run_d4_e2e

    code, preds, logs, bodies = _run_d4_e2e(
        tmp_path, "route", [("parks.csv", TRACE_PARKS, "SRC_P")],
        Question("q_cl", "c1", "parks", "How many parks in Centar opened in 2015?", "", ("SRC_P",)), replies,
        sql_understand=True, sql_plan_execute=True, trace=True, trace_path=tmp_path / "trace.jsonl", **settings)
    assert code == 0 and preds["q_cl"]["answer"] == "2 parks."
    assert check_run_log(tmp_path / "route" / "out" / "run.jsonl") == []
    counters = next(entry for entry in logs if entry.get("type") == "answer")["counters"]
    line = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])
    return counters, line, bodies


def test_on_the_route_the_phases_run_after_the_reading_and_d4_uses_their_bindings(tmp_path: Path) -> None:
    counters, line, bodies = _route(tmp_path, [COUNT_READING, {"choices": [{"part": 1, "table": "A"}]}, COUNT_P6,
                                               {"action": "answer", "text": "2 parks."}], sql_choose_links=True)
    assert len(bodies) == 4
    assert bodies[1]["messages"][0]["content"].startswith("You choose tables")
    assert bodies[2]["messages"][0]["content"].startswith("You choose columns")
    assert (counters["p5_calls"], counters["p5_choices"], counters["p6_calls"], counters["p6_choices"]) == (1, 1, 1, 2)
    assert counters["p6_other_rejected"] == 0 and counters["choose_failures"] == []
    assert counters["d4_executed"] == 1
    assert line["understanding"]["parts"][0]["table"] == "parks"
    (part,) = line["choose_links"]
    assert part["table"]["chosen"] == "parks" and part["filters"][0]["values"]["result"] == "other"
    district = next(item for item in line["bindings"] if item["role"] == "filter" and item["filter"] == 1)
    assert (district["table"], district["column"], district["bound_value"]) == ("parks", "district", "Centar")


def test_guard_off_the_route_sends_no_call_of_the_phases_and_logs_nothing_of_them(tmp_path: Path) -> None:
    # Guard test: with sql_choose_links off (the default) the route is that of Build 2.
    counters, line, bodies = _route(tmp_path, [COUNT_READING, {"action": "answer", "text": "2 parks."}])
    assert len(bodies) == 2
    assert not {key for key in counters if key.startswith(("p5_", "p6_", "choose_"))}
    assert "choose_links" not in line
    assert not {"measure_column", "entity_column"} & set(line["understanding"]["parts"][0])


def test_guard_a_period_offers_first_the_columns_that_hold_dates_even_without_a_date_word(tmp_path: Path) -> None:
    # Guard test: the store marks a date column by its unit, so a period ranks it first without a date word.
    reading = Understanding((Part("COUNT", "parks", "park", filters=(
        Filter("when it opened", period=Period("2015-01-01", "2015-12-31")),)),), "count")
    dated = b"park,benches,first_visit,area\nCity Park,12,03/01/2015,1.5\nGradski,8,06/10/2015,2.0\n"
    with _make_session_db(tmp_path, {"parks.csv": PARKS, "dated.csv": dated}) as session:
        iso = _columns(session, reading, "parks").filters[0].columns.items
        written = _columns(session, reading, "dated").filters[0].columns.items
    assert iso[0].name.startswith("opened")
    assert written[0].name.startswith("first_visit")


# --- Replies the phases cannot use, and a spent budget (coverage of behaviour already in place) -------------------


@pytest.mark.parametrize(("reply", "code"), [
    ({"choices": {"part": 1}}, "p5_missing_field"),
    ({"choices": [{"part": 9, "table": "A"}]}, "p5_bad_part"),
    ({"choices": [{"part": 1, "table": 3}]}, "p5_bad_choice"),
    (chat('{"choices": [', done_reason="length"), "p5_length"),
])
def test_guard_a_phase_5_reply_it_cannot_use_is_named_by_its_problem(tmp_path: Path, reply: object,
                                                                      code: str) -> None:
    with _make_session_db(tmp_path, FILES) as session:
        found, today, _ = _ask(session, BENCHES, [reply], limits=_limits(attempts=1, jokers=0))
    assert found.counters.failures == [code] and found.bindings == today


@pytest.mark.parametrize(("reply", "code"), [
    ({"parts": "A"}, "p6_missing_field"),
    ({"parts": [{"part": 1, "filters": "A"}]}, "p6_bad_field"),
    ({"parts": [{"part": 1, "measure": "Q"}]}, "p6_bad_letter"),
])
def test_guard_a_phase_6_reply_it_cannot_use_keeps_the_program_s_bindings(tmp_path: Path, reply: object,
                                                                         code: str) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, today, _ = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": "A"}]}, reply],
                               limits=_limits(attempts=1, jokers=0))
    assert found.counters.failures == [code] and found.bindings == today
    assert found.reading.parts[0].measure_column == ""


def test_guard_a_budget_spent_after_phase_5_ends_phase_6_without_a_call(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, today, bodies = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": "A"}]}, NONE_P6],
                                    budget=QuestionBudget("q1", max_calls=1))
    assert len(bodies) == 1 and found.counters.failures == ["p6_budget_exhausted"]
    assert found.bindings == today and found.trace[0]["measure"]["result"] == "skipped"
