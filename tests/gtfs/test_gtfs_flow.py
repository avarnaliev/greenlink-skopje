"""The GTFS family end to end (30.11.2026): the provider on the invented mini feed, the optional call and its checks,
the evidence from the rows of the feed, the fallback, and the run with the fake server. No data of the challenge."""

import io
import json
from datetime import date
from pathlib import Path

import pytest

from answering.answerfixtures import chat, ready, reply, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, read_predictions, run_questions
from genai_skopje.dataset import Question
from genai_skopje.families.provider import NotRecognized
from genai_skopje.families.sheet import build_sheet
from genai_skopje.gtfs.facts import Feed, Mentions, RowRef
from genai_skopje.gtfs.pick import MAX_BUFFER_S, Wants, checked, guide_text, wants
from genai_skopje.gtfs.provider import GtfsProvider, _Recognized
from genai_skopje.model.server import ModelServer
from genai_skopje.retrieval.guides import Guide
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture
from gtfs.minifeed import NAME, TEXTS, loose_manifest, write_source, zip_manifest

PATHS = "How many trips run on 2026-04-04, and how long is the walk from Alder East Entrance to Alder Main Platform?"


@pytest.fixture(autouse=True)
def one_sheet_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests keep the v1 path (`facts` and one sheet) end to end: the menu of skeleton v2 is hidden, because a
    family with a menu is answered part by part by the generic part (see test_gtfs_menu.py)."""
    monkeypatch.delattr(_Recognized, "kinds")


def settings_for(fake_url: str = "http://127.0.0.1:9", **answering: object):
    return run_settings(fake_url, **({"family_gtfs": True} | answering))


class NoAsk:
    """An optional call that gives nothing."""
    prompts = load_prompts()

    def __call__(self, *args):
        return None


class StrictAsk(NoAsk):
    def __call__(self, *args):
        raise AssertionError("no optional call expected")


def recognized(tmp_path: Path, manifest, text: str = PATHS, context: str = "", **answering: object):
    question = Question("q1", "c1", "transit", text, context, tuple(manifest))
    return GtfsProvider().recognize(question, manifest, tmp_path, [], settings_for(**answering))


def labelled(tmp_path: Path, manifest, text: str = PATHS, context: str = "", **answering: object):
    found = recognized(tmp_path, manifest, text, context, **answering)
    sheet = build_sheet(found.facts(NoAsk()), 100_000)
    return found, sheet


def label_of(sheet, name: str) -> str:
    return next(f"F{i}" for i, fact in enumerate(sheet.facts, start=1) if fact.name == name)


# Recognition.

def test_the_provider_is_on_with_its_flag_only() -> None:
    assert GtfsProvider().enabled(settings_for().answering) and not GtfsProvider().enabled(run_settings().answering)
    assert GtfsProvider().name == "gtfs"


def test_a_question_over_other_files_is_not_recognised(tmp_path: Path) -> None:
    manifest = {"SP": write_source(tmp_path, "SP", "permits.csv", b"permit,zone\nP1,1\n")}
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest)
    assert error.value.code == "no_feed"


def test_a_question_that_mentions_nothing_of_the_feed_gets_the_facts_of_the_whole_feed(tmp_path: Path) -> None:
    found, sheet = labelled(tmp_path, zip_manifest(tmp_path), "How many agencies are there in the GTFS feed?")
    names = [fact.name for fact in sheet.facts]
    assert "GTFS files that are not in the feed" in names and "row 1 of agency" in names


def test_a_day_named_without_a_number_is_recognised_for_the_optional_call(tmp_path: Path) -> None:
    assert recognized(tmp_path, zip_manifest(tmp_path), "How many trips run on Christmas in the GTFS feed?") is not None


def test_a_feed_named_only_as_a_distraction_is_left_to_the_other_source(tmp_path: Path) -> None:
    manifest = zip_manifest(tmp_path) | {"SR": write_source(tmp_path, "SR", "annual_report.pdf", b"%PDF-1.4 x")}
    context = "Use the figures of annual_report.pdf."
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest, "How many staff are there?", context)
    assert error.value.code == "other_source"
    # A date the feed does not cover is no entity of the feed either.
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest, "How many staff were there on 2019-05-05?", context)
    assert error.value.code == "other_source"


def test_a_question_with_no_other_source_and_no_reference_is_not_of_the_feed(tmp_path: Path) -> None:
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, zip_manifest(tmp_path), "How many staff are there?")
    assert error.value.code == "no_feed_reference"


@pytest.mark.parametrize("text", ["How many agencies are in stops.txt?", "How many stops have location_type 1?",
                                  "How many agencies are in mini_feed.zip?", "How many agencies are in the GTFS data?"])
def test_a_question_about_the_whole_feed_that_refers_to_it_builds_the_sheet(tmp_path: Path, text: str) -> None:
    manifest = zip_manifest(tmp_path) | {"SR": write_source(tmp_path, "SR", "annual_report.pdf", b"%PDF-1.4 x")}
    assert recognized(tmp_path, manifest, text, "See annual_report.pdf as well.") is not None


def test_an_entity_of_the_feed_needs_no_reference(tmp_path: Path) -> None:
    assert recognized(tmp_path, zip_manifest(tmp_path), "How many trips run on 2026-04-04?") is not None
    assert recognized(tmp_path, zip_manifest(tmp_path), "Which trips stop at Alder Main Platform?") is not None


# Facts and where they come from.

def test_the_facts_follow_the_question_and_name_the_rows_of_the_files(tmp_path: Path) -> None:
    found, sheet = labelled(tmp_path, zip_manifest(tmp_path))

    names = [fact.name for fact in sheet.facts]
    assert "trips active on 2026-04-04 after calendar_dates" in names
    assert any(name.startswith("walking time from EA1 to PA1") or "EA1" in name and "PA1" in name for name in names)
    assert names[-1].startswith(("rows in", "standard GTFS files", "agency", "earliest", "latest", "routes", "the feed"))\
        or sheet.facts[-1].topic == "overview"
    fact = next(f for f in sheet.facts if f.name == "trips active on 2026-04-04 after calendar_dates")
    assert fact.value == 2 and fact.refs


def test_locators_name_the_member_of_a_zip_or_the_row_of_a_loose_file(tmp_path: Path) -> None:
    zipped = zip_manifest(tmp_path)
    found = recognized(tmp_path, zipped)
    assert found.locate(RowRef("stops", 4)) == (zipped["SZ"], 'member "stops.txt", row 4')
    assert found.locate(RowRef("stops")) == (zipped["SZ"], 'member "stops.txt", header')
    assert found.locate(RowRef("fare_products", 1)) is None

    loose = loose_manifest(tmp_path / "loose")
    found = recognized(tmp_path / "loose", loose)
    source, locator = found.locate(RowRef("stops", 4))
    assert source.original_file == "stops.txt" and locator == "row 4"
    assert found.locate(RowRef("stops"))[1] == "header"


def test_the_values_of_the_facts_are_the_text_of_the_files(tmp_path: Path) -> None:
    _, sheet = labelled(tmp_path, zip_manifest(tmp_path), "When does trip TX1 arrive at PB1, and what is stop SA's code?")
    assert "25:10:00" in [fact.value for fact in sheet.facts]


def test_a_time_past_midnight_gets_its_local_and_utc_time_in_the_summer_zone(tmp_path: Path) -> None:
    _, sheet = labelled(tmp_path, zip_manifest(tmp_path), "When does trip TX1 end on 2026-04-04?")
    text = sheet.text
    # 2026-04-04 25:10:00 is 01:10 on 2026-04-05 in Europe/Berlin (UTC+2 in April): 23:10 UTC on the 4th.
    assert "2026-04-05 01:10:00" in text and "2026-04-04T23:10:00Z" in text


def test_the_in_seat_transfer_with_an_empty_minimum_time_is_not_zero(tmp_path: Path) -> None:
    _, sheet = labelled(tmp_path, zip_manifest(tmp_path), "What is the transfer from TX1 to TX2 at PB1?")
    fact = next(f for f in sheet.facts if f.name.endswith("min_transfer_time"))
    assert fact.value is None and "not zero" in fact.note


def test_pathway_facts_with_a_time_of_zero_and_a_one_way_pathway(tmp_path: Path) -> None:
    _, sheet = labelled(tmp_path, zip_manifest(tmp_path), "Walk from EB1 to PB1, and from PA1 to EA1.")
    text = sheet.text
    assert "from EB1 to PB1" in text and "0 s" in text
    # EA1 -> NA1 is one way: PA1 to EA1 has no path along the directions.
    assert "no path" in text or "undirected" in text


def test_the_buffer_and_time_the_program_reads_give_the_departure_without_an_optional_call(tmp_path: Path) -> None:
    text = "Walking from EA1 to PA1 with a buffer of 90 seconds, when must I leave to arrive by 08:30?"
    _, sheet = labelled(tmp_path, zip_manifest(tmp_path), text)
    latest = next(f for f in sheet.facts if f.topic == "departure" and f.name.startswith("latest start"))
    # Walking EA1 -> NA1 -> PA1 takes 30 + 40 s; plus 90 s: 160 s before 08:30:00.
    assert latest.value == "08:27:20"


# The optional call.

def test_the_optional_call_is_made_only_for_what_the_program_cannot_read(tmp_path: Path) -> None:
    feed = Feed.from_csv_texts(TEXTS)
    cfg = settings_for().answering
    nothing = Mentions()
    assert not wants(feed, nothing, "How many trips run on 2026-04-04?", cfg).any()
    assert wants(feed, nothing, "Trips on Christmas?", cfg).dates
    assert wants(feed, nothing, "A route that avoids the stairs.", cfg).modes
    assert not wants(Feed.from_csv_texts({"stops": TEXTS["stops"]}), nothing, "avoid the stairs", cfg).modes
    assert wants(feed, nothing, "Add a safety buffer.", cfg).buffer
    assert not wants(feed, Mentions(buffer_s=30), "Add a safety buffer.", cfg).buffer
    assert wants(feed, nothing, "I must arrive by half past eight.", cfg).depart


def test_what_the_optional_call_gives_is_checked_against_the_feed() -> None:
    feed = Feed.from_csv_texts(TEXTS)
    everything = Wants(True, True, True, True)
    good = {"dates": ["2026-12-25", "2026-12-25"], "mode_sets": [{"name": " no   stairs ", "modes": [1, 5]}],
            "buffer_s": 90, "depart_at": "8:30:00"}
    picked = checked(good, everything, feed)
    assert picked.dates == (date(2026, 12, 25),) and picked.buffer_s == 90 and picked.depart_at == "08:30:00"
    assert picked.mode_sets[0].name == "no stairs" and picked.mode_sets[0].modes == frozenset({1, 5})

    bad = {"dates": ["2031-01-01", "x", 5], "mode_sets": [{"name": "a", "modes": [0, 8]}, {"name": "", "modes": [1]},
                                                          {"name": "b", "modes": [1, 9]}, "text", {"name": "c"}],
           "buffer_s": MAX_BUFFER_S + 1, "depart_at": "25:99:00"}
    nothing = checked(bad, everything, feed)
    assert (nothing.dates, nothing.mode_sets, nothing.buffer_s, nothing.depart_at) == ((), (), None, None)
    assert checked({"buffer_s": -1}, everything, feed).buffer_s is None
    assert checked({"buffer_s": True}, everything, feed).buffer_s is None
    assert checked({"buffer_s": 0}, everything, feed).buffer_s == 0
    # A value that was not asked for is ignored.
    assert checked(good, Wants(), feed) == checked({}, Wants(), feed)


def test_the_guide_text_is_cut_and_empty_is_none_text() -> None:
    assert guide_text([], 100) == "(none)"
    from genai_skopje.readers import Chunk, Piece
    from genai_skopje.locators import Line
    guide = Guide("SG", "FeedGuide.txt", True, (Chunk("SG", "FeedGuide.txt", Piece(Line(1), "abcdefghij")),))
    assert guide_text([guide], 4) == "abcd"


def test_a_named_set_of_modes_from_the_optional_call_changes_the_walking_routes(tmp_path: Path) -> None:
    found = recognized(tmp_path, zip_manifest(tmp_path), "Walk from EA1 to PA1 on a route that avoids the stairs.")
    calls: list = []

    class Asked(NoAsk):
        def __call__(self, system, prompt, schema, max_tokens):
            calls.append((system, prompt, max_tokens))
            return {"dates": [], "mode_sets": [{"name": "no stairs", "modes": [1, 5]}], "buffer_s": None,
                    "depart_at": None}

    sheet = build_sheet(found.facts(Asked()), 100_000)
    assert len(calls) == 1 and calls[0][2] == 200
    assert "avoids the stairs" in calls[0][1] and "5: elevator" in calls[0][1] and "2026-01-01 to 2026-12-29" in calls[0][1]
    assert "no stairs" in sheet.text
    # With the stairs allowed the walk is 30 + 40 s; without them 30 + 70 s.
    assert any(f.value == 70 + 30 and "no stairs" in f.name for f in sheet.facts if f.topic == "route")


def test_the_optional_call_is_not_made_when_the_setting_is_off(tmp_path: Path) -> None:
    found = recognized(tmp_path, zip_manifest(tmp_path), "Trips on Christmas, stop PA1?", gtfs_pick=False)
    assert found.facts(StrictAsk())


# The run.

def run(tmp_path: Path, fake: FakeServer, manifest, text: str, context: str, replies, **answering: object):
    ready(fake, *replies)
    settings = run_settings(fake.url, **answering)
    out_dir = tmp_path / "out"
    inputs = RunInputs(tmp_path, None, manifest, settings, load_prompts(), "c" * 40, "gpu", "p", out_dir / "trace.jsonl")
    out = io.StringIO()
    question = Question("q1", "c1", "transit", text, context, tuple(manifest))
    assert run_questions([question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                         out_dir / "predictions.json", out, sleep=lambda seconds: None) == 0, out.getvalue()
    log = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    trace = out_dir / "trace.jsonl"
    return (read_predictions(out_dir / "predictions.json")["q1"], [e for e in log if e["type"] == "answer"][0],
            [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()] if trace.exists() else [])


def model_reply(tmp_path: Path, manifest, *names: str, text: str = PATHS, context: str = "") -> str:
    _, sheet = labelled(tmp_path, manifest, text, context)
    return json.dumps({"answer": "Two trips run on that Saturday.", "facts": [label_of(sheet, n) for n in names]})


def test_a_zip_feed_is_answered_with_two_calls_at_most_and_evidence_from_its_rows(tmp_path: Path, fake: FakeServer) -> None:
    manifest = zip_manifest(tmp_path)
    cited = model_reply(tmp_path, manifest, "trips active on 2026-04-04 after calendar_dates")
    answer, line, trace = run(tmp_path, fake, manifest, PATHS, "", [chat(cited)], family_gtfs=True)

    assert answer.text == "Two trips run on that Saturday."
    assert answer.evidence and all(item.startswith(f"SZ | {NAME}, member \"") for item in answer.evidence)
    assert any('member "calendar_dates.txt", row 1' in item or 'member "trips.txt"' in item for item in answer.evidence)
    assert len(answer.evidence) <= 6 and len(set(answer.evidence)) == len(answer.evidence)
    counters = line["counters"]
    assert counters["family_route"] == 1 and counters["family_calls"] == 1 and counters["family_name"] == ["gtfs"]
    assert line["calls"] == 1 and len(fake.bodies("/api/chat")) == 1
    assert trace[0]["route"] == "gtfs" and trace[0]["cited"] == [cited_label(cited)]


def cited_label(raw: str) -> str:
    return json.loads(raw)["facts"][0]


def test_separate_files_are_answered_with_evidence_of_their_own_sources(tmp_path: Path, fake: FakeServer) -> None:
    manifest = loose_manifest(tmp_path)
    cited = model_reply(tmp_path, manifest, "trips active on 2026-04-04 after calendar_dates")
    answer, _, _ = run(tmp_path, fake, manifest, PATHS, "", [chat(cited)], family_gtfs=True)

    assert answer.evidence and all(item.split(" | ")[0].startswith("SL") for item in answer.evidence)
    # The fact counts trips of a whole file: its place is the file's header.
    assert any(" | trips.txt, header | " in item or " | calendar_dates.txt, row " in item for item in answer.evidence)


def test_the_optional_call_and_the_answer_are_two_calls(tmp_path: Path, fake: FakeServer) -> None:
    manifest = zip_manifest(tmp_path)
    text, context = "Walk from EA1 to PA1 on a route that avoids the stairs.", "Report seconds."
    pick = json.dumps({"dates": [], "mode_sets": [{"name": "no stairs", "modes": [1, 5]}], "buffer_s": None,
                       "depart_at": None})
    answer, line, _ = run(tmp_path, fake, manifest, text, context,
                          [chat(pick), chat(json.dumps({"answer": "100 seconds.", "facts": []}))], family_gtfs=True)

    assert answer.text == "100 seconds." and line["calls"] == 2 and line["counters"]["family_tokens"] == 40
    first, second = fake.bodies("/api/chat")
    assert first["messages"][0]["content"] == load_prompts().fill("gtfs_pick_system")
    assert "no stairs" in second["messages"][1]["content"] and "F1 [" in second["messages"][1]["content"]
    assert "A time past 24:00:00" in second["messages"][1]["content"]


def test_a_question_over_other_files_goes_the_old_way_without_a_call_of_the_family(tmp_path: Path, fake: FakeServer) -> None:
    manifest = {"SP": write_source(tmp_path, "SP", "permits.csv", b"permit,zone\nP1,1\nP2,2\n")}
    answer, line, trace = run(tmp_path, fake, manifest, "How many permits?", "",
                              [chat(json.dumps({"action": "answer", "text": "There are 2 permits."})),
                               chat(reply("There are 2 permits."))], family_gtfs=True)

    assert line["counters"]["family_fallback"] == ["no_feed"] and line["counters"]["family_calls"] == 0
    assert line["counters"]["family_route"] == 0
    assert trace[0]["route"] == "gtfs_fallback" and trace[0]["reason"] == "no_feed"


def test_with_the_flag_off_the_run_is_the_old_one(tmp_path: Path, fake: FakeServer) -> None:
    manifest = zip_manifest(tmp_path)
    _, line, trace = run(tmp_path, fake, manifest, PATHS, "",
                         [chat(json.dumps({"action": "answer", "text": "Two."})), chat(reply("Two."))])
    assert not [name for name in line["counters"] if name.startswith("family_")]
    assert not [item for item in trace if item.get("family")]
    assert all("family_answer_system" not in json.dumps(body) for body in fake.bodies("/api/chat"))
