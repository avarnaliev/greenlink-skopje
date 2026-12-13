"""The tables family end to end (30.11.2026): reading the question's tables and documents, recognition and its codes,
call A with its retry (fake ask), the audit after the analyses, the places of the facts, and the run with the fake
server. Synthetic tables only (tests/tables/fixtures.py); no data of the challenge."""

import io
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, read_predictions, run_questions
from genai_skopje.dataset import Question
from genai_skopje.families.provider import Kind, Menu, NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.families.sheet import build_sheet
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.model.server import ModelServer
from genai_skopje.retrieval.guides import Guide
from genai_skopje.tables import provider as provider_module
from genai_skopje.tables import typed
from genai_skopje.tables.kinds import KIND_MENU
from genai_skopje.tables.provider import NOTES, TablesProvider
from gtfs.minifeed import TEXTS, write_source
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture
from tables.fixtures import METADATA_JSON, README_TEXT, fixture_texts

NOTES_TEXT = "The daily file sums the hourly file.\nIt is checked once a week.\n"
ASK = "What is the total of alpha in the daily table?"
SUM_ALPHA = {"id": "r1", "kind": "aggregate", "table": "daily", "measure": {"fn": "sum", "column": "alpha"}}


def settings_for(**answering: object):
    return run_settings("http://127.0.0.1:9", **({"family_tables": True, "tables_typed": False, "tables_min_documented_share": 0.0,
                                                                              "tables_min_rows": 0} | answering))


def manifest_in(data_dir: Path, readme: bool = False, notes: bool = True, metadata: bool = True) -> dict:
    texts = fixture_texts()
    items = {"SD": ("daily.csv", texts["daily"]), "SH": ("hourly.csv", texts["hourly"])}
    if notes:
        items["SN"] = ("notes.txt", NOTES_TEXT)
    if metadata:
        items["SM"] = ("metadata.json", METADATA_JSON)
    if readme:
        items["SR"] = ("README.txt", README_TEXT)
    return {sid: write_source(data_dir, sid, name, text.encode()) for sid, (name, text) in items.items()}


def recognized(tmp_path: Path, manifest, text: str = ASK, context: str = "", guides=(), **answering: object):
    question = Question("q1", "c1", "tables", text, context, tuple(manifest))
    return TablesProvider().recognize(question, manifest, tmp_path, list(guides), settings_for(**answering))


class FakeAsk:
    """Gives the replies in order (then None) and keeps the calls."""
    prompts = load_prompts()

    def __init__(self, *replies) -> None:
        self.replies, self.calls = list(replies), []

    def __call__(self, system, prompt, schema, max_tokens):
        self.calls.append((system, prompt, schema, max_tokens))
        return self.replies.pop(0) if self.replies else None


def analysis_values(facts) -> list:
    return [fact.value for fact in facts if fact.topic == "analysis"]


# Recognition and reading.

def test_the_provider_is_on_with_its_flag_only_and_is_last_in_the_registry() -> None:
    assert TablesProvider().enabled(settings_for().answering) and not TablesProvider().enabled(run_settings().answering)
    assert TablesProvider().name == "tables"
    # The more specific families first (their number grows as they are merged); tables, the most general, last.
    names = [item.name for item in providers()]
    assert names[0] == "gtfs" and names[-1] == "tables" and names.count("tables") == 1


def test_the_tables_and_the_documents_of_the_question_are_read(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path, readme=True))
    tables = found.loaded.tables
    assert set(tables.tables) == {"daily", "hourly"} and len(tables.rows("daily")) == 10
    assert len(tables.rows("hourly")) == 237 and tables.rows("daily")[0]["alpha"] == "300"
    # The README is a guide: not a document. The notes and the metadata are documents, in the order of the sources.
    assert [name for name, _ in found.loaded.documents] == ["notes.txt", "metadata.json"]
    assert found.notes.startswith(NOTES) and "== notes.txt ==" in found.notes and "== metadata.json ==" in found.notes
    assert "Notes on the two files" not in found.notes


def test_the_notes_are_the_conventions_alone_without_documents(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path, notes=False, metadata=False))
    assert found.notes == NOTES and "empty cell is not zero" in NOTES and "tables are what the facts count" in NOTES


def test_a_guide_given_by_the_skeleton_is_not_a_table(tmp_path: Path) -> None:
    guide = Guide("SH", "hourly.csv", True, ())
    found = recognized(tmp_path, manifest_in(tmp_path), guides=[guide])
    assert set(found.loaded.tables.tables) == {"daily"}


def test_two_sources_with_one_file_name_get_numbered_stems(tmp_path: Path) -> None:
    text = fixture_texts()["daily"]
    manifest = {"S1": write_source(tmp_path, "S1", "daily.csv", text.encode()),
                "S2": write_source(tmp_path, "S2", "Daily.CSV", text.encode()),
                "S3": write_source(tmp_path, "S3", "daily.tsv", text.replace(",", "\t").encode())}
    found = recognized(tmp_path, manifest)
    assert list(found.loaded.tables.tables) == ["daily", "daily_2", "daily_3"]
    assert found.loaded.tables.rows("daily_3")[0]["alpha"] == "300"
    assert found.locate(RowRef("daily_2", 3))[0].source_id == "S2"


def test_a_text_file_that_is_a_table_is_a_table_and_the_names_are_lower_case(tmp_path: Path) -> None:
    manifest = {"S1": write_source(tmp_path, "S1", "Plain.TXT", b"Key,Value\nk1,5\nk2,\n")}
    found = recognized(tmp_path, manifest)
    row = found.loaded.tables.rows("plain")[1]
    assert row["key"] == "k2" and row["value"] == "" and not found.loaded.documents


def test_a_question_without_tables_is_not_recognised(tmp_path: Path) -> None:
    manifest = {"SN": write_source(tmp_path, "SN", "notes.txt", NOTES_TEXT.encode()),
                "SM": write_source(tmp_path, "SM", "metadata.json", METADATA_JSON.encode())}
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest)
    assert error.value.code == "no_tables"


def test_a_gtfs_feed_is_not_recognised(tmp_path: Path) -> None:
    manifest = {f"SL{n}": write_source(tmp_path, f"SL{n}", f"{stem}.txt", text.encode())
                for n, (stem, text) in enumerate(TEXTS.items(), start=1)}
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest)
    assert error.value.code == "gtfs_feed"


def with_other(tmp_path: Path, name: str) -> dict:
    manifest = manifest_in(tmp_path)
    manifest["SX"] = write_source(tmp_path, "SX", name, b"binary-ish content")
    return manifest


def test_tables_with_text_documents_are_recognised_with_the_text_only_setting(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path, readme=True), tables_text_sources_only=True)
    assert set(found.loaded.tables.tables) == {"daily", "hourly"}


@pytest.mark.parametrize("name", ["areas.geojson", "book.XLSX", "plan.pdf", "map.gpkg", "pack.zip", "photo.png"])
def test_a_source_of_another_format_is_not_recognised_with_the_text_only_setting(tmp_path: Path, name: str) -> None:
    manifest = with_other(tmp_path, name)
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest, tables_text_sources_only=True)
    assert error.value.code == "other_formats"
    # With the setting off the other source is ignored, as before.
    found = recognized(tmp_path, manifest, tables_text_sources_only=False)
    assert set(found.loaded.tables.tables) == {"daily", "hourly"}


def test_a_guide_of_another_format_does_not_block_the_text_only_setting(tmp_path: Path) -> None:
    guide = Guide("SX", "areas.geojson", True, ())
    found = recognized(tmp_path, with_other(tmp_path, "areas.geojson"), guides=[guide], tables_text_sources_only=True)
    assert set(found.loaded.tables.tables) == {"daily", "hourly"}


def test_the_text_only_setting_is_not_in_the_hash_when_the_flag_is_off() -> None:
    prompts = load_prompts()
    base = run_settings()
    other = replace(base, answering=replace(base.answering, tables_text_sources_only=False))
    assert other.run_hash(prompts.hashes) == base.run_hash(prompts.hashes)
    on = replace(base, answering=replace(base.answering, family_tables=True))
    on_other = replace(on, answering=replace(on.answering, tables_text_sources_only=False))
    assert on.run_hash(prompts.hashes) != on_other.run_hash(prompts.hashes)


@pytest.mark.parametrize("limit", [{"tables_max_rows": 200}, {"tables_max_file_bytes": 500},
                                   {"tables_max_tables": 1}])
def test_tables_over_a_limit_are_not_read(tmp_path: Path, limit: dict) -> None:
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest_in(tmp_path), **limit)
    assert error.value.code == "tables_too_large"


def test_the_row_limit_holds_exactly_on_the_boundary(tmp_path: Path) -> None:
    # 10 daily rows + 237 hourly rows = 247: exactly the limit is read, one below is not.
    assert recognized(tmp_path, manifest_in(tmp_path), tables_max_rows=247, tables_max_tables=2) is not None
    with pytest.raises(NotRecognized):
        recognized(tmp_path, manifest_in(tmp_path), tables_max_rows=246)


def test_a_damaged_table_is_not_recognised(tmp_path: Path) -> None:
    manifest = manifest_in(tmp_path)
    manifest["SX"] = write_source(tmp_path, "SX", "broken.csv", b"a,b\n1,\x002\n")
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest)
    assert error.value.code == "tables_unreadable"


def test_a_source_whose_file_changed_is_not_recognised(tmp_path: Path) -> None:
    manifest = manifest_in(tmp_path)
    (tmp_path / manifest["SD"].file).write_bytes(b"x,y\n1,2\n")
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest)
    assert error.value.code == "tables_unreadable"


def test_an_unreadable_document_is_left_out_and_the_tables_stay(tmp_path: Path) -> None:
    manifest = manifest_in(tmp_path, notes=False, metadata=False)
    manifest["SB"] = write_source(tmp_path, "SB", "broken.json", b"{\x00 not json")
    found = recognized(tmp_path, manifest)
    assert found.loaded.documents == () and set(found.loaded.tables.tables) == {"daily", "hourly"}


def test_a_long_document_is_cut_in_the_notes(tmp_path: Path) -> None:
    manifest = manifest_in(tmp_path, metadata=False)
    manifest["SN"] = write_source(tmp_path, "SN", "notes.txt", ("word " * 3000).encode())
    found = recognized(tmp_path, manifest, tables_docs_max_chars=500)
    assert len(found.notes) < len(NOTES) + 800 and "[cut: shown" in found.notes


def two_long_documents(tmp_path: Path) -> dict:
    manifest = manifest_in(tmp_path, metadata=False)
    manifest["SN"] = write_source(tmp_path, "SN", "notes.txt", ("a" * 5000).encode())
    manifest["SM"] = write_source(tmp_path, "SM", "more.txt", ("b" * 5000).encode())
    return manifest


def test_two_long_documents_both_get_a_place_in_the_notes(tmp_path: Path) -> None:
    found = recognized(tmp_path, two_long_documents(tmp_path), tables_docs_max_chars=3000)
    block = found.notes[len(NOTES) + 1:]
    assert "== notes.txt ==" in block and "== more.txt ==" in block and "[left out" not in block
    assert block.count("[cut: shown") == 2 and len(block) <= 3000


def test_two_long_documents_both_get_a_place_in_call_a(tmp_path: Path) -> None:
    ask = FakeAsk({"requests": []})
    recognized(tmp_path, two_long_documents(tmp_path), tables_request_docs_chars=3000).facts(ask)
    prompt = ask.calls[0][1]
    block = prompt.split("Documents that come with the tables:\n")[1].split("\n\nWrite the requests")[0]
    assert "== notes.txt ==" in block and "== more.txt ==" in block and "[left out" not in block
    assert block.count("[cut: shown") == 2 and len(block) <= 3000


def test_two_files_whose_names_differ_only_in_space_or_underscore_are_both_requestable(tmp_path: Path) -> None:
    manifest = manifest_in(tmp_path, notes=False, metadata=False)
    manifest["SA"] = write_source(tmp_path, "SA", "my data.csv", fixture_texts()["daily"].encode())
    manifest["SB"] = write_source(tmp_path, "SB", "my_data.csv", fixture_texts()["hourly"].encode())
    found = recognized(tmp_path, manifest, tables_max_tables=8)
    assert len(found.loaded.tables.tables) == 4
    other = {"id": "r1", "kind": "aggregate", "table": "my_data_2", "measure": {"fn": "count"}}
    first = {"id": "r2", "kind": "aggregate", "table": "my_data", "measure": {"fn": "count"}}
    ask = FakeAsk({"requests": [first, other]})
    assert analysis_values(found.facts(ask)) == [10, 237]
    assert "- my data (10 rows)" in ask.calls[0][1] and "- my_data_2 (237 rows)" in ask.calls[0][1]


# The places of the facts.

def test_locators_name_the_row_or_the_header_of_the_table_file(tmp_path: Path) -> None:
    manifest = manifest_in(tmp_path)
    found = recognized(tmp_path, manifest)
    assert found.locate(RowRef("daily", 4)) == (manifest["SD"], "row 4")
    assert found.locate(RowRef("hourly")) == (manifest["SH"], "header")
    assert found.locate(RowRef("nope", 1)) is None
    assert found.locate(RowRef("daily", 0)) is None


# Call A.

def test_a_valid_request_comes_first_and_the_audit_after_it(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    ask = FakeAsk({"requests": [SUM_ALPHA]})
    facts = found.facts(ask)

    assert facts[0].topic == "analysis" and facts[0].value == 4044
    assert analysis_values(facts[1:]) == [10] and len(facts) > 5
    assert len(ask.calls) == 1
    system, prompt, schema, max_tokens = ask.calls[0]
    assert system == ask.prompts.fill("tables_request_system") and max_tokens == 600
    assert schema["required"] == ["requests"]
    assert ASK in prompt and "- daily (10 rows)" in prompt and "- hourly (237 rows)" in prompt
    assert "== notes.txt ==" in prompt and "Sample measurements" in prompt


def test_the_documents_in_call_a_are_cut_at_their_own_limit(tmp_path: Path) -> None:
    manifest = manifest_in(tmp_path, metadata=False)
    manifest["SN"] = write_source(tmp_path, "SN", "notes.txt", ("word " * 3000).encode())
    ask = FakeAsk({"requests": []})
    recognized(tmp_path, manifest, tables_request_docs_chars=200, tables_docs_max_chars=5000).facts(ask)
    assert "[cut: shown" in ask.calls[0][1]


def test_without_documents_call_a_says_none(tmp_path: Path) -> None:
    ask = FakeAsk({"requests": []})
    recognized(tmp_path, manifest_in(tmp_path, notes=False, metadata=False)).facts(ask)
    assert "Documents that come with the tables:\n(none)" in ask.calls[0][1]


def test_a_rejected_request_gets_one_retry_and_the_corrected_one_runs(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    ask = FakeAsk({"requests": [dict(SUM_ALPHA, table="nope")]}, {"requests": [SUM_ALPHA]})
    facts = found.facts(ask)

    assert len(ask.calls) == 2 and facts[0].value == 4044 and facts[0].topic == "analysis"
    assert "were rejected" in ask.calls[1][1] and "r1:" in ask.calls[1][1] and "nope" in ask.calls[1][1]
    assert ask.calls[1][1].startswith(ask.calls[0][1]) and ask.calls[1][3] == 600


def test_the_retry_keeps_the_accepted_requests_and_an_expression_may_use_them(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    bad = {"id": "r2", "kind": "expression", "expr": "r1 * missing"}
    again = [dict(SUM_ALPHA, measure={"fn": "sum", "column": "beta"}),  # r1 is accepted: its id is not taken again
             {"id": "r2", "kind": "expression", "expr": "r1 * 2"}]
    ask = FakeAsk({"requests": [SUM_ALPHA, bad]}, {"requests": again})

    assert analysis_values(found.facts(ask)) == [4044, 10, 8088]
    assert "r2:" in ask.calls[1][1] and "r1:" not in ask.calls[1][1].split("rejected, each with its reason:")[1]


def test_a_reply_that_is_not_a_request_is_rejected_and_retried(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    ask = FakeAsk({"answer": 5}, {"requests": [SUM_ALPHA]})
    assert found.facts(ask)[0].value == 4044 and len(ask.calls) == 2


def test_only_one_retry_is_made(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    wrong = dict(SUM_ALPHA, table="nope")
    ask = FakeAsk({"requests": [wrong]}, {"requests": [wrong]}, {"requests": [SUM_ALPHA]})
    assert analysis_values(found.facts(ask)) == [] and len(ask.calls) == 2


def test_the_retry_gives_nothing_and_the_first_facts_stay(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    ask = FakeAsk({"requests": [SUM_ALPHA, dict(SUM_ALPHA, id="r2", table="nope")]})  # the retry gets None
    assert analysis_values(found.facts(ask)) == [4044, 10] and len(ask.calls) == 2


def test_a_retry_that_clashes_in_id_with_an_accepted_request_is_dropped(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    ask = FakeAsk({"requests": [SUM_ALPHA, dict(SUM_ALPHA, id="r2", table="nope")]},
                  {"requests": [dict(SUM_ALPHA, measure={"fn": "sum", "column": "beta"})]})
    assert analysis_values(found.facts(ask)) == [4044, 10]


def test_a_duplicate_id_in_the_reply_does_not_drop_the_first_valid_request_on_retry(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    twice = dict(SUM_ALPHA, measure={"fn": "count"})
    first = [SUM_ALPHA, twice, {"id": "r2", "kind": "expression", "expr": "r1 * 2"}]
    count = {"id": "r3", "kind": "aggregate", "table": "daily", "measure": {"fn": "count"}}
    ask = FakeAsk({"requests": first}, {"requests": [count]})
    assert analysis_values(found.facts(ask)) == [4044, 8088, 10] and len(ask.calls) == 2


def test_no_retry_with_the_setting_off_or_without_a_rejection(tmp_path: Path) -> None:
    off = FakeAsk({"requests": [dict(SUM_ALPHA, table="nope")]}, {"requests": [SUM_ALPHA]})
    facts = recognized(tmp_path, manifest_in(tmp_path), tables_request_retry=False).facts(off)
    assert analysis_values(facts) == [] and len(off.calls) == 1
    fine = FakeAsk({"requests": [SUM_ALPHA]}, {"requests": []})
    recognized(tmp_path, manifest_in(tmp_path)).facts(fine)
    assert len(fine.calls) == 1


def test_a_call_that_gives_nothing_leaves_the_audit_alone(tmp_path: Path) -> None:
    ask = FakeAsk()
    facts = recognized(tmp_path, manifest_in(tmp_path)).facts(ask)
    assert len(ask.calls) == 1 and facts and analysis_values(facts) == []


def test_no_call_is_made_with_the_setting_off(tmp_path: Path) -> None:
    ask = FakeAsk({"requests": [SUM_ALPHA]})
    facts = recognized(tmp_path, manifest_in(tmp_path), tables_requests=False).facts(ask)
    assert ask.calls == [] and facts and analysis_values(facts) == []


def test_the_audit_names_the_places_of_what_the_question_mentions(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path), "What happened on 2025-03-04?")
    sheet = build_sheet(found.facts(FakeAsk()), 100_000)
    assert any(ref.file == "daily" for fact in sheet.facts for ref in fact.refs)


# The run.

def run(tmp_path: Path, fake: FakeServer, manifest, text: str, replies, **answering: object):
    ready(fake, *replies)
    settings = run_settings(fake.url, **answering)
    out_dir = tmp_path / "out"
    inputs = RunInputs(tmp_path, None, manifest, settings, load_prompts(), "c" * 40, "gpu", "p", out_dir / "trace.jsonl")
    out = io.StringIO()
    question = Question("q1", "c1", "tables", text, "Give the number.", tuple(manifest))
    assert run_questions([question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                         out_dir / "predictions.json", out, sleep=lambda seconds: None) == 0, out.getvalue()
    log = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    trace = out_dir / "trace.jsonl"
    return (read_predictions(out_dir / "predictions.json")["q1"], [e for e in log if e["type"] == "answer"][0],
            [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()] if trace.exists() else [])


TWO_PARTS = "What is the total of alpha in the daily table? Are all the slots of the hourly table there?"


def kinds_reply(*kinds: list[str]) -> object:
    return chat(json.dumps({"parts": [{"part": n, "kinds": k} for n, k in enumerate(kinds, 1)]}))


def test_a_two_part_question_over_tables_is_answered_part_by_part_with_evidence_from_the_tables(
        tmp_path: Path, fake: FakeServer) -> None:
    manifest = manifest_in(tmp_path)
    calls = [kinds_reply(["analysis"], ["grid"]),
             chat(json.dumps({"requests": [SUM_ALPHA]}), eval_count=30),
             chat(json.dumps({"answer": "The total of alpha is 4044.", "facts": ["F1"]})),
             chat(json.dumps({"answer": "Some slots are missing.", "facts": ["F2"]}))]
    answer, line, trace = run(tmp_path, fake, manifest, TWO_PARTS, calls, family_tables=True, tables_typed=False)

    assert answer.text == "The total of alpha is 4044. Some slots are missing."
    assert answer.evidence and all(item.startswith(("SD | daily.csv, ", "SH | hourly.csv, ")) for item in answer.evidence)
    counters = line["counters"]
    assert counters["family_route"] == 1 and counters["family_name"] == ["tables"]
    assert counters["family_calls"] == 4 == line["calls"] and len(fake.bodies("/api/chat")) == 4
    assert counters["family_calls"] <= run_settings().answering.family_max_calls <= 15
    assert counters["family_parts"] == 2 and counters["family_parts_omitted"] == 0
    assert counters["family_kinds"] == ["p1_analysis", "p2_grid"] and counters["family_kinds_fallback"] == 0
    bodies = fake.bodies("/api/chat")
    kinds_call, call_a, part1, part2 = (body["messages"][1]["content"] for body in bodies)
    assert 0 <= call_a.index("These requests are for this part of the question only") < call_a.index("Tables:")
    assert "F1 [r1] The sum of alpha over the 10 matching rows of table daily is 4044." in part1 and "An empty cell is not zero" in part1
    assert "F3 " in part2 and "The sum of alpha" not in part2
    assert bodies[1]["messages"][0]["content"] == load_prompts().fill("tables_request_system")
    assert trace[0]["route"] == "tables" and [p["kinds"] for p in trace[0]["parts"]] == [["analysis"], ["grid"]]


def test_a_kinds_reply_with_an_unknown_kind_or_guide_gives_no_facts_and_no_crash(
        tmp_path: Path, fake: FakeServer) -> None:
    manifest = manifest_in(tmp_path)
    calls = [kinds_reply(["guide"], ["nope", "inventory"]),
             chat(json.dumps({"answer": "From the guide.", "facts": []})),
             chat(json.dumps({"answer": "Two tables.", "facts": ["F1"]}))]
    answer, line, _ = run(tmp_path, fake, manifest, TWO_PARTS, calls, family_tables=True, tables_typed=False)
    assert answer.text == "From the guide. Two tables." and line["counters"]["family_calls"] == 3
    assert line["counters"]["family_kinds"] == ["p1_guide", "p2_inventory"]
    assert all("tables_request" not in json.dumps(body) for body in fake.bodies("/api/chat"))


def test_a_kinds_reply_of_unknown_kinds_only_takes_the_kinds_by_words(tmp_path: Path, fake: FakeServer) -> None:
    manifest = manifest_in(tmp_path)
    calls = [kinds_reply(["nope"], ["nope"]),
             chat(json.dumps({"answer": "One.", "facts": []})), chat(json.dumps({"answer": "Two.", "facts": []}))]
    _, line, _ = run(tmp_path, fake, manifest, TWO_PARTS, calls, family_tables=True, tables_typed=False)
    assert line["counters"]["family_kinds_fallback"] == 1 and line["counters"]["family_calls"] <= 7


def test_a_question_over_other_files_goes_the_old_way(tmp_path: Path, fake: FakeServer) -> None:
    manifest = {"SN": write_source(tmp_path, "SN", "notes.txt", NOTES_TEXT.encode())}
    old = chat('{"answer": "Weekly.", "citations": [], "requests": []}')
    _, line, trace = run(tmp_path, fake, manifest, "What is checked?",
                         [chat(json.dumps({"action": "answer", "text": "Weekly."})), old],
                         family_tables=True, tables_typed=False)
    assert line["counters"]["family_fallback"] == ["no_tables"] and line["counters"]["family_calls"] == 0
    assert trace[0]["route"] == "tables_fallback"


def test_with_the_flag_off_the_run_is_the_old_one(tmp_path: Path, fake: FakeServer) -> None:
    manifest = manifest_in(tmp_path)
    old = chat('{"answer": "Four.", "citations": [], "requests": []}')
    _, line, trace = run(tmp_path, fake, manifest, ASK, [chat(json.dumps({"action": "answer", "text": "Four."})), old])
    assert not [name for name in line["counters"] if name.startswith("family_")]
    assert not [item for item in trace if item.get("family")]
    assert all("tables_request" not in json.dumps(body) for body in fake.bodies("/api/chat"))


def test_the_hashes_hold_no_tables_setting_or_prompt_when_the_flag_is_off() -> None:
    prompts = load_prompts()
    base = run_settings()
    other = replace(base, answering=replace(base.answering, tables_max_rows=5, tables_requests=False))
    assert other.run_hash(prompts.hashes) == base.run_hash(prompts.hashes)
    assert not [n for n in base.prompt_hashes(prompts.hashes) if n.startswith("tables_")]
    # Another family on, this one off: still no tables_ setting or prompt, and the flag itself is not in the hash.
    gtfs = replace(base, answering=replace(base.answering, family_gtfs=True))
    gtfs_other = replace(gtfs, answering=replace(gtfs.answering, tables_max_rows=5))
    assert gtfs.run_hash(prompts.hashes) == gtfs_other.run_hash(prompts.hashes)
    assert not [n for n in gtfs.prompt_hashes(prompts.hashes) if n.startswith("tables_")]

    on = replace(base, answering=replace(base.answering, family_tables=True))
    assert {"family_answer", "tables_request_system", "tables_request"} <= set(on.prompt_hashes(prompts.hashes))
    assert not [n for n in on.prompt_hashes(prompts.hashes) if n.startswith("gtfs_")]
    changed = replace(on, answering=replace(on.answering, tables_max_rows=5))
    assert on.run_hash(prompts.hashes) != base.run_hash(prompts.hashes)
    assert changed.run_hash(prompts.hashes) != on.run_hash(prompts.hashes)


def test_the_flag_of_the_family_itself_is_not_in_the_hash_when_it_is_off(monkeypatch) -> None:
    import genai_skopje.answering.config as config
    seen = []
    monkeypatch.setattr(config, "settings_hash", lambda parts: seen.append(parts["answering"]) or "h")
    base = run_settings()
    gtfs = replace(base, answering=replace(base.answering, family_gtfs=True))
    gtfs.run_hash(load_prompts().hashes)
    assert "family_gtfs" in seen[0] and "family_tables" not in seen[0]


def test_the_prompts_of_call_a_have_their_fields() -> None:
    prompts = load_prompts()
    assert prompts.fields("tables_request_system") == set()
    assert prompts.fields("tables_request") == {"question", "tables", "documents"}


# The small sheets by kind (F02, experiment).

def test_the_provider_has_the_menu_of_skeleton_v2(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    assert isinstance(found, Menu)
    menu = found.kinds()
    assert [kind.id for kind in menu] == [kind.id for kind in KIND_MENU] and all(isinstance(k, Kind) for k in menu)
    assert all(re.fullmatch("[a-z][a-z0-9_]{0,31}", kind.id) and kind.description for kind in menu)
    assert menu[0] == Kind("inventory", KIND_MENU[0].description)


def test_facts_for_an_audit_kind_makes_no_call_and_keeps_the_limit(tmp_path: Path) -> None:
    ask = FakeAsk({"requests": [SUM_ALPHA]})
    found = recognized(tmp_path, manifest_in(tmp_path))
    facts = found.facts_for("grid", "are all the slots there?", ask, 5)
    assert ask.calls == [] and len(facts) == 5 and {f.topic for f in facts} == {"grid"}
    assert facts[0].sentence.startswith("2 dates of table hourly have fewer rows than the usual 24")
    assert found.facts_for("grid", "x", ask, 0) == [] and len(found.facts_for("grid", "x", ask, 1)) == 1


def test_facts_for_an_unknown_kind_is_empty(tmp_path: Path) -> None:
    ask = FakeAsk({"requests": [SUM_ALPHA]})
    found = recognized(tmp_path, manifest_in(tmp_path))
    assert found.facts_for("nope", "part", ask, 5) == [] and found.facts_for("guide", "part", ask, 5) == []
    assert ask.calls == []


def test_analysis_then_expression_for_one_part_makes_call_a_once(tmp_path: Path) -> None:
    expression = {"id": "r2", "kind": "expression", "expr": "r1 / 4", "decimals": 1}
    ask = FakeAsk({"requests": [SUM_ALPHA, expression]})
    found = recognized(tmp_path, manifest_in(tmp_path))
    part = "the total of alpha and a quarter of it"
    analysis = found.facts_for("analysis", part, ask, 12)
    derived = found.facts_for("expression", part, ask, 12)
    assert len(ask.calls) == 1 and part in ask.calls[0][1]
    assert [f.sentence for f in analysis] == [
        "[r1] The sum of alpha over the 10 matching rows of table daily is 4044.",
        "[r1] 10 rows of table daily match: no filter."]
    assert [f.sentence for f in derived] == ["[r2] The expression r1 / 4, with r1 = 4044, is 1011."]
    assert [f.value for f in derived] == [1011]


def test_a_part_with_a_rejected_request_retries_once_and_a_second_kind_does_not_repeat_it(tmp_path: Path) -> None:
    bad = {"id": "r1", "kind": "aggregate", "table": "nope", "measure": {"fn": "count"}}
    expression = {"id": "r3", "kind": "expression", "expr": "r2 * 2"}
    ask = FakeAsk({"requests": [SUM_ALPHA | {"id": "r2"}, bad]}, {"requests": [SUM_ALPHA, expression]})
    found = recognized(tmp_path, manifest_in(tmp_path))
    analysis = found.facts_for("analysis", "p", ask, 12)
    derived = found.facts_for("expression", "p", ask, 12)
    assert len(ask.calls) == 2 and "rejected" in ask.calls[1][1]
    assert [f.value for f in analysis] == [4044, 10, 4044, 10] and [f.value for f in derived] == [8088]


def test_only_the_first_part_that_makes_call_a_may_retry_it(tmp_path: Path) -> None:
    bad = {"id": "r1", "kind": "aggregate", "table": "nope", "measure": {"fn": "count"}}
    ask = FakeAsk({"requests": [bad]}, {"requests": [SUM_ALPHA]}, {"requests": [bad]}, {"requests": [SUM_ALPHA]})
    found = recognized(tmp_path, manifest_in(tmp_path))
    first = found.facts_for("analysis", "first part", ask, 5)
    second = found.facts_for("analysis", "second part", ask, 5)
    assert len(ask.calls) == 3 and "rejected" in ask.calls[1][1] and "rejected" not in ask.calls[2][1]
    assert len(first) == 2 and second == []


def test_the_worst_case_of_four_parts_stays_within_the_calls_of_the_family(tmp_path: Path, fake: FakeServer) -> None:
    bad = chat(json.dumps({"requests": [dict(SUM_ALPHA, table="nope")]}))
    answers = [chat(json.dumps({"answer": f"A{n}.", "facts": []})) for n in range(4)]
    text = " ".join(f"Question number {n} of alpha?" for n in range(4))
    calls = [kinds_reply(*(["analysis"],) * 4), bad, bad, *answers]
    _, line, _ = run(tmp_path, fake, manifest_in(tmp_path), text, calls, family_tables=True, tables_typed=False)
    assert line["counters"]["family_calls"] == 7 == run_settings().answering.family_max_calls
    assert line["calls"] <= 15


def test_another_part_makes_a_new_call_and_the_limit_cuts_the_facts(tmp_path: Path) -> None:
    ask = FakeAsk({"requests": [SUM_ALPHA]}, {"requests": [SUM_ALPHA | {"id": "r1"}, SUM_ALPHA | {"id": "r2"}]})
    found = recognized(tmp_path, manifest_in(tmp_path))
    assert len(found.facts_for("analysis", "first part", ask, 5)) == 2
    assert len(found.facts_for("analysis", "second   part", ask, 1)) == 1
    assert len(ask.calls) == 2 and "second part" in ask.calls[1][1]
    # the same part with other white space is the same part
    found.facts_for("analysis", "second part", ask, 5)
    assert len(ask.calls) == 2


def test_analysis_without_a_reply_or_with_the_requests_off_is_empty(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path))
    assert found.facts_for("analysis", "p", FakeAsk(), 5) == []
    off = recognized(tmp_path, manifest_in(tmp_path), tables_requests=False)
    ask = FakeAsk({"requests": [SUM_ALPHA]})
    assert off.facts_for("analysis", "p", ask, 5) == [] and off.facts_for("grid", "p", ask, 5) and ask.calls == []


def test_the_facts_of_what_the_part_names_come_before_those_of_the_whole_question(tmp_path: Path) -> None:
    ask = FakeAsk()
    found = recognized(tmp_path, manifest_in(tmp_path), text="Compare 2025-03-04 with the other days.")
    facts = found.facts_for("mentioned", "what about 2025-03-08?", ask, 20)
    names = [f.name for f in facts]
    assert "2025-03-08" in names[0] and "2025-03-04" not in names[0]
    # rows and sums (topic "mention") of the part's date, then those of the other date; the grid labels come after
    named = [f.name for f in facts if f.topic == "mention"]
    assert max(i for i, n in enumerate(named) if "2025-03-08" in n) < min(
        i for i, n in enumerate(named) if "2025-03-04" in n)
    # a part that names nothing keeps the question's own mentions
    assert any("2025-03-04" in f.name for f in found.facts_for("mentioned", "and the rest?", ask, 20))


def test_every_fact_has_a_short_sentence(tmp_path: Path) -> None:
    ask = FakeAsk({"requests": [SUM_ALPHA]})
    found = recognized(tmp_path, manifest_in(tmp_path), text="What about 2025-03-04 and idx 5?")
    one_sheet = found.facts(ask)
    per_kind = [fact for kind in found.kinds() for fact in found.facts_for(kind.id, "2025-03-04", FakeAsk(
        {"requests": [SUM_ALPHA]}), 50)]
    assert one_sheet and per_kind and len(ask.calls) == 1
    for fact in (*one_sheet, *per_kind):
        assert fact.sentence and len(fact.sentence) <= 240


# The typed parts (1.12.2026): the program reads, types and computes; no call but the answer.

CHANGE_PART = "What is the percentage change in total alpha between 2024 and 2025?"
GRID_PART = "On 4 March 2025, which slots are missing from the hourly table?"
UNTYPED_PART = "Who composed the national anthem?"


def stub_types(monkeypatch, per_part: int = 2, sentence: str = "Fact {n} of {type}.") -> list:
    """Stub functions for the two types the questions above take; they keep the queries they got."""
    seen: list = []

    def make(type_id: str):
        def function(ctx, q):
            seen.append((type_id, q))
            return [Fact("analysis", f"{type_id} {n}", n, "", (RowRef("daily", n + 1),), "",
                         sentence.format(n=n, type=type_id) if sentence else "") for n in range(1, per_part + 1)]
        return function

    for type_id in ("totals", "date_grid"):
        monkeypatch.setitem(typed.TYPE_FUNCTIONS, type_id, make(type_id))
    return seen


def test_a_typed_recognition_is_not_a_menu_and_makes_no_call(tmp_path: Path, monkeypatch) -> None:
    seen = stub_types(monkeypatch)
    found = recognized(tmp_path, manifest_in(tmp_path), f"{CHANGE_PART} {GRID_PART}", tables_typed=True)
    ask = FakeAsk()
    facts = found.facts(ask)
    assert not isinstance(found, Menu) and not hasattr(found, "kinds") and not hasattr(found, "facts_for")
    assert ask.calls == []
    assert [type_id for type_id, _ in seen] == ["totals", "date_grid"]
    assert [fact.sentence for fact in facts] == ["Part 1: Fact 1 of totals.",
                                                 "Part 1: Fact 2 of totals.",
                                                 "Part 2: Fact 1 of date_grid.", "Part 2: Fact 2 of date_grid."]
    query = seen[1][1]
    assert query.dates and query.dates[0].isoformat() == "2025-03-04" and query.text == GRID_PART


def test_one_typed_part_has_no_prefix_and_a_fact_without_a_sentence_gets_one(tmp_path: Path, monkeypatch) -> None:
    stub_types(monkeypatch, sentence="")
    found = recognized(tmp_path, manifest_in(tmp_path), GRID_PART, tables_typed=True)
    sentences = [fact.sentence for fact in found.facts(FakeAsk())]
    assert len(sentences) == 2 and all(sentences) and not any(text.startswith("Part") for text in sentences)


def test_the_facts_of_a_part_are_cut_at_tables_part_facts(tmp_path: Path, monkeypatch) -> None:
    stub_types(monkeypatch, per_part=5)
    found = recognized(tmp_path, manifest_in(tmp_path), GRID_PART, tables_typed=True, tables_part_facts=3)
    assert len(found.facts(FakeAsk())) == 3


def test_a_question_with_an_untyped_part_is_not_recognised(tmp_path: Path, monkeypatch) -> None:
    stub_types(monkeypatch)
    with pytest.raises(NotRecognized) as error:
        # the untyped part comes first: with no part before it there is no type to inherit
        recognized(tmp_path, manifest_in(tmp_path), f"{UNTYPED_PART} {GRID_PART}", tables_typed=True)
    assert error.value.code == "untyped_part"
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, manifest_in(tmp_path), "", tables_typed=True)
    assert error.value.code == "untyped_part"


def test_with_the_typed_setting_off_the_provider_is_the_menu_as_before(tmp_path: Path) -> None:
    found = recognized(tmp_path, manifest_in(tmp_path), UNTYPED_PART, tables_typed=False)
    assert isinstance(found, Menu)


def test_the_typed_notes_and_places_are_those_of_the_family(tmp_path: Path, monkeypatch) -> None:
    stub_types(monkeypatch)
    found = recognized(tmp_path, manifest_in(tmp_path), GRID_PART, tables_typed=True)
    assert found.notes.startswith(NOTES) and "== notes.txt ==" in found.notes
    assert found.locate(RowRef("daily", 3))[0].source_id == "SD" and found.locate(RowRef("nowhere", 3)) is None


def test_the_typed_settings_are_not_in_the_hash_when_the_flag_is_off() -> None:
    prompts = load_prompts()
    base = run_settings()
    other = replace(base, answering=replace(base.answering, tables_typed=not base.answering.tables_typed,
                                            tables_part_facts=3))
    assert other.run_hash(prompts.hashes) == base.run_hash(prompts.hashes)
    on = replace(base, answering=replace(base.answering, family_tables=True))
    on_other = replace(on, answering=replace(on.answering, tables_typed=not on.answering.tables_typed))
    assert on.run_hash(prompts.hashes) != on_other.run_hash(prompts.hashes)


def test_a_typed_question_is_answered_with_one_call_and_evidence_from_the_tables(
        tmp_path: Path, fake: FakeServer, monkeypatch) -> None:
    stub_types(monkeypatch)
    calls = [chat(json.dumps({"answer": "Alpha changed; slots missing.", "facts": ["F1", "F3"]}))]
    answer, line, _ = run(tmp_path, fake, manifest_in(tmp_path), f"{CHANGE_PART} {GRID_PART}", calls,
                          family_tables=True, tables_typed=True, tables_min_documented_share=0.0)
    assert answer.text == "Alpha changed; slots missing." and answer.evidence
    assert line["counters"]["family_calls"] == 1 and len(fake.bodies("/api/chat")) == 1


# The guide sources reach the documents of the typed context, never its tables (2.12.2026).

CALIBRATION_GUIDE = "Guide to the files\nvolt is the stored value multiplied by 0.5 in the original reading.\n"
CALIBRATION_NOTES = "Notes\nvolt: stored value divided by 4\n"
SENSOR_ROWS = "stamp,volt\n2025-05-01,8\n2025-05-02,12\n"


def guide_manifest(data_dir: Path) -> dict:
    items = {"S1": ("sensor.csv", SENSOR_ROWS), "S2": ("notes.txt", CALIBRATION_NOTES),
             "S3": ("README.md", CALIBRATION_GUIDE)}
    return {sid: write_source(data_dir, sid, name, text.encode()) for sid, (name, text) in items.items()}


def test_a_guide_source_reaches_the_typed_documents_and_not_the_tables(tmp_path: Path, monkeypatch) -> None:
    stub_types(monkeypatch)
    from genai_skopje.tables.typed_docs import doc_conversion
    from genai_skopje.tables.typedbase import PartQuery
    guide = Guide("S3", "README.md", True, ())
    found = recognized(tmp_path, guide_manifest(tmp_path), GRID_PART, guides=[guide],
                       tables_typed=True)
    names = [name for name, _ in found.ctx.documents]
    assert names == ["notes.txt", "README.md"] and set(found.loaded.tables.tables) == {"sensor"}
    assert "Guide to the files" in found.ctx.documents[1][1]
    facts = doc_conversion(found.ctx, PartQuery("q", measures=("volt",), row_position="first"))
    sentences = " ".join(fact.sentence for fact in facts)
    assert "By notes.txt" in sentences and "By README.md" in sentences
    assert "a difference of" in sentences and "The documents disagree on volt" in sentences


def test_a_guide_found_by_its_name_without_being_given_is_a_document_too(tmp_path: Path, monkeypatch) -> None:
    stub_types(monkeypatch)
    found = recognized(tmp_path, guide_manifest(tmp_path), GRID_PART, tables_typed=True)
    assert [name for name, _ in found.ctx.documents] == ["notes.txt", "README.md"]


def test_a_guide_that_is_not_a_text_document_is_left_out_and_the_notes_hold_the_guide(tmp_path: Path, monkeypatch) -> None:
    stub_types(monkeypatch)
    manifest = guide_manifest(tmp_path) | {"S4": write_source(tmp_path, "S4", "extra.csv", SENSOR_ROWS.encode())}
    guide = Guide("S4", "extra.csv", True, ())
    found = recognized(tmp_path, manifest, GRID_PART, guides=[guide], tables_typed=True)
    assert [name for name, _ in found.ctx.documents] == ["notes.txt", "README.md"]
    assert "== README.md ==" in found.notes and len(found.notes) < len(NOTES) + 3000


def test_the_untyped_provider_keeps_the_guides_out_of_its_documents(tmp_path: Path) -> None:
    guide = Guide("S3", "README.md", True, ())
    found = recognized(tmp_path, guide_manifest(tmp_path), "What is the total of volt?", guides=[guide],
                       tables_typed=False)
    assert [name for name, _ in found.loaded.documents] == ["notes.txt"]


def test_a_guide_beyond_the_document_limit_or_unreadable_is_left_out(tmp_path: Path, monkeypatch) -> None:
    stub_types(monkeypatch)
    found = recognized(tmp_path, guide_manifest(tmp_path), GRID_PART, tables_typed=True, tables_max_tables=1)
    assert [name for name, _ in found.ctx.documents] == ["notes.txt"]
    manifest = guide_manifest(tmp_path)
    (tmp_path / manifest["S3"].file).unlink()
    other = recognized(tmp_path, manifest, GRID_PART, guides=[Guide("S3", "README.md", True, ())], tables_typed=True,
                       tables_max_file_bytes=999)
    assert [name for name, _ in other.ctx.documents] == ["notes.txt"]


# Round 2 (2.12.2026): a part gets what the rest of the question names and the dates of the part before it.

def test_a_part_gets_the_columns_of_the_whole_question_and_the_dates_of_the_previous_part(tmp_path, monkeypatch):
    seen = stub_types(monkeypatch)
    recognized(tmp_path, manifest_in(tmp_path), f"{GRID_PART} {CHANGE_PART}", tables_typed=True).facts(FakeAsk())
    first, second = seen[0][1], seen[1][1]
    assert first.previous_dates == () and second.previous_dates == first.dates and first.dates
    assert set(first.question_columns) == set(second.question_columns) >= set(first.columns + second.columns)
    assert second.question_columns and first.question_codes == second.question_codes


def test_classify_gets_the_previous_part_when_it_accepts_one(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    calls = []
    real = provider_module.classify

    def spy(query, ctx, previous=None):
        calls.append(previous)
        return real(query, ctx)

    monkeypatch.setattr(provider_module, "classify", spy)
    monkeypatch.setattr(provider_module, "_CLASSIFY_TAKES_PREVIOUS", True)
    recognized(tmp_path, manifest_in(tmp_path), f"{CHANGE_PART} {GRID_PART}", tables_typed=True)
    assert calls[0] is None and calls[1][1] == "totals" and calls[1][0].text == CHANGE_PART


def test_classify_without_a_previous_parameter_is_called_as_before(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    real = provider_module.classify
    monkeypatch.setattr(provider_module, "classify", lambda query, ctx: real(query, ctx))
    monkeypatch.setattr(provider_module, "_CLASSIFY_TAKES_PREVIOUS", False)
    found = recognized(tmp_path, manifest_in(tmp_path), f"{CHANGE_PART} {GRID_PART}", tables_typed=True)
    assert [part.type_id for part in found.parts] == ["totals", "date_grid"]


def test_the_provider_knows_whether_classify_takes_the_previous_part():
    import inspect
    assert provider_module._CLASSIFY_TAKES_PREVIOUS == ("previous" in inspect.signature(
        provider_module.classify).parameters)


# The program answer (3.12.2026): the sentences of the first facts of each part, no model call.

def two_parts(tmp_path, monkeypatch, **answering):
    stub_types(monkeypatch)
    return recognized(tmp_path, manifest_in(tmp_path), f"{CHANGE_PART} {GRID_PART}", tables_typed=True,
                      tables_program_answer=True, **answering)


def sheet_of(found):
    return build_sheet(found.facts(FakeAsk()), 100_000)


def test_the_program_answer_is_the_first_sentence_of_each_part_with_the_indexes_of_its_facts(tmp_path, monkeypatch):
    found = two_parts(tmp_path, monkeypatch)
    text, indexes = found.program_answer(sheet_of(found))
    assert text == "Fact 1 of totals. Fact 1 of date_grid." and list(indexes) == [0, 2]


def test_a_part_that_asks_for_several_values_gives_its_first_facts_up_to_the_setting(tmp_path, monkeypatch):
    found = two_parts(tmp_path, monkeypatch, tables_answer_facts=2)
    found.parts = (replace(found.parts[0], text="What is the change and which slots are missing and how many rows?"),
                   found.parts[1])
    text, indexes = found.program_answer(sheet_of(found))
    assert text == "Fact 1 of totals. Fact 2 of totals. Fact 1 of date_grid."
    assert list(indexes) == [0, 1, 2]


def test_the_program_answer_drops_exact_duplicates_and_uses_only_the_facts_that_fit(tmp_path, monkeypatch):
    stub_types(monkeypatch, sentence="Same.")
    found = recognized(tmp_path, manifest_in(tmp_path), f"{CHANGE_PART} {GRID_PART}", tables_typed=True,
                       tables_program_answer=True)
    assert found.program_answer(sheet_of(found)) == ("Same.", [0, 2])
    cut = build_sheet(found.facts(FakeAsk())[:1], 100_000)
    assert found.program_answer(cut) == ("Same.", [0])
    assert found.program_answer(build_sheet([], 100_000)) is None


def test_the_program_answer_is_none_when_off_or_a_part_is_docs_only(tmp_path, monkeypatch):
    found = two_parts(tmp_path, monkeypatch)
    sheet = sheet_of(found)
    found.parts = (found.parts[0], replace(found.parts[1], type_id="docs_only"))
    assert found.program_answer(sheet) is None
    found.settings = replace(found.settings, answering=replace(found.settings.answering,
                                                               tables_program_answer_docs=True))
    assert found.program_answer(sheet) == ("Fact 1 of totals. Fact 1 of date_grid.", [0, 2])
    off = recognized(tmp_path, manifest_in(tmp_path), GRID_PART, tables_typed=True)
    assert off.program_answer(sheet_of(off)) is None


def test_the_program_settings_are_not_in_the_hash_when_the_flag_is_off() -> None:
    prompts = load_prompts()
    base = run_settings()
    other = replace(base, answering=replace(base.answering, tables_program_answer=True, tables_answer_facts=1))
    assert other.run_hash(prompts.hashes) == base.run_hash(prompts.hashes)
    on = replace(base, answering=replace(base.answering, family_tables=True))
    assert on.run_hash(prompts.hashes) != replace(on, answering=replace(
        on.answering, tables_program_answer=True)).run_hash(prompts.hashes)


def test_a_date_found_by_a_part_is_carried_to_the_next_part(tmp_path, monkeypatch):
    seen: list = []

    def first(ctx, q):
        return [Fact("extreme", "date", "2025-03-06, 2025-03-07", "date", (RowRef("daily", 1),), "", "It is on 2025-03-06.")]

    def second(ctx, q):
        seen.append(q)
        return [Fact("analysis", "x", 1, "", (RowRef("daily", 1),), "", "Done.")]

    monkeypatch.setitem(typed.TYPE_FUNCTIONS, "totals", first)
    monkeypatch.setitem(typed.TYPE_FUNCTIONS, "date_grid", second)
    recognized(tmp_path, manifest_in(tmp_path), f"{CHANGE_PART} {GRID_PART}", tables_typed=True).facts(FakeAsk())
    assert [d.isoformat() for d in seen[0].previous_dates] == ["2025-03-06", "2025-03-07"]


# Narrow recognition (experiment): documented tables, and a fact with rows behind every typed part.

def share_manifest(data_dir: Path, documented: bool = True) -> dict:
    items = {"S1": ("sensor.csv", SENSOR_ROWS)}
    if documented:
        items["S2"] = ("notes.txt", CALIBRATION_NOTES)
    return {sid: write_source(data_dir, sid, name, text.encode()) for sid, (name, text) in items.items()}


def code_of(tmp_path: Path, manifest: dict, text: str = GRID_PART, **answering: object) -> str | None:
    try:
        recognized(tmp_path, manifest, text, tables_typed=True, **answering)
    except NotRecognized as error:
        return error.code
    return None


def test_documented_tables_are_recognised_and_the_same_tables_without_a_document_are_not(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    assert code_of(tmp_path, share_manifest(tmp_path), tables_min_documented_share=0.5) is None
    assert code_of(tmp_path, share_manifest(tmp_path, documented=False),
                   tables_min_documented_share=0.5) == "undocumented_tables"


def test_the_documented_share_is_accepted_on_the_limit_and_refused_below_it(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    manifest = share_manifest(tmp_path)  # one of the two columns is described: exactly 0.5
    assert code_of(tmp_path, manifest, tables_min_documented_share=0.5) is None
    assert code_of(tmp_path, manifest, tables_min_documented_share=0.51) == "undocumented_tables"


def test_a_documented_share_of_zero_switches_the_rule_off(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    assert code_of(tmp_path, share_manifest(tmp_path, documented=False), tables_min_documented_share=0.0) is None


def test_the_stock_setting_asks_for_documents_and_for_facts() -> None:
    cfg = run_settings().answering
    assert cfg.tables_min_documented_share == 0.5 and cfg.tables_require_part_facts is True


def test_a_part_without_a_fact_with_rows_is_not_recognised_unless_the_setting_is_off(tmp_path, monkeypatch):
    stub_types(monkeypatch, per_part=0)
    manifest = manifest_in(tmp_path)
    assert code_of(tmp_path, manifest, tables_require_part_facts=True) == "part_without_facts"
    assert code_of(tmp_path, manifest, tables_require_part_facts=False) is None


def test_a_fact_without_rows_does_not_count_as_a_fact_of_the_part(tmp_path, monkeypatch):
    monkeypatch.setitem(typed.TYPE_FUNCTIONS, "date_grid", lambda ctx, q: [Fact("analysis", "x", 1, "", (), "", "No.")])
    assert code_of(tmp_path, manifest_in(tmp_path), tables_require_part_facts=True) == "part_without_facts"


def test_a_docs_only_part_needs_no_fact_but_a_table_part_does(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    monkeypatch.setitem(typed.TYPE_FUNCTIONS, "docs_only", lambda ctx, q: [])
    monkeypatch.setattr(provider_module, "classify", lambda query, ctx, previous=None: (
        "docs_only" if query.text == UNTYPED_PART else "date_grid"))
    manifest = manifest_in(tmp_path)
    text = f"{UNTYPED_PART} {GRID_PART}"
    assert code_of(tmp_path, manifest, text, tables_require_part_facts=True) is None
    monkeypatch.setitem(typed.TYPE_FUNCTIONS, "date_grid", lambda ctx, q: [])
    assert code_of(tmp_path, manifest, text, tables_require_part_facts=True) == "part_without_facts"


def test_the_facts_are_computed_once_and_each_call_gives_the_same_new_list(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    calls = []
    real = provider_module.typed_facts
    monkeypatch.setattr(provider_module, "typed_facts", lambda *args: calls.append(args) or real(*args))
    found = recognized(tmp_path, manifest_in(tmp_path), f"{CHANGE_PART} {GRID_PART}", tables_typed=True)
    first, second = found.facts(FakeAsk()), found.facts(FakeAsk())
    assert len(calls) == 2 and first == second and first is not second and len(first) == 4
    first.clear()
    assert len(found.facts(FakeAsk())) == 4


# Narrow recognition (experiment): tables the whole model sees on the standard path are not this family's.

def sized_manifest(data_dir: Path, *sizes: int) -> dict:
    items = {f"T{n}": (f"t{n}.csv", "stamp,volt\n" + "".join(f"2025-05-01,{i}\n" for i in range(rows)))
             for n, rows in enumerate(sizes)}
    items["N"] = ("notes.txt", CALIBRATION_NOTES)
    return {sid: write_source(data_dir, sid, name, text.encode()) for sid, (name, text) in items.items()}


def test_the_largest_table_exactly_on_the_row_limit_is_accepted_and_one_row_less_is_not(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    assert code_of(tmp_path, sized_manifest(tmp_path, 30), tables_min_rows=30) is None
    assert code_of(tmp_path, sized_manifest(tmp_path, 29), tables_min_rows=30) == "small_tables"


def test_a_row_limit_of_zero_switches_the_rule_off(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    assert code_of(tmp_path, sized_manifest(tmp_path, 2), tables_min_rows=0) is None


def test_one_small_and_one_large_table_are_accepted(tmp_path, monkeypatch):
    stub_types(monkeypatch)
    assert code_of(tmp_path, sized_manifest(tmp_path, 3, 40), tables_min_rows=30) is None


def test_the_stock_setting_asks_for_thirty_rows() -> None:
    assert run_settings().answering.tables_min_rows == 30
