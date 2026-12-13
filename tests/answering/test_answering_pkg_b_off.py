"""Package B with every switch off (25.11.2026): on scenarios that would set off each of its parts, the prompts (the
schema in them), the answer, the counters and the hashes of the SQL route are those of 4904b72, the base of the
package. The digests below were computed at 4904b72 with the same scenarios and the same fake server (the settings
hash of the run line is left out: the settings have new fields). Invented sources and questions."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.dataset import Question, Source
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture

PERMITS = b"permit,district,issued,area\nP1,Centar,13/2/2008,120\nP2,Aerodrom,1/3/2008,80\nP3,Centar,25/12/2009,40\n"
# answer_check_question_types stays at its default, true: that is the base's "how many" check (owner, 25.11.2026).
OFF = {"sql_date_iso_columns": False, "question_values": False, "expected_answer_type": False,
       "sql_auto_repair": False, "share_hundred_hint": False, "answer_check_number_from_sql": False,
       "answer_check_gave_up_with_rows": False, "expected_answer_parts": False, "answer_check_share_extreme": False,
       # Package E3 (29.11.2026): its switch is on by default and its counter is in the run line.
       "sql_share_denominator_fix": False}
# Each scenario: the question, its Context, and the replies of the model, each a SQL query or an answer.
SCENARIOS = {
    "dates_typo_share_give_up": (
        "What percentage of the permits issued after 1/3/2008 is in \"Centar\"?", "Dates are day-first.",
        ("sql:SELECT COUNT(*) AS n FROM permits WHERE distrct = 'Centar'",
         "sql:SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits WHERE district = 'Centar'",
         "answer:The data is not available.")),
    "number_computed_in_text": (
        "What is the total area of the permits in Centar, as 2.862 m² or more?", "Round to 2 decimals.",
        ("sql:SELECT _row, area FROM permits WHERE district = 'Centar'", "answer:The total area is 160 m².")),
    "fraction_for_a_count": (
        "What is the number of permits in Centar?", "",
        ("sql:```sql\nSELECT COUNT(*) AS n FROM \"permits.csv\" WHERE district = 'Centar'\n```",
         "sql:SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar'", "answer:There are 2.5 permits.")),
    # Package B2 (27.11.2026): a question of two parts whose share comes out as 100 %.
    "count_and_share_of_a_whole": (
        "How many permits are in Centar and what percentage of all permits is that?", "",
        ("sql:SELECT COUNT(*) AS n, COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits WHERE district = 'Centar'",
         "answer:2 permits, 100 % of all permits.",
         "sql:SELECT COUNT(*) AS n, COUNT(*) * 100.0 / (SELECT COUNT(*) FROM permits) AS pct FROM permits "
         "WHERE district = 'Centar'", "answer:2 permits, 66.67 % of all permits.")),
}
# Computed at 4904b72 (25.11.2026) with the scenarios above, by digest() with the base's default settings; the scenario
# of package B2 on 27.11.2026 in an export of 4904b72 outside the repository, which gave the three others unchanged.
BASE = {
    "dates_typo_share_give_up": "d117c860bed5aa9f866bd019f837188d7e71605a83c9382cda7906fd861a09a2",
    "number_computed_in_text": "09179e1c26d5b07982417bc9a6d3e7c5c88d9f241afe8e90b6fdf155eed9e84e",
    "fraction_for_a_count": "b2e10c56903811460f991c523084b9a4b036ac6eeadde84ccfcee00a21b3c595",
    "count_and_share_of_a_whole": "178bb0d13aeaca8e7a976523d61288f91a62b2125aa461372014857264393100",
}


def _reply(step: str) -> object:
    kind, _, text = step.partition(":")
    payload = {"action": "sql", "query": text} if kind == "sql" else {"action": "answer", "text": text}
    return chat(json.dumps(payload, ensure_ascii=False))


def digest(tmp_path: Path, fake: FakeServer, name: str, **answering: object) -> str:
    """The SHA256 of the prompts, the answer, and the calls, tokens, counters and hashes of one scenario."""
    return hashlib.sha256(seen(tmp_path, fake, name, **answering).encode("utf-8")).hexdigest()


def seen(tmp_path: Path, fake: FakeServer, name: str, **answering: object) -> str:
    """The prompts, the answer, and the calls, tokens, counters and hashes of one scenario, as JSON."""
    text, context, steps = SCENARIOS[name]
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    full = data_dir / "sources" / "permits.csv"
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(PERMITS)
    source = Source("S_PM", "sources/permits.csv", "test", "permits.csv", "pub", "CC0", len(PERMITS),
                    hashlib.sha256(PERMITS).hexdigest())
    ready(fake, *(_reply(step) for step in steps))
    # Only the chats of this scenario, on a server that may have served others.
    before = len(fake.bodies("/api/chat"))
    # Packages E1 and E3 (29.11.2026) came later: off here, so the digests of the base still hold; their own tests
    # check them.
    settings = run_settings(fake.url, agent=True, sql_agent=True, sql_think=False,
                            **({"sql_empty_diagnose": False, "sql_share_denominator_fix": False} | answering))
    inputs = RunInputs(data_dir, tmp_path / "cache", {"S_PM": source}, settings, load_prompts(), "a" * 40, "gpu", "p")
    run_questions([Question("q1", "c1", "permits", text, context, ("S_PM",))], inputs, ModelServer(settings.model),
                  out_dir / "run.jsonl", out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None)
    lines = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    answer = next(entry for entry in lines if entry["type"] == "answer")
    preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
    found = {"prompts": [body["messages"][1]["content"] for body in fake.bodies("/api/chat")[before:]],
             "answer": preds["q1"]["answer"], "evidence": preds["q1"].get("evidence"),
             "line": {key: answer.get(key) for key in ("status", "calls", "tokens", "counters", "hashes")}}
    return json.dumps(found, sort_keys=True, ensure_ascii=False)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_guard_with_every_switch_off_the_route_is_that_of_the_base(tmp_path: Path, fake: FakeServer,
                                                                   name: str) -> None:
    # Guard test: with all switches of package B off, nothing differs from 4904b72.
    assert digest(tmp_path, fake, name, **OFF) == BASE[name]


# What each switch alone puts into the prompts, the answer line or the counters of some scenario (review 1, 25.11.2026):
# a counter that is only written, such as sql_auto_repairs = 0, proves nothing.
MARKERS = {"sql_date_iso_columns": "issued_iso", "question_values": "Values in the question",
           "expected_answer_type": "Expected answer", "sql_auto_repair": "NOTE (auto_repair)",
           "share_hundred_hint": "NOTE (share_hundred)", "answer_check_number_from_sql": "\"number_not_from_sql\"",
           "answer_check_gave_up_with_rows": "\"gave_up_with_rows\"",
           "expected_answer_parts": "Expected answer: integer count; percentage",
           "answer_check_share_extreme": "\"share_whole_or_none\"", "sql_share_denominator_fix": "NOTE (share_fix)"}
# A switch that acts only with another one on (package B2): it is run with that one, and compared with a run of that
# one alone instead of the base.
NEEDS = {"expected_answer_parts": {"expected_answer_type": True}}


@pytest.mark.parametrize("switch", sorted(OFF))
def test_each_switch_alone_does_its_part_in_a_scenario(tmp_path: Path, fake: FakeServer, switch: str) -> None:
    # The scenarios set off every part of package B, so the guard above checks the switches, not scenarios they never
    # touch.
    needs = NEEDS.get(switch, {})
    runs = {name: seen(tmp_path / name, fake, name, **(OFF | needs | {switch: True})) for name in sorted(SCENARIOS)}
    assert any(MARKERS[switch] in found for found in runs.values())
    if needs:
        alone = {name: seen(tmp_path / f"{name}_needs", fake, name, **(OFF | needs)) for name in sorted(SCENARIOS)}
        assert not any(MARKERS[switch] in found for found in alone.values())
        assert any(found != alone[name] for name, found in runs.items())
    else:
        assert any(hashlib.sha256(found.encode("utf-8")).hexdigest() != BASE[name] for name, found in runs.items())
