"""The audit notes in the SQL agent's prompt (family F02 as a help, 1.12.2026): next to the Data shape notes, only with
`sql_audit_notes`; an error in them never fails the run; with the setting off nothing changes. Invented tables."""

import json

from sql.test_sql_plan_d4 import _run_d4_e2e

import genai_skopje.sql.agent as sql_agent
from genai_skopje.dataset import Question
from tables.fixtures import fixture_texts

QUESTION = "What is the total alpha on 2025-03-04?"
SQL = "SELECT _row, alpha FROM daily WHERE stamp_day = '2025-03-04'"
ANSWER = "The alpha on 2025-03-04 is 357."
MISSING = "On 2025-03-04, table hourly has no rows for slot labels 3-4."
IDENTITY_HOURLY = "In table hourly, gamma = alpha + beta except in 1 row."


def run(tmp_path, sub: str, **overrides):
    files = [(f"{stem}.csv", text.encode("utf-8"), f"SRC_{stem}") for stem, text in fixture_texts().items()]
    question = Question("q_au", "c1", "d", QUESTION, "", tuple(f"SRC_{stem}" for stem in fixture_texts()))
    code, preds, logs, bodies = _run_d4_e2e(
        tmp_path, sub, files, question, [{"action": "sql", "query": SQL}, {"action": "answer", "text": ANSWER}],
        trace=True, trace_path=tmp_path / f"{sub}.jsonl", **overrides)
    assert code == 0 and preds["q_au"]["answer"] == ANSWER
    counters = next(e for e in logs if e.get("type") == "answer")["counters"]
    trace = json.loads((tmp_path / f"{sub}.jsonl").read_text(encoding="utf-8").splitlines()[0])
    return bodies[0]["messages"][1]["content"], counters, trace


def forbidden(*_args, **_kwargs):
    raise AssertionError("the audit notes must not be built when sql_audit_notes is off")


def test_the_prompt_holds_the_audit_notes_only_when_the_setting_is_on(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sql_agent, "build_audit_lines", forbidden)
    off_prompt, off_counters, off_trace = run(tmp_path, "off")
    assert "Audit notes:" not in off_prompt
    assert not any(key.startswith("audit_notes") for key in off_counters) and "audit_notes_error" not in off_trace
    monkeypatch.undo()
    on_prompt, on_counters, on_trace = run(tmp_path, "on", sql_audit_notes=True)
    block = on_prompt[on_prompt.index("Audit notes:"):]
    assert block.startswith("Audit notes:\n" + MISSING + "\n")
    assert IDENTITY_HOURLY in block
    assert "Audit notes:" in on_prompt and on_prompt.index("Audit notes:") > on_prompt.index("daily")
    assert on_counters["audit_notes_tokens"] > 0 and "audit_notes_error" not in on_counters
    assert "audit_notes_error" not in on_trace
    # nothing else of the prompt changes: without the block it is the prompt of the run with the setting off
    text = on_prompt[on_prompt.index("Audit notes:"):on_prompt.index("\n\nPrevious SQL turns:")]
    assert on_prompt.replace("\n\n" + text, "") == off_prompt


def test_the_block_is_cut_at_the_character_limit_of_the_settings(tmp_path) -> None:
    prompt, counters, _ = run(tmp_path, "cut", sql_audit_notes=True, sql_audit_notes_max_chars=150)
    block = prompt[prompt.index("Audit notes:"):].split("\n\n")[0]
    assert block.splitlines() == ["Audit notes:", MISSING, "The per-date sum of alpha differs between tables "
                                  "daily and hourly on 1 date."]
    assert len(block) <= 150


def test_a_table_over_the_row_limit_gets_no_lines_in_the_prompt(tmp_path) -> None:
    prompt, _, _ = run(tmp_path, "rows", sql_audit_notes=True, sql_audit_notes_max_rows=100)
    block = prompt[prompt.index("Audit notes:"):]
    assert "hourly" not in block.split("\n\n")[0]


def raise_value_error(*_args, **_kwargs):
    raise ValueError("audit failed")


def test_an_error_in_the_audit_notes_leaves_the_prompt_unchanged_and_is_recorded(tmp_path, monkeypatch) -> None:
    off_prompt, _, _ = run(tmp_path, "off")
    monkeypatch.setattr(sql_agent, "build_audit_lines", raise_value_error)
    prompt, counters, trace = run(tmp_path, "error", sql_audit_notes=True)
    assert prompt == off_prompt and "Audit notes:" not in prompt
    assert counters["audit_notes_error"] == 1 and counters["audit_notes_tokens"] == 0
    assert trace["audit_notes_error"] == {"exception": "ValueError", "message": "audit failed"}


def test_the_notes_that_do_not_fit_in_the_room_left_are_cut_or_dropped(tmp_path) -> None:
    # The same room as the shape notes use. With a num_ctx of 4400 the whole block fits (179 tokens), with 4200 only
    # its first lines do (59 tokens, the header and two lines), with 3300 there is no room and the prompt keeps none.
    full, counters, _ = run(tmp_path, "room_full", sql_audit_notes=True, sql_think=False, model={"num_ctx": 4400})
    assert counters["audit_notes_tokens"] == 179 and full.count("\nOne row of table") == 2
    part, counters, _ = run(tmp_path, "room_part", sql_audit_notes=True, sql_think=False, model={"num_ctx": 4200})
    block = part[part.index("Audit notes:"):].split("\n\n")[0]
    assert block.splitlines() == ["Audit notes:", MISSING, "The per-date sum of alpha differs between tables "
                                  "daily and hourly on 1 date."] and counters["audit_notes_tokens"] == 59
    none, counters, _ = run(tmp_path, "room_none", sql_audit_notes=True, sql_think=False, model={"num_ctx": 3300})
    assert "Audit notes:" not in none and counters["audit_notes_tokens"] == 0


def test_a_timeout_of_the_audit_is_counted_and_gives_no_block_only_when_the_setting_is_on(tmp_path) -> None:
    prompt, counters, _ = run(tmp_path, "slow", sql_audit_notes=True, sql_audit_notes_max_seconds=0.0)
    assert "Audit notes:" not in prompt
    assert counters["audit_notes_timeout"] == 1 and counters["audit_notes_tokens"] == 0
    assert "audit_notes_error" not in counters
    _, fast, _ = run(tmp_path, "fast", sql_audit_notes=True)
    assert "audit_notes_timeout" not in fast
    _, off, _ = run(tmp_path, "off2")
    assert not any(key.startswith("audit_notes") for key in off)
