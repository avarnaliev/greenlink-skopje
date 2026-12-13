"""Phase-1 JSONL diagnostic export and CLI for `single` and `subphases` modes (package D1-P, 27.11.2026).

Verifies that exported JSONL records in both modes carry the exact keys and types expected by `phase1_eval.py`
(`id`, `ok`, `calls`, `tokens`, `failures`, `raw`, `corrected`, `marks`, `attempts`) and produce identical
outputs across repeated deterministic runs. Synthetic questions only.
"""

import io
import json
from pathlib import Path

import pytest

from answering.answerfixtures import PINS, chat, ready, run_settings
from genai_skopje.answering import subphases_eval_io
from genai_skopje.answering.subphases_eval_io import (
    evaluate_question_phase1,
    export_phase1_jsonl,
    run_phase1_cli,
)
from genai_skopje.answering.understanding import ANSWER_TYPES
from genai_skopje.config import ConfigError
from genai_skopje.dataset import Question
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture

REQUIRED_KEYS = {"id", "ok", "calls", "tokens", "failures", "raw", "corrected", "marks", "attempts"}

P3_OK = {
    "parts": [{"measure": "permits", "entity": "permit", "source": "", "table": ""}],
    "answer_type": "count",
    "decimals": 0,
}
P4_OK = {
    "part_ops": [{
        "part_index": 1,
        "op": "COUNT",
        "depends_on": [],
        "filters": [{"column": "district", "value": "Centar", "polarity": "include", "comparator": "="}],
    }]
}
P5_OK = {
    "has_period": True,
    "periods": [{
        "part_index": 1,
        "column": "issued",
        "start": "February 2024",
        "end": "February 2024",
        "polarity": "include",
        "comparator": "=",
    }],
}
SINGLE_OK = {
    "parts": [{
        "op": "COUNT",
        "measure": "permits",
        "entity": "permit",
        "filters": [{"column": "issued", "period": {"start": "February 2024", "end": "February 2024"}}],
    }],
    "answer_type": "count",
    "decimals": None,
}


def _reply(payload: dict) -> Reply:
    return chat(json.dumps(payload, ensure_ascii=False))


def _assert_valid_eval_record(row: dict) -> None:
    assert REQUIRED_KEYS <= set(row)
    assert isinstance(row["id"], str) and row["id"]
    assert row["ok"] in (0, 1)
    assert isinstance(row["calls"], int) and not isinstance(row["calls"], bool) and row["calls"] >= 0
    assert isinstance(row["tokens"], int) and not isinstance(row["tokens"], bool) and row["tokens"] >= 0
    assert isinstance(row["failures"], list) and all(isinstance(x, str) for x in row["failures"])
    assert isinstance(row["marks"], list) and all(isinstance(x, str) for x in row["marks"])
    assert isinstance(row["attempts"], list) and all(isinstance(a, dict) and "content" in a for a in row["attempts"])
    if row["ok"] == 1:
        assert isinstance(row["raw"], dict) and isinstance(row["corrected"], dict)
        assert row["corrected"]["answer_type"] in ANSWER_TYPES
        assert isinstance(row["corrected"]["parts"], list) and row["corrected"]["parts"]
    else:
        assert row["raw"] is None and row["corrected"] is None


def test_export_phase1_jsonl_supports_single_and_subphases_and_is_deterministic(
    tmp_path: Path, fake: FakeServer,
) -> None:
    items = [
        {"id": "q_ok", "case_id": "c1", "domain": "d", "question": "How many permits in February 2024?", "context": ""},
        {"id": "q_fail", "case_id": "c2", "domain": "d", "question": "What happened?", "context": ""},
    ]

    # Subphases mode: run twice and check identical fields (`ok`, `failures`, `raw`, `corrected`, `marks`, `attempts`).
    sub_settings = run_settings(
        fake.url, sql_understand=True, understand_mode="subphases",
        understand_subphase_retries=0, understand_fallback="none",
    )
    for idx in (1, 2):
        ready(fake, _reply(P3_OK), _reply(P4_OK), _reply(P5_OK), chat("not_json"))
        out = tmp_path / f"sub-{idx}.jsonl"
        rows = export_phase1_jsonl(
            items, out, sub_settings, ModelServer(sub_settings.model),
            sleep=lambda _s: None, clock=lambda: 1.0,
        )
        raw_bytes = out.read_bytes()
        assert b"\r" not in raw_bytes and raw_bytes.endswith(b"\n")
        parsed = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines()]
        assert parsed == rows and len(parsed) == 2
        for rec in parsed:
            _assert_valid_eval_record(rec)
        assert (parsed[0]["ok"], parsed[0]["calls"]) == (1, 3)
        assert parsed[0]["marks"] == ["decimals_unmatched", "period_iso"]
        assert parsed[0]["raw"]["decimals"] == 0 and parsed[0]["corrected"]["decimals"] == 0
        # The columns phase 6 fills (29.11.2026) are left out of the export while empty: it stays as before them.
        assert not {"measure_column", "entity_column"} & set(parsed[0]["raw"]["parts"][0])
        assert not {"measure_column", "entity_column"} & set(parsed[0]["corrected"]["parts"][0])
        assert parsed[0]["corrected"]["parts"][0]["filters"][1]["period"] == {
            "start": "2024-02-01", "end": "2024-02-29",
        }
        assert (parsed[1]["ok"], parsed[1]["calls"], parsed[1]["failures"]) == (0, 1, ["not_json"])

    r1 = [json.loads(line) for line in (tmp_path / "sub-1.jsonl").read_text(encoding="utf-8").splitlines()]
    r2 = [json.loads(line) for line in (tmp_path / "sub-2.jsonl").read_text(encoding="utf-8").splitlines()]
    for a, b in zip(r1, r2):
        for key in ("ok", "failures", "raw", "corrected", "marks"):
            assert a[key] == b[key]
        assert [x["content"] for x in a["attempts"]] == [x["content"] for x in b["attempts"]]

    # Single mode export produces the exact same record contract.
    single_settings = run_settings(
        fake.url, sql_understand=True, understand_mode="single", understand_max_attempts=1,
    )
    ready(fake, _reply(SINGLE_OK))
    single_out = tmp_path / "single.jsonl"
    single_rows = export_phase1_jsonl(
        items[:1], single_out, single_settings, ModelServer(single_settings.model),
        sleep=lambda _s: None, clock=lambda: 2.0,
    )
    _assert_valid_eval_record(single_rows[0])
    assert (single_rows[0]["ok"], single_rows[0]["calls"], single_rows[0]["marks"]) == (1, 1, ["period_iso"])


def test_cli_runs_with_mode_and_fallback_overrides_and_refuses_off_or_bad_inputs(
    tmp_path: Path, fake: FakeServer,
) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f'[model]\nendpoint = "{fake.url}"\nname = "{PINS["name"]}"\ndigest = "{PINS["digest"]}"\n'
        f'runtime_version = "{PINS["runtime_version"]}"\nretry_wait_seconds = 0\n',
        encoding="utf-8",
    )
    inp = tmp_path / "inputs.json"
    inp.write_text(
        json.dumps([{"id": "q1", "question": "How many permits in February 2024?", "context": ""}]),
        encoding="utf-8",
    )
    out = tmp_path / "cli-out.jsonl"
    ready(fake, _reply(P3_OK), _reply(P4_OK), _reply(P5_OK))
    buf = io.StringIO()
    code = run_phase1_cli(
        [str(cfg), str(inp), str(out), "--mode", "subphases", "--fallback", "none"],
        stdout=buf,
        sleep=lambda _s: None,
    )
    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["ok"] == 1 and "q1" in buf.getvalue()

    # Default CLI invocation without --mode or --fallback runs config's default ("single").
    ready(fake, _reply(SINGLE_OK))
    out_def = tmp_path / "cli-default.jsonl"
    assert run_phase1_cli([str(cfg), str(inp), str(out_def)], stdout=io.StringIO(), sleep=lambda _s: None) == 0
    assert json.loads(out_def.read_text(encoding="utf-8").splitlines()[0])["mode"] == "single"

    # Mode "off" is refused in evaluate_question_phase1; missing/invalid inputs return exit code 2 in CLI.
    off_settings = run_settings(fake.url, sql_understand=True, understand_mode="off")
    with pytest.raises(ConfigError, match="single.*subphases"):
        evaluate_question_phase1(
            Question("q1", "c1", "d", "Q?", "", ()), off_settings, ModelServer(off_settings.model),
        )

    err_buf = io.StringIO()
    assert run_phase1_cli([str(cfg), str(tmp_path / "missing.json"), str(out)], stdout=err_buf) == 2
    bad_inp = tmp_path / "bad.json"
    bad_inp.write_text('{"not": "a list"}', encoding="utf-8")
    assert run_phase1_cli([str(cfg), str(bad_inp), str(out)], stdout=err_buf) == 2

    doc = subphases_eval_io.__doc__ or ""
    assert "without a SQL session" in doc and "SessionTable" in doc
