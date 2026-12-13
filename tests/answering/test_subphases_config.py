"""Settings validation, job round-trip, prompt hashes, and SQL agent wiring for D1-P (27.11.2026).

Synthetic configs, sources, and questions only.
"""

import hashlib
import io
import json
from pathlib import Path

import pytest

import answering.test_understanding_call as call_tests
from answering.answerfixtures import ready, run_settings
from genai_skopje.answering.config import (
    config_text,
    load_answering_settings,
    load_run_settings,
    local_sections,
)
from genai_skopje.answering.prompts import UNDERSTAND_PROMPTS, UNDERSTAND_SUBPHASE_PROMPTS, load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.config import ConfigError
from genai_skopje.dataset import Question, Source
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture


def _local(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(f"[answering]\n{body}\n", encoding="utf-8")
    return path


def test_subphase_defaults_and_validation_rules(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert cfg.understand_mode == "single"
    assert cfg.understand_subphase_max_calls == 5
    assert cfg.understand_subphase_max_tokens == 1200
    assert cfg.understand_subphase_retries == 1
    assert (cfg.understand_p3_max_tokens, cfg.understand_p4_max_tokens, cfg.understand_p5_max_tokens) == (220, 380, 240)
    assert (cfg.understand_p3_max_parts, cfg.understand_quote_max_chars) == (6, 80)
    assert cfg.understand_sub_early_call_limit == 2
    assert (cfg.understand_sub_max_tables, cfg.understand_sub_max_cols, cfg.understand_max_decimals) == (4, 16, 6)
    assert cfg.understand_fallback == "monolithic_if_early"

    ov = load_answering_settings(_local(
        tmp_path,
        'understand_mode = "subphases"\nunderstand_subphase_retries = 0\nunderstand_fallback = "none"\n'
        "understand_sub_early_call_limit = 1\nunderstand_sub_max_tables = 3\nunderstand_sub_max_cols = 12",
    ))
    assert (ov.understand_mode, ov.understand_subphase_retries, ov.understand_fallback) == ("subphases", 0, "none")
    assert (ov.understand_sub_early_call_limit, ov.understand_sub_max_tables, ov.understand_sub_max_cols) == (1, 3, 12)

    invalid = (
        ('understand_mode = "fast"', "understand_mode must be one of"),
        ("understand_mode = true", "understand_mode must be one of"),
        ('understand_fallback = "pack"', "understand_fallback must be one of"),
        ("understand_fallback = 1", "understand_fallback must be one of"),
        ("understand_subphase_max_calls = 0", "must be above 0"),
        ("understand_subphase_max_calls = 6", "must be at most 5"),
        ("understand_subphase_max_tokens = 12001", "at most 12000"),
        ("understand_subphase_retries = -1", "0 or more"),
        ("understand_subphase_retries = 3", "at most 2"),
        ("understand_p3_max_tokens = 12001", "at most 12000"),
        ("understand_p4_max_tokens = 0", "above 0"),
        ("understand_p5_max_tokens = 0", "above 0"),
        ("understand_p3_max_parts = 11", "at most 10"),
        ("understand_quote_max_chars = 501", "at most 500"),
        ("understand_sub_early_call_limit = -1", "0 or more"),
        ("understand_sub_early_call_limit = 6", "at most 5"),
        ("understand_sub_max_tables = 21", "at most 20"),
        ("understand_sub_max_cols = 201", "at most 200"),
        ("understand_max_decimals = 13", "at most 12"),
    )
    for line, pattern in invalid:
        with pytest.raises(ConfigError, match=pattern):
            load_answering_settings(_local(tmp_path, line))


def test_subphase_settings_round_trip_through_job_config_and_control_prompt_hashes(tmp_path: Path) -> None:
    src_cfg = _local(
        tmp_path,
        'sql_understand = true\nunderstand_mode = "subphases"\nunderstand_subphase_max_calls = 4\n'
        'understand_subphase_max_tokens = 900\nunderstand_fallback = "none"',
    )
    job_cfg = tmp_path / "job.toml"
    job_cfg.write_text(config_text(json.loads(json.dumps(local_sections(src_cfg)))), encoding="utf-8")
    assert load_run_settings(job_cfg) == load_run_settings(src_cfg)

    hashes = load_prompts().hashes
    off_mode = load_run_settings(_local(tmp_path, 'sql_understand = true\nunderstand_mode = "off"')).prompt_hashes(
        hashes,
    )
    single_mode = load_run_settings(
        _local(tmp_path, 'sql_understand = true\nunderstand_mode = "single"')
    ).prompt_hashes(hashes)
    sub_none = load_run_settings(
        _local(tmp_path, 'sql_understand = true\nunderstand_mode = "subphases"\nunderstand_fallback = "none"')
    ).prompt_hashes(hashes)
    sub_mono = load_run_settings(_local(
        tmp_path, 'sql_understand = true\nunderstand_mode = "subphases"\nunderstand_fallback = "monolithic_if_early"'
    )).prompt_hashes(hashes)

    assert not (set(UNDERSTAND_PROMPTS) & set(off_mode))
    assert not (set(UNDERSTAND_SUBPHASE_PROMPTS) & set(off_mode))
    assert "understand_lexicon" not in off_mode

    assert set(UNDERSTAND_PROMPTS) <= set(single_mode)
    assert not (set(UNDERSTAND_SUBPHASE_PROMPTS) & set(single_mode))
    assert "understand_lexicon" in single_mode

    assert set(UNDERSTAND_SUBPHASE_PROMPTS) <= set(sub_none)
    assert not (set(UNDERSTAND_PROMPTS) & set(sub_none))
    assert "understand_lexicon" in sub_none

    assert set(UNDERSTAND_SUBPHASE_PROMPTS) <= set(sub_mono)
    assert set(UNDERSTAND_PROMPTS) <= set(sub_mono)


def test_sql_agent_executes_subphases_binds_schema_and_logs_valid_run_jsonl(tmp_path: Path, fake: FakeServer) -> None:
    p3 = {
        "parts": [{"measure": "permits", "entity": "permit", "source": "permits.csv", "table": ""}],
        "answer_type": "count",
        "decimals": 0,
    }
    p4 = {
        "part_ops": [{
            "part_index": 1,
            "op": "COUNT",
            "depends_on": [],
            "filters": [{"column": "district", "value": "centar", "polarity": "include", "comparator": "="}],
        }]
    }
    p5 = {
        "has_period": True,
        "periods": [{
            "part_index": 1,
            "column": "issued",
            "start": "February 2008",
            "end": "February 2008",
            "polarity": "include",
            "comparator": "=",
        }],
    }
    pred, line, bodies = call_tests._run(
        tmp_path / "ok",
        fake,
        call_tests._sql(p3),
        call_tests._sql(p4),
        call_tests._sql(p5),
        *call_tests.SQL_REPLIES,
        sql_understand=True,
        understand_mode="subphases",
        # Without the Expected answer line of package B2 the block keeps its Answer type (decision of 29.11.2026).
        expected_answer_type=False,
    )

    assert pred["answer"] == call_tests.ANSWER
    assert len(bodies) == 5
    sql_user = bodies[3]["messages"][1]["content"]
    assert "permits.district = 'Centar'" in sql_user
    assert "permits.issued_iso from 2008-02-01 to 2008-02-29 (both included)" in sql_user
    assert "Answer type: count with 0 decimals" in sql_user
    assert "2 decimals" not in sql_user.split("Understanding of the question", 1)[1]
    counters = line["counters"]
    assert counters["understand_mode"] == ["subphases"]
    assert (counters["understand_calls"], counters["understand_ok"]) == (3, 1)
    assert counters["understand_marks"] == ["decimals_unmatched", "period_iso"]
    assert counters["understand_bindings"] == ["column_bound", "value_bound", "column_bound"]
    assert isinstance(counters["understand_ms"], int) and counters["understand_ms"] >= 0

    # When subphases fail with fallback="none", the SQL loop runs cleanly without an Understanding block.
    pred_fail, line_fail, bodies_fail = call_tests._run(
        tmp_path / "fail",
        fake,
        call_tests.chat("bad"),
        *call_tests.SQL_REPLIES,
        sql_understand=True,
        understand_mode="subphases",
        understand_subphase_retries=0,
        understand_fallback="none",
    )
    assert pred_fail["answer"] == call_tests.ANSWER
    assert len(bodies_fail) == 3
    assert line_fail["counters"]["understand_ok"] == 0
    assert line_fail["counters"]["understand_marks"] == []


def test_sql_agent_passes_live_session_tables_and_active_sources_to_subphases(
    tmp_path: Path, fake: FakeServer,
) -> None:
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    csv_path = data_dir / "sources" / "permits.csv"
    doc_bytes = b"Annex note: Centar permits follow standard rules.\n"
    doc_path = data_dir / "sources" / "permits_notes.md"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(call_tests.PERMITS)
    doc_path.write_bytes(doc_bytes)
    sources = {
        "S_PM": Source(
            "S_PM", "sources/permits.csv", "test", "permits.csv", "pub", "CC0",
            len(call_tests.PERMITS), hashlib.sha256(call_tests.PERMITS).hexdigest(),
        ),
        # `.md` is absent from `[files] extensions` and yields no SQL table, so only `sources=active_sources`
        # exposes `permits_notes.md` to P1/P3, while only `tables=session.tables` exposes `permits(...)` to P3/P4/P5.
        "S_DOC": Source(
            "S_DOC", "sources/permits_notes.md", "test", "permits_notes.md", "pub", "CC0",
            len(doc_bytes), hashlib.sha256(doc_bytes).hexdigest(),
        ),
    }
    p3 = {
        "parts": [{"measure": "permits", "entity": "permit", "source": "permits_notes.md", "table": "permits"}],
        "answer_type": "count",
        "decimals": None,
    }
    p4 = {
        "part_ops": [{
            "part_index": 1,
            "op": "COUNT",
            "depends_on": [],
            "filters": [{"column": "district", "value": "Centar", "polarity": "include", "comparator": "="}],
        }]
    }
    p5 = {
        "has_period": True,
        "periods": [{
            "part_index": 1,
            "column": "issued",
            "start": "February 2008",
            "end": "February 2008",
            "polarity": "include",
            "comparator": "=",
        }],
    }
    ready(fake, call_tests._sql(p3), call_tests._sql(p4), call_tests._sql(p5), *call_tests.SQL_REPLIES)
    before = len(fake.bodies("/api/chat"))
    settings = run_settings(
        fake.url, agent=True, sql_agent=True, sql_think=False,
        sql_understand=True, understand_mode="subphases",
    )
    inputs = RunInputs(data_dir, tmp_path / "cache", sources, settings, load_prompts(), "a" * 40, "gpu", "p")
    q = Question(
        "q_live", "c1", "permits",
        "According to permits_notes.md, how many permits were issued in Centar in February 2008?",
        call_tests.CONTEXT,
        ("S_PM", "S_DOC"),
    )
    code = run_questions(
        [q], inputs, ModelServer(settings.model),
        out_dir / "run.jsonl", out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None,
    )
    assert code == 0
    bodies = fake.bodies("/api/chat")[before:]
    p3_user = bodies[0]["messages"][1]["content"]
    p4_user = bodies[1]["messages"][1]["content"]
    p5_user = bodies[2]["messages"][1]["content"]
    assert "mentioned files: permits_notes.md" in p3_user
    assert "top session tables: permits" in p3_user
    assert "session tables: permits(permit, district, issued, area, issued_iso)" in p4_user
    assert "Candidate date/year columns in session tables:\npermits.issued_iso" in p5_user


def test_readme_and_configs_document_d1p_subphases_and_have_clean_eof() -> None:
    root = Path(__file__).resolve().parents[2]
    readme = root / "README.md"
    raw = readme.read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    for token in (
        "understand_mode",
        "subphases",
        "understand_subphase_max_calls",
        "understand_subphase_max_tokens",
        "understand_sub_early_call_limit",
        "subphases_eval_io",
        "understand_stages",
        "decimals_unmatched",
        "without a SQL session",
        "transport_retries",
        "only after P3",
    ):
        assert token in text
    assert "by 1 call" not in text
    for rel in (
        "src/genai_skopje/answering/lexicon.toml",
        "src/genai_skopje/answering/settings.toml",
    ):
        cfg_bytes = (root / rel).read_bytes()
        assert b"\r" not in cfg_bytes and cfg_bytes.endswith(b"\n") and not cfg_bytes.endswith(b"\n\n")
