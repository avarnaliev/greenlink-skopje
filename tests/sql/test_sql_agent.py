"""Tests for the SQL v2 multi-turn agent loop, mixed-source routing, think A/B, and Auto-Provenance (Round 001, CTDD)."""

import io
import json
from pathlib import Path

import pytest

from answering.answerfixtures import DIGEST, chat, folder, ready, reply, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.budget import check_run_log
from genai_skopje.dataset import Question, Source
from genai_skopje.locators import evidence_problem
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_source(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel = f"sources/{name}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, rel, "test", name, "pub", "CC0", len(raw), _sha256(full))


def _sql_reply(payload: dict) -> dict:
    return chat(json.dumps(payload, ensure_ascii=False))


def _run_one(tmp_path: Path, fake: FakeServer, sources: list[Source], question: Question, *replies: dict,
             capable: bool = False, **answering_overrides: object) -> tuple[int, dict, list[dict]]:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    manifest = {s.source_id: s for s in sources}
    ready(fake, *replies)
    if capable:
        # A model that can see: the question's images are described before the SQL turns (round 013).
        fake.on("/api/show", Reply({"model_info": {"general.parameter_count": 3_000_000_000},
                                    "details": {"quantization_level": "F16"}, "license": "Licence v1",
                                    "capabilities": ["completion", "vision"]}))
    settings = run_settings(fake.url, agent=True, sql_agent=True, **answering_overrides)
    inputs = RunInputs(data_dir, tmp_path / "cache", manifest, settings, load_prompts(), "a" * 40, "gpu", "plat")
    out = io.StringIO()
    code = run_questions([question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                         out_dir / "predictions.json", out, sleep=lambda _s: None)
    preds_path = out_dir / "predictions.json"
    preds = json.loads(preds_path.read_text(encoding="utf-8")) if preds_path.is_file() else {}
    log_lines = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    if code == 0:
        assert check_run_log(out_dir / "run.jsonl") == []
    return code, preds, log_lines


def test_sql_agent_executes_query_repairs_error_and_attaches_auto_provenance(tmp_path: Path, fake: FakeServer) -> None:
    data_dir = tmp_path / "data"
    s1 = _write_source(data_dir, "parks.csv", b"park,trees\nCentral,120\nRiver,85\n", "SRC1")
    q = Question("q1", "c1", "trees", "How many total trees are listed?", "Give a full sentence.", ("SRC1",))

    code, preds, log = _run_one(
        tmp_path, fake, [s1], q,
        # Turn 1: intentional column typo -> engine returns error + column hint!
        _sql_reply({"action": "sql", "query": "SELECT SUM(tree_count) FROM parks"}),
        # Turn 2: model repairs SQL -> succeeds with 205!
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees) AS total_trees FROM parks"}),
        # Turn 3: model gives full natural sentence answer!
        _sql_reply({"action": "answer", "text": "There are 205 trees listed in total across all parks."}),
    )

    assert code == 0
    assert log[0]["tools"] == ["sql"]
    assert preds["q1"]["answer"] == "There are 205 trees listed in total across all parks."
    assert len(preds["q1"]["evidence"]) >= 1
    for line in preds["q1"]["evidence"]:
        assert evidence_problem(line, {"SRC1": s1}, data_dir, run_settings().readers) is None
    answer_line = next(entry for entry in log if entry["type"] == "answer")
    assert answer_line["counters"]["route"] == ["sql"]
    assert answer_line["counters"]["sql_calls"] == 2
    assert answer_line["counters"]["sql_ok"] == 1
    assert answer_line["counters"]["sql_errors"] == 1
    assert answer_line["counters"]["sql_error_codes"] == ["no_such_column"]
    assert answer_line["counters"]["agent_fallback"] == 0


def test_mixed_source_question_shows_documents_and_allows_clean_handoff_to_pack(
    tmp_path: Path, fake: FakeServer,
) -> None:
    data_dir = tmp_path / "data"
    s_csv = _write_source(data_dir, "counts.csv", b"area,n\nEast,10\n", "SRC1")
    s_doc = _write_source(data_dir, "rules.md", b"# Policy\nThe maximum permitted height is 14 metres.\n", "SRC2")
    q = Question("q2", "c1", "policy", "What is the maximum permitted height?", "", ("SRC1", "SRC2"))

    code, preds, log = _run_one(
        tmp_path, fake, [s_csv, s_doc], q,
        # Turn 1 (SQL agent): sees BOTH counts.csv AND rules.md, hands off cleanly to documents!
        _sql_reply({"action": "use_documents"}),
        # Turn 2 (pack fallback): answers from rules.md!
        chat(reply("The maximum permitted height is 14 metres.", [("E1", "maximum permitted height is 14 metres")])),
    )

    assert code == 0
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "counts.csv" in first_prompt and "rules.md" in first_prompt and "use_documents" in first_prompt
    assert "14 metres" in preds["q2"]["answer"]
    answer_line = next(entry for entry in log if entry["type"] == "answer")
    assert answer_line["counters"]["sql_docs"] == 1
    assert answer_line["counters"]["agent_fallback"] == 1
    assert "use_documents" in answer_line["counters"]["agent_stop"]


def test_document_only_question_routes_directly_to_pack_without_sql_calls(tmp_path: Path, fake: FakeServer) -> None:
    data_dir = tmp_path / "data"
    s_doc = _write_source(data_dir, "notes.md", b"# Overview\nThe park opened in 1984.\n", "SRC1")
    q = Question("q3", "c1", "docs", "When did the park open?", "", ("SRC1",))

    code, preds, log = _run_one(
        tmp_path, fake, [s_doc], q,
        chat(reply("The park opened in 1984.", [("E1", "opened in 1984")])),
    )

    assert code == 0
    assert len(fake.bodies("/api/chat")) == 1
    assert "1984" in preds["q3"]["answer"]
    answer_line = next(entry for entry in log if entry["type"] == "answer")
    assert answer_line["counters"]["route"] == ["pack"]
    assert answer_line["counters"]["sql_calls"] == 0
    assert answer_line["counters"]["agent_fallback"] == 0


def test_sql_think_setting_passes_think_flag_and_token_cap_for_ab_testing(tmp_path: Path, fake: FakeServer) -> None:
    data_dir = tmp_path / "data"
    s1 = _write_source(data_dir, "t.csv", b"k,v\nA,42\n", "SRC1")
    q = Question("q4", "c1", "t", "What is v for A?", "", ("SRC1",))

    # Turn 1 must run SQL before answering (prevents Turn-1 hallucination without SQL!).
    code, preds, _ = _run_one(
        tmp_path, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, v FROM t WHERE k = 'A'"}),
        _sql_reply({"action": "answer", "text": "The value of v for A is 42."}),
        sql_think=True, sql_think_max_tokens=2048,
    )

    assert code == 0
    body = fake.bodies("/api/chat")[0]
    assert body["think"] is True
    assert body["options"]["num_predict"] == 2048
    assert body["format"]["properties"]["action"]["enum"] == ["sql"]
    assert preds["q4"]["answer"] == "The value of v for A is 42."
    assert len(preds["q4"]["evidence"]) == 1
    assert evidence_problem(preds["q4"]["evidence"][0], {"SRC1": s1}, data_dir, run_settings().readers) is None


def test_sql_agent_edge_cases_errors_answer_only_history_trim_trace_and_crashes(
    tmp_path: Path, fake: FakeServer, monkeypatch,
) -> None:
    import pytest
    import genai_skopje.sql.agent as agent_mod
    from genai_skopje.answering.output import OutputError
    from model.fakeserver import Reply

    # 1. read_sql_action validation errors + _format_history trimming
    with pytest.raises(OutputError, match="bad_action"):
        agent_mod.read_sql_action('{"action": "nope"}', allow_documents=False)
    with pytest.raises(OutputError, match="missing_query"):
        agent_mod.read_sql_action('{"action": "sql", "query": "  "}', allow_documents=False)
    with pytest.raises(OutputError, match="missing_text"):
        agent_mod.read_sql_action('{"action": "answer", "text": ""}', allow_documents=False)
    from genai_skopje.packing import load_packing_settings
    packing = load_packing_settings()
    trimmed = agent_mod._format_history(
        [
            ("SELECT " + "a, " * 40 + "1", "h\n" + "v" * 140 + "\n" + "\n".join(f"row_{i}" for i in range(40))),
            ("SELECT 2", "b\nok"),
            ("SELECT 3", "c\nval"),
        ],
        max_tokens=160, packing=packing,
    )
    assert "SELECT 3" in trimmed and "SELECT 2" in trimmed and "Turn 1 (summary)" in trimmed
    very_tight = agent_mod._format_history(
        [("SELECT 1", "a\n" + "w" * 200 + "\n" + "\n".join(f"r{i}" for i in range(40))), ("SELECT 2", "b\nok")],
        max_tokens=20, packing=packing,
    )
    assert "SELECT 2" in very_tight and "Turn 1" not in very_tight
    assert agent_mod._trim_turn_block(1, "SELECT 1", "col\nonly_one", max_tokens=10, packing=packing).endswith("only_one")
    single_big = agent_mod._format_history(
        [("SELECT 1", "col\n" + "\n".join(f"line_{i}_{'z' * 40}" for i in range(20)))],
        max_tokens=60, packing=packing,
    )
    assert "SELECT 1" in single_big and "of 20 rows" in single_big

    # 2. Final answer-only turn after sql_max_steps=1 succeeds with SQL + trace.jsonl written!
    data_dir = tmp_path / "data_ao"
    s1 = _write_source(data_dir, "t.csv", b"k,v\nA,42\n", "SRC1")
    q1 = Question("q_ao", "c1", "t", "What is v?", "", ("SRC1",))
    out_dir = tmp_path / "out_ao"
    ready(
        fake,
        _sql_reply({"action": "sql", "query": "SELECT v FROM t"}),
        _sql_reply({"action": "answer", "text": "The value of v is 42."}),
    )
    settings = run_settings(fake.url, agent=True, sql_agent=True, sql_max_steps=1, trace=True)
    inputs = RunInputs(data_dir, None, {"SRC1": s1}, settings, load_prompts(), "a" * 40, "g", "p",
                       out_dir / "trace.jsonl")
    code = run_questions([q1], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                         out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None)
    assert code == 0 and (out_dir / "trace.jsonl").is_file()

    # 3. Repeat failing SQL -> stops with repeat_error and falls back cleanly to pack!
    def _sub(name: str) -> tuple[Path, Source]:
        sub = tmp_path / name
        return sub, _write_source(sub / "data", "t.csv", b"k,v\nA,42\n", "SRC1")

    sub_rep, s_rep = _sub("rep")
    code_rep, _, log_rep = _run_one(
        sub_rep, fake, [s_rep], q1,
        _sql_reply({"action": "sql", "query": "SELECT bad FROM t"}),
        _sql_reply({"action": "sql", "query": "SELECT bad FROM t"}),
        _sql_reply({"action": "sql", "query": "SELECT bad FROM t"}),
        chat(reply("The value is 42.", [("E1", "42")])),
    )
    assert code_rep == 0
    ans_rep = next(e for e in log_rep if e["type"] == "answer")
    assert "repeat_error" in ans_rep["counters"]["agent_stop"] and ans_rep["counters"]["agent_fallback"] == 1

    # 4. max_steps with 0 successful SQL -> breaks before answer_only and falls back cleanly to pack!
    sub_ms, s_ms = _sub("ms")
    code_ms, _, log_ms = _run_one(
        sub_ms, fake, [s_ms], q1,
        _sql_reply({"action": "sql", "query": "SELECT bad1 FROM t"}),
        chat(reply("The value is 42.", [("E1", "42")])),
        sql_max_steps=1,
    )
    assert code_ms == 0
    ans_ms = next(e for e in log_ms if e["type"] == "answer")
    assert "max_steps" in ans_ms["counters"]["agent_stop"]

    # 5. Empty cleaned answer ("###") after SQL -> empty_answer fallback! (Without the answer check of package A,
    # which repairs it first: tests/sql/test_sql_pkg_a.py.)
    sub_emp, s_emp = _sub("emp")
    code_emp, _, log_emp = _run_one(
        sub_emp, fake, [s_emp], q1,
        _sql_reply({"action": "sql", "query": "SELECT v FROM t"}),
        _sql_reply({"action": "answer", "text": "###"}),
        chat(reply("The value is 42.", [("E1", "42")])),
        answer_check=False,
    )
    assert code_emp == 0
    ans_emp = next(e for e in log_emp if e["type"] == "answer")
    assert "empty_answer" in ans_emp["counters"]["agent_stop"]

    # 6. History context trim trigger + guide/unreadable skip + no_action fallback!
    sub_ctx = tmp_path / "ctx"
    big_rows = "\n".join(["k,a,b,c", *(f"{i},{'x' * 150},{'y' * 150},{'z' * 150}" for i in range(45))]) + "\n"
    s_ctx = _write_source(sub_ctx / "data", "t.csv", big_rows.encode("utf-8"), "SRC1")
    s_guide = _write_source(sub_ctx / "data", "ReadingGuide.txt", ("Guide text. " * 220).encode("utf-8"), "SRC_G")
    q_ctx = Question("q_ctx", "c1", "t", "What is v?", "context note " * 650, ("SRC1", "SRC_G"))
    code_ctx, _, _ = _run_one(
        sub_ctx, fake, [s_ctx, s_guide], q_ctx,
        _sql_reply({"action": "sql", "query": "SELECT k, a, b, c FROM t"}),
        _sql_reply({"action": "answer", "text": "Done."}),
        sql_max_tokens=11000, sql_schema_max_tokens=1000, sql_history_max_tokens=1600,
    )
    assert code_ctx == 0

    # ServerUnavailable (503) inside SQL loop propagates out of answer_with_sql_agent (exit 3)!
    sub_503, s_503 = _sub("err503")
    code_503, _, _ = _run_one(
        sub_503, fake, [s_503], q1,
        Reply({"error": "down"}, 503),
        max_consecutive_failures=1,
    )
    assert code_503 == 3

    sub_na, s_na = _sub("na")
    code_na, _, log_na = _run_one(
        sub_na, fake, [s_na], q1,
        chat("not valid json"),
        chat("still not json"),
        chat(reply("Fallback answer 42.", [("E1", "42")])),
    )
    assert code_na == 0
    ans_na = next(e for e in log_na if e["type"] == "answer")
    assert "no_action" in ans_na["counters"]["agent_stop"]

    # ServerRequestError (400) inside SQL loop -> caught as request_error and falls back cleanly!
    sub_400, s_400 = _sub("err400")
    code_400, _, log_400 = _run_one(
        sub_400, fake, [s_400], q1,
        Reply({"error": "bad"}, 400),
        chat(reply("The value is 42.", [("E1", "42")])),
    )
    assert code_400 == 0
    ans_400 = next(e for e in log_400 if e["type"] == "answer")
    assert "request_error" in ans_400["counters"]["agent_stop"]

    # Runtime SQLite/IO error inside _run_sql_loop -> sql_crash and falls back cleanly (narrowed except)!
    import sqlite3
    sub_cr, s_cr = _sub("crash")
    monkeypatch.setattr(agent_mod, "_run_sql_loop", lambda *a, **k: (_ for _ in ()).throw(sqlite3.OperationalError("boom")))
    code_cr, _, log_cr = _run_one(
        sub_cr, fake, [s_cr], q1,
        chat(reply("The value is 42.", [("E1", "42")])),
    )
    assert code_cr == 0
    ans_cr = next(e for e in log_cr if e["type"] == "answer")
    assert "sql_crash" in ans_cr["counters"]["agent_stop"]

    # materialize_error resilience -> routes to pack cleanly!
    from genai_skopje.sql.store import SqlStore
    sub_mat, s_mat = _sub("mat")
    monkeypatch.setattr(SqlStore, "materialize", lambda self, s, **kw: (_ for _ in ()).throw(OSError("bad src")))
    code_mat, _, log_mat = _run_one(
        sub_mat, fake, [s_mat], q1,
        chat(reply("The value is 42.", [("E1", "42")])),
    )
    assert code_mat == 0
    ans_mat = next(e for e in log_mat if e["type"] == "answer")
    assert "materialize_error" in ans_mat["counters"]["agent_stop"]


def test_r002_duplicate_query_guard_and_mixed_zip_documents_unlock(tmp_path: Path, fake: FakeServer) -> None:
    import zipfile

    # 1. Repeating an already-succeeded non-empty query gets a nudge once, and on 2nd repeat forces answer_only cleanly!
    sub_dup = tmp_path / "dup_ok"
    s_ok = _write_source(sub_dup / "data", "t.csv", b"k,v\na,42\n", "SRC1")
    q_ok = Question("q_dup_ok", "c1", "t", "What is v?", "", ("SRC1",))
    code, preds, log = _run_one(
        sub_dup, fake, [s_ok], q_ok,
        _sql_reply({"action": "sql", "query": "SELECT v FROM t"}),
        _sql_reply({"action": "sql", "query": "SELECT   v   FROM t;"}),   # 1st duplicate -> nudge (no wasted re-exec)
        _sql_reply({"action": "sql", "query": "SELECT v FROM t"}),       # 2nd duplicate -> switches to answer_only!
        _sql_reply({"action": "answer", "text": "The value of v is 42."}),
    )
    assert code == 0
    assert "42" in preds["q_dup_ok"]["answer"]
    ans_entry = next(e for e in log if e["type"] == "answer")
    assert ans_entry["counters"]["sql_calls"] == 1  # Executed ONCE, not 6 times!
    assert ans_entry["counters"]["agent_fallback"] == 0

    # 2. Repeating a 0-row query nudges once and breaks cleanly to pack on 2nd repeat (never loops 6 times)!
    sub_empty = tmp_path / "dup_empty"
    s_emp = _write_source(sub_empty / "data", "t.csv", b"k,v\na,42\n", "SRC1")
    q_emp = Question("q_dup_empty", "c1", "t", "What is v?", "", ("SRC1",))
    code_e, _, log_e = _run_one(
        sub_empty, fake, [s_emp], q_emp,
        _sql_reply({"action": "sql", "query": "SELECT v FROM t WHERE k = 'nope'"}),
        _sql_reply({"action": "sql", "query": "SELECT v FROM t WHERE k = 'nope'"}),
        _sql_reply({"action": "sql", "query": "SELECT v FROM t WHERE k = 'nope'"}),
        chat(reply("The value is 42.", [("E1", "42")])),
    )
    assert code_e == 0
    ans_e = next(e for e in log_e if e["type"] == "answer")
    assert "repeat_empty" in ans_e["counters"]["agent_stop"] and ans_e["counters"]["agent_fallback"] == 1

    # 3. Mixed ZIP containing BOTH CSV and markdown unlocks `use_documents`!
    sub_mz = tmp_path / "mixed_zip"
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("data.csv", "k,v\na,1\n")
        zf.writestr("policy.md", "# Policy\nApproved limit is 99.\n")
    s_mz = _write_source(sub_mz / "data", "bundle.zip", zbuf.getvalue(), "SRC_MZ")
    q_mz = Question("q_mz", "c1", "t", "What is the policy limit?", "", ("SRC_MZ",))
    code_mz, preds_mz, log_mz = _run_one(
        sub_mz, fake, [s_mz], q_mz,
        _sql_reply({"action": "use_documents"}),
        chat(reply("The policy limit is 99.", [("E1", "limit is 99")])),
    )
    assert code_mz == 0
    assert "99" in preds_mz["q_mz"]["answer"]
    ans_mz = next(e for e in log_mz if e["type"] == "answer")
    assert "use_documents" in ans_mz["counters"]["agent_stop"] and ans_mz["counters"]["sql_docs"] == 1


def test_finding1b_10_and_turn1_think_toggle(tmp_path: Path, fake: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.sql.store import SqlStore

    # Finding #1(b): pure-math SELECT without reading any table does NOT unlock `answer`!
    sub_no_read = tmp_path / "no_read"
    s1 = _write_source(sub_no_read / "data", "t.csv", b"k,v\na,42\n", "SRC1")
    q1 = Question("q_nr", "c1", "t", "What is v?", "", ("SRC1",))
    code_nr, _, log_nr = _run_one(
        sub_no_read, fake, [s1], q1,
        _sql_reply({"action": "sql", "query": "SELECT 2 + 10 AS x"}),
        chat(reply("The value is 42.", [("E1", "42")])),
        sql_max_steps=1,
    )
    assert code_nr == 0
    ans_nr = next(e for e in log_nr if e["type"] == "answer")
    assert "max_steps" in ans_nr["counters"]["agent_stop"] and ans_nr["counters"]["agent_fallback"] == 1

    # Finding #10 + sql_think_first_turn_only: failed sibling source renders Unreadable (not Document),
    # and Turn 1 uses think=True while Turn 2 uses think=False!
    sub_t1 = tmp_path / "t1_think"
    s_ok = _write_source(sub_t1 / "data", "ok.csv", b"k,v\na,42\n", "S_OK")
    s_bad = _write_source(sub_t1 / "data", "bad.csv", b"k,v\nb,99\n", "S_BAD")
    q_t1 = Question("q_t1", "c1", "t", "What is v?", "", ("S_OK", "S_BAD"))
    orig_mat = SqlStore.materialize

    def _flaky_mat(self, src, **kw):
        if src.source_id == "S_BAD":
            raise OSError("corrupt")
        return orig_mat(self, src, **kw)

    monkeypatch.setattr(SqlStore, "materialize", _flaky_mat)
    code_t1, preds_t1, _ = _run_one(
        sub_t1, fake, [s_ok, s_bad], q_t1,
        _sql_reply({"action": "sql", "query": "SELECT v FROM ok"}),
        _sql_reply({"action": "answer", "text": "The value of v is 42."}),
        sql_think=True, sql_think_first_turn_only=True,
    )
    assert code_t1 == 0 and "42" in preds_t1["q_t1"]["answer"]
    chat_reqs = fake.bodies("/api/chat")[-2:]
    assert chat_reqs[0]["think"] is True and chat_reqs[1]["think"] is False
    assert "Unreadable (sql_materialize_error)" in chat_reqs[0]["messages"][1]["content"]
    assert "use_documents" not in chat_reqs[0]["messages"][1]["content"]


def test_r003_f1_literal_case_repair_f10_wide_row_cap_and_tables_shown_counter(tmp_path: Path, fake) -> None:
    from genai_skopje.packing import estimate_tokens, load_packing_settings
    from genai_skopje.sql.agent import _format_history, _norm_sql

    # F1: _norm_sql preserves case inside string literals so 'centar' -> 'Centar' is NOT flagged as duplicate!
    assert _norm_sql("SELECT  v  FROM t WHERE park = 'centar';") != _norm_sql("select v from t where park = 'Centar'")
    assert _norm_sql("SELECT  v  FROM t WHERE park = 'Centar';") == _norm_sql("select v from t where park = 'Centar'")

    # F10: single ultra-wide row (40 cols * 160 chars) is capped within max_tokens!
    packing = load_packing_settings()
    wide_cols = " | ".join(f"c{i}" for i in range(40))
    wide_row = " | ".join("x" * 160 for _ in range(40))
    hist = _format_history([("SELECT * FROM w", f"{wide_cols}\n{wide_row}")], 300, packing)
    assert estimate_tokens(hist, packing) <= 320

    # End-to-end F1 + sql_tables_shown counter: 0-row 'centar' repaired to 'Centar' succeeds without fallback!
    sub = tmp_path / "f1_e2e"
    s1 = _write_source(sub / "data", "parks.csv", b"park,area\nCentar,150\n", "S_P")
    q1 = Question("q_f1", "c1", "urban_greenery", "Area of Centar?", "", ("S_P",))
    code, preds, log = _run_one(
        sub, fake, [s1], q1,
        _sql_reply({"action": "sql", "query": "SELECT area FROM parks WHERE park = 'centar'"}),
        _sql_reply({"action": "sql", "query": "SELECT area FROM parks WHERE park = 'Centar'"}),
        _sql_reply({"action": "answer", "text": "The area of Centar is 150."}),
    )
    assert code == 0 and "150" in preds["q_f1"]["answer"]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["counters"]["agent_fallback"] == 0 and ans["counters"]["sql_tables_shown"] == 1


def test_r005_duplicate_error_targeted_repair_and_context_crs_end_to_end(tmp_path: Path, fake) -> None:
    # 1. Repeating a failing query once gets targeted `table(columns)` repair and succeeds without fallback!
    sub1 = tmp_path / "dup_err_fix"
    s1 = _write_source(sub1 / "data", "trees.csv", b"species,height_m\nOak,18\n", "S_TR")
    q1 = Question("q_fix", "c1", "urban_greenery", "Max height?", "", ("S_TR",))
    code1, preds1, log1 = _run_one(
        sub1, fake, [s1], q1,
        _sql_reply({"action": "sql", "query": "SELECT height FROM trees"}),
        _sql_reply({"action": "sql", "query": "SELECT height FROM trees"}),  # 1st repeat -> targeted column repair!
        _sql_reply({"action": "sql", "query": "SELECT MAX(height_m) FROM trees"}),
        _sql_reply({"action": "answer", "text": "The maximum height is 18 m."}),
    )
    assert code1 == 0 and "18" in preds1["q_fix"]["answer"]
    ans1 = next(e for e in log1 if e["type"] == "answer")
    assert ans1["counters"]["agent_fallback"] == 0 and ans1["counters"]["sql_calls"] == 2

    # 2. Context CRS ("Planar geometry uses EPSG:2154.") unlocks geom_area_m2 on SRID-less WKT and prompts CRS mention!
    sub2 = tmp_path / "ctx_crs"
    s2 = _write_source(
        sub2 / "data", "parcels.csv",
        b'id,wkt\n1,"POLYGON ((650000 6860000, 650050 6860000, 650050 6860040, 650000 6860040, 650000 6860000))"\n',
        "S_WKT",
    )
    q2 = Question(
        "q_crs", "c2", "urban_greenery", "What is the area of parcel 1?",
        "Planar geometry uses EPSG:2154 metres.", ("S_WKT",),
    )
    code2, preds2, log2 = _run_one(
        sub2, fake, [s2], q2,
        _sql_reply({"action": "sql", "query": "SELECT geom_area_m2 FROM parcels WHERE id = 1"}),
        _sql_reply({"action": "answer", "text": "The area of parcel 1 is 2,000 m² (computed using EPSG:2154)."}),
    )
    assert code2 == 0 and "EPSG:2154" in preds2["q_crs"]["answer"]
    last_prompt = fake.bodies("/api/chat")[-1]["messages"][1]["content"]
    assert "EPSG:2154" in last_prompt


def test_r006_agent_norm_sql_helper_view_hint_and_history_summary_branches(tmp_path: Path) -> None:
    import zipfile
    from genai_skopje.config import load_reader_settings
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.agent import (
        _build_error_repair_hint, _compact_turn_summary, _norm_sql, _trim_turn_block,
    )
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import SqlStore
    from genai_skopje.tools.config import load_tool_settings

    # 1. _norm_sql: quote at start/no prior space, escaped quotes ('it''s'), and unclosed quote
    assert _norm_sql("'it''s' = x") == "'it''s' = x"
    assert _norm_sql("SELECT 'unclosed") == "select 'unclosed"

    # 2. _trim_turn_block when query is huge but all >=3 result lines fit cleanly + _compact_turn_summary short brief
    packing = load_packing_settings()
    trimmed_all = _trim_turn_block(1, "SELECT " + "col, " * 60 + "1", "c\n1\n2", max_tokens=80, packing=packing)
    assert "... (shown" not in trimmed_all and trimmed_all.endswith("2")
    assert "-> ok" in _compact_turn_summary(1, "SELECT 1", "col\nok")
    assert _compact_turn_summary(1, "SELECT 1", "").endswith("-> ")

    # 3. _build_error_repair_hint with GTFS helper views (matched vs unmatched)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("trips.txt", "route_id,service_id,trip_id\nR1,S1,T1\n")
        zf.writestr("stop_times.txt", "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,08:00:00,08:00:00,ST1,1\n")
    s_gtfs = _write_source(tmp_path / "data", "gtfs.zip", zbuf.getvalue(), "S_G")
    with SqlStore(tmp_path / "data", load_reader_settings(), load_tool_settings(), None) as store:
        mg = store.materialize(s_gtfs)
        with SqlSession([("S1", mg)]) as sess:
            h_view = _build_error_repair_hint("SELECT bad FROM gtfs_trip_stops", sess)
            assert "gtfs_trip_stops(" in h_view
            h_other = _build_error_repair_hint("SELECT bad FROM unknown_tbl", sess)
            assert "trips(" in h_other


def test_r008_agent_includes_companion_document_excerpts_in_sql_prompt(tmp_path: Path, fake: FakeServer) -> None:
    sub = tmp_path / "comp_doc"
    s_csv = _write_source(sub / "data", "bus_rev.csv", b"group_name,rev_k\nMetro,100\n", "S_CSV")
    s_doc = _write_source(
        sub / "data", "bus_quality.txt",
        (
            "Overview of bus survey publication.\n\n"
            "Symbol [z] denotes not applicable and must not be treated as zero in operating revenue.\n"
        ).encode("utf-8"),
        "S_DOC",
    )
    q = Question("q_comp", "c1", "transport", "In operating revenue, does symbol [z] mean zero?", "", ("S_CSV", "S_DOC"))
    code, preds, log = _run_one(
        sub, fake, [s_csv, s_doc], q,
        _sql_reply({"action": "sql", "query": "SELECT group_name, rev_k FROM bus_rev"}),
        _sql_reply({"action": "answer", "text": "Symbol [z] means not applicable, not zero; Metro revenue is 100."}),
    )
    assert code == 0 and "not applicable" in preds["q_comp"]["answer"]
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "Companion document excerpts" in first_prompt
    assert "bus_quality.txt" in first_prompt
    assert "not applicable" in first_prompt
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 2  # Zero extra LLM calls!


def test_r008_agent_uses_companion_guide_and_retrieval_hits_for_schema_ranking(tmp_path: Path, fake: FakeServer) -> None:
    sub = tmp_path / "comp_rank"
    s_a = _write_source(sub / "data", "tab_a.csv", b"code,val\nX,10\n", "S_A")
    s_b = _write_source(sub / "data", "tab_b.csv", b"code,val\nY,20\n", "S_B")
    s_g = _write_source(
        sub / "data", "SourceGuide.txt",
        (
            "tab_a.csv: parking permit counts.\n"
            "tab_b.csv: municipal solar generation capacity in megawatts.\n"
        ).encode("utf-8"),
        "S_G",
    )
    q = Question(
        "q_crank", "c1", "buildings_energy", "What is municipal solar generation capacity?", "",
        ("S_A", "S_B", "S_G"),
    )
    code, preds, _ = _run_one(
        sub, fake, [s_a, s_b, s_g], q,
        _sql_reply({"action": "sql", "query": "SELECT val FROM tab_b"}),
        _sql_reply({"action": "answer", "text": "The solar generation capacity is 20."}),
        sql_schema_max_full_tables=1,
    )
    assert code == 0 and "20" in preds["q_crank"]["answer"]
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "Table tab_b " in first_prompt
    assert "Table tab_a " not in first_prompt
    assert "- tab_a (" in first_prompt


def test_r009_agent_applies_context_conventions_in_code_to_sql_results(tmp_path: Path, fake: FakeServer) -> None:
    sub = tmp_path / "r009_conv"
    s1 = _write_source(
        sub / "data", "parcels.csv",
        b'id,wkt\n1,"POLYGON ((650000 6860000, 650150 6860000, 650150 6860100, 650000 6860100, 650000 6860000))"\n',
        "S_P",
    )
    q = Question(
        "q_r009_c", "c1", "urban_greenery",
        "What is the area of parcel 1?",
        "Planar geometry uses EPSG:2154 metres. Express area in hectares (ha) and round to 2 decimal places.",
        ("S_P",),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, geom_area_m2 FROM parcels WHERE id = 1"}),
        _sql_reply({"action": "answer", "text": "The area of parcel 1 is 1.50 ha (using EPSG:2154)."}),
    )
    assert code == 0 and "1.50 ha" in preds["q_r009_c"]["answer"]
    # Verify Python code applied unit conversion (15000 m² -> 1.50 ha) directly onto the SQL result shown to model!
    second_prompt = fake.bodies("/api/chat")[1]["messages"][1]["content"]
    assert "1.50 ha" in second_prompt and "Conventions applied in code" in second_prompt


def test_r009_agent_multipart_per_part_answers_with_separate_evidence_and_unanswerable(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r009_mp"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\nRiver,85\n", "S_PK")
    q = Question(
        "q_r009_mp", "c1", "urban_greenery",
        "1) How many total trees are listed? 2) Which park has the most trees? 3) What is the annual maintenance cost?",
        "", ("S_PK",),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees) AS total_trees FROM parks"}),
        _sql_reply({"action": "part_answer", "part": 1, "status": "answered", "text": "There are 205 trees in total."}),
        _sql_reply({"action": "sql", "query": "SELECT _row, park, trees FROM parks ORDER BY trees DESC LIMIT 1"}),
        _sql_reply({
            "action": "answer",
            "parts": [
                {"part": 2, "status": "answered", "text": "Central has the most trees with 120."},
                {"part": 3, "status": "unanswerable", "text": "", "reason": "no maintenance cost data in sources"},
            ],
        }),
    )
    assert code == 0
    ans = preds["q_r009_mp"]["answer"]
    assert ans.index("205") < ans.index("Central")
    assert "cannot be determined from the provided sources" in ans.lower()
    assert "no maintenance cost data" in ans
    assert len(preds["q_r009_mp"]["evidence"]) >= 2
    for line in preds["q_r009_mp"]["evidence"]:
        assert evidence_problem(line, {"S_PK": s1}, sub / "data", run_settings().readers) is None


def test_r009_agent_yes_no_starts_with_yes_and_keeps_reason_separate(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r009_yn"
    s1 = _write_source(sub / "data", "energy.csv", b"plant,mwh\nNorth,410\nSouth,210\n", "S_EN")
    q = Question(
        "q_r009_yn", "c1", "buildings_energy",
        "Does total generation exceed 500 MWh, and why?",
        "", ("S_EN",),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(mwh) AS total_mwh FROM energy"}),
        _sql_reply({
            "action": "answer",
            "parts": [
                {"part": 1, "status": "answered", "text": "Yes, total generation is 620 MWh."},
                {"part": 2, "status": "answered", "text": "North alone generates 410 MWh and South adds 210 MWh."},
            ],
        }),
    )
    assert code == 0
    assert preds["q_r009_yn"]["answer"].startswith("Yes.")
    assert "North alone generates 410 MWh" in preds["q_r009_yn"]["answer"]


def test_r009_agent_budget_split_finalizes_funded_parts_and_marks_unfunded_unanswerable(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r009_bud"
    s1 = _write_source(sub / "data", "energy.csv", b"plant,mwh\nNorth,410\nSouth,210\n", "S_EN2")
    q = Question(
        "q_r009_b", "c1", "buildings_energy",
        "1) What is total MWh? 2) Which plant is largest?",
        "", ("S_EN2",),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(mwh) FROM energy"}),
        _sql_reply({"action": "part_answer", "part": 1, "status": "answered", "text": "Total is 620 MWh."}),
        max_calls_per_question=5, fallback_reserve_calls=3,
    )
    assert code == 0
    assert "620 MWh" in preds["q_r009_b"]["answer"]
    assert "cannot be determined from the provided sources" in preds["q_r009_b"]["answer"].lower()
    assert "budget exhausted" in preds["q_r009_b"]["answer"].lower()


def test_r009_agent_no_room_mid_multipart_preserves_recorded_part_and_marks_rest(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r009_noroom"
    s1 = _write_source(sub / "data", "energy.csv", b"plant,mwh\nNorth,410\nSouth,210\n", "S_EN3")
    q = Question(
        "q_r009_nr", "c1", "buildings_energy",
        "1) What is total MWh? 2) Which plant is largest?",
        "", ("S_EN3",),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(mwh) FROM energy"}),
        _sql_reply({"action": "part_answer", "part": 1, "status": "answered", "text": "Total is 620 MWh."}),
        max_calls_per_question=5, fallback_reserve_calls=3, sql_multipart_synthesis_calls=0,
    )
    assert code == 0
    assert "620 MWh" in preds["q_r009_nr"]["answer"]
    assert "budget exhausted" in preds["q_r009_nr"]["answer"].lower()


def test_r009_agent_final_plain_answer_binds_single_remaining_part_and_edition_links(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r009_bind"
    s1 = _write_source(sub / "data", "ed_2022.csv", b"plant,mwh\nOld,100\n", "S_E1")
    s2 = _write_source(sub / "data", "ed_2024.csv", b"plant,mwh\nNorth,410\nSouth,210\n", "S_E2")
    q = Question(
        "q_r009_bind", "c1", "buildings_energy",
        "1) What is total MWh? 2) Which plant is largest?",
        "Use edition 2024 for all calculations.", ("S_E1", "S_E2"),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1, s2], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(mwh) FROM ed_2024"}),
        _sql_reply({"action": "part_answer", "part": 1, "status": "answered", "text": "Total is 620 MWh."}),
        _sql_reply({"action": "sql", "query": "SELECT _row, plant FROM ed_2024 ORDER BY mwh DESC LIMIT 1"}),
        _sql_reply({"action": "answer", "text": "North is the largest plant."}),
        sql_schema_max_full_tables=1,
    )
    assert code == 0
    ans = preds["q_r009_bind"]["answer"]
    assert "620 MWh" in ans and "North is the largest plant." in ans
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "Table ed_2024 " in first_prompt


def test_r009_guard_multipart_schema_and_action_parser_reject_malformed_parts() -> None:
    from genai_skopje.answering.output import OutputError
    from genai_skopje.sql.agent import _parse_part_item, read_sql_action, sql_action_schema

    ao_schema = sql_action_schema(allow_documents=False, allow_answer=True, answer_only=True, multipart=True)
    assert "parts" in ao_schema["properties"] and ao_schema["required"] == ["action"]
    assert _parse_part_item("not-a-dict") is None
    assert _parse_part_item({"part": True, "status": "answered", "text": "x"}) is None
    assert _parse_part_item({"part": 0, "status": "answered", "text": "x"}) is None
    assert _parse_part_item({"part": 1, "status": "answered", "text": "   "}) is None

    with pytest.raises(OutputError, match="bad_part"):
        read_sql_action(
            json.dumps({"action": "part_answer", "part": 1, "status": "answered", "text": ""}),
            allow_documents=False, allow_answer=True, multipart=True,
        )

    parsed = read_sql_action(
        json.dumps({
            "action": "answer",
            "parts": [
                {"part": 0, "status": "answered", "text": "bad"},
                {"part": 1, "status": "answered", "text": "valid"},
            ],
        }),
        allow_documents=False, allow_answer=True, answer_only=True, multipart=True,
    )
    assert len(parsed.parts) == 1 and parsed.parts[0].text == "valid"


def test_r009_guard_multipart_final_plain_answer_with_multiple_missing_parts_marks_them_unanswerable(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r009_multi_miss"
    s1 = _write_source(sub / "data", "energy.csv", b"plant,mwh\nNorth,410\nSouth,210\n", "S_EN4")
    q = Question(
        "q_r009_mm", "c1", "buildings_energy",
        "1) What is total MWh? 2) Which plant is largest? 3) What is the average cost?",
        "", ("S_EN4",),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(mwh) FROM energy"}),
        _sql_reply({"action": "part_answer", "part": 1, "status": "answered", "text": "Total is 620 MWh."}),
        _sql_reply({"action": "answer", "text": "Summary without parts."}),
    )
    assert code == 0
    ans = preds["q_r009_mm"]["answer"]
    assert "620 MWh" in ans
    assert ans.lower().count("cannot be determined from the provided sources") == 2


# --- Round 010: document passages, verified document answers, exact locators, document conventions ---

def test_r010_agent_answers_pdf_value_directly_with_exact_page_line_locator(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf

    sub = tmp_path / "r010_pdf"
    s_csv = _write_source(sub / "data", "zones.csv", b"zone,trees\nNorth,40\n", "S_CSV")
    pdf_bytes = text_pdf([
        ["Administrative Cover Page 2024"],
        [
            "Municipal Green Canopy Table 2024",
            "Zone | Area (ha)",
            "Centar | 145.20",
            "Karpos | 88.50",
        ],
    ])
    s_pdf = _write_source(sub / "data", "canopy_2024.pdf", pdf_bytes, "S_PDF")
    q = Question("q_r010_pdf", "c1", "trees", "What is the canopy area of Centar in 2024?", "", ("S_CSV", "S_PDF"))

    code, preds, log = _run_one(
        sub, fake, [s_csv, s_pdf], q,
        _sql_reply({
            "action": "answer",
            "text": "The canopy area of Centar in 2024 is 145.20 ha.",
            "doc_citations": [{"label": "D1", "claim": "Centar canopy area is 145.20 ha"}],
        }),
    )
    assert code == 0
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "[D1]" in first_prompt and "canopy_2024.pdf" in first_prompt and "page 2" in first_prompt
    assert "145.20" in preds["q_r010_pdf"]["answer"]
    ev = preds["q_r010_pdf"]["evidence"]
    assert len(ev) == 1
    assert "canopy_2024.pdf, page 2, line 3" in ev[0]
    assert evidence_problem(ev[0], {"S_CSV": s_csv, "S_PDF": s_pdf}, sub / "data", run_settings().readers) is None
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 1 and ans["counters"]["agent_fallback"] == 0


def test_r010_agent_rejects_hallucinated_pdf_number_and_recovers_with_verified_value(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf

    sub = tmp_path / "r010_verify"
    s_csv = _write_source(sub / "data", "zones.csv", b"zone,trees\nNorth,40\n", "S_CSV")
    s_pdf = _write_source(
        sub / "data", "report.pdf",
        text_pdf([["Annual Tree Report 2024", "Total newly planted trees: 412."]]),
        "S_PDF",
    )
    q = Question("q_r010_ver", "c1", "trees", "How many newly planted trees were reported in 2024?", "", ("S_CSV", "S_PDF"))

    code, preds, log = _run_one(
        sub, fake, [s_csv, s_pdf], q,
        # Turn 1: model hallucinates 999 -> deterministic verifier blocks it before it can enter the answer!
        _sql_reply({
            "action": "answer",
            "text": "There were 999 newly planted trees in 2024.",
            "doc_citations": [{"label": "D1", "claim": "999 planted trees"}],
        }),
        # Turn 2: model sees unverified_doc_number feedback and copies verified 412 from D1!
        _sql_reply({
            "action": "answer",
            "text": "There were 412 newly planted trees in 2024.",
            "doc_citations": [{"label": "D1", "claim": "Total newly planted trees: 412"}],
        }),
    )
    assert code == 0
    second_prompt = fake.bodies("/api/chat")[1]["messages"][1]["content"]
    assert "unverified_doc_number" in second_prompt and "999" in second_prompt
    assert "412" in preds["q_r010_ver"]["answer"] and "999" not in preds["q_r010_ver"]["answer"]
    assert "report.pdf, page 1, line 2" in preds["q_r010_ver"]["evidence"][0]
    assert evidence_problem(
        preds["q_r010_ver"]["evidence"][0], {"S_CSV": s_csv, "S_PDF": s_pdf}, sub / "data", run_settings().readers,
    ) is None


def test_r010_agent_applies_document_conventions_to_sql_results_and_edition_linking(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010_conv"
    s_2022 = _write_source(sub / "data", "parks_2022.csv", b"park,status,area\nOld,active,5000\n", "S_22")
    s_2024 = _write_source(
        sub / "data", "parks_2024.csv",
        b"park,status,area\nCentral,active,25000\nTemp,draft,10000\n",
        "S_24",
    )
    s_doc = _write_source(
        sub / "data", "methodology.md",
        (
            "# Conventions\n"
            "Official edition: 2024. Table areas are measured in m², and must be reported in hectares (ha) "
            "rounded to 2 decimal places. Exclude records with status 'draft' from totals.\n"
        ).encode("utf-8"),
        "S_DOC",
    )
    q = Question("q_r010_conv", "c1", "trees", "What is the area of Central park?", "", ("S_22", "S_24", "S_DOC"))

    code, preds, _ = _run_one(
        sub, fake, [s_2022, s_2024, s_doc], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, park, status, area FROM parks_2024"}),
        _sql_reply({"action": "answer", "text": "Central park covers 2.50 ha (draft records excluded)."}),
        sql_schema_max_full_tables=1,
    )
    assert code == 0
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    second_prompt = fake.bodies("/api/chat")[1]["messages"][1]["content"]
    assert "Table parks_2024 " in first_prompt
    assert "2.50 ha" in second_prompt and "excluded 1 row" in second_prompt.lower()
    assert "Temp" not in second_prompt.split("Previous SQL turns:")[1]
    ev = preds["q_r010_conv"]["evidence"]
    assert any("parks_2024.csv" in ln for ln in ev)
    assert any("methodology.md" in ln for ln in ev)
    smap = {"S_22": s_2022, "S_24": s_2024, "S_DOC": s_doc}
    for ln in ev:
        assert evidence_problem(ln, smap, sub / "data", run_settings().readers) is None


def test_r010_agent_handles_damaged_and_scan_pdf_gracefully_alongside_tables(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf

    sub = tmp_path / "r010_badpdf"
    s_csv = _write_source(sub / "data", "trees.csv", b"park,n\nCentral,80\n", "S_CSV")
    s_bad = _write_source(sub / "data", "damaged.pdf", b"%PDF-1.7\ncorrupt\n%%EOF\n", "S_BAD")
    s_scan = _write_source(sub / "data", "scan.pdf", text_pdf([[]]), "S_SCAN")
    q = Question("q_r010_bad", "c1", "trees", "How many trees are in Central?", "", ("S_CSV", "S_BAD", "S_SCAN"))

    code, preds, _ = _run_one(
        sub, fake, [s_csv, s_bad, s_scan], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, n FROM trees WHERE park = 'Central'"}),
        _sql_reply({"action": "answer", "text": "Central park has 80 trees."}),
    )
    assert code == 0
    assert "80" in preds["q_r010_bad"]["answer"]


def test_r010_agent_multipart_combines_sql_part_and_verified_document_part(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf

    sub = tmp_path / "r010_mp"
    s_csv = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\nRiver,80\n", "S_CSV")
    s_pdf = _write_source(
        sub / "data", "policy.pdf",
        text_pdf([["Urban Forestry Policy", "Minimum target density is 150 trees per park."]]),
        "S_PDF",
    )
    q = Question(
        "q_r010_mp", "c1", "trees",
        "1) How many total trees are in the parks table? 2) What is the minimum target density in the policy PDF?",
        "", ("S_CSV", "S_PDF"),
    )

    code, preds, _ = _run_one(
        sub, fake, [s_csv, s_pdf], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees) AS total_trees FROM parks"}),
        _sql_reply({"action": "part_answer", "part": 1, "status": "answered", "text": "Total is 200 trees."}),
        _sql_reply({
            "action": "part_answer", "part": 2, "status": "answered",
            "text": "The minimum target density is 150 trees per park.",
            "doc_citations": [{"label": "D1", "claim": "Minimum target density is 150 trees per park"}],
        }),
    )
    assert code == 0
    ans = preds["q_r010_mp"]["answer"]
    assert "200" in ans and "150" in ans
    ev = preds["q_r010_mp"]["evidence"]
    assert any("parks.csv" in ln for ln in ev)
    assert any("policy.pdf, page 1, line 2" in ln for ln in ev)
    smap = {"S_CSV": s_csv, "S_PDF": s_pdf}
    for ln in ev:
        assert evidence_problem(ln, smap, sub / "data", run_settings().readers) is None


def test_r010_agent_pure_pdf_cyrillic_query_enriches_pack_and_narrows_page_line(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf

    sub = tmp_path / "r010_purepdf"
    s_pdf = _write_source(
        sub / "data", "canopy_report.pdf",
        text_pdf([
            ["Administrative Cover Page"],
            ["Green Cadastre 2024", "Total park povrsina is 412.5 ha."],
        ]),
        "S_PDF",
    )
    # Cyrillic query against Latin PDF: SQLite FTS5 gets 0 hits -> Round 010 BM25 rescues pack + narrows page 2 -> page 2, line 2!
    q = Question("q_r010_pp", "c1", "trees", "Колкава е вкупната површина на парковите?", "", ("S_PDF",))

    code, preds, log = _run_one(
        sub, fake, [s_pdf], q,
        chat(reply("Total park area in 2024 is 412.5 ha.", [("E1", "Total park povrsina is 412.5 ha.")])),
    )
    assert code == 0
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "412.5" in first_prompt
    assert "412.5" in preds["q_r010_pp"]["answer"]
    ev = preds["q_r010_pp"]["evidence"]
    assert len(ev) == 1
    assert "canopy_report.pdf, page 2, line 2" in ev[0]
    assert evidence_problem(ev[0], {"S_PDF": s_pdf}, sub / "data", run_settings().readers) is None
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 1 and ans["counters"]["route"] == ["pack"]


def test_r010_guard_unverified_doc_number_on_answer_only_turn_blocked_and_bad_doc_citations_ignored(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf
    from genai_skopje.sql.agent import read_sql_action, sql_action_schema

    sch = sql_action_schema(allow_documents=True, allow_answer=True, answer_only=True, has_doc_passages=True)
    assert "doc_citations" in sch["properties"]
    act = read_sql_action(
        json.dumps({
            "action": "answer",
            "text": "Value is 10.",
            "doc_citations": ["bad", {"label": ""}, {"label": "D1", "claim": "ok"}],
        }),
        allow_documents=True, allow_answer=True, answer_only=True, has_doc_passages=True,
    )
    assert len(act.doc_citations) == 1 and act.doc_citations[0].label == "D1"

    # Unverified number on answer_only (max_steps=1) cannot enter final answer -> falls back cleanly!
    sub = tmp_path / "r010_ao_block"
    s_csv = _write_source(sub / "data", "zones.csv", b"zone,n\nA,1\n", "S_CSV")
    s_pdf = _write_source(sub / "data", "doc.pdf", text_pdf([["Target value is 77."]]), "S_PDF")
    q = Question("q_r010_blk", "c1", "trees", "What is the target value in doc?", "", ("S_CSV", "S_PDF"))

    code, preds, log = _run_one(
        sub, fake, [s_csv, s_pdf], q,
        # Turn 1 (SQL): runs SQL
        _sql_reply({"action": "sql", "query": "SELECT zone, n FROM zones"}),
        # Turn 2 (answer_only since sql_max_steps=1): tries to emit unverified 999 citing D1 -> BLOCKED!
        _sql_reply({
            "action": "answer",
            "text": "The target value is 999.",
            "doc_citations": [{"label": "D1", "claim": "999"}],
        }),
        # Fallback pack call returns verified 77
        chat(reply("The target value is 77.", [("E1", "Target value is 77.")])),
        sql_max_steps=1,
    )
    assert code == 0
    assert "999" not in preds["q_r010_blk"]["answer"]
    assert "77" in preds["q_r010_blk"]["answer"]
    ans = next(e for e in log if e["type"] == "answer")
    assert "unverified_doc_number" in ans["counters"]["agent_stop"]


def test_r010_guard_multipart_doc_part_verification_rejects_and_recovers(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf

    # 1. part_answer with hallucinated number rejected -> recovers via answer.parts with per-part doc_citations
    sub = tmp_path / "r010_mp_rec"
    s_csv = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S_CSV")
    s_pdf = _write_source(sub / "data", "rules.pdf", text_pdf([["Target minimum is 150 trees."]]), "S_PDF")
    q = Question("q_mp_rec", "c1", "trees", "1) How many trees in parks? 2) What is target minimum in PDF?", "", ("S_CSV", "S_PDF"))

    code, preds, _ = _run_one(
        sub, fake, [s_csv, s_pdf], q,
        # Turn 1: part_answer with hallucinated 888 -> rejected!
        _sql_reply({
            "action": "part_answer", "part": 2, "status": "answered",
            "text": "Target is 888 trees.",
            "doc_citations": [{"label": "D1", "quote": "888 trees"}],
        }),
        # Turn 2: runs SQL for part 1
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees) FROM parks"}),
        # Turn 3: answer with parts where part 2 has hallucinated 777 -> rejected!
        _sql_reply({
            "action": "answer",
            "parts": [
                {"part": 1, "status": "answered", "text": "Parks has 120 trees."},
                {"part": 2, "status": "answered", "text": "Target is 777 trees.",
                 "doc_citations": [{"label": "D1", "claim": "777"}]},
            ],
        }),
        # Turn 4: corrected answer.parts with verified 150 -> accepted!
        _sql_reply({
            "action": "answer",
            "parts": [
                {"part": 1, "status": "answered", "text": "Parks has 120 trees."},
                {"part": 2, "status": "answered", "text": "Target minimum is 150 trees.",
                 "doc_citations": [{"label": "D1", "claim": "Target minimum is 150 trees"}]},
            ],
        }),
    )
    assert code == 0
    ans = preds["q_mp_rec"]["answer"]
    assert "120" in ans and "150" in ans and "888" not in ans and "777" not in ans

    # 2. On answer_only turn, unverified doc part in answer.parts becomes unanswerable (never emits fake number!)
    sub2 = tmp_path / "r010_mp_ao"
    s_csv2 = _write_source(sub2 / "data", "parks.csv", b"park,trees\nCentral,120\n", "S_CSV2")
    s_pdf2 = _write_source(sub2 / "data", "rules.pdf", text_pdf([["Target minimum is 150 trees."]]), "S_PDF2")
    q2 = Question("q_mp_ao", "c1", "trees", "1) How many trees in parks? 2) What is target minimum in PDF?", "", ("S_CSV2", "S_PDF2"))
    code2, preds2, _ = _run_one(
        sub2, fake, [s_csv2, s_pdf2], q2,
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees) FROM parks"}),
        _sql_reply({
            "action": "answer",
            "parts": [
                {"part": 1, "status": "answered", "text": "Parks has 120 trees."},
                {"part": 2, "status": "answered", "text": "Target is 999 trees.",
                 "doc_citations": [{"label": "D1", "claim": "999"}]},
            ],
        }),
        sql_max_steps=1, max_calls_per_question=6, fallback_reserve_calls=3,
        sql_multipart_min_calls_per_part=1, sql_multipart_max_calls_per_part=1, sql_multipart_synthesis_calls=1,
    )
    assert code2 == 0
    assert "999" not in preds2["q_mp_ao"]["answer"]
    assert "cannot be determined from the provided sources" in preds2["q_mp_ao"]["answer"].lower()


def test_r010_guard_doc_helpers_quote_fallback_pure_pack_enrichment_and_narrowing(tmp_path: Path) -> None:
    from dataclasses import replace
    from genai_skopje.locators import Line, Page, PageLine
    from genai_skopje.packing import Counts, Packed, load_packing_settings
    from genai_skopje.sql.agent import (
        _collect_sql_numbers,
        _doc_verify_detail,
        _enrich_packed_for_pure_docs,
        _merge_provenance,
        _narrow_pack_evidence,
        _parse_doc_citations,
    )
    from genai_skopje.sql.documents import DocumentPassage
    from genai_skopje.sql.engine import ProvenanceItem, SqlResult

    # _parse_doc_citations quote fallback & non-list
    assert _parse_doc_citations("bad") == ()
    cites = _parse_doc_citations([{"label": "D1", "quote": "Quoted text"}])
    assert len(cites) == 1 and cites[0].claim == "Quoted text"

    # _collect_sql_numbers with None, bool, int, float, str
    nums = _collect_sql_numbers(SqlResult(True, columns=("a", "b", "c", "d", "e"), rows=((None, True, 5, 2.5, "10.0 ha"),)))
    assert any(v == 5.0 for v, _, _ in nums) and any(v == 2.5 for v, _, _ in nums) and any(v == 10.0 for v, _, _ in nums)

    # _doc_verify_detail branches & _merge_provenance dedup
    assert "unknown" in _doc_verify_detail((), ("D9",))
    assert "missing" in _doc_verify_detail((), ())
    ev1 = ProvenanceItem("S1", Line(1), "a")
    assert len(_merge_provenance((ev1,), (ev1,))) == 1

    # _enrich_packed_for_pure_docs & _narrow_pack_evidence edge cases
    packing = load_packing_settings()
    s1 = _write_source(tmp_path / "data", "r.pdf", b"%PDF-1.7\n", "S1")
    empty_pack = Packed("q", None, "S1 = r.pdf\n", "", "", "", {}, (), Counts(0, 0, 0, 0, 0), 0, 0, (), {"S1": s1}, {}, frozenset())
    p_big = DocumentPassage("D1", "S1", "S1", "r.pdf", Page(1), "p1", "a\nb 42", "word " * 200, ((1, "a"), (2, "b 42")), 1.0)
    p_exact = DocumentPassage("D2", "S1", "S1", "r.pdf", PageLine(2, 1), "p2", "exact", "exact", ((1, "exact"),), 1.0)
    tight_packing = replace(packing, evidence_max_tokens=15)
    assert _enrich_packed_for_pure_docs(empty_pack, (p_big,), tight_packing).evidence_text == ""
    assert _enrich_packed_for_pure_docs(replace(empty_pack, evidence_text="already"), (p_exact,), packing).evidence_text == "already"

    assert _narrow_pack_evidence("ans", (), (p_big,), {"S1": s1}) == ()
    ev_in = (
        "bad-format-line",
        "S1 | r.pdf, page 9 | other page",
        "S1 | r.pdf, page 2, line 1 | already exact",
        "S1 | r.pdf, page 1 | value is 42",
    )
    ev_out = _narrow_pack_evidence("value is 42", ev_in, (p_big, p_exact), {"S1": s1})
    assert ev_out[0] == "bad-format-line"
    assert ev_out[1] == "S1 | r.pdf, page 9 | other page"
    assert ev_out[2] == "S1 | r.pdf, page 2, line 1 | already exact"
    assert "page 1, line 2" in ev_out[3]


# Round 010б (23.11.2026): thinking call cut by done_reason="length" retries without thinking and with non-thinking cap.

def test_r010b_sql_think_length_retries_without_thinking_and_logs_in_run_jsonl(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010b_fallback"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010b_fb", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        _sql_reply({"action": "sql", "query": "SELECT _row, trees FROM parks WHERE park = 'Central'"}),
        _sql_reply({"action": "answer", "text": "Central park has 120 trees."}),
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert len(bodies) == 3
    assert (bodies[0]["think"], bodies[0]["options"]["num_predict"]) == (True, 3072)
    assert (bodies[1]["think"], bodies[1]["options"]["num_predict"]) == (False, 1024)
    assert (bodies[2]["think"], bodies[2]["options"]["num_predict"]) == (False, 1024)
    assert preds["q_r010b_fb"]["answer"] == "Central park has 120 trees."
    call_stages = [(e["type"], e.get("stage")) for e in log if e["type"] in ("call_start", "call_finish")]
    assert call_stages == [
        ("call_start", "sql"), ("call_finish", "sql"),
        ("call_start", "sql_nothink"), ("call_finish", "sql_nothink"),
        ("call_start", "sql"), ("call_finish", "sql"),
    ]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 3 and ans["tokens"] == 3072 + 20 + 20
    assert ans["counters"]["think_length_fallbacks"] == 1
    assert ans["counters"]["agent_failures"] == ["length"]
    assert ans["counters"]["agent_repairs"] == 0


def test_r010b_sql_think_normal_stop_does_not_retry(tmp_path: Path, fake: FakeServer) -> None:
    sub = tmp_path / "r010b_stop"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010b_ok", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, trees FROM parks WHERE park = 'Central'"}),
        _sql_reply({"action": "answer", "text": "Central park has 120 trees."}),
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert [(b["think"], b["options"]["num_predict"]) for b in bodies] == [(True, 3072), (False, 1024)]
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", "sql"]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert ans["counters"]["agent_repairs"] == 0
    assert preds["q_r010b_ok"]["answer"] == "Central park has 120 trees."


def test_r010b_sql_nothink_length_keeps_existing_retry_behavior(tmp_path: Path, fake: FakeServer) -> None:
    sub = tmp_path / "r010b_nothink_len"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010b_nt", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut no think", eval_count=1024, done_reason="length"),
        _sql_reply({"action": "sql", "query": "SELECT _row, trees FROM parks WHERE park = 'Central'"}),
        _sql_reply({"action": "answer", "text": "Central park has 120 trees."}),
        sql_think=False,
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert [(b["think"], b["options"]["num_predict"]) for b in bodies] == [(False, 1024), (False, 1024), (False, 1024)]
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", "sql", "sql"]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert ans["counters"]["agent_failures"] == ["length"]
    assert preds["q_r010b_nt"]["answer"] == "Central park has 120 trees."


def test_r010b_sql_think_length_no_room_stops_without_retry(tmp_path: Path, fake: FakeServer) -> None:
    sub = tmp_path / "r010b_noroom"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010b_nr", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    # 4 calls total, 3 reserved for pack -> only 1 SQL call may go; after length, NO_ROOM stops without sending retry.
    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        chat(reply("Central park has 120 trees.")),
        max_calls_per_question=4, fallback_reserve_calls=3,
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert len(bodies) == 2
    assert (bodies[0]["think"], bodies[0]["options"]["num_predict"]) == (True, 3072)
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", None]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 2
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert ans["counters"]["agent_failures"] == ["length", "no_room"]
    assert ans["counters"]["agent_stop"] == ["no_room"]
    assert ans["counters"]["agent_fallback"] == 1
    assert "120" in preds["q_r010b_nr"]["answer"]


def test_r010b_sql_think_length_no_token_room_stops_without_retry(tmp_path: Path, fake: FakeServer) -> None:
    sub = tmp_path / "r010b_notokroom"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010b_ntr", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    # 12000 - 3072 (Turn 1) - 8801 (reserve) = 127 < min_call_tokens (128) -> NO_ROOM on fallback retry without call.
    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        chat(reply("Central park has 120 trees.")),
        fallback_reserve_tokens=8801,
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert len(bodies) == 2
    assert (bodies[0]["think"], bodies[0]["options"]["num_predict"]) == (True, 3072)
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", None]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 2 and ans["tokens"] <= 12_000
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert ans["counters"]["agent_failures"] == ["length", "no_room"]
    assert ans["counters"]["agent_stop"] == ["no_room"]
    assert "120" in preds["q_r010b_ntr"]["answer"]


def test_r010b_sql_think_length_fallback_false_preserves_old_behavior(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010b_off"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010b_off", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        _sql_reply({"action": "sql", "query": "SELECT _row, trees FROM parks WHERE park = 'Central'"}),
        _sql_reply({"action": "answer", "text": "Central park has 120 trees."}),
        sql_think_length_fallback=False,
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert [(b["think"], b["options"]["num_predict"]) for b in bodies] == [(True, 3072), (True, 3072), (False, 1024)]
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", "sql", "sql"]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert preds["q_r010b_off"]["answer"] == "Central park has 120 trees."


# --- Round 013 after the merge with round 010b (23.11.2026): an image's description reaches the SQL turn ---

def test_r013_agent_sees_an_image_description_as_a_document_passage_and_verifies_its_numbers(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from PIL import Image

    sub = tmp_path / "r013_image"
    description = "The plan shows a pond of 2.4 ha between two green areas."
    buffer = io.BytesIO()
    Image.new("RGB", (64, 32), (20, 140, 40)).save(buffer, "PNG")
    s_csv = _write_source(sub / "data", "zones.csv", b"zone,trees\nNorth,40\n", "S_CSV")
    s_img = _write_source(sub / "data", "plan.png", buffer.getvalue(), "S_IMG")
    q = Question("q_r013_img", "c1", "trees", "How large is the pond on the plan?", "", ("S_CSV", "S_IMG"))

    code, preds, log = _run_one(
        sub, fake, [s_csv, s_img], q,
        # The description of plan.png, before the SQL turns.
        chat(description, eval_count=20),
        # Turn 1: a number that is not in the description is blocked before it enters the answer.
        _sql_reply({
            "action": "answer",
            "text": "The pond covers 3.1 ha.",
            "doc_citations": [{"label": "D1", "claim": "a pond of 3.1 ha"}],
        }),
        # Turn 2: the number of the description verifies.
        _sql_reply({
            "action": "answer",
            "text": "The pond covers 2.4 ha.",
            "doc_citations": [{"label": "D1", "claim": "a pond of 2.4 ha"}],
        }),
        capable=True,
    )

    bodies = fake.bodies("/api/chat")
    first_sql = bodies[1]["messages"][1]["content"]
    assert "Document passages" in first_sql and "[D1]" in first_sql
    assert "plan.png, description" in first_sql and description in first_sql
    assert code == 0
    second_sql = bodies[2]["messages"][1]["content"]
    assert "unverified_doc_number" in second_sql and "3.1" in second_sql
    assert preds["q_r013_img"]["answer"] == "The pond covers 2.4 ha."
    assert [line.split(" | ")[:2] for line in preds["q_r013_img"]["evidence"]] == [["S_IMG", "plan.png, description"]]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["counters"]["vision_calls"] == 1 and ans["counters"]["agent_fallback"] == 0


# Round 010в (23.11.2026): fallback retry after cut thinking sends the clean original prompt and does not consume format_retries.

def test_r010c_think_length_fallback_sends_original_prompt_without_repair(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010c_clean"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010c_cln", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        _sql_reply({"action": "sql", "query": "SELECT _row, trees FROM parks WHERE park = 'Central'"}),
        _sql_reply({"action": "answer", "text": "Central park has 120 trees."}),
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert len(bodies) == 3
    assert (bodies[0]["think"], bodies[0]["options"]["num_predict"]) == (True, 3072)
    assert (bodies[1]["think"], bodies[1]["options"]["num_predict"]) == (False, 1024)
    # Clean retry sends the exact original user prompt without repair wrapper.
    assert bodies[1]["messages"][1]["content"] == bodies[0]["messages"][1]["content"]
    assert "Your previous reply could not be used" not in bodies[1]["messages"][1]["content"]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["counters"]["think_length_fallbacks"] == 1
    assert ans["counters"]["agent_repairs"] == 0
    assert preds["q_r010c_cln"]["answer"] == "Central park has 120 trees."


def test_r010c_think_length_fallback_gets_full_format_retries_on_bad_json(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010c_retries"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010c_ret", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        chat("not json at all", eval_count=30),
        _sql_reply({"action": "sql", "query": "SELECT _row, trees FROM parks WHERE park = 'Central'"}),
        _sql_reply({"action": "answer", "text": "Central park has 120 trees."}),
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert [(b["think"], b["options"]["num_predict"]) for b in bodies] == [
        (True, 3072), (False, 1024), (False, 1024), (False, 1024),
    ]
    orig_prompt = bodies[0]["messages"][1]["content"]
    assert bodies[1]["messages"][1]["content"] == orig_prompt
    assert bodies[2]["messages"][1]["content"] == load_prompts().fill("repair", prompt=orig_prompt)
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", "sql_nothink", "sql_nothink", "sql"]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 4
    assert ans["counters"]["think_length_fallbacks"] == 1
    assert ans["counters"]["agent_repairs"] == 1
    assert ans["counters"]["agent_failures"] == ["length", "not_json"]
    assert preds["q_r010c_ret"]["answer"] == "Central park has 120 trees."


def test_r010c_think_length_fallback_stops_after_format_retries_exhausted(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010c_exhaust"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010c_ex", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        chat("bad json 1", eval_count=20),
        chat("bad json 2", eval_count=20),
        chat(reply("Central park has 120 trees.")),
    )

    assert code == 0
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", "sql_nothink", "sql_nothink", None]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 4
    assert ans["counters"]["think_length_fallbacks"] == 1
    assert ans["counters"]["agent_repairs"] == 1
    assert ans["counters"]["agent_failures"] == ["length", "not_json", "not_json"]
    assert ans["counters"]["agent_stop"] == ["no_action"]
    assert ans["counters"]["agent_fallback"] == 1
    assert "120" in preds["q_r010c_ex"]["answer"]


def test_r010c_nothink_length_still_sends_repair_and_uses_format_retries(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010c_nt"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010c_nt", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut no think", eval_count=1024, done_reason="length"),
        chat("still bad json", eval_count=20),
        chat(reply("Central park has 120 trees.")),
        sql_think=False,
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    orig_prompt = bodies[0]["messages"][1]["content"]
    assert bodies[1]["messages"][1]["content"] == load_prompts().fill("repair", prompt=orig_prompt)
    # Without thinking, length consumes format_retries (only 2 SQL calls total before fallback to pack).
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", "sql", None]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert ans["counters"]["agent_repairs"] == 1
    assert ans["counters"]["agent_failures"] == ["length", "not_json"]
    assert ans["counters"]["agent_stop"] == ["no_action"]
    assert "120" in preds["q_r010c_nt"]["answer"]


def test_r010c_think_length_fallback_no_room_before_repair_stops_without_call(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010c_nr"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010c_nr", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    # 5 calls total, 3 reserved for pack -> 2 SQL calls fit (thinking cut + clean fallback), repair hits NO_ROOM.
    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        chat("bad json on clean fallback", eval_count=20),
        chat(reply("Central park has 120 trees.")),
        max_calls_per_question=5, fallback_reserve_calls=3,
    )

    assert code == 0
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", "sql_nothink", None]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["calls"] == 3
    assert ans["counters"]["think_length_fallbacks"] == 1
    assert ans["counters"]["agent_repairs"] == 0
    assert ans["counters"]["agent_failures"] == ["length", "not_json", "no_room"]
    assert ans["counters"]["agent_stop"] == ["no_room"]
    assert "120" in preds["q_r010c_nr"]["answer"]


def test_r010c_fallback_false_keeps_repair_prompt_and_format_retries_unchanged(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r010c_off"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r010c_off", "c1", "trees", "How many trees are in Central?", "", ("S1",))

    code, preds, log = _run_one(
        sub, fake, [s1], q,
        chat("cut thinking", eval_count=3072, done_reason="length"),
        chat("still bad json", eval_count=20),
        chat(reply("Central park has 120 trees.")),
        sql_think_length_fallback=False,
    )

    assert code == 0
    bodies = fake.bodies("/api/chat")
    orig_prompt = bodies[0]["messages"][1]["content"]
    assert (bodies[1]["think"], bodies[1]["options"]["num_predict"]) == (True, 3072)
    assert bodies[1]["messages"][1]["content"] == load_prompts().fill("repair", prompt=orig_prompt)
    assert [e.get("stage") for e in log if e["type"] == "call_start"] == ["sql", "sql", None]
    ans = next(e for e in log if e["type"] == "answer")
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert ans["counters"]["agent_repairs"] == 1
    assert ans["counters"]["agent_failures"] == ["length", "not_json"]
    assert ans["counters"]["agent_stop"] == ["no_action"]
    assert "120" in preds["q_r010c_off"]["answer"]


# Round 016: toggles sql_multipart and sql_doc_passages (false = exact pre-009 / pre-010 / 008b behavior).

def test_r016_toggle_sql_multipart_false_disables_decomposition_budget_split_and_ctx_conventions(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r016_mp_off"
    s1 = _write_source(
        sub / "data", "parcels.csv",
        b'id,wkt\n1,"POLYGON ((650000 6860000, 650150 6860000, 650150 6860100, 650000 6860100, 650000 6860000))"\n',
        "S_P",
    )
    q = Question(
        "q_r016_mpoff", "c1", "urban_greenery",
        "1) How many parcels are listed? 2) What is the area of parcel 1?",
        "Planar geometry uses EPSG:2154 metres. Express area in hectares (ha) and round to 2 decimal places.",
        ("S_P",),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, geom_area_m2 FROM parcels WHERE id = 1"}),
        _sql_reply({"action": "answer", "text": "There is 1 parcel with area 15000 m² (1.50 ha, EPSG:2154)."}),
        sql_multipart=False, sql_doc_passages=False, sql_think=False,
    )
    assert code == 0
    bodies = fake.bodies("/api/chat")
    p1 = bodies[0]["messages"][1]["content"]
    p2 = bodies[1]["messages"][1]["content"]
    assert "Required parts" not in p1
    assert "Conventions (enforced in code)" not in p1
    assert "Conventions applied in code" not in p2
    assert "1.50 ha" not in p2  # SQL result stays raw 15000.0 as in 008b
    assert "part_answer" not in bodies[1]["format"]["properties"]["action"]["enum"]
    assert "parts" not in bodies[1]["format"]["properties"]
    assert "1.50 ha" in preds["q_r016_mpoff"]["answer"]


def test_r016_toggle_sql_doc_passages_false_restores_pre_010_companion_excerpts_and_pure_doc_pack(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf

    sub = tmp_path / "r016_doc_off"
    s_csv = _write_source(sub / "data", "parks.csv", b"park,status,area\nCentral,active,25000\nTemp,draft,10000\n", "S_C")
    s_md = _write_source(
        sub / "data", "methodology.md",
        b"# Notes\nTable areas are measured in m2, reported in ha to 2 decimal places. Exclude status 'draft'.\n",
        "S_D",
    )
    q = Question("q_r016_doff", "c1", "trees", "What is the area of Central park?", "", ("S_C", "S_D"))
    code, preds, _ = _run_one(
        sub, fake, [s_csv, s_md], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, park, status, area FROM parks"}),
        _sql_reply({"action": "answer", "text": "Central park has area 25000."}),
        sql_multipart=False, sql_doc_passages=False, sql_think=False,
    )
    assert code == 0
    bodies = fake.bodies("/api/chat")
    p1 = bodies[0]["messages"][1]["content"]
    p2 = bodies[1]["messages"][1]["content"]
    assert "Companion document excerpts (non-SQL context):" in p1
    assert "doc_citations" not in p1
    assert "[D1]" not in p1
    assert bodies[0]["format"]["properties"]["action"]["enum"] == ["sql", "use_documents"]
    assert "doc_citations" not in bodies[0]["format"]["properties"]
    assert "Conventions applied in code" not in p2
    assert "Temp" in p2.split("Previous SQL turns:")[1]  # doc exclusions NOT applied when sql_doc_passages=False
    assert all("methodology.md" not in ln for ln in preds["q_r016_doff"]["evidence"])

    # Pure PDF with sql_doc_passages=False skips BM25 enrichment & locator narrowing (exact pre-010 behavior).
    sub2 = tmp_path / "r016_doc_off_pure"
    s_pdf = _write_source(
        sub2 / "data", "canopy_report.pdf",
        text_pdf([["Cover"], ["Green Cadastre 2024", "Total park povrsina is 412.5 ha."]]),
        "S_PDF",
    )
    q2 = Question("q_r016_pp", "c1", "trees", "Колкава е вкупната површина на парковите?", "", ("S_PDF",))
    code2, _, _ = _run_one(
        sub2, fake, [s_pdf], q2,
        chat(reply("Cannot determine from empty FTS pack.")),
        sql_multipart=False, sql_doc_passages=False, sql_think=False,
    )
    assert code2 == 0
    pure_prompt = fake.bodies("/api/chat")[-1]["messages"][1]["content"]
    assert "412.5" not in pure_prompt


def test_r016_both_toggles_false_matches_008b_answer_only_prompt_and_schema(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r016_ao"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S1")
    q = Question("q_r016_ao", "c1", "trees", "1) Count parks? 2) Count trees?", "", ("S1",))
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT COUNT(*), SUM(trees) FROM parks"}),
        _sql_reply({"action": "answer", "text": "There is 1 park with 120 trees."}),
        sql_max_steps=1, sql_multipart=False, sql_doc_passages=False, sql_think=False,
    )
    assert code == 0
    bodies = fake.bodies("/api/chat")
    ao_prompt = bodies[1]["messages"][1]["content"]
    ao_schema = bodies[1]["format"]
    assert "from the SQL results above." in ao_prompt
    assert "or cited document passages" not in ao_prompt
    assert ao_schema["required"] == ["action", "text"]
    assert set(ao_schema["properties"]) == {"action", "text"}
    assert "120" in preds["q_r016_ao"]["answer"]


def test_r016_009_turn1_sql_schema_hides_multipart_fields_and_partless_part_answer_recovers(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from genai_skopje.sql.agent import read_sql_action, sql_action_schema

    # Turn 1 (allow_answer=False): multipart schema must stay clean (no part/status/reason/parts bloat)
    t1_schema = sql_action_schema(allow_documents=False, allow_answer=False, multipart=True)
    assert t1_schema["properties"]["action"]["enum"] == ["sql"]
    assert set(t1_schema["properties"]) == {"action", "query", "text"}

    # 2B enum slip: part_answer without "part" but valid non-empty "text" recovers as answer instead of bad_part
    act = read_sql_action(
        json.dumps({"action": "part_answer", "text": "Total is 205 and Central is largest."}),
        allow_documents=False, allow_answer=True, multipart=True,
    )
    assert act.action == "answer" and "205" in act.text

    sub = tmp_path / "r016_mp_t1"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\nRiver,85\n", "S1")
    q = Question("q_r016_t1", "c1", "trees", "1) How many total trees? 2) Which park has the most?", "", ("S1",))
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees), MAX(trees) FROM parks"}),
        _sql_reply({"action": "answer", "text": "Total trees: 205; Central has the most with 120."}),
        sql_think=False,
    )
    assert code == 0
    t1_body = fake.bodies("/api/chat")[0]
    t1_prompt = t1_body["messages"][1]["content"]
    assert "part_answer" not in t1_prompt
    assert "budget=" not in t1_prompt
    assert "parts" not in t1_body["format"]["properties"]
    assert "205" in preds["q_r016_t1"]["answer"]


def test_r016_010_workbook_notes_stay_after_schema_sql_first_and_skip_distractor_workbook(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from packing.packingfixtures import xlsx

    # 1. CSV target + distractor workbook -> distractor Notes NOT injected, Turn 1 SQL-only!
    sub = tmp_path / "r016_wb_dist"
    s_csv = _write_source(sub / "data", "household_power.csv", b"date,global_active_power\n2009-01-01,2.5\n", "S_CSV")
    s_wb = _write_source(
        sub / "data", "uk_grid.xlsx",
        xlsx({
            "Supply": {1: ["Quarter", "GWh"], 2: ["Q1 2026", 500]},
            "Notes": {1: ["Note", "Text"], 2: ["1", "Active power figures for grid generation in 2009."]},
        }),
        "S_WB",
    )
    q = Question(
        "q_r016_dist", "c1", "buildings_energy",
        "What is the global_active_power in household_power for 2009-01-01?", "", ("S_CSV", "S_WB"),
    )
    code, preds, _ = _run_one(
        sub, fake, [s_csv, s_wb], q,
        _sql_reply({"action": "sql", "query": "SELECT global_active_power FROM household_power"}),
        _sql_reply({"action": "answer", "text": "The global_active_power on 2009-01-01 is 2.5."}),
        sql_think=False,
    )
    assert code == 0
    t1_body = fake.bodies("/api/chat")[0]
    assert "[D1]" not in t1_body["messages"][1]["content"]
    assert t1_body["format"]["properties"]["action"]["enum"] == ["sql"]

    # 2. Relevant workbook Notes -> shown AFTER SQL schema, Turn 1 still requires SQL first (allow_answer=False)!
    sub2 = tmp_path / "r016_wb_rel"
    s_wb2 = _write_source(
        sub2 / "data", "uk_grid.xlsx",
        xlsx({
            "Supply": {1: ["Quarter", "GWh"], 2: ["Q1 2026", "[x]"]},
            "Notes": {1: ["Note", "Text"], 2: ["1", "Symbol [x] means data not available for this quarter."]},
        }),
        "S_WB2",
    )
    q2 = Question("q_r016_rel", "c1", "buildings_energy", "What does [x] mean in Supply for Q1 2026?", "", ("S_WB2",))
    code2, preds2, _ = _run_one(
        sub2, fake, [s_wb2], q2,
        _sql_reply({"action": "sql", "query": "SELECT _row, quarter, gwh FROM supply"}),
        _sql_reply({
            "action": "answer",
            "text": "Symbol [x] means data not available for Q1 2026.",
            "doc_citations": [{"label": "D1", "claim": "Symbol [x] means data not available"}],
        }),
        sql_think=False,
    )
    assert code2 == 0
    t1_body2 = fake.bodies("/api/chat")[-2]
    t1_prompt2 = t1_body2["messages"][1]["content"]
    assert t1_body2["format"]["properties"]["action"]["enum"] == ["sql"]  # SQL-first on Turn 1!
    assert "[D1]" in t1_prompt2
    assert t1_prompt2.index("SQL schema and sample rows:") < t1_prompt2.index("[D1]")  # after schema!
    assert any("uk_grid.xlsx, Notes row 2" in ln for ln in preds2["q_r016_rel"]["evidence"])


def test_r016_010_doc_rejection_loop_locks_out_answer_and_unknown_doc_label_keeps_sql_answer(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from pdffixtures import text_pdf

    # 1. Two failed doc-only answers before SQL -> Turn 3 removes "answer" from enum so model MUST run SQL!
    sub = tmp_path / "r016_loop_guard"
    s_csv = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "S_CSV")
    s_pdf = _write_source(sub / "data", "report.pdf", text_pdf([["Park inventory report 2024: 80 oaks."]]), "S_PDF")
    q = Question("q_r016_lg", "c1", "trees", "How many trees are in Central park in 2024?", "", ("S_CSV", "S_PDF"))
    code, preds, _ = _run_one(
        sub, fake, [s_csv, s_pdf], q,
        _sql_reply({"action": "answer", "text": "There are 999 trees.", "doc_citations": [{"label": "D1"}]}),
        _sql_reply({"action": "answer", "text": "There are 888 trees.", "doc_citations": [{"label": "D1"}]}),
        _sql_reply({"action": "sql", "query": "SELECT _row, trees FROM parks WHERE park = 'Central'"}),
        # Turn 4: SQL succeeded + model attaches unknown D99 label alongside valid SQL number 120 -> kept!
        _sql_reply({
            "action": "answer",
            "text": "In 2024, Central park has 120 trees.",
            "doc_citations": [{"label": "D99", "claim": "extra"}],
        }),
        sql_think=False,
    )
    assert code == 0
    bodies = fake.bodies("/api/chat")
    assert "answer" not in bodies[2]["format"]["properties"]["action"]["enum"]  # locked out on Turn 3!
    assert "120" in preds["q_r016_lg"]["answer"]
    assert any("parks.csv" in ln for ln in preds["q_r016_lg"]["evidence"])


def test_r016_010_oversized_pdf_keeps_companion_excerpts_without_unlocking_turn1_answer(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r016_bigdoc"
    s_csv = _write_source(sub / "data", "roads.csv", b"dept,accidents\n06,100\n", "S_CSV")
    s_big = _write_source(
        sub / "data", "term_report.txt",
        ("EU-27 freight transport volume in 2019 was 3392 billion tonne-km. " + ("padding " * 120)).encode("utf-8"),
        "S_BIG",
    )
    q = Question("q_r016_big", "c1", "transport", "What was EU-27 freight transport volume in 2019?", "", ("S_CSV", "S_BIG"))
    code, preds, _ = _run_one(
        sub, fake, [s_csv, s_big], q,
        _sql_reply({"action": "use_documents"}),
        chat(reply("EU-27 freight volume in 2019 was 3392 billion tonne-km.", [("E1", "3392 billion tonne-km")])),
        sql_doc_max_text_chars=200, sql_think=False,
    )
    assert code == 0
    t1_body = fake.bodies("/api/chat")[0]
    t1_prompt = t1_body["messages"][1]["content"]
    assert t1_body["format"]["properties"]["action"]["enum"] == ["sql", "use_documents"]
    assert "term_report.txt" in t1_prompt and "3392" in t1_prompt
    assert "3392" in preds["q_r016_big"]["answer"]


def test_r016_009_multipart_guidance_keeps_turn1_clean_and_activates_on_turn2(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r016_mp_turn1_clean"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\nRiver,85\n", "S1")
    q = Question(
        "q_r016_t1c", "c1", "trees",
        "How many total trees are listed, and which park has the most?", "", ("S1",),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1], q,
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees) AS total FROM parks"}),
        _sql_reply({"action": "sql", "query": "SELECT park, trees FROM parks ORDER BY trees DESC LIMIT 1"}),
        _sql_reply({"action": "answer", "text": "Total trees: 205; Central has the most with 120."}),
        sql_think=False,
    )
    assert code == 0
    bodies = fake.bodies("/api/chat")
    t1_prompt = bodies[0]["messages"][1]["content"]
    t2_prompt = bodies[1]["messages"][1]["content"]
    # Turn 1 must stay clean (no P1:/P2: or Sub-questions scaffolding perturbing initial SQL)
    assert "Sub-questions to cover" not in t1_prompt
    assert "P1:" not in t1_prompt
    # Turn 2 (after first SQL result) shows clean natural checklist (1) ... (2) without P1: tags
    assert "(1)" in t2_prompt and "(2)" in t2_prompt
    assert "P1:" not in t2_prompt
    assert "205" in preds["q_r016_t1c"]["answer"]


def test_r016_010_guard_multipart_unknown_doc_label_ignored_when_sql_provenance_verified(
    tmp_path: Path, fake: FakeServer,
) -> None:
    sub = tmp_path / "r016_mp_unknown_doc"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\nRiver,85\n", "S1")
    s_doc = _write_source(sub / "data", "notes.txt", b"Park inventory covers Central and River zones.\n", "S_DOC")
    q = Question(
        "q_r016_mpd", "c1", "trees",
        "1) How many total trees? 2) Which park has the most?", "", ("S1", "S_DOC"),
    )
    code, preds, _ = _run_one(
        sub, fake, [s1, s_doc], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, park, trees FROM parks ORDER BY trees DESC"}),
        _sql_reply({
            "action": "part_answer", "part": 1, "status": "answered",
            "text": "Central has 120 trees and River has 85 trees.",
            "doc_citations": [{"label": "D99", "claim": "extra"}],
        }),
        _sql_reply({
            "action": "answer",
            "parts": [{
                "part": 2, "status": "answered", "text": "Central has the most with 120 trees.",
                "doc_citations": [{"label": "D98", "claim": "extra"}],
            }],
        }),
        sql_think=False,
    )
    assert code == 0
    assert "120" in preds["q_r016_mpd"]["answer"]
    assert any("parks.csv" in ln for ln in preds["q_r016_mpd"]["evidence"])


# Experiment 017: 014 (sql_think_force_close) on 016 + thinking-only sampling settings (017-c).

def _r017_think_cut_reply(thinking: str, *, eval_count: int = 3072, prompt_eval_count: int = 500):
    from model.fakeserver import Reply
    body = {
        "model": "m:1b",
        "message": {"role": "assistant", "content": "", "thinking": thinking},
        "done": True, "done_reason": "length",
        "eval_count": eval_count, "prompt_eval_count": prompt_eval_count,
    }
    return Reply(body)


def _r017_gen_reply(payload: dict | str, *, eval_count: int = 40, prompt_eval_count: int = 3580,
                    done_reason: str = "stop"):
    from model.fakeserver import Reply
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return Reply({
        "model": "m:1b", "response": text, "done": True, "done_reason": done_reason,
        "eval_count": eval_count, "prompt_eval_count": prompt_eval_count,
    })


def test_r017_force_close_true_uses_014_continuation_skips_010bc_and_applies_sampling_only_on_think(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from model.fakeserver import Reply
    sub = tmp_path / "r017_fc_on"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "SRC1")
    q = Question("q17_fc", "c1", "trees", "How many trees?", "", ("SRC1",))
    ready(
        fake,
        _r017_think_cut_reply("I should run SELECT SUM(trees) FROM parks"),
        _sql_reply({"action": "answer", "text": "There are 120 trees."}),
    )
    fake.on("/api/generate", Reply({"response": ""}),
            _r017_gen_reply({"action": "sql", "query": "SELECT SUM(trees) AS total FROM parks"}))
    st = run_settings(
        fake.url, agent=True, sql_agent=True, sql_think=True, sql_think_first_turn_only=True,
        sql_think_length_fallback=True, sql_think_force_close=True,
        sql_think_temperature=0.6, sql_think_top_p=0.95, sql_think_top_k=20,
    )
    inputs = RunInputs(sub / "data", sub / "cache", {"SRC1": s1}, st, load_prompts(), "a" * 40, "gpu", "plat")
    code = run_questions([q], inputs, ModelServer(st.model), sub / "run.jsonl",
                         sub / "predictions.json", io.StringIO(), sleep=lambda _s: None)
    assert code == 0
    assert check_run_log(sub / "run.jsonl") == []
    preds = json.loads((sub / "predictions.json").read_text(encoding="utf-8"))
    assert "120" in preds["q17_fc"]["answer"]
    # Turn 1 thinking call gets temperature/top_p/top_k + fixed seed
    chats = fake.bodies("/api/chat")
    assert len(chats) == 2
    assert chats[0]["think"] is True
    assert chats[0]["options"]["temperature"] == 0.6
    assert chats[0]["options"]["top_p"] == 0.95 and chats[0]["options"]["top_k"] == 20
    assert chats[0]["options"]["seed"] == 42
    # Turn 2 answer stays at temperature=0, no top_p/top_k, fixed seed
    assert chats[1]["think"] is False
    assert chats[1]["options"]["temperature"] == 0.0 and chats[1]["options"]["seed"] == 42
    assert "top_p" not in chats[1]["options"] and "top_k" not in chats[1]["options"]
    # 014 raw continuation (/api/generate) stays at temperature=0, no top_p/top_k, fixed seed
    gens = fake.bodies("/api/generate")
    assert len(gens) == 2 and gens[1]["raw"] is True
    assert "I should run SELECT SUM(trees) FROM parks" in gens[1]["prompt"]
    assert gens[1]["options"]["temperature"] == 0.0 and gens[1]["options"]["seed"] == 42
    assert "top_p" not in gens[1]["options"] and "top_k" not in gens[1]["options"]
    # 010b/010c length fallback was NOT used!
    log_lines = [json.loads(ln) for ln in (sub / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    stages = [e.get("stage") for e in log_lines if e.get("type") == "call_start"]
    assert stages == ["sql", "sql_close", "sql"]
    ans = next(e for e in log_lines if e["type"] == "answer")
    assert ans["counters"]["think_truncated"] == 1
    assert ans["counters"]["think_force_closed"] == 1
    assert ans["counters"]["think_force_close_ok"] == 1
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert ans["counters"]["agent_repairs"] == 0


def test_r017_force_close_bad_json_repairs_at_temp_zero_without_010bc_fallback(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from model.fakeserver import Reply
    sub = tmp_path / "r017_fc_bad"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "SRC1")
    q = Question("q17_fcb", "c1", "trees", "How many trees?", "", ("SRC1",))
    ready(
        fake,
        _r017_think_cut_reply("thinking about parks"),
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees) FROM parks"}),
        _sql_reply({"action": "answer", "text": "There are 120 trees."}),
    )
    fake.on("/api/generate", Reply({"response": ""}), _r017_gen_reply("not valid json"))
    st = run_settings(
        fake.url, agent=True, sql_agent=True, sql_think=True, sql_think_first_turn_only=True,
        sql_think_length_fallback=True, sql_think_force_close=True,
        sql_think_temperature=0.6, sql_think_top_p=0.95, sql_think_top_k=20,
    )
    inputs = RunInputs(sub / "data", sub / "cache", {"SRC1": s1}, st, load_prompts(), "a" * 40, "gpu", "plat")
    code = run_questions([q], inputs, ModelServer(st.model), sub / "run.jsonl",
                         sub / "predictions.json", io.StringIO(), sleep=lambda _s: None)
    assert code == 0 and check_run_log(sub / "run.jsonl") == []
    chats = fake.bodies("/api/chat")
    assert [c["think"] for c in chats] == [True, False, False]
    assert chats[0]["options"]["temperature"] == 0.6
    # Repair (chats[1]) and Turn 2 answer (chats[2]) stay at temp=0 without top_p/top_k
    for c in chats[1:]:
        assert c["options"]["temperature"] == 0.0 and c["options"]["seed"] == 42
        assert "top_p" not in c["options"] and "top_k" not in c["options"]
    log_lines = [json.loads(ln) for ln in (sub / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    ans = next(e for e in log_lines if e["type"] == "answer")
    assert ans["counters"]["think_force_closed"] == 1
    assert ans["counters"]["think_force_close_repairs"] == 1
    assert ans["counters"]["think_length_fallbacks"] == 0


def test_r017_force_close_false_keeps_016_behavior_and_sampling_only_on_think_call(
    tmp_path: Path, fake: FakeServer,
) -> None:
    # 1. sql_think_force_close=False + sql_think_length_fallback=True -> 010b/010c sql_nothink runs at temp=0!
    sub1 = tmp_path / "r017_fc_off"
    s1 = _write_source(sub1 / "data", "parks.csv", b"park,trees\nCentral,120\n", "SRC1")
    q1 = Question("q17_off", "c1", "trees", "How many trees?", "", ("SRC1",))
    code1, preds1, log1 = _run_one(
        sub1, fake, [s1], q1,
        _r017_think_cut_reply("thinking cut"),
        _sql_reply({"action": "sql", "query": "SELECT SUM(trees) FROM parks"}),
        _sql_reply({"action": "answer", "text": "There are 120 trees."}),
        sql_think=True, sql_think_first_turn_only=True, sql_think_force_close=False,
        sql_think_temperature=0.6, sql_think_top_p=0.95, sql_think_top_k=20,
    )
    assert code1 == 0 and "120" in preds1["q17_off"]["answer"]
    assert len(fake.bodies("/api/generate")) == 1  # only load(), NO 014 raw continuation
    chats1 = fake.bodies("/api/chat")
    assert chats1[0]["think"] is True and chats1[0]["options"]["temperature"] == 0.6
    assert chats1[0]["options"]["top_p"] == 0.95 and chats1[0]["options"]["top_k"] == 20
    # 010c sql_nothink retry (chats1[1]) and Turn 2 answer (chats1[2]) stay at temp=0, no top_p/top_k!
    for c in chats1[1:]:
        assert c["think"] is False and c["options"]["temperature"] == 0.0 and c["options"]["seed"] == 42
        assert "top_p" not in c["options"] and "top_k" not in c["options"]
    ans1 = next(e for e in log1 if e["type"] == "answer")
    assert ans1["counters"]["think_force_closed"] == 0
    assert ans1["counters"]["think_length_fallbacks"] == 1

    # 2. Default sampling (0.0, 0.0, 0) changes nothing; 016 toggles (sql_multipart/sql_doc_passages=False) preserved!
    fake2 = FakeServer()
    try:
        sub2 = tmp_path / "r017_def"
        s2 = _write_source(sub2 / "data", "parks.csv", b"park,trees\nCentral,120\n", "SRC1")
        q2 = Question("q17_def", "c1", "trees", "How many trees?", "", ("SRC1",))
        code2, preds2, _ = _run_one(
            sub2, fake2, [s2], q2,
            _sql_reply({"action": "sql", "query": "SELECT SUM(trees) FROM parks"}),
            _sql_reply({"action": "answer", "text": "There are 120 trees."}),
            sql_think=True, sql_think_first_turn_only=True,
            sql_multipart=False, sql_doc_passages=False,
        )
        assert code2 == 0 and "120" in preds2["q17_def"]["answer"]
        for c in fake2.bodies("/api/chat"):
            assert c["options"]["temperature"] == 0.0 and c["options"]["seed"] == 42
            assert "top_p" not in c["options"] and "top_k" not in c["options"]
    finally:
        fake2.close()

    # 3. Repair on Turn 1 (attempt > 0) stays at temp=0 even when sql_think_first_turn_only=False!
    fake3 = FakeServer()
    try:
        sub3 = tmp_path / "r017_rep"
        s3 = _write_source(sub3 / "data", "parks.csv", b"park,trees\nCentral,120\n", "SRC1")
        q3 = Question("q17_rep", "c1", "trees", "How many trees?", "", ("SRC1",))
        code3, _, _ = _run_one(
            sub3, fake3, [s3], q3,
            chat("not json"),
            _sql_reply({"action": "sql", "query": "SELECT SUM(trees) FROM parks"}),
            _sql_reply({"action": "answer", "text": "There are 120 trees."}),
            sql_think=True, sql_think_first_turn_only=False,
            sql_think_temperature=0.7, sql_think_top_p=0.9, sql_think_top_k=30,
        )
        assert code3 == 0
        c0, c1, c2 = fake3.bodies("/api/chat")
        assert c0["options"]["temperature"] == 0.7 and c0["options"]["top_p"] == 0.9 and c0["options"]["top_k"] == 30
        for c in (c1, c2):
            assert c["options"]["temperature"] == 0.0 and c["options"]["seed"] == 42
            assert "top_p" not in c["options"] and "top_k" not in c["options"]
    finally:
        fake3.close()


def test_r017_force_close_no_room_stops_cleanly_without_010bc_or_generate(
    tmp_path: Path, fake: FakeServer,
) -> None:
    from model.fakeserver import Reply
    sub = tmp_path / "r017_noroom"
    s1 = _write_source(sub / "data", "parks.csv", b"park,trees\nCentral,120\n", "SRC1")
    q = Question("q17_nr", "c1", "trees", "How many trees?", "", ("SRC1",))
    ready(
        fake,
        _r017_think_cut_reply("thinking cut", eval_count=500),
        chat(reply("There are 120 trees.")),
    )
    fake.on("/api/generate", Reply({"response": ""}), _r017_gen_reply({"action": "sql", "query": "SELECT 1"}))
    st = run_settings(
        fake.url, agent=True, sql_agent=True, sql_think=True, sql_think_force_close=True,
        sql_think_length_fallback=True, max_calls_per_question=4, fallback_reserve_calls=3,
    )
    inputs = RunInputs(sub / "data", sub / "cache", {"SRC1": s1}, st, load_prompts(), "a" * 40, "gpu", "plat")
    code = run_questions([q], inputs, ModelServer(st.model), sub / "run.jsonl",
                         sub / "predictions.json", io.StringIO(), sleep=lambda _s: None)
    assert code == 0 and check_run_log(sub / "run.jsonl") == []
    assert len(fake.bodies("/api/generate")) == 1
    log_lines = [json.loads(ln) for ln in (sub / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    ans = next(e for e in log_lines if e["type"] == "answer")
    assert ans["counters"]["think_truncated"] == 1
    assert ans["counters"]["think_force_closed"] == 0
    assert ans["counters"]["think_length_fallbacks"] == 0
    assert "no_room" in ans["counters"]["agent_stop"]
