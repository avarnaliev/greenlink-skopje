"""Deterministic data-shape notes and structured facts tests for Package D3 (decisions of 26.11.2026 & 27.11.2026)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.model.server import ModelServer
from genai_skopje.packing import estimate_tokens, load_packing_settings
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.schema import RenderedSchema, render_schema
from genai_skopje.sql.shape_notes import ShapeNotesConfig, ShapeNotesResult, build_shape_notes
from genai_skopje.sql.store import ColumnMeta, SourceSql, SqlStore, TableMeta, _write_meta
from genai_skopje.tools.config import load_tool_settings
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture
from packing.packingfixtures import xlsx


def _write_source(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel = f"sources/{name}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return Source(sid, rel, "test", name, "pub", "CC0", len(raw), sha)


def _sql_reply(payload: dict) -> dict:
    return chat(json.dumps(payload, ensure_ascii=False))


def _make_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, raw in members.items():
            zf.writestr(path, raw)
    return buf.getvalue()


def _run_one(
    tmp_path: Path, fake_srv: FakeServer, sources: list[Source], question: Question, *replies: dict,
    sub: str = "run", model_overrides: dict | None = None, **answering_overrides: object,
) -> tuple[int, dict, list[dict]]:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {s.source_id: s for s in sources}
    ready(fake_srv, *replies)
    settings = run_settings(fake_srv.url, model=model_overrides, agent=True, sql_agent=True, **answering_overrides)
    inputs = RunInputs(
        data_dir, tmp_path / f"cache_{sub}", manifest, settings, load_prompts(), "a" * 40, "gpu", "plat",
    )
    out = io.StringIO()
    code = run_questions(
        [question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
        out_dir / "predictions.json", out, sleep=lambda _s: None,
    )
    preds_path = out_dir / "predictions.json"
    preds = json.loads(preds_path.read_text(encoding="utf-8")) if preds_path.is_file() else {}
    log_lines = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    return code, preds, log_lines


def test_d31_rendered_schema_exposes_active_tables_and_columns_without_changing_text(tmp_path: Path) -> None:
    empty_default = RenderedSchema("(none)", 1, 0)
    assert empty_default.active_tables == ()
    assert empty_default.active_columns == ()

    packing = load_packing_settings()
    with SqlSession([]) as empty_sess:
        empty_ren = render_schema(empty_sess, "count rows", packing, max_tokens=500, sample_rows=2)
        assert empty_ren == RenderedSchema("(none)", 1, 0, 0, frozenset(), (), ())

    data_dir = tmp_path / "data"
    s_parks = _write_source(
        data_dir,
        "parks.csv",
        b"park_id,park_name,area_ha,district\nP1,Central,12.5,North\nP2,River,8.0,South\n",
        "SRC_P",
    )
    s_trees = _write_source(
        data_dir,
        "trees.csv",
        b"tree_id,species,height_m\nT1,Oak,14.2\nT2,Pine,11.0\n",
        "SRC_T",
    )
    gtfs_raw = _make_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,5A,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\n",
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,ST1,1\nT1,08:15:00,08:15:00,ST2,2\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,0,0,20260301,20260331\n"
        ),
    })
    s_gtfs = _write_source(data_dir, "transit_gtfs.zip", gtfs_raw, "SRC_G")
    store = SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache")
    mat_p = store.materialize(s_parks)
    mat_t = store.materialize(s_trees)
    mat_g = store.materialize(s_gtfs)

    with SqlSession([("S1", mat_p), ("S2", mat_t)]) as sess:
        full_ren = render_schema(sess, "What is the area_ha of Central park?", packing, max_tokens=2000, sample_rows=2)
        assert full_ren.active_tables == ("parks", "trees")
        col_map = dict(full_ren.active_columns)
        assert set(col_map) == {"parks", "trees"}
        assert "_row" not in col_map["parks"]
        assert {"park_id", "park_name", "area_ha"} <= set(col_map["parks"])

        cut_ren = render_schema(
            sess, "What is the area_ha of Central park?", packing,
            max_tokens=2000, sample_rows=2, schema_max_full_tables=1,
        )
        assert cut_ren.shown == 1
        assert cut_ren.active_tables == ("parks",)
        assert dict(cut_ren.active_columns) == {"parks": col_map["parks"]}

    with SqlSession([("S1", mat_g), ("S2", mat_p)], gtfs_trips_view=True) as g_sess:
        g_ren = render_schema(
            g_sess, "How many trips run on route 5A?", packing,
            max_tokens=2500, sample_rows=2, gtfs_views_first=True,
        )
        assert "parks" in g_ren.active_tables
        assert {"trips", "stop_times", "calendar"} <= set(g_ren.active_tables)
        g_cols = dict(g_ren.active_columns)
        assert {"trip_id", "service_id", "route_id"} <= set(g_cols["trips"])


def test_d31_guard_sql_shape_notes_false_matches_baseline_and_skips_builder(
    tmp_path: Path, fake: FakeServer, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    import inspect
    import genai_skopje.sql.agent as sql_agent_mod
    import genai_skopje.sql.shape_notes as shape_notes_mod
    from genai_skopje.budget import check_run_log

    # Lexicon rule: zero hardcoded word/cue frozensets or tuples of English/multilingual words in shape_notes.py.
    mod_tree = ast.parse(inspect.getsource(shape_notes_mod))
    top_frozensets = [
        t.id for node in mod_tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(t, ast.Name) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name) and node.value.func.id == "frozenset"
    ]
    assert top_frozensets == []

    data_dir = tmp_path / "data"
    s_tbl = _write_source(
        data_dir,
        "parks.csv",
        b"park_id,park_name,area_ha\nP1,Meadow,12.5\nP2,Grove,7.0\n",
        "SRC_TBL",
    )
    s_doc = _write_source(
        data_dir,
        "notes.txt",
        b"Companion context: Meadow park measurements were audited in June 2026.\n",
        "SRC_DOC",
    )
    q = Question("q_d31", "c1", "parks", "What is the area_ha of Meadow park?", "", ("SRC_TBL", "SRC_DOC"))

    def _forbidden_build(*_args: object, **_kwargs: object) -> ShapeNotesResult:
        raise AssertionError("build_shape_notes must not be called when sql_shape_notes=False")

    monkeypatch.setattr(sql_agent_mod, "build_shape_notes", _forbidden_build)
    code_off, preds_off, log_off = _run_one(
        tmp_path, fake, [s_tbl, s_doc], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, area_ha FROM parks WHERE park_name = 'Meadow'"}),
        _sql_reply({"action": "answer", "text": "The area_ha of Meadow park is 12.5."}),
        sub="d31_off",
        sql_shape_notes=False,
    )
    assert code_off == 0
    assert check_run_log(tmp_path / "d31_off" / "run.jsonl") == []
    assert "12.5" in preds_off["q_d31"]["answer"]
    bodies_off = list(fake.bodies("/api/chat")[:2])
    prompt_off = bodies_off[0]["messages"][1]["content"]
    assert "Data shape:" not in prompt_off
    ans_off = next(e for e in log_off if e["type"] == "answer")
    schema_hash_off = ans_off["hashes"]["schema"]
    assert "shape_notes_enabled" not in ans_off["counters"]
    assert "shape_notes_tokens" not in ans_off["counters"]

    assert "len(res_attach)" not in inspect.getsource(sql_agent_mod)

    # Exact byte-for-byte C6 baseline comparison (both with and without doc passages) bypassing _attach_shape_notes:
    monkeypatch.setattr(
        sql_agent_mod, "_attach_shape_notes", lambda _s, _q, sc, _a, _p, room: (sc.text, room, 0),
    )
    code_c6, _, _ = _run_one(
        tmp_path, fake, [s_tbl, s_doc], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, area_ha FROM parks WHERE park_name = 'Meadow'"}),
        _sql_reply({"action": "answer", "text": "The area_ha of Meadow park is 12.5."}),
        sub="d31_c6_ref",
        sql_shape_notes=False,
    )
    assert code_c6 == 0
    bodies_c6 = list(fake.bodies("/api/chat")[-2:])
    assert bodies_off == bodies_c6

    # Also verify exact C6 prompt identity when sql_doc_passages=False (pure SQL schema_for_prompt = schema.text).
    q_nodoc = Question("q_d31_nd", "c1", "parks", "What is the area_ha of Meadow park?", "", ("SRC_TBL",))
    monkeypatch.undo()
    monkeypatch.setattr(sql_agent_mod, "build_shape_notes", _forbidden_build)
    code_nd_off, _, _ = _run_one(
        tmp_path, fake, [s_tbl], q_nodoc,
        _sql_reply({"action": "sql", "query": "SELECT _row, area_ha FROM parks WHERE park_name = 'Meadow'"}),
        _sql_reply({"action": "answer", "text": "The area_ha of Meadow park is 12.5."}),
        sub="d31_nd_off",
        sql_shape_notes=False,
        sql_doc_passages=False,
    )
    assert code_nd_off == 0
    bodies_nd_off = list(fake.bodies("/api/chat")[-2:])
    monkeypatch.setattr(
        sql_agent_mod, "_attach_shape_notes", lambda _s, _q, sc, _a, _p, room: (sc.text, room, 0),
    )
    code_nd_c6, _, _ = _run_one(
        tmp_path, fake, [s_tbl], q_nodoc,
        _sql_reply({"action": "sql", "query": "SELECT _row, area_ha FROM parks WHERE park_name = 'Meadow'"}),
        _sql_reply({"action": "answer", "text": "The area_ha of Meadow park is 12.5."}),
        sub="d31_nd_c6",
        sql_shape_notes=False,
        sql_doc_passages=False,
    )
    assert code_nd_c6 == 0
    assert bodies_nd_off == list(fake.bodies("/api/chat")[-2:])
    monkeypatch.undo()

    recorded_cfgs: list[ShapeNotesConfig] = []

    def _stub_build(
        session: SqlSession, question: str, active_tables: object = None, **kwargs: object,
    ) -> ShapeNotesResult:
        cfg = kwargs.get("cfg")
        assert isinstance(cfg, ShapeNotesConfig)
        recorded_cfgs.append(cfg)
        if cfg.max_tokens <= 0 or cfg.max_chars <= 0:
            return ShapeNotesResult("", 0, False, (), ())
        note = "Data shape:\n- parks (2 rows): 1 row per park_id."
        tok = estimate_tokens(note, load_packing_settings())
        if tok > cfg.max_tokens:
            return ShapeNotesResult("", 0, True, (), ())
        return ShapeNotesResult(note, tok, False, (), ())

    monkeypatch.setattr(sql_agent_mod, "build_shape_notes", _stub_build)
    code_on, preds_on, log_on = _run_one(
        tmp_path, fake, [s_tbl, s_doc], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, area_ha FROM parks WHERE park_name = 'Meadow'"}),
        _sql_reply({"action": "answer", "text": "The area_ha of Meadow park is 12.5."}),
        sub="d31_on",
        sql_shape_notes=True,
        sql_shape_notes_max_tokens=350,
        sql_shape_notes_max_queries=42,
    )
    assert code_on == 0
    assert check_run_log(tmp_path / "d31_on" / "run.jsonl") == []
    assert "12.5" in preds_on["q_d31"]["answer"]
    assert len(recorded_cfgs) == 1
    assert recorded_cfgs[0].max_tokens == 350
    assert recorded_cfgs[0].max_queries == 42
    prompt_on = fake.bodies("/api/chat")[-2]["messages"][1]["content"]
    assert "Data shape:\n- parks (2 rows): 1 row per park_id." in prompt_on
    # Shape notes appear BEFORE document passages and run.hashes['schema'] stays identical to baseline schema.text hash.
    assert prompt_on.index("Data shape:") < prompt_on.index("Companion document excerpts")
    ans_on = next(e for e in log_on if e["type"] == "answer")
    assert ans_on["hashes"]["schema"] == schema_hash_off
    assert ans_on["counters"]["shape_notes_enabled"] == 1
    assert ans_on["counters"]["shape_notes_tokens"] > 0

    # Tight num_ctx clamps eff_shape_tokens to remaining room so num_ctx is never exceeded.
    recorded_cfgs.clear()
    code_tight, _, log_tight = _run_one(
        tmp_path, fake, [s_tbl, s_doc], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, area_ha FROM parks WHERE park_name = 'Meadow'"}),
        _sql_reply({"action": "answer", "text": "The area_ha of Meadow park is 12.5."}),
        sub="d31_tight",
        model_overrides={"num_ctx": 3300},
        sql_think=False,
        sql_shape_notes=True,
        sql_shape_notes_max_tokens=400,
    )
    assert code_tight == 0
    assert len(recorded_cfgs) == 1
    assert recorded_cfgs[0].max_tokens == 0
    prompt_tight = fake.bodies("/api/chat")[-2]["messages"][1]["content"]
    assert "Data shape:" not in prompt_tight
    ans_tight = next(e for e in log_tight if e["type"] == "answer")
    assert ans_tight["counters"]["shape_notes_enabled"] == 1
    assert ans_tight["counters"]["shape_notes_tokens"] == 0


def test_d31_build_shape_notes_empty_and_zero_budget_scaffold() -> None:
    with SqlSession([]) as sess:
        res = build_shape_notes(sess, "How many parks?", cfg=ShapeNotesConfig())
        assert res == ShapeNotesResult("", 0, False, (), ())
        assert res.to_dict() == {"truncated": False, "gtfs": [], "tables": []}


def _session_from_sources(tmp_path: Path, files: dict[str, bytes], *, sub: str = "s") -> tuple[SqlSession, SqlStore]:
    data_dir = tmp_path / f"data_{sub}"
    sources: list[Source] = []
    for idx, (name, raw) in enumerate(files.items(), start=1):
        sources.append(_write_source(data_dir, name, raw, f"SRC_{sub}_{idx}"))
    store = SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / f"cache_{sub}")
    tabular = [(f"S{idx}", store.materialize(src)) for idx, src in enumerate(sources, start=1)]
    return SqlSession(tabular), store


def test_d32_row_grain_and_many_to_one_positive_and_negative(tmp_path: Path) -> None:
    # Positive: unique row keys (feature_id, reference) + repeated parent tree_preservation_order; plus composite key.
    zones_csv = (
        b"feature_id,reference,tree_preservation_order,zone_name\n"
        b"F1,REF-1,TPO-10,North Grove\n"
        b"F2,REF-2,TPO-10,North Edge\n"
        b"F3,REF-3,TPO-20,River Walk\n"
        b"F4,REF-4,TPO-20,River Bank\n"
        b"F5,REF-5,TPO-30,Hill Crest\n"
        b"F6,REF-6,TPO-30,Hill Slope\n"
    )
    readings_csv = (
        b"date,time,kw\n"
        b"2026-03-01,00:00:00,1.2\n"
        b"2026-03-01,00:01:00,1.4\n"
        b"2026-03-02,00:00:00,1.1\n"
        b"2026-03-02,00:01:00,1.3\n"
    )
    sess, _ = _session_from_sources(tmp_path, {"zones.csv": zones_csv, "readings.csv": readings_csv}, sub="d32_pos")
    with sess:
        res = build_shape_notes(sess, "How many tree preservation orders exist?")
        d = res.to_dict()
        by_tbl = {t["table"]: t for t in d["tables"]}
        z = by_tbl["zones"]
        assert z["unique_key_cols"] == ["feature_id", "reference"]
        assert "feature_id" in z["row_is"] and "reference" in z["row_is"]
        assert z["unique_keys_verified"] is True
        assert z["many_to_one_keys"] == [{"column": "tree_preservation_order", "distinct_count": 3, "verified": True}]
        assert "`tree_preservation_order` has 3 distinct non-null values" in res.text

        r = by_tbl["readings"]
        assert r["unique_key_cols"] == ["date", "time"]
        assert r["row_is"] == "1 row per (date, time)"

    # Negative 1: parent-like ID is 100% unique; Negative 2: parent-like ID is constant (1 value);
    # Negative 3: table has no unique row key at all.
    uniq_csv = (
        b"feature_id,order_id,area_m2\n"
        b"F1,ORD-1,100\nF2,ORD-2,200\nF3,ORD-3,300\nF4,ORD-4,400\n"
    )
    const_csv = (
        b"feature_id,order_id,area_m2\n"
        b"F1,ORD-1,100\nF2,ORD-1,200\nF3,ORD-1,300\nF4,ORD-1,400\n"
    )
    nokey_csv = (
        b"order_id,note\n"
        b"ORD-1,alpha\nORD-1,alpha\nORD-2,beta\nORD-2,beta\n"
    )
    sess_neg, _ = _session_from_sources(
        tmp_path, {"uniq.csv": uniq_csv, "const_tbl.csv": const_csv, "nokey.csv": nokey_csv}, sub="d32_neg",
    )
    with sess_neg:
        res_neg = build_shape_notes(sess_neg, "Count orders")
        for tbl_d in res_neg.to_dict()["tables"]:
            assert tbl_d["many_to_one_keys"] == []
        assert "distinct non-null values" not in res_neg.text


def test_d32_block_subtables_and_verified_summary_rows_and_columns_note1_note2(tmp_path: Path) -> None:
    import sqlite3

    # Positive _block (>= 2 distinct blocks in a real multi-block .xlsx sheet) + verified 'Yhteensä' per _block.
    blocks_xlsx = xlsx({
        "energy_blocks": {
            1: ["City", "gwh_2022", "gwh_2023"],
            2: ["District heating", 120.0, 115.0],
            3: ["Electricity", 80.0, 85.0],
            4: ["Transport", 50.0, 45.0],
            5: ["Yhteensä", 250.0, 245.0],
            7: ["Sector", "gwh_2022", "gwh_2023"],
            8: ["Industry", 60.0, 55.0],
            9: ["Households", 110.0, 105.0],
            10: ["Services", 80.0, 85.0],
            11: ["Yhteensä", 250.0, 245.0],
        },
    })
    # Negative _block: table HAS column `_block`, but with only 1 distinct value -> must NOT emit _block filter warning.
    one_blk_db = tmp_path / "one_blk.sqlite"
    with sqlite3.connect(one_blk_db) as c_blk:
        c_blk.execute(
            "CREATE TABLE single_block (_row INTEGER, _block TEXT, sector TEXT, gwh_2022 REAL, gwh_2023 REAL)"
        )
        c_blk.executemany(
            "INSERT INTO single_block VALUES (?, ?, ?, ?, ?)",
            [
                (1, "OnlyOne", "Heating", 10.0, 12.0),
                (2, "OnlyOne", "Cooling", 5.0, 6.0),
                (3, "OnlyOne", "Gas", 3.0, 4.0),
            ],
        )
        c_blk.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        c_blk.execute("INSERT INTO _sql_source VALUES (0)")
        c_blk.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        one_meta = TableMeta(
            "single_block", "single_block", "sheet_row", 3,
            (
                ColumnMeta("_row", "INTEGER", "_row"),
                ColumnMeta("_block", "TEXT", "_block"),
                ColumnMeta("sector", "TEXT", "sector"),
                ColumnMeta("gwh_2022", "REAL", "gwh_2022"),
                ColumnMeta("gwh_2023", "REAL", "gwh_2023"),
            ),
            sheet_name="single_block",
        )
        _write_meta(c_blk, one_meta)
    one_src_sql = SourceSql("SRC_ONE", "one.xlsx", "xlsx", one_blk_db, (one_meta,), False)

    sess_tmp, store_b = _session_from_sources(tmp_path, {"energy_blocks.xlsx": blocks_xlsx}, sub="d32_blk")
    sess_tmp.close() if hasattr(sess_tmp, "close") else None
    mat_eb = store_b.materialize(
        Source("SRC_d32_blk_1", "sources/energy_blocks.xlsx", "test", "energy_blocks.xlsx", "pub", "CC0",
               len(blocks_xlsx), hashlib.sha256(blocks_xlsx).hexdigest())
    )
    with SqlSession([("S1", mat_eb), ("S2", one_src_sql)]) as sess_b:
        res_b = build_shape_notes(sess_b, "What was total energy use in 2023?")
        by_b = {t["table"]: t for t in res_b.to_dict()["tables"]}
        eb = by_b["energy_blocks"]
        assert eb["blocks_verified"] is True
        assert len(eb["block_values"]) == 2
        assert eb["total_rows"] == [{
            "column": "row_label",
            "values": ["Yhteensä"],
            "group_by": "_block",
            "verified_sum": True,
            "verified": True,
        }]
        assert "2 sub-tables in `_block`" in res_b.text
        assert "`row_label` = 'Yhteensä' equals the sum of the other rows per `_block`" in res_b.text
        assert "exclude" not in res_b.text.lower()

        sb = by_b["single_block"]
        assert sb["blocks_verified"] is False
        assert sb["block_values"] == []
        assert sb["total_rows"] == []
        for line in res_b.text.splitlines():
            if line.startswith("- single_block"):
                assert "`_block`" not in line and "WHERE _block" not in line

    # Positive table-level verified summary row + verified summary column + hierarchical unverified summary row.
    ops_csv = (
        b"region,public_ops,supported_ops,commercial_ops,total\n"
        b"North,10,20,30,60\n"
        b"South,15,25,40,80\n"
        b"West,5,10,15,30\n"
        b"Total,30,55,85,170\n"
    )
    hier_csv = (
        b"sector,kt_2021,kt_2022\n"
        b"Road,40,38\n"
        b"Rail,10,11\n"
        b"Transport(total),50,49\n"
        b"Industry,70,68\n"
        b"Total,120,117\n"
    )
    plain_csv = (
        b"category,val_a,val_b,val_c\n"
        b"Small,10,20,99\n"
        b"Hall,15,25,42\n"
        b"Wall,12,18,77\n"
    )
    sess_t, _ = _session_from_sources(
        tmp_path, {"bus_ops.csv": ops_csv, "emissions_hier.csv": hier_csv, "plain.csv": plain_csv}, sub="d32_tot",
    )
    with sess_t:
        res_t = build_shape_notes(sess_t, "What is the total across regions and sectors?")
        by_t = {t["table"]: t for t in res_t.to_dict()["tables"]}

        ops = by_t["bus_ops"]
        assert ops["total_rows"] == [{
            "column": "region",
            "values": ["Total"],
            "group_by": "",
            "verified_sum": True,
            "verified": True,
        }]
        assert ops["total_columns"] == [{
            "column": "total",
            "components": ["public_ops", "supported_ops", "commercial_ops"],
            "verified_sum": True,
            "verified": True,
        }]
        assert "`region` = 'Total' equals the sum of the other rows" in res_t.text
        assert "`total` equals `public_ops + supported_ops + commercial_ops`" in res_t.text

        hier = by_t["emissions_hier"]
        assert hier["total_rows"] == [{
            "column": "sector",
            "values": ["Transport(total)", "Total"],
            "group_by": "",
            "verified_sum": True,
            "verified": True,
        }]
        assert "`sector` rows ('Transport(total)', 'Total') equal the sums" in res_t.text
        assert "exclude" not in res_t.text.lower()

        pl = by_t["plain"]
        assert pl["total_rows"] == []
        assert pl["total_columns"] == []


def test_d33_text_null_markers_and_suffixes_positive_and_negative(tmp_path: Path) -> None:
    power_csv = (
        b"reading_id,kw_active,voltage,clean_kw,station_name,route_short_name,mostly_missing\n"
        b"R1,1.25,240.1,1.2,Alpha,13A,?\n"
        b"R2,1.40,239.8,1.5,Beta,49,?\n"
        b"R3,?,241.0,1.8,Gamma,D,?\n"
        b"R4,1.10,?,2.0,Delta,U2,10\n"
        b"R5,1.35,240.5,2.1,Epsilon,5B,12\n"
        b"R6,1.50,238.9,2.2,Zeta,7C,?\n"
        b"R7,1.60,240.2,2.3,Eta,8A,15\n"
        b"R8,1.45,239.5,2.4,Theta,9D,?\n"
        b"R9,1.30,240.0,2.5,Iota,10E,?\n"
        b"R10,?,240.7,2.6,Kappa,11F,?\n"
    )
    suffix_csv = (
        b"row_id,tons_col,conc_col\n"
        b"S1,\"16400 ,\",25\xc2\xb5g/m3\n"
        b"S2,\"8200 ,\",18\xc2\xb5g/m3\n"
        b"S3,950,30\xc2\xb5g/m3\n"
        b"S4,\"4100 ,\",22\xc2\xb5g/m3\n"
    )
    sess, _ = _session_from_sources(
        tmp_path, {"power.csv": power_csv, "air_sfx.csv": suffix_csv}, sub="d33_txt",
    )
    with sess:
        res = build_shape_notes(sess, "What is the average kw_active and tons_col?")
        by_tbl = {t["table"]: t for t in res.to_dict()["tables"]}

        pw = by_tbl["power"]
        nm_by_col = {m["column"]: m for m in pw["null_markers"]}
        assert set(nm_by_col) == {"kw_active", "voltage"}
        assert nm_by_col["kw_active"] == {
            "column": "kw_active",
            "sql_type": "TEXT",
            "markers": ["?"],
            "affected_rows": 2,
            "numeric_castable": True,
            "from_markers_table": False,
            "documented_in_source": False,
            "verified": True,
        }
        assert nm_by_col["voltage"]["affected_rows"] == 1
        assert "'?'" in res.text and "numeric" in res.text
        for clean_c in ("clean_kw", "station_name", "route_short_name", "mostly_missing"):
            assert clean_c not in nm_by_col

        sfx = by_tbl["air_sfx"]
        sfx_by_col = {m["column"]: m for m in sfx["null_markers"]}
        assert {"tons_col", "conc_col"} <= set(sfx_by_col)
        assert sfx_by_col["tons_col"]["numeric_castable"] is False
        assert sfx_by_col["conc_col"]["numeric_castable"] is False
        assert "unit/punctuation suffixes" in res.text


def test_d33_numeric_sentinels_markers_table_and_active_end_date_positive_and_negative(tmp_path: Path) -> None:
    sensors_csv = (
        b"sensor_id,pm25,count_cars,visibility_m,lon,lat,temp_c,normal_pos\n"
        b"S1,12.0,10,500,-1.0,51.5,-4.5,8500\n"
        b"S2,15.5,25,800,-0.5,51.6,-1.0,9200\n"
        b"S3,9.0,18,650,-0.2,51.7,2.0,9999\n"
        b"S4,18.2,30,700,-99.0,51.8,5.5,10400\n"
        b"S5,-9999.0,-1,99999,0.1,51.9,8.0,9100\n"
    )
    wb_markers = xlsx({
        "bus_ops": {
            1: ["region", "public_ops", "commercial_ops"],
            2: ["North", 120, 300],
            3: ["South", "[z]", 250],
            4: ["West", 80, "[x]"],
            5: ["East", 95, 210],
        },
        "clean_sheet": {
            1: ["region", "public_ops"],
            2: ["North", 120],
            3: ["South", 140],
            4: ["West", 80],
        },
    })
    zones_active = (
        b"zone_id,start_date,end_date\n"
        b"Z1,2020-01-10,\n"
        b"Z2,2021-03-15,\n"
        b"Z3,2022-06-01,\n"
        b"Z4,2023-02-20,\n"
        b"Z5,2019-11-05,2024-01-01\n"
    )
    zones_closed = (
        b"zone_id,start_date,end_date\n"
        b"Z1,2020-01-10,2022-01-10\n"
        b"Z2,2021-03-15,2023-03-15\n"
        b"Z3,2022-06-01,2024-06-01\n"
        b"Z4,2023-02-20,2025-02-20\n"
        b"Z5,2019-11-05,\n"
    )
    zones_nostart = (
        b"zone_id,end_date\n"
        b"Z1,\nZ2,\nZ3,\nZ4,\nZ5,\n"
    )
    sess, _ = _session_from_sources(
        tmp_path,
        {
            "sensors.csv": sensors_csv,
            "ops.xlsx": wb_markers,
            "zones_active.csv": zones_active,
            "zones_closed.csv": zones_closed,
            "zones_nostart.csv": zones_nostart,
        },
        sub="d33_num",
    )
    with sess:
        res = build_shape_notes(
            sess, "Average pm25, bus_ops, and active zones",
            cfg=ShapeNotesConfig(max_tables=8, max_lines=24, max_chars=4000, max_tokens=1200),
        )
        by_tbl = {t["table"]: t for t in res.to_dict()["tables"]}

        sn = by_tbl["sensors"]
        sn_cols = {m["column"]: m for m in sn["null_markers"]}
        assert set(sn_cols) == {"pm25", "count_cars", "visibility_m"}
        assert sn_cols["pm25"]["markers"] == ["-9999"]
        assert sn_cols["pm25"]["documented_in_source"] is False
        assert sn_cols["pm25"]["verified"] is True
        assert sn_cols["count_cars"]["markers"] == ["-1"]
        assert sn_cols["visibility_m"]["markers"] == ["99999"]
        for safe_col in ("lon", "lat", "temp_c", "normal_pos"):
            assert safe_col not in sn_cols

        bo = by_tbl["bus_ops"]
        bo_cols = {m["column"]: m for m in bo["null_markers"]}
        assert set(bo_cols) == {"public_ops", "commercial_ops"}
        assert bo_cols["public_ops"]["from_markers_table"] is True
        assert bo_cols["public_ops"]["documented_in_source"] is True
        assert bo_cols["public_ops"]["verified"] is True
        assert bo_cols["public_ops"]["markers"] == ["[z]"]
        assert bo_cols["commercial_ops"]["markers"] == ["[x]"]
        assert "[z]" in res.text and "[x]" in res.text

        assert by_tbl["clean_sheet"]["null_markers"] == []

        za = by_tbl["zones_active"]
        assert za["nullable_active_end_cols"] == [
            {"column": "end_date", "null_count": 4, "row_count": 5, "verified": True}
        ]
        assert "4/5" in res.text and "`end_date` >= `start_date`" in res.text

        assert by_tbl["zones_closed"]["nullable_active_end_cols"] == []
        assert by_tbl["zones_nostart"]["nullable_active_end_cols"] == []
        for ln in res.text.splitlines():
            if ln.startswith("- zones_closed") or ln.startswith("- zones_nostart"):
                assert "is NULL in" not in ln


def test_d34_date_formats_lexical_order_iso_companion_and_split_dates(tmp_path: Path) -> None:
    dmy_unpad_csv = (
        b"date,time,kw\n"
        b"1/1/2007,00:00:00,1.2\n"
        b"14/1/2007,00:01:00,1.4\n"
        b"2/2/2007,00:02:00,1.1\n"
    )
    mixed_dates_csv = (
        b"rec_id,iso_d,iso_ts,int_d,dmy_dt,mdy_d,dot_d,ambig_d,fy_col\n"
        b"K1,2026-06-23,2026-06-23 14:30:00,20261205,24/01/1973 00:00:00,04/20/2024,24.01.2024,04/05/2024,2019/20\n"
        b"K2,2026-06-24,2026-06-24 09:15:00,20261206,15/06/1980 12:30:00,05/25/2024,15.02.2024,06/07/2024,2020/21\n"
        b"K3,2026-06-25,2026-06-25 18:00:00,20261207,03/11/1995 08:00:00,06/15/2024,03.03.2024,08/09/2024,2021/22\n"
    )
    safe_only_csv = (
        b"rec_id,iso_d,int_d\n"
        b"K1,2026-06-23,20261205\n"
        b"K2,2026-06-24,20261206\n"
        b"K3,2026-06-25,20261207\n"
    )
    with_iso_csv = (
        b"rec_id,start_date,start_date_iso\n"
        b"K1,24/01/1973,1973-01-24\n"
        b"K2,15/06/1980,1980-06-15\n"
        b"K3,03/11/1995,1995-11-03\n"
    )
    split_csv = (
        b"acc_id,an,mois,jour,severity\n"
        b"A1,2023,1,15,2\n"
        b"A2,2023,6,28,1\n"
        b"A3,2024,11,3,3\n"
    )
    sess, _ = _session_from_sources(
        tmp_path,
        {
            "dmy_unpad.csv": dmy_unpad_csv,
            "mixed_dates.csv": mixed_dates_csv,
            "safe_only.csv": safe_only_csv,
            "with_iso.csv": with_iso_csv,
            "split_dates.csv": split_csv,
        },
        sub="d34_dt",
    )
    with sess:
        res_safe = build_shape_notes(sess, "Filter safe_only by date", active_tables=("safe_only",))
        safe_tbl = res_safe.to_dict()["tables"][0]
        safe_df = {d["column"]: d for d in safe_tbl["date_formats"]}
        assert safe_df["iso_d"]["pattern"] == "ISO_DATE" and safe_df["iso_d"]["lexical_order_safe"] is True
        assert safe_df["int_d"]["pattern"] == "INT_YYYYMMDD" and safe_df["int_d"]["lexical_order_safe"] is True
        assert safe_df["iso_d"]["iso_column"] == ""
        assert "invalid" not in res_safe.text.lower()
        assert "_iso" not in res_safe.text

        res_unpad = build_shape_notes(sess, "Filter dmy_unpad on 1/1/2007", active_tables=("dmy_unpad",))
        unpad_tbl = res_unpad.to_dict()["tables"][0]
        unpad_df = {d["column"]: d for d in unpad_tbl["date_formats"]}
        assert unpad_df["date"]["pattern"] == "DMY_SLASH_NO_PAD"
        assert unpad_df["date"]["lexical_order_safe"] is False
        assert unpad_df["date"]["iso_column"] == ""
        assert unpad_df["time"]["sec_column"] == "time_sec"
        assert "all 3 non-empty rows match D/M/YYYY (0 with leading zero" in res_unpad.text
        assert "_iso" not in res_unpad.text
        assert "24:00:00" not in res_unpad.text

        res_all = build_shape_notes(
            sess, "Check dates across tables",
            cfg=ShapeNotesConfig(max_tables=8, max_lines=32, max_chars=5000, max_tokens=1500),
        )
        by_tbl = {t["table"]: t for t in res_all.to_dict()["tables"]}
        md_df = {d["column"]: d for d in by_tbl["mixed_dates"]["date_formats"]}
        assert md_df["iso_d"]["pattern"] == "ISO_DATE"
        assert md_df["iso_ts"]["pattern"] == "ISO_TIMESTAMP"
        assert md_df["int_d"]["pattern"] == "INT_YYYYMMDD"
        assert md_df["dmy_dt"]["pattern"] == "DMY_DATETIME" and md_df["dmy_dt"]["lexical_order_safe"] is False
        assert md_df["mdy_d"]["pattern"] == "MDY_SLASH" and md_df["mdy_d"]["lexical_order_safe"] is False
        assert md_df["dot_d"]["pattern"] == "DMY_DOT" and md_df["dot_d"]["lexical_order_safe"] is False
        assert md_df["ambig_d"]["pattern"] == "AMBIGUOUS_SLASH" and md_df["ambig_d"]["lexical_order_safe"] is False
        assert md_df["fy_col"]["pattern"] == "FISCAL_OR_RANGE_YEAR" and md_df["fy_col"]["lexical_order_safe"] is True

        wi_df = {d["column"]: d for d in by_tbl["with_iso"]["date_formats"]}
        assert wi_df["start_date"]["iso_column"] == "start_date_iso"
        assert "start_date_iso" in res_all.text

        assert by_tbl["split_dates"]["split_date_cols"] == [["an", "mois", "jour"]]
        assert "(an, mois, jour)" in res_all.text


def test_d34_percentage_scales_eav_units_and_spatial_crs_positive_and_negative(tmp_path: Path) -> None:
    pct_pos_csv = (
        b"district,share_pct,share_frac\n"
        b"North,12.5,0.125\n"
        b"South,45.0,0.450\n"
        b"West,88.2,0.882\n"
    )
    pct_neg_csv = (
        b"item_id,share_binary_pct,change_pct\n"
        b"I1,0,-15.0\n"
        b"I2,1,20.0\n"
        b"I3,0,140.0\n"
        b"I4,1,5.0\n"
    )
    eav_units_csv = (
        b"region,metric_units,val\n"
        b"North,Bus distance (Thousand miles),120.5\n"
        b"North,Punctuality (%),89.2\n"
        b"North,Cost per trip (Pence),145.0\n"
        b"South,Bus distance (Thousand miles),98.0\n"
        b"South,Punctuality (%),91.4\n"
        b"South,Cost per trip (Pence),132.0\n"
    )
    gj_27700 = json.dumps({
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:27700"}},
        "features": [{
            "type": "Feature",
            "properties": {"zone_id": "Z1"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[530000, 180000], [530100, 180000], [530100, 180100], [530000, 180000]]],
            },
        }],
    }).encode("utf-8")
    gj_4326 = json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"zone_id": "W1"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[21.42, 41.99], [21.43, 41.99], [21.43, 42.00], [21.42, 42.00], [21.42, 41.99]]],
            },
        }],
    }).encode("utf-8")
    bare_wkt_csv = (
        b"plot_id,wkt\n"
        b"P1,\"POLYGON ((530000 180000, 530030 180000, 530030 180020, 530000 180020, 530000 180000))\"\n"
    )

    data_dir = tmp_path / "data_d34_u"
    sources = [
        _write_source(data_dir, "pct_pos.csv", pct_pos_csv, "SRC_U1"),
        _write_source(data_dir, "pct_neg.csv", pct_neg_csv, "SRC_U2"),
        _write_source(data_dir, "eav_units.csv", eav_units_csv, "SRC_U3"),
        _write_source(data_dir, "zones_bng.geojson", gj_27700, "SRC_U4"),
        _write_source(data_dir, "zones_wgs.geojson", gj_4326, "SRC_U5"),
        _write_source(data_dir, "bare_plots.csv", bare_wkt_csv, "SRC_U6"),
    ]
    store = SqlStore(
        data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache_d34_u", spatial_geom=True,
    )
    tabular = [(f"S{i}", store.materialize(s)) for i, s in enumerate(sources, start=1)]

    with SqlSession(tabular, spatial_functions=True) as sess:
        res_neg = build_shape_notes(sess, "Check pct_neg", active_tables=("pct_neg",))
        neg_units = res_neg.to_dict()["tables"][0]["units"]
        assert all(u.get("scale", "") == "" for u in neg_units)
        assert "multiply by 100" not in res_neg.text

        res = build_shape_notes(
            sess, "Check scales, units, and CRS",
            cfg=ShapeNotesConfig(max_tables=8, max_lines=32, max_chars=5000, max_tokens=1500),
        )
        by_tbl = {t["table"]: t for t in res.to_dict()["tables"]}

        pp_u = {u["column"]: u for u in by_tbl["pct_pos"]["units"]}
        assert pp_u["share_pct"]["scale"] == "0_100"
        assert pp_u["share_frac"]["scale"] == "0_1"
        assert "`share_pct` [%] has non-null values in [12.5, 88.2]" in res.text
        assert "`share_frac` has non-null values in [0.125, 0.882] (100 * `share_frac` matches `share_pct`)" in res.text

        eu_u = by_tbl["eav_units"]["units"]
        assert any(
            u.get("row_unit_map") == {
                "Bus distance (Thousand miles)": "Thousand miles",
                "Punctuality (%)": "%",
                "Cost per trip (Pence)": "Pence",
            }
            for u in eu_u
        )
        assert "Thousand miles" in res.text and "Pence" in res.text

        zb = by_tbl["zones_bng"]
        assert zb["crs"] == "EPSG:27700"
        assert zb["bare_projected_geom_cols"] == []

        zw = by_tbl["zones_wgs"]
        assert zw["crs"] == "EPSG:4326"
        zw_u = {u["column"]: u for u in zw["units"]}
        assert zw_u["geom_area_m2"]["unit"] == "m2"
        assert "10000" in res.text

        bp = by_tbl["bare_plots"]
        assert bp["bare_projected_geom_cols"] == ["wkt"]
        assert "wkt" in res.text and "SRID" in res.text


def test_d35_gtfs_all_clauses_positive_and_negative_note2(tmp_path: Path) -> None:
    import sqlite3

    # Positive GTFS feed: multi-day calendar ranges + single-day row, calendar_dates +/- exceptions,
    # populated route_short_name, 2 direction_id values, and >= 24:00:00 stop_times with *_sec.
    gtfs_pos = _make_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\nR2,U2,1\n",
        "trips.txt": (
            b"route_id,service_id,trip_id,direction_id\n"
            b"R1,WKD,T1,0\nR1,WKD,T2,1\nR2,SAT,T3,0\nR2,ONE,T4,1\n"
        ),
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,S1,1\nT1,08:20:00,08:20:00,S2,2\n"
            b"T2,23:55:00,23:55:00,S2,1\nT2,25:09:00,25:09:00,S1,2\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"ONE,0,0,0,0,0,1,0,20261205,20261205\n"
            b"WKD,1,1,1,1,1,0,0,20260202,20261212\n"
            b"SAT,0,0,0,0,0,1,0,20260202,20261212\n"
        ),
        "calendar_dates.txt": (
            b"service_id,date,exception_type\n"
            b"WKD,20260501,2\nSAT,20260502,2\nONE,20260601,1\n"
        ),
    })
    sess_pos, _ = _session_from_sources(tmp_path, {"feed_pos.zip": gtfs_pos}, sub="d35_gpos")
    with sess_pos:
        res_pos = build_shape_notes(
            sess_pos, "How many trips run on 2026-12-05 on route 13A?",
            cfg=ShapeNotesConfig(max_tables=8, max_lines=20, max_chars=3000, max_tokens=1000),
        )
        d_pos = res_pos.to_dict()
        assert len(d_pos["gtfs"]) == 1
        g = d_pos["gtfs"][0]
        assert g["range_service_rows"] == 2
        assert g["single_day_service_rows"] == 1
        assert g["added_exception_rows"] == 1
        assert g["removed_exception_rows"] == 2
        assert g["active_services_view"] == "gtfs_active_services"
        assert g["active_services_date_col"] == "iso_date"
        assert g["trips_view"] == "gtfs_trips"
        assert g["trips_has_route_short_name"] is True
        assert g["direction_values"] == ["0", "1"]
        assert "gtfs_active_services" in res_pos.text and "iso_date" in res_pos.text
        assert "2 multi-day range rows, 1 single-day row" in res_pos.text
        assert "calendar_dates" in res_pos.text
        assert "route_short_name" in res_pos.text
        assert "direction_id" in res_pos.text
        assert "25:09:00" in res_pos.text and "departure_time_sec" in res_pos.text

    # Negative GTFS feed: ONLY single-day rows in calendar, NO calendar_dates, empty route_short_name,
    # ONLY 1 value ('0') in direction_id, and all times < '24:00:00'.
    gtfs_neg = _make_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,,3\nR2,,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,D1,T1,0\nR2,D2,T2,0\n",
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,S1,1\nT1,08:15:00,08:15:00,S2,2\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"D1,1,0,0,0,0,0,0,20260504,20260504\n"
            b"D2,0,1,0,0,0,0,0,20260505,20260505\n"
        ),
    })
    sess_neg, _ = _session_from_sources(tmp_path, {"feed_neg.zip": gtfs_neg}, sub="d35_gneg")
    with sess_neg:
        res_neg = build_shape_notes(
            sess_neg, "How many trips run on 2026-05-04?",
            cfg=ShapeNotesConfig(max_tables=8, max_lines=20, max_chars=3000, max_tokens=1000),
        )
        g_neg = res_neg.to_dict()["gtfs"][0]
        assert g_neg["range_service_rows"] == 0
        assert g_neg["single_day_service_rows"] == 2
        assert g_neg["calendar_dates_table"] == ""
        assert g_neg["added_exception_rows"] == 0 and g_neg["removed_exception_rows"] == 0
        assert g_neg["trips_has_route_short_name"] is False
        assert g_neg["direction_values"] == ["0"]
        assert "multi-day range" not in res_neg.text
        assert "calendar_dates" not in res_neg.text
        assert "route_short_name" not in res_neg.text
        assert "direction_id" not in res_neg.text
        assert "24:00:00" not in res_neg.text

    # Negative >= 24:00:00 without *_sec column: must NOT tell model to use nonexistent *_sec column.
    nosec_db = tmp_path / "nosec.sqlite"
    with sqlite3.connect(nosec_db) as c_ns:
        c_ns.execute("CREATE TABLE raw_times (_row INTEGER, trip_id TEXT, departure_time TEXT)")
        c_ns.executemany(
            "INSERT INTO raw_times VALUES (?, ?, ?)",
            [(1, "T1", "09:00:00"), (2, "T2", "25:15:00")],
        )
        c_ns.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        c_ns.execute("INSERT INTO _sql_source VALUES (0)")
        c_ns.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        ns_meta = TableMeta(
            "raw_times", "raw_times", "row", 2,
            (
                ColumnMeta("_row", "INTEGER", "_row"),
                ColumnMeta("trip_id", "TEXT", "trip_id"),
                ColumnMeta("departure_time", "TEXT", "departure_time"),
            ),
        )
        _write_meta(c_ns, ns_meta)
    with SqlSession([("S1", SourceSql("SRC_NS", "raw_times.csv", "csv", nosec_db, (ns_meta,), False))]) as sess_ns:
        res_ns = build_shape_notes(sess_ns, "Latest departure?")
        df_ns = res_ns.to_dict()["tables"][0]["date_formats"][0]
        assert df_ns["pattern"] == "GTFS_OVER_24H_TIME" and df_ns["sec_column"] == ""
        assert "_sec" not in res_ns.text


def test_d35_wide_years_with_gaps_code_pairs_and_pdf_html_tables(tmp_path: Path) -> None:
    import sqlite3

    wide_gaps_csv = (
        b"fuel,energiankulutus_gwh_1990,energiankulutus_gwh_2000,energiankulutus_gwh_2001,energiankulutus_gwh_2002\n"
        b"District heat,1200,1350,1380,1400\n"
        b"Electricity,800,950,970,990\n"
        b"Transport,600,640,650,660\n"
    )
    long_panel_csv = (
        b"district,year,co2_kt\n"
        b"North,2021,115.0\nNorth,2022,110.0\nNorth,2023,98.5\n"
        b"South,2021,82.0\nSouth,2022,79.0\nSouth,2023,75.0\n"
    )
    codes_csv = (
        b"parcel_id,land_code,land_name,status\n"
        b"P1,R,Residential,Active\n"
        b"P2,C,Commercial,Active\n"
        b"P3,I,Industrial,Pending\n"
        b"P4,R,Residential,Active\n"
        b"P5,C,Commercial,Pending\n"
        b"P6,I,Industrial,Active\n"
    )
    html_raw = (
        b"<html><body><table>"
        b"<tr><th>Sector</th><th>Emissions 2021</th><th>Emissions 2022</th></tr>"
        b"<tr><td>Road</td><td>40</td><td>38</td></tr>"
        b"<tr><td>Rail</td><td>10</td><td>11</td></tr>"
        b"<tr><td>Transport(total)</td><td>50</td><td>49</td></tr>"
        b"<tr><td>Industry</td><td>70</td><td>68</td></tr>"
        b"<tr><td>Total</td><td>120</td><td>117</td></tr>"
        b"</table></body></html>"
    )
    sess, _ = _session_from_sources(
        tmp_path,
        {
            "wide_energy.csv": wide_gaps_csv,
            "long_panel.csv": long_panel_csv,
            "parcels.csv": codes_csv,
            "emissions.html": html_raw,
        },
        sub="d35_misc",
    )
    # Also attach a pdf_table with embedded punctuation suffix and hierarchical summary rows.
    pdf_db = tmp_path / "pdf_tbl.sqlite"
    with sqlite3.connect(pdf_db) as c_p:
        c_p.execute("CREATE TABLE page_24_table_1 (_row INTEGER, col_1 TEXT, val_2021 TEXT, val_2022 TEXT)")
        c_p.executemany(
            "INSERT INTO page_24_table_1 VALUES (?, ?, ?, ?)",
            [
                (1, "Road", "12000 ,", "11500 ,"),
                (2, "Rail", "4400 ,", "4300 ,"),
                (3, "Transport(total)", "16400 ,", "15800 ,"),
                (4, "Industry", "13600 ,", "13200 ,"),
                (5, "Total", "30000 ,", "29000 ,"),
            ],
        )
        c_p.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        c_p.execute("INSERT INTO _sql_source VALUES (1)")
        c_p.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        p_meta = TableMeta(
            "page_24_table_1", "page 24, table 1", "pdf_table", 5,
            (
                ColumnMeta("_row", "INTEGER", "_row"),
                ColumnMeta("col_1", "TEXT", "col_1"),
                ColumnMeta("val_2021", "TEXT", "val_2021"),
                ColumnMeta("val_2022", "TEXT", "val_2022"),
            ),
            sheet_name="24:1",
        )
        _write_meta(c_p, p_meta)

    with sess:
        existing_sources = sess._sources
    with SqlSession(
        [*existing_sources, ("S5", SourceSql("SRC_PDF", "term.pdf", "pdf", pdf_db, (p_meta,), True))]
    ) as full_sess:
        res = build_shape_notes(
            full_sess, "Check wide years, codes, HTML and PDF tables",
            cfg=ShapeNotesConfig(max_tables=8, max_lines=32, max_chars=5000, max_tokens=1500),
        )
        by_tbl = {t["table"]: t for t in res.to_dict()["tables"]}

        we = by_tbl["wide_energy"]
        assert we["layout"] == "wide_years"
        assert we["wide_year_groups"] == [["energiankulutus_gwh", "1990", "2002", ""]]
        assert "[GWh]" not in res.text
        assert "1991–1999" in res.text and "absent" in res.text

        lp = by_tbl["long_panel"]
        assert lp["layout"] == "long_year_rows"
        assert lp["wide_view_name"] == "long_panel_wide"
        assert "years are rows in column year" not in res.text

        pc = by_tbl["parcels"]
        cd_by_col = {c["column"]: c for c in pc["code_domains"]}
        assert "land_code" in cd_by_col
        assert cd_by_col["land_code"]["paired_label_col"] == "land_name"
        assert cd_by_col["land_code"]["pairs"] == [
            ["R", "Residential"], ["C", "Commercial"], ["I", "Industrial"],
        ]
        assert cd_by_col["status"]["values"] == ["Active", "Pending"]
        assert "'R' = 'Residential'" in res.text

        em = by_tbl["emissions"]
        assert em["locator_kind"] == "html_table"
        assert em["total_rows"][0]["values"] == ["Transport(total)", "Total"]

        pt = by_tbl["page_24_table_1"]
        assert pt["locator_kind"] == "pdf_table"
        assert pt["total_rows"][0]["values"] == ["Transport(total)", "Total"]
        assert len(pt["null_markers"]) == 2
        assert "pdf_table" in res.text
        assert "exclude" not in res.text.lower()


def test_d36_budget_prioritization_standalone_and_with_d1_and_bindings(tmp_path: Path) -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _StubFilter:
        target: str = ""
        period: str = ""
        condition: str = ""

    @dataclass(frozen=True)
    class _StubPart:
        op: str
        entity: str = ""
        measure: str = ""
        unit: str = ""
        filters: tuple[_StubFilter, ...] = ()

    @dataclass(frozen=True)
    class _StubUnderstanding:
        answer_type: str
        parts: tuple[_StubPart, ...]

    @dataclass(frozen=True)
    class _StubBinding:
        table: str
        column: str = ""

    rich_csv = (
        b"zone_id,order_id,event_date,reading_kw,share_pct\n"
        b"Z1,ORD-1,14/1/2024,10.5,25.0\n"
        b"Z2,ORD-1,15/1/2024,?,35.0\n"
        b"Z3,ORD-2,16/1/2024,12.0,40.0\n"
        b"Z4,ORD-2,17/1/2024,14.0,50.0\n"
        b"Z5,ORD-3,18/1/2024,15.5,60.0\n"
        b"Total,ORD-3,19/1/2024,52.0,100.0\n"
    )
    bound_csv = (
        b"site_id,budget_total,budget_a,budget_b\n"
        b"S1,100,40,60\n"
        b"S2,200,80,120\n"
        b"S3,150,50,100\n"
    )
    sess, _ = _session_from_sources(tmp_path, {"rich.csv": rich_csv, "bound_tbl.csv": bound_csv}, sub="d36_prio")
    with sess:
        # 1. Tight 1-line budget with D1 op = COUNT -> prioritizes row grain / COUNT(DISTINCT order_id).
        d1_cnt = _StubUnderstanding("number", (_StubPart(op="COUNT", entity="order_id"),))
        res_cnt = build_shape_notes(
            sess, "Give the value.", active_tables=("rich",),
            d1=d1_cnt, cfg=ShapeNotesConfig(max_lines=1, max_chars=1400, max_tokens=400),
        )
        assert res_cnt.truncated is True
        cnt_lines = res_cnt.text.splitlines()
        assert len(cnt_lines) == 2 and cnt_lines[0] == "Data shape:"
        assert "`order_id` has 3 distinct non-null values" in cnt_lines[1]

        # 2. Same neutral question, D1 op = SHARE on share_pct -> prioritizes percentage scale 0–100.
        d1_share = _StubUnderstanding("percentage", (_StubPart(op="SHARE", measure="share_pct", unit="%"),))
        res_sh = build_shape_notes(
            sess, "Give the value.", active_tables=("rich",),
            d1=d1_share, cfg=ShapeNotesConfig(max_lines=1, max_chars=1400, max_tokens=400),
        )
        assert res_sh.truncated is True
        assert "`share_pct` [%]" in res_sh.text

        # 3. Same neutral question, D1 date filter -> prioritizes DMY_SLASH_NO_PAD date format warning.
        d1_dt = _StubUnderstanding(
            "date",
            (_StubPart(op="MIN", measure="event_date", filters=(_StubFilter(period="2024-01"),)),),
        )
        res_dt = build_shape_notes(
            sess, "Give the value.", active_tables=("rich",),
            d1=d1_dt, cfg=ShapeNotesConfig(max_lines=1, max_chars=1400, max_tokens=400),
        )
        assert res_dt.truncated is True
        assert "D/M/YYYY" in res_dt.text

        # 4. Standalone mode (d1=None) driven by question text + d1_bindings pulling in `bound_tbl`.
        res_st_cnt = build_shape_notes(
            sess, "How many distinct order_id exist?", active_tables=("rich",),
            cfg=ShapeNotesConfig(max_lines=1),
        )
        assert "`order_id` has 3 distinct non-null values" in res_st_cnt.text

        res_bind = build_shape_notes(
            sess, "Sum the budget",
            active_tables=("rich",),
            d1=_StubUnderstanding("number", (_StubPart(op="SUM", measure="budget_total"),)),
            d1_bindings=(_StubBinding(table="bound_tbl", column="budget_total"),),
            cfg=ShapeNotesConfig(max_lines=1),
        )
        assert any(t["table"] == "bound_tbl" for t in res_bind.to_dict()["tables"])
        assert "budget_total" in res_bind.text

        # 5. Tight max_chars and max_tokens cut cleanly at whole bullet boundaries without partial lines.
        res_char = build_shape_notes(
            sess, "Analyze rich", active_tables=("rich",),
            cfg=ShapeNotesConfig(max_chars=180, max_lines=16, max_tokens=400),
        )
        assert res_char.truncated is True
        assert len(res_char.text) <= 180
        for bline in res_char.text.splitlines()[1:]:
            assert bline.startswith("- ") and bline.endswith(".")

        # 6. Full JSON serialization contract for D4.
        full_res = build_shape_notes(sess, "Full inspection")
        payload = full_res.to_dict()
        assert json.loads(json.dumps(payload)) == payload
        expected_tbl_keys = {
            "table", "source_alias", "locator_kind", "row_count", "row_is",
            "unique_key_cols", "key_kind", "many_to_one_keys", "block_values", "layout",
            "wide_year_groups", "wide_view_name", "helper_views", "date_formats",
            "split_date_cols", "null_markers", "nullable_active_end_cols",
            "total_rows", "total_columns", "units", "code_domains",
            "crs", "bare_projected_geom_cols",
            "verified", "unique_keys_verified", "blocks_verified",
            "wide_years_verified", "crs_verified",
        }
        for td in payload["tables"]:
            assert set(td) == expected_tbl_keys


def test_d36_e2e_sql_agent_real_shape_notes_and_unpolluted_provenance(tmp_path: Path, fake: FakeServer) -> None:
    from genai_skopje.locators import evidence_problem

    data_dir = tmp_path / "data"
    power_csv = (
        b"date,time,kw_active\n"
        b"1/1/2007,00:00:00,2.0\n"
        b"14/1/2007,00:01:00,?\n"
        b"14/1/2007,00:02:00,4.0\n"
        b"15/1/2007,00:00:00,6.0\n"
    )
    s_pw = _write_source(data_dir, "power_2007.csv", power_csv, "SRC_PW")
    q = Question(
        "q_d36", "c1", "energy",
        "What is the average kw_active across valid readings in power_2007.csv?",
        "Give a complete sentence.",
        ("SRC_PW",),
    )

    code, preds, _ = _run_one(
        tmp_path, fake, [s_pw], q,
        _sql_reply({
            "action": "sql",
            "query": (
                "SELECT MIN(_row) AS r, AVG(CAST(kw_active AS REAL)) AS avg_kw "
                "FROM power_2007 WHERE kw_active != '?'"
            ),
        }),
        _sql_reply({
            "action": "answer",
            "text": "The average kw_active across valid readings is 4.0.",
        }),
        sub="d36_e2e",
        sql_shape_notes=True,
    )
    assert code == 0
    assert "4.0" in preds["q_d36"]["answer"]
    body_t1 = fake.bodies("/api/chat")[0]
    prompt_t1 = body_t1["messages"][1]["content"]
    assert "Data shape:" in prompt_t1
    assert "'?'" in prompt_t1
    assert "D/M/YYYY" in prompt_t1
    # Turn 1 must NOT allow answering before any real SQL query ran (proves shape_notes left provenance empty).
    assert body_t1["format"]["properties"]["action"]["enum"] == ["sql"]
    for ev in preds["q_d36"]["evidence"]:
        assert evidence_problem(ev, {"SRC_PW": s_pw}, data_dir, run_settings().readers) is None


def test_d37_edge_empty_null_unentered_damaged_and_vm_steps_isolation(
    tmp_path: Path, fake: FakeServer,
) -> None:
    import sqlite3

    # 1. Unentered SqlSession (conn is None) degrades cleanly.
    unentered = SqlSession([])
    assert build_shape_notes(unentered, "Any question") == ShapeNotesResult("", 0, False, (), ())

    # 2. Empty table (0 rows), all-NULL table, heavy table exceeding vm_steps, and healthy small table after it.
    edge_db = tmp_path / "edge.sqlite"
    with sqlite3.connect(edge_db) as conn:
        conn.execute("CREATE TABLE empty_tbl (_row INTEGER, code TEXT, val REAL)")
        conn.execute("CREATE TABLE all_nulls (_row INTEGER, label TEXT, dt INTEGER, pct_share REAL)")
        conn.executemany(
            "INSERT INTO all_nulls VALUES (?, ?, ?, ?)",
            [(1, None, None, None), (2, None, None, None), (3, None, None, None), (4, None, None, None)],
        )
        conn.execute(
            "CREATE TABLE heavy_tbl (_row INTEGER, k1 TEXT, k2 TEXT, ev_date TEXT, "
            "dep_time TEXT, dep_time_sec INTEGER, c_2021 REAL, c_2022 REAL, c_2023 REAL)"
        )
        conn.executemany(
            "INSERT INTO heavy_tbl VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    i, f"G{i // 2}", f"S{i % 2}", "14/1/2007",
                    "25:10:00" if i == 1 else "08:00:00", 90600 if i == 1 else 28800,
                    float(i), float(i + 1), float(i + 2),
                )
                for i in range(1, 3001)
            ],
        )
        conn.execute("CREATE TABLE small_ok (_row INTEGER, item TEXT, a REAL, b REAL)")
        conn.executemany(
            "INSERT INTO small_ok VALUES (?, ?, ?, ?)",
            [(1, "Part1", 10.0, 20.0), (2, "Part2", 15.0, 30.0), (3, "Total", 25.0, 50.0)],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "empty_tbl", "empty_tbl", "row", 0,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("code", "TEXT"), ColumnMeta("val", "REAL")),
            ),
            TableMeta(
                "all_nulls", "all_nulls", "row", 4,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("label", "TEXT"),
                    ColumnMeta("dt", "INTEGER"),
                    ColumnMeta("pct_share", "REAL", unit="%"),
                ),
            ),
            TableMeta(
                "heavy_tbl", "heavy_tbl", "row", 3000,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("k1", "TEXT"),
                    ColumnMeta("k2", "TEXT"),
                    ColumnMeta("ev_date", "TEXT"),
                    ColumnMeta("dep_time", "TEXT"),
                    ColumnMeta("dep_time_sec", "INTEGER", unit="s"),
                    ColumnMeta("c_2021", "REAL"),
                    ColumnMeta("c_2022", "REAL"),
                    ColumnMeta("c_2023", "REAL"),
                ),
            ),
            TableMeta(
                "small_ok", "small_ok", "row", 3,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("item", "TEXT"),
                    ColumnMeta("a", "REAL"),
                    ColumnMeta("b", "REAL"),
                ),
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    src_edge = SourceSql("SRC_EDGE", "edge.sqlite", "sqlite", edge_db, metas, False)
    with SqlSession([("S1", src_edge)]) as sess:
        # At vm_steps=1500, 3000-row scans on heavy_tbl abort (emitting zero unverified facts),
        # while small_ok right after heavy_tbl still gets its verified Total fact!
        res = build_shape_notes(
            sess,
            "What is the total of small_ok and departure on heavy_tbl?",
            cfg=ShapeNotesConfig(sample_rows=50, vm_steps=1500, max_tables=6),
        )
        by_tbl = {t["table"]: t for t in res.to_dict()["tables"]}
        assert by_tbl["empty_tbl"]["row_count"] == 0 and by_tbl["empty_tbl"]["row_is"] == ""
        assert by_tbl["all_nulls"]["row_is"] == "" and by_tbl["all_nulls"]["units"] == []
        assert by_tbl["heavy_tbl"]["row_is"] == "" and by_tbl["heavy_tbl"]["date_formats"] == []
        assert by_tbl["small_ok"]["total_rows"] == [{
            "column": "item",
            "values": ["Total"],
            "group_by": "",
            "verified_sum": True,
            "verified": True,
        }]
        assert "`item` = 'Total' equals the sum of the other rows" in res.text
        # At vm_steps=90000, heavy_tbl's unindexed 2-column GROUP BY k1, k2 aborts (row_is == ""),
        # while lighter full-table date/wide_years checks on heavy_tbl succeed with verified=True!
        res_iso = build_shape_notes(
            sess, "Departure on heavy_tbl?", active_tables=("heavy_tbl",),
            cfg=ShapeNotesConfig(sample_rows=50, vm_steps=90000),
        )
        hv_tbl = res_iso.to_dict()["tables"][0]
        assert hv_tbl["row_count"] == 3000 and hv_tbl["row_is"] == ""
        hv_df = {d["column"]: d for d in hv_tbl["date_formats"]}
        assert hv_df["ev_date"]["pattern"] == "DMY_SLASH_NO_PAD" and hv_df["ev_date"]["verified"] is True
        assert hv_df["dep_time"]["pattern"] == "GTFS_OVER_24H_TIME" and hv_df["dep_time"]["verified"] is True
        assert hv_tbl["layout"] == "wide_years" and hv_tbl["wide_years_verified"] is True
        assert "25:10:00" in res_iso.text and "dep_time_sec" in res_iso.text
        # When initial SQL read itself hits tiny vm_steps=20, zero unverified facts enter text or verified flags.
        res_tiny_vm = build_shape_notes(
            sess, "Check heavy_tbl", active_tables=("heavy_tbl",),
            cfg=ShapeNotesConfig(sample_rows=1000, vm_steps=20),
        )
        assert res_tiny_vm.text == ""
        assert res_tiny_vm.to_dict()["tables"][0]["verified"] is False
        assert res_tiny_vm.to_dict()["tables"][0]["wide_years_verified"] is False
        # Progress handler must be cleared so subsequent session queries succeed cleanly.
        q_res = sess.execute("SELECT COUNT(*) AS n FROM heavy_tbl")
        assert q_res.ok and q_res.rows == ((3000,),)

    # 3. Damaged workbook alongside healthy CSV in full E2E run_questions.
    data_dir = tmp_path / "data"
    s_bad = _write_source(data_dir, "broken.xlsx", b"PK\x03\x04not-a-valid-zip-workbook", "SRC_BAD")
    s_good = _write_source(
        data_dir, "parks_ok.csv",
        b"park_name,a_m2,b_m2,total\nMeadow,100,200,300\nGrove,150,250,400\n",
        "SRC_OK",
    )
    q = Question("q_d37", "c1", "parks", "What is the total area of Meadow?", "", ("SRC_BAD", "SRC_OK"))
    code, preds, _ = _run_one(
        tmp_path, fake, [s_bad, s_good], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, total FROM parks_ok WHERE park_name = 'Meadow'"}),
        _sql_reply({"action": "answer", "text": "The total area of Meadow is 300."}),
        sub="d37_damaged",
        sql_shape_notes=True,
    )
    assert code == 0
    assert "300" in preds["q_d37"]["answer"]
    prompt0 = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "Unreadable" in prompt0
    assert "`total` equals `a_m2 + b_m2`" in prompt0


def test_d37_sampled_large_tables_multi_gtfs_and_remaining_format_variants(tmp_path: Path) -> None:
    import sqlite3

    # 1. Sampled table (sample_rows=4 < row_count=12): exercises SQL verification of single/pair keys,
    # >10 _block values, slash date disambiguation beyond sample, >=24h time beyond sample, and code pairs.
    samp_db = tmp_path / "sampled.sqlite"
    with sqlite3.connect(samp_db) as conn:
        conn.execute(
            "CREATE TABLE big_single (_row INTEGER, rec_id TEXT, parent_id TEXT, "
            "ev_date TEXT, dep_time TEXT, dep_time_sec INTEGER, c_code TEXT, c_name TEXT)"
        )
        rows_bs = [
            (i, f"R{i}", f"P{(i - 1) // 3}", "1/1/2007" if i <= 4 else "14/1/2007",
             "08:00:00" if i <= 6 else "25:10:00", 28800 if i <= 6 else 90600,
             "A" if i % 2 else "B", "Alpha" if i % 2 else "Beta")
            for i in range(1, 13)
        ]
        conn.executemany("INSERT INTO big_single VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows_bs)

        conn.execute("CREATE TABLE big_pair (_row INTEGER, _block TEXT, k1 TEXT, k2 INTEGER, val REAL)")
        rows_bp = [(i, f"Blk_{i}", f"G{(i - 1) // 2}", i % 2, 10.0) for i in range(1, 13)]
        conn.executemany("INSERT INTO big_pair VALUES (?, ?, ?, ?, ?)", rows_bp)

        conn.execute(
            "CREATE TABLE fmt_extra (_row INTEGER, id_col TEXT, pad_dmy TEXT, txt_ymd TEXT, "
            "fy4 TEXT, fy_dash TEXT, non_fy TEXT, m1 TEXT, m2 TEXT, m3 TEXT, m4 TEXT, m5 TEXT, m6 TEXT, m7 TEXT, "
            "unit_col REAL, crs_geom TEXT)"
        )
        rows_fe = [
            (1, "X1", "14/01/2024", "20261205", "2019-2020", "2011-12", "2020-05",
             "1,250.5", "10", "10", "10", "10", "10", "10", 5.0, "CRS=EPSG%3A3067;POINT (385000 6670000)"),
            (2, "X2", "15/02/2024", "20261206", "2020-2021", "2012-13", "2020-06",
             "?", ":", "?", "?", "?", "?", "?", 6.0, "CRS=EPSG%3A3067;POINT (385100 6670100)"),
            (3, "X3", "16/03/2024", "20261207", "2021-2022", "2013-14", "2020-07",
             "2,100.0", "20", "20", "20", "20", "20", "20", 7.0, "CRS=EPSG%3A3067;POINT (385200 6670200)"),
            (4, "X4", "17/04/2024", "20261208", "2022-2023", "2014-15", "2020-08",
             "3,400.0", "30", "30", "30", "30", "30", "30", 8.0, "CRS=EPSG%3A3067;POINT (385300 6670300)"),
        ]
        conn.executemany(
            "INSERT INTO fmt_extra VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_fe,
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        m_bs = TableMeta(
            "big_single", "big_single", "row", 12,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("rec_id", "TEXT"),
                ColumnMeta("parent_id", "TEXT"),
                ColumnMeta("ev_date", "TEXT"),
                ColumnMeta("dep_time", "TEXT"),
                ColumnMeta("dep_time_sec", "INTEGER", unit="s"),
                ColumnMeta("c_code", "TEXT"),
                ColumnMeta("c_name", "TEXT"),
            ),
        )
        m_bp = TableMeta(
            "big_pair", "big_pair", "sheet_row", 12,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("_block", "TEXT"),
                ColumnMeta("k1", "TEXT"),
                ColumnMeta("k2", "INTEGER"),
                ColumnMeta("val", "REAL"),
            ),
            sheet_name="big_pair",
        )
        m_fe = TableMeta(
            "fmt_extra", "fmt_extra", "row", 4,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("id_col", "TEXT"),
                ColumnMeta("pad_dmy", "TEXT"),
                ColumnMeta("txt_ymd", "TEXT"),
                ColumnMeta("fy4", "TEXT"),
                ColumnMeta("fy_dash", "TEXT"),
                ColumnMeta("non_fy", "TEXT"),
                *(ColumnMeta(f"m{j}", "TEXT") for j in range(1, 8)),
                ColumnMeta("unit_col", "REAL", unit="MW"),
                ColumnMeta("crs_geom", "TEXT"),
            ),
        )
        for m in (m_bs, m_bp, m_fe):
            _write_meta(conn, m)

    src_samp = SourceSql("SRC_SAMP", "sampled.sqlite", "sqlite", samp_db, (m_bs, m_bp, m_fe), False)
    with SqlSession([("S1", src_samp)]) as sess_s:
        res_s = build_shape_notes(
            sess_s,
            "Check sampled tables",
            active_columns={"big_single": ("rec_id", "ev_date")},
            d1_bindings=[{"table": "fmt_extra", "columns": ["pad_dmy", "unit_col"]}],
            cfg=ShapeNotesConfig(sample_rows=4, max_tables=6, max_lines=32, max_chars=6000, max_tokens=1800),
        )
        by_s = {t["table"]: t for t in res_s.to_dict()["tables"]}
        assert by_s["big_single"]["unique_key_cols"] == ["rec_id"]
        assert by_s["big_single"]["many_to_one_keys"] == [
            {"column": "parent_id", "distinct_count": 4, "verified": True}
        ]
        bs_df = {d["column"]: d for d in by_s["big_single"]["date_formats"]}
        assert bs_df["ev_date"]["pattern"] == "DMY_SLASH_NO_PAD"
        assert bs_df["dep_time"]["pattern"] == "GTFS_OVER_24H_TIME"
        assert by_s["big_single"]["code_domains"][0]["pairs"] == [["A", "Alpha"], ["B", "Beta"]]

        assert by_s["big_pair"]["unique_key_cols"] == ["k1", "k2"]
        assert len(by_s["big_pair"]["block_values"]) == 12
        assert "+2 more" in res_s.text

        fe = by_s["fmt_extra"]
        fe_df = {d["column"]: d for d in fe["date_formats"]}
        assert fe_df["pad_dmy"]["pattern"] == "DMY_SLASH_PAD"
        assert fe_df["txt_ymd"]["pattern"] == "INT_YYYYMMDD"
        assert fe_df["fy4"]["pattern"] == "FISCAL_OR_RANGE_YEAR"
        assert fe_df["fy_dash"]["pattern"] == "FISCAL_OR_RANGE_YEAR"
        assert "non_fy" not in fe_df
        assert fe["crs"] == "EPSG:3067"
        assert any(u["column"] == "unit_col" and u["unit"] == "MW" for u in fe["units"])

        # Tiny max_chars where not even 1 line fits -> ("", 0, True); zero budgets return empty immediately.
        res_tiny = build_shape_notes(sess_s, "Check", cfg=ShapeNotesConfig(max_chars=15))
        assert res_tiny.text == "" and res_tiny.truncated is True
        res_zero = build_shape_notes(sess_s, "Check", cfg=ShapeNotesConfig(max_chars=0))
        assert res_zero == ShapeNotesResult("", 0, False, (), ())

    # 2. Multi-feed GTFS archive + gtfs_trips_view=False + WGS84 bbox CRS when spatial_functions=False.
    multi_gtfs = _make_zip({
        "bus/routes.txt": b"route_id,route_short_name,route_type\nR1,10,3\n",
        "bus/trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,SB,TB1,0\nR1,SB,TB2,1\n",
        "bus/stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\nTB1,08:00:00,08:00:00,S1,1\n"
        ),
        "bus/calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"SB,1,1,1,1,1,0,0,20260301,20260331\n"
        ),
        "tram/routes.txt": b"route_id,route_short_name,route_type\nR2,2,0\n",
        "tram/trips.txt": b"route_id,service_id,trip_id,direction_id\nR2,ST,TT1,0\nR2,ST,TT2,1\n",
        "tram/stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\nTT1,09:00:00,09:00:00,S2,1\n"
        ),
        "tram/calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"ST,1,1,1,1,1,0,0,20260401,20260430\n"
        ),
    })
    gj_wgs = json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"name": "Park"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[21.42, 41.99], [21.43, 41.99], [21.43, 42.00], [21.42, 42.00], [21.42, 41.99]]],
            },
        }],
    }).encode("utf-8")
    d_dir = tmp_path / "data_d37_mg"
    s_mg = _write_source(d_dir, "multi_gtfs.zip", multi_gtfs, "SRC_MG")
    s_gw = _write_source(d_dir, "park.geojson", gj_wgs, "SRC_GW")
    st_nosp = SqlStore(
        d_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache_d37_mg", spatial_geom=False,
    )
    mat_mg = st_nosp.materialize(s_mg)
    mat_gw = st_nosp.materialize(s_gw)
    with SqlSession([("S1", mat_mg), ("S2", mat_gw)], gtfs_trips_view=True, spatial_functions=False) as sess_mg:
        res_mg = build_shape_notes(
            sess_mg, "Compare bus and tram trips and park area",
            cfg=ShapeNotesConfig(max_tables=12, max_lines=32, max_chars=4000, max_tokens=1200),
        )
        assert len(res_mg.to_dict()["gtfs"]) == 2
        by_mg = {t["table"]: t for t in res_mg.to_dict()["tables"]}
        assert by_mg["park"]["crs"] == "" and by_mg["park"]["crs_verified"] is False
        assert "bbox within [-180,180]×[-90,90]" in res_mg.text
        assert "EPSG:4326" not in res_mg.text
    with SqlSession([("S1", mat_mg)], gtfs_trips_view=False) as sess_notv:
        res_notv = build_shape_notes(sess_notv, "Trips?", cfg=ShapeNotesConfig(max_tables=12))
        assert len(res_notv.to_dict()["gtfs"]) >= 1


def test_d3_r2_max_queries_per_question_budget(tmp_path: Path) -> None:
    import sqlite3

    q_db = tmp_path / "qbudget.sqlite"
    with sqlite3.connect(q_db) as conn:
        for idx in (1, 2, 3):
            conn.execute(
                f"CREATE TABLE t{idx} (_row INTEGER, rec_id TEXT, ev_date TEXT, c_2021 REAL, c_2022 REAL, c_2023 REAL)"
            )
            conn.executemany(
                f"INSERT INTO t{idx} VALUES (?, ?, ?, ?, ?, ?)",
                [(r, f"R{idx}_{r}", "14/1/2007", 1.0, 2.0, 3.0) for r in range(1, 25)],
            )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = tuple(
            TableMeta(
                f"t{idx}", f"t{idx}", "row", 24,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("rec_id", "TEXT"),
                    ColumnMeta("ev_date", "TEXT"),
                    ColumnMeta("c_2021", "REAL"),
                    ColumnMeta("c_2022", "REAL"),
                    ColumnMeta("c_2023", "REAL"),
                ),
            )
            for idx in (1, 2, 3)
        )
        for m in metas:
            _write_meta(conn, m)

    src_qb = SourceSql("SRC_QB", "qbudget.sqlite", "sqlite", q_db, metas, False)
    with SqlSession([("S1", src_qb)]) as sess:
        executed_sql: list[str] = []
        assert sess._conn is not None
        sess._conn.set_trace_callback(executed_sql.append)
        try:
            res = build_shape_notes(
                sess, "Check dates and years",
                cfg=ShapeNotesConfig(sample_rows=5, max_queries=2, max_tables=3),
            )
        finally:
            sess._conn.set_trace_callback(None)
        assert len(executed_sql) <= 2
        by_t = {t["table"]: t for t in res.to_dict()["tables"]}
        # With max_queries=2 across 3 incomplete 24-row tables, t2/t3 cannot run full-table verification:
        assert by_t["t3"]["verified"] is False
        assert by_t["t3"]["date_formats"] == []


def test_d3_r2_large_table_default_settings_full_sql_counts_and_markers(tmp_path: Path) -> None:
    import sqlite3

    mega_db = tmp_path / "mega.sqlite"
    total_n = 40000
    with sqlite3.connect(mega_db) as conn:
        conn.execute(
            "CREATE TABLE mega_readings (_row INTEGER, rec_id INTEGER, an INTEGER, mois TEXT, jour INTEGER, "
            "dep_time TEXT, dep_time_sec INTEGER, kw TEXT, v_code INTEGER)"
        )
        conn.execute("CREATE INDEX idx_mega_rec_id ON mega_readings (rec_id)")
        rows_data = []
        for i in range(1, total_n + 1):
            # First 2,500 rows have ZERO '?' markers and only 2 numeric strings ('1.5', '2.5');
            # rows 2501..6431 (3,931 rows) hold '?'.
            if 2501 <= i <= 6431:
                kw_val = "?"
            else:
                kw_val = "1.5" if (i % 2 == 0) else "2.5"
            # First 2,000 rows have 466 occurrences of -1; full 40,000 rows have 16,438 occurrences of -1.
            if i <= 2000:
                vc_val = -1 if i <= 466 else (i % 6)
            else:
                vc_val = -1 if i <= (2000 + 15972) else (i % 6)
            over24 = 30001 <= i <= 32257
            dep_s = "25:09:00" if over24 else "08:15:00"
            dep_sec = 90540 if over24 else 29700
            rows_data.append((
                i, i, 2023, f"{((i - 1) % 12) + 1:02d}", ((i - 1) % 28) + 1,
                dep_s, dep_sec, kw_val, vc_val,
            ))
        conn.executemany("INSERT INTO mega_readings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_data)
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        m_mega = TableMeta(
            "mega_readings", "mega_readings", "row", total_n,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("rec_id", "INTEGER"),
                ColumnMeta("an", "INTEGER"),
                ColumnMeta("mois", "TEXT"),
                ColumnMeta("jour", "INTEGER"),
                ColumnMeta("dep_time", "TEXT"),
                ColumnMeta("dep_time_sec", "INTEGER", unit="s"),
                ColumnMeta("kw", "TEXT"),
                ColumnMeta("v_code", "INTEGER"),
            ),
        )
        _write_meta(conn, m_mega)

    src_mega = SourceSql("SRC_MEGA", "mega.sqlite", "sqlite", mega_db, (m_mega,), False)
    with SqlSession([("S1", src_mega)]) as sess:
        # 1. Default ShapeNotesConfig() (no custom overrides!) on 40,000-row table:
        res = build_shape_notes(sess, "What is the average kw, v_code, and latest dep_time?")
        tbl = res.to_dict()["tables"][0]
        assert tbl["unique_key_cols"] == ["rec_id"]
        assert tbl["split_date_cols"] == [["an", "mois", "jour"]]
        df_by_col = {d["column"]: d for d in tbl["date_formats"]}
        assert df_by_col["dep_time"]["pattern"] == "GTFS_OVER_24H_TIME"
        assert df_by_col["dep_time"]["sample"] == "25:09:00"
        nm_by_col = {m["column"]: m for m in tbl["null_markers"]}
        assert nm_by_col["kw"]["markers"] == ["?"]
        assert nm_by_col["kw"]["affected_rows"] == 3931
        assert nm_by_col["kw"]["numeric_castable"] is True
        # kw must NEVER be misclassified as a categorical code domain!
        assert all(cd["column"] != "kw" for cd in tbl["code_domains"])
        # v_code sentinel count must be the exact full-table count (16438), NEVER the sample count (466)!
        assert nm_by_col["v_code"]["markers"] == ["-1"]
        assert nm_by_col["v_code"]["affected_rows"] == 16438
        assert "16438 rows" in res.text
        assert "466 rows" not in res.text
        assert "3931 rows = '?'" in res.text and "25:09:00" in res.text

        # 2. Sample fallback under artificially tiny max_queries=1 (only initial sample fetch runs):
        # build a table where '?' is visible in the 500-row sample, but full-table SQL is blocked by max_queries=1.
        samp_only_db = tmp_path / "samp_only.sqlite"
        with sqlite3.connect(samp_only_db) as c2:
            c2.execute("CREATE TABLE samp_pw (_row INTEGER, kw TEXT, v_code INTEGER)")
            c2.executemany(
                "INSERT INTO samp_pw VALUES (?, ?, ?)",
                [(i, "?" if i % 10 == 0 else "3.5", -1 if i % 5 == 0 else (i % 4)) for i in range(1, 2001)],
            )
            c2.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
            c2.execute("INSERT INTO _sql_source VALUES (0)")
            c2.execute(
                "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
                "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
                "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
                "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
            )
            m_sp = TableMeta(
                "samp_pw", "samp_pw", "row", 2000,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("kw", "TEXT"), ColumnMeta("v_code", "INTEGER")),
            )
            _write_meta(c2, m_sp)
        with SqlSession([("S1", SourceSql("SRC_SP", "sp.sqlite", "sqlite", samp_only_db, (m_sp,), False))]) as s2:
            res_sp = build_shape_notes(
                s2, "Average kw?",
                cfg=ShapeNotesConfig(sample_rows=500, max_queries=1),
            )
            sp_tbl = res_sp.to_dict()["tables"][0]
            # Without full-table SQL verification (max_queries=1 on 2000-row table with sample_rows=500),
            # ZERO unverified facts may enter null_markers or ShapeNotesResult.text!
            assert sp_tbl["verified"] is False
            assert sp_tbl["null_markers"] == []
            assert res_sp.text == ""


def test_d3_r2_wide_years_annotated_columns_no_false_absent(tmp_path: Path) -> None:
    wb_bus05 = xlsx({
        "bus05di": {
            1: [
                "LA Code", "Local Authority",
                "2004", "2005", "2006", "2007", "2008",
                "2009 [note 4]", "2010 [note 5]",
                "2011", "2012", "2013", "2014", "2015",
            ],
            2: ["E01", "North", 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            3: ["E02", "South", 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
        },
    })
    custom_yr_csv = (
        b"region,rev_2018,rev_2019,rev_2020_methodology_break,rev_2021\n"
        b"North,100,110,120,130\n"
        b"South,80,85,90,95\n"
    )
    sess, _ = _session_from_sources(
        tmp_path, {"bus05i.xlsx": wb_bus05, "custom_yr.csv": custom_yr_csv}, sub="d3_r2_wy",
    )
    with sess:
        res = build_shape_notes(sess, "Compare 2009 and 2010 values across local authorities")
        by_t = {t["table"]: t for t in res.to_dict()["tables"]}
        b5 = by_t["bus05di"]
        assert b5["layout"] == "wide_years"
        assert b5["wide_year_groups"] == [["c", "2004", "2015", ""]]
        assert "absent" not in res.text
        assert "c_2009_note_4" in res.text and "c_2010_note_5" in res.text

        cy = by_t["custom_yr"]
        assert cy["layout"] == "wide_years"
        # Even with an arbitrary suffix `_methodology_break`, 2020 exists in a column name so NEVER reported absent!
        for ln in res.text.splitlines():
            if ln.startswith("- custom_yr"):
                assert "absent" not in ln


def test_d3_r2_finding5a_scale_pct_header_under_one_negative_and_verified_proportion(tmp_path: Path) -> None:
    pct_under_one_csv = (
        b"region,Share (%),delay_pct,defect_percent\n"
        b"North,0.15,0.20,0.10\n"
        b"South,0.40,0.30,0.40\n"
        b"West,0.45,0.50,0.50\n"
    )
    unverified_frac_csv = (
        b"region,share\n"
        b"North,0.12\n"
        b"South,0.18\n"
        b"West,0.09\n"
    )
    verified_prop_csv = (
        b"year,fuel,share\n"
        b"2022,Coal,0.35\n"
        b"2022,Solar,0.65\n"
        b"2023,Coal,0.25\n"
        b"2023,Solar,0.75\n"
    )
    over_one_later_csv = "\n".join([
        "rec_id,share",
        *[f"R{i},0.20" for i in range(1, 6)],
        "R6,1.50",
    ]).encode("utf-8")
    sess, _ = _session_from_sources(
        tmp_path,
        {
            "pct_under_one.csv": pct_under_one_csv,
            "unverified_frac.csv": unverified_frac_csv,
            "verified_prop.csv": verified_prop_csv,
            "over_one_later.csv": over_one_later_csv,
        },
        sub="d3_r2_5a",
    )
    with sess:
        res_neg1 = build_shape_notes(sess, "What is the share?", active_tables=("pct_under_one",))
        u_neg1 = res_neg1.to_dict()["tables"][0]["units"]
        assert all(u["scale"] == "" for u in u_neg1)
        assert "multiply by 100" not in res_neg1.text

        res_neg2 = build_shape_notes(
            sess, "What is the share?", active_tables=("unverified_frac", "over_one_later"),
            cfg=ShapeNotesConfig(sample_rows=5),
        )
        for tbl_d in res_neg2.to_dict()["tables"]:
            assert all(u["scale"] == "" for u in tbl_d["units"])
        assert "multiply by 100" not in res_neg2.text

        res_pos = build_shape_notes(
            sess, "What is the solar share?", active_tables=("verified_prop",),
            cfg=ShapeNotesConfig(sample_rows=2),
        )
        u_pos = {u["column"]: u for u in res_pos.to_dict()["tables"][0]["units"]}
        assert u_pos["share"]["scale"] == "0_1"
        assert "(per-`year` sums = 1.0)" in res_pos.text


def test_d3_r2_finding5b_minus_one_in_signed_or_other_negative_columns_negative(tmp_path: Path) -> None:
    signed_csv = (
        b"region,annual_change,net_balance,yoy_growth\n"
        b"North,-1,0,3\n"
        b"South,0,-1,5\n"
        b"East,4,12,-1\n"
        b"West,7,9,2\n"
    )
    neg_later_csv = "\n".join([
        "rec_id,v_code",
        "R1,-1",
        *[f"R{i},{i % 5 + 1}" for i in range(2, 10)],
        "R10,-3",
    ]).encode("utf-8")
    sess, _ = _session_from_sources(
        tmp_path,
        {"signed_metrics.csv": signed_csv, "neg_later.csv": neg_later_csv},
        sub="d3_r2_5b",
    )
    with sess:
        res = build_shape_notes(
            sess, "What is the average annual_change and v_code?",
            cfg=ShapeNotesConfig(sample_rows=6),
        )
        by_t = {t["table"]: t for t in res.to_dict()["tables"]}
        assert by_t["neg_later"]["null_markers"] == []
        for nm_d in by_t["signed_metrics"]["null_markers"]:
            assert nm_d["documented_in_source"] is False
        assert "sentinel" not in res.text
        assert "missing" not in res.text.lower()
        assert "!= -1" not in res.text


def test_d3_r2_finding5c_lexical_all_row_is_average_negative_and_year_group_sum_positive(tmp_path: Path) -> None:
    avg_by_year_csv = (
        b"year,area_type,rate\n"
        b"2022,Urban,18.0\n"
        b"2022,Rural,10.0\n"
        b"2022,All,14.0\n"
        b"2023,Urban,20.0\n"
        b"2023,Rural,12.0\n"
        b"2023,All,16.0\n"
    )
    bad_total_csv = (
        b"sector,tons\n"
        b"Road,10.0\n"
        b"Rail,20.0\n"
        b"Total,15.0\n"
    )
    sum_by_year_csv = (
        b"year,area_type,trips\n"
        b"2020,Urban,40\n2020,Rural,60\n2020,All,100\n"
        b"2021,Urban,50\n2021,Rural,70\n2021,All,120\n"
        b"2022,Urban,55\n2022,Rural,65\n2022,All,120\n"
        b"2023,Urban,60\n2023,Rural,80\n2023,All,140\n"
    )
    sess, _ = _session_from_sources(
        tmp_path,
        {
            "avg_by_year.csv": avg_by_year_csv,
            "bad_total.csv": bad_total_csv,
            "sum_by_year.csv": sum_by_year_csv,
        },
        sub="d3_r2_5c",
    )
    with sess:
        res_neg = build_shape_notes(
            sess, "What is the total across area_type and sector?",
            active_tables=("avg_by_year", "bad_total"),
        )
        for td in res_neg.to_dict()["tables"]:
            assert td["total_rows"] == []
        assert "summary row" not in res_neg.text
        assert "for a total" not in res_neg.text
        assert "for its total" not in res_neg.text

        res_pos = build_shape_notes(
            sess, "Total trips by year?",
            active_tables=("sum_by_year",),
            cfg=ShapeNotesConfig(sample_rows=5),
        )
        tr_pos = res_pos.to_dict()["tables"][0]["total_rows"]
        assert tr_pos == [{
            "column": "area_type",
            "values": ["All"],
            "group_by": "year",
            "verified_sum": True,
            "verified": True,
        }]
        assert "`area_type` = 'All' equals the sum of the other rows per `year`" in res_pos.text


def test_d3_r2_finding5d_disjoint_blocks_negative_and_summary_block_positive(tmp_path: Path) -> None:
    import sqlite3

    blk_db = tmp_path / "blocks.sqlite"
    with sqlite3.connect(blk_db) as conn:
        conn.execute("CREATE TABLE disjoint_blk (_row INTEGER, _block TEXT, region TEXT, gwh REAL)")
        conn.executemany(
            "INSERT INTO disjoint_blk VALUES (?, ?, ?, ?)",
            [
                (1, "Block_2022", "North", 40.0),
                (2, "Block_2022", "South", 60.0),
                (3, "Block_2023", "East", 70.0),
                (4, "Block_2023", "West", 110.0),
            ],
        )
        conn.execute("CREATE TABLE summary_blk (_row INTEGER, _block TEXT, item TEXT, gwh REAL)")
        conn.executemany(
            "INSERT INTO summary_blk VALUES (?, ?, ?, ?)",
            [
                (1, "Metro", "A", 30.0),
                (2, "Metro", "B", 20.0),
                (3, "Rural", "C", 15.0),
                (4, "Rural", "D", 35.0),
                (5, "All_Regions", "Total_A", 45.0),
                (6, "All_Regions", "Total_B", 55.0),
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        m_dis = TableMeta(
            "disjoint_blk", "disjoint_blk", "sheet_row", 4,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("_block", "TEXT"),
                ColumnMeta("region", "TEXT"),
                ColumnMeta("gwh", "REAL"),
            ),
            sheet_name="disjoint_blk",
        )
        m_sum = TableMeta(
            "summary_blk", "summary_blk", "sheet_row", 6,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("_block", "TEXT"),
                ColumnMeta("item", "TEXT"),
                ColumnMeta("gwh", "REAL"),
            ),
            sheet_name="summary_blk",
        )
        _write_meta(conn, m_dis)
        _write_meta(conn, m_sum)

    with SqlSession([("S1", SourceSql("SRC_BLK", "blk.sqlite", "sqlite", blk_db, (m_dis, m_sum), False))]) as sess:
        res_dis = build_shape_notes(sess, "Sum gwh", active_tables=("disjoint_blk",))
        assert res_dis.to_dict()["tables"][0]["block_values"] == ["Block_2022", "Block_2023"]
        assert "WHERE _block =" not in res_dis.text
        assert "before aggregating" not in res_dis.text

        res_sum = build_shape_notes(
            sess, "Sum gwh", active_tables=("summary_blk",), cfg=ShapeNotesConfig(sample_rows=3),
        )
        assert "equals the sum of the other blocks" in res_sum.text
        assert "'All_Regions'" in res_sum.text


def test_d3_r2_finding5e_all_null_or_inverted_end_date_negative(tmp_path: Path) -> None:
    tpo_all_null = "\n".join([
        "group_id,entry_date,end_date",
        *[f"G{i},2021-05-10," for i in range(1, 714)],
    ]).encode("utf-8")
    inverted_dates = (
        b"zone_id,start_date,end_date\n"
        b"Z1,24/05/2023,\n"
        b"Z2,24/05/2023,\n"
        b"Z3,24/05/2023,\n"
        b"Z4,24/05/2023,\n"
        b"Z5,24/05/2023,10/01/2020\n"
    )
    valid_dmy_active = (
        b"zone_id,start_date,end_date\n"
        b"Z1,24/01/1973 00:00:00,\n"
        b"Z2,15/06/1980 00:00:00,\n"
        b"Z3,03/11/1995 00:00:00,\n"
        b"Z4,18/04/2001 00:00:00,\n"
        b"Z5,24/01/1973 00:00:00,25/03/2024 00:00:00\n"
    )
    sess, _ = _session_from_sources(
        tmp_path,
        {
            "tpo_groups.csv": tpo_all_null,
            "inverted_zones.csv": inverted_dates,
            "valid_zones.csv": valid_dmy_active,
        },
        sub="d3_r2_5e",
    )
    with sess:
        res_neg = build_shape_notes(
            sess, "How many active records?", active_tables=("tpo_groups", "inverted_zones"),
        )
        for td in res_neg.to_dict()["tables"]:
            assert td["nullable_active_end_cols"] == []
        assert "active" not in res_neg.text

        res_pos = build_shape_notes(
            sess, "How many active records?", active_tables=("valid_zones",),
            cfg=ShapeNotesConfig(sample_rows=3),
        )
        assert res_pos.to_dict()["tables"][0]["nullable_active_end_cols"] == [
            {"column": "end_date", "null_count": 4, "row_count": 5, "verified": True}
        ]
        assert "4/5" in res_pos.text and "`end_date` >= `start_date`" in res_pos.text


def test_d3_r2_finding6_zero_pragma_no_cover_and_branch_edges(tmp_path: Path) -> None:
    import sqlite3

    shape_notes_src = (
        Path(__file__).resolve().parents[2] / "src" / "genai_skopje" / "sql" / "shape_notes.py"
    ).read_text(encoding="utf-8")
    assert "pragma: no cover" not in shape_notes_src

    edge_db = tmp_path / "f6_edges.sqlite"
    with sqlite3.connect(edge_db) as conn:
        conn.execute("CREATE TABLE bad_dates (_row INTEGER, d_feb31 TEXT, d_both_gt12 TEXT)")
        conn.executemany(
            "INSERT INTO bad_dates VALUES (?, ?, ?)",
            [
                (1, "31/02/2024", "15/20/2024"),
                (2, "14/03/2024", "16/21/2024"),
                (3, "15/04/2024", "17/22/2024"),
            ],
        )
        conn.execute("CREATE TABLE sheet_a (_row INTEGER, region TEXT, ops REAL)")
        conn.executemany("INSERT INTO sheet_a VALUES (?, ?, ?)", [(1, "N", 10.0), (2, "S", None)])
        conn.execute("CREATE TABLE markers (_row INTEGER, sheet TEXT, col_name TEXT, marker TEXT)")
        conn.executemany(
            "INSERT INTO markers VALUES (?, ?, ?, ?)",
            [(1, "sheet_a", "ops", "[z]"), (2, "sheet_a", "dropped_col", "[x]")],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        m_bd = TableMeta(
            "bad_dates", "bad_dates", "row", 3,
            (ColumnMeta("_row", "INTEGER"), ColumnMeta("d_feb31", "TEXT"), ColumnMeta("d_both_gt12", "TEXT")),
        )
        m_sa = TableMeta(
            "sheet_a", "sheet_a", "sheet_row", 2,
            (ColumnMeta("_row", "INTEGER"), ColumnMeta("region", "TEXT"), ColumnMeta("ops", "REAL")),
            sheet_name="sheet_a",
        )
        m_mk = TableMeta(
            "markers", "markers", "sheet_row", 2,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("sheet", "TEXT"),
                ColumnMeta("col_name", "TEXT"),
                ColumnMeta("marker", "TEXT"),
            ),
            sheet_name="markers",
        )
        for m in (m_bd, m_sa, m_mk):
            _write_meta(conn, m)

    broken_mk_db = tmp_path / "broken_mk.sqlite"
    with sqlite3.connect(broken_mk_db) as conn2:
        conn2.execute("CREATE TABLE sheet_b (_row INTEGER, region TEXT, ops REAL)")
        conn2.execute("INSERT INTO sheet_b VALUES (1, 'N', 5.0)")
        conn2.execute("CREATE TABLE markers (_row INTEGER, sheet TEXT, col_name TEXT)")
        conn2.execute("INSERT INTO markers VALUES (1, 'sheet_b', 'ops')")
        conn2.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn2.execute("INSERT INTO _sql_source VALUES (0)")
        conn2.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        m_sb = TableMeta(
            "sheet_b", "sheet_b", "sheet_row", 1,
            (ColumnMeta("_row", "INTEGER"), ColumnMeta("region", "TEXT"), ColumnMeta("ops", "REAL")),
            sheet_name="sheet_b",
        )
        m_bmk = TableMeta(
            "markers", "markers", "sheet_row", 1,
            (ColumnMeta("_row", "INTEGER"), ColumnMeta("sheet", "TEXT"), ColumnMeta("col_name", "TEXT")),
            sheet_name="markers",
        )
        _write_meta(conn2, m_sb)
        _write_meta(conn2, m_bmk)

    s1 = SourceSql("SRC_F6A", "f6a.sqlite", "sqlite", edge_db, (m_bd, m_sa, m_mk), False)
    s2 = SourceSql("SRC_F6B", "f6b.sqlite", "sqlite", broken_mk_db, (m_sb, m_bmk), False)
    with SqlSession([("S1", s1), ("S2", s2)]) as sess:
        res = build_shape_notes(sess, "Check dates and markers")
        by_t = {t["table"]: t for t in res.to_dict()["tables"]}
        assert by_t["bad_dates"]["date_formats"] == []
        sa_cols = [m["column"] for m in by_t["sheet_a"]["null_markers"]]
        assert sa_cols == ["ops", "dropped_col"]
        assert by_t["sheet_b"]["null_markers"] == []


def test_d3_r2_remarks_sql_quotes_singular_cover_sheet_and_consolidation(tmp_path: Path) -> None:
    apostrophe_csv = (
        b"region_code,region_name,kw\n"
        b"OB,O'Brien,10.0\n"
        b"CA,C\xc3\xb4te d'Azur,20.0\n"
        b"OB,O'Brien,?\n"
        b"CA,C\xc3\xb4te d'Azur,15.0\n"
    )
    one_row_csv = b"rec_id,val\nR1,42\n"
    cover_sheet_csv = (
        b"energy_trends_electricity_data\n"
        b"Department for Energy Security statistical release covering electricity supply\n"
        b"Published quarterly with revisions to prior calendar quarters and fuel breakdowns\n"
        b"Contact electricity statistics team for methodology notes and seasonal adjustments\n"
        b"Next update scheduled for December following final generator survey responses\n"
    )
    same_name_csv = b"caract,score\nA1,10\nA2,20\nA3,30\n"
    multi_dmy_csv = (
        b"rec_id,entry_date,start_date,mod_date,kw,v1,vma,nbv\n"
        b"R1,24/01/1973 00:00:00,25/01/1973 00:00:00,26/01/1973 00:00:00,2.5,-1,50,2\n"
        b"R2,15/06/1980 00:00:00,16/06/1980 00:00:00,17/06/1980 00:00:00,?,-1,-1,4\n"
        b"R3,03/11/1995 00:00:00,04/11/1995 00:00:00,05/11/1995 00:00:00,4.0,3,80,-1\n"
        b"R4,18/04/2001 00:00:00,19/04/2001 00:00:00,20/04/2001 00:00:00,5.5,5,90,3\n"
    )
    sess, _ = _session_from_sources(
        tmp_path,
        {
            "apostrophe.csv": apostrophe_csv,
            "one_row.csv": one_row_csv,
            "cover_sheet.csv": cover_sheet_csv,
            "caract.csv": same_name_csv,
            "multi_dmy.csv": multi_dmy_csv,
        },
        sub="d3_r2_rem",
    )
    with sess:
        res_ap = build_shape_notes(sess, "List region_code pairs", active_tables=("apostrophe",))
        assert "'O''Brien'" in res_ap.text
        assert "'Côte d''Azur'" in res_ap.text
        assert '"O\'Brien"' not in res_ap.text
        assert '"Côte d\'Azur"' not in res_ap.text

        res_nits = build_shape_notes(
            sess, "Inspect one_row, cover_sheet, and caract",
            active_tables=("one_row", "cover_sheet", "caract"),
        )
        by_n = {t["table"]: t for t in res_nits.to_dict()["tables"]}
        assert "(1 row)" in res_nits.text
        assert "(1 rows)" not in res_nits.text
        assert by_n["cover_sheet"]["row_is"] == ""
        assert by_n["cover_sheet"]["unique_key_cols"] == []
        assert "1 row per energy_trends_electricity_data" not in res_nits.text
        assert "1 row per caract" not in res_nits.text

        res_con = build_shape_notes(
            sess, "Check multi_dmy", active_tables=("multi_dmy",),
            cfg=ShapeNotesConfig(max_lines=16, max_chars=2000, max_tokens=600),
        )
        assert "DMY_DATETIME" not in res_con.text
        dmy_lines = [ln for ln in res_con.text.splitlines() if "DD/MM/YYYY HH:MM:SS" in ln]
        assert len(dmy_lines) == 1
        assert "`entry_date`" in dmy_lines[0] and "`start_date`" in dmy_lines[0] and "`mod_date`" in dmy_lines[0]
        sent_lines = [ln for ln in res_con.text.splitlines() if "value `-1` occurs in" in ln]
        assert len(sent_lines) == 1
        assert "`v1`" in sent_lines[0] and "`vma`" in sent_lines[0] and "`nbv`" in sent_lines[0]

        # Under a tight 2-line budget, '?' trap and consolidated DMY trap both survive!
        res_tight = build_shape_notes(
            sess, "Average kw in 1980?", active_tables=("multi_dmy",),
            cfg=ShapeNotesConfig(max_lines=2, max_chars=1400, max_tokens=400),
        )
        assert "'?'" in res_tight.text
        assert "DD/MM/YYYY HH:MM:SS" in res_tight.text


def test_d3_r2_fast_multicolumn_text_scan_prose_header_and_branch_edges(tmp_path: Path) -> None:
    import sqlite3

    # 1. Multi-column numeric-as-TEXT scan (6 columns x 10,000 rows, '?' only at rows 4001..4200)
    # must succeed even under a single-pass VM budget of 350,000 steps (without running 7 full table scans!).
    mc_db = tmp_path / "mc_power.sqlite"
    with sqlite3.connect(mc_db) as conn:
        conn.execute(
            "CREATE TABLE mc_power (_row INTEGER, c1 TEXT, c2 TEXT, c3 TEXT, c4 TEXT, c5 TEXT, c6 TEXT)"
        )
        conn.executemany(
            "INSERT INTO mc_power VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (i, *(["?"] * 6 if 4001 <= i <= 4200 else [f"{(i % 9) + 1}.25"] * 6))
                for i in range(1, 10001)
            ],
        )
        # 2. 2-row PDF snippet with long sanitized prose column headers -> must NOT claim `1 row per <prose_col>`.
        conn.execute(
            "CREATE TABLE pdf_prose (_row INTEGER, "
            "eurostat_2021b_passenger_mobility_statistics_https TEXT, other_col TEXT)"
        )
        conn.executemany(
            "INSERT INTO pdf_prose VALUES (?, ?, ?)",
            [(1, "alpha_ref_1", "x1"), (2, "beta_ref_2", "x2")],
        )
        # 3. Text-only _block overlap + unrelated 0_100 % column alongside unverified share + >5 date/sentinel cols
        # + full-table SQL total_columns rejection when row_count > max_group_rows * 25.
        conn.execute("CREATE TABLE text_blk (_row INTEGER, _block TEXT, cat TEXT)")
        conn.executemany(
            "INSERT INTO text_blk VALUES (?, ?, ?)",
            [
                (1, "Fuel (Mtoe)", "Same"),
                (2, "Fuel (Mtoe)", "Other1"),
                (3, "Gen (TWh)", "Same"),
                (4, "Gen (TWh)", "Other2"),
            ],
        )
        conn.execute(
            "CREATE TABLE many_cols (_row INTEGER, other_pct REAL, share REAL, "
            "d1 TEXT, d2 TEXT, d3 TEXT, d4 TEXT, d5 TEXT, d6 TEXT, "
            "s1 INTEGER, s2 INTEGER, s3 INTEGER, s4 INTEGER, s5 INTEGER, s6 INTEGER)"
        )
        conn.executemany(
            "INSERT INTO many_cols VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, 20.0, 0.10, *(["2024-01-10"] * 6), -1, 5, 5, 5, 5, 5),
                (2, 50.0, 0.20, *(["2024-02-10"] * 6), 5, -1, 5, 5, 5, 5),
                (3, 80.0, 0.30, *(["2024-03-10"] * 6), 5, 5, -1, -1, -1, -1),
                (4, 40.0, 0.15, *(["2024-04-10"] * 6), 6, 6, 6, 6, 6, 6),
            ],
        )
        conn.execute("CREATE TABLE fake_tot_col (_row INTEGER, a REAL, b REAL, total REAL)")
        conn.executemany(
            "INSERT INTO fake_tot_col VALUES (?, ?, ?, ?)",
            [
                (i, 10.0, 20.0, 30.0 if i <= 10 else 999.0)
                for i in range(1, 90)
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (1)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "mc_power", "mc_power", "row", 10000,
                (ColumnMeta("_row", "INTEGER"), *(ColumnMeta(f"c{j}", "TEXT") for j in range(1, 7))),
            ),
            TableMeta(
                "pdf_prose", "page 91, table 1", "pdf_table", 2,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("eurostat_2021b_passenger_mobility_statistics_https", "TEXT"),
                    ColumnMeta("other_col", "TEXT"),
                ),
                sheet_name="91:1",
            ),
            TableMeta(
                "text_blk", "text_blk", "sheet_row", 4,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("_block", "TEXT"), ColumnMeta("cat", "TEXT")),
                sheet_name="text_blk",
            ),
            TableMeta(
                "many_cols", "many_cols", "row", 4,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("other_pct", "REAL", unit="%"),
                    ColumnMeta("share", "REAL"),
                    *(ColumnMeta(f"d{j}", "TEXT") for j in range(1, 7)),
                    *(ColumnMeta(f"s{j}", "INTEGER") for j in range(1, 7)),
                ),
            ),
            TableMeta(
                "fake_tot_col", "fake_tot_col", "row", 89,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("a", "REAL"),
                    ColumnMeta("b", "REAL"),
                    ColumnMeta("total", "REAL"),
                ),
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_MC", "mc.sqlite", "sqlite", mc_db, metas, True))]) as sess:
        res_mc = build_shape_notes(
            sess, "Average c1..c6", active_tables=("mc_power",),
            cfg=ShapeNotesConfig(sample_rows=500, vm_steps=350000),
        )
        mc_nm = {m["column"]: m for m in res_mc.to_dict()["tables"][0]["null_markers"]}
        assert len(mc_nm) == 6
        assert all(mc_nm[f"c{j}"]["affected_rows"] == 200 and "sampled_rows" not in mc_nm[f"c{j}"] for j in range(1, 7))

        res_rest = build_shape_notes(
            sess, "Inspect pdf_prose, text_blk, many_cols, fake_tot_col",
            active_tables=("pdf_prose", "text_blk", "many_cols", "fake_tot_col"),
            cfg=ShapeNotesConfig(sample_rows=8, total_max_group_rows=3, max_lines=20, max_chars=4000, max_tokens=1200),
        )
        by_r = {t["table"]: t for t in res_rest.to_dict()["tables"]}
        assert by_r["pdf_prose"]["row_is"] == ""
        assert "eurostat_2021b" not in res_rest.text
        assert "text_blk" in res_rest.text and "distinct units in `_block` labels" in res_rest.text
        mc_u = {u["column"]: u for u in by_r["many_cols"]["units"]}
        assert mc_u["other_pct"]["scale"] == "0_100" and mc_u["share"]["scale"] == ""
        assert "(+1 more)" in res_rest.text
        assert by_r["fake_tot_col"]["total_columns"] == []


def test_d3_r2_adversarial_round_fixes(tmp_path: Path) -> None:
    import sqlite3

    # 1. Slash date starting at '16/12/2006' in sample (a > 12, 2-digit day & month) while later rows are '1/1/2007'
    # MUST verify full table and emit DMY_SLASH_NO_PAD ('D/M/YYYY'), NEVER DMY_SLASH_PAD!
    # Also verify zero raw enum names leak into rendered prose across all slash date patterns.
    hp_dates_csv = "\n".join([
        "rec_id,date,d_pad,d_mdy,d_ambig",
        *[f"R{i},{15 + i}/12/2006,15/06/2024,04/20/2024,04/05/2024" for i in range(1, 6)],
        *[f"R{i},1/1/2007,16/07/2024,05/25/2024,06/07/2024" for i in range(6, 26)],
    ]).encode("utf-8")

    # 2. 1-row proportion groups ('C1': 0.99, 'C2': 1.00) & 1-row table ('Only': 0.99) -> NEVER scale '0_1'!
    prop_1row_grp_csv = b"cat_id,share\nC1,0.99\nC2,1.00\n"
    prop_1row_tbl_csv = b"cat_id,share\nOnly,0.99\n"

    # 3. Wide-year identifier / categorical exclusion ('id_1999..', 'cat_2018..') & prefix-scoped missing year ('2009').
    fake_yr_csv = (
        b"rec_id,id_1999,id_2005,id_2012,cat_2018,cat_2019,cat_2020\n"
        b"R1,A,B,C,Yes,No,Yes\n"
        b"R2,D,E,F,No,Yes,No\n"
        b"R3,G,H,I,Yes,Yes,No\n"
    )
    scoped_gap_csv = (
        b"region,gwh_2008,gwh_2010,gwh_2011,code_2009,imports_2009\n"
        b"North,100.0,120.0,130.0,K1,50.0\n"
        b"South,80.0,90.0,95.0,K2,40.0\n"
    )

    # 4. Single suffix column grammar ('contains', not 'contain').
    one_sfx_csv = b"park_id,flaeche\nP1,2.862 m2\nP2,1.500 m2\nP3,4.100 m2\n"

    sess_csv, _ = _session_from_sources(
        tmp_path,
        {
            "hp_dates.csv": hp_dates_csv,
            "prop_1row_grp.csv": prop_1row_grp_csv,
            "prop_1row_tbl.csv": prop_1row_tbl_csv,
            "fake_yr.csv": fake_yr_csv,
            "scoped_gap.csv": scoped_gap_csv,
            "one_sfx.csv": one_sfx_csv,
        },
        sub="d3_adv_csv",
    )
    with sess_csv:
        res_hp = build_shape_notes(
            sess_csv, "Filter hp_dates by date", active_tables=("hp_dates",),
            cfg=ShapeNotesConfig(sample_rows=5),
        )
        hp_df = {d["column"]: d for d in res_hp.to_dict()["tables"][0]["date_formats"]}
        assert hp_df["date"]["pattern"] == "DMY_SLASH_NO_PAD"
        assert hp_df["date"]["sample"] == "1/1/2007"
        assert "D/M/YYYY" in res_hp.text
        for raw_enum in ("DMY_SLASH_PAD", "DMY_DATETIME", "MDY_SLASH", "AMBIGUOUS_SLASH", "DMY_SLASH_NO_PAD"):
            assert raw_enum not in res_hp.text

        res_p = build_shape_notes(
            sess_csv, "What is the share?", active_tables=("prop_1row_grp", "prop_1row_tbl"),
        )
        for td in res_p.to_dict()["tables"]:
            assert all(u["scale"] == "" for u in td["units"])
        assert "multiply by 100" not in res_p.text

        res_wy = build_shape_notes(
            sess_csv, "Compare years", active_tables=("fake_yr", "scoped_gap"),
        )
        by_wy = {t["table"]: t for t in res_wy.to_dict()["tables"]}
        assert by_wy["fake_yr"]["layout"] == "regular"
        assert by_wy["fake_yr"]["wide_year_groups"] == []
        assert "fake_yr wide year" not in res_wy.text
        assert by_wy["scoped_gap"]["layout"] == "wide_years"
        assert "2009 absent" in res_wy.text

        res_sfx = build_shape_notes(sess_csv, "Area?", active_tables=("one_sfx",))
        assert "TEXT contains numeric strings with unit/punctuation suffixes" in res_sfx.text
        assert "TEXT contain numeric strings with unit/punctuation suffixes" not in res_sfx.text

    # 5. SQLite fixtures for:
    # - cumulative `total_vm_steps` cap across tables & <= 3 queries for 6-col numeric-as-TEXT scan;
    # - regional `_block` ('Espoo', 'Vantaa') neutral note vs incompatible-unit `_block` ('Fuel (Mtoe)', 'Gen (TWh)');
    # - full-table `end_date >= start_date` rejecting inversion at non-null pair #220 (beyond old LIMIT 200);
    # - companion `markers` with 7 columns -> `(+1 more)`;
    # - `q_active` question boosting `nullable_active_end_cols` above `codes` under `max_lines=1`.
    adv_db = tmp_path / "adv.sqlite"
    with sqlite3.connect(adv_db) as conn:
        conn.execute(
            "CREATE TABLE bat_txt (_row INTEGER, c1 TEXT, c2 TEXT, c3 TEXT, c4 TEXT, c5 TEXT, c6 TEXT)"
        )
        conn.executemany(
            "INSERT INTO bat_txt VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(i, *(["?"] * 6 if 600 <= i <= 620 else ["2.5"] * 6)) for i in range(1, 2001)],
        )
        for k in (1, 2, 3):
            conn.execute(f"CREATE TABLE vm_t{k} (_row INTEGER, a TEXT, b TEXT)")
            conn.executemany(
                f"INSERT INTO vm_t{k} VALUES (?, ?, ?)",
                [(i, f"A{i // 2}", f"B{i % 2}") for i in range(1, 2501)],
            )
        conn.execute("CREATE TABLE reg_blk (_row INTEGER, _block TEXT, sector TEXT, gwh REAL)")
        conn.executemany(
            "INSERT INTO reg_blk VALUES (?, ?, ?, ?)",
            [
                (1, "Espoo", "Residential", 100.0),
                (2, "Espoo", "Industry", 50.0),
                (3, "Vantaa", "Residential", 80.0),
                (4, "Vantaa", "Industry", 40.0),
            ],
        )
        conn.execute("CREATE TABLE unit_blk (_row INTEGER, _block TEXT, sector TEXT, val REAL)")
        conn.executemany(
            "INSERT INTO unit_blk VALUES (?, ?, ?, ?)",
            [
                (1, "Fuel (Mtoe)", "Coal", 15.0),
                (2, "Fuel (Mtoe)", "Gas", 25.0),
                (3, "Generation (TWh)", "Coal", 60.0),
                (4, "Generation (TWh)", "Gas", 90.0),
            ],
        )
        conn.execute("CREATE TABLE late_inv (_row INTEGER, start_date TEXT, end_date TEXT)")
        li_rows = []
        for i in range(1, 1201):
            if i <= 960:
                li_rows.append((i, "15/06/2022", None))
            elif i < 1200:
                li_rows.append((i, "15/06/2022", "20/08/2024"))
            else:
                # Pair #240 (beyond old LIMIT 200) has end_date < start_date!
                li_rows.append((i, "15/06/2022", "01/01/2018"))
        conn.executemany("INSERT INTO late_inv VALUES (?, ?, ?)", li_rows)

        conn.execute("CREATE TABLE act_prio (_row INTEGER, zone_type TEXT, entry_date TEXT, end_date TEXT)")
        conn.executemany(
            "INSERT INTO act_prio VALUES (?, ?, ?, ?)",
            [
                (1, "Group", "2020-01-10", None),
                (2, "Area", "2021-02-10", None),
                (3, "Group", "2022-03-10", None),
                (4, "Woodland", "2023-04-10", None),
                (5, "Area", "2019-05-10", "2024-06-01"),
            ],
        )
        conn.execute(
            "CREATE TABLE mk7_sheet (_row INTEGER, c1 REAL, c2 REAL, c3 REAL, c4 REAL, c5 REAL, c6 REAL, c7 REAL)"
        )
        conn.execute("INSERT INTO mk7_sheet VALUES (1, 1, 2, 3, 4, 5, 6, 7)")
        conn.execute("CREATE TABLE markers (_row INTEGER, sheet TEXT, col_name TEXT, marker TEXT)")
        conn.executemany(
            "INSERT INTO markers VALUES (?, ?, ?, ?)",
            [(j, "mk7_sheet", f"c{j}", "[z]") for j in range(1, 8)],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas_adv = (
            TableMeta(
                "bat_txt", "bat_txt", "row", 2000,
                (ColumnMeta("_row", "INTEGER"), *(ColumnMeta(f"c{j}", "TEXT") for j in range(1, 7))),
            ),
            *(
                TableMeta(
                    f"vm_t{k}", f"vm_t{k}", "row", 2500,
                    (ColumnMeta("_row", "INTEGER"), ColumnMeta("a", "TEXT"), ColumnMeta("b", "TEXT")),
                )
                for k in (1, 2, 3)
            ),
            TableMeta(
                "reg_blk", "reg_blk", "sheet_row", 4,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("_block", "TEXT"),
                    ColumnMeta("sector", "TEXT"),
                    ColumnMeta("gwh", "REAL"),
                ),
                sheet_name="reg_blk",
            ),
            TableMeta(
                "unit_blk", "unit_blk", "sheet_row", 4,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("_block", "TEXT"),
                    ColumnMeta("sector", "TEXT"),
                    ColumnMeta("val", "REAL"),
                ),
                sheet_name="unit_blk",
            ),
            TableMeta(
                "late_inv", "late_inv", "row", 1200,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("start_date", "TEXT"), ColumnMeta("end_date", "TEXT")),
            ),
            TableMeta(
                "act_prio", "act_prio", "row", 5,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("zone_type", "TEXT"),
                    ColumnMeta("entry_date", "TEXT"),
                    ColumnMeta("end_date", "TEXT"),
                ),
            ),
            TableMeta(
                "mk7_sheet", "mk7_sheet", "sheet_row", 1,
                (ColumnMeta("_row", "INTEGER"), *(ColumnMeta(f"c{j}", "REAL") for j in range(1, 8))),
                sheet_name="mk7_sheet",
            ),
            TableMeta(
                "markers", "markers", "sheet_row", 7,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("sheet", "TEXT"),
                    ColumnMeta("col_name", "TEXT"),
                    ColumnMeta("marker", "TEXT"),
                ),
                sheet_name="markers",
            ),
        )
        for m in metas_adv:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_ADV", "adv.sqlite", "sqlite", adv_db, metas_adv, False))]) as sess_a:
        # Batched multi-column TEXT check uses <= 3 SQL queries total (sample + totals + 1 batched non-plain scan)!
        traced: list[str] = []
        assert sess_a._conn is not None
        sess_a._conn.set_trace_callback(traced.append)
        try:
            res_bt = build_shape_notes(
                sess_a, "Average c1..c6", active_tables=("bat_txt",),
                cfg=ShapeNotesConfig(sample_rows=100, total_vm_steps=155000),
            )
        finally:
            sess_a._conn.set_trace_callback(None)
        assert len(traced) <= 3
        assert len(res_bt.to_dict()["tables"][0]["null_markers"]) == 6

        # Cumulative `total_vm_steps` stops later tables even when per-query `vm_steps` is high!
        res_tvm = build_shape_notes(
            sess_a, "Check keys", active_tables=("vm_t1", "vm_t2", "vm_t3"),
            cfg=ShapeNotesConfig(sample_rows=50, vm_steps=500000, total_vm_steps=25000),
        )
        by_tvm = {t["table"]: t for t in res_tvm.to_dict()["tables"]}
        assert by_tvm["vm_t3"]["unique_key_cols"] == []

        # Regional _block ('Espoo', 'Vantaa') is neutral (no 'WHERE _block ='), whereas unit_blk warns!
        res_rb = build_shape_notes(sess_a, "Total gwh", active_tables=("reg_blk",))
        assert "'Espoo'" in res_rb.text and "'Vantaa'" in res_rb.text
        assert "WHERE _block =" not in res_rb.text
        assert "before aggregating" not in res_rb.text

        res_ub = build_shape_notes(sess_a, "Total val", active_tables=("unit_blk",))
        assert "distinct units in `_block` labels" in res_ub.text

        # Full-table active end-date check catches inversion at pair #240 (beyond old LIMIT 200)!
        res_li = build_shape_notes(
            sess_a, "Active count?", active_tables=("late_inv",), cfg=ShapeNotesConfig(sample_rows=50),
        )
        assert res_li.to_dict()["tables"][0]["nullable_active_end_cols"] == []
        assert "active" not in res_li.text

        # Companion markers (+1 more) on 7 columns + active question boost under max_lines=1!
        res_mk7 = build_shape_notes(sess_a, "Check mk7_sheet", active_tables=("mk7_sheet",))
        assert "(+1 more)" in res_mk7.text

        res_act = build_shape_notes(
            sess_a, "How many zones are currently active?", active_tables=("act_prio",),
            cfg=ShapeNotesConfig(max_lines=1),
        )
        assert "`end_date` is NULL in 4/5 rows" in res_act.text

    # 6. GTFS under tight `max_tokens=120`: `gtfs_active_services` fits instead of dropping to `agency`!
    gtfs_tight = _make_zip({
        "agency.txt": b"agency_id,agency_name\nA1,TransitA\nA2,TransitB\n",
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\nR2,U2,1\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,WKD,T1,0\nR1,WKD,T2,1\n",
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,S1,1\nT2,25:09:00,25:09:00,S2,1\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"ONE,0,0,0,0,0,1,0,20261205,20261205\n"
            b"WKD,1,1,1,1,1,0,0,20260202,20261212\n"
        ),
        "calendar_dates.txt": (
            b"service_id,date,exception_type\nWKD,20260501,2\nONE,20260601,1\n"
        ),
    })
    sess_gt, _ = _session_from_sources(tmp_path, {"gtfs_tight.zip": gtfs_tight}, sub="d3_adv_gtfs")
    with sess_gt:
        res_gt120 = build_shape_notes(
            sess_gt, "How many trips run on 2026-12-05?",
            cfg=ShapeNotesConfig(max_tokens=120),
        )
        assert "gtfs_active_services" in res_gt120.text


def _unwrap_c6_chunks(obj: object) -> object:
    if isinstance(obj, dict):
        if set(obj) == {"_chunks"} and isinstance(obj["_chunks"], list):
            return "".join(str(x) for x in obj["_chunks"])
        return {k: _unwrap_c6_chunks(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unwrap_c6_chunks(x) for x in obj]
    return obj


def _det_gtfs_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, raw in members.items():
            zi = zipfile.ZipInfo(path, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, raw)
    return buf.getvalue()


def test_d3_r3_c6_32177b1_full_request_snapshot_and_zero_budget_noop(tmp_path: Path) -> None:
    from genai_skopje.answering.config import load_answering_settings
    snap_path = Path(__file__).resolve().parent / "fixtures" / "c6_32177b1_request_bodies.json"
    expected_c6 = _unwrap_c6_chunks(json.loads(snap_path.read_text(encoding="utf-8")))
    assert isinstance(expected_c6, dict)

    actual_bodies: dict[str, list[object]] = {}

    def _exec_default(name: str, files: list[tuple[str, bytes, str]], q: Question, *replies: dict) -> None:
        sc_dir = tmp_path / name
        data_dir = sc_dir / "data"
        out_dir = sc_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        sources = [_write_source(data_dir, fn, raw, sid) for fn, raw, sid in files]
        manifest = {s.source_id: s for s in sources}
        srv = FakeServer()
        try:
            ready(srv, *[_sql_reply(r) for r in replies])
            # Default sql_shape_notes stays False; disable Package B's 7 defaults (36f7e03) to match C6 32177b1:
            assert load_answering_settings().sql_shape_notes is False
            settings = run_settings(
                srv.url,
                sql_date_iso_columns=False,
                question_values=False,
                expected_answer_type=False,
                sql_auto_repair=False,
                share_hundred_hint=False,
                answer_check_number_from_sql=False,
                answer_check_gave_up_with_rows=False,
            )
            assert settings.answering.sql_shape_notes is False
            inputs = RunInputs(
                data_dir, sc_dir / "cache", manifest, settings, load_prompts(), "a" * 40, "gpu", "plat",
            )
            code = run_questions(
                [q], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None,
            )
            assert code == 0
            actual_bodies[name] = list(srv.bodies("/api/chat"))
        finally:
            srv.close()

    _exec_default(
        "multi_csv",
        [
            ("parks.csv", b"park_id,park_name,area_ha\nP1,Meadow,12.5\nP2,Grove,7.0\n", "SRC_P"),
            ("trees.csv", b"tree_id,park_id,height_m\nT1,P1,14.2\nT2,P2,11.0\n", "SRC_T"),
        ],
        Question("q_csv", "c1", "parks", "What is the area_ha of Meadow park?", "", ("SRC_P", "SRC_T")),
        {"action": "sql", "query": "SELECT _row, area_ha FROM parks WHERE park_name = 'Meadow'"},
        {"action": "answer", "text": "The area_ha of Meadow park is 12.5."},
    )
    wb_bytes = xlsx({"Ops": {1: ["Region", "Trips"], 2: ["North", 120], 3: ["South", 80]}})
    _exec_default(
        "workbook_with_doc",
        [
            ("ops.xlsx", wb_bytes, "SRC_WB"),
            ("notes.txt", b"Audit note: North and South trips were verified in June 2026.\n", "SRC_DOC"),
        ],
        Question(
            "q_wb", "c1", "transit",
            "How many trips were recorded in North according to Ops and the audit note?",
            "", ("SRC_WB", "SRC_DOC"),
        ),
        {"action": "sql", "query": "SELECT _row, trips FROM ops WHERE region = 'North'"},
        {"action": "answer", "text": "North recorded 120 trips."},
    )
    gj_bytes = json.dumps({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"zone_id": "Z1"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[21.42, 41.99], [21.43, 41.99], [21.43, 42.00], [21.42, 42.00], [21.42, 41.99]]],
                },
            },
            {
                "type": "Feature",
                "properties": {"zone_id": "Z2"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[21.44, 41.99], [21.45, 41.99], [21.45, 42.00], [21.44, 42.00], [21.44, 41.99]]],
                },
            },
        ],
    }).encode("utf-8")
    _exec_default(
        "spatial_geojson",
        [("zones.geojson", gj_bytes, "SRC_GJ")],
        Question("q_gj", "c1", "geo", "How many zones are in zones.geojson?", "", ("SRC_GJ",)),
        {"action": "sql", "query": "SELECT MIN(_row) AS r, COUNT(*) AS n FROM zones"},
        {"action": "answer", "text": "There are 2 zones."},
    )
    gtfs_bytes = _det_gtfs_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,5A,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\n",
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,ST1,1\nT2,09:00:00,09:00:00,ST1,1\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,0,0,20260301,20260331\n"
        ),
        "calendar_dates.txt": b"service_id,date,exception_type\nS1,20260315,2\n",
    })
    _exec_default(
        "gtfs_feed",
        [("transit.zip", gtfs_bytes, "SRC_GTFS")],
        Question("q_gtfs", "c1", "transit", "How many scheduled trips run on 2026-03-10?", "", ("SRC_GTFS",)),
        {
            "action": "sql",
            "query": (
                "SELECT MIN(t._row) AS r, COUNT(*) AS n FROM trips AS t "
                "WHERE t.service_id IN (SELECT service_id FROM gtfs_active_services WHERE iso_date = '2026-03-10')"
            ),
        },
        {"action": "answer", "text": "There are 2 scheduled trips on 2026-03-10."},
    )
    assert actual_bodies == expected_c6

    # Zero-budget no-op: max_tokens <= 0 / max_chars <= 0 / max_lines <= 0 executes ZERO SQL queries!
    sess_z, _ = _session_from_sources(
        tmp_path, {"parks_z.csv": b"park_id,area_ha\nP1,10.0\nP2,20.0\n"}, sub="d3_r3_zero",
    )
    with sess_z:
        traced_z: list[str] = []
        assert sess_z._conn is not None
        sess_z._conn.set_trace_callback(traced_z.append)
        try:
            for zero_cfg in (
                ShapeNotesConfig(max_tokens=0),
                ShapeNotesConfig(max_chars=0),
                ShapeNotesConfig(max_lines=0),
                ShapeNotesConfig(max_tables=0),
            ):
                assert build_shape_notes(sess_z, "Total area?", cfg=zero_cfg) == ShapeNotesResult("", 0, False, (), ())
        finally:
            sess_z._conn.set_trace_callback(None)
        assert traced_z == []


def _collect_verified_bools(
    obj: object, out: list[tuple[str, object]] | None = None, path: str = "",
) -> list[tuple[str, object]]:
    acc = out if out is not None else []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else k
            if k == "verified" or k.endswith("_verified"):
                acc.append((cur, v))
            _collect_verified_bools(v, acc, cur)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _collect_verified_bools(item, acc, f"{path}[{idx}]")
    return acc


def test_d3_r3_verified_contract_1a_1b_1d_and_mutation_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3
    import genai_skopje.sql.shape_notes as sn_mod

    # 1. Findings 1a, 1b, 1d on multi-thousand-row SQLite tables:
    r3_db = tmp_path / "r3_1abd.sqlite"
    with sqlite3.connect(r3_db) as conn:
        # 1a-i: First 2000 rows are '16/12/2006' (2-digit day & month), rows 2001..2500 are '1/1/2007' (unpadded).
        conn.execute("CREATE TABLE hp_like (_row INTEGER, date TEXT)")
        conn.executemany(
            "INSERT INTO hp_like VALUES (?, ?)",
            [(i, "16/12/2006" if i <= 2000 else "1/1/2007") for i in range(1, 2501)],
        )
        # 1a-ii: Mixed padded ('01/02/2007' with leading zero) + unpadded ('1/1/2007') -> all_match=False, MIXED.
        conn.execute("CREATE TABLE mixed_slash (_row INTEGER, date TEXT)")
        conn.executemany(
            "INSERT INTO mixed_slash VALUES (?, ?)",
            [(i, "1/1/2007" if i <= 2000 else "01/02/2007") for i in range(1, 2101)],
        )
        # 1a-iii: ISO, INT_YYYYMMDD (int & text), DMY_DOT, FISCAL_OR_RANGE_YEAR look uniform in first 2000 rows,
        # but rows 2001..2050 violate the format -> MUST NOT emit uniform date format!
        conn.execute(
            "CREATE TABLE late_bad_dates (_row INTEGER, iso_d TEXT, ymd_t TEXT, dot_d TEXT, fy_d TEXT)"
        )
        conn.executemany(
            "INSERT INTO late_bad_dates VALUES (?, ?, ?, ?, ?)",
            [
                (i, "2026-06-23", "20260623", "23.06.2026", "2021/22")
                if i <= 2000 else (i, "not_iso", "bad_ymd", "bad_dot", "bad_fy")
                for i in range(1, 2051)
            ],
        )
        # 1b: 26,500 rows where 'C' appears ONLY at rows 26,000..26,500 (beyond old 25,000 probe limit),
        # plus explicit `many_code` with 15 distinct values (> max_code_values=12) -> exact count, empty values list.
        conn.execute("CREATE TABLE codes_30k (_row INTEGER, cat_code TEXT, many_code TEXT)")
        conn.executemany(
            "INSERT INTO codes_30k VALUES (?, ?, ?)",
            [
                (
                    i,
                    ("A" if i % 2 == 1 else "B") if i < 26000 else "C",
                    f"K{(i % 15) + 1:02d}",
                )
                for i in range(1, 26501)
            ],
        )
        # 1d: 2,500-row _block table where 'B3' appears at row 2,400; when SQL fails, block_values MUST be ().
        conn.execute("CREATE TABLE blk_2500 (_row INTEGER, _block TEXT, item TEXT, val REAL)")
        conn.executemany(
            "INSERT INTO blk_2500 VALUES (?, ?, ?, ?)",
            [
                (i, "B1" if i <= 1000 else ("B2" if i <= 2300 else "B3"), f"Item_{i % 5}", 10.0)
                for i in range(1, 2501)
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta("hp_like", "hp_like", "row", 2500, (ColumnMeta("_row", "INTEGER"), ColumnMeta("date", "TEXT"))),
            TableMeta(
                "mixed_slash", "mixed_slash", "row", 2100,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("date", "TEXT")),
            ),
            TableMeta(
                "late_bad_dates", "late_bad_dates", "row", 2050,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("iso_d", "TEXT"),
                    ColumnMeta("ymd_t", "TEXT"),
                    ColumnMeta("dot_d", "TEXT"),
                    ColumnMeta("fy_d", "TEXT"),
                ),
            ),
            TableMeta(
                "codes_30k", "codes_30k", "row", 26500,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("cat_code", "TEXT"), ColumnMeta("many_code", "TEXT")),
            ),
            TableMeta(
                "blk_2500", "blk_2500", "sheet_row", 2500,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("_block", "TEXT"),
                    ColumnMeta("item", "TEXT"),
                    ColumnMeta("val", "REAL"),
                ),
                sheet_name="blk_2500",
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_R3", "r3.sqlite", "sqlite", r3_db, metas, False))]) as sess:
        # 1a under exhausted budget (max_queries=1 -> only 2001-row sample read runs, full-table SQL blocked):
        # MUST NOT emit false 'DD/MM/YYYY' from first 2,000 rows!
        res_hp_cut = build_shape_notes(
            sess, "Filter hp_like by date", active_tables=("hp_like",), cfg=ShapeNotesConfig(max_queries=1),
        )
        assert res_hp_cut.text == ""
        assert res_hp_cut.to_dict()["tables"][0]["date_formats"] == []

        # 1a full SQL check: '16/12/2006' has 0 leading zeros ('0[0-9]'), so all 2500 match DMY_SLASH_NO_PAD.
        res_hp_ok = build_shape_notes(sess, "Filter hp_like by date", active_tables=("hp_like",))
        hp_df = res_hp_ok.to_dict()["tables"][0]["date_formats"][0]
        assert hp_df["pattern"] == "DMY_SLASH_NO_PAD"
        assert hp_df["verified"] is True and hp_df["all_match"] is True

        # 1a mixed leading-zero ('01/02/2007') + unpadded ('1/1/2007') -> MIXED, all_match=False, exact counts!
        res_ms = build_shape_notes(sess, "Filter mixed_slash by date", active_tables=("mixed_slash",))
        ms_df = res_ms.to_dict()["tables"][0]["date_formats"][0]
        assert ms_df["verified"] is True and ms_df["all_match"] is False
        assert ms_df["pattern"] == "MIXED"
        assert "2100" in res_ms.text and "100" in res_ms.text

        # 1a ISO / YYYYMMDD / DMY_DOT / fiscal year violated after row 2,000 -> all_match=False, pattern="MIXED"!
        res_lbd = build_shape_notes(sess, "Check dates", active_tables=("late_bad_dates",))
        lbd_dfs = {d["column"]: d for d in res_lbd.to_dict()["tables"][0]["date_formats"]}
        assert set(lbd_dfs) == {"iso_d", "ymd_t", "dot_d", "fy_d"}
        for col_k, df_item in lbd_dfs.items():
            assert df_item["verified"] is True, col_k
            assert df_item["all_match"] is False, col_k
            assert df_item["pattern"] == "MIXED", col_k

        # 1b full-table code domain finds 'C' at row 26,000 + truncated explicit code domain gives count=15, values=[]:
        res_cd = build_shape_notes(sess, "Check cat_code and many_code", active_tables=("codes_30k",))
        cd_map = {c["column"]: c for c in res_cd.to_dict()["tables"][0]["code_domains"]}
        assert cd_map["cat_code"] == {
            "column": "cat_code",
            "values": ["A", "B", "C"],
            "distinct_count": 3,
            "truncated_domain": False,
            "paired_label_col": "",
            "pairs": [],
            "verified": True,
        }
        assert cd_map["many_code"] == {
            "column": "many_code",
            "values": [],
            "distinct_count": 15,
            "truncated_domain": True,
            "paired_label_col": "",
            "pairs": [],
            "verified": True,
        }
        assert "'C'" in res_cd.text
        assert "15 distinct values" in res_cd.text
        assert "'K01'" not in res_cd.text

        # 1d _block when SQL fails (max_queries=1) -> block_values=(), blocks_verified=False, zero _block note!
        res_blk_cut = build_shape_notes(
            sess, "Sum val", active_tables=("blk_2500",), cfg=ShapeNotesConfig(max_queries=1),
        )
        blk_t_cut = res_blk_cut.to_dict()["tables"][0]
        assert blk_t_cut["block_values"] == []
        assert blk_t_cut["blocks_verified"] is False
        assert res_blk_cut.text == ""

        res_blk_ok = build_shape_notes(sess, "Sum val", active_tables=("blk_2500",))
        blk_t_ok = res_blk_ok.to_dict()["tables"][0]
        assert blk_t_ok["block_values"] == ["B1", "B2", "B3"]
        assert blk_t_ok["blocks_verified"] is True

    # 2. Mutation-style guard ("ниту еден непроверен факт во промптот"):
    # Direct gate on _NoteItem.verified: unverified items NEVER pass _rank_notes or _render_notes_within_budget!
    unv_item = sn_mod._NoteItem(priority=99, line="- fake: unverified fact.", category="nulls", table="t")
    assert unv_item.verified is False
    assert sn_mod._rank_notes([unv_item], "question", None, None, (), {}, {"t": 0}) == []
    assert sn_mod._render_notes_within_budget([unv_item], ShapeNotesConfig(), load_packing_settings()) == ("", 0, False)

    # Rich multi-table + GTFS session where every detector would fire if verified:
    gtfs_m = _det_gtfs_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,5A,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\n",
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,ST1,1\nT2,25:10:00,25:10:00,ST1,1\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,0,0,20260301,20260331\n"
        ),
        "calendar_dates.txt": b"service_id,date,exception_type\nS1,20260315,2\n",
    })
    rich_mut_csv = (
        b"zone_id,order_id,ev_date,kw,v_num,share_pct,c_2021,c_2022,c_2023\n"
        b"Z1,ORD1,14/1/2024,10.0,-9999,25.0,10,20,30\n"
        b"Z2,ORD1,15/1/2024,?,5,35.0,15,25,40\n"
        b"Z3,ORD2,16/1/2024,12.0,8,45.0,20,30,50\n"
        b"Total,ORD2,17/1/2024,22.0,13,100.0,45,75,120\n"
    )
    sess_mut, _ = _session_from_sources(
        tmp_path, {"gtfs_m.zip": gtfs_m, "rich_mut.csv": rich_mut_csv}, sub="d3_r3_mut",
    )
    with sess_mut:
        # Baseline: verified facts DO fire and EVERY emitted fact has verified=True!
        res_base = build_shape_notes(
            sess_mut, "Total kw and scheduled trips?", cfg=ShapeNotesConfig(max_tables=8),
        )
        assert res_base.text.startswith("Data shape:\n- ")
        base_flags = _collect_verified_bools(res_base.to_dict())
        assert len(base_flags) >= 8
        for path_k, val_b in base_flags:
            if path_k.endswith(".verified"):
                assert val_b is True, f"Unverified item leaked into result: {path_k}"

        # Mutate _QueryBudget.fetch_all so `last_ok` stays False even though rows are returned!
        orig_fetch_all = sn_mod._QueryBudget.fetch_all

        def _mutated_unverified_fetch_all(
            self_qb: sn_mod._QueryBudget, sql: str, params: tuple[object, ...] = (), *, vm_cap: int | None = None,
        ) -> list[tuple[object, ...]]:
            rows_out = orig_fetch_all(self_qb, sql, params, vm_cap=vm_cap)
            self_qb.last_ok = False
            return rows_out

        monkeypatch.setattr(sn_mod._QueryBudget, "fetch_all", _mutated_unverified_fetch_all)
        res_mut = build_shape_notes(
            sess_mut, "Total kw and scheduled trips?", cfg=ShapeNotesConfig(max_tables=8),
        )
        assert res_mut.text == ""
        assert res_mut.tokens == 0
        mut_flags = _collect_verified_bools(res_mut.to_dict())
        assert len(mut_flags) >= 5
        assert all(val_b is False for _, val_b in mut_flags), mut_flags


def test_d3_r3_zero_interpretations_1c_floor_and_no_generic_col(tmp_path: Path) -> None:
    import re

    repo_root = Path(__file__).resolve().parents[2]
    lex_src = (repo_root / "src" / "genai_skopje" / "sql" / "shape_lexicon.toml").read_text(encoding="utf-8")
    sn_src = (repo_root / "src" / "genai_skopje" / "sql" / "shape_notes.py").read_text(encoding="utf-8")
    assert "signed_measure_tokens" not in lex_src
    assert "signed_measure_tokens" not in sn_src

    banned_re = re.compile(
        r"\b(?:missing|sentinel|filter|where|exclude|use|never|multiply|invalid|prefer|should|must|caution|unended)\b"
        r"|!=|not\s+in\b|do\s+not\b|count\s*\(\s*distinct|cast\s*\(|active/unended|indicates\s+active",
        re.IGNORECASE,
    )

    # 1c: `floor` with -1 in 10 rows and 0..12 in 990 rows -> bare SQL fact, documented_in_source=False!
    floor_lines = ["bldg_id,floor", *[f"B{i},-1" for i in range(1, 11)]]
    floor_lines.extend(f"B{i},{(i - 11) % 13}" for i in range(11, 1001))
    floor_csv = ("\n".join(floor_lines) + "\n").encode("utf-8")

    # Multi-column ISO_TIMESTAMP, multi-column numeric -1, multi-column text '?', text suffixes,
    # active end_date, totals, % and 0..1 scales, spatial GeoJSON, and GTFS — NONE with a column named `col`!
    all_shapes_csv = (
        b"item_id,order_id,ts_a,ts_b,start_date,end_date,m_txt1,m_txt2,"
        b"s_num1,s_num2,sfx_m,share_pct,part_a,part_b,total\n"
        b"I1,ORD1,2026-06-23 08:00:00,2026-06-23 09:00:00,2021-01-10,,10.5,20.0,-1,5,12m2,25.0,10,20,30\n"
        b"I2,ORD1,2026-06-24 08:00:00,2026-06-24 09:00:00,2021-02-10,,?,22.0,4,-1,15m2,35.0,15,25,40\n"
        b"I3,ORD2,2026-06-25 08:00:00,2026-06-25 09:00:00,2021-03-10,,12.0,?,6,8,18m2,45.0,20,30,50\n"
        b"I4,ORD2,2026-06-26 08:00:00,2026-06-26 09:00:00,2021-04-10,,14.0,18.0,7,9,20m2,55.0,25,35,60\n"
        b"Total,ORD3,2026-06-27 08:00:00,2026-06-27 09:00:00,2020-01-10,"
        b"2024-05-01,36.5,60.0,16,21,65m2,100.0,70,110,180\n"
    )
    gtfs_b = _det_gtfs_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,5A,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\n",
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,ST1,1\nT2,25:10:00,25:10:00,ST1,1\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,0,0,20260301,20260331\n"
        ),
        "calendar_dates.txt": b"service_id,date,exception_type\nS1,20260315,2\n",
    })
    gj_b = json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"zone_id": "Z1"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[21.42, 41.99], [21.43, 41.99], [21.43, 42.00], [21.42, 42.00], [21.42, 41.99]]],
            },
        }],
    }).encode("utf-8")

    data_dir = tmp_path / "data_r3_bare"
    srcs = [
        _write_source(data_dir, "buildings.csv", floor_csv, "SRC_B1"),
        _write_source(data_dir, "all_shapes.csv", all_shapes_csv, "SRC_B2"),
        _write_source(data_dir, "gtfs_b.zip", gtfs_b, "SRC_B3"),
        _write_source(data_dir, "zones_b.geojson", gj_b, "SRC_B4"),
    ]
    store = SqlStore(
        data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache_r3_bare", spatial_geom=True,
    )
    tabular = [(f"S{i}", store.materialize(s)) for i, s in enumerate(srcs, start=1)]

    with SqlSession(tabular, gtfs_trips_view=True, spatial_functions=True) as sess:
        res_fl = build_shape_notes(sess, "Average floor?", active_tables=("buildings",))
        fl_nm = res_fl.to_dict()["tables"][0]["null_markers"]
        assert len(fl_nm) == 1
        assert fl_nm[0]["column"] == "floor"
        assert fl_nm[0]["documented_in_source"] is False
        assert fl_nm[0]["verified"] is True
        assert "`floor` has `-1` in 10 rows; all other 990 non-null values are >= 0 (in [0, 12])" in res_fl.text
        assert banned_re.search(res_fl.text) is None

        res_full = build_shape_notes(
            sess, "Inspect all tables and GTFS",
            cfg=ShapeNotesConfig(max_tables=12, max_lines=48, max_chars=8000, max_tokens=2000),
        )
        assert res_full.text.startswith("Data shape:\n- ")
        bad_m = banned_re.search(res_full.text)
        assert bad_m is None, f"Banned directive/interpretation {bad_m.group(0)!r} in:\n{res_full.text}"
        assert re.search(r"\bcol\b", res_full.text) is None, f"Generic `col` leaked in:\n{res_full.text}"


def test_d3_r3_per_table_budget_lookup_tables_with_large_census_and_batching(tmp_path: Path) -> None:
    import sqlite3

    f2_db = tmp_path / "f2_census_lookup.sqlite"
    n_census = 2400
    p_cols = [f"p{k:02d}_id" for k in range(1, 15)]
    c_cols = [f"cat_{k:02d}" for k in range(1, 13)]
    with sqlite3.connect(f2_db) as conn:
        census_ddl_cols = ", ".join([
            "_row INTEGER", "tree_id TEXT",
            *(f"{pc} TEXT" for pc in p_cols),
            *(f"{cc} TEXT" for cc in c_cols),
            "date_planted TEXT", "pct_canopy REAL", "pct_imperv REAL", "dbh_cm REAL",
        ])
        conn.execute(f"CREATE TABLE census ({census_ddl_cols})")
        placeholders = ", ".join(["?"] * (2 + len(p_cols) + len(c_cols) + 4))
        conn.executemany(
            f"INSERT INTO census VALUES ({placeholders})",
            [
                (
                    i, f"TR_{i}",
                    *(f"P{k}_{i % (k + 3)}" for k in range(1, 15)),
                    *(("Alive" if i % 2 else "Stump") if k <= 4 else f"V{i % 20}" for k in range(1, 13)),
                    "14/1/2015", 25.0 + (i % 40), 15.0 + (i % 30), 18.5,
                )
                for i in range(1, n_census + 1)
            ],
        )
        conn.execute("CREATE TABLE cb501 (_row INTEGER, rec_id TEXT, district_id TEXT, ev_date TEXT, kw TEXT)")
        conn.executemany(
            "INSERT INTO cb501 VALUES (?, ?, ?, ?, ?)",
            [(i, f"A{i}", f"D{i % 8}", "2024-05-10", "?" if i % 20 == 0 else "4.5") for i in range(1, 1501)],
        )
        conn.execute("CREATE TABLE cb502 (_row INTEGER, rec_id TEXT, zone_id TEXT, ev_date TEXT, floor INTEGER)")
        conn.executemany(
            "INSERT INTO cb502 VALUES (?, ?, ?, ?, ?)",
            [(i, f"B{i}", f"Z{i % 6}", "2024-06-15", -1 if i <= 10 else (i % 10)) for i in range(1, 1501)],
        )
        conn.execute("CREATE TABLE species_lookup (_row INTEGER, spc_code TEXT, spc_name TEXT, status TEXT)")
        conn.executemany(
            "INSERT INTO species_lookup VALUES (?, ?, ?, ?)",
            [
                (1, "QURU", "Northern red oak", "Native"),
                (2, "ACPL", "Norway maple", "Introduced"),
                (3, "PLAC", "London planetree", "Introduced"),
                (4, "GLTR", "Honeylocust", "Native"),
            ],
        )
        conn.execute(
            "CREATE TABLE borough_lookup (_row INTEGER, boro_name TEXT, part_a REAL, part_b REAL, total REAL)"
        )
        conn.executemany(
            "INSERT INTO borough_lookup VALUES (?, ?, ?, ?, ?)",
            [
                (1, "North", 10.0, 20.0, 30.0),
                (2, "South", 15.0, 25.0, 40.0),
                (3, "West", 5.0, 10.0, 15.0),
                (4, "Total", 30.0, 55.0, 85.0),
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        m_census = TableMeta(
            "census", "census", "row", n_census,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("tree_id", "TEXT"),
                *(ColumnMeta(pc, "TEXT") for pc in p_cols),
                *(ColumnMeta(cc, "TEXT") for cc in c_cols),
                ColumnMeta("date_planted", "TEXT"),
                ColumnMeta("pct_canopy", "REAL", unit="%"),
                ColumnMeta("pct_imperv", "REAL", unit="%"),
                ColumnMeta("dbh_cm", "REAL"),
            ),
        )
        m_cb1 = TableMeta(
            "cb501", "cb501", "row", 1500,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("rec_id", "TEXT"),
                ColumnMeta("district_id", "TEXT"),
                ColumnMeta("ev_date", "TEXT"),
                ColumnMeta("kw", "TEXT"),
            ),
        )
        m_cb2 = TableMeta(
            "cb502", "cb502", "row", 1500,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("rec_id", "TEXT"),
                ColumnMeta("zone_id", "TEXT"),
                ColumnMeta("ev_date", "TEXT"),
                ColumnMeta("floor", "INTEGER"),
            ),
        )
        m_spc = TableMeta(
            "species_lookup", "species_lookup", "row", 4,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("spc_code", "TEXT"),
                ColumnMeta("spc_name", "TEXT"),
                ColumnMeta("status", "TEXT"),
            ),
        )
        m_boro = TableMeta(
            "borough_lookup", "borough_lookup", "row", 4,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("boro_name", "TEXT"),
                ColumnMeta("part_a", "REAL"),
                ColumnMeta("part_b", "REAL"),
                ColumnMeta("total", "REAL"),
            ),
        )
        metas = (m_census, m_cb1, m_cb2, m_spc, m_boro)
        for m in metas:
            _write_meta(conn, m)

    active_order = ("census", "cb501", "cb502", "species_lookup", "borough_lookup")
    with SqlSession([("S1", SourceSql("SRC_F2", "f2.sqlite", "sqlite", f2_db, metas, False))]) as sess:
        # 1. Multi-column batching on 32-column `census`: <= 8 SQL queries total (never 40+ per-column queries)!
        traced_c: list[str] = []
        assert sess._conn is not None
        sess._conn.set_trace_callback(traced_c.append)
        try:
            res_c = build_shape_notes(
                sess, "Count trees and check canopy", active_tables=("census",),
                cfg=ShapeNotesConfig(sample_rows=200),
            )
        finally:
            sess._conn.set_trace_callback(None)
        assert len(traced_c) <= 8, f"Expected <= 8 batched queries on census, got {len(traced_c)}"
        c_tbl = res_c.to_dict()["tables"][0]
        assert c_tbl["verified"] is True
        assert c_tbl["unique_key_cols"] == ["tree_id"]
        assert len(c_tbl["many_to_one_keys"]) == 14
        assert len(c_tbl["code_domains"]) == 4

        # 2. Lookup tables receive verified facts despite `census` being first, even under max_queries=8!
        res_tight_q = build_shape_notes(
            sess, "What is the total in borough_lookup and spc_code in species_lookup?",
            active_tables=active_order,
            cfg=ShapeNotesConfig(sample_rows=200, max_queries=8, max_tables=6),
        )
        tight_tables = res_tight_q.to_dict()["tables"]
        assert [t["table"] for t in tight_tables] == list(active_order)
        by_tq = {t["table"]: t for t in tight_tables}
        assert by_tq["species_lookup"]["verified"] is True
        assert by_tq["species_lookup"]["code_domains"][0]["paired_label_col"] == "spc_name"
        assert by_tq["borough_lookup"]["verified"] is True
        assert by_tq["borough_lookup"]["total_rows"][0]["values"] == ["Total"]
        assert by_tq["borough_lookup"]["total_columns"][0]["column"] == "total"
        assert "species_lookup" in res_tight_q.text and "borough_lookup" in res_tight_q.text

        # 3. Same guarantee under tight total_vm_steps=30000 (where `census` alone would exceed 30k VM steps):
        res_tight_vm = build_shape_notes(
            sess, "Check species_lookup and borough_lookup",
            active_tables=active_order,
            cfg=ShapeNotesConfig(sample_rows=200, vm_steps=500000, total_vm_steps=30000, max_tables=6),
        )
        by_tvm = {t["table"]: t for t in res_tight_vm.to_dict()["tables"]}
        assert by_tvm["species_lookup"]["verified"] is True
        assert by_tvm["borough_lookup"]["verified"] is True

        # 4. Under default query/VM budgets, carry-over from the 2 tiny lookups lets ALL 5 tables verify!
        traced_all: list[str] = []
        sess._conn.set_trace_callback(traced_all.append)
        try:
            res_all5 = build_shape_notes(
                sess, "Inspect all 5 tables",
                active_tables=active_order,
                cfg=ShapeNotesConfig(sample_rows=200, max_tables=6, max_lines=32, max_chars=6000, max_tokens=1800),
            )
        finally:
            sess._conn.set_trace_callback(None)
        assert len(traced_all) <= 24, f"Expected <= 24 queries across all 5 tables, got {len(traced_all)}"
        for t5 in res_all5.to_dict()["tables"]:
            assert t5["verified"] is True, t5["table"]


def test_d3_r3_sampled_sql_branches_for_dates_units_spatial_gtfs_and_codes(
    tmp_path: Path, monkeypatch: object,
) -> None:
    import sqlite3
    from dataclasses import dataclass
    import genai_skopje.sql.shape_notes as sn_mod

    @dataclass(frozen=True)
    class _Flt:
        target: str = "geom_area_m2"
        period: str = ""
        condition: str = ""

    @dataclass(frozen=True)
    class _Prt:
        op: str = "SHARE"
        entity: str = "zone"
        measure: str = "geom_area_m2"
        unit: str = "%"
        filters: tuple[_Flt, ...] = (_Flt(),)

    @dataclass(frozen=True)
    class _D1:
        answer_type: str = "number"
        parts: tuple[_Prt, ...] = (_Prt(),)

    cov_db = tmp_path / "cov_branches.sqlite"
    with sqlite3.connect(cov_db) as conn:
        # 1. Sampled total_columns + NULL row + EAV row_unit_map + sampled INT_YYYYMMDD + MIXED INT date + null markers
        conn.execute(
            "CREATE TABLE samp_mix (_row INTEGER, ind_name TEXT, part_a REAL, part_b REAL, total REAL, "
            "obs_date INTEGER, mix_date INTEGER, low_int_date INTEGER, m_a TEXT, m_b TEXT, "
            "iso_mix TEXT, dot_mix TEXT, low_txt_date TEXT, hc_ts TEXT, hc_dmy TEXT, hc_mix TEXT, hc_bad TEXT)"
        )
        conn.executemany(
            "INSERT INTO samp_mix VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    i,
                    "Energy (GWh)" if i % 2 else "Area (ha)",
                    None if i == 1 else float(i),
                    None if i == 1 else float(i * 2),
                    None if i == 1 else float(i * 3),
                    20240100 + i,
                    99 if i == 12 else (20240200 + i),
                    20240300 + i if i <= 3 else 50,
                    "?" if i == 5 else f"{i}.5",
                    "?" if i == 6 else f"{i}.2",
                    "2024-03-01" if i <= 6 else "2024-03-02T10:00:00",
                    "01.04.2024" if i <= 4 else "2.4.2024",
                    "2024-08-01" if i <= 6 else "other_text",
                    f"2024-05-{i:02d}T12:{i:02d}:00",
                    f"{12 + i}/05/2024 12:{i:02d}:00",
                    "bad" if i == 12 else f"2024-06-{i:02d}T08:{i:02d}:00",
                    f"2024-07-{i:02d}T09:00:00" if i <= 3 else f"nota_date_{i}",
                )
                for i in range(1, 13)
            ],
        )
        # 2. Spatial tables: sampled SRID, sampled CRS URL, and sampled bbox_min_x..bbox_max_y + rejected -1 sentinel
        conn.execute("CREATE TABLE sp_srid (_row INTEGER, geom_wkt TEXT, geom_area_m2 REAL)")
        conn.executemany(
            "INSERT INTO sp_srid VALUES (?, ?, ?)",
            [(i, f"SRID=25832;POINT ({500000 + i} 6000000)", 100.0 * i) for i in range(1, 7)],
        )
        conn.execute("CREATE TABLE sp_crs (_row INTEGER, geom_wkt TEXT, geom_length_m REAL)")
        conn.executemany(
            "INSERT INTO sp_crs VALUES (?, ?, ?)",
            [
                (i, f"CRS=EPSG%3A3035;LINESTRING ({4000000 + i} 3000000, 4000010 3000010)", 50.0 * i)
                for i in range(1, 7)
            ],
        )
        conn.execute(
            "CREATE TABLE sp_bbox (_row INTEGER, geom_area_m2 REAL, bin_flag INTEGER, "
            "bbox_min_x REAL, bbox_max_x REAL, bbox_min_y REAL, bbox_max_y REAL)"
        )
        conn.executemany(
            "INSERT INTO sp_bbox VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(i, 250.0 * i, -1 if i == 1 else (i % 2), 21.4, 21.5, 41.9, 42.0) for i in range(1, 7)],
        )
        # 3. Block table with (2020) non-unit paren + NULL _block/measure row + code_domains trunc on is_complete
        conn.execute("CREATE TABLE blk_cov (_row INTEGER, _block TEXT, cat_code TEXT, val REAL)")
        conn.executemany(
            "INSERT INTO blk_cov VALUES (?, ?, ?, ?)",
            [
                (1, "Part (GWh) (2020)", "C1", 10.0),
                (2, "Part (GWh) (2020)", "C2", None),
                (3, "Other (TJ)", "C3", 20.0),
                (4, "Other (TJ)", "C4", 30.0),
                (5, None, "C1", 5.0),
            ],
        )
        conn.execute("CREATE TABLE sp_ctx (_row INTEGER, geom_area_m2 REAL)")
        conn.executemany("INSERT INTO sp_ctx VALUES (?, ?)", [(i, 120.0 * i) for i in range(1, 6)])
        # 4. Minimal GTFS feed with stops + gtfs_active_services view only (no calendar/calendar_dates/trips)
        conn.execute("CREATE TABLE stops (_row INTEGER, stop_id TEXT, stop_name TEXT)")
        conn.executemany("INSERT INTO stops VALUES (?, ?, ?)", [(1, "S1", "Central"), (2, "S2", "North")])
        conn.execute("CREATE VIEW gtfs_active_services AS SELECT 'SVC1' AS service_id, '2024-05-01' AS iso_date")

        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "samp_mix", "samp_mix", "row", 12,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("ind_name", "TEXT"),
                    ColumnMeta("part_a", "REAL"),
                    ColumnMeta("part_b", "REAL"),
                    ColumnMeta("total", "REAL"),
                    ColumnMeta("obs_date", "INTEGER"),
                    ColumnMeta("mix_date", "INTEGER"),
                    ColumnMeta("low_int_date", "INTEGER"),
                    ColumnMeta("m_a", "TEXT"),
                    ColumnMeta("m_b", "TEXT"),
                    ColumnMeta("iso_mix", "TEXT"),
                    ColumnMeta("dot_mix", "TEXT"),
                    ColumnMeta("low_txt_date", "TEXT"),
                    ColumnMeta("hc_ts", "TEXT"),
                    ColumnMeta("hc_dmy", "TEXT"),
                    ColumnMeta("hc_mix", "TEXT"),
                    ColumnMeta("hc_bad", "TEXT"),
                ),
            ),
            TableMeta(
                "sp_srid", "sp_srid", "row", 6,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("geom_wkt", "TEXT"), ColumnMeta("geom_area_m2", "REAL")),
            ),
            TableMeta(
                "sp_crs", "sp_crs", "row", 6,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("geom_wkt", "TEXT"), ColumnMeta("geom_length_m", "REAL")),
            ),
            TableMeta(
                "sp_bbox", "sp_bbox", "row", 6,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("geom_area_m2", "REAL"),
                    ColumnMeta("bin_flag", "INTEGER"),
                    ColumnMeta("bbox_min_x", "REAL"),
                    ColumnMeta("bbox_max_x", "REAL"),
                    ColumnMeta("bbox_min_y", "REAL"),
                    ColumnMeta("bbox_max_y", "REAL"),
                ),
            ),
            TableMeta(
                "blk_cov", "blk_cov", "row", 5,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("_block", "TEXT"),
                    ColumnMeta("cat_code", "TEXT"),
                    ColumnMeta("val", "REAL"),
                ),
            ),
            TableMeta(
                "stops", "stops.txt", "row", 2,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("stop_id", "TEXT"), ColumnMeta("stop_name", "TEXT")),
                member_path="stops.txt",
            ),
            TableMeta(
                "sp_ctx", "sp_ctx", "row", 5,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("geom_area_m2", "REAL")),
                title="Zones · CRS from context: EPSG:3879",
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    monkeypatch.setattr(sn_mod, "_DATE_GROUP_LIMIT", 4)  # type: ignore[attr-defined]
    fake_hv = (("gtfs_active_services", ("service_id", "iso_date"), "SELECT 1"),)
    with SqlSession([("S1", SourceSql("SRC_COV", "cov.sqlite", "sqlite", cov_db, metas, False))]) as sess:
        monkeypatch.setattr(type(sess), "helper_views", property(lambda _self: fake_hv))  # type: ignore[attr-defined]
        res_m = build_shape_notes(
            sess,
            "Compare total and spatial area",
            active_tables=("samp_mix", "sp_srid", "sp_crs", "sp_bbox"),
            d1=_D1(),
            d1_bindings=({"table": ""}, {"table": "sp_srid", "column": "geom_area_m2"}),
            cfg=ShapeNotesConfig(
                sample_rows=4, total_max_group_rows=0,
                max_tables=6, max_lines=32, max_chars=8000, max_tokens=2000,
            ),
        )
        by_m = {t["table"]: t for t in res_m.to_dict()["tables"]}
        assert by_m["samp_mix"]["total_columns"][0]["column"] == "total"
        assert not any(u["unit"] == "varies_by_row" for u in by_m["samp_mix"]["units"])
        df_m = {d["column"]: d for d in by_m["samp_mix"]["date_formats"]}
        assert df_m["obs_date"]["pattern"] == "INT_YYYYMMDD" and df_m["obs_date"]["all_match"] is True
        assert df_m["mix_date"]["pattern"] == "MIXED" and df_m["mix_date"]["all_match"] is False
        assert df_m["iso_mix"]["pattern"] == "MIXED" and df_m["dot_mix"]["pattern"] == "MIXED"
        assert df_m["hc_ts"]["pattern"] == "ISO_TIMESTAMP"
        assert df_m["hc_dmy"]["pattern"] == "DMY_DATETIME"
        assert df_m["hc_mix"]["pattern"] == "MIXED"
        assert "hc_bad" not in df_m
        assert by_m["sp_srid"]["crs"] == "EPSG:25832" and by_m["sp_srid"]["crs_verified"] is True
        assert by_m["sp_crs"]["crs"] == "EPSG:3035" and by_m["sp_crs"]["crs_verified"] is True
        assert by_m["sp_bbox"]["crs"] == "" and by_m["sp_bbox"]["crs_verified"] is False
        assert "bbox within [-180,180]×[-90,90]" in res_m.text
        assert "EPSG:4326" not in res_m.text

        # Complete-sample truncated code domain + block units + minimal GTFS view
        res_b = build_shape_notes(
            sess,
            "Active service dates and blocks",
            active_tables=("blk_cov", "stops"),
            cfg=ShapeNotesConfig(sample_rows=10, max_code_values=2, max_tables=6),
        )
        by_b = {t["table"]: t for t in res_b.to_dict()["tables"]}
        assert by_b["blk_cov"]["code_domains"][0]["truncated_domain"] is True
        assert "distinct units in `_block` labels" in res_b.text
        assert res_b.to_dict()["gtfs"][0]["verified"] is True
        assert "lists active service dates" in res_b.text

        # Sampled block table when query budget expires right before _verify_block_trap (max_queries=3)
        res_blk_q3 = build_shape_notes(
            sess, "Check blk_cov", active_tables=("blk_cov",),
            cfg=ShapeNotesConfig(sample_rows=2, total_max_group_rows=0, max_queries=3),
        )
        assert res_blk_q3.to_dict()["tables"][0]["blocks_verified"] is True

        # Context CRS verified when SQL probe runs vs unverified when max_queries=1, plus high-card date budget cut
        res_ctx_ok = build_shape_notes(sess, "Area?", active_tables=("sp_ctx",), cfg=ShapeNotesConfig(sample_rows=2))
        assert res_ctx_ok.to_dict()["tables"][0]["crs"] == "EPSG:3879"
        res_ctx_cut = build_shape_notes(
            sess, "Area?", active_tables=("sp_ctx",), cfg=ShapeNotesConfig(sample_rows=2, max_queries=1),
        )
        assert res_ctx_cut.to_dict()["tables"][0]["crs"] == ""
        res_hc_cut = build_shape_notes(
            sess, "Dates?", active_tables=("samp_mix",), cfg=ShapeNotesConfig(sample_rows=4, max_queries=4),
        )
        assert res_hc_cut.to_dict()["tables"][0]["verified"] is True


def test_d3_r3_code_domain_sample_bijection_precheck_and_large_table_vm_efficiency(
    tmp_path: Path,
) -> None:
    import sqlite3

    opt_db = tmp_path / "code_opt.sqlite"
    flag_cols = [f"flag_{k:02d}" for k in range(1, 13)]
    with sqlite3.connect(opt_db) as conn:
        ddl = ", ".join([
            "_row INTEGER", "rec_id TEXT", "nta_code TEXT", "nta_name TEXT",
            *(f"{fc} TEXT" for fc in flag_cols),
        ])
        conn.execute(f"CREATE TABLE wide_codes ({ddl})")
        ph = ", ".join(["?"] * (4 + len(flag_cols)))
        conn.executemany(
            f"INSERT INTO wide_codes VALUES ({ph})",
            [
                (
                    i, f"R{i}", f"N{i % 3}", f"Neighborhood {i % 3}",
                    *(("Yes" if (i + k) % 2 else "No") for k in range(1, 13)),
                )
                for i in range(1, 3001)
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        meta = TableMeta(
            "wide_codes", "wide_codes", "row", 3000,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("rec_id", "TEXT"),
                ColumnMeta("nta_code", "TEXT"),
                ColumnMeta("nta_name", "TEXT"),
                *(ColumnMeta(fc, "TEXT") for fc in flag_cols),
            ),
        )
        _write_meta(conn, meta)

    with SqlSession([("S1", SourceSql("SRC_OPT", "opt.sqlite", "sqlite", opt_db, (meta,), False))]) as sess:
        traced: list[str] = []
        assert sess._conn is not None
        sess._conn.set_trace_callback(traced.append)
        try:
            # Under tight vm_steps=190_000, zero-func SELECT DISTINCT verifies all code domains,
            # and sample bijection precheck runs SQL pair verification ONLY for `nta_code` (not 12 `flag_*` cols).
            res = build_shape_notes(
                sess, "Check codes in wide_codes",
                cfg=ShapeNotesConfig(sample_rows=100, vm_steps=190000),
            )
        finally:
            sess._conn.set_trace_callback(None)
        pair_queries = [q for q in traced if "COALESCE(" in q and "SELECT DISTINCT" in q]
        assert len(pair_queries) == 1, f"Expected 1 SQL bijection check (nta_code), got {len(pair_queries)}"
        cd_map = {c["column"]: c for c in res.to_dict()["tables"][0]["code_domains"]}
        assert cd_map["nta_code"]["paired_label_col"] == "nta_name"
        assert "flag_01" in cd_map and cd_map["flag_01"]["verified"] is True


def test_d3_r3_rev_f1_long_table_per_row_units_full_table_sql_check(tmp_path: Path) -> None:
    import sqlite3

    f1_db = tmp_path / "f1_long_units.sqlite"
    with sqlite3.connect(f1_db) as conn:
        for tname in ("eav_extra_unit", "eav_diluted"):
            conn.execute(f"CREATE TABLE {tname} (_row INTEGER, region TEXT, metric TEXT, val REAL)")
        rows_extra = [
            (i, f"R{(i - 1) // 2}", "Energy (GWh)" if i % 2 else "Area (ha)", float(i))
            for i in range(1, 5001)
        ] + [(5000 + k, f"R{k}", "Power (MW)", 99.0) for k in range(1, 6)]
        conn.executemany("INSERT INTO eav_extra_unit VALUES (?, ?, ?, ?)", rows_extra)

        rows_diluted = [
            (i, f"R{(i - 1) // 2}", "Energy (GWh)" if i % 2 else "Area (ha)", float(i))
            for i in range(1, 5001)
        ] + [(5000 + k, f"R{k}", f"PlainMetric_{k:02d}", 10.0) for k in range(1, 31)]
        conn.executemany("INSERT INTO eav_diluted VALUES (?, ?, ?, ?)", rows_diluted)

        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        cols_eav = (
            ColumnMeta("_row", "INTEGER"),
            ColumnMeta("region", "TEXT"),
            ColumnMeta("metric", "TEXT"),
            ColumnMeta("val", "REAL"),
        )
        metas = (
            TableMeta("eav_extra_unit", "eav_extra_unit", "row", len(rows_extra), cols_eav),
            TableMeta("eav_diluted", "eav_diluted", "row", len(rows_diluted), cols_eav),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession(
        [("S1", SourceSql("SRC_F1L", "f1.sqlite", "sqlite", f1_db, metas, False))],
        long_tables=True,
        distinct_sample_rows=5000,
    ) as sess:
        # Package C reads the keys of a table longer than the sample from the full table: `eav_diluted` has
        # more keys than `long_max_keys` and is no long table, and `eav_extra_unit` keeps the late key.
        assert "eav_extra_unit" in sess.long_tables and "eav_diluted" not in sess.long_tables
        assert "Power (MW)" in sess.long_tables["eav_extra_unit"].distinct_keys

        # 1. With max_queries=1 (sample read only), must NOT emit varies_by_row from 5000-row linfo.distinct_keys
        res_cut = build_shape_notes(
            sess, "Check units", active_tables=("eav_extra_unit",),
            cfg=ShapeNotesConfig(sample_rows=50, max_queries=1),
        )
        assert res_cut.to_dict()["tables"][0]["units"] == []

        # 2. Full-table SQL finds 'Power (MW)' after row 5000 on eav_extra_unit, and rejects eav_diluted (>24 keys)
        res_full = build_shape_notes(
            sess, "Check units", active_tables=("eav_extra_unit", "eav_diluted"),
            cfg=ShapeNotesConfig(sample_rows=50),
        )
        by_t = {t["table"]: t for t in res_full.to_dict()["tables"]}
        u_extra = [u for u in by_t["eav_extra_unit"]["units"] if u["unit"] == "varies_by_row"]
        assert len(u_extra) == 1
        assert u_extra[0]["row_unit_map"] == {"Area (ha)": "ha", "Energy (GWh)": "GWh", "Power (MW)": "MW"}
        assert "'Power (MW)' -> 'MW'" in res_full.text
        assert all(u["unit"] != "varies_by_row" for u in by_t["eav_diluted"]["units"])


def test_d3_r3_rev_f2_high_card_dates_exact_count_strict_validation_and_hms(
    tmp_path: Path, monkeypatch: object,
) -> None:
    import sqlite3
    import genai_skopje.sql.shape_notes as sn_mod

    f2_db = tmp_path / "f2_hc_dates.sqlite"
    with sqlite3.connect(f2_db) as conn:
        conn.execute(
            "CREATE TABLE hc_dates (_row INTEGER, ts_sparse TEXT, ts_spoof TEXT, dmy_spoof TEXT, "
            "dep_time TEXT, dep_time_sec INTEGER, arr_time TEXT, arr_time_sec INTEGER)"
        )
        conn.executemany(
            "INSERT INTO hc_dates VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    i,
                    f"2024-05-{i:02d}T10:{i:02d}:00.25+02:00" if i <= 12 else ("" if i == 13 else None),
                    "2024-19-39 29:59:99_NOT_A_DATE" if i == 20 else f"2024-06-{i:02d}T11:{i:02d}:00Z",
                    "31/02/2024 29:01:99_BAD" if i == 20 else f"{12 + i}/05/2024 14:{i:02d}:00",
                    "26:45:00" if i == 20 else f"08:00:{i:02d}",
                    96300 if i == 20 else (28800 + i),
                    f"09:15:{i:02d}",
                    33300 + i,
                )
                for i in range(1, 21)
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        meta = TableMeta(
            "hc_dates", "hc_dates", "row", 20,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("ts_sparse", "TEXT"),
                ColumnMeta("ts_spoof", "TEXT"),
                ColumnMeta("dmy_spoof", "TEXT"),
                ColumnMeta("dep_time", "TEXT"),
                ColumnMeta("dep_time_sec", "INTEGER", unit="s"),
                ColumnMeta("arr_time", "TEXT"),
                ColumnMeta("arr_time_sec", "INTEGER", unit="s"),
            ),
        )
        _write_meta(conn, meta)

    monkeypatch.setattr(sn_mod, "_DATE_GROUP_LIMIT", 4)  # type: ignore[attr-defined]
    with SqlSession([("S1", SourceSql("SRC_F2D", "f2d.sqlite", "sqlite", f2_db, (meta,), False))]) as sess:
        res = build_shape_notes(
            sess, "Check timestamps and departure times",
            cfg=ShapeNotesConfig(sample_rows=5, max_lines=20, max_chars=4000, max_tokens=1200),
        )
        df_map = {d["column"]: d for d in res.to_dict()["tables"][0]["date_formats"]}
        # 2a: Exact non-empty count (12, NOT row_count=20)
        assert df_map["ts_sparse"]["pattern"] == "ISO_TIMESTAMP" and df_map["ts_sparse"]["all_match"] is True
        assert "all 12 non-empty rows match ISO timestamp" in res.text
        assert "all 20 non-empty rows match ISO timestamp" not in res.text
        # 2b: Spoofed calendar/hour/tail rows after sample MUST fail strict SQL validation (all_match=False)
        assert df_map["ts_spoof"]["pattern"] == "MIXED" and df_map["ts_spoof"]["all_match"] is False
        assert "19/20 non-empty rows match ISO timestamp" in res.text
        assert df_map["dmy_spoof"]["pattern"] == "MIXED" and df_map["dmy_spoof"]["all_match"] is False
        assert "19/20 non-empty rows match DD/MM/YYYY HH:MM:SS" in res.text
        # 2c: High-cardinality HMS_TIME and GTFS_OVER_24H_TIME verified with companion *_sec
        assert df_map["dep_time"]["pattern"] == "GTFS_OVER_24H_TIME"
        assert df_map["dep_time"]["sec_column"] == "dep_time_sec"
        assert df_map["dep_time"]["sample"] == "26:45:00"
        assert "'26:45:00'" in res.text
        assert df_map["arr_time"]["pattern"] == "HMS_TIME"
        assert df_map["arr_time"]["sec_column"] == "arr_time_sec"


def test_d3_r3_rev_f3_text_wide_years_empty_and_post_sample_prose_rejected(tmp_path: Path) -> None:
    import sqlite3

    f3_db = tmp_path / "f3_wy_text.sqlite"
    with sqlite3.connect(f3_db) as conn:
        conn.execute("CREATE TABLE wy_empty_txt (_row INTEGER, name TEXT, c_2021 TEXT, c_2022 TEXT, c_2023 TEXT)")
        conn.executemany(
            "INSERT INTO wy_empty_txt VALUES (?, ?, ?, ?, ?)",
            [(i, f"Item{i}", None, "", None) for i in range(1, 6)],
        )
        conn.execute("CREATE TABLE wy_prose_tail (_row INTEGER, name TEXT, c_2021 TEXT, c_2022 TEXT, c_2023 TEXT)")
        conn.executemany(
            "INSERT INTO wy_prose_tail VALUES (?, ?, ?, ?, ?)",
            [
                (i, f"Item{i}", "100", "110", "Approved by committee" if i > 20 else "120")
                for i in range(1, 26)
            ],
        )
        conn.execute("CREATE TABLE wy_mix_prose (_row INTEGER, name TEXT, c_2021 REAL, c_2022 REAL, c_2023 TEXT)")
        conn.executemany(
            "INSERT INTO wy_mix_prose VALUES (?, ?, ?, ?, ?)",
            [
                (i, f"Item{i}", 10.0, 20.0, "Approved by committee" if i > 20 else "30.0")
                for i in range(1, 26)
            ],
        )
        conn.execute("CREATE TABLE wy_valid_txt (_row INTEGER, name TEXT, c_2021 TEXT, c_2022 TEXT, c_2023 TEXT)")
        conn.executemany(
            "INSERT INTO wy_valid_txt VALUES (?, ?, ?, ?, ?)",
            [
                (i, f"Item{i}", "?" if i == 25 else "100.5", "1,200", "45 GWh")
                for i in range(1, 26)
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        txt_cols = (
            ColumnMeta("_row", "INTEGER"),
            ColumnMeta("name", "TEXT"),
            ColumnMeta("c_2021", "TEXT"),
            ColumnMeta("c_2022", "TEXT"),
            ColumnMeta("c_2023", "TEXT"),
        )
        mix_cols = (
            ColumnMeta("_row", "INTEGER"),
            ColumnMeta("name", "TEXT"),
            ColumnMeta("c_2021", "REAL"),
            ColumnMeta("c_2022", "REAL"),
            ColumnMeta("c_2023", "TEXT"),
        )
        metas = (
            TableMeta("wy_empty_txt", "wy_empty_txt", "row", 5, txt_cols),
            TableMeta("wy_prose_tail", "wy_prose_tail", "row", 25, txt_cols),
            TableMeta("wy_mix_prose", "wy_mix_prose", "row", 25, mix_cols),
            TableMeta("wy_valid_txt", "wy_valid_txt", "row", 25, txt_cols),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_F3W", "f3w.sqlite", "sqlite", f3_db, metas, False))]) as sess:
        res = build_shape_notes(sess, "Compare 2021 to 2023", cfg=ShapeNotesConfig(sample_rows=5, max_tables=6))
        by_t = {t["table"]: t for t in res.to_dict()["tables"]}
        for bad_tbl in ("wy_empty_txt", "wy_prose_tail", "wy_mix_prose"):
            assert by_t[bad_tbl]["wide_year_groups"] == [], bad_tbl
            assert by_t[bad_tbl]["wide_years_verified"] is False, bad_tbl
            assert by_t[bad_tbl]["layout"] == "regular", bad_tbl
        assert by_t["wy_valid_txt"]["wide_years_verified"] is True
        assert by_t["wy_valid_txt"]["layout"] == "wide_years"
        assert by_t["wy_valid_txt"]["wide_year_groups"] == [["c", "2021", "2023", ""]]

        # When query budget runs out before full-table SQL verification of TEXT wide-year cols, do NOT verify!
        res_cut = build_shape_notes(
            sess, "Compare 2021 to 2023", active_tables=("wy_valid_txt",),
            cfg=ShapeNotesConfig(sample_rows=5, max_queries=2),
        )
        assert res_cut.to_dict()["tables"][0]["wide_years_verified"] is False
        assert res_cut.to_dict()["tables"][0]["wide_year_groups"] == []


def test_d3_r3_rev_f4_non_plain_num_glob_catches_multidot_and_leading_zero(tmp_path: Path) -> None:
    import sqlite3

    f4_db = tmp_path / "f4_glob.sqlite"
    with sqlite3.connect(f4_db) as conn:
        conn.execute("CREATE TABLE glob_tbl (_row INTEGER, m_dots TEXT, m_lzero TEXT, m_clean TEXT)")
        bad_dots = ("....", "1.2.3", "01.05.2024")
        conn.executemany(
            "INSERT INTO glob_tbl VALUES (?, ?, ?, ?)",
            [
                (
                    i,
                    "?" if i == 5 else ("12.5" if i <= 4 else bad_dots[i % 3]),
                    "?" if i == 5 else ("8.0" if i <= 4 else "007"),
                    "?" if i >= 39 else ("0.25" if i % 2 else ".75"),
                )
                for i in range(1, 41)
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        meta = TableMeta(
            "glob_tbl", "glob_tbl", "row", 40,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("m_dots", "TEXT"),
                ColumnMeta("m_lzero", "TEXT"),
                ColumnMeta("m_clean", "TEXT"),
            ),
        )
        _write_meta(conn, meta)

    with SqlSession([("S1", SourceSql("SRC_F4G", "f4g.sqlite", "sqlite", f4_db, (meta,), False))]) as sess:
        res = build_shape_notes(sess, "Average m_clean, m_dots, m_lzero", cfg=ShapeNotesConfig(sample_rows=5))
        nm_map = {m["column"]: m for m in res.to_dict()["tables"][0]["null_markers"]}
        assert "m_dots" not in nm_map
        assert "m_lzero" not in nm_map
        assert nm_map["m_clean"]["affected_rows"] == 2 and nm_map["m_clean"]["numeric_castable"] is True
        assert "`m_clean` TEXT: 38 numeric rows, 2 rows = '?'" in res.text


def test_d3_r3_rev_f5_spatial_wkt_full_table_srid_crs_and_bare_projected_check(tmp_path: Path) -> None:
    import sqlite3

    f5_db = tmp_path / "f5_spatial.sqlite"
    with sqlite3.connect(f5_db) as conn:
        # 1. Bare projected WKT at row 7 sandwiched lexically between 'POINT (10...' (MIN) and 'POINT (9...' (MAX)
        conn.execute("CREATE TABLE sp_sandwich (_row INTEGER, geom_wkt TEXT)")
        conn.executemany(
            "INSERT INTO sp_sandwich VALUES (?, ?)",
            [
                (1, "POINT (10.123456 20.654321)"),
                (2, "POINT (10.223456 20.654321)"),
                (3, "POINT (10.323456 20.654321)"),
                (4, "POINT (9.123456 20.654321)"),
                (5, "POINT (9.223456 20.654321)"),
                (6, "POINT (9.323456 20.654321)"),
                (7, "POINT (500000.5 6000000.2)"),
            ],
        )
        # 2. Sample has SRID=25832, while row 6 is bare projected WKT without SRID=
        conn.execute("CREATE TABLE sp_mix_srid (_row INTEGER, geom_wkt TEXT, geom_area_m2 REAL)")
        conn.executemany(
            "INSERT INTO sp_mix_srid VALUES (?, ?, ?)",
            [
                *(
                    (i, f"SRID=25832;POINT ({500000 + i} 6000000)", 100.0)
                    for i in range(1, 6)
                ),
                (6, "POINT (500000 6000000)", 100.0),
            ],
        )
        # 3. High-precision lon/lat decimals (6 fractional digits <= 180) must NOT trigger bare_projected_geom_cols
        conn.execute("CREATE TABLE sp_lonlat (_row INTEGER, geom_wkt TEXT)")
        conn.executemany(
            "INSERT INTO sp_lonlat VALUES (?, ?)",
            [(i, f"POINT (21.43123{i} 41.99876{i})") for i in range(1, 8)],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        g_cols = (ColumnMeta("_row", "INTEGER"), ColumnMeta("geom_wkt", "TEXT"))
        metas = (
            TableMeta("sp_sandwich", "sp_sandwich", "row", 7, g_cols),
            TableMeta(
                "sp_mix_srid", "sp_mix_srid", "row", 6,
                (*g_cols, ColumnMeta("geom_area_m2", "REAL")),
            ),
            TableMeta("sp_lonlat", "sp_lonlat", "row", 7, g_cols),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_F5S", "f5s.sqlite", "sqlite", f5_db, metas, False))]) as sess:
        res = build_shape_notes(sess, "Spatial area and geometry", cfg=ShapeNotesConfig(sample_rows=3, max_tables=6))
        by_t = {t["table"]: t for t in res.to_dict()["tables"]}
        assert by_t["sp_sandwich"]["bare_projected_geom_cols"] == ["geom_wkt"]
        assert by_t["sp_mix_srid"]["crs"] == "" and by_t["sp_mix_srid"]["crs_verified"] is False
        assert by_t["sp_mix_srid"]["bare_projected_geom_cols"] == ["geom_wkt"]
        assert by_t["sp_lonlat"]["bare_projected_geom_cols"] == []


def test_d3_r3_rev_f6_code_label_bijection_rejects_null_or_blank_half_pairs(tmp_path: Path) -> None:
    import sqlite3

    f6_db = tmp_path / "f6_code_pairs.sqlite"
    with sqlite3.connect(f6_db) as conn:
        conn.execute("CREATE TABLE cl_null_lbl (_row INTEGER, rec_id TEXT, cat_code TEXT, cat_name TEXT)")
        conn.executemany(
            "INSERT INTO cl_null_lbl VALUES (?, ?, ?, ?)",
            [
                *(
                    (i, f"R{i}", "A" if i % 2 else "B", "Alpha" if i % 2 else "Beta")
                    for i in range(1, 9)
                ),
                (9, "R9", "A", None),
                (10, "R10", "B", "   "),
            ],
        )
        conn.execute("CREATE TABLE cl_null_code (_row INTEGER, rec_id TEXT, cat_code TEXT, cat_name TEXT)")
        conn.executemany(
            "INSERT INTO cl_null_code VALUES (?, ?, ?, ?)",
            [
                *(
                    (i, f"Q{i}", "X" if i % 2 else "Y", "Xray" if i % 2 else "Yankee")
                    for i in range(1, 6)
                ),
                (6, "Q6", None, "Zebra"),
            ],
        )
        conn.execute("CREATE TABLE cl_both_null (_row INTEGER, rec_id TEXT, kind_code TEXT, kind_name TEXT)")
        conn.executemany(
            "INSERT INTO cl_both_null VALUES (?, ?, ?, ?)",
            [
                *(
                    (i, f"K{i}", "K1" if i % 2 else "K2", "Kind One" if i % 2 else "Kind Two")
                    for i in range(1, 9)
                ),
                (9, "K9", None, None),
                (10, "K10", "", "  "),
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        c_cols = (
            ColumnMeta("_row", "INTEGER"),
            ColumnMeta("rec_id", "TEXT"),
            ColumnMeta("cat_code", "TEXT"),
            ColumnMeta("cat_name", "TEXT"),
        )
        k_cols = (
            ColumnMeta("_row", "INTEGER"),
            ColumnMeta("rec_id", "TEXT"),
            ColumnMeta("kind_code", "TEXT"),
            ColumnMeta("kind_name", "TEXT"),
        )
        metas = (
            TableMeta("cl_null_lbl", "cl_null_lbl", "row", 10, c_cols),
            TableMeta("cl_null_code", "cl_null_code", "row", 6, c_cols),
            TableMeta("cl_both_null", "cl_both_null", "row", 10, k_cols),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_F6C", "f6c.sqlite", "sqlite", f6_db, metas, False))]) as sess:
        res = build_shape_notes(sess, "Check category codes", cfg=ShapeNotesConfig(sample_rows=4, max_tables=6))
        by_t = {t["table"]: t for t in res.to_dict()["tables"]}
        cd_lbl = {c["column"]: c for c in by_t["cl_null_lbl"]["code_domains"]}
        assert cd_lbl["cat_code"]["paired_label_col"] == "" and cd_lbl["cat_code"]["pairs"] == []
        assert "`cat_code` <-> `cat_name`" not in res.text

        res_complete = build_shape_notes(
            sess, "Check category codes", active_tables=("cl_null_code",), cfg=ShapeNotesConfig(sample_rows=10),
        )
        cd_code = {c["column"]: c for c in res_complete.to_dict()["tables"][0]["code_domains"]}
        assert cd_code["cat_code"]["paired_label_col"] == "" and cd_code["cat_code"]["pairs"] == []

        cd_ok = {c["column"]: c for c in by_t["cl_both_null"]["code_domains"]}
        assert cd_ok["kind_code"]["paired_label_col"] == "kind_name"
        assert cd_ok["kind_code"]["pairs"] == [["K1", "Kind One"], ["K2", "Kind Two"]]

        # Budget-cutoff right before SQL pair verification leaves code domain unpaired
        res_pair_cut = build_shape_notes(
            sess, "Check codes", active_tables=("cl_both_null",),
            cfg=ShapeNotesConfig(sample_rows=4, total_max_group_rows=0, max_queries=4),
        )
        cd_cut = {c["column"]: c for c in res_pair_cut.to_dict()["tables"][0]["code_domains"]}
        assert cd_cut["kind_code"]["paired_label_col"] == ""


def test_d3_r3_rev_edge_branches_wkt_and_wide_year_cutoffs(tmp_path: Path) -> None:
    import sqlite3

    eb_db = tmp_path / "eb_cov.sqlite"
    with sqlite3.connect(eb_db) as conn:
        conn.execute(
            "CREATE TABLE wy_edges (_row INTEGER, code_2021 TEXT, code_2022 TEXT, code_2023 TEXT, "
            "mk_2021 TEXT, mk_2022 TEXT, mk_2023 TEXT, geom_wkt TEXT)"
        )
        conn.executemany(
            "INSERT INTO wy_edges VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "A", "A", "A", "?", "10", "20", "SRID=25832;POINT (500000 6000000)"),
                (2, "A", "A", "A", "?", "10", "20", "POINT (500000 6000000)"),
            ],
        )
        conn.execute("CREATE TABLE wy_qcut (_row INTEGER, c_2021 TEXT, c_2022 TEXT, c_2023 TEXT, geom_wkt TEXT)")
        conn.executemany(
            "INSERT INTO wy_qcut VALUES (?, ?, ?, ?, ?)",
            [(i, "10", "20", "30", "POINT (500000 6000000)") for i in range(1, 7)],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "wy_edges", "wy_edges", "row", 2,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("code_2021", "TEXT"),
                    ColumnMeta("code_2022", "TEXT"),
                    ColumnMeta("code_2023", "TEXT"),
                    ColumnMeta("mk_2021", "TEXT"),
                    ColumnMeta("mk_2022", "TEXT"),
                    ColumnMeta("mk_2023", "TEXT"),
                    ColumnMeta("geom_wkt", "TEXT"),
                ),
            ),
            TableMeta(
                "wy_qcut", "wy_qcut", "row", 6,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("c_2021", "TEXT"),
                    ColumnMeta("c_2022", "TEXT"),
                    ColumnMeta("c_2023", "TEXT"),
                    ColumnMeta("geom_wkt", "TEXT"),
                ),
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_EB", "eb.sqlite", "sqlite", eb_db, metas, False))]) as sess:
        res_e = build_shape_notes(sess, "Check wy_edges", active_tables=("wy_edges",))
        te = res_e.to_dict()["tables"][0]
        assert te["wide_year_groups"] == []
        assert te["bare_projected_geom_cols"] == ["geom_wkt"]

        # max_queries=1 cuts _probe_wkt_col_sql; max_queries=4 cuts _verify_text_wide_year_cols_sql UNION ALL
        res_q1 = build_shape_notes(
            sess, "Check wy_qcut", active_tables=("wy_qcut",), cfg=ShapeNotesConfig(sample_rows=2, max_queries=1),
        )
        assert res_q1.to_dict()["tables"][0]["bare_projected_geom_cols"] == []
        res_q4 = build_shape_notes(
            sess, "Check wy_qcut", active_tables=("wy_qcut",), cfg=ShapeNotesConfig(sample_rows=2, max_queries=4),
        )
        assert res_q4.to_dict()["tables"][0]["wide_year_groups"] == []


def test_d3_r3_rev_adaptive_text_marker_batch_size_under_per_query_vm_cap(tmp_path: Path) -> None:
    import sqlite3

    vm_db = tmp_path / "vm_batch6.sqlite"
    with sqlite3.connect(vm_db) as conn:
        conn.execute("CREATE TABLE p6 (_row INTEGER, c1 TEXT, c2 TEXT, c3 TEXT, c4 TEXT, c5 TEXT, c6 TEXT)")
        conn.executemany(
            "INSERT INTO p6 VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(i, *(["?" if i % 40 == 0 else f"{i}.25"] * 6)) for i in range(1, 2001)],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        meta = TableMeta(
            "p6", "p6", "row", 2000,
            (ColumnMeta("_row", "INTEGER"), *(ColumnMeta(f"c{k}", "TEXT") for k in range(1, 7))),
        )
        _write_meta(conn, meta)

    with SqlSession([("S1", SourceSql("SRC_P6", "p6.sqlite", "sqlite", vm_db, (meta,), False))]) as sess:
        # Per-query vm_steps=95_000 is smaller than a single 6-col scan (~115k steps) on 2,000 rows,
        # while two 3-col batches (~62k steps each) verify all 6 columns in <= 4 SQL queries total!
        traced: list[str] = []
        assert sess._conn is not None
        sess._conn.set_trace_callback(traced.append)
        try:
            res = build_shape_notes(
                sess, "Average c1..c6",
                cfg=ShapeNotesConfig(sample_rows=80, vm_steps=95000, total_vm_steps=200000),
            )
        finally:
            sess._conn.set_trace_callback(None)
        nms = res.to_dict()["tables"][0]["null_markers"]
        assert len(traced) <= 4, f"Expected <= 4 queries via 3-col batching, got {len(traced)}"
        assert [m["column"] for m in nms] == ["c1", "c2", "c3", "c4", "c5", "c6"]


def test_d3_r4_f1_exact_date_time_glob_shapes_and_no_lexicon_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3
    import genai_skopje.sql.shape_notes as sn_mod

    repo_root = Path(__file__).resolve().parents[2]
    lex_text = (repo_root / "src" / "genai_skopje" / "sql" / "shape_lexicon.toml").read_text(encoding="utf-8")
    assert "date_kind_labels" not in lex_text
    assert not hasattr(sn_mod._lexicon(), "date_kind_labels")

    # Reviewer concrete bugs + household_power preservation:
    # 1) '1/13/2020' is NOT 'MM/DD/YYYY'
    # 2) '1/1/2020 0:05' (and DMY '14/1/2020 0:05') is NOT 'HH:MM:SS' or 'DD/MM/YYYY'
    # 3) '02/09/2025 00:00:00' has time -> MUST NOT emit bare 'DD/MM/YYYY or MM/DD/YYYY' without HH:MM:SS
    # 4) '0:00:00'..'23:59:00' is NOT 'HH:MM:SS' and lexical_order_safe MUST be False
    # 5) OVER24 with 1-digit ('8:00:00'..'25:09:00') or mixed 2/3-digit ('08:00:00'..'100:00:00') -> lex_safe False
    # 6) DMY_DOT unpadded ('1.2.2024') != 'DD.MM.YYYY'; DMY_DOT with time ('02.09.2025 00:00:00') includes HH:MM:SS
    # 7) household_power ('16/12/2006', '1/12/2008') -> 'D/M/YYYY (0 with leading zero'
    f1_db = tmp_path / "r4_f1_dates.sqlite"
    with sqlite3.connect(f1_db) as conn:
        conn.execute(
            "CREATE TABLE dt_cases (_row INTEGER, mdy_unpad TEXT, ambig_hm TEXT, dmy_hm TEXT, dmy_hhmm TEXT, "
            "ambig_dt_pad TEXT, hms_var TEXT, hms_var_sec INTEGER, o24_h1 TEXT, o24_h1_sec INTEGER, "
            "o24_h3mix TEXT, o24_h3only TEXT, bare_hms TEXT, dot_unpad TEXT, dot_dt TEXT, hp_date TEXT)"
        )
        rows = [
            (
                1, "1/13/2020", "1/1/2020 0:05", "14/1/2020 0:05", "14/01/2020 08:05",
                "02/09/2025 00:00:00", "0:00:00", 0, "8:00:00", 28800,
                "08:00:00", "100:00:00", "08:00:00", "1.2.2024", "02.09.2025 00:00:00", "16/12/2006",
            ),
            (
                2, "2/25/2020", "2/3/2020 9:45", "15/2/2020 9:45", "15/02/2020 14:45",
                "03/10/2025 12:30:00", "9:15:00", 33300, "25:09:00", 90540,
                "25:00:00", "105:15:00", "12:30:00", "15.3.2024", "14.10.2025 08:15:00", "17/12/2006",
            ),
            (
                3, "11/19/2020", "10/11/2020 14:20", "20/11/2020 14:20", "20/11/2020 19:20",
                "04/11/2025 23:59:59", "23:59:00", 86340, "12:30:00", 45000,
                "100:00:00", "110:30:00", "18:45:00", "20.11.2024", "25.12.2025 19:45:00", "1/12/2008",
            ),
            (
                4, "12/31/2020", "12/12/2020 5:00", "28/12/2020 5:00", "28/12/2020 06:00",
                "05/12/2025 06:05:00", "10:00:00", 36000, "26:15:00", 94500,
                "105:30:00", "120:00:00", "23:00:00", "5.6.2024", "31.12.2025 23:59:00", "2/1/2009",
            ),
            (
                5, "   ", "", "", "",
                "", "", None, "", None,
                "", "", "", "", "", "",
            ),
        ]
        conn.executemany(
            "INSERT INTO dt_cases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows,
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        meta = TableMeta(
            "dt_cases", "dt_cases", "row", 5,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("mdy_unpad", "TEXT"),
                ColumnMeta("ambig_hm", "TEXT"),
                ColumnMeta("dmy_hm", "TEXT"),
                ColumnMeta("dmy_hhmm", "TEXT"),
                ColumnMeta("ambig_dt_pad", "TEXT"),
                ColumnMeta("hms_var", "TEXT"),
                ColumnMeta("hms_var_sec", "INTEGER", unit="s"),
                ColumnMeta("o24_h1", "TEXT"),
                ColumnMeta("o24_h1_sec", "INTEGER", unit="s"),
                ColumnMeta("o24_h3mix", "TEXT"),
                ColumnMeta("o24_h3only", "TEXT"),
                ColumnMeta("bare_hms", "TEXT"),
                ColumnMeta("dot_unpad", "TEXT"),
                ColumnMeta("dot_dt", "TEXT"),
                ColumnMeta("hp_date", "TEXT"),
            ),
        )
        _write_meta(conn, meta)

    with SqlSession([("S1", SourceSql("SRC_R4F1", "r4f1.sqlite", "sqlite", f1_db, (meta,), False))]) as sess:
        for samp_n, grp_lim in ((10, 95000), (2, 95000), (2, 2)):
            monkeypatch.setattr(sn_mod, "_DATE_GROUP_LIMIT", grp_lim)
            res = build_shape_notes(
                sess, "Check all date and time columns",
                cfg=ShapeNotesConfig(sample_rows=samp_n, max_lines=32, max_chars=8000, max_tokens=2000),
            )
            df = {d["column"]: d for d in res.to_dict()["tables"][0]["date_formats"]}
            by_col_line = {
                col: [ln for ln in res.text.splitlines() if f"`{col}`" in ln]
                for col in (
                    "mdy_unpad", "ambig_hm", "dmy_hm", "dmy_hhmm", "ambig_dt_pad",
                    "hms_var", "o24_h1", "o24_h3mix", "o24_h3only", "dot_unpad", "dot_dt", "hp_date",
                )
            }
            assert "bare_hms" not in df
            assert df["dmy_hhmm"]["pattern"] == "DMY_DATETIME"
            assert any("DD/MM/YYYY HH:MM (" in ln for ln in by_col_line["dmy_hhmm"])
            assert all("HH:MM:SS" not in ln for ln in by_col_line["dmy_hhmm"])
            assert df["o24_h3only"]["lexical_order_safe"] is True
            assert any("HHH:MM:SS" in ln for ln in by_col_line["o24_h3only"])

            assert df["mdy_unpad"]["lexical_order_safe"] is False
            assert any("M/D/YYYY (0 with leading zero" in ln for ln in by_col_line["mdy_unpad"])
            assert all("MM/DD/YYYY" not in ln for ln in by_col_line["mdy_unpad"])

            for hm_col in ("ambig_hm", "dmy_hm"):
                assert df[hm_col]["lexical_order_safe"] is False
                assert by_col_line[hm_col], hm_col
                for ln in by_col_line[hm_col]:
                    assert "HH:MM:SS" not in ln and "HH:MM" not in ln
                    assert "DD/MM/YYYY" not in ln and "MM/DD/YYYY" not in ln
                    assert "H:MM" in ln

            assert df["ambig_dt_pad"]["lexical_order_safe"] is False
            assert any(
                "DD/MM/YYYY HH:MM:SS or MM/DD/YYYY HH:MM:SS" in ln for ln in by_col_line["ambig_dt_pad"]
            )

            assert df["hms_var"]["pattern"] == "HMS_TIME"
            assert df["hms_var"]["lexical_order_safe"] is False
            assert df["hms_var"]["sec_column"] == "hms_var_sec"
            assert any("H:MM:SS" in ln for ln in by_col_line["hms_var"])
            assert all("HH:MM:SS" not in ln for ln in by_col_line["hms_var"])

            assert df["o24_h1"]["pattern"] == "GTFS_OVER_24H_TIME"
            assert df["o24_h1"]["lexical_order_safe"] is False
            assert all("HH:MM:SS" not in ln for ln in by_col_line["o24_h1"])

            assert df["o24_h3mix"]["pattern"] == "GTFS_OVER_24H_TIME"
            assert df["o24_h3mix"]["lexical_order_safe"] is False
            assert df["o24_h3mix"]["sample"] == "105:30:00"
            assert all("HH:MM:SS" not in ln for ln in by_col_line["o24_h3mix"])

            assert df["dot_unpad"]["lexical_order_safe"] is False
            assert any("D.M.YYYY (0 with leading zero" in ln for ln in by_col_line["dot_unpad"])
            assert all("DD.MM.YYYY" not in ln for ln in by_col_line["dot_unpad"])

            assert df["dot_dt"]["lexical_order_safe"] is False
            assert any("DD.MM.YYYY HH:MM:SS" in ln for ln in by_col_line["dot_dt"])

            assert df["hp_date"]["pattern"] == "DMY_SLASH_NO_PAD"
            assert df["hp_date"]["lexical_order_safe"] is False
            assert any("D/M/YYYY (0 with leading zero" in ln for ln in by_col_line["hp_date"])


def test_d3_r4_f2_trimmed_distinct_limit_k_plus_1_for_codes_pairs_and_units(tmp_path: Path) -> None:
    import sqlite3

    f2_db = tmp_path / "r4_f2_trim.sqlite"
    codes_12 = [chr(ord("A") + k) for k in range(12)]  # A..L (12 codes == max_code_values)
    codes_13 = [chr(ord("A") + k) for k in range(13)]  # A..M (13 codes > max_code_values)
    with sqlite3.connect(f2_db) as conn:
        conn.execute(
            "CREATE TABLE code_ws (_row INTEGER, rec_id TEXT, c12_code TEXT, c13_code TEXT, "
            "p10_code TEXT, p10_name TEXT, bad_code TEXT, bad_name TEXT, m2o_code TEXT, m2o_name TEXT)"
        )
        ws_variants_a = ["A", "A ", " A", "  A  ", "   A", "A   ", "    A "]
        rows_cw = []
        for i in range(1, 81):
            if i <= len(ws_variants_a):
                v12 = ws_variants_a[i - 1]
                v13 = ws_variants_a[i - 1]
                bc = ws_variants_a[i - 1]
                bn = f" Alpha {' ' * (i % 3)}"
            else:
                v12 = f" {codes_12[(i - 1) % 12]} " if i % 2 else codes_12[(i - 1) % 12]
                v13 = f" {codes_13[(i - 1) % 13]} " if i % 2 else codes_13[(i - 1) % 13]
                bc = "A" if i < 75 else "B"
                bn = ("Alpha" if i < 70 else "Broken_Bijection") if i < 75 else "Beta"
            m2c = "X" if i <= 40 else "Y"
            m2n = "SameLabel"
            idx10 = (i - 1) % 10
            p_c = f" P{idx10:02d} " if i % 2 else f"P{idx10:02d}"
            p_n = f" Label {idx10:02d} " if i % 3 == 0 else f"Label {idx10:02d}"
            rows_cw.append((i, f"R{i}", v12, v13, p_c, p_n, bc, bn, m2c, m2n))
        conn.executemany("INSERT INTO code_ws VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_cw)

        conn.execute("CREATE TABLE units_8 (_row INTEGER, metric TEXT, val REAL)")
        conn.executemany(
            "INSERT INTO units_8 VALUES (?, ?, ?)",
            [
                (i, f" Metric {(i - 1) % 8 + 1} (GWh) " if i > 8 else f"Metric {(i - 1) % 8 + 1} (GWh)", float(i))
                for i in range(1, 33)
            ],
        )
        conn.execute("CREATE TABLE units_15 (_row INTEGER, metric TEXT, val REAL)")
        conn.executemany(
            "INSERT INTO units_15 VALUES (?, ?, ?)",
            [
                (
                    i,
                    f"{' ' * (i % 4)}Metric {(i - 1) % 15 + 1:02d} (MW){' ' * ((i + 1) % 3)}",
                    float(i),
                )
                for i in range(1, 61)
            ],
        )
        conn.execute(
            "CREATE TABLE proj_bbox (_row INTEGER, geom_area_m2 REAL, "
            "bbox_min_x REAL, bbox_max_x REAL, bbox_min_y REAL, bbox_max_y REAL)"
        )
        conn.executemany(
            "INSERT INTO proj_bbox VALUES (?, ?, ?, ?, ?, ?)",
            [(1, 100.0, 530000.0, 530100.0, 180000.0, 180100.0), (2, 200.0, 530200.0, 530300.0, 180200.0, 180300.0)],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "code_ws", "code_ws", "row", len(rows_cw),
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("rec_id", "TEXT"),
                    ColumnMeta("c12_code", "TEXT"),
                    ColumnMeta("c13_code", "TEXT"),
                    ColumnMeta("p10_code", "TEXT"),
                    ColumnMeta("p10_name", "TEXT"),
                    ColumnMeta("bad_code", "TEXT"),
                    ColumnMeta("bad_name", "TEXT"),
                    ColumnMeta("m2o_code", "TEXT"),
                    ColumnMeta("m2o_name", "TEXT"),
                ),
            ),
            TableMeta(
                "units_8", "units_8", "row", 32,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("metric", "TEXT"), ColumnMeta("val", "REAL")),
            ),
            TableMeta(
                "units_15", "units_15", "row", 60,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("metric", "TEXT"), ColumnMeta("val", "REAL")),
            ),
            TableMeta(
                "proj_bbox", "proj_bbox", "row", 2,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("geom_area_m2", "REAL"),
                    ColumnMeta("bbox_min_x", "REAL"),
                    ColumnMeta("bbox_max_x", "REAL"),
                    ColumnMeta("bbox_min_y", "REAL"),
                    ColumnMeta("bbox_max_y", "REAL"),
                ),
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_R4F2", "r4f2.sqlite", "sqlite", f2_db, metas, False))]) as sess:
        res = build_shape_notes(
            sess, "Check codes, pairs, and per-row units",
            cfg=ShapeNotesConfig(sample_rows=10, max_code_values=12, max_lines=24, max_chars=6000, max_tokens=1800),
        )
        by_t = {t["table"]: t for t in res.to_dict()["tables"]}
        assert by_t["proj_bbox"]["crs"] == "" and by_t["proj_bbox"]["crs_verified"] is False
        assert not any("[-180,180]" in ln for ln in res.text.splitlines() if ln.startswith("- proj_bbox"))

        cd = {c["column"]: c for c in by_t["code_ws"]["code_domains"]}
        assert cd["c12_code"]["truncated_domain"] is False
        assert cd["c12_code"]["distinct_count"] == 12
        assert sorted(cd["c12_code"]["values"]) == codes_12
        assert "'L'" in res.text

        assert cd["c13_code"] == {
            "column": "c13_code",
            "values": [],
            "distinct_count": 13,
            "truncated_domain": True,
            "paired_label_col": "",
            "pairs": [],
            "verified": True,
        }
        assert "`c13_code` (13 distinct values)" in res.text

        # All 10 pairs emitted without [:8] silent truncation!
        assert cd["p10_code"]["paired_label_col"] == "p10_name"
        assert len(cd["p10_code"]["pairs"]) == 10
        assert "'P09' = 'Label 09'" in res.text

        # Broken bijection at row 75 (behind whitespace variants of 'A') MUST be caught by SQL trim!
        assert "bad_code" not in cd or cd["bad_code"]["paired_label_col"] == ""

        # Units <= 12: all 8 unit pairs emitted without [:6] truncation!
        u8 = [u for u in by_t["units_8"]["units"] if u["unit"] == "varies_by_row"]
        assert len(u8) == 1 and len(u8[0]["row_unit_map"]) == 8
        assert "'Metric 8 (GWh)' -> 'GWh'" in res.text

        # Units > 12 (15 distinct trimmed keys): emits exact count WITHOUT truncated list!
        u15 = [u for u in by_t["units_15"]["units"] if u["unit"] == "varies_by_row"]
        assert len(u15) == 1 and u15[0]["row_unit_map"] == {}
        u15_lines = [ln for ln in res.text.splitlines() if ln.startswith("- units_15 per-row units")]
        assert len(u15_lines) == 1
        assert "15" in u15_lines[0]
        assert "->" not in u15_lines[0]

        # Query-cutoff between LIMIT k+1 saturation and full unit-key scan omits unverified varies_by_row!
        res_u_cut = build_shape_notes(
            sess, "Check units_15", active_tables=("units_15",),
            cfg=ShapeNotesConfig(sample_rows=5, max_code_values=12, max_queries=5),
        )
        assert res_u_cut.to_dict()["tables"][0]["units"] == []

    # Edge cases: 1 paren-unit among >12 plain keys (sampled), and complete-table non-explicit >12 values
    f2_edge_db = tmp_path / "r4_f2_edge.sqlite"
    with sqlite3.connect(f2_edge_db) as conn2:
        conn2.execute("CREATE TABLE u_one (_row INTEGER, rec_id TEXT, metric TEXT, free_txt TEXT, val REAL)")
        conn2.executemany(
            "INSERT INTO u_one VALUES (?, ?, ?, ?, ?)",
            [
                (
                    i, f"R{i}",
                    "OnlyOne (MW)" if i == 1 else f"Plain_{i:02d}",
                    "Txt_01" if i == 15 else f"Txt_{i:02d}",
                    float(i),
                )
                for i in range(1, 16)
            ],
        )
        conn2.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn2.execute("INSERT INTO _sql_source VALUES (0)")
        conn2.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        m_u1 = TableMeta(
            "u_one", "u_one", "row", 15,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("rec_id", "TEXT"),
                ColumnMeta("metric", "TEXT"),
                ColumnMeta("free_txt", "TEXT"),
                ColumnMeta("val", "REAL"),
            ),
        )
        _write_meta(conn2, m_u1)
    with SqlSession([("S1", SourceSql("SRC_U1E", "u1e.sqlite", "sqlite", f2_edge_db, (m_u1,), False))]) as sess_e:
        res_s = build_shape_notes(sess_e, "Check u_one", cfg=ShapeNotesConfig(sample_rows=4, max_code_values=12))
        assert res_s.to_dict()["tables"][0]["units"] == []
        res_c = build_shape_notes(sess_e, "Check u_one", cfg=ShapeNotesConfig(sample_rows=20, max_code_values=12))
        assert res_c.to_dict()["tables"][0]["code_domains"] == []


def test_d3_r4_f3_gtfs_one_row_per_trip_id_verified_by_sql(tmp_path: Path) -> None:
    # 1. Duplicate trip_id ('T1' appears twice in trips.txt) -> MUST NOT claim '1 row per `trip_id`'
    gtfs_dup = _make_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\n",
        "trips.txt": (
            b"route_id,service_id,trip_id,direction_id\n"
            b"R1,S1,T1,0\nR1,S1,T1,1\nR1,S1,T2,0\n"
        ),
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,ST1,1\nT2,09:00:00,09:00:00,ST1,1\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,0,0,20260301,20260331\n"
        ),
    })
    # 2. Duplicate trip_id AND empty route_short_name AND single direction_id -> no empty GTFS trips bullet!
    gtfs_dup_bare = _make_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T1,0\n",
        "stop_times.txt": b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,08:00:00,08:00:00,ST1,1\n",
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,0,0,20260301,20260331\n"
        ),
    })
    sess_dup, _ = _session_from_sources(tmp_path, {"dup.zip": gtfs_dup}, sub="r4_gtfs_dup")
    with sess_dup:
        res_dup = build_shape_notes(sess_dup, "How many trips run on route 13A?")
        assert "1 row per `trip_id`" not in res_dup.text
        assert "includes `route_short_name`" in res_dup.text

    sess_bare, _ = _session_from_sources(tmp_path, {"dup_bare.zip": gtfs_dup_bare}, sub="r4_gtfs_bare")
    with sess_bare:
        res_bare = build_shape_notes(sess_bare, "How many trips run?")
        assert "1 row per `trip_id`" not in res_bare.text
        assert "- GTFS trips:" not in res_bare.text


def test_d3_r4_f5_block_overlap_names_exact_equal_pairs_tulokset(tmp_path: Path) -> None:
    import sqlite3

    tul_db = tmp_path / "tulokset.sqlite"
    with sqlite3.connect(tul_db) as conn:
        conn.execute("CREATE TABLE tulokset (_row INTEGER, _block TEXT, item TEXT, v2022 REAL, v2023 REAL)")
        conn.executemany(
            "INSERT INTO tulokset VALUES (?, ?, ?, ?, ?)",
            [
                (1, "Taulukko 1", "A", 100.0, 120.0),
                (2, "Taulukko 1", "B", 50.0, 80.0),
                (3, "Taulukko 1 (2)", "A_alt", 90.0, 110.0),
                (4, "Taulukko 1 (2)", "B_alt", 60.0, 90.0),
                (5, "Taulukko 1 (3)", "Other", 12.0, 15.0),
                (6, "Taulukko 1 (3)", "Extra", 8.0, 10.0),
            ],
        )
        # 5-measure-column table where first 4 columns match across blocks, but 5th column differs -> NOT equal!
        conn.execute(
            "CREATE TABLE diff_col5 (_row INTEGER, _block TEXT, m1 REAL, m2 REAL, m3 REAL, m4 REAL, m5 REAL)"
        )
        conn.executemany(
            "INSERT INTO diff_col5 VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "B1", 10.0, 20.0, 30.0, 40.0, 50.0),
                (2, "B2", 10.0, 20.0, 30.0, 40.0, 999.0),
            ],
        )
        conn.execute("CREATE TABLE two_pairs (_row INTEGER, _block TEXT, val REAL)")
        conn.executemany(
            "INSERT INTO two_pairs VALUES (?, ?, ?)",
            [(1, "A", 50.0), (2, "A (2)", 50.0), (3, "B", 80.0), (4, "B (2)", 80.0), (5, "C", 12.0)],
        )
        conn.execute("CREATE TABLE many_pairs (_row INTEGER, _block TEXT, val REAL)")
        conn.executemany(
            "INSERT INTO many_pairs VALUES (?, ?, ?)",
            [(j, f"Dup_{j}", 42.0) for j in range(1, 6)],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        m_tul = TableMeta(
            "tulokset", "tulokset", "sheet_row", 6,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("_block", "TEXT"),
                ColumnMeta("item", "TEXT"),
                ColumnMeta("v2022", "REAL"),
                ColumnMeta("v2023", "REAL"),
            ),
            sheet_name="tulokset",
        )
        m_dc5 = TableMeta(
            "diff_col5", "diff_col5", "sheet_row", 2,
            (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta("_block", "TEXT"),
                *(ColumnMeta(f"m{k}", "REAL") for k in range(1, 6)),
            ),
            sheet_name="diff_col5",
        )
        blk_val_cols = (ColumnMeta("_row", "INTEGER"), ColumnMeta("_block", "TEXT"), ColumnMeta("val", "REAL"))
        m_tp = TableMeta("two_pairs", "two_pairs", "sheet_row", 5, blk_val_cols, sheet_name="two_pairs")
        m_mp = TableMeta("many_pairs", "many_pairs", "sheet_row", 5, blk_val_cols, sheet_name="many_pairs")
        for m in (m_tul, m_dc5, m_tp, m_mp):
            _write_meta(conn, m)

    with SqlSession(
        [("S1", SourceSql("SRC_TUL", "tul.sqlite", "sqlite", tul_db, (m_tul, m_dc5, m_tp, m_mp), False))]
    ) as sess:
        for samp in (10, 2):
            res = build_shape_notes(
                sess, "Sum v2022 in tulokset",
                cfg=ShapeNotesConfig(sample_rows=samp, max_lines=20, max_chars=4000, max_tokens=1200),
            )
            tul_lines = [ln for ln in res.text.splitlines() if ln.startswith("- tulokset") and "`_block`" in ln]
            assert len(tul_lines) == 1
            ln0 = tul_lines[0]
            assert "have equal measure sums across blocks" not in ln0
            assert ";" in ln0
            eq_clause = ln0.split(";", 1)[1]
            assert "'Taulukko 1'" in eq_clause and "'Taulukko 1 (2)'" in eq_clause
            assert "'Taulukko 1 (3)'" not in eq_clause

            dc5_lines = [ln for ln in res.text.splitlines() if ln.startswith("- diff_col5") and "`_block`" in ln]
            assert len(dc5_lines) == 1
            assert "equal measure sums" not in dc5_lines[0]

            tp_lines = [ln for ln in res.text.splitlines() if ln.startswith("- two_pairs") and "`_block`" in ln]
            assert "('A', 'A (2)'), ('B', 'B (2)')" in tp_lines[0]
            assert "'C'" not in tp_lines[0].split(";", 1)[1]

            mp_lines = [ln for ln in res.text.splitlines() if ln.startswith("- many_pairs") and "`_block`" in ln]
            assert "equal measure sums in 10 `_block` pairs" in mp_lines[0]


def test_d3_r4_f6_numeric_minus_one_documented_in_source_false_even_with_other_markers(tmp_path: Path) -> None:
    wb = xlsx({
        "readings": {
            1: ["station", "count_cars", "public_ops"],
            2: ["S1", -1, 120],
            3: ["S2", 15, "[z]"],
            4: ["S3", 22, 180],
            5: ["S4", 30, 210],
        },
        "Notes": {
            1: ["Note 1", "[z] denotes not applicable."],
        },
    })
    sess, _ = _session_from_sources(tmp_path, {"wb_m1.xlsx": wb}, sub="r4_f6")
    with sess:
        res = build_shape_notes(sess, "Average count_cars and public_ops?")
        nms = res.to_dict()["tables"][0]["null_markers"]
        by_col = {(m["column"], tuple(m["markers"])): m for m in nms}
        assert by_col[("count_cars", ("-1",))]["documented_in_source"] is False
        assert by_col[("count_cars", ("-1",))]["from_markers_table"] is False
        assert by_col[("public_ops", ("[z]",))]["documented_in_source"] is True
        assert by_col[("public_ops", ("[z]",))]["from_markers_table"] is True


@pytest.mark.parametrize(
    (
        "case_id", "col_name", "sql_type", "with_sec",
        "valid_vals", "near_miss", "forbidden_substrings", "expect_lex_safe",
    ),
    [
        (
            "iso_date_unpad_month", "ev_date", "TEXT", False,
            ["2024-06-23", "2024-06-24", "2024-06-25"], "2024-1-05",
            ["all 4 non-empty rows match YYYY-MM-DD", "all non-empty rows match YYYY-MM-DD"], False,
        ),
        (
            "iso_date_with_time", "ev_date", "TEXT", False,
            ["2024-06-23", "2024-06-24", "2024-06-25"], "2024-06-26 00:00:00",
            ["all 4 non-empty rows match YYYY-MM-DD ("], False,
        ),
        (
            "text_yyyymmdd_short", "ev_date", "TEXT", False,
            ["20240623", "20240624", "20240625"], "2024626",
            ["all 4 non-empty rows match YYYYMMDD"], False,
        ),
        (
            "int_yyyymmdd_short", "ev_date", "INTEGER", False,
            [20240623, 20240624, 20240625], 2024626,
            ["all 4 non-empty rows match YYYYMMDD"], False,
        ),
        (
            "iso_ts_missing_seconds", "ts_col", "TEXT", False,
            ["2024-06-23 14:30:00", "2024-06-24 09:15:00", "2024-06-25 18:00:00"], "2024-06-26 08:05",
            ["YYYY-MM-DD HH:MM:SS"], False,
        ),
        (
            "iso_ts_mixed_sep_T_space", "ts_col", "TEXT", False,
            ["2024-06-23T14:30:00", "2024-06-24T09:15:00", "2024-06-25T18:00:00"], "2024-06-23 19:00:00",
            ["YYYY-MM-DDTHH:MM:SS (", "YYYY-MM-DD HH:MM:SS ("], False,
        ),
        (
            "iso_ts_mixed_tz", "ts_col", "TEXT", False,
            ["2024-06-23T14:30:00Z", "2024-06-24T09:15:00Z", "2024-06-25T18:00:00Z"], "2024-06-26T08:00:00+02:00",
            ["YYYY-MM-DDTHH:MM:SSZ"], False,
        ),
        (
            "dmy_slash_pad_unpad_miss", "ev_date", "TEXT", False,
            ["16/12/2020", "17/12/2020", "18/12/2020"], "1/12/2020",
            ["DD/MM/YYYY"], False,
        ),
        (
            "dmy_slash_pad_with_time", "ev_date", "TEXT", False,
            ["16/12/2020", "17/12/2020", "18/12/2020"], "19/12/2020 00:00:00",
            ["DD/MM/YYYY"], False,
        ),
        (
            "dmy_slash_nopad_lz_miss", "ev_date", "TEXT", False,
            ["1/12/2020", "2/12/2020", "16/12/2020"], "03/12/2020",
            ["0 with leading zero", "DD/MM/YYYY"], False,
        ),
        (
            "dmy_dt_missing_seconds", "ev_dt", "TEXT", False,
            ["16/12/2020 14:30:00", "17/12/2020 09:15:00", "18/12/2020 18:00:00"], "19/12/2020 08:05",
            ["DD/MM/YYYY HH:MM:SS"], False,
        ),
        (
            "dmy_dt_1digit_hour", "ev_dt", "TEXT", False,
            ["16/12/2020 14:30:00", "17/12/2020 19:15:00", "18/12/2020 18:00:00"], "19/12/2020 8:05:00",
            ["DD/MM/YYYY HH:MM:SS"], False,
        ),
        (
            "dmy_dt_unpad_date", "ev_dt", "TEXT", False,
            ["16/12/2020 14:30:00", "17/12/2020 09:15:00", "18/12/2020 18:00:00"], "1/12/2020 08:05:00",
            ["DD/MM/YYYY HH:MM:SS"], False,
        ),
        (
            "mdy_slash_unpad_nolz_miss", "ev_date", "TEXT", False,
            ["10/20/2020", "11/25/2020", "12/15/2020"], "1/13/2020",
            ["MM/DD/YYYY"], False,
        ),
        (
            "mdy_slash_unpad_miss", "ev_date", "TEXT", False,
            ["04/20/2020", "05/25/2020", "06/15/2020"], "1/13/2020",
            ["MM/DD/YYYY"], False,
        ),
        (
            "mdy_slash_with_time_miss", "ev_date", "TEXT", False,
            ["04/20/2020", "05/25/2020", "06/15/2020"], "07/19/2020 00:00:00",
            ["MM/DD/YYYY"], False,
        ),
        (
            "ambig_slash_unpad_miss", "ev_date", "TEXT", False,
            ["04/05/2020", "06/07/2020", "08/09/2020"], "1/2/2020",
            ["DD/MM/YYYY", "MM/DD/YYYY"], False,
        ),
        (
            "ambig_slash_with_time_miss", "ev_date", "TEXT", False,
            ["04/05/2020", "06/07/2020", "08/09/2020"], "02/09/2025 00:00:00",
            ["DD/MM/YYYY or MM/DD/YYYY"], False,
        ),
        (
            "dmy_dot_unpad_miss", "ev_date", "TEXT", False,
            ["16.12.2020", "17.12.2020", "18.12.2020"], "1.12.2020",
            ["DD.MM.YYYY"], False,
        ),
        (
            "dmy_dot_with_time_miss", "ev_date", "TEXT", False,
            ["16.12.2020", "17.12.2020", "18.12.2020"], "19.12.2020 00:00:00",
            ["all 4 non-empty rows match DD.MM.YYYY ("], False,
        ),
        (
            "hms_time_1digit_hour", "dep_time", "TEXT", True,
            ["08:00:00", "12:30:00", "23:59:00"], "0:00:00",
            ["HH:MM:SS"], False,
        ),
        (
            "hms_time_missing_seconds", "dep_time", "TEXT", True,
            ["08:00:00", "12:30:00", "23:59:00"], "08:05",
            ["all 4 non-empty rows match HH:MM:SS"], False,
        ),
        (
            "over24_1digit_hour", "dep_time", "TEXT", True,
            ["08:00:00", "24:10:00", "25:09:00"], "8:05:00",
            ["HH:MM:SS"], False,
        ),
        (
            "over24_3digit_mix", "dep_time", "TEXT", True,
            ["08:00:00", "24:10:00", "25:09:00"], "100:00:00",
            ["HH:MM:SS up to"], False,
        ),
        (
            "fiscal_year_mixed_width_sep", "fy_col", "TEXT", False,
            ["2019/20", "2020/21", "2021/22"], "2022-2023",
            ["YYYY/YY", "YYYY-YYYY", "all 4 non-empty rows match fiscal/range years"], False,
        ),
    ],
)
def test_d3_r4_f7_general_near_miss_for_every_format_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    col_name: str,
    sql_type: str,
    with_sec: bool,
    valid_vals: list[object],
    near_miss: object,
    forbidden_substrings: list[str],
    expect_lex_safe: bool,
) -> None:
    import sqlite3
    import genai_skopje.sql.shape_notes as sn_mod

    nm_db = tmp_path / f"nm_{case_id}.sqlite"
    all_vals = [*valid_vals, near_miss]
    with sqlite3.connect(nm_db) as conn:
        if with_sec:
            conn.execute(f"CREATE TABLE t (_row INTEGER, {col_name} {sql_type}, {col_name}_sec INTEGER)")
            conn.executemany(
                "INSERT INTO t VALUES (?, ?, ?)",
                [(idx, v, idx * 60) for idx, v in enumerate(all_vals, start=1)],
            )
            cols_m = (
                ColumnMeta("_row", "INTEGER"),
                ColumnMeta(col_name, sql_type),
                ColumnMeta(f"{col_name}_sec", "INTEGER", unit="s"),
            )
        else:
            conn.execute(f"CREATE TABLE t (_row INTEGER, {col_name} {sql_type})")
            conn.executemany(
                "INSERT INTO t VALUES (?, ?)",
                [(idx, v) for idx, v in enumerate(all_vals, start=1)],
            )
            cols_m = (ColumnMeta("_row", "INTEGER"), ColumnMeta(col_name, sql_type))
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        meta = TableMeta("t", "t", "row", len(all_vals), cols_m)
        _write_meta(conn, meta)

    with SqlSession([("S1", SourceSql("SRC_NM", "nm.sqlite", "sqlite", nm_db, (meta,), False))]) as sess:
        for samp_rows, grp_lim in ((10, 95000), (2, 2)):
            monkeypatch.setattr(sn_mod, "_DATE_GROUP_LIMIT", grp_lim)
            res = build_shape_notes(sess, f"Check {col_name}", cfg=ShapeNotesConfig(sample_rows=samp_rows))
            for bad_s in forbidden_substrings:
                assert bad_s not in res.text, f"[{case_id} samp={samp_rows} grp={grp_lim}] leaked {bad_s!r}: {res.text}"
            dfs = res.to_dict()["tables"][0]["date_formats"]
            if dfs:
                assert dfs[0]["lexical_order_safe"] is expect_lex_safe, (case_id, samp_rows, grp_lim, dfs[0])


def test_d3_r4_rev1_f1_wide_year_units_no_prefix_guess_and_no_mixed_block_conflict(tmp_path: Path) -> None:
    import sqlite3
    import genai_skopje.sql.shape_notes as sn_mod

    repo_root = Path(__file__).resolve().parents[2]
    lex_src = (repo_root / "src" / "genai_skopje" / "sql" / "shape_lexicon.toml").read_text(encoding="utf-8")
    assert "prefix_unit_map" not in lex_src
    assert not hasattr(sn_mod._lexicon(), "prefix_unit_map")

    # 1. Plain CSV with `pop_mt_2019..2024` and `staff_wh_2021..2023` -> NO guessed `[Mt]` or `[Wh]`!
    false_pfx_csv = (
        b"dept,pop_mt_2019,pop_mt_2020,pop_mt_2021,staff_wh_2021,staff_wh_2022,staff_wh_2023\n"
        b"D1,100,110,120,10,11,12\n"
        b"D2,200,210,220,20,21,22\n"
    )
    # 2. Real workbook with stacked mixed-unit blocks (`Generation (GWh)` and `Capacity (MW)`) + wide years
    wb_mixed_wy = xlsx({
        "energy_sheet": {
            1: ["Generation (GWh)"],
            2: ["Fuel", "2021", "2022", "2023"],
            3: ["Solar", 120, 140, 165],
            4: ["Wind", 210, 230, 260],
            6: ["Capacity (MW)"],
            7: ["Fuel", "2021", "2022", "2023"],
            8: ["Solar", 80, 95, 110],
            9: ["Wind", 150, 160, 175],
        },
    })
    sess_csv, _ = _session_from_sources(
        tmp_path, {"false_pfx.csv": false_pfx_csv, "mixed_wy.xlsx": wb_mixed_wy}, sub="r4_rev1_f1",
    )
    with sess_csv:
        res_csv = build_shape_notes(
            sess_csv, "Compare 2019 to 2023",
            cfg=ShapeNotesConfig(max_tables=6, max_lines=20, max_chars=4000, max_tokens=1200),
        )
        by_c = {t["table"]: t for t in res_csv.to_dict()["tables"]}
        assert sorted(by_c["false_pfx"]["wide_year_groups"]) == [
            ["pop_mt", "2019", "2021", ""],
            ["staff_wh", "2021", "2023", ""],
        ]
        assert "[Mt]" not in res_csv.text and "[Wh]" not in res_csv.text

        es = by_c["energy_sheet"]
        assert es["wide_year_groups"] == [["c", "2021", "2023", ""]]
        assert "distinct units in `_block` labels" in res_csv.text
        assert "[GWh]" not in res_csv.text and "[MW]" not in res_csv.text
        assert es["units"] == []

    # 3. SQLite cases: uniform c.unit vs partial/conflicting c.unit vs single/multi-group/mixed-block meta.unit
    wy_db = tmp_path / "wy_units.sqlite"
    with sqlite3.connect(wy_db) as conn:
        for tnm in ("u_all_same", "u_partial", "u_mismatch", "u_meta_single", "u_meta_multi", "u_meta_mixblk"):
            if tnm == "u_meta_multi":
                conn.execute(
                    f"CREATE TABLE {tnm} (_row INTEGER, area_2021 REAL, area_2022 REAL, area_2023 REAL, "
                    f"pop_2021 REAL, pop_2022 REAL, pop_2023 REAL)"
                )
                conn.executemany(f"INSERT INTO {tnm} VALUES (1,1,2,3,4,5,6)", [()])
            elif tnm == "u_meta_mixblk":
                conn.execute(f"CREATE TABLE {tnm} (_row INTEGER, _block TEXT, y_2021 REAL, y_2022 REAL, y_2023 REAL)")
                conn.executemany(
                    f"INSERT INTO {tnm} VALUES (?, ?, ?, ?, ?)",
                    [(1, "Generation (GWh)", 10.0, 12.0, 14.0), (2, "Capacity (MW)", 5.0, 6.0, 7.0)],
                )
            else:
                conn.execute(f"CREATE TABLE {tnm} (_row INTEGER, y_2021 REAL, y_2022 REAL, y_2023 REAL)")
                conn.executemany(f"INSERT INTO {tnm} VALUES (?, ?, ?, ?)", [(1, 10.0, 20.0, 30.0)])
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "u_all_same", "u_all_same", "row", 1,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("y_2021", "REAL", unit="GWh"),
                    ColumnMeta("y_2022", "REAL", unit="GWh"),
                    ColumnMeta("y_2023", "REAL", unit="GWh"),
                ),
            ),
            TableMeta(
                "u_partial", "u_partial", "row", 1,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("y_2021", "REAL", unit="GWh"),
                    ColumnMeta("y_2022", "REAL", unit=""),
                    ColumnMeta("y_2023", "REAL", unit="GWh"),
                ),
                unit="GWh",
            ),
            TableMeta(
                "u_mismatch", "u_mismatch", "row", 1,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("y_2021", "REAL", unit="GWh"),
                    ColumnMeta("y_2022", "REAL", unit="MWh"),
                    ColumnMeta("y_2023", "REAL", unit="GWh"),
                ),
            ),
            TableMeta(
                "u_meta_single", "u_meta_single", "row", 1,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("y_2021", "REAL"),
                    ColumnMeta("y_2022", "REAL"),
                    ColumnMeta("y_2023", "REAL"),
                ),
                unit="TJ",
            ),
            TableMeta(
                "u_meta_multi", "u_meta_multi", "row", 1,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("area_2021", "REAL"),
                    ColumnMeta("area_2022", "REAL"),
                    ColumnMeta("area_2023", "REAL"),
                    ColumnMeta("pop_2021", "REAL"),
                    ColumnMeta("pop_2022", "REAL"),
                    ColumnMeta("pop_2023", "REAL"),
                ),
                unit="ha",
            ),
            TableMeta(
                "u_meta_mixblk", "u_meta_mixblk", "sheet_row", 2,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("_block", "TEXT"),
                    ColumnMeta("y_2021", "REAL"),
                    ColumnMeta("y_2022", "REAL"),
                    ColumnMeta("y_2023", "REAL"),
                ),
                sheet_name="u_meta_mixblk",
                unit="GWh",
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_WYU", "wyu.sqlite", "sqlite", wy_db, metas, False))]) as sess_u:
        res_u = build_shape_notes(
            sess_u, "Compare 2021..2023",
            cfg=ShapeNotesConfig(max_tables=10, max_lines=30, max_chars=5000, max_tokens=1500),
        )
        by_u = {t["table"]: t for t in res_u.to_dict()["tables"]}
        assert by_u["u_all_same"]["wide_year_groups"] == [["y", "2021", "2023", "GWh"]]
        assert by_u["u_partial"]["wide_year_groups"] == [["y", "2021", "2023", ""]]
        assert by_u["u_mismatch"]["wide_year_groups"] == [["y", "2021", "2023", ""]]
        assert by_u["u_meta_single"]["wide_year_groups"] == [["y", "2021", "2023", "TJ"]]
        assert sorted(by_u["u_meta_multi"]["wide_year_groups"]) == [
            ["area", "2021", "2023", ""],
            ["pop", "2021", "2023", ""],
        ]
        assert by_u["u_meta_mixblk"]["wide_year_groups"] == [["y", "2021", "2023", ""]]
        for ln in res_u.text.splitlines():
            if ln.startswith("- u_meta_mixblk wide year"):
                assert "[GWh]" not in ln


def test_d3_r4_rev1_f2_verified_unit_vocab_and_per_row_unit_target_and_parity(tmp_path: Path) -> None:
    import sqlite3

    f2_db = tmp_path / "r4_rev1_f2.sqlite"
    with sqlite3.connect(f2_db) as conn:
        conn.execute("CREATE TABLE parks_paren (_row INTEGER, district TEXT, trees INTEGER)")
        conn.executemany(
            "INSERT INTO parks_paren VALUES (?, ?, ?)",
            [(1, "Skopje (North)", 500), (2, "Skopje (South)", 620), (3, "Bitola (urban)", 310)],
        )
        conn.execute("CREATE TABLE demo_blk (_row INTEGER, _block TEXT, age_grp TEXT, pop INTEGER)")
        conn.executemany(
            "INSERT INTO demo_blk VALUES (?, ?, ?, ?)",
            [
                (1, "Population (men)", "0-14", 1200),
                (2, "Population (women)", "0-14", 1150),
                (3, "Status (provisional)", "0-14", 2350),
                (4, "Footnote (note 1)", "0-14", 2300),
            ],
        )
        conn.execute("CREATE TABLE multi_meas (_row INTEGER, metric TEXT, trees INTEGER, benches INTEGER)")
        conn.executemany(
            "INSERT INTO multi_meas VALUES (?, ?, ?, ?)",
            [(1, "Area (ha)", 10, 2), (2, "Energy (GWh)", 20, 4)],
        )
        conn.execute("CREATE TABLE already_united (_row INTEGER, metric TEXT, val REAL)")
        conn.executemany(
            "INSERT INTO already_united VALUES (?, ?, ?)",
            [(1, "Area (ha)", 10.0), (2, "Energy (GWh)", 20.0)],
        )
        conn.execute("CREATE TABLE parity_units (_row INTEGER, metric TEXT, val REAL)")
        parity_rows = [
            *(
                (i, f"A{i:02d}_Plain", float(i))
                for i in range(1, 14)
            ),
            *(
                (i, f"Z{i:02d}_Power (MW)" if i % 2 else f"Z{i:02d}_Area (km2)", float(i))
                for i in range(14, 31)
            ),
        ]
        conn.executemany("INSERT INTO parity_units VALUES (?, ?, ?)", parity_rows)

        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "parks_paren", "parks_paren", "row", 3,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("district", "TEXT"), ColumnMeta("trees", "INTEGER")),
            ),
            TableMeta(
                "demo_blk", "demo_blk", "sheet_row", 4,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("_block", "TEXT"),
                    ColumnMeta("age_grp", "TEXT"),
                    ColumnMeta("pop", "INTEGER"),
                ),
                sheet_name="demo_blk",
            ),
            TableMeta(
                "multi_meas", "multi_meas", "row", 2,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("metric", "TEXT"),
                    ColumnMeta("trees", "INTEGER"),
                    ColumnMeta("benches", "INTEGER"),
                ),
            ),
            TableMeta(
                "already_united", "already_united", "row", 2,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("metric", "TEXT"),
                    ColumnMeta("val", "REAL", unit="MW"),
                ),
            ),
            TableMeta(
                "parity_units", "parity_units", "row", len(parity_rows),
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("metric", "TEXT"), ColumnMeta("val", "REAL")),
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_R4R1F2", "r4r1f2.sqlite", "sqlite", f2_db, metas, False))]) as sess:
        res_all = build_shape_notes(
            sess, "Check districts, population blocks, and metrics",
            active_tables=("parks_paren", "demo_blk", "multi_meas", "already_united"),
            cfg=ShapeNotesConfig(max_tables=6, max_lines=24, max_chars=5000, max_tokens=1500),
        )
        by_t = {t["table"]: t for t in res_all.to_dict()["tables"]}
        assert by_t["parks_paren"]["units"] == []
        assert "North" not in res_all.text or "per-row units" not in res_all.text
        assert "distinct units in `_block` labels" not in res_all.text
        assert by_t["multi_meas"]["units"] == []
        assert [u["unit"] for u in by_t["already_united"]["units"]] == ["MW"]

        res_comp = build_shape_notes(
            sess, "Check parity_units", active_tables=("parity_units",),
            cfg=ShapeNotesConfig(sample_rows=100, max_code_values=12),
        )
        res_samp = build_shape_notes(
            sess, "Check parity_units", active_tables=("parity_units",),
            cfg=ShapeNotesConfig(sample_rows=15, max_code_values=12),
        )
        assert res_comp.to_dict()["tables"][0]["units"] == res_samp.to_dict()["tables"][0]["units"]
        assert res_samp.to_dict()["tables"][0]["units"] == [{
            "column": "val",
            "unit": "varies_by_row",
            "scale": "",
            "min_value": None,
            "max_value": None,
            "row_unit_map": {},
            "verified": True,
        }]
        assert "17/30 distinct values carry parenthesized units" in res_comp.text
        assert res_comp.text == res_samp.text


def test_d3_r4_rev1_f3_date_time_accuracy_and_three_path_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3
    import genai_skopje.sql.shape_notes as sn_mod

    dt_db = tmp_path / "r4_rev1_f3.sqlite"
    with sqlite3.connect(dt_db) as conn:
        conn.execute(
            "CREATE TABLE dt_cases ("
            "_row INTEGER, ym_slash TEXT, fy_bad_99 TEXT, ym_dash_ambig TEXT, fy_ok_slash TEXT, "
            "its_nano TEXT, its_mix_frac TEXT, "
            "o24_lz TEXT, o24_lz_sec INTEGER, o24_mix_lz TEXT, o24_mix_lz_sec INTEGER, "
            "ymd_1850 TEXT, ymd_2200 TEXT, mix_pending_first TEXT, "
            "sl_both_10 TEXT, sl_both_11 TEXT, iso_1_1 TEXT, h3_mix TEXT, h3_mix_sec INTEGER, "
            "ws_iso_d TEXT, ws_iso_ts TEXT)"
        )
        rows = []
        for i in range(1, 21):
            rows.append((
                i,
                f"2024/{(i - 1) % 6 + 1:02d}",
                "2024/99" if i % 2 else "2024-99",
                "2010-11" if i % 2 else "2011-12",
                "1999/00" if i == 1 else f"{2000 + i}/{(2001 + i) % 100:02d}",
                f"2024-06-{i:02d}T14:30:00.{i:09d}Z",
                f"2024-06-{i:02d}T14:30:00.1Z" if i == 1 else f"2024-06-{i:02d}T14:30:00.123456Z",
                f"026:00:{i:02d}",
                93600 + i,
                "025:10:00" if i == 20 else f"25:{i:02d}:00",
                90600 if i == 20 else (90000 + i * 60),
                f"185001{i:02d}",
                f"220001{i:02d}",
                "pending" if i == 1 else f"2024-06-{i:02d}",
                "01/25/2020" if i == 10 else ("15/01/2020" if i <= 9 else None),
                "pending" if i == 11 else ("01/25/2020" if i == 10 else ("15/01/2020" if i <= 9 else None)),
                "2024-06-01" if i == 1 else ("2024-06-02T10:00:00Z" if i == 2 else None),
                "bad" if i == 20 else f"{100 + i}:00:00",
                0 if i == 20 else ((100 + i) * 3600),
                f" 2024-06-{i:02d}" if i == 15 else f"2024-06-{i:02d}",
                f"2024-06-{i:02d}T10:00:00Z " if i == 15 else f"2024-06-{i:02d}T10:00:00Z",
            ))
        conn.executemany(
            f"INSERT INTO dt_cases VALUES ({', '.join(['?'] * 21)})", rows,
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        col_names = (
            ("_row", "INTEGER", ""),
            ("ym_slash", "TEXT", ""), ("fy_bad_99", "TEXT", ""), ("ym_dash_ambig", "TEXT", ""),
            ("fy_ok_slash", "TEXT", ""), ("its_nano", "TEXT", ""), ("its_mix_frac", "TEXT", ""),
            ("o24_lz", "TEXT", ""), ("o24_lz_sec", "INTEGER", "s"),
            ("o24_mix_lz", "TEXT", ""), ("o24_mix_lz_sec", "INTEGER", "s"),
            ("ymd_1850", "TEXT", ""), ("ymd_2200", "TEXT", ""), ("mix_pending_first", "TEXT", ""),
            ("sl_both_10", "TEXT", ""), ("sl_both_11", "TEXT", ""), ("iso_1_1", "TEXT", ""),
            ("h3_mix", "TEXT", ""), ("h3_mix_sec", "INTEGER", "s"),
            ("ws_iso_d", "TEXT", ""), ("ws_iso_ts", "TEXT", ""),
        )
        meta = TableMeta(
            "dt_cases", "dt_cases", "row", 20,
            tuple(ColumnMeta(cn, ct, unit=cu) for cn, ct, cu in col_names),
        )
        _write_meta(conn, meta)

    with SqlSession([("S1", SourceSql("SRC_R4R1F3", "r4r1f3.sqlite", "sqlite", dt_db, (meta,), False))]) as sess:
        for samp_rows, grp_lim in ((50, 95000), (4, 95000), (4, 1)):
            monkeypatch.setattr(sn_mod, "_DATE_GROUP_LIMIT", grp_lim)
            res = build_shape_notes(
                sess, "Check all date and time columns",
                cfg=ShapeNotesConfig(sample_rows=samp_rows, max_lines=40, max_chars=8000, max_tokens=2500),
            )
            df = {d["column"]: d for d in res.to_dict()["tables"][0]["date_formats"]}

            # 3a: YYYY/MM, YYYY/99, YYYY-99, and pure 01..12 YYYY-YY rejected!
            for bad_fy in ("ym_slash", "fy_bad_99", "ym_dash_ambig"):
                assert bad_fy not in df, (samp_rows, grp_lim, bad_fy, df.get(bad_fy))
            assert df["fy_ok_slash"]["pattern"] == "FISCAL_OR_RANGE_YEAR"
            assert df["fy_ok_slash"]["lexical_order_safe"] is True

            # 3b: 9-digit fractional seconds rendered with 9 f's; mixed fractional is not lexical_order_safe
            assert df["its_nano"]["pattern"] == "ISO_TIMESTAMP" and df["its_nano"]["lexical_order_safe"] is True
            assert "YYYY-MM-DDTHH:MM:SS.fffffffffZ" in res.text
            assert df["its_mix_frac"]["pattern"] == "ISO_TIMESTAMP"
            assert df["its_mix_frac"]["lexical_order_safe"] is False

            # 3c: SQL CTE vs Python parity (`026:00:..`, `185001..`, `220001..`, sample != 'pending')
            assert "o24_lz" not in df
            assert df["o24_mix_lz"]["pattern"] == "MIXED" and df["o24_mix_lz"]["all_match"] is False
            assert "025:10:00" not in df["o24_mix_lz"]["sample"]
            assert "ymd_1850" not in df and "ymd_2200" not in df
            assert df["mix_pending_first"]["pattern"] == "MIXED"
            assert df["mix_pending_first"]["sample"].startswith("2024-06-")

            # 3d: MIXED slash count = 10/10 and 10/11; singular 1 row; HHH:MM:SS label
            assert df["sl_both_10"]["pattern"] == "MIXED"
            assert "10 non-empty rows match slash dates (9 day-first >12, 1 month-first >12)" in res.text
            assert df["sl_both_11"]["pattern"] == "MIXED"
            assert "10/11 non-empty rows match slash dates" in res.text
            assert "1 rows" not in res.text
            assert "1 row matches YYYY-MM-DD, 1 row matches ISO timestamp" in res.text
            assert "19/20 non-empty rows match HHH:MM:SS" in res.text

            # 3e: Untrimmed whitespace in raw SQLite column -> lexical_order_safe=False, after trim, no raw 10-char
            assert df["ws_iso_d"]["lexical_order_safe"] is False
            assert df["ws_iso_ts"]["lexical_order_safe"] is False
            ws_lines = [ln for ln in res.text.splitlines() if "`ws_iso_d`" in ln or "`ws_iso_ts`" in ln]
            assert len(ws_lines) == 2
            for wln in ws_lines:
                assert "after trim" in wln
                assert "first 10 chars YYYY-MM-DD" not in wln


def test_d3_r4_rev1_f4_end_ge_start_strict_comparability_full_ts_and_stem_pairing(tmp_path: Path) -> None:
    import sqlite3

    f4_db = tmp_path / "r4_rev1_f4.sqlite"
    with sqlite3.connect(f4_db) as conn:
        # 1. Ambiguous slash ('06/01/2024' vs '05/02/2024' is inverted under MM/DD/YYYY!) -> MUST reject!
        conn.execute("CREATE TABLE ambig_se (_row INTEGER, start_date TEXT, end_date TEXT)")
        conn.executemany(
            "INSERT INTO ambig_se VALUES (?, ?, ?)",
            [(i, "06/01/2024", "05/02/2024" if i == 5 else None) for i in range(1, 6)],
        )
        # 2. Mismatched formats (ISO_DATE start_date vs ISO_TIMESTAMP end_date) -> MUST reject!
        conn.execute("CREATE TABLE mismatch_se (_row INTEGER, start_date TEXT, end_date TEXT)")
        conn.executemany(
            "INSERT INTO mismatch_se VALUES (?, ?, ?)",
            [(i, "2024-05-10", "2024-05-10T09:00:00Z" if i == 5 else None) for i in range(1, 6)],
        )
        # 3. Same-day inverted timestamp ('2024-05-10T14:00:00Z' -> '2024-05-10T09:00:00Z') -> MUST reject!
        conn.execute("CREATE TABLE inv_ts_se (_row INTEGER, start_date TEXT, end_date TEXT)")
        conn.executemany(
            "INSERT INTO inv_ts_se VALUES (?, ?, ?)",
            [(i, "2024-05-10T14:00:00Z", "2024-05-10T09:00:00Z" if i == 5 else None) for i in range(1, 6)],
        )
        # 4. Same-day valid timestamp ('15/05/2024 09:00:00' -> '15/05/2024 14:30:00') -> MUST accept!
        conn.execute("CREATE TABLE ok_dmy_ts (_row INTEGER, start_date TEXT, end_date TEXT)")
        conn.executemany(
            "INSERT INTO ok_dmy_ts VALUES (?, ?, ?)",
            [(i, "15/05/2024 09:00:00", "15/05/2024 14:30:00" if i == 5 else None) for i in range(1, 6)],
        )
        # 5. Multiple pairs: `end_date >= start_date` holds, `valid_to >= start_date` also holds,
        #    but `valid_to < valid_from` ('2023-01-01' < '2024-06-01') -> `valid_to` MUST NOT pair with `start_date`!
        conn.execute(
            "CREATE TABLE multi_pairs (_row INTEGER, start_date TEXT, end_date TEXT, "
            "valid_from TEXT, valid_to TEXT, lease_start_date TEXT, permit_end_date TEXT)"
        )
        conn.executemany(
            "INSERT INTO multi_pairs VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    i,
                    "2020-01-01",
                    "2022-01-01" if i == 5 else None,
                    "2024-06-01",
                    "2023-01-01" if i == 5 else None,
                    "2020-01-01",
                    "2025-01-01" if i == 5 else None,
                )
                for i in range(1, 6)
            ],
        )
        # 6. Both pairs valid (`start_date <-> end_date` AND `valid_from <-> valid_to`) -> pairs each with its own stem!
        conn.execute(
            "CREATE TABLE both_pairs_ok (_row INTEGER, start_date TEXT, end_date TEXT, valid_from TEXT, valid_to TEXT)"
        )
        conn.executemany(
            "INSERT INTO both_pairs_ok VALUES (?, ?, ?, ?, ?)",
            [
                (
                    i,
                    "2020-01-01",
                    "2022-01-01" if i == 5 else None,
                    "2023-06-01",
                    "2024-06-01" if i == 5 else None,
                )
                for i in range(1, 6)
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        se_cols = (ColumnMeta("_row", "INTEGER"), ColumnMeta("start_date", "TEXT"), ColumnMeta("end_date", "TEXT"))
        metas = (
            TableMeta("ambig_se", "ambig_se", "row", 5, se_cols),
            TableMeta("mismatch_se", "mismatch_se", "row", 5, se_cols),
            TableMeta("inv_ts_se", "inv_ts_se", "row", 5, se_cols),
            TableMeta("ok_dmy_ts", "ok_dmy_ts", "row", 5, se_cols),
            TableMeta(
                "multi_pairs", "multi_pairs", "row", 5,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("start_date", "TEXT"),
                    ColumnMeta("end_date", "TEXT"),
                    ColumnMeta("valid_from", "TEXT"),
                    ColumnMeta("valid_to", "TEXT"),
                    ColumnMeta("lease_start_date", "TEXT"),
                    ColumnMeta("permit_end_date", "TEXT"),
                ),
            ),
            TableMeta(
                "both_pairs_ok", "both_pairs_ok", "row", 5,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("start_date", "TEXT"),
                    ColumnMeta("end_date", "TEXT"),
                    ColumnMeta("valid_from", "TEXT"),
                    ColumnMeta("valid_to", "TEXT"),
                ),
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_R4R1F4", "r4r1f4.sqlite", "sqlite", f4_db, metas, False))]) as sess:
        for samp in (10, 2):
            res = build_shape_notes(
                sess, "How many active permits?",
                cfg=ShapeNotesConfig(sample_rows=samp, max_tables=8, max_lines=32, max_chars=6000, max_tokens=2000),
            )
            by_t = {t["table"]: t for t in res.to_dict()["tables"]}
            assert by_t["ambig_se"]["nullable_active_end_cols"] == []
            assert by_t["mismatch_se"]["nullable_active_end_cols"] == []
            assert by_t["inv_ts_se"]["nullable_active_end_cols"] == []
            assert [e["column"] for e in by_t["ok_dmy_ts"]["nullable_active_end_cols"]] == ["end_date"]
            assert [e["column"] for e in by_t["multi_pairs"]["nullable_active_end_cols"]] == ["end_date"]
            assert "`valid_to` >= `start_date`" not in res.text
            assert "`permit_end_date`" not in res.text
            assert [e["column"] for e in by_t["both_pairs_ok"]["nullable_active_end_cols"]] == [
                "end_date", "valid_to",
            ]
            assert "`end_date` >= `start_date`" in res.text
            assert "`valid_to` >= `valid_from`" in res.text


def test_d3_r4_rev1_f5_proportion_scale_exact_proof_reasons(tmp_path: Path) -> None:
    tbl_sum_csv = b"sector,share\nResidential,0.25\nTransport,0.35\nIndustry,0.40\n"
    grp_sum_csv = b"year,sector,share\n2022,A,0.30\n2022,B,0.70\n2023,A,0.45\n2023,B,0.55\n"
    paired_pct_csv = b"district,share_pct,share_frac\nNorth,15.0,0.15\nSouth,50.0,0.50\nWest,80.0,0.80\n"
    sess, _ = _session_from_sources(
        tmp_path,
        {"tbl_sum.csv": tbl_sum_csv, "grp_sum.csv": grp_sum_csv, "paired_pct.csv": paired_pct_csv},
        sub="r4_rev1_f5",
    )
    with sess:
        for samp in (10, 2):
            res = build_shape_notes(
                sess, "Check shares",
                cfg=ShapeNotesConfig(sample_rows=samp, max_tables=6, max_lines=20, max_chars=4000, max_tokens=1200),
            )
            assert "(group sums = 1.0)" not in res.text
            assert "`share` has non-null values in [0.25, 0.4] (table sum = 1.0)" in res.text
            assert "`share` has non-null values in [0.3, 0.7] (per-`year` sums = 1.0)" in res.text
            assert (
                "`share_frac` has non-null values in [0.15, 0.8] (100 * `share_frac` matches `share_pct`)"
                in res.text
            )


def test_d3_r4_rev1_f6_bbox_half_null_inverted_and_bare_proj_parity(tmp_path: Path) -> None:
    import sqlite3

    bb_db = tmp_path / "r4_rev1_f6.sqlite"
    with sqlite3.connect(bb_db) as conn:
        bbox_ddl = (
            "_row INTEGER, geom_area_m2 REAL, "
            "bbox_min_x REAL, bbox_max_x REAL, bbox_min_y REAL, bbox_max_y REAL"
        )
        for tnm in ("bb_half_null", "bb_proj_half", "bb_inv", "bb_ok_with_null"):
            conn.execute(f"CREATE TABLE {tnm} ({bbox_ddl})")
        conn.executemany(
            "INSERT INTO bb_half_null VALUES (?, ?, ?, ?, ?, ?)",
            [(1, 100.0, 21.4, 21.5, 41.9, 42.0), (2, 120.0, 21.4, None, 41.9, 42.0), (3, 90.0, 21.4, 21.5, 41.9, 42.0)],
        )
        conn.executemany(
            "INSERT INTO bb_proj_half VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, 100.0, 21.4, 21.5, 41.9, 42.0),
                (2, 120.0, 530000.0, None, 41.9, 42.0),
                (3, 90.0, 21.4, 21.5, 41.9, 42.0),
            ],
        )
        conn.executemany(
            "INSERT INTO bb_inv VALUES (?, ?, ?, ?, ?, ?)",
            [(1, 100.0, 21.4, 21.5, 41.9, 42.0), (2, 120.0, 21.8, 21.2, 41.9, 42.0), (3, 90.0, 21.4, 21.5, 41.9, 42.0)],
        )
        conn.executemany(
            "INSERT INTO bb_ok_with_null VALUES (?, ?, ?, ?, ?, ?)",
            [(1, 100.0, 21.4, 21.5, 41.9, 42.0), (2, None, None, None, None, None), (3, 90.0, 21.4, 21.6, 41.9, 42.1)],
        )
        conn.execute(
            "CREATE TABLE bb_bare_proj (_row INTEGER, geom_wkt TEXT, geom_area_m2 REAL, "
            "bbox_min_x REAL, bbox_max_x REAL, bbox_min_y REAL, bbox_max_y REAL)"
        )
        conn.executemany(
            "INSERT INTO bb_bare_proj VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "POINT (530000 180000)", 100.0, 21.4, 21.5, 41.9, 42.0),
                (2, "POINT (530100 180100)", 120.0, 21.4, 21.5, 41.9, 42.0),
                (3, "POINT (530200 180200)", 90.0, 21.4, 21.5, 41.9, 42.0),
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        bb_cols = (
            ColumnMeta("_row", "INTEGER"),
            ColumnMeta("geom_area_m2", "REAL"),
            ColumnMeta("bbox_min_x", "REAL"),
            ColumnMeta("bbox_max_x", "REAL"),
            ColumnMeta("bbox_min_y", "REAL"),
            ColumnMeta("bbox_max_y", "REAL"),
        )
        metas = (
            TableMeta("bb_half_null", "bb_half_null", "row", 3, bb_cols),
            TableMeta("bb_proj_half", "bb_proj_half", "row", 3, bb_cols),
            TableMeta("bb_inv", "bb_inv", "row", 3, bb_cols),
            TableMeta("bb_ok_with_null", "bb_ok_with_null", "row", 3, bb_cols),
            TableMeta(
                "bb_bare_proj", "bb_bare_proj", "row", 3,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("geom_wkt", "TEXT"), *bb_cols[1:]),
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_R4R1F6", "r4r1f6.sqlite", "sqlite", bb_db, metas, False))]) as sess:
        for samp in (10, 1):
            res = build_shape_notes(
                sess, "Check spatial bbox bounds",
                cfg=ShapeNotesConfig(sample_rows=samp, max_tables=8, max_lines=24, max_chars=5000, max_tokens=1500),
            )
            for bad_tbl in ("bb_half_null", "bb_proj_half", "bb_inv", "bb_bare_proj"):
                bad_lines = [ln for ln in res.text.splitlines() if ln.startswith(f"- {bad_tbl} ")]
                assert all("[-180,180]" not in ln for ln in bad_lines), (samp, bad_tbl, bad_lines)
            ok_lines = [ln for ln in res.text.splitlines() if ln.startswith("- bb_ok_with_null ")]
            assert any("bbox within [-180,180]×[-90,90]" in ln for ln in ok_lines), (samp, ok_lines)


def test_d3_r4_rev1_f7_gtfs_direction_id_limit_k_plus_1_saturation(tmp_path: Path) -> None:
    gtfs_6dir = _make_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,7B,3\n",
        "trips.txt": (
            b"route_id,service_id,trip_id,direction_id\n"
            b"R1,S1,T1,D0\nR1,S1,T2, D0 \nR1,S1,T3,D1\nR1,S1,T4,D2\nR1,S1,T5,D3\nR1,S1,T6,D4\nR1,S1,T7,D5\n"
        ),
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,ST1,1\nT2,08:10:00,08:10:00,ST1,1\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,0,0,20260301,20260331\n"
        ),
    })
    d_dir = tmp_path / "data_r4r1_f7"
    src_g = _write_source(d_dir, "gtfs_6dir.zip", gtfs_6dir, "SRC_G6D")
    store = SqlStore(d_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache_r4r1_f7")
    mat_g = store.materialize(src_g)
    for use_tv in (True, False):
        with SqlSession([("S1", mat_g)], gtfs_trips_view=use_tv) as sess:
            res = build_shape_notes(sess, "How many trips per direction?")
            g = res.to_dict()["gtfs"][0]
            assert g["verified"] is True
            assert g["direction_values"] == []
            assert "`direction_id` (6 distinct values)" in res.text
            assert "`direction_id` in {" not in res.text


def test_d3_r4_rev2_block_unit_uniformity_pct_partial_and_unverified(tmp_path: Path) -> None:
    import sqlite3

    # Case 1A: Block 1 'Share (%)' + Block 2 'Generation (GWh)' with values in [20, 65]
    # Case 1B: Block 1 'Generation (GWh)' + Block 2 'Number of plants' (unitless block)
    # Positive control: Sheet-level '(GWh)' with unitless regional blocks ('Espoo', 'Vantaa')
    wb_blocks = xlsx({
        "mix_pct_gwh": {
            1: ["Share (%)"],
            2: ["Fuel", "2021", "2022", "2023"],
            3: ["Solar", 35.0, 40.0, 45.0],
            4: ["Wind", 65.0, 60.0, 55.0],
            6: ["Generation (GWh)"],
            7: ["Fuel", "2021", "2022", "2023"],
            8: ["Solar", 20.0, 25.0, 30.0],
            9: ["Wind", 50.0, 55.0, 60.0],
        },
        "mix_gwh_count": {
            1: ["Generation (GWh)"],
            2: ["Fuel", "2021", "2022", "2023"],
            3: ["Solar", 120, 140, 165],
            4: ["Wind", 210, 230, 260],
            6: ["Number of plants"],
            7: ["Fuel", "2021", "2022", "2023"],
            8: ["Solar", 12, 14, 16],
            9: ["Wind", 8, 9, 11],
        },
        "uniform_reg": {
            1: ["Electricity generation (GWh)"],
            2: ["Espoo"],
            3: ["Fuel", "2021", "2022", "2023"],
            4: ["Solar", 40, 45, 50],
            5: ["Wind", 70, 75, 80],
            7: ["Vantaa"],
            8: ["Fuel", "2021", "2022", "2023"],
            9: ["Solar", 30, 35, 40],
            10: ["Wind", 55, 60, 65],
        },
    })
    sess_wb, _ = _session_from_sources(tmp_path, {"blk_units.xlsx": wb_blocks}, sub="r4_rev2_wb")
    with sess_wb:
        res_wb = build_shape_notes(
            sess_wb, "Compare 2021 to 2023 across blocks",
            cfg=ShapeNotesConfig(max_tables=6, max_lines=24, max_chars=5000, max_tokens=1500),
        )
        by_wb = {t["table"]: t for t in res_wb.to_dict()["tables"]}

        mpg = by_wb["mix_pct_gwh"]
        assert mpg["units"] == []
        assert mpg["wide_year_groups"] == [["c", "2021", "2023", ""]]
        mpg_lines = [ln for ln in res_wb.text.splitlines() if "mix_pct_gwh" in ln]
        assert any("carry distinct units in `_block` labels" in ln for ln in mpg_lines)
        assert all("[%]" not in ln and "[GWh]" not in ln for ln in mpg_lines)

        mgc = by_wb["mix_gwh_count"]
        assert mgc["units"] == []
        assert mgc["wide_year_groups"] == [["c", "2021", "2023", ""]]
        mgc_lines = [ln for ln in res_wb.text.splitlines() if "mix_gwh_count" in ln]
        assert any("only some `_block` labels carry explicit units" in ln for ln in mgc_lines)
        assert all("distinct units in `_block` labels" not in ln and "[GWh]" not in ln for ln in mgc_lines)

        ureg = by_wb["uniform_reg"]
        assert ureg["blocks_verified"] is True
        assert ureg["wide_year_groups"] == [["c", "2021", "2023", "GWh"]]

    # Case 1C: SQLite `_block` tables — unverified `_block` (budget cutoff) and explicit pct header out-of-bounds
    rev2_db = tmp_path / "r4_rev2.sqlite"
    with sqlite3.connect(rev2_db) as conn:
        conn.execute(
            "CREATE TABLE unver_blk (_row INTEGER, rec_id TEXT, _block TEXT, y_2021 REAL, y_2022 REAL, y_2023 REAL)"
        )
        conn.executemany(
            "INSERT INTO unver_blk VALUES (?, ?, ?, ?, ?, ?)",
            [
                (i, f"R{i}", "Generation (GWh)" if i <= 3 else "Number of plants", 10.0 * i, 11.0 * i, 12.0 * i)
                for i in range(1, 7)
            ],
        )
        conn.execute("CREATE TABLE hdr_pct_oob (_row INTEGER, _block TEXT, share_pct REAL)")
        conn.executemany(
            "INSERT INTO hdr_pct_oob VALUES (?, ?, ?)",
            [
                (1, "Share (%)", 40.0),
                (2, "Share (%)", 60.0),
                (3, "Generation (GWh)", 250.0),
                (4, "Generation (GWh)", 310.0),
            ],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "unver_blk", "unver_blk", "sheet_row", 6,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("rec_id", "TEXT"),
                    ColumnMeta("_block", "TEXT"),
                    ColumnMeta("y_2021", "REAL", unit="GWh"),
                    ColumnMeta("y_2022", "REAL", unit="GWh"),
                    ColumnMeta("y_2023", "REAL", unit="GWh"),
                ),
                sheet_name="unver_blk",
                unit="GWh",
            ),
            TableMeta(
                "hdr_pct_oob", "hdr_pct_oob", "sheet_row", 4,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("_block", "TEXT"),
                    ColumnMeta("share_pct", "REAL", "Share (%)", unit="%"),
                ),
                sheet_name="hdr_pct_oob",
                unit="%",
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_R4R2", "r4r2.sqlite", "sqlite", rev2_db, metas, False))]) as sess_s:
        res_unv = build_shape_notes(
            sess_s, "Check unver_blk", active_tables=("unver_blk",),
            cfg=ShapeNotesConfig(sample_rows=2, max_queries=2),
        )
        t_unv = res_unv.to_dict()["tables"][0]
        assert t_unv["verified"] is True
        assert t_unv["blocks_verified"] is False
        assert t_unv["units"] == []
        assert t_unv["wide_year_groups"] == [["y", "2021", "2023", ""]]
        assert "[GWh]" not in res_unv.text

        res_oob = build_shape_notes(sess_s, "Check hdr_pct_oob", active_tables=("hdr_pct_oob",))
        assert res_oob.to_dict()["tables"][0]["units"] == []


def test_d3_r4_rev3_no_undocumented_sentinel_scale_blank_end_date_or_set_truncation(tmp_path: Path) -> None:
    import sqlite3

    r3_db = tmp_path / "r4_rev3.sqlite"
    with sqlite3.connect(r3_db) as conn:
        # 1. Undocumented -1 / -9999 in % and share columns MUST NOT be excluded as NULL for scale or [min, max]:
        conn.execute(
            "CREATE TABLE pct_with_neg (_row INTEGER, yoy_pct REAL, humidity_pct REAL, share REAL)"
        )
        conn.executemany(
            "INSERT INTO pct_with_neg VALUES (?, ?, ?, ?)",
            [
                (1, -1.0, -9999.0, -1.0),
                *((i, float(i + 3), float(40 + i), 0.1 if i <= 11 else 0.0) for i in range(2, 21)),
            ],
        )
        # 2. Blank string '' in end_date is NOT SQL NULL; blank string '' in start_date is non-empty, not non-null:
        conn.execute("CREATE TABLE blank_end (_row INTEGER, start_date TEXT, end_date TEXT)")
        conn.executemany(
            "INSERT INTO blank_end VALUES (?, ?, ?)",
            [(i, "2020-01-10", "2024-06-01" if i == 20 else "") for i in range(1, 21)],
        )
        conn.execute("CREATE TABLE blank_start (_row INTEGER, start_date TEXT, end_date TEXT)")
        conn.executemany(
            "INSERT INTO blank_start VALUES (?, ?, ?)",
            [
                (i, "" if i == 1 else "2020-01-10", "2024-06-01" if i == 20 else None)
                for i in range(1, 21)
            ],
        )
        # 3. >6 text missing markers (7 and 13), >6 hierarchical summary rows, and >6 companion markers:
        conn.execute("CREATE TABLE markers_many (_row INTEGER, m7 TEXT, m13 TEXT)")
        mks_7 = ["?", ":", "c", "u", "x", "z", "n.a."]
        mks_13 = [f"[m{k}]" for k in range(1, 14)]
        conn.executemany(
            "INSERT INTO markers_many VALUES (?, ?, ?)",
            [
                (
                    i,
                    mks_7[i - 1] if i <= 7 else f"{i}.5",
                    mks_13[i - 1] if i <= 13 else f"{i}.5",
                )
                for i in range(1, 61)
            ],
        )
        conn.execute("CREATE TABLE hier_7 (_row INTEGER, cat TEXT, v1 REAL, v2 REAL)")
        hier_rows: list[tuple[int, str, float, float]] = []
        r_no = 1
        grand_1 = 0.0
        grand_2 = 0.0
        for s_idx in range(1, 7):
            a1, b1 = float(s_idx * 10), float(s_idx * 5)
            a2, b2 = float(s_idx * 20), float(s_idx * 15)
            hier_rows.append((r_no, f"Leaf {s_idx}A", a1, a2))
            hier_rows.append((r_no + 1, f"Leaf {s_idx}B", b1, b2))
            hier_rows.append((r_no + 2, f"Sec {s_idx} (total)", a1 + b1, a2 + b2))
            r_no += 3
            grand_1 += a1 + b1
            grand_2 += a2 + b2
        hier_rows.append((r_no, "Total", grand_1, grand_2))
        conn.executemany("INSERT INTO hier_7 VALUES (?, ?, ?, ?)", hier_rows)

        conn.execute("CREATE TABLE comp_sheet (_row INTEGER, region TEXT, ops REAL)")
        conn.executemany("INSERT INTO comp_sheet VALUES (?, ?, ?)", [(1, "North", 10.0), (2, "South", None)])
        conn.execute("CREATE TABLE markers (_row INTEGER, sheet TEXT, col_name TEXT, marker TEXT)")
        conn.executemany(
            "INSERT INTO markers VALUES (?, ?, ?, ?)",
            [(k, "comp_sheet", "ops", f"[k{k}]") for k in range(1, 8)],
        )
        conn.execute("CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)")
        conn.execute("INSERT INTO _sql_source VALUES (0)")
        conn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT NOT NULL, "
            "locator_kind TEXT NOT NULL, member_path TEXT NOT NULL, sheet_name TEXT NOT NULL, "
            "pointer_prefix TEXT NOT NULL, row_count INTEGER NOT NULL, sample_row INTEGER NOT NULL, "
            "sample_cell TEXT NOT NULL, title TEXT NOT NULL, unit TEXT NOT NULL, columns_json TEXT NOT NULL)"
        )
        metas = (
            TableMeta(
                "pct_with_neg", "pct_with_neg", "row", 20,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("yoy_pct", "REAL", "YoY (%)", unit="%"),
                    ColumnMeta("humidity_pct", "REAL", "Humidity (%)", unit="%"),
                    ColumnMeta("share", "REAL"),
                ),
            ),
            TableMeta(
                "blank_end", "blank_end", "row", 20,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("start_date", "TEXT"), ColumnMeta("end_date", "TEXT")),
            ),
            TableMeta(
                "blank_start", "blank_start", "row", 20,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("start_date", "TEXT"), ColumnMeta("end_date", "TEXT")),
            ),
            TableMeta(
                "markers_many", "markers_many", "row", 60,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("m7", "TEXT"), ColumnMeta("m13", "TEXT")),
            ),
            TableMeta(
                "hier_7", "hier_7", "row", len(hier_rows),
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("cat", "TEXT"),
                    ColumnMeta("v1", "REAL"),
                    ColumnMeta("v2", "REAL"),
                ),
            ),
            TableMeta(
                "comp_sheet", "comp_sheet", "sheet_row", 2,
                (ColumnMeta("_row", "INTEGER"), ColumnMeta("region", "TEXT"), ColumnMeta("ops", "REAL")),
                sheet_name="comp_sheet",
            ),
            TableMeta(
                "markers", "markers", "sheet_row", 7,
                (
                    ColumnMeta("_row", "INTEGER"),
                    ColumnMeta("sheet", "TEXT"),
                    ColumnMeta("col_name", "TEXT"),
                    ColumnMeta("marker", "TEXT"),
                ),
                sheet_name="markers",
            ),
        )
        for m in metas:
            _write_meta(conn, m)

    with SqlSession([("S1", SourceSql("SRC_R4R3", "r4r3.sqlite", "sqlite", r3_db, metas, False))]) as sess:
        for samp in (100, 15):
            res = build_shape_notes(
                sess, "Check percentages, active dates, markers, and totals",
                cfg=ShapeNotesConfig(sample_rows=samp, max_tables=10, max_lines=32, max_chars=8000, max_tokens=2500),
            )
            by_t = {t["table"]: t for t in res.to_dict()["tables"]}

            pwn = by_t["pct_with_neg"]
            u_map = {u["column"]: u for u in pwn["units"]}
            assert u_map["yoy_pct"]["scale"] == "" and u_map["yoy_pct"]["min_value"] == -1.0
            assert u_map["humidity_pct"]["scale"] == "" and u_map["humidity_pct"]["min_value"] == -9999.0
            assert "share" not in u_map or (u_map["share"]["scale"] == "" and u_map["share"]["min_value"] == -1.0)
            assert "has non-null values in [5," not in res.text
            assert "has non-null values in [42," not in res.text
            assert "table sum = 1.0" not in res.text

            assert by_t["blank_end"]["nullable_active_end_cols"] == []
            assert not any("is NULL in" in ln for ln in res.text.splitlines() if ln.startswith("- blank_end:"))
            assert by_t["blank_start"]["nullable_active_end_cols"] == [
                {"column": "end_date", "null_count": 19, "row_count": 20, "verified": True}
            ]
            assert "`start_date` is non-empty in 19/20 rows" in res.text
            assert "`start_date` is non-null in 19/20 rows" not in res.text

            mm_nm = {m["column"]: m for m in by_t["markers_many"]["null_markers"]}
            assert sorted(mm_nm["m7"]["markers"]) == sorted(mks_7)
            assert sorted(mm_nm["m13"]["markers"]) == sorted(mks_13)
            assert "'n.a.'" in res.text
            assert "13 rows across 13 text markers" in res.text

            h7_lines = [ln for ln in res.text.splitlines() if ln.startswith("- hier_7:")]
            assert any("'Sec 6 (total)', 'Total'" in ln for ln in h7_lines)

            cs_lines = [ln for ln in res.text.splitlines() if ln.startswith("- comp_sheet:")]
            assert any("(+1 more)" in ln for ln in cs_lines)
