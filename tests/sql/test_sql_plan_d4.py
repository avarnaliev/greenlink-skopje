"""Tests for Package D4 (`genai_skopje.sql.plan_sql`): deterministic SQL compilation and execution.

All fixtures use synthetic invented datasets only (zero competition Test data).
"""

from __future__ import annotations

import pytest

from genai_skopje.answering.correction import correct_understanding
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.understanding import EXCLUDE, Compare, Filter, Part, Period, Understanding
from genai_skopje.sql.binding import (
    AMBIGUOUS,
    BOUND,
    CLOSEST,
    NOT_SAMPLED,
    POLARITY_MISMATCH,
    UNKNOWN,
    Binding,
    Candidate,
    Reading,
)
from genai_skopje.sql.plan_sql import (
    FALLBACK_CORRECTION_MARKS,
    SAFE_CORRECTION_MARKS,
    CompiledPlan,
    D4Outcome,
    D4Stats,
    PlanSqlConfig,
    check_plan_eligibility,
    classify_correction_marks,
    classify_question_type,
    compile_plan,
    execute_compiled_plan,
    quote_ident,
    quote_literal,
    run_plan_sql,
)

LEXICON = load_lexicon()


def _simple_count_reading() -> Understanding:
    return Understanding(
        parts=(Part("COUNT", "trees", "tree", filters=(Filter("district", "Centar"),)),),
        answer_type="count",
    )


def _bound_district_binding() -> Binding:
    return Binding(
        part=1,
        filter=1,
        readings=(Reading("trees", "district"),),
        values=(Candidate("trees", "district", "Centar"),),
        value_status=BOUND,
    )


# ---------------------------------------------------------------------------
# Step 1: Eligibility gate, 36f7e03 correction marks, and telemetry counters
# ---------------------------------------------------------------------------


def test_step1_exact_mark_sets_match_d1_36f7e03() -> None:
    assert FALLBACK_CORRECTION_MARKS == frozenset({
        "period_unread",
        "op_mismatch",
        "polarity_mismatch",
        "depends_added",
        "decimals_unmatched",
    })
    assert SAFE_CORRECTION_MARKS == frozenset({
        # The program's periods (exp/p4, 29.11.2026): its sure period, a pick among its readings, a part kept as before.
        "period_program",
        "period_picked",
        "period_ambiguous",
        "period_bound",
        "period_iso",
        "value_period",
        "date_iso",
        "number_plain",
        "unit",
    })
    assert all(classify_correction_marks((mark,)) is None
               for mark in ("period_program", "period_picked", "period_ambiguous"))


@pytest.mark.parametrize(
    "mark",
    ["period_unread", "op_mismatch", "polarity_mismatch", "depends_added", "decimals_unmatched"],
)
def test_step1_fallback_correction_marks_trigger_immediate_fallback(mark: str) -> None:
    assert classify_correction_marks((mark,)) == mark
    reason = check_plan_eligibility(
        _simple_count_reading(),
        (_bound_district_binding(),),
        marks=("number_plain", mark),
    )
    assert reason == mark


def test_step1_safe_conversion_marks_all_permit_d4() -> None:
    all_safe = ("period_bound", "period_iso", "value_period", "date_iso", "number_plain", "unit")
    assert classify_correction_marks(()) is None
    assert classify_correction_marks(all_safe) is None
    assert check_plan_eligibility(
        _simple_count_reading(),
        (_bound_district_binding(),),
        marks=all_safe,
    ) is None


@pytest.mark.parametrize("bad_mark", ["unexpected_mark", "legacy_removed_mark"])
def test_step1_unrecognized_correction_mark_fails_closed(bad_mark: str) -> None:
    assert classify_correction_marks(("date_iso", bad_mark)) == "unknown_correction_mark"
    reason = check_plan_eligibility(
        _simple_count_reading(),
        (_bound_district_binding(),),
        marks=(bad_mark,),
    )
    assert reason == "unknown_correction_mark"


def test_step1_real_correct_understanding_marks_align_with_eligibility() -> None:
    # 1. Benign conversions: period_bound + number_plain + unit -> eligible!
    r_ok = Understanding(
        parts=(
            Part(
                "COUNT",
                "parks",
                "park",
                filters=(
                    Filter("opened", period=Period("2020-01-01", "today"), comparator=">="),
                    Filter("area", "1,200,000 square metres", comparator=">="),
                ),
            ),
        ),
        answer_type="count",
    )
    fixed_ok, marks_ok = correct_understanding(
        r_ok, "How many parks of at least 1,200,000 square metres opened from 2020 onwards?", LEXICON,
    )
    assert set(marks_ok) == {"period_bound", "number_plain", "unit"}
    bindings_ok = (
        Binding(1, 1, (Reading("parks", "opened_date"),)),
        Binding(1, 2, (Reading("parks", "area_m2"),)),
    )
    assert check_plan_eligibility(fixed_ok, bindings_ok, marks_ok) is None

    # 2. Doubtful open period text -> period_unread -> fallback!
    r_unread = Understanding(
        parts=(Part("COUNT", "parks", "park", filters=(Filter("opened", "since 13/2/2008"),)),),
        answer_type="count",
    )
    fixed_u, marks_u = correct_understanding(r_unread, "How many parks opened since 13/2/2008?", LEXICON)
    assert "period_unread" in marks_u
    assert check_plan_eligibility(
        fixed_u, (Binding(1, 1, (Reading("parks", "opened"),)),), marks_u,
    ) == "period_unread"

    # 3. Missing dependency added by correction -> depends_added -> fallback!
    r_dep = Understanding(
        parts=(
            Part("COUNT", "parks", "park", filters=(Filter("zone", "A"),)),
            Part("COUNT", "parks", "park"),
            Part("SHARE", "share", "park", part="1", whole="2", depends_on=(1,)),
        ),
        answer_type="percentage",
    )
    fixed_d, marks_d = correct_understanding(r_dep, "What percentage of parks are in zone A?", LEXICON)
    assert "depends_added" in marks_d
    assert check_plan_eligibility(
        fixed_d, (Binding(1, 1, (Reading("parks", "zone"),), (Candidate("parks", "zone", "A"),), BOUND),), marks_d,
    ) == "depends_added"

    # 4. Polarity mismatch -> polarity_mismatch -> fallback!
    r_pol = Understanding(
        parts=(Part("COUNT", "buildings", "building", filters=(Filter("use", "residential"),)),),
        answer_type="count",
    )
    fixed_p, marks_p = correct_understanding(
        r_pol, "How many buildings excluding residential are recorded?", LEXICON,
    )
    assert "polarity_mismatch" in marks_p
    assert check_plan_eligibility(
        fixed_p,
        (Binding(1, 1, (Reading("b", "use"),), (Candidate("b", "use", "residential"),), BOUND),),
        marks_p,
    ) == "polarity_mismatch"

    # 5. Op mismatch -> op_mismatch -> fallback!
    r_op = Understanding(
        parts=(Part("AVG", "area", "park"),),
        answer_type="decimal",
    )
    fixed_o, marks_o = correct_understanding(r_op, "What is the total area of parks?", LEXICON)
    assert "op_mismatch" in marks_o
    assert check_plan_eligibility(fixed_o, (), marks_o) == "op_mismatch"


def test_step1_disabled_and_structural_plan_guards() -> None:
    reading = _simple_count_reading()
    binding = (_bound_district_binding(),)

    # Guard: disabled config immediately declines without touching SQL.
    assert check_plan_eligibility(reading, binding, cfg=PlanSqlConfig(enabled=False)) == "disabled"

    # None / empty / oversized parts.
    assert check_plan_eligibility(None, ()) == "no_understanding"
    assert check_plan_eligibility(Understanding((), "count"), ()) == "empty_parts"
    many_parts = tuple(Part("COUNT", "trees", "tree") for _ in range(7))
    assert check_plan_eligibility(
        Understanding(many_parts, "count"), (), cfg=PlanSqlConfig(max_parts=6),
    ) == "too_many_parts"

    # Non-empty Part.notes -> fallback.
    noted = Understanding((Part("COUNT", "trees", "tree", notes=("check header",)),), "count")
    assert check_plan_eligibility(noted, ()) == "part_notes"

    # Unsupported LIST op by default; allowed only when allow_list_op=True.
    list_reading = Understanding((Part("LIST", "species", "tree"),), "list")
    assert check_plan_eligibility(list_reading, ()) == "unsupported_op_list"
    assert check_plan_eligibility(list_reading, (), cfg=PlanSqlConfig(allow_list_op=True)) is None

    # Unknown op and COMPARE missing Compare spec.
    bad_op = Understanding((Part("WINDOW_GAP", "gap", "event"),), "decimal")
    assert check_plan_eligibility(bad_op, ()) == "unsupported_op"
    no_cmp = Understanding((Part("COMPARE", "trees", "tree", compare=None),), "yes_no")
    assert check_plan_eligibility(no_cmp, ()) == "missing_compare"

    # Invalid depends_on index & dependency cycles.
    self_dep = Understanding((Part("COUNT", "trees", "tree", depends_on=(1,)),), "count")
    assert check_plan_eligibility(self_dep, ()) == "invalid_depends_on"
    oob_dep = Understanding((Part("COUNT", "trees", "tree", depends_on=(3,)),), "count")
    assert check_plan_eligibility(oob_dep, ()) == "invalid_depends_on"
    cycle_2 = Understanding(
        (
            Part("VALUE", "a", "row", depends_on=(2,)),
            Part("VALUE", "b", "row", depends_on=(1,)),
        ),
        "decimal",
    )
    assert check_plan_eligibility(cycle_2, ()) == "depends_cycle"


@pytest.mark.parametrize(
    ("status", "expected_reason"),
    [
        (CLOSEST, "value_closest"),
        (AMBIGUOUS, "value_ambiguous"),
        (UNKNOWN, "value_unknown"),
        (NOT_SAMPLED, "value_not_sampled"),
        (POLARITY_MISMATCH, "value_polarity_mismatch"),
    ],
)
def test_step1_non_bound_value_statuses_never_accepted(status: str, expected_reason: str) -> None:
    b = Binding(
        part=1,
        filter=1,
        readings=(Reading("trees", "use"),),
        values=(Candidate("trees", "use", "Residential"),) if status == CLOSEST else (),
        value_status=status,
    )
    assert check_plan_eligibility(_simple_count_reading(), (b,)) == expected_reason


def test_step1_missing_and_ambiguous_column_bindings_rejected() -> None:
    # Missing binding for filter (1, 1).
    assert check_plan_eligibility(_simple_count_reading(), ()) == "missing_binding"

    # Ambiguous column binding.
    amb_col = Binding(
        part=1,
        filter=1,
        readings=(Reading("trees", "district"), Reading("trees", "old_district")),
        values=(Candidate("trees", "district", "Centar"),),
        value_status=BOUND,
    )
    assert check_plan_eligibility(_simple_count_reading(), (amb_col,)) == "column_ambiguous"

    # Unknown column without _block / GTFS / wide_years resolution.
    unk_col = Binding(part=1, filter=1, readings=(), values=(), value_status="")
    num_reading = Understanding(
        (Part("COUNT", "trees", "tree", filters=(Filter("height", "10", comparator=">"),)),),
        "count",
    )
    assert check_plan_eligibility(num_reading, (unk_col,)) == "column_unknown"

    # Guard: _block candidate with value_status=BOUND is permitted past Step 1 gate.
    blk_binding = Binding(
        part=1,
        filter=1,
        readings=(),
        values=(Candidate("tulokset", "_block", "Vantaa"),),
        value_status=BOUND,
    )
    assert check_plan_eligibility(_simple_count_reading(), (blk_binding,)) is None

    # Guard: valid multi-part DAG (2 dependencies -> in_deg transitions 2 -> 1 -> 0) passes.
    valid_dag = Understanding(
        (
            Part("VALUE", "commercial", "row"),
            Part("VALUE", "total", "row"),
            Part("SHARE", "share", "row", part="1", whole="2", depends_on=(1, 2)),
        ),
        "percentage",
    )
    assert check_plan_eligibility(valid_dag, ()) is None

    # Guard: unknown column with shape GTFS, shape wide_year_groups, and empty shape.
    from types import SimpleNamespace

    gtfs_shape = SimpleNamespace(
        truncated=False,
        gtfs=(SimpleNamespace(active_services_view="gtfs_active_services", verified=True),),
        tables=(),
    )
    wide_shape = SimpleNamespace(
        truncated=False,
        gtfs=(),
        tables=(
            SimpleNamespace(
                wide_year_groups=(("val", "2020", "2024", ""),),
                wide_years_verified=True,
                block_values=(),
                blocks_verified=True,
                verified=True,
            ),
        ),
    )
    plain_shape = SimpleNamespace(
        truncated=False,
        gtfs=(),
        tables=(SimpleNamespace(wide_year_groups=(), block_values=()),),
    )
    assert check_plan_eligibility(num_reading, (unk_col,), shape=gtfs_shape) is None
    assert check_plan_eligibility(num_reading, (unk_col,), shape=wide_shape) is None
    assert check_plan_eligibility(num_reading, (unk_col,), shape=plain_shape) == "column_unknown"


def test_step1_question_type_classification_and_d4_stats_telemetry() -> None:
    assert classify_question_type(None) == "unknown"
    assert classify_question_type(Understanding((), "count")) == "unknown"
    assert classify_question_type(_simple_count_reading()) == "count"
    assert classify_question_type(
        Understanding((Part("AVG", "power", "minute"),), "decimal"),
    ) == "scalar"
    assert classify_question_type(
        Understanding((Part("MAX", "area", "park"),), "text"),
    ) == "which"
    assert classify_question_type(
        Understanding((Part("LIST", "name", "park"),), "list"),
    ) == "list"
    assert classify_question_type(
        Understanding((Part("CHANGE", "energy", "city", old="2019", new="2024"),), "percentage"),
    ) == "change"
    assert classify_question_type(
        Understanding(
            (
                Part("COUNT", "zones", "order", filters=(Filter("type", "Group"),)),
                Part("COUNT", "zones", "order", filters=(Filter("type", "Area"),)),
            ),
            "count",
        ),
    ) == "pair"
    assert classify_question_type(
        Understanding(
            (
                Part("COUNT", "zones", "order"),
                Part("COMPARE", "zones", "order", compare=Compare("(1)", ">", "10"), depends_on=(1,)),
            ),
            "yes_no",
        ),
    ) == "yes_no"
    assert classify_question_type(
        Understanding(
            (Part("VALUE", "custom", "item", filters=(Filter("k", "v", polarity=EXCLUDE),)),),
            "unrecognized_type",
        ),
    ) == "scalar"
    assert classify_question_type(
        Understanding((Part("CUSTOM_OP", "custom", "item"),), "unrecognized_type"),
    ) == "unknown"

    empty_stats = D4Stats()
    assert "d4=0/0" in empty_stats.format_summary()
    assert "reasons=[none]" in empty_stats.format_summary()

    stats = D4Stats()
    out1 = D4Outcome(used_d4=True, answer_type="count")
    out2 = D4Outcome(used_d4=False, answer_type="count", fallback_reason="value_closest")
    out3 = D4Outcome(used_d4=True, answer_type="change")
    out4 = D4Outcome(used_d4=False, answer_type="list", fallback_reason="unsupported_op_list")
    out5 = D4Outcome(used_d4=False, answer_type="yes_no", fallback_reason="period_unread")

    for o in (out1, out2, out3, out4, out5):
        stats.record(o)

    assert out1.to_counters() == {
        "d4_evaluated": 1,
        "d4_executed": 1,
        "d4_fallback": 0,
        "d4_answer_type": "count",
        "d4_fallback_reason": "",
    }
    assert out2.to_counters() == {
        "d4_evaluated": 1,
        "d4_executed": 0,
        "d4_fallback": 1,
        "d4_answer_type": "count",
        "d4_fallback_reason": "value_closest",
    }

    assert stats.evaluated == 5
    assert stats.d4_executed == 2
    assert stats.agent_fallback == 3
    assert stats.by_answer_type == {
        "count": {"d4": 1, "fallback": 1},
        "change": {"d4": 1, "fallback": 0},
        "list": {"d4": 0, "fallback": 1},
        "yes_no": {"d4": 0, "fallback": 1},
    }
    assert stats.by_fallback_reason == {
        "value_closest": 1,
        "unsupported_op_list": 1,
        "period_unread": 1,
    }

    as_dict = stats.to_dict()
    assert as_dict == {
        "d4_evaluated": 5,
        "d4_executed": 2,
        "d4_fallback": 3,
        "d4_by_answer_type": {
            "change": {"d4": 1, "fallback": 0},
            "count": {"d4": 1, "fallback": 1},
            "list": {"d4": 0, "fallback": 1},
            "yes_no": {"d4": 0, "fallback": 1},
        },
        "d4_by_fallback_reason": {
            "period_unread": 1,
            "unsupported_op_list": 1,
            "value_closest": 1,
        },
    }
    summary = stats.format_summary()
    assert "d4=2/5" in summary
    assert "fallback=3" in summary
    assert "value_closest=1" in summary


# ---------------------------------------------------------------------------
# Step 2: Identifier quoting, filters, D3 shape facts, and single-query SQL
# ---------------------------------------------------------------------------


def _make_session_db(
    tmp_path,
    files: dict[str, bytes],
):
    import hashlib
    from genai_skopje.config import load_reader_settings
    from genai_skopje.dataset import Source
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import SqlStore
    from genai_skopje.tools.config import load_tool_settings

    data_dir = tmp_path / "data"
    sources_dir = data_dir / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    mats = []
    with SqlStore(
        data_dir, load_reader_settings(None), load_tool_settings(None), tmp_path / "cache",
        date_iso_columns=True,
    ) as store:
        for idx, (fname, raw) in enumerate(files.items(), start=1):
            fpath = sources_dir / fname
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_bytes(raw)
            src = Source(
                f"SRC_{idx}", f"sources/{fname}", "train", fname, "pub", "CC0",
                len(raw), hashlib.sha256(raw).hexdigest(),
            )
            mats.append((f"S{idx}", store.materialize(source=src)))
    return SqlSession(mats)


# The cat filter "A" bound to the data (review of ctdd/d4-3: an unbound text value goes back to the agent).
_BOUND_CAT_A = Binding(1, 2, (Reading("t1", "cat"),), (Candidate("t1", "cat", "A"),), BOUND)


def _table_facts(**overrides):
    from types import SimpleNamespace

    t_over = str(overrides.get("table", "items")).lower()
    default_uk = ("trip_id",) if t_over == "trips" else (("route_id",) if t_over == "routes" else ("id",))
    defaults = {
        "table": "items",
        "source_alias": "S1",
        "locator_kind": "row",
        "row_count": 10,
        "row_is": "1 row per id",
        "verified": True,
        "unique_key_cols": default_uk,
        "unique_keys_verified": True,
        "many_to_one_keys": (),
        "block_values": (),
        "blocks_verified": True,
        "layout": "regular",
        "wide_year_groups": (),
        "wide_years_verified": True,
        "wide_view_name": "",
        "helper_views": (),
        "date_formats": (),
        "split_date_cols": (),
        "null_markers": (),
        "nullable_active_end_cols": (),
        "total_rows": (),
        "total_columns": (),
        "units": (),
        "code_domains": (),
        "crs": "",
        "crs_verified": True,
        "bare_projected_geom_cols": (),
    }
    defaults.update(overrides)
    # The kind of key D3 records (re-review 2 of ctdd/d4-3): these invented facts mean one column, or one key of
    # several columns together.
    if "key_kind" not in overrides:
        n_keys = len(defaults["unique_key_cols"])
        defaults["key_kind"] = "single" if n_keys == 1 else ("composite" if n_keys > 1 else "")
    for ns_key in ("many_to_one_keys", "total_rows", "total_columns"):
        items = []
        for obj in defaults[ns_key]:
            if isinstance(obj, SimpleNamespace) and not hasattr(obj, "verified"):
                obj = SimpleNamespace(**vars(obj), verified=True)
            items.append(obj)
        defaults[ns_key] = tuple(items)
    for dict_key, extra in (
        ("date_formats", {"verified": True, "all_match": True}),
        ("null_markers", {"verified": True, "documented_in_source": True}),
        ("units", {"verified": True}),
        ("code_domains", {"verified": True, "truncated_domain": False}),
    ):
        d_items = []
        for entry in defaults[dict_key]:
            if isinstance(entry, dict):
                merged = dict(extra)
                merged.update(entry)
                d_items.append(merged)
            else:
                d_items.append(entry)
        defaults[dict_key] = tuple(d_items)
    return SimpleNamespace(**defaults)


def _shape(tables=(), gtfs=(), truncated: bool = False):
    from types import SimpleNamespace

    return SimpleNamespace(truncated=truncated, gtfs=tuple(gtfs), tables=tuple(tables))


def test_step2_identifier_and_literal_quoting() -> None:
    assert quote_ident("simple_col") == '"simple_col"'
    assert quote_ident('weird"col name') == '"weird""col name"'
    assert quote_literal("O'Hara") == "'O''Hara'"
    with pytest.raises(ValueError):
        quote_ident("")


def test_step2_count_star_vs_count_distinct_and_comparators(tmp_path) -> None:
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding

    csv_raw = (
        b"feature_id,tree_preservation_order,zone_type,trees_count\n"
        b"F1,TPO_1,Group,12\n"
        b"F2,TPO_1,Group,8\n"
        b"F3,TPO_2,Group,25\n"
        b"F4,TPO_3,Area,4\n"
    )
    tf = _table_facts(
        table="zones",
        row_count=4,
        row_is="1 row per feature_id",
        unique_key_cols=("feature_id",),
        many_to_one_keys=(SimpleNamespace(column="tree_preservation_order", distinct_count=3),),
    )
    with _make_session_db(tmp_path, {"zones.csv": csv_raw}) as session:
        # 1. COUNT(DISTINCT) via D3 many_to_one_keys when entity names parent order.
        r_dist = Understanding(
            (
                Part(
                    "COUNT",
                    "tree preservation orders",
                    "tree preservation order",
                    filters=(
                        Filter("zone_type", "Group"),
                        Filter("trees_count", "5", comparator=">="),
                    ),
                ),
            ),
            "count",
        )
        b_dist = bind_understanding(r_dist, session, session.tables, LEXICON)
        plan_d, reason_d = compile_plan(
            r_dist, b_dist, session=session, shape=_shape((tf,)), lexicon=LEXICON,
        )
        assert reason_d == ""
        assert plan_d is not None
        assert 'COUNT(DISTINCT "tree_preservation_order")' in plan_d.sql
        res_d = session.execute(plan_d.sql)
        assert res_d.ok and res_d.rows == ((2,),)

        # 2. COUNT(*) when entity matches row grain (feature_id / zone) + EXCLUDE polarity.
        r_rows = Understanding(
            (
                Part(
                    "COUNT",
                    "zones",
                    "feature_id",
                    filters=(Filter("zone_type", "Area", polarity=EXCLUDE),),
                ),
            ),
            "count",
        )
        b_rows = bind_understanding(r_rows, session, session.tables, LEXICON)
        plan_r, reason_r = compile_plan(
            r_rows, b_rows, session=session, shape=_shape((tf,)), lexicon=LEXICON,
        )
        assert reason_r == ""
        assert plan_r is not None
        assert "COUNT(*)" in plan_r.sql
        res_r = session.execute(plan_r.sql)
        assert res_r.ok and res_r.rows == ((3,),)


def test_step2_date_formats_iso_int_dmy_unpadded_and_ambiguous_fallback(tmp_path) -> None:
    import sqlite3

    # Build a synthetic SQLite source without auto _iso columns to test raw date translation directly.
    csv_int = b"id,event_date,category\n1,20261208,A\n2,20261209,A\n3,20261130,B\n"
    tf_int = _table_facts(
        table="events",
        row_count=3,
        date_formats=({
            "column": "event_date",
            "sql_type": "INTEGER",
            "pattern": "INT_YYYYMMDD",
            "sample": "20261208",
            "lexical_order_safe": True,
            "iso_column": "",
            "sec_column": "",
        },),
    )
    with _make_session_db(tmp_path / "int", {"events.csv": csv_int}) as session:
        r_int = Understanding(
            (
                Part(
                    "COUNT",
                    "events",
                    "id",
                    filters=(Filter("event_date", period=Period("2026-12-01", "2026-12-31"), comparator="between"),),
                ),
            ),
            "count",
        )
        b_int = (Binding(1, 1, (Reading("events", "event_date"),)),)
        plan_i, reason_i = compile_plan(
            r_int, b_int, session=session, shape=_shape((tf_int,)), lexicon=LEXICON,
        )
        assert reason_i == "" and plan_i is not None
        assert "BETWEEN 20261201 AND 20261231" in plan_i.sql
        assert session.execute(plan_i.sql).rows == ((2,),)

    # Raw DMY_SLASH_NO_PAD + TEXT '?' marker (Example 4 archetype without _iso column).
    from contextlib import closing

    db_p = tmp_path / "power.sqlite"
    with closing(sqlite3.connect(db_p)) as conn, conn:
        conn.execute('CREATE TABLE "power" ("_row" INTEGER, "date" TEXT, "active_kw" TEXT)')
        conn.executemany(
            'INSERT INTO "power" VALUES (?, ?, ?)',
            [
                (1, "28/4/2007", "1.5"),
                (2, "28/4/2007", "?"),
                (3, "28/4/2007", "2.5"),
                (4, "5/4/2007", "3.0"),
                (5, "1/5/2007", "4.0"),
            ],
        )
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    meta = TableMeta(
        name="power",
        original_name="power.csv",
        row_count=5,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("date", "TEXT", "Date"),
            ColumnMeta("active_kw", "TEXT", "Active_kW"),
        ),
        locator_kind="row",
    )
    src_sql = SourceSql("SRC_P", "sources/power.csv", "csv", db_p, (meta,))
    tf_p = _table_facts(
        table="power",
        row_count=5,
        row_is="1 row per minute",
        unique_key_cols=(),
        key_kind="single",
        # D3 verified the unit the header names (review of ctdd/d4-3: a unit in a name needs a verified fact).
        units=({"column": "active_kw", "unit": "kW", "scale": "", "row_unit_map": {}, "verified": True},),
        date_formats=({
            "column": "date",
            "sql_type": "TEXT",
            "pattern": "DMY_SLASH_NO_PAD",
            "sample": "28/4/2007",
            "lexical_order_safe": False,
            "iso_column": "",
            "sec_column": "",
        },),
        null_markers=({
            "column": "active_kw",
            "sql_type": "TEXT",
            "markers": ["?"],
            "affected_rows": 1,
            "numeric_castable": True,
            "from_markers_table": False,
        },),
    )
    with SqlSession([("S1", src_sql)]) as session_p:
        # Single day on DMY_SLASH_NO_PAD + AVG with '?' exclusion and CAST AS REAL.
        r_day = Understanding(
            (Part("AVG", "Active_kW", "minute", filters=(Filter("Date", "2007-04-28"),)),),
            "decimal",
            decimals=3,
        )
        b_day = (Binding(1, 1, (Reading("power", "date"),)),)
        plan_day, reason_day = compile_plan(
            r_day, b_day, session=session_p, shape=_shape((tf_p,)), lexicon=LEXICON,
        )
        assert reason_day == "" and plan_day is not None
        assert "'28/4/2007'" in plan_day.sql
        assert 'CAST("active_kw" AS REAL)' in plan_day.sql
        res_day = session_p.execute(plan_day.sql)
        assert res_day.ok and res_day.rows[0][0] == pytest.approx(2.0)

        # Full month on DMY_SLASH_NO_PAD -> LIKE '%/4/2007'.
        r_mon = Understanding(
            (
                Part(
                    "COUNT",
                    "minutes",
                    "minute",
                    filters=(Filter("Date", period=Period("2007-04-01", "2007-04-30"), comparator="between"),),
                ),
            ),
            "count",
        )
        plan_mon, reason_mon = compile_plan(
            r_mon, b_day, session=session_p, shape=_shape((tf_p,)), lexicon=LEXICON,
        )
        assert reason_mon == "" and plan_mon is not None
        assert "LIKE '%/4/2007'" in plan_mon.sql
        assert session_p.execute(plan_mon.sql).rows == ((4,),)

        # Arbitrary multi-day range on DMY_SLASH_NO_PAD without _iso -> immediate fallback!
        r_span = Understanding(
            (
                Part(
                    "COUNT",
                    "minutes",
                    "minute",
                    filters=(Filter("Date", period=Period("2007-04-05", "2007-04-28"), comparator="between"),),
                ),
            ),
            "count",
        )
        plan_sp, reason_sp = compile_plan(
            r_span, b_day, session=session_p, shape=_shape((tf_p,)), lexicon=LEXICON,
        )
        assert plan_sp is None and reason_sp == "unsupported_date_range_no_iso"

        # AMBIGUOUS_SLASH without _iso -> immediate fallback!
        tf_amb = _table_facts(
            table="power",
            row_count=5,
            date_formats=({
                "column": "date",
                "sql_type": "TEXT",
                "pattern": "AMBIGUOUS_SLASH",
                "sample": "04/05/2007",
                "lexical_order_safe": False,
                "iso_column": "",
                "sec_column": "",
            },),
        )
        plan_amb, reason_amb = compile_plan(
            r_day, b_day, session=session_p, shape=_shape((tf_amb,)), lexicon=LEXICON,
        )
        assert plan_amb is None and reason_amb == "ambiguous_date_order"


def test_step2_gtfs_active_services_uncorrelated_subquery(tmp_path) -> None:
    import zipfile
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding

    gtfs_zip = tmp_path / "feed.zip"
    with zipfile.ZipFile(gtfs_zip, "w") as zf:
        zf.writestr(
            "routes.txt",
            "route_id,route_short_name,route_type\nR1,13A,3\nR2,49,0\n",
        )
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WK,1,1,1,1,1,0,0,20261201,20261231\n"
            "HOL,0,0,0,0,0,0,1,20261201,20261231\n",
        )
        zf.writestr(
            "calendar_dates.txt",
            "service_id,date,exception_type\n"
            "WK,20261208,2\n"
            "HOL,20261208,1\n",
        )
        zf.writestr(
            "trips.txt",
            "route_id,service_id,trip_id,direction_id\n"
            "R1,WK,T1,0\n"
            "R1,WK,T2,1\n"
            "R1,HOL,T3,0\n"
            "R2,HOL,T4,0\n",
        )
        zf.writestr(
            "stops.txt",
            "stop_id,stop_name\nS1,Central\nS2,North\n",
        )
        zf.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T1,08:00:00,08:00:00,S1,1\n"
            "T2,09:00:00,09:00:00,S1,1\n"
            "T3,10:00:00,10:00:00,S1,1\n"
            "T4,11:00:00,11:00:00,S2,1\n",
        )

    gtfs_fact = SimpleNamespace(
        verified=True,
        calendar_table="calendar",
        calendar_dates_table="calendar_dates",
        range_service_rows=2,
        single_day_service_rows=0,
        added_exception_rows=1,
        removed_exception_rows=1,
        active_services_view="gtfs_active_services",
        active_services_date_col="iso_date",
        trips_view="gtfs_trips",
        trips_has_route_short_name=True,
        direction_values=("0", "1"),
    )
    with _make_session_db(tmp_path, {"feed.zip": gtfs_zip.read_bytes()}) as session:
        r_gtfs = Understanding(
            (
                Part(
                    "COUNT",
                    "scheduled trips",
                    "trip",
                    filters=(
                        Filter("route_short_name", "13A"),
                        Filter("date", period=Period("2026-12-08", "2026-12-08")),
                    ),
                ),
            ),
            "count",
        )
        b_gtfs = bind_understanding(r_gtfs, session, session.tables, LEXICON)
        gtfs_tfs = (
            _table_facts(table="trips"),
            _table_facts(table="routes"),
            _table_facts(table="calendar"),
            _table_facts(table="calendar_dates"),
        )
        plan, reason = compile_plan(
            r_gtfs, b_gtfs, session=session, shape=_shape(tables=gtfs_tfs, gtfs=(gtfs_fact,)), lexicon=LEXICON,
        )
        assert reason == "" and plan is not None
        assert "gtfs_active_services" in plan.sql
        assert "IN (" in plan.sql
        assert "direction_id" not in plan.sql
        # Holiday exception removed WK (2 trips) and added HOL (1 trip on 13A) -> exact answer 1, not 2!
        res = session.execute(plan.sql)
        assert res.ok and res.rows == ((1,),)


def test_step2_block_totals_units_which_wide_view_and_list(tmp_path) -> None:
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding

    csv_blk = (
        "row_label,sector,area_m2\n"
        "North,Parks,20000\n"
        "North,Forests,30000\n"
        "North,Yhteensä,50000\n"
        "South,Parks,10000\n"
        "South,Forests,15000\n"
        "South,Yhteensä,25000\n"
    ).encode("utf-8")
    # Build table with _block column in SQLite to mirror stacked Excel blocks.
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    _ = csv_blk
    db_b = tmp_path / "blocks.sqlite"
    with closing(sqlite3.connect(db_b)) as conn, conn:
        conn.execute('CREATE TABLE "land" ("_row" INTEGER, "_block" TEXT, "sector" TEXT, "area_m2" REAL)')
        conn.executemany(
            'INSERT INTO "land" VALUES (?, ?, ?, ?)',
            [
                (1, "North", "Parks", 20000.0),
                (2, "North", "Forests", 30000.0),
                (3, "North", "Yhteensä", 50000.0),
                (4, "South", "Parks", 10000.0),
                (5, "South", "Forests", 15000.0),
                (6, "South", "Yhteensä", 25000.0),
                (7, "North", "Wetlands", 5000.0),
            ],
        )
    meta_b = TableMeta(
        name="land",
        original_name="land.xlsx",
        row_count=7,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("sector", "TEXT", "Sector"),
            ColumnMeta("area_m2", "REAL", "Area (m²)", unit="m²"),
        ),
        locator_kind="sheet_row",
        sheet_name="Sheet1",
    )
    tf_b = _table_facts(
        table="land",
        locator_kind="sheet_row",
        row_count=6,
        row_is="1 row per (_block, sector)",
        unique_key_cols=("sector",),
        block_values=("North", "South"),
        total_rows=(
            SimpleNamespace(column="sector", values=("Yhteensä",), group_by="_block", verified_sum=True),
        ),
        units=({
            "column": "area_m2",
            "unit": "m²",
            "scale": "",
            "min_value": 10000.0,
            "max_value": 50000.0,
            "row_unit_map": {},
        },),
    )
    src_b = SourceSql("SRC_B", "sources/land.xlsx", "xlsx", db_b, (meta_b,))
    with SqlSession([("S1", src_b)]) as session:
        # The session itself pivots the multi-block table into the `land_wide` view (one row per `_block`).
        assert ("land_wide", ("_block", "parks", "forests", "yhteensa", "wetlands")) in {
            v[:2] for v in session.helper_views
        }

        # 1. Missing _block on multi-block table -> immediate ambiguous_block fallback!
        r_no_blk = Understanding((Part("SUM", "total area", "sector"),), "decimal")
        p_nb, rsn_nb = compile_plan(r_no_blk, (), session=session, shape=_shape((tf_b,)), lexicon=LEXICON)
        assert p_nb is None and rsn_nb == "ambiguous_block"

        # 2. VALUE asking for total area in North -> selects verified total row 'Yhteensä' + "_row"!
        r_tot = Understanding(
            (Part("VALUE", "total area", "region", filters=(Filter("region", "North"),)),),
            "decimal",
        )
        b_tot = bind_understanding(r_tot, session, session.tables, LEXICON)
        p_tot, rsn_tot = compile_plan(r_tot, b_tot, session=session, shape=_shape((tf_b,)), lexicon=LEXICON)
        assert rsn_tot == "" and p_tot is not None
        assert '"_row"' in p_tot.sql
        assert "'Yhteensä'" in p_tot.sql
        res_tot = session.execute(p_tot.sql)
        assert res_tot.ok and res_tot.rows == ((3, 50000.0),)

        # 3. SUM across sectors in North in hectares (m² -> ha = / 10000.0) -> excludes 'Yhteensä'!
        r_sum = Understanding(
            (Part("SUM", "area in hectares", "sector", filters=(Filter("region", "North"),)),),
            "decimal",
        )
        b_sum = bind_understanding(r_sum, session, session.tables, LEXICON)
        p_sum, rsn_sum = compile_plan(r_sum, b_sum, session=session, shape=_shape((tf_b,)), lexicon=LEXICON)
        assert rsn_sum == "" and p_sum is not None
        assert p_sum.unit == "ha"
        assert p_sum.unit_scale == pytest.approx(1e-4)
        res_sum = session.execute(p_sum.sql)
        assert res_sum.ok and res_sum.rows[0][0] * p_sum.unit_scale == pytest.approx(5.5)

        # 4. WHICH (MAX entity winner) in North -> excludes 'Yhteensä' so 'Forests' (30000) wins, LIMIT 2!
        r_which = Understanding(
            (Part("MAX", "area", "sector", filters=(Filter("region", "North"),)),),
            "text",
        )
        p_wh, rsn_wh = compile_plan(r_which, b_sum, session=session, shape=_shape((tf_b,)), lexicon=LEXICON)
        assert rsn_wh == "" and p_wh is not None
        assert p_wh.question_type == "which"
        assert "LIMIT 2" in p_wh.sql
        res_wh = session.execute(p_wh.sql)
        assert res_wh.ok
        # Forests is winner (not Yhteensä!), and Parks is runner-up.
        assert res_wh.rows[0][-2:] == ("Forests", 30000.0)

        # 5. Opt-in LIST in North -> excludes 'Yhteensä', sorted distinct items.
        r_list = Understanding(
            (Part("LIST", "sector", "sector", filters=(Filter("region", "North"),)),),
            "list",
        )
        p_lst, rsn_lst = compile_plan(
            r_list, b_sum, session=session, shape=_shape((tf_b,)), lexicon=LEXICON,
            cfg=PlanSqlConfig(allow_list_op=True, max_list_rows=10),
        )
        assert rsn_lst == "" and p_lst is not None
        res_lst = session.execute(p_lst.sql)
        assert res_lst.ok and res_lst.rows == (("Forests",), ("Parks",), ("Wetlands",))

        # 6. Wide view fails closed without dedicated TableShapeFacts, and quotes identifier when provided.
        r_wv = Understanding(
            (Part("VALUE", "parks", "_block", table="land_wide", filters=(Filter("_block", "South"),)),),
            "decimal",
        )
        b_wv = (
            Binding(1, 1, (Reading("land_wide", "_block"),), (Candidate("land_wide", "_block", "South"),), BOUND),
        )
        assert compile_plan(r_wv, b_wv, session=session, shape=_shape((tf_b,)), lexicon=LEXICON) == (
            None, "missing_table_shape_facts",
        )
        tf_wv = _table_facts(table="land_wide", block_values=("North", "South"), unique_key_cols=("_block",))
        p_wv, rsn_wv = compile_plan(r_wv, b_wv, session=session, shape=_shape((tf_b, tf_wv)), lexicon=LEXICON)
        assert rsn_wv == "" and p_wv is not None
        assert 'FROM "land_wide"' in p_wv.sql
        assert session.execute(p_wv.sql).rows == ((10000.0,),)

        # 7. Multi-block table without explicit _block filter fails closed immediately ("ambiguous_block")!
        r_inf = Understanding(
            (Part("VALUE", "area", "sector", filters=(Filter("sector", "Wetlands"),)),),
            "decimal",
        )
        b_inf = bind_understanding(r_inf, session, session.tables, LEXICON)
        assert compile_plan(r_inf, b_inf, session=session, shape=_shape((tf_b,)), lexicon=LEXICON) == (
            None, "ambiguous_block",
        )


def test_step2_date_scales_sentinels_totals_and_fallback_branches(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # Session guard when session is None or ineligible.
    assert compile_plan(None) == (None, "no_understanding")
    assert compile_plan(_simple_count_reading(), (_bound_district_binding(),), session=None) == (None, "no_session")

    db_m = tmp_path / "metrics.sqlite"
    with closing(sqlite3.connect(db_m)) as conn, conn:
        conn.execute(
            'CREATE TABLE "metrics" ('
            '"_row" INTEGER, "district" TEXT, "confirmed" TEXT, '
            '"ts" TEXT, "dmy_pad" TEXT, "dmy_unpad" TEXT, "dep_time" TEXT, "dep_sec" INTEGER, '
            '"val_txt" TEXT, "val_sent" REAL, "share_01" REAL, "share_100" REAL, '
            '"cat_a" REAL, "cat_b" REAL, "row_total" REAL, "area_m2" REAL, "year" INTEGER'
            ')'
        )
        conn.executemany(
            'INSERT INTO "metrics" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            [
                (
                    1, "Centar", "Yes", "2026-05-10T08:30:00Z", "10/05/2026", "10/5/2026",
                    "25:00:00", 90000, "10.5", 20.0, 0.25, 45.0, 3.0, 7.0, 10.0, 30000.0, 2024,
                ),
                (
                    2, "Centar", "No", "2026-05-12T09:00:00Z", "12/05/2026", "12/5/2026",
                    "08:00:00", 28800, "?", -9999.0, 0.50, 55.0, 4.0, 6.0, 10.0, 10000.0, 2025,
                ),
                (
                    3, "Karpos", "Yes", "2026-06-01T12:00:00Z", "01/06/2026", "1/6/2026",
                    "26:00:00", 93600, "n.a.", 40.0, 0.75, 65.0, 5.0, 5.0, 10.0, 50000.0, 2025,
                ),
            ],
        )
        conn.execute('CREATE TABLE "notes" ("_row" INTEGER, "note" TEXT)')
        conn.execute('INSERT INTO "notes" VALUES (1, \'aux\')')

    meta_m = TableMeta(
        name="metrics",
        original_name="metrics.csv",
        row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("district", "TEXT", "District"),
            ColumnMeta("confirmed", "TEXT", "Confirmed"),
            ColumnMeta("ts", "TEXT", "Timestamp"),
            ColumnMeta("dmy_pad", "TEXT", "Date Pad"),
            ColumnMeta("dmy_unpad", "TEXT", "Date Unpad"),
            ColumnMeta("dep_time", "TEXT", "Departure Time"),
            ColumnMeta("dep_sec", "INTEGER", "Departure Sec"),
            ColumnMeta("val_txt", "TEXT", "Value Text"),
            ColumnMeta("val_sent", "REAL", "Value Sentinel"),
            ColumnMeta("share_01", "REAL", "Share Fraction", unit="%"),
            ColumnMeta("share_100", "REAL", "Share Pct", unit="%"),
            ColumnMeta("cat_a", "REAL", "Cat A"),
            ColumnMeta("cat_b", "REAL", "Cat B"),
            ColumnMeta("row_total", "REAL", "Total"),
            ColumnMeta("area_m2", "REAL", "Area", unit="m²"),
            ColumnMeta("year", "INTEGER", "Year"),
        ),
        locator_kind="row",
    )
    meta_notes = TableMeta(
        name="notes",
        original_name="notes",
        row_count=1,
        columns=(ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("note", "TEXT", "note")),
        locator_kind="row",
    )
    src_m = SourceSql("SRC_M", "sources/metrics.csv", "csv", db_m, (meta_m, meta_notes))
    tf_m = _table_facts(
        table="metrics",
        row_count=3,
        row_is="1 row per record",
        unique_key_cols=(),
        key_kind="single",
        date_formats=(
            {
                "column": "ts", "sql_type": "TEXT", "pattern": "ISO_TIMESTAMP",
                "sample": "2026-05-10T08:30:00Z", "lexical_order_safe": True,
                "iso_column": "", "sec_column": "",
            },
            {
                "column": "dmy_pad", "sql_type": "TEXT", "pattern": "DMY_SLASH_PAD",
                "sample": "10/05/2026", "lexical_order_safe": False,
                "iso_column": "", "sec_column": "",
            },
            {
                "column": "dmy_unpad", "sql_type": "TEXT", "pattern": "DMY_SLASH_NO_PAD",
                "sample": "10/5/2026", "lexical_order_safe": False,
                "iso_column": "", "sec_column": "",
            },
            {
                "column": "dep_time", "sql_type": "TEXT", "pattern": "GTFS_OVER_24H_TIME",
                "sample": "25:00:00", "lexical_order_safe": True,
                "iso_column": "", "sec_column": "dep_sec",
            },
        ),
        null_markers=(
            {
                "column": "val_txt", "sql_type": "TEXT", "markers": ["?", "n.a."],
                "affected_rows": 2, "numeric_castable": True, "from_markers_table": False,
            },
            {
                "column": "val_sent", "sql_type": "REAL", "markers": ["-9999"],
                "affected_rows": 1, "numeric_castable": True, "from_markers_table": False,
            },
        ),
        total_columns=(
            SimpleNamespace(column="row_total", components=("cat_a", "cat_b"), verified_sum=True),
        ),
        units=(
            {"column": "share_01", "unit": "%", "scale": "0_1", "row_unit_map": {}},
            {"column": "share_100", "unit": "%", "scale": "0_100", "row_unit_map": {}},
            {"column": "area_m2", "unit": "m²", "scale": "", "row_unit_map": {}},
        ),
    )

    with SqlSession([("S1", src_m)]) as session:
        # 1. Companion flag + ISO_TIMESTAMP single day & range, DMY_SLASH_PAD single day & range,
        #    DMY_SLASH_NO_PAD full year, and GTFS_OVER_24H_TIME via dep_sec!
        r_ts = Understanding(
            (
                Part(
                    "COUNT",
                    "records",
                    "record",
                    source="S1",
                    table="metrics.csv",
                    filters=(
                        Filter("confirmed date", "2026-05-10"),
                        Filter("dmy_pad", period=Period("2026-05-01", "2026-05-31"), comparator="between"),
                        Filter("dmy_unpad", "2026"),
                        Filter("dep_time", "24:30:00", comparator=">="),
                    ),
                ),
            ),
            "count",
        )
        b_ts = (
            Binding(1, 1, (Reading("metrics", "ts", flag="confirmed", flag_true="Yes"),)),
            Binding(1, 2, (Reading("metrics", "dmy_pad"),)),
            Binding(1, 3, (Reading("metrics", "dmy_unpad"),)),
            Binding(1, 4, (Reading("metrics", "dep_time"),)),
        )
        p_ts, rsn_ts = compile_plan(r_ts, b_ts, session=session, shape=_shape((tf_m,)))
        assert rsn_ts == "" and p_ts is not None
        assert '"confirmed" = \'Yes\'' in p_ts.sql
        assert 'substr("ts", 1, 10)' in p_ts.sql
        assert 'LIKE \'%/2026\'' in p_ts.sql
        assert '"dep_sec" >= 88200' in p_ts.sql
        assert session.execute(p_ts.sql).rows == ((1,),)

        # 2. Multi-marker TEXT ('?', 'n.a.') filter + numeric sentinel (-9999) scalar MIN + unit filter ("2 ha").
        r_min = Understanding(
            (
                Part(
                    "MIN",
                    "val_sent",
                    "record",
                    filters=(
                        Filter("val_txt", "5.0", comparator=">"),
                        Filter("area_m2", period=Period("1 ha", "4 ha"), comparator="between"),
                        Filter("year", "2024"),
                    ),
                ),
            ),
            "decimal",
        )
        b_min = (
            Binding(1, 1, (Reading("metrics", "val_txt"),)),
            Binding(1, 2, (Reading("metrics", "area_m2"),)),
            Binding(1, 3, (Reading("metrics", "year"),)),
        )
        p_min, rsn_min = compile_plan(r_min, b_min, session=session, shape=_shape((tf_m,)))
        assert rsn_min == "" and p_min is not None
        assert "NOT IN ('?', 'n.a.')" in p_min.sql
        assert "!= -9999" in p_min.sql
        assert "BETWEEN 10000 AND 40000" in p_min.sql
        assert session.execute(p_min.sql).rows == ((20.0,),)

        # 3. Percentage scales 0_1 (x100) vs 0_100 (x1) and verified total_columns selection.
        p_s01, _ = compile_plan(
            Understanding((Part("AVG", "share_01", "record"),), "percentage"),
            (), session=session, shape=_shape((tf_m,)),
        )
        assert p_s01 is not None and p_s01.unit_scale == pytest.approx(100.0)
        p_s100, _ = compile_plan(
            Understanding((Part("AVG", "share_100", "record"),), "percentage"),
            (), session=session, shape=_shape((tf_m,)),
        )
        assert p_s100 is not None and p_s100.unit_scale == pytest.approx(1.0) and p_s100.value_scale == "0_100"
        p_tc, _ = compile_plan(
            Understanding((Part("SUM", "total", "record"),), "decimal"),
            (), session=session, shape=_shape((tf_m,)),
        )
        assert p_tc is not None and '"row_total"' in p_tc.sql

        # 4. Grouped WHICH (district is not unique_key_cols -> GROUP BY "district" ORDER BY val ASC LIMIT 2).
        p_grp_wh, rsn_gw = compile_plan(
            Understanding((Part("MIN", "val_sent", "district"),), "text"),
            (), session=session, shape=_shape((tf_m,)),
        )
        assert rsn_gw == "" and p_grp_wh is not None
        assert 'GROUP BY "district"' in p_grp_wh.sql
        assert session.execute(p_grp_wh.sql).rows[0] == ("Centar", 20.0)

        # 5. Clean fallback reasons on incompatible unit, non-castable text, mixed row units, split/end dates,
        #    unknown source/table, ambiguous count grain.
        _, r_um = compile_plan(
            Understanding((Part("SUM", "area_m2 in kg", "record"),), "decimal"),
            (), session=session, shape=_shape((tf_m,)),
        )
        assert r_um == "unit_mismatch"

        _, r_src = compile_plan(
            Understanding((Part("COUNT", "records", "record", source="NO_SUCH"),), "count"),
            (), session=session, shape=_shape((tf_m,)),
        )
        # A source named in words that link to none links to the one table of the question (the .19 smoke run,
        # 29.11.2026); with more than one candidate it stays unknown_source (test_sql_plan_d4_diag.py).
        assert r_src == ""

        _, r_tbl = compile_plan(
            Understanding((Part("COUNT", "records", "record", table="no_such_tbl"),), "count"),
            (), session=session, shape=_shape((tf_m,)),
        )
        assert r_tbl == "unknown_table"

        tf_guards = _table_facts(
            table="metrics",
            row_count=3,
            row_is="1 row per record",
            many_to_one_keys=(
                SimpleNamespace(column="district", distinct_count=2),
                SimpleNamespace(column="confirmed", distinct_count=2),
            ),
            split_date_cols=(("year", "cat_a", "cat_b"),),
            nullable_active_end_cols=({"column": "dmy_pad", "null_count": 2, "row_count": 3},),
            null_markers=({
                "column": "val_txt", "sql_type": "TEXT", "markers": ["*"],
                "affected_rows": 1, "numeric_castable": False, "from_markers_table": False,
            },),
            units=({"column": "val_sent", "unit": "varies_by_row", "scale": "", "row_unit_map": {"A": "m"}},),
        )
        assert compile_plan(
            Understanding((Part("SUM", "val_txt", "record"),), "decimal"),
            (), session=session, shape=_shape((tf_guards,)),
        ) == (None, "non_castable_text_measure")
        assert compile_plan(
            Understanding((Part("SUM", "val_sent", "record"),), "decimal"),
            (), session=session, shape=_shape((tf_guards,)),
        ) == (None, "mixed_row_units")
        assert compile_plan(
            Understanding((Part("COUNT", "x", "district confirmed"),), "count"),
            (), session=session, shape=_shape((tf_guards,)),
        ) == (None, "ambiguous_count_grain")
        assert compile_plan(
            Understanding((Part("COUNT", "x", "unmatched_entity"),), "count"),
            (), session=session, shape=_shape((tf_guards,)),
        ) == (None, "unknown_count_grain")
        assert compile_plan(
            Understanding((Part("COUNT", "records", "record", filters=(Filter("year", "2024"),)),), "count"),
            (Binding(1, 1, (Reading("metrics", "year"),)),), session=session, shape=_shape((tf_guards,)),
        ) == (None, "unsupported_date_format")
        assert compile_plan(
            Understanding((Part("COUNT", "records", "record", filters=(Filter("dmy_pad", "2026-05-10"),)),), "count"),
            (Binding(1, 1, (Reading("metrics", "dmy_pad"),)),), session=session, shape=_shape((tf_guards,)),
        ) == (None, "nullable_active_end_date")


# ---------------------------------------------------------------------------
# Step 3: yes_no relational CTE, pair CTE, change CTE (v_start=0 safe), share
# ---------------------------------------------------------------------------


def test_step3_yes_no_relational_cte_example5_and_threshold(tmp_path) -> None:
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding

    csv_zones = (
        b"feature_id,tree_preservation_order,tree_preservation_zone_type,area_size\n"
        b"F1,TPO_1,Group,100\n"
        b"F2,TPO_1,Group,150\n"
        b"F3,TPO_2,Group,200\n"
        b"F4,TPO_3,Group,120\n"
        b"F5,TPO_4,Area,500\n"
        b"F6,TPO_5,Area,600\n"
    )
    tf = _table_facts(
        table="zones",
        row_count=6,
        row_is="1 row per zone (unique feature_id)",
        unique_key_cols=("feature_id",),
        many_to_one_keys=(SimpleNamespace(column="tree_preservation_order", distinct_count=5),),
    )
    with _make_session_db(tmp_path, {"zones.csv": csv_zones}) as session:
        # 1. Example 5 archetype: two COUNT(DISTINCT) branches + COMPARE -> witness counts (3 vs 2) + verdict 1.
        r_yn = Understanding(
            (
                Part(
                    "COUNT",
                    "tree preservation orders",
                    "tree preservation order",
                    filters=(Filter("tree_preservation_zone_type", "Group"),),
                ),
                Part(
                    "COUNT",
                    "tree preservation orders",
                    "tree preservation order",
                    filters=(Filter("tree_preservation_zone_type", "Area"),),
                ),
                Part(
                    "COMPARE",
                    "tree preservation orders",
                    "tree preservation order",
                    compare=Compare("(1)", ">", "(2)"),
                    depends_on=(1, 2),
                ),
            ),
            "yes_no",
        )
        b_yn = bind_understanding(r_yn, session, session.tables, LEXICON)
        plan_yn, rsn_yn = compile_plan(r_yn, b_yn, session=session, shape=_shape((tf,)), lexicon=LEXICON)
        assert rsn_yn == "" and plan_yn is not None
        assert plan_yn.question_type == "yes_no"
        assert "WITH" in plan_yn.sql
        res_yn = session.execute(plan_yn.sql)
        assert res_yn.ok
        # Witness counts: 3 distinct TPOs in Group vs 2 distinct TPOs in Area (naive COUNT(*) would be 4 vs 2).
        assert res_yn.rows == ((3, 2, 1, 1),)

        # 2. Part vs numeric threshold literal (3 >= 5 -> verdict 0).
        r_thresh = Understanding(
            (
                Part(
                    "COUNT",
                    "tree preservation orders",
                    "tree preservation order",
                    filters=(Filter("tree_preservation_zone_type", "Group"),),
                ),
                Part(
                    "COMPARE",
                    "tree preservation orders",
                    "tree preservation order",
                    compare=Compare("(1)", ">=", "5"),
                    depends_on=(1,),
                ),
            ),
            "yes_no",
        )
        b_th = bind_understanding(r_thresh, session, session.tables, LEXICON)
        plan_th, rsn_th = compile_plan(r_thresh, b_th, session=session, shape=_shape((tf,)), lexicon=LEXICON)
        assert rsn_th == "" and plan_th is not None
        assert session.execute(plan_th.sql).rows == ((3, 5, -2, 0),)

        # 3. NULL witness safety: SUM over 0 matching rows yields verdict=None (never false 0/"No"!).
        r_null_yn = Understanding(
            (
                Part("SUM", "area_size", "zone", filters=(Filter("area_size", "99999", comparator=">"),)),
                Part("COMPARE", "area_size", "zone", compare=Compare("(1)", ">", "10"), depends_on=(1,)),
            ),
            "yes_no",
        )
        b_ny = bind_understanding(r_null_yn, session, session.tables, LEXICON)
        plan_ny, rsn_ny = compile_plan(r_null_yn, b_ny, session=session, shape=_shape((tf,)), lexicon=LEXICON)
        assert rsn_ny == "" and plan_ny is not None
        res_ny = session.execute(plan_ny.sql)
        assert res_ny.ok and res_ny.rows[0][-1] is None


def test_step3_pair_independent_parts_cte(tmp_path) -> None:
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding

    csv_zones = (
        b"feature_id,tree_preservation_order,zone_type\n"
        b"F1,TPO_1,Group\nF2,TPO_1,Group\nF3,TPO_2,Area\n"
    )
    tf = _table_facts(
        table="zones",
        row_count=3,
        row_is="1 row per feature_id",
        unique_key_cols=("feature_id",),
        many_to_one_keys=(SimpleNamespace(column="tree_preservation_order", distinct_count=2),),
    )
    with _make_session_db(tmp_path, {"zones.csv": csv_zones}) as session:
        r_pair = Understanding(
            (
                Part("COUNT", "orders", "tree preservation order", filters=(Filter("zone_type", "Group"),)),
                Part("COUNT", "orders", "tree preservation order", filters=(Filter("zone_type", "Area"),)),
            ),
            "count",
        )
        b_pair = bind_understanding(r_pair, session, session.tables, LEXICON)
        plan_p, rsn_p = compile_plan(r_pair, b_pair, session=session, shape=_shape((tf,)), lexicon=LEXICON)
        assert rsn_p == "" and plan_p is not None
        assert plan_p.question_type == "pair"
        assert "WITH" in plan_p.sql
        res_p = session.execute(plan_p.sql)
        assert res_p.ok and res_p.rows == ((1, 1),)


def test_step3_change_wide_years_long_years_dependent_and_zero_start(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1. Example 2 archetype: wide_years + _block + verified total row ('Yhteensä') + non-English column prefix.
    db_w = tmp_path / "energy.sqlite"
    with closing(sqlite3.connect(db_w)) as conn, conn:
        conn.execute(
            'CREATE TABLE "tulokset" ('
            '"_row" INTEGER, "_block" TEXT, "row_label" TEXT, '
            '"energiankulutus_gwh_1990" REAL, "energiankulutus_gwh_2019" REAL, "energiankulutus_gwh_2024" REAL'
            ')'
        )
        conn.executemany(
            'INSERT INTO "tulokset" VALUES (?, ?, ?, ?, ?, ?)',
            [
                (10, "Vantaa", "Heating", 0.0, 3000.0, 2900.0),
                (11, "Vantaa", "Electricity", 1000.0, 2581.5, 2611.8),
                (48, "Vantaa", "Yhteensä", 1000.0, 5581.5, 5511.8),
                (90, "Espoo", "Yhteensä", 1200.0, 6000.0, 6100.0),
            ],
        )
    meta_w = TableMeta(
        name="tulokset",
        original_name="energy.xlsx",
        row_count=4,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("row_label", "TEXT", "Sector"),
            ColumnMeta("energiankulutus_gwh_1990", "REAL", "1990"),
            ColumnMeta("energiankulutus_gwh_2019", "REAL", "2019"),
            ColumnMeta("energiankulutus_gwh_2024", "REAL", "2024"),
        ),
        locator_kind="sheet_row",
        sheet_name="Tulokset",
    )
    tf_w = _table_facts(
        table="tulokset",
        locator_kind="sheet_row",
        row_count=4,
        block_values=("Vantaa", "Espoo"),
        layout="wide_years",
        wide_year_groups=(("energiankulutus_gwh", "1990", "2024", "GWh"),),
        total_rows=(
            SimpleNamespace(column="row_label", values=("Yhteensä",), group_by="_block", verified_sum=True),
        ),
    )
    with SqlSession([("S1", SourceSql("SRC_W", "sources/energy.xlsx", "xlsx", db_w, (meta_w,)))]) as session_w:
        r_chg = Understanding(
            (
                Part(
                    "CHANGE",
                    "total energiankulutus in GWh",
                    "city",
                    old="2019",
                    new="2024",
                    filters=(Filter("city", "Vantaa"),),
                ),
            ),
            "percentage",
            decimals=2,
        )
        b_chg = bind_understanding(r_chg, session_w, session_w.tables, LEXICON)
        plan_w, rsn_w = compile_plan(r_chg, b_chg, session=session_w, shape=_shape((tf_w,)), lexicon=LEXICON)
        assert rsn_w == "" and plan_w is not None
        assert plan_w.question_type == "change"
        assert plan_w.unit == "GWh"
        res_w = session_w.execute(plan_w.sql)
        assert res_w.ok and len(res_w.rows) == 1
        row_w = dict(zip(res_w.columns, res_w.rows[0]))
        assert row_w["_row"] == 48
        assert row_w["v_start"] == pytest.approx(5581.5)
        assert row_w["v_end"] == pytest.approx(5511.8)
        assert row_w["abs_diff"] == pytest.approx(-69.7)
        assert row_w["pct_diff"] == pytest.approx((-69.7 / 5581.5) * 100.0)

        # Skipped year 1995 in 1990..2024 -> immediate missing_year_column fallback!
        r_miss = Understanding(
            (
                Part(
                    "CHANGE", "total energiankulutus in GWh", "city",
                    old="1995", new="2024", filters=(Filter("city", "Vantaa"),),
                ),
            ),
            "percentage",
        )
        assert compile_plan(r_miss, b_chg, session=session_w, shape=_shape((tf_w,)), lexicon=LEXICON) == (
            None, "missing_year_column",
        )

        # Wide-year v_start == 0 (Heating in 1990 -> 2019): pct_diff is safely None in SQL!
        r_zero_w = Understanding(
            (
                Part(
                    "CHANGE",
                    "energiankulutus in GWh",
                    "sector",
                    old="1990",
                    new="2019",
                    filters=(Filter("city", "Vantaa"), Filter("row_label", "Heating")),
                ),
            ),
            "percentage",
        )
        b_zw = bind_understanding(r_zero_w, session_w, session_w.tables, LEXICON)
        plan_zw, rsn_zw = compile_plan(r_zero_w, b_zw, session=session_w, shape=_shape((tf_w,)), lexicon=LEXICON)
        assert rsn_zw == "" and plan_zw is not None
        row_zw = dict(zip(("c0",), (0,)))
        res_zw = session_w.execute(plan_zw.sql)
        _ = row_zw
        row_zw_d = dict(zip(res_zw.columns, res_zw.rows[0]))
        assert row_zw_d["v_start"] == 0.0 and row_zw_d["v_end"] == 3000.0
        assert row_zw_d["abs_diff"] == 3000.0 and row_zw_d["pct_diff"] is None

    # 2. Long-table year_rows two-period CTE (including v_start == 0 safe handling) + dependent-parts CHANGE.
    csv_long = (
        b"city,year,trips_millions\n"
        b"Skopje,2020,0.0\n"
        b"Skopje,2022,40.0\n"
        b"Skopje,2024,50.0\n"
        b"Bitola,2022,10.0\n"
        b"Bitola,2024,12.0\n"
    )
    tf_long = _table_facts(
        table="ridership",
        row_count=5,
        row_is="1 row per (city, year)",
        unique_key_cols=("city", "year"),
        layout="long_year_rows",
    )
    with _make_session_db(tmp_path / "long", {"ridership.csv": csv_long}) as session_l:
        # Normal two-period CTE (2022 -> 2024: 40 -> 50, +10, +25%).
        r_l = Understanding(
            (
                Part(
                    "CHANGE",
                    "trips_millions",
                    "city",
                    old="2022",
                    new="2024",
                    filters=(Filter("city", "Skopje"),),
                ),
            ),
            "percentage",
            decimals=1,
        )
        b_l = bind_understanding(r_l, session_l, session_l.tables, LEXICON)
        plan_l, rsn_l = compile_plan(r_l, b_l, session=session_l, shape=_shape((tf_long,)), lexicon=LEXICON)
        assert rsn_l == "" and plan_l is not None
        assert "WITH" in plan_l.sql
        res_l = session_l.execute(plan_l.sql)
        assert res_l.ok
        row_l = dict(zip(res_l.columns, res_l.rows[0]))
        assert (row_l["v_start"], row_l["v_end"], row_l["abs_diff"], row_l["pct_diff"]) == (
            pytest.approx(40.0), pytest.approx(50.0), pytest.approx(10.0), pytest.approx(25.0),
        )

        # v_start == 0 in two-period CTE (2020 -> 2024: 0 -> 50, pct_diff is None).
        r_lz = Understanding(
            (
                Part(
                    "CHANGE",
                    "trips_millions",
                    "city",
                    old="2020",
                    new="2024",
                    filters=(Filter("city", "Skopje"),),
                ),
            ),
            "percentage",
        )
        plan_lz, rsn_lz = compile_plan(r_lz, b_l, session=session_l, shape=_shape((tf_long,)), lexicon=LEXICON)
        assert rsn_lz == "" and plan_lz is not None
        res_lz = session_l.execute(plan_lz.sql)
        row_lz = dict(zip(res_lz.columns, res_lz.rows[0]))
        assert row_lz["v_start"] == 0.0 and row_lz["abs_diff"] == 50.0 and row_lz["pct_diff"] is None

        # Multi-part dependent CHANGE (Part 1 VALUE 2022, Part 2 VALUE 2024, Part 3 CHANGE depends_on=(1, 2)).
        r_dep_chg = Understanding(
            (
                Part("VALUE", "trips_millions", "city", filters=(Filter("city", "Bitola"), Filter("year", "2022"))),
                Part("VALUE", "trips_millions", "city", filters=(Filter("city", "Bitola"), Filter("year", "2024"))),
                Part("CHANGE", "trips_millions", "city", old="1", new="2", depends_on=(1, 2)),
            ),
            "percentage",
        )
        b_dc = bind_understanding(r_dep_chg, session_l, session_l.tables, LEXICON)
        plan_dc, rsn_dc = compile_plan(r_dep_chg, b_dc, session=session_l, shape=_shape((tf_long,)), lexicon=LEXICON)
        assert rsn_dc == "" and plan_dc is not None
        res_dc = session_l.execute(plan_dc.sql)
        row_dc = dict(zip(res_dc.columns, res_dc.rows[0]))
        assert (row_dc["v_start"], row_dc["v_end"], row_dc["abs_diff"], row_dc["pct_diff"]) == (
            pytest.approx(10.0), pytest.approx(12.0), pytest.approx(2.0), pytest.approx(20.0),
        )


def test_step3_share_multipart_example3_and_standalone_verified_total(tmp_path) -> None:
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding

    csv_bus = (
        b"year_ending_march,service_type,england\n"
        b"2025,Commercial,577.64498311115\n"
        b"2025,Supported,441.60367019868\n"
        b"2025,Total,1019.24865330983\n"
    )
    tf_bus = _table_facts(
        table="bus02a_mi",
        row_count=3,
        row_is="1 row per (year_ending_march, service_type)",
        unique_key_cols=("year_ending_march", "service_type"),
        total_rows=(
            SimpleNamespace(column="service_type", values=("Total",), group_by="year_ending_march", verified_sum=True),
        ),
    )
    with _make_session_db(tmp_path, {"bus02a_mi.csv": csv_bus}) as session:
        # 1. Example 3 multi-part SHARE (Part 1 Commercial, Part 2 Total, Part 3 SHARE part="1", whole="2").
        r_mp = Understanding(
            (
                Part(
                    "VALUE",
                    "england",
                    "service",
                    filters=(Filter("year_ending_march", "2025"), Filter("service_type", "Commercial")),
                ),
                Part(
                    "VALUE",
                    "england",
                    "service",
                    filters=(Filter("year_ending_march", "2025"), Filter("service_type", "Total")),
                ),
                Part("SHARE", "england", "service", part="1", whole="2", depends_on=(1, 2)),
            ),
            "percentage",
            decimals=2,
        )
        b_mp = bind_understanding(r_mp, session, session.tables, LEXICON)
        plan_mp, rsn_mp = compile_plan(r_mp, b_mp, session=session, shape=_shape((tf_bus,)), lexicon=LEXICON)
        assert rsn_mp == "" and plan_mp is not None
        res_mp = session.execute(plan_mp.sql)
        assert res_mp.ok
        row_mp = dict(zip(res_mp.columns, res_mp.rows[0]))
        assert row_mp["share_pct"] == pytest.approx(56.673608, rel=1e-5)

        # 2. Standalone 1-part SHARE using verified total_rows ('Total') instead of double-counting!
        r_sa = Understanding(
            (
                Part(
                    "SHARE",
                    "england",
                    "service",
                    filters=(Filter("year_ending_march", "2025"), Filter("service_type", "Commercial")),
                ),
            ),
            "percentage",
            decimals=2,
        )
        b_sa = bind_understanding(r_sa, session, session.tables, LEXICON)
        plan_sa, rsn_sa = compile_plan(r_sa, b_sa, session=session, shape=_shape((tf_bus,)), lexicon=LEXICON)
        assert rsn_sa == "" and plan_sa is not None
        res_sa = session.execute(plan_sa.sql)
        row_sa = dict(zip(res_sa.columns, res_sa.rows[0]))
        assert row_sa["share_pct"] == pytest.approx(56.673608, rel=1e-5)


# ---------------------------------------------------------------------------
# Step 4: Deterministic execution, provenance, post-checks, and fallbacks
# ---------------------------------------------------------------------------


def test_step4_end_to_end_execution_provenance_facts_and_telemetry(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.locators import SheetRow, format_locator
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    stats = D4Stats()

    # 1. Wide-year CHANGE (Example 2 archetype) -> SheetRow('Tulokset', 48) provenance + formatted rounded facts!
    db_w = tmp_path / "energy_e2e.sqlite"
    with closing(sqlite3.connect(db_w)) as conn, conn:
        conn.execute(
            'CREATE TABLE "tulokset" ('
            '"_row" INTEGER, "_block" TEXT, "row_label" TEXT, '
            '"energiankulutus_gwh_2019" REAL, "energiankulutus_gwh_2024" REAL'
            ')'
        )
        conn.executemany(
            'INSERT INTO "tulokset" VALUES (?, ?, ?, ?, ?)',
            [
                (10, "Vantaa", "Heating", 3000.0, 2900.0),
                (48, "Vantaa", "Yhteensä", 5581.524133652849, 5511.83684493612),
                (90, "Espoo", "Yhteensä", 6000.0, 6100.0),
            ],
        )
    meta_w = TableMeta(
        name="tulokset",
        original_name="energy.xlsx",
        row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("row_label", "TEXT", "Sector"),
            ColumnMeta("energiankulutus_gwh_2019", "REAL", "2019"),
            ColumnMeta("energiankulutus_gwh_2024", "REAL", "2024"),
        ),
        locator_kind="sheet_row",
        sheet_name="Tulokset",
    )
    tf_w = _table_facts(
        table="tulokset",
        locator_kind="sheet_row",
        row_count=3,
        block_values=("Vantaa", "Espoo"),
        layout="wide_years",
        wide_year_groups=(("energiankulutus_gwh", "2019", "2024", "GWh"),),
        total_rows=(
            SimpleNamespace(column="row_label", values=("Yhteensä",), group_by="_block", verified_sum=True),
        ),
    )
    with SqlSession([("S1", SourceSql("SRC_W", "sources/energy.xlsx", "xlsx", db_w, (meta_w,)))]) as session_w:
        r_chg = Understanding(
            (
                Part(
                    "CHANGE",
                    "total energiankulutus in GWh",
                    "city",
                    old="2019",
                    new="2024",
                    filters=(Filter("city", "Vantaa"),),
                ),
            ),
            "percentage",
            decimals=2,
        )
        b_chg = bind_understanding(r_chg, session_w, session_w.tables, LEXICON)
        out_w = run_plan_sql(
            r_chg, b_chg, session=session_w, shape=_shape((tf_w,)), lexicon=LEXICON, stats=stats,
        )
        assert out_w.used_d4 is True
        assert out_w.execution is not None
        assert "-69.69" in out_w.execution.facts_text
        assert "-1.25%" in out_w.execution.facts_text
        assert "GWh" in out_w.execution.facts_text
        prov = session_w.provenance()
        assert len(prov) == 1
        assert format_locator(prov[0].locator) == format_locator(SheetRow("Tulokset", 48))
        allowed_vals = [v for v, _, _ in out_w.execution.allowed_numbers]
        assert any(abs(v - (-69.69)) < 1e-6 for v in allowed_vals)
        assert any(abs(v - (-1.25)) < 1e-6 for v in allowed_vals)

    # 2. Example 5 yes_no + pair + count + scalar + share + which + list end-to-end execution.
    csv_zones = (
        b"feature_id,tree_preservation_order,zone_type,area_m2\n"
        b"F1,TPO_1,Group,20000\n"
        b"F2,TPO_1,Group,10000\n"
        b"F3,TPO_2,Group,15000\n"
        b"F4,TPO_3,Area,50000\n"
    )
    tf_z = _table_facts(
        table="zones",
        row_count=4,
        row_is="1 row per feature_id",
        unique_key_cols=("feature_id",),
        many_to_one_keys=(SimpleNamespace(column="tree_preservation_order", distinct_count=3),),
        units=({"column": "area_m2", "unit": "m²", "scale": "", "row_unit_map": {}},),
    )
    with _make_session_db(tmp_path / "z", {"zones.csv": csv_zones}) as session_z:
        # yes_no (2 Group TPOs vs 1 Area TPO -> Yes)
        r_yn = Understanding(
            (
                Part("COUNT", "orders", "tree preservation order", filters=(Filter("zone_type", "Group"),)),
                Part("COUNT", "orders", "tree preservation order", filters=(Filter("zone_type", "Area"),)),
                Part(
                    "COMPARE", "orders", "tree preservation order",
                    compare=Compare("(1)", ">", "(2)"), depends_on=(1, 2),
                ),
            ),
            "yes_no",
        )
        b_yn = bind_understanding(r_yn, session_z, session_z.tables, LEXICON)
        out_yn = run_plan_sql(r_yn, b_yn, session=session_z, shape=_shape((tf_z,)), lexicon=LEXICON, stats=stats)
        assert out_yn.used_d4 is True and out_yn.execution is not None
        assert out_yn.execution.values["verdict"] is True
        assert "Yes" in out_yn.execution.facts_text
        assert session_z.provenance()

        # pair
        r_pr = Understanding(
            (
                Part("COUNT", "orders", "tree preservation order", filters=(Filter("zone_type", "Group"),)),
                Part("COUNT", "orders", "tree preservation order", filters=(Filter("zone_type", "Area"),)),
            ),
            "count",
        )
        b_pr = bind_understanding(r_pr, session_z, session_z.tables, LEXICON)
        out_pr = run_plan_sql(r_pr, b_pr, session=session_z, shape=_shape((tf_z,)), lexicon=LEXICON, stats=stats)
        assert out_pr.used_d4 is True and out_pr.execution is not None
        assert out_pr.execution.values == {"val_1": 2, "val_2": 1}

        # count
        r_cnt = Understanding((Part("COUNT", "zones", "feature_id"),), "count")
        out_cnt = run_plan_sql(r_cnt, (), session=session_z, shape=_shape((tf_z,)), lexicon=LEXICON, stats=stats)
        assert out_cnt.used_d4 is True and out_cnt.execution is not None
        assert out_cnt.execution.values["count"] == 4

        # scalar SUM in ha
        r_sum = Understanding((Part("SUM", "area in hectares", "feature_id"),), "decimal", decimals=2)
        out_sum = run_plan_sql(r_sum, (), session=session_z, shape=_shape((tf_z,)), lexicon=LEXICON, stats=stats)
        assert out_sum.used_d4 is True and out_sum.execution is not None
        assert out_sum.execution.values["value"] == pytest.approx(9.5)
        assert "9.50 ha" in out_sum.execution.facts_text

        # which MAX
        r_wh = Understanding((Part("MAX", "area in hectares", "feature_id"),), "text", decimals=1)
        out_wh = run_plan_sql(r_wh, (), session=session_z, shape=_shape((tf_z,)), lexicon=LEXICON, stats=stats)
        assert out_wh.used_d4 is True and out_wh.execution is not None
        assert out_wh.execution.values["entity"] == "F4"
        assert out_wh.execution.values["value"] == pytest.approx(5.0)

        # list (opt-in)
        r_lst = Understanding((Part("LIST", "zone_type", "feature_id"),), "list")
        out_lst = run_plan_sql(
            r_lst, (), session=session_z, shape=_shape((tf_z,)), lexicon=LEXICON,
            cfg=PlanSqlConfig(allow_list_op=True, max_list_rows=10), stats=stats,
        )
        assert out_lst.used_d4 is True and out_lst.execution is not None
        assert out_lst.execution.values["items"] == ("Area", "Group")

    assert stats.evaluated == 7
    assert stats.d4_executed == 7
    assert stats.agent_fallback == 0


def test_step4_post_check_invariants_and_automatic_fallbacks(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_f = tmp_path / "fallbacks.sqlite"
    with closing(sqlite3.connect(db_f)) as conn, conn:
        conn.execute(
            'CREATE TABLE "tbl" ('
            '"_row" INTEGER, "code" TEXT, "grp" TEXT, "val" REAL, "whole_col" REAL, "label_txt" TEXT'
            ')'
        )
        conn.executemany(
            'INSERT INTO "tbl" VALUES (?, ?, ?, ?, ?, ?)',
            [
                (1, "C_NULL", "G1", None, 100.0, "ok"),      # [z] suppressed marker -> NULL cell!
                (2, "C_TIE1", "G_TIE", 50.0, 100.0, "ok"),
                (3, "C_TIE2", "G_TIE", 50.0, 100.0, "ok"),
                (4, "C_ZERO", "G0", 0.0, 0.0, "   "),
                (5, "C_NEG", "GN", -5.0, 10.0, "neg"),
                (6, "C_OVER", "GO", 15.0, 10.0, "over"),
            ],
        )
    meta_f = TableMeta(
        name="tbl",
        original_name="tbl.xlsx",
        row_count=6,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("code", "TEXT", "Code"),
            ColumnMeta("grp", "TEXT", "Group"),
            ColumnMeta("val", "REAL", "Value"),
            ColumnMeta("whole_col", "REAL", "Whole"),
            ColumnMeta("label_txt", "TEXT", "Label"),
        ),
        locator_kind="sheet_row",
        sheet_name="S1",
    )
    tf_f = _table_facts(
        table="tbl",
        locator_kind="sheet_row",
        row_count=6,
        row_is="1 row per code",
        unique_key_cols=("code",),
        null_markers=({
            "column": "val", "sql_type": "REAL", "markers": ["[z]"],
            "affected_rows": 1, "numeric_castable": True, "from_markers_table": True,
        },),
    )
    stats = D4Stats()
    src_f = SourceSql("SRC_F", "sources/tbl.xlsx", "xlsx", db_f, (meta_f,))

    with SqlSession([("S1", src_f)]) as session:
        # 1. [z] suppressed NULL cell in VALUE -> null_result fallback!
        r_null = Understanding((Part("VALUE", "val", "code", filters=(Filter("code", "C_NULL"),)),), "decimal")
        b_null = bind_understanding(r_null, session, session.tables, LEXICON)
        out_null = run_plan_sql(r_null, b_null, session=session, shape=_shape((tf_f,)), lexicon=LEXICON, stats=stats)
        assert (out_null.used_d4, out_null.fallback_reason) == (False, "null_result")

        # 2. Blank string in VALUE -> null_result fallback!
        r_blank = Understanding((Part("VALUE", "label_txt", "code", filters=(Filter("code", "C_ZERO"),)),), "text")
        b_blank = bind_understanding(r_blank, session, session.tables, LEXICON)
        out_blank = run_plan_sql(r_blank, b_blank, session=session, shape=_shape((tf_f,)), lexicon=LEXICON, stats=stats)
        assert (out_blank.used_d4, out_blank.fallback_reason) == (False, "null_result")

        # 3. Multiple rows for VALUE -> multiple_rows fallback!
        r_multi = Understanding((Part("VALUE", "val", "code", filters=(Filter("grp", "G_TIE"),)),), "decimal")
        b_multi = bind_understanding(r_multi, session, session.tables, LEXICON)
        out_multi = run_plan_sql(r_multi, b_multi, session=session, shape=_shape((tf_f,)), lexicon=LEXICON, stats=stats)
        assert (out_multi.used_d4, out_multi.fallback_reason) == (False, "multiple_rows")

        # 4. Zero rows for VALUE -> zero_rows fallback!
        r_zero_r = Understanding(
            (Part("VALUE", "val", "code", filters=(Filter("code", "C_NULL"), Filter("grp", "G0"))),),
            "decimal",
        )
        b_zr = bind_understanding(r_zero_r, session, session.tables, LEXICON)
        out_zr = run_plan_sql(r_zero_r, b_zr, session=session, shape=_shape((tf_f,)), lexicon=LEXICON, stats=stats)
        assert (out_zr.used_d4, out_zr.fallback_reason) == (False, "zero_rows")

        # 5. Tied top extremum in WHICH -> tied_extremum fallback!
        r_tie = Understanding((Part("MAX", "whole_col", "code"),), "text")
        out_tie = run_plan_sql(r_tie, (), session=session, shape=_shape((tf_f,)), lexicon=LEXICON, stats=stats)
        assert (out_tie.used_d4, out_tie.fallback_reason) == (False, "tied_extremum")

        # 6. Division by zero in CHANGE (v_start == 0) -> division_by_zero fallback!
        r_chg0 = Understanding(
            (
                Part("VALUE", "val", "code", filters=(Filter("code", "C_ZERO"),)),
                Part("VALUE", "val", "code", filters=(Filter("code", "C_TIE1"),)),
                Part("CHANGE", "val", "code", old="1", new="2", depends_on=(1, 2)),
            ),
            "percentage",
        )
        b_c0 = bind_understanding(r_chg0, session, session.tables, LEXICON)
        out_c0 = run_plan_sql(r_chg0, b_c0, session=session, shape=_shape((tf_f,)), lexicon=LEXICON, stats=stats)
        assert (out_c0.used_d4, out_c0.fallback_reason) == (False, "division_by_zero")

        # 7. Division by zero, negative share, and >100% share in SHARE!
        for code_val, exp_reason in [
            ("C_ZERO", "division_by_zero"),
            ("C_NEG", "negative_share"),
            ("C_OVER", "share_exceeds_100"),
        ]:
            r_sh = Understanding(
                (
                    Part("VALUE", "val", "code", filters=(Filter("code", code_val),)),
                    Part("VALUE", "whole_col", "code", filters=(Filter("code", code_val),)),
                    Part("SHARE", "val", "code", part="1", whole="2", depends_on=(1, 2)),
                ),
                "percentage",
            )
            b_sh = bind_understanding(r_sh, session, session.tables, LEXICON)
            out_sh = run_plan_sql(r_sh, b_sh, session=session, shape=_shape((tf_f,)), lexicon=LEXICON, stats=stats)
            assert (out_sh.used_d4, out_sh.fallback_reason) == (False, exp_reason)

        # 8. LIST exceeding max_list_rows -> list_too_many_rows fallback!
        r_lst_over = Understanding((Part("LIST", "code", "code"),), "list")
        out_lo = run_plan_sql(
            r_lst_over, (), session=session, shape=_shape((tf_f,)), lexicon=LEXICON,
            cfg=PlanSqlConfig(allow_list_op=True, max_list_rows=2), stats=stats,
        )
        assert (out_lo.used_d4, out_lo.fallback_reason) == (False, "list_too_many_rows")

        # 9. Invalid SQL execution error -> sql_no_such_table fallback!
        bad_plan = CompiledPlan(
            sql='SELECT * FROM "missing_tbl"', question_type="count", answer_type="count", op="COUNT",
        )
        ex_bad, err_bad = execute_compiled_plan(bad_plan, session)
        assert ex_bad is None and err_bad == "sql_no_such_table"

    # 10. SQLite VM budget timeout -> sql_timeout fallback!
    with SqlSession([("S1", src_f)], execute_max_vm_steps=1, progress_steps=1) as tight_session:
        r_cnt = Understanding((Part("COUNT", "tbl", "code"),), "count")
        out_to = run_plan_sql(r_cnt, (), session=tight_session, shape=_shape((tf_f,)), lexicon=LEXICON, stats=stats)
        assert (out_to.used_d4, out_to.fallback_reason) == (False, "sql_timeout")

    assert stats.d4_executed == 0
    assert stats.agent_fallback == 11
    assert stats.by_fallback_reason["division_by_zero"] == 2


def test_step4_comprehensive_compiler_and_executor_branch_coverage(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.plan_sql import (
        _as_finite_float,
        _compile_date_predicate,
        _eval_cmp,
        _fmt_plan_val,
        _parse_iso_day,
        _parse_numeric_filter_value,
        _unit_conversion,
    )
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1. Low-level helper edge cases.
    assert _unit_conversion("ha", "ha") == (1.0, "ha")
    assert _unit_conversion("widgets", "widgets") == (1.0, "widgets")
    assert _unit_conversion("widgets", "gadgets") is None
    assert _parse_numeric_filter_value("abc", "m²", LEXICON) == (None, "non_numeric_filter_value")
    assert _parse_numeric_filter_value("2 hectares", "m²", LEXICON) == ("20000", "")
    assert _parse_numeric_filter_value("2 cubits", "m²", LEXICON) == (None, "non_numeric_filter_value")
    assert _parse_numeric_filter_value("2.5 ha", "", LEXICON) == (None, "unit_mismatch")
    assert _parse_numeric_filter_value("2 kg", "m²", LEXICON) == (None, "unit_mismatch")
    assert _parse_iso_day("2026-02-30") is None
    assert _fmt_plan_val(1.25, None, "") == "1.25"
    assert _as_finite_float(b"bytes") is None
    assert _as_finite_float("nan") is None
    assert _as_finite_float("12.5") == 12.5
    for op_s, expected_b in [("=", True), (">=", True), ("<=", True), (">", False), ("<", False)]:
        assert _eval_cmp(op_s, 5.0, 5.0) is expected_b

    # 2. Date predicate branches: _iso column, iso_column companion, invalid dates, TEXT YYYYMMDD, DMY_DOT.
    c_iso = ColumnMeta("d_iso", "TEXT", "d_iso", unit="iso_date_dmy")
    c_raw = ColumnMeta("d_raw", "TEXT", "d_raw")
    cmap = {"d_iso": c_iso, "d_raw": c_raw}
    assert _compile_date_predicate(c_iso, None, Filter("d_iso", "2026-05-01"), cmap)[:2] == (
        None, "unverified_date_format",
    )
    assert _compile_date_predicate(
        c_iso,
        {"pattern": "DMY_SLASH_NO_PAD", "verified": True, "all_match": True},
        Filter("d_iso", "2026-05-01"),
        cmap,
    )[0] == '"d_iso" = \'2026-05-01\''
    assert _compile_date_predicate(
        c_raw,
        {"iso_column": "d_iso", "pattern": "DMY_SLASH_NO_PAD", "verified": True, "all_match": True},
        Filter("d_raw", "2026-05-01"),
        cmap,
    )[0] == '"d_iso" = \'2026-05-01\''
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "HMS_TIME", "sec_column": "", "verified": True, "all_match": True},
        Filter("d_raw", "bad"),
        cmap,
    )[:2] == (None, "unsupported_date_format")
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "ISO_DATE", "verified": True, "all_match": True},
        Filter("d_raw", period=Period("bad", "2026-05-01")),
        cmap,
    )[:2] == (None, "unparsed_date_filter")
    assert _compile_date_predicate(
        c_raw, {"pattern": "ISO_DATE", "verified": True, "all_match": True}, Filter("d_raw", "not-a-date"), cmap,
    )[:2] == (None, "unparsed_date_filter")
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "DMY_SLASH_NO_PAD", "verified": True, "all_match": True},
        Filter("d_raw", "2026-05-01", comparator=">"),
        cmap,
    )[:2] == (None, "unsupported_date_range_no_iso")
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "INT_YYYYMMDD", "sql_type": "TEXT", "verified": True, "all_match": True},
        Filter("d_raw", "2026-05-01"),
        cmap,
    )[0] == '"d_raw" = \'20260501\''
    assert _compile_date_predicate(
        c_raw, {"pattern": "DMY_DOT", "verified": True, "all_match": True}, Filter("d_raw", "2026-05-01"), cmap,
    )[:2] == (None, "unsupported_date_format")

    # 3. GTFS edge branches.
    g1 = SimpleNamespace(
        verified=True,
        calendar_table="calendar", calendar_dates_table="calendar_dates",
        range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=0,
        active_services_view="gtfs_active_services", active_services_date_col="service_date",
        trips_view="", trips_has_route_short_name=False, direction_values=(),
    )
    g_empty = SimpleNamespace(
        verified=True,
        calendar_table="", calendar_dates_table="", range_service_rows=0, single_day_service_rows=0,
        added_exception_rows=0, removed_exception_rows=0, active_services_view="", active_services_date_col="",
        trips_view="", trips_has_route_short_name=False, direction_values=(),
    )
    db_g = tmp_path / "gtfs_edges.sqlite"
    with closing(sqlite3.connect(db_g)) as conn, conn:
        conn.execute('CREATE TABLE "trips" ("_row" INTEGER, "trip_id" TEXT, "service_id" TEXT, "direction_id" INTEGER)')
        conn.execute('INSERT INTO "trips" VALUES (1, \'T1\', \'S1\', 0)')
        conn.execute('CREATE TABLE "stops" ("_row" INTEGER, "stop_id" TEXT, "stop_name" TEXT)')
        conn.execute('INSERT INTO "stops" VALUES (1, \'ST1\', \'Main\')')
    meta_tr = TableMeta(
        name="trips", original_name="trips.txt", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("trip_id", "TEXT", "trip_id"),
            ColumnMeta("service_id", "TEXT", "service_id"),
            ColumnMeta("direction_id", "INTEGER", "direction_id"),
        ),
        locator_kind="row",
    )
    meta_st = TableMeta(
        name="stops", original_name="stops.txt", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("stop_id", "TEXT", "stop_id"),
            ColumnMeta("stop_name", "TEXT", "stop_name"),
        ),
        locator_kind="row",
    )
    src_g = SourceSql("SRC_G", "sources/feed.zip", "gtfs", db_g, (meta_tr, meta_st))
    tf_g_ok = (_table_facts(table="trips"), _table_facts(table="stops"))
    with SqlSession([("S1", src_g)]) as s_gtfs:
        r_tr0 = Understanding((Part("COUNT", "trips", "trip"),), "count")
        assert compile_plan(r_tr0, (), session=s_gtfs, shape=_shape(tables=tf_g_ok, gtfs=(g1, g1))) == (
            None, "ambiguous_gtfs_feed",
        )
        assert compile_plan(r_tr0, (), session=s_gtfs, shape=_shape(tables=tf_g_ok, gtfs=(g_empty,))) == (
            None, "missing_gtfs_active_view",
        )
        # Non-trip entity falls through GTFS check to normal single-table compiler!
        r_stops = Understanding((Part("COUNT", "stops", "stop", table="stops"),), "count")
        p_st, err_st = compile_plan(r_stops, (), session=s_gtfs, shape=_shape(tables=tf_g_ok, gtfs=(g1,)))
        assert err_st == "" and p_st is not None
        # Unfiltered GTFS trip count, numeric direction_id, INT_YYYYMMDD, unsupported join, missing routes.
        p_tr_plain, _ = compile_plan(r_tr0, (), session=s_gtfs, shape=_shape(tables=tf_g_ok, gtfs=(g1,)))
        assert p_tr_plain is not None and 'FROM "trips" AS t' in p_tr_plain.sql
        r_dir = Understanding(
            (Part("COUNT", "trips", "trip", filters=(Filter("direction_id", "0"), Filter("date", "2026-05-01"))),),
            "count",
        )
        b_dir = (
            Binding(1, 1, (Reading("trips", "direction_id"),)),
            Binding(1, 2, (Reading("calendar", "start_date"),)),
        )
        p_dir, _ = compile_plan(r_dir, b_dir, session=s_gtfs, shape=_shape(tables=tf_g_ok, gtfs=(g1,)))
        assert p_dir is not None and "20260501" in p_dir.sql and "t.\"direction_id\" = 0" in p_dir.sql
        assert compile_plan(
            Understanding((Part("COUNT", "trips", "trip", filters=(Filter("stop_name", "Main"),)),), "count"),
            (Binding(1, 1, (Reading("stops", "stop_name"),), (Candidate("stops", "stop_name", "Main"),), BOUND),),
            session=s_gtfs, shape=_shape(tables=tf_g_ok, gtfs=(g1,)),
        ) == (None, "unsupported_gtfs_join")
        assert compile_plan(
            Understanding((Part("COUNT", "trips", "trip", filters=(Filter("date", "bad-date"),)),), "count"),
            (Binding(1, 1, (Reading("calendar", "start_date"),)),),
            session=s_gtfs, shape=_shape(tables=tf_g_ok, gtfs=(g1,)),
        ) == (None, "unparsed_date_filter")
        assert compile_plan(
            Understanding((Part("COUNT", "trips", "trip", filters=(Filter("x", "1"),)),), "count"),
            (Binding(1, 1, ()),),
            session=s_gtfs, shape=_shape(tables=tf_g_ok, gtfs=(g1,)),
        ) == (None, "column_unknown")

        # Ambiguous table when 2 tables exist and no filter/table is specified; multi-table join unsupported.
        assert compile_plan(
            Understanding((Part("COUNT", "items", "item"),), "count"),
            (), session=s_gtfs, shape=_shape(tables=tf_g_ok),
        ) == (None, "ambiguous_table")
        r_mt = Understanding(
            (Part("COUNT", "items", "item", filters=(Filter("trip_id", "T1"), Filter("stop_id", "ST1"))),),
            "count",
        )
        b_mt = (
            Binding(1, 1, (Reading("trips", "trip_id"),), (Candidate("trips", "trip_id", "T1"),), BOUND),
            Binding(1, 2, (Reading("stops", "stop_id"),), (Candidate("stops", "stop_id", "ST1"),), BOUND),
        )
        assert compile_plan(r_mt, b_mt, session=s_gtfs, shape=_shape(tables=tf_g_ok)) == (
            None, "multi_table_join_unsupported",
        )

    # 4. Wide groups, long_tables info, total_columns share, pp_change, entity refs, and executor branches.
    db_x = tmp_path / "extra.sqlite"
    with closing(sqlite3.connect(db_x)) as conn, conn:
        conn.execute(
            'CREATE TABLE "wide_stat" ('
            '"_row" INTEGER, "_block" TEXT, "cat" TEXT, "txt_only" TEXT, '
            '"elec_2020" TEXT, "elec_2024" TEXT, "heat_2020" REAL, "heat_2024" REAL, '
            '"part_a" REAL, "part_b" REAL, "tot_ab" REAL'
            ')'
        )
        conn.executemany(
            'INSERT INTO "wide_stat" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            [
                (1, "B1", "Item1", "hello", "40.0", "50.0", 10.0, 20.0, 30.0, 70.0, 100.0),
                (2, "B1", "Tot1", "world", "40.0", "50.0", 10.0, 20.0, 30.0, 70.0, 100.0),
                (3, "B2", "Item1", "other", "?", "60.0", 15.0, 25.0, 20.0, 80.0, 100.0),
            ],
        )
    meta_x = TableMeta(
        name="wide_stat", original_name="wide_stat.csv", row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("cat", "TEXT", "Category Name"),
            ColumnMeta("txt_only", "TEXT", "Description"),
            ColumnMeta("elec_2020", "TEXT", "Elec 2020", unit="%"),
            ColumnMeta("elec_2024", "TEXT", "Elec 2024", unit="%"),
            ColumnMeta("heat_2020", "REAL", "Heat 2020", unit="m²"),
            ColumnMeta("heat_2024", "REAL", "Heat 2024", unit="m²"),
            ColumnMeta("part_a", "REAL", "Part A", unit="m²"),
            ColumnMeta("part_b", "REAL", "Part B", unit="m²"),
            ColumnMeta("tot_ab", "REAL", "Total AB"),
        ),
        locator_kind="row",
    )
    tf_x = _table_facts(
        table="wide_stat",
        row_count=3,
        unique_key_cols=("cat",),
        block_values=("B1", "B2"),
        layout="wide_years",
        wide_year_groups=(
            ("elec", "2020", "2024", "%"),
            ("heat", "2020", "2024", "m²"),
        ),
        null_markers=({
            "column": "elec_2020", "sql_type": "TEXT", "markers": ["?"],
            "affected_rows": 1, "numeric_castable": True, "from_markers_table": False,
        }, {
            "column": "elec_2024", "sql_type": "TEXT", "markers": ["?"],
            "affected_rows": 0, "numeric_castable": True, "from_markers_table": False,
        }),
        total_rows=(
            SimpleNamespace(column="cat", values=("Tot1",), group_by="_block", verified_sum=True),
        ),
        total_columns=(
            SimpleNamespace(column="tot_ab", components=("part_a", "part_b"), verified_sum=True),
        ),
        units=(
            {"column": "elec_2024", "unit": "%", "scale": "0_100", "row_unit_map": {}},
            {"column": "heat_2020", "unit": "m²", "scale": "", "row_unit_map": {}},
            {"column": "heat_2024", "unit": "m²", "scale": "", "row_unit_map": {}},
        ),
    )
    src_x = SourceSql("SRC_X", "sources/wide_stat.csv", "csv", db_x, (meta_x,))
    with SqlSession([("S1", src_x)]) as sx:
        # Unknown _block matched via block_values + year_override on 2 wide groups + pp_change on 0_100!
        r_pp = Understanding(
            (
                Part(
                    "CHANGE", "total elec", "cat", old="2020", new="2024",
                    table="stat wide",
                    filters=(Filter("blk", "B1"), Filter("cat", "Item1")),
                ),
            ),
            "percentage",
            decimals=1,
        )
        b_pp = (
            Binding(1, 1, ()),
            Binding(1, 2, (Reading("wide_stat", "cat"),), (Candidate("wide_stat", "cat", "Item1"),), BOUND),
        )
        out_pp = run_plan_sql(r_pp, b_pp, session=sx, shape=_shape((tf_x,)), lexicon=LEXICON)
        assert out_pp.used_d4 is True and out_pp.execution is not None
        assert "pp_change = 10.0 pp" in out_pp.execution.facts_text

        # Year override in VALUE on 2 wide groups: matched vs ambiguous_wide_group.
        r_yo = Understanding(
            (
                Part(
                    "VALUE", "elec", "cat",
                    filters=(Filter("_block", "B1"), Filter("yr", "2024"), Filter("cat", "Item1")),
                ),
            ),
            "percentage",
        )
        b_yo = (
            Binding(1, 1, (Reading("wide_stat", "_block"),), (Candidate("wide_stat", "_block", "B1"),), BOUND),
            Binding(1, 2, ()),
            Binding(1, 3, (Reading("wide_stat", "cat"),), (Candidate("wide_stat", "cat", "Item1"),), BOUND),
        )
        assert run_plan_sql(r_yo, b_yo, session=sx, shape=_shape((tf_x,))).used_d4 is True
        r_yo_amb = Understanding(
            (Part("VALUE", "unknown_series", "cat", filters=(Filter("_block", "B1"), Filter("yr", "2024"))),),
            "decimal",
        )
        assert compile_plan(r_yo_amb, b_yo[:2], session=sx, shape=_shape((tf_x,))) == (None, "ambiguous_wide_group")
        r_chg_amb = Understanding(
            (Part("CHANGE", "unknown_series", "cat", old="2020", new="2024", filters=(Filter("blk", "B1"),)),),
            "decimal",
        )
        assert compile_plan(
            r_chg_amb, (Binding(1, 1, ()),), session=sx, shape=_shape((tf_x,)),
        ) == (None, "ambiguous_wide_group")
        r_chg_miss = Understanding(
            (Part("CHANGE", "elec", "cat", old="", new="2024", filters=(Filter("blk", "B1"),)),),
            "decimal",
        )
        assert compile_plan(
            r_chg_miss, (Binding(1, 1, ()),), session=sx, shape=_shape((tf_x,)),
        ) == (None, "missing_change_bounds")

        # Standalone SHARE via total_columns (part_a / tot_ab) -> 30.0% when unambiguous; 2D fails closed!
        r_sh_tc = Understanding(
            (Part("SHARE", "part_a", "cat", filters=(Filter("blk", "B1"), Filter("cat", "Item1"))),),
            "percentage",
            decimals=1,
        )
        assert compile_plan(r_sh_tc, b_pp, session=sx, shape=_shape((tf_x,)), lexicon=LEXICON) == (
            None, "ambiguous_share_denominator",
        )
        tf_tc_only = _table_facts(
            table="wide_stat",
            row_count=3,
            block_values=("B1", "B2"),
            total_columns=(SimpleNamespace(column="tot_ab", components=("part_a", "part_b"), verified_sum=True),),
        )
        out_sh_tc = run_plan_sql(r_sh_tc, b_pp, session=sx, shape=_shape((tf_tc_only,)), lexicon=LEXICON)
        assert out_sh_tc.used_d4 is True and out_sh_tc.execution is not None
        assert "30.0%" in out_sh_tc.execution.facts_text

        # Ambiguous share denominator + non-numeric measure + VALUE text success.
        assert compile_plan(
            Understanding((Part("SHARE", "heat_2020", "cat", filters=(Filter("blk", "B1"),)),), "percentage"),
            (Binding(1, 1, ()),), session=sx, shape=_shape((tf_x,)),
        ) == (None, "ambiguous_share_denominator")
        assert compile_plan(
            Understanding((Part("SUM", "txt_only", "cat", filters=(Filter("blk", "B1"),)),), "decimal"),
            (Binding(1, 1, ()),), session=sx, shape=_shape((tf_x,)),
        ) == (None, "non_numeric_measure_column")
        r_val_txt = Understanding(
            (Part("VALUE", "txt_only", "cat", filters=(Filter("blk", "B1"), Filter("cat", "Item1"))),),
            "text",
        )
        out_txt = run_plan_sql(r_val_txt, b_pp, session=sx, shape=_shape((tf_x,)))
        assert out_txt.used_d4 is True and out_txt.execution is not None
        assert out_txt.execution.values["value"] == "hello"

        # Multi-part entity-name references, SUM CTE branch, "No" verdict, and multipart error guards.
        r_ent_cmp = Understanding(
            (
                Part("SUM", "heat_2020 in hectares", "alpha", filters=(Filter("blk", "B1"),)),
                Part("SUM", "heat_2024 in hectares", "beta", filters=(Filter("blk", "B1"),)),
                Part("COMPARE", "heat", "cat", compare=Compare("alpha", ">", "beta"), depends_on=(1, 2)),
            ),
            "yes_no",
            decimals=4,
        )
        b_ec = (Binding(1, 1, ()), Binding(2, 1, ()), Binding(99, 1, ()))
        out_ec = run_plan_sql(r_ent_cmp, b_ec, session=sx, shape=_shape((tf_x,)))
        assert out_ec.used_d4 is True and out_ec.execution is not None
        assert out_ec.execution.values["verdict_text"] == "No"

        # Multipart fallback paths: single-part COMPARE, nested depends_on, unresolved compare, unused part.
        assert compile_plan(
            Understanding(
                (Part("COMPARE", "heat_2020", "cat", compare=Compare("1", "=", "1"), filters=(Filter("blk", "B1"),)),),
                "yes_no",
            ),
            (Binding(1, 1, ()),), session=sx, shape=_shape((tf_x,)),
        ) == (None, "unsupported_op")
        assert compile_plan(
            Understanding(
                (
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"),)),
                    Part("VALUE", "heat_2020", "cat", depends_on=(1,), filters=(Filter("blk", "B1"),)),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", "=", "(2)"), depends_on=(1, 2)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, ()), Binding(2, 1, ())), session=sx, shape=_shape((tf_x,)),
        ) == (None, "unsupported_multipart_dag")
        assert compile_plan(
            Understanding(
                (
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"),)),
                    Part("COMPARE", "x", "cat", compare=Compare("none_a", "=", "none_b"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, ()),), session=sx, shape=_shape((tf_x,)),
        ) == (None, "unresolved_compare_operand")
        assert compile_plan(
            Understanding(
                (
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"),)),
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B2"),)),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", "=", "5"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, ()), Binding(2, 1, ())), session=sx, shape=_shape((tf_x,)),
        ) == (None, "unused_compare_part")
        assert compile_plan(
            Understanding(
                (
                    Part("SUM", "elec_2024", "cat", filters=(Filter("blk", "B1"),)),
                    Part("SUM", "heat_2024", "cat", filters=(Filter("blk", "B1"),)),
                    Part("CHANGE", "x", "cat", old="(1)", new="(2)", depends_on=(1, 2)),
                ),
                "percentage",
            ),
            (Binding(1, 1, ()), Binding(2, 1, ())), session=sx, shape=_shape((tf_x,)),
        ) == (None, "incompatible_units")

        # Direct executor edge branches (1-row which, null in pair/compare/change/share/count/list, unknown op).
        ex_1wh, _ = execute_compiled_plan(
            CompiledPlan(
                sql='SELECT "cat" AS entity, 10.0 AS val FROM "wide_stat" LIMIT 1',
                question_type="which", answer_type="text", op="MAX",
            ),
            sx,
        )
        assert ex_1wh is not None and ex_1wh.values["entity"] == "Item1"
        assert execute_compiled_plan(
            CompiledPlan(sql='SELECT NULL AS entity, 1.0 AS val', question_type="which", answer_type="text", op="MAX"),
            sx,
        ) == (None, "null_result")
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT 'A' AS entity, 10.0 AS val UNION ALL SELECT 'B', NULL",
                question_type="which", answer_type="text", op="MAX",
            ),
            sx,
        )[0] is not None
        assert execute_compiled_plan(
            CompiledPlan(sql='SELECT NULL AS item', question_type="list", answer_type="list", op="LIST"), sx,
        ) == (None, "null_result")
        assert execute_compiled_plan(
            CompiledPlan(sql='SELECT -1 AS val', question_type="count", answer_type="count", op="COUNT"), sx,
        ) == (None, "null_result")
        assert execute_compiled_plan(
            CompiledPlan(
                sql='SELECT NULL AS part_val, 10 AS whole_val',
                question_type="scalar", answer_type="percentage", op="SHARE",
            ),
            sx,
        ) == (None, "null_result")
        assert execute_compiled_plan(
            CompiledPlan(
                sql='SELECT NULL AS v_start, 10 AS v_end',
                question_type="change", answer_type="percentage", op="CHANGE",
            ),
            sx,
        ) == (None, "null_result")
        assert execute_compiled_plan(
            CompiledPlan(
                sql='SELECT NULL AS lhs_val, 10 AS rhs_val',
                question_type="yes_no", answer_type="yes_no", op="COMPARE",
            ),
            sx,
        ) == (None, "null_result")
        assert execute_compiled_plan(
            CompiledPlan(sql='SELECT 1 AS a, NULL AS b', question_type="pair", answer_type="count", op="PAIR"), sx,
        ) == (None, "null_result")
        assert execute_compiled_plan(
            CompiledPlan(sql='SELECT 1 AS val', question_type="scalar", answer_type="decimal", op="UNKNOWN_OP"), sx,
        ) == (None, "unsupported_op")


def test_step4_remaining_compiler_and_executor_edge_branches(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.plan_sql import (
        _Relation,
        _as_finite_float,
        _clean_measure_and_unit,
        _numeric_col_expr_and_guards,
        _resolve_entity_column,
        _resolve_measure_column,
    )
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1. Helper edge branches: polarity span in _clean_measure_and_unit, _as_finite_float ValueError, run_plan_sql.
    assert _clean_measure_and_unit("elec excluding", LEXICON)[0] == "elec excluding"
    assert _as_finite_float("not-a-float") is None
    st_err = D4Stats()
    out_none = run_plan_sql(None, stats=st_err)
    assert out_none.used_d4 is False and out_none.fallback_reason == "no_understanding" and st_err.agent_fallback == 1

    # 2. _resolve_measure_column, _resolve_entity_column, and _numeric_col_expr_and_guards edge branches.
    empty_rel = _Relation(sql_name="empty", columns=(ColumnMeta("_row", "INTEGER", "_row"),), has_row=True)
    assert _resolve_measure_column(empty_rel, "x", "", False) == (None, "unknown_measure_column")

    dup_rel = _Relation(
        sql_name="dup",
        columns=(
            ColumnMeta("a_b", "REAL", "Alpha Beta"),
            ColumnMeta("b_a", "REAL", "Beta Alpha"),
            ColumnMeta("area", "REAL", "Surface", unit="m²"),
        ),
        has_row=False,
        facts=_table_facts(
            table="dup",
            total_columns=(SimpleNamespace(column="area", components=("a_b",), verified_sum=True),),
        ),
    )
    assert _resolve_measure_column(dup_rel, "Beta Alpha", "", False)[0] is not None
    assert _resolve_measure_column(dup_rel, "Alpha / Beta", "", False) == (None, "ambiguous_measure_column")
    # Order-swapped bag match with 1 hit, empty bag/stems, total_columns fallback, and req_unit fallback.
    one_bag_rel = _Relation(
        sql_name="one_bag",
        columns=(ColumnMeta("cat_name", "REAL", "Category Name"), ColumnMeta("mass", "REAL", "Weight", unit="kg")),
        has_row=False,
    )
    assert _resolve_measure_column(one_bag_rel, "Name Category", "", False)[0] is not None
    assert _resolve_measure_column(dup_rel, "---", "", True)[0] is not None
    assert _resolve_measure_column(one_bag_rel, "---", "m²", False) == (None, "unknown_measure_column")
    unver_rel = _Relation(
        sql_name="unver",
        columns=(ColumnMeta("a_b", "REAL", "Alpha Beta"),),
        has_row=False,
        facts=_table_facts(
            table="unver",
            total_columns=(SimpleNamespace(column="a_b", components=(), verified_sum=False),),
        ),
    )
    assert _resolve_measure_column(unver_rel, "zzz_unknown", "", True) == (None, "unknown_measure_column")

    assert _resolve_entity_column(dup_rel, "Alpha / Beta") == (None, "ambiguous_entity_column")
    assert _resolve_entity_column(one_bag_rel, "Name Category")[0] is not None
    assert _resolve_entity_column(one_bag_rel, "---") == (None, "unknown_entity_column")
    uk_rel = _Relation(
        sql_name="uk",
        columns=(ColumnMeta("id_col", "TEXT", "Identifier"),),
        has_row=False,
        facts=_table_facts(table="uk", unique_key_cols=("id_col",)),
    )
    assert _resolve_entity_column(uk_rel, "item") == (None, "unknown_entity_column")
    uk_bad_rel = _Relation(
        sql_name="uk_bad",
        columns=(ColumnMeta("id_col", "TEXT", "Identifier"),),
        has_row=False,
        facts=_table_facts(table="uk_bad", unique_key_cols=("missing_uk",)),
    )
    assert _resolve_entity_column(uk_bad_rel, "item") == (None, "unknown_entity_column")

    # _numeric_col_expr_and_guards with 0 markers and 2 markers on TEXT column.
    c_txt = ColumnMeta("m_txt", "TEXT", "m_txt")
    e0, g0, _ = _numeric_col_expr_and_guards(
        c_txt,
        _table_facts(null_markers=({"column": "m_txt", "sql_type": "TEXT", "markers": [], "numeric_castable": True},)),
    )
    assert e0 == 'CAST("m_txt" AS REAL)' and g0 == ['"m_txt" IS NOT NULL', 'TRIM("m_txt") != \'\'']
    e2, g2, _ = _numeric_col_expr_and_guards(
        c_txt,
        _table_facts(
            null_markers=({"column": "m_txt", "sql_type": "TEXT", "markers": ["?", "-"], "numeric_castable": True},),
        ),
    )
    assert e2 == 'CAST("m_txt" AS REAL)' and any("NOT IN" in g for g in g2)

    # 3. GTFS missing service_id and missing route_id join.
    db_g2 = tmp_path / "gtfs_bad.sqlite"
    with closing(sqlite3.connect(db_g2)) as conn, conn:
        conn.execute('CREATE TABLE "trips" ("trip_id" TEXT)')
        conn.execute('CREATE TABLE "routes" ("route_short_name" TEXT)')
    m_tr_no_sid = TableMeta(
        name="trips", original_name="trips.txt", row_count=0,
        columns=(ColumnMeta("trip_id", "TEXT", "trip_id"),),
        locator_kind="row",
    )
    m_rt_no_rid = TableMeta(
        name="routes", original_name="routes.txt", row_count=0,
        columns=(ColumnMeta("route_short_name", "TEXT", "route_short_name"),),
        locator_kind="row",
    )
    g_fact = SimpleNamespace(
        verified=True,
        source_alias="S1", trips_table="trips", routes_table="routes",
        calendar_table="calendar", calendar_dates_table="calendar_dates",
        active_services_view="_gtfs_active", active_services_date_col="service_date",
        route_headway_view="", service_date_min=0, service_date_max=0, exception_dates=0, over_24h_cols=(),
    )
    tf_tr_rt = (_table_facts(table="trips"), _table_facts(table="routes"))
    with SqlSession([("S1", SourceSql("G", "trips.zip", "zip", db_g2, (m_tr_no_sid, m_rt_no_rid)))]) as sg_bad:
        assert compile_plan(
            Understanding((Part("COUNT", "trips", "trip"),), "count"),
            (), session=sg_bad, shape=_shape(tables=tf_tr_rt, gtfs=(g_fact,)),
        ) == (None, "missing_gtfs_service_id")

    db_g3 = tmp_path / "gtfs_norid.sqlite"
    with closing(sqlite3.connect(db_g3)) as conn, conn:
        conn.execute('CREATE TABLE "trips" ("trip_id" TEXT, "service_id" TEXT)')
        conn.execute('CREATE TABLE "routes" ("route_short_name" TEXT)')
    m_tr_sid = TableMeta(
        name="trips", original_name="trips.txt", row_count=0,
        columns=(ColumnMeta("trip_id", "TEXT", "trip_id"), ColumnMeta("service_id", "TEXT", "service_id")),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("G3", "trips.zip", "zip", db_g3, (m_tr_sid, m_rt_no_rid)))]) as sg_norid:
        assert compile_plan(
            Understanding((Part("COUNT", "trips", "trip", filters=(Filter("route_short_name", "5"),)),), "count"),
            (Binding(1, 1, (Reading("routes", "route_short_name"),),
                     (Candidate("routes", "route_short_name", "5"),), BOUND),),
            session=sg_norid, shape=_shape(tables=tf_tr_rt, gtfs=(g_fact,)),
        ) == (None, "missing_gtfs_routes_join")

    # 4. Single-wide-group table, filter guards, CHANGE/SHARE/LIST/WHICH/MULTIPART remaining branches.
    db_rem = tmp_path / "rem.sqlite"
    with closing(sqlite3.connect(db_rem)) as conn, conn:
        conn.execute(
            'CREATE TABLE "t1" ('
            '"_row" INTEGER, "_block" TEXT, "cat" TEXT, "txt_bad" TEXT, '
            '"mk_num" TEXT, "v_2020" REAL, "v_2024" REAL, "tot_v" REAL, '
            '"txt_2020" TEXT, "txt_2024" TEXT'
            ')'
        )
        conn.executemany(
            'INSERT INTO "t1" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            [
                (1, "B1", "A", "x", "10", 10.0, 20.0, 30.0, "foo", "bar"),
                (2, "B1", "Total", "y", "10", 10.0, 20.0, 30.0, "foo", "bar"),
                (3, "B2", "B", "z", "?", 5.0, 15.0, 20.0, "foo", "bar"),
            ],
        )
    m_t1 = TableMeta(
        name="t1", original_name="t1.csv", row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("cat", "TEXT", "Category"),
            ColumnMeta("txt_bad", "TEXT", "Text Bad"),
            ColumnMeta("mk_num", "TEXT", "Marked Num", unit="m²"),
            ColumnMeta("v_2020", "REAL", "V 2020", unit="m²"),
            ColumnMeta("v_2024", "REAL", "V 2024", unit="m²"),
            ColumnMeta("tot_v", "REAL", "Total V", unit="m²"),
            ColumnMeta("txt_2020", "TEXT", "Txt 2020"),
            ColumnMeta("txt_2024", "TEXT", "Txt 2024"),
        ),
        locator_kind="row",
    )
    tf_t1 = _table_facts(
        table="t1",
        row_count=3,
        unique_key_cols=("cat",),
        block_values=("B1", "B2"),
        wide_year_groups=(("v", "2020", "2024", "m²"),),
        null_markers=(
            {"column": "txt_bad", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": False},
            {"column": "mk_num", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": True},
        ),
        total_rows=(
            SimpleNamespace(column="cat", values=("Total",), group_by="_block", verified_sum=True),
            SimpleNamespace(column="cat", values=(), group_by="", verified_sum=False),
        ),
        total_columns=(
            SimpleNamespace(column="missing_tot", components=("v_2020",), verified_sum=True),
            SimpleNamespace(column="txt_bad", components=("v_2024",), verified_sum=True),
            SimpleNamespace(column="tot_v", components=("mk_num",), verified_sum=True),
        ),
        units=(
            {"column": "mk_num", "unit": "m²", "scale": "", "row_unit_map": {}},
            {"column": "tot_v", "unit": "m²", "scale": "", "row_unit_map": {}},
        ),
    )
    with SqlSession([("S1", SourceSql("SR", "t1.csv", "csv", db_rem, (m_t1,)))]) as s_rem:
        b_blk = (Binding(1, 1, ()),)
        # Single wide_year_group year_override in VALUE (line 777) + unbound TEXT filter (985-988).
        r_sw = Understanding(
            (Part("VALUE", "v", "cat", filters=(Filter("blk", "B1"), Filter("yr", "2024"), Filter("cat", "A"))),),
            "decimal",
        )
        b_sw = (Binding(1, 1, ()), Binding(1, 2, ()), Binding(1, 3, (Reading("t1", "cat"),)))
        # An unbound text value is no verified fact (review of ctdd/d4-3); bound, the plan runs.
        out_sw = run_plan_sql(r_sw, b_sw, session=s_rem, shape=_shape((tf_t1,)))
        assert out_sw.used_d4 is False and out_sw.fallback_reason == "unverified_filter_value"
        b_sw = (Binding(1, 1, ()), Binding(1, 2, ()),
                Binding(1, 3, (Reading("t1", "cat"),), (Candidate("t1", "cat", "A"),), BOUND))
        assert run_plan_sql(r_sw, b_sw, session=s_rem, shape=_shape((tf_t1,))).used_d4 is True

        # Filter error branches: unknown column (936), missing flag (942), missing col (948), non-castable (982),
        # invalid numeric period (996), invalid numeric literal (1001), included total_rows skip (1045).
        assert compile_plan(
            Understanding((Part("COUNT", "x", "cat", filters=(Filter("unk", "not_blk"),)),), "count"),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "column_unknown")
        assert compile_plan(
            Understanding((Part("COUNT", "x", "cat", filters=(Filter("cat", "A"),)),), "count"),
            (Binding(1, 1, (Reading("t1", "cat", flag="no_such_flag"),)),), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "column_unknown")
        assert compile_plan(
            Understanding((Part("COUNT", "x", "cat", filters=(Filter("cat", "A"),)),), "count"),
            (Binding(1, 1, (Reading("t1", "no_such_col"),)),), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "column_unknown")
        assert compile_plan(
            Understanding(
                (Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"), Filter("txt_bad", "5"))),), "count",
            ),
            (Binding(1, 1, ()), Binding(1, 2, (Reading("t1", "txt_bad"),))), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "non_castable_text_measure")
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "COUNT", "x", "cat",
                        filters=(Filter("blk", "B1"), Filter("v_2020", period=Period("bad", "10"))),
                    ),
                ),
                "count",
            ),
            (Binding(1, 1, ()), Binding(1, 2, (Reading("t1", "v_2020"),))), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "non_numeric_filter_value")
        assert compile_plan(
            Understanding(
                (Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"), Filter("v_2020", "bad"))),), "count",
            ),
            (Binding(1, 1, ()), Binding(1, 2, (Reading("t1", "v_2020"),))), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "non_numeric_filter_value")
        assert run_plan_sql(
            Understanding(
                (Part("SUM", "v_2020", "cat", filters=(Filter("blk", "B1"), Filter("cat", "A"))),), "decimal",
            ),
            (Binding(1, 1, ()), Binding(1, 2, (Reading("t1", "cat"),), (Candidate("t1", "cat", "A"),), BOUND)),
            session=s_rem, shape=_shape((tf_t1,)),
        ).used_d4 is True

        # LIST entity fallback (1179) & unknown entity (1181); VALUE has_sum when verified_sum already filtered (1217);
        # WHICH ent_col == m_col (1266).
        cfg_l = PlanSqlConfig(allow_list_op=True)
        assert compile_plan(
            Understanding((Part("LIST", "unknown_m", "Category", filters=(Filter("blk", "B1"),)),), "list"),
            b_blk, session=s_rem, shape=_shape((tf_t1,)), cfg=cfg_l,
        )[0] is not None
        tf_nouk = _table_facts(table="t1", block_values=("B1", "B2"))
        assert compile_plan(
            Understanding((Part("LIST", "unknown_m", "unknown_e", filters=(Filter("blk", "B1"),)),), "list"),
            b_blk, session=s_rem, shape=_shape((tf_nouk,)), cfg=cfg_l,
        ) == (None, "unknown_entity_column")
        assert run_plan_sql(
            Understanding(
                (Part("VALUE", "total v_2020", "cat", filters=(Filter("blk", "B1"), Filter("cat", "A"))),), "decimal",
            ),
            (Binding(1, 1, ()), _BOUND_CAT_A), session=s_rem, shape=_shape((tf_t1,)),
        ).used_d4 is True
        assert compile_plan(
            Understanding((Part("MAX", "v_2020", "v_2020", filters=(Filter("blk", "B1"),)),), "text"),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "unknown_entity_column")

        # Wide CHANGE unit_mismatch (1409), non-numeric wide group (1413), has_sum verified total row (1420).
        assert compile_plan(
            Understanding(
                (Part("CHANGE", "v in kg", "cat", old="2020", new="2024", filters=(Filter("blk", "B1"),)),),
                "decimal",
            ),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "unit_mismatch")
        assert run_plan_sql(
            Understanding(
                (Part("CHANGE", "total v", "cat", old="2020", new="2024", filters=(Filter("blk", "B1"),)),),
                "percentage",
            ),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ).used_d4 is True
        assert run_plan_sql(
            Understanding(
                (
                    Part(
                        "CHANGE", "total v", "cat", old="2020", new="2024",
                        filters=(Filter("blk", "B1"), Filter("cat", "A")),
                    ),
                ),
                "percentage",
            ),
            (Binding(1, 1, ()), _BOUND_CAT_A),
            session=s_rem, shape=_shape((tf_t1,)),
        ).used_d4 is True
        tf_txt_wg = _table_facts(table="t1", block_values=("B1", "B2"), wide_year_groups=(("txt", "2020", "2024", ""),))
        assert compile_plan(
            Understanding(
                (Part("CHANGE", "txt", "cat", old="2020", new="2024", filters=(Filter("blk", "B1"),)),),
                "decimal",
            ),
            b_blk, session=s_rem, shape=_shape((tf_txt_wg,)),
        ) == (None, "non_numeric_measure_column")
        tf_miss_wg = _table_facts(
            table="t1", block_values=("B1", "B2"), wide_year_groups=(("missing", "2020", "2024", ""),),
        )
        assert compile_plan(
            Understanding(
                (Part("CHANGE", "missing", "cat", old="2020", new="2024", filters=(Filter("blk", "B1"),)),),
                "decimal",
            ),
            b_blk, session=s_rem, shape=_shape((tf_miss_wg,)),
        ) == (None, "missing_year_column")

        # SHARE branches: unknown measure (1537), non-numeric total_rows share (1567), missing tot_col (1580->1577),
        # non-numeric tot_col (1584), null-marker total_columns share (1588).
        assert compile_plan(
            Understanding((Part("SHARE", "no_meas", "cat", filters=(Filter("blk", "B1"),)),), "percentage"),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "unknown_measure_column")
        assert compile_plan(
            Understanding(
                (Part("SHARE", "txt_bad", "cat", filters=(Filter("blk", "B1"), Filter("cat", "A"))),), "percentage",
            ),
            (Binding(1, 1, ()), _BOUND_CAT_A), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "non_castable_text_measure")
        assert compile_plan(
            Understanding((Part("SHARE", "v_2020", "cat", filters=(Filter("blk", "B1"),)),), "percentage"),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "ambiguous_share_denominator")
        assert compile_plan(
            Understanding((Part("SHARE", "v_2024", "cat", filters=(Filter("blk", "B1"),)),), "percentage"),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "non_castable_text_measure")
        tf_tc_mk = _table_facts(
            table="t1",
            row_count=3,
            block_values=("B1", "B2"),
            null_markers=({"column": "mk_num", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": True},),
            total_columns=(SimpleNamespace(column="tot_v", components=("mk_num",), verified_sum=True),),
        )
        assert run_plan_sql(
            Understanding(
                (Part("SHARE", "mk_num", "cat", filters=(Filter("blk", "B1"), Filter("cat", "A"))),), "percentage",
            ),
            (Binding(1, 1, ()), _BOUND_CAT_A), session=s_rem, shape=_shape((tf_tc_mk,)),
        ).used_d4 is True
        assert compile_plan(
            Understanding((Part("SHARE", "mk_num", "cat", filters=(Filter("blk", "B1"),)),), "percentage"),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        )[0] is not None

        # Multipart CTE branches: unsupported branch op (1619, 1708), branch compile err (1625, 1743, 1793),
        # non-numeric VALUE branch (1641), VALUE branch with has_sum & null_marker (1647-1652),
        # literal side error (1755, 1761), empty ref & unresolved multipart operands (1678->1685, 1789),
        # terminal VALUE with depends_on (1814).
        assert compile_plan(
            Understanding(
                (
                    Part("SHARE", "mk_num", "cat", filters=(Filter("blk", "B1"),)),
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"),)),
                ),
                "decimal",
            ),
            (Binding(1, 1, ()), Binding(2, 1, ())), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "unsupported_cte_branch_op")
        assert compile_plan(
            Understanding(
                (
                    Part("VALUE", "no_such", "cat", filters=(Filter("blk", "B1"),)),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", "=", "5"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "unknown_measure_column")
        assert compile_plan(
            Understanding(
                (
                    Part("VALUE", "txt_bad", "cat", filters=(Filter("blk", "B1"), Filter("cat", "A"))),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", "=", "5"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, ()), _BOUND_CAT_A), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "non_castable_text_measure")
        assert compile_plan(
            Understanding(
                (
                    Part("VALUE", "cat", "cat", filters=(Filter("blk", "B1"), Filter("cat", "A"))),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", "=", "5"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, ()), _BOUND_CAT_A), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "non_numeric_measure_column")
        assert run_plan_sql(
            Understanding(
                (
                    Part("VALUE", "total mk_num", "cat", filters=(Filter("blk", "B1"),)),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", "=", "10 m²"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ).used_d4 is True
        assert run_plan_sql(
            Understanding(
                (
                    Part("VALUE", "total mk_num", "cat", filters=(Filter("blk", "B1"), Filter("cat", "A"))),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", ">", "0"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, ()), _BOUND_CAT_A),
            session=s_rem, shape=_shape((tf_t1,)),
        ).used_d4 is True
        assert compile_plan(
            Understanding(
                (
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"),)),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", "=", "not_a_num"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            b_blk, session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "non_numeric_filter_value")
        assert compile_plan(
            Understanding(
                (
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"),)),
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B2"),)),
                    Part("CHANGE", "x", "cat", old="", new="", depends_on=(1,)),
                ),
                "percentage",
            ),
            (Binding(1, 1, ()), Binding(2, 1, ())), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "unresolved_multipart_operands")
        assert compile_plan(
            Understanding(
                (
                    Part("VALUE", "no_such", "cat", filters=(Filter("blk", "B1"),)),
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B2"),)),
                    Part("SHARE", "x", "cat", part="(1)", whole="(2)", depends_on=(1, 2)),
                ),
                "percentage",
            ),
            (Binding(1, 1, ()), Binding(2, 1, ())), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "unknown_measure_column")
        assert compile_plan(
            Understanding(
                (
                    Part("COUNT", "x", "cat", filters=(Filter("blk", "B1"),)),
                    Part("VALUE", "v_2020", "cat", depends_on=(1,), filters=(Filter("blk", "B1"),)),
                ),
                "decimal",
            ),
            (Binding(1, 1, ()), Binding(2, 1, ())), session=s_rem, shape=_shape((tf_t1,)),
        ) == (None, "unsupported_multipart_dag")

    # 5. Long-table two-period CHANGE branches: linfo resolution (1449, 1465), measure/unit/type/period/date errors.
    db_lt = tmp_path / "long_t.sqlite"
    with closing(sqlite3.connect(db_lt)) as conn, conn:
        conn.execute('CREATE TABLE "lt" ("_row" INTEGER, "cat" TEXT, "dt" TEXT, "val" TEXT, "txt" TEXT)')
        conn.executemany(
            'INSERT INTO "lt" VALUES (?, ?, ?, ?, ?)',
            [
                (1, "Total", "2020-01-01", "10", "a"),
                (2, "Total", "2024-01-01", "25", "b"),
            ],
        )
    m_lt = TableMeta(
        name="lt", original_name="lt.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("cat", "TEXT", "cat"),
            ColumnMeta("dt", "TEXT", "dt", unit="iso_date_ymd"),
            ColumnMeta("val", "TEXT", "val", unit="m²"),
            ColumnMeta("txt", "TEXT", "txt"),
        ),
        locator_kind="row",
    )
    tf_lt = _table_facts(
        table="lt",
        row_count=2,
        date_formats=({"column": "dt", "pattern": "ISO_DATE"},),
        null_markers=({"column": "val", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": True},),
        total_rows=(SimpleNamespace(column="cat", values=("Total",), group_by="dt", verified_sum=True),),
        units=({"column": "val", "unit": "m²", "scale": "", "row_unit_map": {}},),
    )
    with SqlSession([("S1", SourceSql("SL", "lt.csv", "csv", db_lt, (m_lt,)))]) as s_lt:
        assert compile_plan(
            Understanding((Part("CHANGE", "unknown_m", "cat", old="2020", new="2024"),), "percentage"),
            (), session=s_lt, shape=_shape((tf_lt,)),
        ) == (None, "unknown_measure_column")
        assert compile_plan(
            Understanding((Part("CHANGE", "val in kg", "cat", old="2020", new="2024"),), "percentage"),
            (), session=s_lt, shape=_shape((tf_lt,)),
        ) == (None, "unit_mismatch")
        assert compile_plan(
            Understanding((Part("CHANGE", "txt", "cat", old="2020", new="2024"),), "percentage"),
            (), session=s_lt, shape=_shape((tf_lt,)),
        ) == (None, "non_numeric_measure_column")
        assert compile_plan(
            Understanding((Part("CHANGE", "val", "cat", old="bad-date", new="2024"),), "percentage"),
            (), session=s_lt, shape=_shape((tf_lt,)),
        ) == (None, "unparsed_date_filter")
        # Year-range `2020`/`2024` on daily `dt` is non-eq (`unverified_total_row`), exact `dt` pins succeed:
        assert compile_plan(
            Understanding((Part("CHANGE", "total val", "cat", old="2020", new="2024"),), "percentage"),
            (), session=s_lt, shape=_shape((tf_lt,)),
        ) == (None, "unverified_total_row")
        out_lt = run_plan_sql(
            Understanding(
                (Part("CHANGE", "total val", "cat", old="2020-01-01", new="2024-01-01"),), "percentage",
            ),
            (), session=s_lt, shape=_shape((tf_lt,)),
        )
        assert out_lt.used_d4 is True and out_lt.execution is not None
        assert out_lt.execution.values["pct_diff"] == 150.0
        assert run_plan_sql(
            Understanding(
                (Part("CHANGE", "total val", "cat", old="2020", new="2024", filters=(Filter("cat", "Total"),)),),
                "percentage",
            ),
            (Binding(1, 1, (Reading("lt", "cat"),), (Candidate("lt", "cat", "Total"),), BOUND),),
            session=s_lt, shape=_shape((tf_lt,)),
        ).used_d4 is True

        # Long-table session metadata resolution: unrelated measure MUST fail closed, linked measure succeeds!
        s_lt._long_tables = {"lt": SimpleNamespace(value_cols=("val",), key_col="dt")}  # type: ignore[assignment]
        assert compile_plan(
            Understanding(
                (Part("CHANGE", "total unknown_series", "cat", old="2020-01-01", new="2024-01-01"),), "percentage",
            ),
            (), session=s_lt, shape=_shape((tf_lt,)),
        ) == (None, "unknown_measure_column")
        assert run_plan_sql(
            Understanding(
                (Part("CHANGE", "total val", "cat", old="2020-01-01", new="2024-01-01"),), "percentage",
            ),
            (), session=s_lt, shape=_shape((tf_lt,)),
        ).used_d4 is True

    m_lt_nodt = TableMeta(
        name="lt", original_name="lt.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("cat", "TEXT", "cat"),
            ColumnMeta("val", "REAL", "val"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SL2", "lt.csv", "csv", db_lt, (m_lt_nodt,)))]) as s_nodt:
        assert compile_plan(
            Understanding((Part("CHANGE", "val", "cat", old="2020", new="2024"),), "percentage"),
            (), session=s_nodt, shape=_shape((_table_facts(table="lt", row_count=2),)),
        ) == (None, "ambiguous_change_period_column")


# ---------------------------------------------------------------------------
# Adversarial Review Fixes (1..8 + classify_question_type consistency)
# ---------------------------------------------------------------------------


def test_fix1_gtfs_numeric_sanitization_and_post_scale_overflow(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.plan_sql import _parse_numeric_filter_value
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1a. Post-scaling overflow in _parse_numeric_filter_value ("1e308 TJ" -> J overflows float64).
    assert _parse_numeric_filter_value("1e308 TJ", "J", LEXICON) == (None, "numeric_overflow")

    # 1b. Unsanitized flt.value on GTFS non-TEXT column must fail closed instead of splicing SQL.
    db_g = tmp_path / "gtfs_inj.sqlite"
    with closing(sqlite3.connect(db_g)) as conn, conn:
        conn.execute('CREATE TABLE "trips" ("_row" INTEGER, "trip_id" TEXT, "service_id" TEXT, "direction_id" INTEGER)')
        conn.execute('INSERT INTO "trips" VALUES (1, \'T1\', \'S1\', 0), (2, \'T2\', \'S1\', 1)')
    m_tr = TableMeta(
        name="trips", original_name="trips.txt", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("trip_id", "TEXT", "trip_id"),
            ColumnMeta("service_id", "TEXT", "service_id"),
            ColumnMeta("direction_id", "INTEGER", "direction_id"),
        ),
        locator_kind="row",
    )
    g1 = SimpleNamespace(
        verified=True,
        calendar_table="calendar", calendar_dates_table="calendar_dates",
        range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=0,
        active_services_view="gtfs_active_services", active_services_date_col="service_date",
        trips_view="", trips_has_route_short_name=False, direction_values=(),
    )
    tf_tr_only = (_table_facts(table="trips"),)
    with SqlSession([("S1", SourceSql("G", "trips.zip", "gtfs", db_g, (m_tr,)))]) as s_gtfs:
        for raw_bad in ("0 OR 1=1", "0,1"):
            r_inj = Understanding(
                (Part("COUNT", "trips", "trip", filters=(Filter("direction_id", raw_bad),)),), "count",
            )
            b_inj = (Binding(1, 1, (Reading("trips", "direction_id"),)),)
            assert compile_plan(
                r_inj, b_inj, session=s_gtfs, shape=_shape(tables=tf_tr_only, gtfs=(g1,)),
            ) == (None, "non_numeric_filter_value")
        r_btw = Understanding(
            (Part("COUNT", "trips", "trip", filters=(Filter("direction_id", "0", comparator="between"),)),), "count",
        )
        assert compile_plan(
            r_btw, (Binding(1, 1, (Reading("trips", "direction_id"),)),),
            session=s_gtfs, shape=_shape(tables=tf_tr_only, gtfs=(g1,)),
        ) == (None, "missing_between_bounds")

        # 1c. Post-scaling overflow in execute_compiled_plan (scalar, which, change).
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT 1e308 AS val", question_type="scalar", answer_type="decimal",
                op="SUM", unit_scale=1e10,
            ),
            s_gtfs,
        ) == (None, "numeric_overflow")
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT 'A' AS entity, 1e308 AS val", question_type="which", answer_type="text",
                op="MAX", unit_scale=1e10,
            ),
            s_gtfs,
        ) == (None, "numeric_overflow")
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT 1.0 AS v_start, 1e308 AS v_end", question_type="change", answer_type="percentage",
                op="CHANGE", unit_scale=1e10,
            ),
            s_gtfs,
        ) == (None, "numeric_overflow")


def test_fix2_binding_reading_candidate_mismatch_and_exact_index_lookup(tmp_path) -> None:
    csv_parks = (
        b"park_id,type,category\n"
        b"P1,Urban,Residential\n"
        b"P2,Forest,Commercial\n"
    )
    tf = _table_facts(table="parks", row_count=2, row_is="1 row per park", unique_key_cols=("park_id",))
    with _make_session_db(tmp_path, {"parks.csv": csv_parks}) as session:
        # 2a. Reading points to parks.type while Candidate points to parks.category -> must fail closed!
        r_mis = Understanding(
            (Part("COUNT", "parks", "park", filters=(Filter("type", "Residential"),)),), "count",
        )
        b_mis = (
            Binding(
                1, 1,
                readings=(Reading("parks", "type"),),
                values=(Candidate("parks", "category", "Residential"),),
                value_status=BOUND,
            ),
        )
        assert check_plan_eligibility(r_mis, b_mis) == "binding_column_value_mismatch"
        assert compile_plan(r_mis, b_mis, session=session, shape=_shape((tf,))) == (
            None, "binding_column_value_mismatch",
        )

        # 2b. Shuffled binding order (filter 2 listed before filter 1) must match exact (part, filter) index!
        r_ord = Understanding(
            (
                Part(
                    "COUNT", "parks", "park",
                    filters=(Filter("type", "Urban"), Filter("category", "Residential")),
                ),
            ),
            "count",
        )
        b_shuffled = (
            Binding(1, 2, (Reading("parks", "category"),), (Candidate("parks", "category", "Residential"),), BOUND),
            Binding(1, 1, (Reading("parks", "type"),), (Candidate("parks", "type", "Urban"),), BOUND),
        )
        out_ord = run_plan_sql(r_ord, b_shuffled, session=session, shape=_shape((tf,)))
        assert out_ord.used_d4 is True and out_ord.execution is not None
        assert out_ord.execution.values["count"] == 1


def test_fix3_text_inequality_between_float_sentinels_blank_cast_and_value_markers(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_t = tmp_path / "txt_sent.sqlite"
    with closing(sqlite3.connect(db_t)) as conn, conn:
        conn.execute(
            'CREATE TABLE "obs" ("_row" INTEGER, "id" TEXT, "raw_txt" TEXT, "cast_txt" TEXT, "temp_c" REAL)'
        )
        conn.executemany(
            'INSERT INTO "obs" VALUES (?, ?, ?, ?, ?)',
            [
                (1, "R1", "9", "10.0", -999.5),
                (2, "R2", "10", "   ", 20.0),
                (3, "R3", "?", "?", 30.0),
            ],
        )
    meta_t = TableMeta(
        name="obs", original_name="obs.csv", row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("raw_txt", "TEXT", "Raw Text"),
            ColumnMeta("cast_txt", "TEXT", "Cast Text"),
            ColumnMeta("temp_c", "REAL", "Temp C"),
        ),
        locator_kind="row",
    )
    tf_t = _table_facts(
        table="obs",
        row_count=3,
        row_is="1 row per id",
        unique_key_cols=("id",),
        null_markers=(
            {"column": "raw_txt", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": False},
            {"column": "cast_txt", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": True},
            {"column": "temp_c", "sql_type": "REAL", "markers": ["-999.5"], "numeric_castable": True},
        ),
    )
    tf_plain = _table_facts(table="obs", row_count=3, row_is="1 row per id", unique_key_cols=("id",))
    with SqlSession([("S1", SourceSql("SO", "obs.csv", "csv", db_t, (meta_t,)))]) as s_obs:
        # 3a. Uncast TEXT inequality ('9' > '10' in ASCII) must fail closed!
        assert compile_plan(
            Understanding((Part("COUNT", "obs", "id", filters=(Filter("raw_txt", "10", comparator=">"),)),), "count"),
            (Binding(1, 1, (Reading("obs", "raw_txt"),)),),
            session=s_obs, shape=_shape((tf_plain,)),
        ) == (None, "non_numeric_text_comparison")

        # 3b. Single-value comparator="between" without Period must fail closed instead of "BETWEEN x AND "!
        assert compile_plan(
            Understanding(
                (Part("COUNT", "obs", "id", filters=(Filter("temp_c", "10", comparator="between"),)),), "count",
            ),
            (Binding(1, 1, (Reading("obs", "temp_c"),)),),
            session=s_obs, shape=_shape((tf_t,)),
        ) == (None, "missing_between_bounds")

        # 3c-1. Float sentinel -999.5 preserved losslessly (MIN is 20.0) and TRIM(cast_txt) != '' excludes blanks!
        out_min_sent = run_plan_sql(
            Understanding((Part("MIN", "temp_c", "id"),), "decimal"),
            (), session=s_obs, shape=_shape((tf_t,)),
        )
        assert out_min_sent.used_d4 is True and out_min_sent.execution is not None
        assert out_min_sent.execution.values["value"] == pytest.approx(20.0)

        out_avg_cast = run_plan_sql(
            Understanding((Part("AVG", "cast_txt", "id"),), "decimal"),
            (), session=s_obs, shape=_shape((tf_t,)),
        )
        assert out_avg_cast.used_d4 is True and out_avg_cast.execution is not None
        # Row 1 has "10.0", Row 2 has "   " (excluded!), Row 3 has "?" (excluded!) -> AVG == 10.0, NOT 5.0!
        assert out_avg_cast.execution.values["value"] == pytest.approx(10.0)

        # 3c-2. VALUE returning '?' text marker or -999.5 numeric sentinel must fail closed with "null_result"!
        out_v_q = run_plan_sql(
            Understanding((Part("VALUE", "raw_txt", "id", filters=(Filter("id", "R3"),)),), "text"),
            (Binding(1, 1, (Reading("obs", "id"),), (Candidate("obs", "id", "R3"),), BOUND),),
            session=s_obs, shape=_shape((tf_t,)),
        )
        assert (out_v_q.used_d4, out_v_q.fallback_reason) == (False, "null_result")

        out_v_s = run_plan_sql(
            Understanding((Part("VALUE", "temp_c", "id", filters=(Filter("id", "R1"),)),), "decimal"),
            (Binding(1, 1, (Reading("obs", "id"),), (Candidate("obs", "id", "R1"),), BOUND),),
            session=s_obs, shape=_shape((tf_t,)),
        )
        assert (out_v_s.used_d4, out_v_s.fallback_reason) == (False, "null_result")


def test_fix4_unverified_text_dates_open_period_comparators_and_unpadded_dmy(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_d = tmp_path / "dates_adv.sqlite"
    with closing(sqlite3.connect(db_d)) as conn, conn:
        conn.execute(
            'CREATE TABLE "ev" ('
            '"_row" INTEGER, "id" TEXT, "unver_dt" TEXT, "iso_dt" TEXT, "dmy_dt" TEXT, "mix_pad" TEXT'
            ')'
        )
        conn.executemany(
            'INSERT INTO "ev" VALUES (?, ?, ?, ?, ?, ?)',
            [
                (1, "E1", "15/03/2023", "2023-03-15", "5/4/2023 08:30:00", "10/05/2026"),
                (2, "E2", "02/05/2025", "2025-05-02", "12/05/2025 09:00:00", "5/6/2026"),
            ],
        )
    meta_d = TableMeta(
        name="ev", original_name="ev.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("unver_dt", "TEXT", "Opened Date"),
            ColumnMeta("iso_dt", "TEXT", "ISO Date"),
            ColumnMeta("dmy_dt", "TEXT", "DMY Datetime"),
            ColumnMeta("mix_pad", "TEXT", "Mixed Pad"),
        ),
        locator_kind="row",
    )
    tf_d = _table_facts(
        table="ev",
        row_count=2,
        row_is="1 row per id",
        unique_key_cols=("id",),
        date_formats=(
            {"column": "iso_dt", "sql_type": "TEXT", "pattern": "ISO_DATE", "iso_column": "", "sec_column": ""},
            {"column": "dmy_dt", "sql_type": "TEXT", "pattern": "DMY_DATETIME", "iso_column": "", "sec_column": ""},
            {
                "column": "mix_pad", "sql_type": "TEXT", "pattern": "DMY_SLASH_PAD",
                "sample": "5/6/2026", "iso_column": "", "sec_column": "",
            },
        ),
    )
    with SqlSession([("S1", SourceSql("SD", "ev.csv", "csv", db_d, (meta_d,)))]) as s_ev:
        # 4a. Unverified TEXT column (not in date_formats / ISO_DATE_UNITS / _iso) must NOT run ASCII >=!
        assert compile_plan(
            Understanding(
                (Part("COUNT", "ev", "id", filters=(Filter("unver_dt", "2024-01-01", comparator=">="),)),), "count",
            ),
            (Binding(1, 1, (Reading("ev", "unver_dt"),)),),
            session=s_ev, shape=_shape((tf_d,)),
        ) == (None, "unverified_date_format")

        # 4b. Open comparator ">=" on single-point Period("2024-01-01", "2024-01-01") must preserve ">=", NOT BETWEEN!
        out_ge = run_plan_sql(
            Understanding(
                (
                    Part(
                        "COUNT", "ev", "id",
                        filters=(Filter("iso_dt", period=Period("2024-01-01", "2024-01-01"), comparator=">="),),
                    ),
                ),
                "count",
            ),
            (Binding(1, 1, (Reading("ev", "iso_dt"),)),),
            session=s_ev, shape=_shape((tf_d,)),
        )
        assert out_ge.used_d4 is True and out_ge.execution is not None
        assert out_ge.execution.values["count"] == 1

        # Inverted Period d_start > d_end fails closed!
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "COUNT", "ev", "id",
                        filters=(Filter("iso_dt", period=Period("2025-06-01", "2024-01-01"), comparator="between"),),
                    ),
                ),
                "count",
            ),
            (Binding(1, 1, (Reading("ev", "iso_dt"),)),),
            session=s_ev, shape=_shape((tf_d,)),
        ) == (None, "invalid_date_range")

        # 4c. DMY_DATETIME without _iso AND DMY_SLASH_PAD containing unpadded '5/6/2026' fail closed!
        assert compile_plan(
            Understanding((Part("COUNT", "ev", "id", filters=(Filter("dmy_dt", "2025-05-12"),)),), "count"),
            (Binding(1, 1, (Reading("ev", "dmy_dt"),)),),
            session=s_ev, shape=_shape((tf_d,)),
        ) == (None, "unsupported_date_format")
        assert compile_plan(
            Understanding((Part("COUNT", "ev", "id", filters=(Filter("mix_pad", "2026-06-05"),)),), "count"),
            (Binding(1, 1, (Reading("ev", "mix_pad"),)),),
            session=s_ev, shape=_shape((tf_d,)),
        ) == (None, "unverified_date_format")


def test_fix5_summary_row_inequality_suppressed_markers_truncated_shape_and_block_inference(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_s = tmp_path / "sum_adv.sqlite"
    with closing(sqlite3.connect(db_s)) as conn, conn:
        conn.execute(
            'CREATE TABLE "stat" ('
            '"_row" INTEGER, "_block" TEXT, "yr_lbl" TEXT, "reg" TEXT, "sec" TEXT, "val" REAL, "supp" REAL'
            ')'
        )
        conn.executemany(
            'INSERT INTO "stat" VALUES (?, ?, ?, ?, ?, ?, ?)',
            [
                (1, "North", "2020-01-01", "R1", "S1", 10.0, 10.0),
                (2, "North", "2021-01-01", "R1", "S2", 20.0, None),
                (3, "North", "Total", "R1", "S1", 30.0, 10.0),
                (4, "North", "2021-01-01", "All", "All", 99.0, 10.0),
                (5, "South", "2021-01-01", "R1", "S1", 5.0, 5.0),
            ],
        )
    meta_s = TableMeta(
        name="stat", original_name="stat.csv", row_count=5,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("yr_lbl", "TEXT", "Year Label"),
            ColumnMeta("reg", "TEXT", "Region"),
            ColumnMeta("sec", "TEXT", "Sector"),
            ColumnMeta("val", "REAL", "Val"),
            ColumnMeta("supp", "REAL", "Suppressed"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SS", "stat.csv", "csv", db_s, (meta_s,)))]) as s_st:
        # 5a-1. Summary row 'Total' on ISO-date-formatted yr_lbl with '>=' ('Total' >= '2020-01-01' in ASCII!):
        # Note: if yr_lbl has a 'Total' row, SQLite GLOB or _exclude_total_rows_clauses must exclude 'Total'!
        tf_yr = _table_facts(
            table="stat",
            row_count=5,
            row_is="1 row per yr_lbl",
            date_formats=({"column": "yr_lbl", "sql_type": "TEXT", "pattern": "ISO_DATE", "iso_column": ""},),
            total_rows=(SimpleNamespace(column="yr_lbl", values=("Total",), group_by="", verified_sum=True),),
            null_markers=({"column": "supp", "sql_type": "REAL", "markers": ["[c]"], "from_markers_table": True},),
        )
        b_n_yr = (
            Binding(1, 1, (Reading("stat", "_block"),), (Candidate("stat", "_block", "North"),), BOUND),
            Binding(1, 2, (Reading("stat", "yr_lbl"),)),
            Binding(1, 3, (Reading("stat", "reg"),), (Candidate("stat", "reg", "R1"),), BOUND),
        )
        out_sum_yr = run_plan_sql(
            Understanding(
                (
                    Part(
                        "SUM", "val", "yr_lbl",
                        filters=(
                            Filter("_block", "North"),
                            Filter("yr_lbl", "2020-01-01", comparator=">="),
                            Filter("reg", "R1"),
                        ),
                    ),
                ),
                "decimal",
            ),
            b_n_yr, session=s_st, shape=_shape((tf_yr,)),
        )
        assert out_sum_yr.used_d4 is True and out_sum_yr.execution is not None
        # Rows 1 (10.0) + 2 (20.0) = 30.0 — row 3 ('Total' = 30.0) MUST NOT be double-counted to 60.0!
        assert out_sum_yr.execution.values["value"] == pytest.approx(30.0)

        # 5a-2. Multi-dimension verified total_rows ('reg'='All' AND 'sec'='All') both pinned on VALUE("total val")!
        tf_2d = _table_facts(
            table="stat",
            row_count=5,
            block_values=("North", "South"),
            total_rows=(
                SimpleNamespace(column="reg", values=("All",), group_by="_block", verified_sum=True),
                SimpleNamespace(column="sec", values=("All",), group_by="_block", verified_sum=True),
            ),
        )
        out_2d = run_plan_sql(
            Understanding((Part("VALUE", "total val", "reg", filters=(Filter("_block", "North"),)),), "decimal"),
            (Binding(1, 1, (Reading("stat", "_block"),), (Candidate("stat", "_block", "North"),), BOUND),),
            session=s_st, shape=_shape((tf_2d,)),
        )
        assert out_2d.used_d4 is True and out_2d.execution is not None
        assert out_2d.execution.values["value"] == pytest.approx(99.0)

        # 5b-1. Aggregating over from_markers_table=True ('[c]' suppressed cells) fails closed!
        assert compile_plan(
            Understanding((Part("SUM", "supp", "yr_lbl", filters=(Filter("_block", "North"),)),), "decimal"),
            (Binding(1, 1, (Reading("stat", "_block"),), (Candidate("stat", "_block", "North"),), BOUND),),
            session=s_st, shape=_shape((tf_yr,)),
        ) == (None, "suppressed_markers")

        # 5b-2. Aggregating over unpinned verified_sum=False summary row fails closed!
        tf_unv = _table_facts(
            table="stat",
            row_count=5,
            row_is="1 row per reg",
            total_rows=(SimpleNamespace(column="reg", values=("All",), group_by="", verified_sum=False),),
        )
        assert compile_plan(
            Understanding((Part("SUM", "val", "reg", filters=(Filter("_block", "North"),)),), "decimal"),
            (Binding(1, 1, (Reading("stat", "_block"),), (Candidate("stat", "_block", "North"),), BOUND),),
            session=s_st, shape=_shape((tf_unv,)),
        ) == (None, "unverified_total_row")

        # 5c. shape.truncated=True when rel.facts is None fails closed!
        assert compile_plan(
            Understanding((Part("SUM", "val", "reg"),), "decimal"),
            (), session=s_st, shape=_shape(tables=(), truncated=True),
        ) == (None, "truncated_shape_facts")

        # 5d. _infer_unique_block must NOT infer _block from numeric '>' or EXCLUDE filters!
        assert compile_plan(
            Understanding((Part("SUM", "val", "reg", filters=(Filter("val", "50", comparator=">"),)),), "decimal"),
            (Binding(1, 1, (Reading("stat", "val"),)),),
            session=s_st, shape=_shape((tf_2d,)),
        ) == (None, "ambiguous_block")
        assert compile_plan(
            Understanding(
                (Part("SUM", "val", "reg", filters=(Filter("sec", "S1", polarity=EXCLUDE),)),), "decimal",
            ),
            (Binding(1, 1, (Reading("stat", "sec"),), (Candidate("stat", "sec", "S1"),), BOUND),),
            session=s_st, shape=_shape((tf_2d,)),
        ) == (None, "ambiguous_block")


def test_fix6_unit_conversion_in_compare_share_change_pair_01_scale_and_negative_change(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_u = tmp_path / "units_adv.sqlite"
    with closing(sqlite3.connect(db_u)) as conn, conn:
        conn.execute(
            'CREATE TABLE "u" ('
            '"_row" INTEGER, "id" TEXT, "small_m2" REAL, "big_ha" REAL, "mass_kg" REAL, '
            '"rate_01" REAL, "net_2020" REAL, "net_2024" REAL'
            ')'
        )
        conn.execute('INSERT INTO "u" VALUES (1, \'U1\', 500.0, 2.0, 10.0, 0.25, -10.0, 10.0)')
    meta_u = TableMeta(
        name="u", original_name="u.csv", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("small_m2", "REAL", "Small Area", unit="m²"),
            ColumnMeta("big_ha", "REAL", "Big Area", unit="ha"),
            ColumnMeta("mass_kg", "REAL", "Mass", unit="kg"),
            ColumnMeta("rate_01", "REAL", "Rate", unit="%"),
            ColumnMeta("net_2020", "REAL", "Net 2020"),
            ColumnMeta("net_2024", "REAL", "Net 2024"),
        ),
        locator_kind="row",
    )
    tf_u = _table_facts(
        table="u",
        row_count=1,
        row_is="1 row per id",
        unique_key_cols=("id",),
        wide_year_groups=(("net", "2020", "2024", ""),),
        units=(
            {"column": "small_m2", "unit": "m²", "scale": "", "row_unit_map": {}},
            {"column": "big_ha", "unit": "ha", "scale": "", "row_unit_map": {}},
            {"column": "mass_kg", "unit": "kg", "scale": "", "row_unit_map": {}},
            {"column": "rate_01", "unit": "%", "scale": "0_1", "row_unit_map": {}},
        ),
    )
    with SqlSession([("S1", SourceSql("SU", "u.csv", "csv", db_u, (meta_u,)))]) as s_u:
        # 6a. COMPARE 500 m² vs 2 ha (= 20,000 m²) -> verdict MUST be False ("No"), NOT 500 > 2 ("Yes")!
        out_cmp = run_plan_sql(
            Understanding(
                (
                    Part("VALUE", "small_m2", "id", filters=(Filter("id", "U1"),)),
                    Part("VALUE", "big_ha", "id", filters=(Filter("id", "U1"),)),
                    Part("COMPARE", "area", "id", compare=Compare("(1)", ">", "(2)"), depends_on=(1, 2)),
                ),
                "yes_no",
            ),
            (
                Binding(1, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),
                Binding(2, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),
            ),
            session=s_u, shape=_shape((tf_u,)),
        )
        assert out_cmp.used_d4 is True and out_cmp.execution is not None
        assert out_cmp.execution.values["verdict"] is False

        # 6b. SHARE 500 m² of 2 ha (= 20,000 m²) -> 2.5%, NOT (500 / 2) * 100 = 25,000%!
        out_sh = run_plan_sql(
            Understanding(
                (
                    Part("VALUE", "small_m2", "id", filters=(Filter("id", "U1"),)),
                    Part("VALUE", "big_ha", "id", filters=(Filter("id", "U1"),)),
                    Part("SHARE", "area", "id", part="(1)", whole="(2)", depends_on=(1, 2)),
                ),
                "percentage",
                decimals=2,
            ),
            (
                Binding(1, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),
                Binding(2, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),
            ),
            session=s_u, shape=_shape((tf_u,)),
        )
        assert out_sh.used_d4 is True and out_sh.execution is not None
        assert out_sh.execution.values["share_pct"] == pytest.approx(2.5)

        # Incompatible units (m² vs unitless COUNT, or m² vs bare non-zero literal "500") -> fail closed!
        assert compile_plan(
            Understanding(
                (
                    Part("VALUE", "small_m2", "id", filters=(Filter("id", "U1"),)),
                    Part("COUNT", "u", "id"),
                    Part("COMPARE", "x", "id", compare=Compare("(1)", ">", "(2)"), depends_on=(1, 2)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),),
            session=s_u, shape=_shape((tf_u,)),
        ) == (None, "incompatible_units")
        assert compile_plan(
            Understanding(
                (
                    Part("VALUE", "small_m2", "id", filters=(Filter("id", "U1"),)),
                    Part("COMPARE", "x", "id", compare=Compare("(1)", ">", "500"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),),
            session=s_u, shape=_shape((tf_u,)),
        ) == (None, "incompatible_units")

        # 6c. Tight "20%" without space + 0_1 scale (0.25 -> 25%) -> 25% > 20% == True, and per-part PAIR units!
        out_pct = run_plan_sql(
            Understanding(
                (
                    Part("VALUE", "rate_01", "id", filters=(Filter("id", "U1"),)),
                    Part("COMPARE", "rate_01", "id", compare=Compare("(1)", ">", "20%"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (Binding(1, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),),
            session=s_u, shape=_shape((tf_u,)),
        )
        assert out_pct.used_d4 is True and out_pct.execution is not None
        assert out_pct.execution.values["verdict"] is True

        out_pair = run_plan_sql(
            Understanding(
                (
                    Part("VALUE", "big_ha", "id", filters=(Filter("id", "U1"),)),
                    Part("COUNT", "u", "id"),
                ),
                "decimal",
                decimals=1,
            ),
            (Binding(1, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),),
            session=s_u, shape=_shape((tf_u,)),
        )
        assert out_pair.used_d4 is True and out_pair.execution is not None
        assert "val_1 = 2.0 ha" in out_pair.execution.facts_text
        assert "val_2 = 1.0 ha" not in out_pair.execution.facts_text

        # 6d. Negative v_start (-10 -> +10) in CHANGE must fail closed with "negative_base_change"!
        out_neg = run_plan_sql(
            Understanding(
                (Part("CHANGE", "net", "id", old="2020", new="2024", filters=(Filter("id", "U1"),)),),
                "percentage",
            ),
            (Binding(1, 1, (Reading("u", "id"),), (Candidate("u", "id", "U1"),), BOUND),),
            session=s_u, shape=_shape((tf_u,)),
        )
        assert (out_neg.used_d4, out_neg.fallback_reason) == (False, "negative_base_change")


def test_fix7_count_grain_verification_and_source_scoped_relation_lookup(tmp_path) -> None:
    csv_parks = b"park_id,district,benches_count\nP1,Centar,15\nP2,Centar,25\n"
    csv_depts = b"dept_id,city\nD1,Skopje\n"
    csv_emps = b"emp_id,dept_id,emp_name\nE1,D1,Ana\nE2,D1,Bojan\n"

    tf_parks = _table_facts(
        table="parks", row_count=2, row_is="1 row per park", unique_key_cols=("park_id",), many_to_one_keys=(),
    )
    tf_depts = _table_facts(table="depts", row_count=1, row_is="1 row per dept_id", unique_key_cols=("dept_id",))
    tf_emps = _table_facts(table="emps", row_count=2, row_is="1 row per emp_id", unique_key_cols=("emp_id",))

    with _make_session_db(
        tmp_path, {"parks.csv": csv_parks, "depts.csv": csv_depts, "emps.csv": csv_emps},
    ) as session:
        # 7a. Counting "bench" on 1-row-per-park table (many_to_one_keys=()) must fail closed, NOT COUNT(*)!
        assert compile_plan(
            Understanding(
                (Part("COUNT", "benches", "bench", table="parks", filters=(Filter("district", "Centar"),)),),
                "count",
            ),
            (Binding(1, 1, (Reading("parks", "district"),), (Candidate("parks", "district", "Centar"),), BOUND),),
            session=session, shape=_shape((tf_parks, tf_depts, tf_emps)),
        ) == (None, "unknown_count_grain")

        # 7b. Filter bound to depts.city while counting emps -> must fail closed!
        assert compile_plan(
            Understanding((Part("COUNT", "employees", "emp", filters=(Filter("city", "Skopje"),)),), "count"),
            (Binding(1, 1, (Reading("depts", "city"),), (Candidate("depts", "city", "Skopje"),), BOUND),),
            session=session, shape=_shape((tf_parks, tf_depts, tf_emps)),
        )[0] is None

        # 7c. part.source="S3" while filter bound to table in "S1" -> must fail closed ("unknown_table")!
        assert compile_plan(
            Understanding(
                (Part("COUNT", "parks", "park", source="S3", filters=(Filter("district", "Centar"),)),), "count",
            ),
            (Binding(1, 1, (Reading("parks", "district"),), (Candidate("parks", "district", "Centar"),), BOUND),),
            session=session, shape=_shape((tf_parks, tf_depts, tf_emps)),
        ) == (None, "unknown_table")


def test_fix8_exact_first_column_match_single_letter_labels_strict_stems_and_qtype_consistency(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_c = tmp_path / "cols_adv.sqlite"
    with closing(sqlite3.connect(db_c)) as conn, conn:
        conn.execute(
            'CREATE TABLE "wx" ('
            '"_row" INTEGER, "id" TEXT, "temp" REAL, "mean_temp" REAL, '
            '"category" REAL, "category_g" REAL, "canopy_area_m2" REAL, "area_m2" REAL'
            ')'
        )
        conn.execute('INSERT INTO "wx" VALUES (1, \'W1\', 10.0, 22.5, 1.0, 99.0, 40000.0, 80000.0)')
    meta_c = TableMeta(
        name="wx", original_name="wx.csv", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("temp", "REAL", "Temp"),
            ColumnMeta("mean_temp", "REAL", "Mean Temp"),
            ColumnMeta("category", "REAL", "Category"),
            ColumnMeta("category_g", "REAL", "Category G"),
            ColumnMeta("canopy_area_m2", "REAL", "Canopy Area", unit="m²"),
            ColumnMeta("area_m2", "REAL", "Area", unit="m²"),
        ),
        locator_kind="row",
    )
    tf_c = _table_facts(table="wx", row_count=1, row_is="1 row per id", unique_key_cols=("id",))
    with SqlSession([("S1", SourceSql("SW", "wx.csv", "csv", db_c, (meta_c,)))]) as s_wx:
        b_w1 = (Binding(1, 1, (Reading("wx", "id"),), (Candidate("wx", "id", "W1"),), BOUND),)

        # 8a-1. "Mean Temp" must match "Mean Temp" (22.5), NOT strip "Mean" first and match "Temp" (10.0)!
        out_mt = run_plan_sql(
            Understanding((Part("VALUE", "Mean Temp", "id", filters=(Filter("id", "W1"),)),), "decimal"),
            b_w1, session=s_wx, shape=_shape((tf_c,)),
        )
        assert out_mt.used_d4 is True and out_mt.execution is not None
        assert out_mt.execution.values["value"] == pytest.approx(22.5)

        # 8a-2. "Category G" must match "Category G" (99.0), NOT strip "G" as grams and match "Category" (1.0)!
        out_cg = run_plan_sql(
            Understanding((Part("VALUE", "Category G", "id", filters=(Filter("id", "W1"),)),), "decimal"),
            b_w1, session=s_wx, shape=_shape((tf_c,)),
        )
        assert out_cg.used_d4 is True and out_cg.execution is not None
        assert out_cg.execution.values["value"] == pytest.approx(99.0)

        # 8b-1. Blind unit-only match ("playground in hectares") must NOT match canopy_area_m2 / area_m2!
        assert compile_plan(
            Understanding((Part("SUM", "playground in hectares", "id"),), "decimal"),
            (), session=s_wx, shape=_shape((tf_c,)),
        ) == (None, "unknown_measure_column")

        # 8b-2. Unmatched modifiers ("commercial rooftop solar area") must NOT match generic "area_m2"!
        assert compile_plan(
            Understanding((Part("SUM", "commercial rooftop solar area", "id"),), "decimal"),
            (), session=s_wx, shape=_shape((tf_c,)),
        ) == (None, "unknown_measure_column")

        # 8c. Blind unique_key_cols fallback removed: "district" must fail closed with "unknown_entity_column"!
        assert compile_plan(
            Understanding((Part("MAX", "area_m2", "district"),), "text"),
            (), session=s_wx, shape=_shape((tf_c,)),
        ) == (None, "unknown_entity_column")

        # Minor fix: classify_question_type consistent for SHARE even when answer_type="count"!
        r_sh_cnt = Understanding((Part("SHARE", "area_m2", "id"),), "count")
        assert classify_question_type(r_sh_cnt) == "scalar"


def test_fix9_exhaustive_fail_closed_branch_coverage(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.plan_sql import (
        _Relation,
        _compile_date_predicate,
        _numeric_col_expr_and_guards,
        _reconcile_binary_units,
        _resolve_entity_column,
        _resolve_measure_column,
        _resolve_scale_and_unit,
    )
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1. Eligibility duplicate_binding & value_ambiguous; binary unit reconciliation branches.
    b_dup = _bound_district_binding()
    assert check_plan_eligibility(_simple_count_reading(), (b_dup, b_dup)) == "duplicate_binding"
    b_vamb = Binding(
        1, 1, (Reading("trees", "district"),),
        (Candidate("trees", "district", "A"), Candidate("trees", "district", "B")),
        BOUND,
    )
    assert check_plan_eligibility(_simple_count_reading(), (b_vamb,)) == "value_ambiguous"
    assert _reconcile_binary_units("ha", "m²") == (10000.0, 1.0, "m²", "")
    assert _reconcile_binary_units("widgets", "gadgets") == (1.0, 1.0, "", "incompatible_units")

    # 2. Date predicate half-open periods, between without period, has_unpad, and rogue non-ISO cell checks.
    c_raw = ColumnMeta("dt", "TEXT", "dt")
    cmap = {"dt": c_raw}
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "DMY_SLASH_PAD", "has_unpad": True, "verified": True, "all_match": True},
        Filter("dt", "2026-05-01"),
        cmap,
    )[:2] == (None, "unverified_date_format")
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "HMS_TIME", "sec_column": "", "verified": True, "all_match": True},
        Filter("dt", "08:00:00", comparator="between"),
        cmap,
    )[:2] == (None, "missing_between_bounds")
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "ISO_DATE", "verified": True, "all_match": True},
        Filter("dt", period=Period("2026-05-01", "2026-05-31"), comparator=">="),
        cmap,
    )[:2] == (None, "ambiguous_period_comparator")
    assert '"dt" >= \'2026-05-01\'' in (
        _compile_date_predicate(
            c_raw,
            {"pattern": "ISO_DATE", "verified": True, "all_match": True},
            Filter("dt", period=Period("2026-05-01", ""), comparator=">="),
            cmap,
            null_markers=("?", "n.a."),
        )[0]
        or ""
    )
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "ISO_DATE", "verified": True, "all_match": True},
        Filter("dt", period=Period("bad", ""), comparator=">="),
        cmap,
    )[:2] == (None, "unparsed_date_filter")
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "ISO_DATE", "verified": True, "all_match": True},
        Filter("dt", period=Period("", "2026-05-01"), comparator="="),
        cmap,
    )[:2] == (None, "unparsed_date_filter")
    assert _compile_date_predicate(
        c_raw,
        {"pattern": "ISO_DATE", "verified": True, "all_match": True},
        Filter("dt", "2026-05-01", comparator="between"),
        cmap,
    )[:2] == (None, "missing_between_bounds")

    # 3. _resolve_measure_column, _resolve_entity_column, _numeric_col_expr_and_guards, _resolve_scale_and_unit.
    amb_stem_rel = _Relation(
        sql_name="amb_s",
        columns=(ColumnMeta("solar_m2", "REAL", "Solar m2"), ColumnMeta("solar_ha", "REAL", "Solar ha")),
        has_row=False,
        facts=_table_facts(
            table="amb_s",
            total_columns=(SimpleNamespace(column="missing_c", components=("solar_m2",), verified_sum=True),),
        ),
    )
    assert _resolve_measure_column(amb_stem_rel, "solar", "", False, lexicon=LEXICON) == (
        None, "ambiguous_measure_column",
    )
    assert _resolve_measure_column(amb_stem_rel, "total", "", True, is_pure_sum=True) == (
        None, "unknown_measure_column",
    )
    ent_s1 = _Relation(sql_name="es1", columns=(ColumnMeta("park", "TEXT", "Park"),), has_row=False)
    ent_s2 = _Relation(
        sql_name="es2",
        columns=(ColumnMeta("park", "TEXT", "Park"), ColumnMeta("parks", "TEXT", "Parks")),
        has_row=False,
    )
    assert _resolve_entity_column(ent_s1, "") == (None, "unknown_entity_column")
    assert _resolve_entity_column(ent_s1, "park park")[0] is not None
    assert _resolve_entity_column(ent_s2, "park park") == (None, "ambiguous_entity_column")

    assert _numeric_col_expr_and_guards(
        ColumnMeta("n_col", "REAL", "n_col"),
        _table_facts(null_markers=({"column": "n_col", "sql_type": "REAL", "markers": ["bad"]},)),
    ) == (None, [], "invalid_null_marker")

    rel_u = _Relation(
        sql_name="ru",
        columns=(ColumnMeta("r01", "REAL", "r01"), ColumnMeta("r100", "REAL", "r100")),
        has_row=False,
        facts=_table_facts(
            units=(
                {"column": "r01", "unit": "", "scale": "0_1", "row_unit_map": {}},
                {"column": "r100", "unit": "%", "scale": "0_100", "row_unit_map": {}},
            ),
        ),
    )
    assert _resolve_scale_and_unit(rel_u.columns[0], rel_u, "kg", "decimal")[3] == "unit_mismatch"
    assert _resolve_scale_and_unit(rel_u.columns[0], rel_u, "", "decimal") == (1.0, "", "0_1", "")
    assert _resolve_scale_and_unit(rel_u.columns[1], rel_u, "kg", "decimal")[3] == "unit_mismatch"

    # 4. GTFS text inequality & numeric range; rogue ISO cells; total_rows & SHARE/CHANGE/COMPARE/EXEC.
    db_e = tmp_path / "exhaust.sqlite"
    with closing(sqlite3.connect(db_e)) as conn, conn:
        conn.execute(
            'CREATE TABLE "trips" ("_row" INTEGER, "route_id" TEXT, "service_id" TEXT, "direction_id" INTEGER)'
        )
        conn.execute('CREATE TABLE "routes" ("route_id" TEXT, "route_short_name" TEXT)')
        conn.execute('INSERT INTO "trips" VALUES (1, \'R1\', \'S1\', 0)')
        conn.execute('INSERT INTO "routes" VALUES (\'R1\', \'5\')')
    m_tr = TableMeta(
        name="trips", original_name="trips.txt", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("route_id", "TEXT", "route_id"),
            ColumnMeta("service_id", "TEXT", "service_id"),
            ColumnMeta("direction_id", "INTEGER", "direction_id"),
        ),
        locator_kind="row",
    )
    m_rt = TableMeta(
        name="routes", original_name="routes.txt", row_count=1,
        columns=(
            ColumnMeta("route_id", "TEXT", "route_id"),
            ColumnMeta("route_short_name", "TEXT", "route_short_name"),
        ),
        locator_kind="row",
    )
    g1 = SimpleNamespace(
        verified=True,
        calendar_table="calendar", calendar_dates_table="calendar_dates",
        range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=0,
        active_services_view="gtfs_active_services", active_services_date_col="service_date",
        trips_view="", trips_has_route_short_name=False, direction_values=(),
    )
    tf_e_ok = (_table_facts(table="trips"), _table_facts(table="routes"))
    with SqlSession([("S1", SourceSql("GE", "trips.zip", "gtfs", db_e, (m_tr, m_rt)))]) as sg:
        assert compile_plan(
            Understanding(
                (Part("COUNT", "trips", "trip", filters=(Filter("route_short_name", "5", comparator=">"),)),), "count",
            ),
            (Binding(1, 1, (Reading("routes", "route_short_name"),)),),
            session=sg, shape=_shape(tables=tf_e_ok, gtfs=(g1,)),
        ) == (None, "non_numeric_text_comparison")
        assert compile_plan(
            Understanding(
                (Part("COUNT", "trips", "trip", filters=(Filter("direction_id", period=Period("0", "1")),)),), "count",
            ),
            (Binding(1, 1, (Reading("trips", "direction_id"),)),),
            session=sg, shape=_shape(tables=tf_e_ok, gtfs=(g1,)),
        )[0] is not None
        assert compile_plan(
            Understanding(
                (Part("COUNT", "trips", "trip", filters=(Filter("direction_id", period=Period("bad", "1")),)),),
                "count",
            ),
            (Binding(1, 1, (Reading("trips", "direction_id"),)),),
            session=sg, shape=_shape(tables=tf_e_ok, gtfs=(g1,)),
        ) == (None, "non_numeric_filter_value")

    db_m = tmp_path / "misc_cov.sqlite"
    with closing(sqlite3.connect(db_m)) as conn, conn:
        conn.execute(
            'CREATE TABLE "mc" ('
            '"_row" INTEGER, "_block" TEXT, "cat" TEXT, "bad_iso" TEXT, "bad_ts" TEXT, '
            '"w_2020" REAL, "w_2024" REAL, "part_m2" REAL, "tot_kg" REAL, "tot_var" REAL'
            ')'
        )
        conn.execute(
            "INSERT INTO \"mc\" VALUES (1, 'B1', 'C1', '15/03/2024', '15/03/2024T00', "
            "10.0, 20.0, 5.0, 10.0, 10.0)"
        )
    m_mc = TableMeta(
        name="mc", original_name="mc.csv", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("cat", "TEXT", "cat"),
            ColumnMeta("bad_iso", "TEXT", "bad_iso"),
            ColumnMeta("bad_ts", "TEXT", "bad_ts"),
            ColumnMeta("w_2020", "REAL", "w_2020", unit="m²"),
            ColumnMeta("w_2024", "REAL", "w_2024", unit="kg"),
            ColumnMeta("part_m2", "REAL", "part_m2", unit="m²"),
            ColumnMeta("tot_kg", "REAL", "tot_kg", unit="kg"),
            ColumnMeta("tot_var", "REAL", "tot_var"),
        ),
        locator_kind="row",
    )
    tf_unv_tr = _table_facts(
        table="mc",
        row_count=1,
        row_is="1 row per cat",
        unique_key_cols=("cat",),
        date_formats=(
            {
                "column": "bad_iso", "sql_type": "TEXT", "pattern": "ISO_DATE",
                "iso_column": "", "lexical_order_safe": False,
            },
            {
                "column": "bad_ts", "sql_type": "TEXT", "pattern": "ISO_TIMESTAMP",
                "iso_column": "", "lexical_order_safe": False,
            },
        ),
        total_rows=(SimpleNamespace(column="cat", values=("All",), group_by="", verified_sum=False),),
        wide_year_groups=(("w", "2020", "2024", ""),),
        units=(
            {"column": "w_2020", "unit": "m²", "scale": "", "row_unit_map": {}},
            {"column": "w_2024", "unit": "kg", "scale": "", "row_unit_map": {}},
            {"column": "part_m2", "unit": "m²", "scale": "", "row_unit_map": {}},
            {"column": "tot_var", "unit": "varies_by_row", "scale": "", "row_unit_map": {}},
        ),
    )
    with SqlSession([("S1", SourceSql("SM", "mc.csv", "csv", db_m, (m_mc,)))]) as sm:
        # Rogue non-ISO cells in ISO_DATE (719) and ISO_TIMESTAMP (725).
        assert compile_plan(
            Understanding((Part("COUNT", "mc", "cat", filters=(Filter("bad_iso", "2024-03-15"),)),), "count"),
            (Binding(1, 1, (Reading("mc", "bad_iso"),)),), session=sm, shape=_shape((tf_unv_tr,)),
        ) == (None, "unverified_date_format")
        assert compile_plan(
            Understanding((Part("COUNT", "mc", "cat", filters=(Filter("bad_ts", "2024-03-15"),)),), "count"),
            (Binding(1, 1, (Reading("mc", "bad_ts"),)),), session=sm, shape=_shape((tf_unv_tr,)),
        ) == (None, "unverified_date_format")

        # Unknown _block with EXCLUDE, unbound TEXT with EXCLUDE (no verified value: back to the agent, review of
        # ctdd/d4-3), and BOUND numeric filter.
        tf_blk2 = _table_facts(table="mc", row_count=1, row_is="1 row per cat", block_values=("B1", "B2"))
        assert compile_plan(
            Understanding((Part("COUNT", "mc", "cat", filters=(Filter("blk", "B1", polarity=EXCLUDE),)),), "count"),
            (Binding(1, 1, ()),), session=sm, shape=_shape((tf_blk2,)),
        ) == (None, "ambiguous_block")
        assert compile_plan(
            Understanding((Part("COUNT", "mc", "cat", filters=(Filter("cat", "C1", polarity=EXCLUDE),)),), "count"),
            (Binding(1, 1, (Reading("mc", "cat"),)),), session=sm, shape=_shape((tf_blk2,)),
        ) == (None, "unverified_filter_value")
        assert compile_plan(
            Understanding((Part("COUNT", "mc", "cat", filters=(Filter("w_2020", "10.0"),)),), "count"),
            (Binding(1, 1, (Reading("mc", "w_2020"),), (Candidate("mc", "w_2020", "10.0"),), BOUND),),
            session=sm, shape=_shape((tf_blk2,)),
        ) == (None, "ambiguous_block")

        # Unverified total_rows on COUNT (1309), LIST (1442), VALUE has_sum (1498), wide CHANGE (1721),
        # branch VALUE (2005), and wide CHANGE incompatible units (1708).
        assert compile_plan(
            Understanding((Part("COUNT", "mc", "cat"),), "count"), (), session=sm, shape=_shape((tf_unv_tr,)),
        ) == (None, "unverified_total_row")
        assert compile_plan(
            Understanding((Part("LIST", "cat", "cat"),), "list"),
            (), session=sm, shape=_shape((tf_unv_tr,)), cfg=PlanSqlConfig(allow_list_op=True),
        ) == (None, "unverified_total_row")
        assert compile_plan(
            Understanding((Part("VALUE", "total part_m2", "cat"),), "decimal"),
            (), session=sm, shape=_shape((tf_unv_tr,)),
        ) == (None, "unverified_total_row")
        assert compile_plan(
            Understanding((Part("CHANGE", "w", "cat", old="2020", new="2024"),), "percentage"),
            (), session=sm, shape=_shape((tf_unv_tr,)),
        ) == (None, "incompatible_units")
        tf_w_ok = _table_facts(
            table="mc", row_count=1,
            total_rows=(SimpleNamespace(column="cat", values=("All",), group_by="", verified_sum=False),),
            wide_year_groups=(("part", "2020", "2024", ""),),
        )
        _ = tf_w_ok
        tf_unv_w = _table_facts(
            table="mc", row_count=1,
            total_rows=(SimpleNamespace(column="cat", values=("All",), group_by="", verified_sum=False),),
            wide_year_groups=(("w", "2020", "2020", ""),),
        )
        assert compile_plan(
            Understanding((Part("CHANGE", "total w", "cat", old="2020", new="2020"),), "percentage"),
            (), session=sm, shape=_shape((tf_unv_w,)),
        ) == (None, "unverified_total_row")
        assert compile_plan(
            Understanding((Part("CHANGE", "w", "cat", old="2020", new="2020"),), "percentage"),
            (), session=sm, shape=_shape((tf_unv_w,)),
        ) == (None, "unverified_total_row")
        assert compile_plan(
            Understanding(
                (
                    Part("VALUE", "total part_m2", "cat"),
                    Part("COMPARE", "x", "cat", compare=Compare("(1)", ">", "0"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (), session=sm, shape=_shape((tf_unv_tr,)),
        ) == (None, "unverified_total_row")

        # Standalone SHARE total_columns mixed_row_units (1915) & incompatible_units (1919).
        tf_sh_var = _table_facts(
            table="mc", row_count=1,
            total_columns=(SimpleNamespace(column="tot_var", components=("part_m2",), verified_sum=True),),
            units=({"column": "tot_var", "unit": "varies_by_row", "scale": "", "row_unit_map": {}},),
        )
        assert compile_plan(
            Understanding((Part("SHARE", "part_m2", "cat"),), "percentage"),
            (), session=sm, shape=_shape((tf_sh_var,)),
        ) == (None, "mixed_row_units")
        tf_sh_inc = _table_facts(
            table="mc", row_count=1,
            total_columns=(SimpleNamespace(column="tot_kg", components=("part_m2",), verified_sum=True),),
            units=(
                {"column": "part_m2", "unit": "m²", "scale": "", "row_unit_map": {}},
                {"column": "tot_kg", "unit": "kg", "scale": "", "row_unit_map": {}},
            ),
        )
        assert compile_plan(
            Understanding((Part("SHARE", "part_m2", "cat"),), "percentage"),
            (), session=sm, shape=_shape((tf_sh_inc,)),
        ) == (None, "incompatible_units")

        # COMPARE with literal on LHS (2125-2132): valid "0" and invalid "bad".
        tf_mc_ok = _table_facts(table="mc", row_count=1)
        assert run_plan_sql(
            Understanding(
                (
                    Part("VALUE", "tot_var", "cat"),
                    Part("COMPARE", "x", "cat", compare=Compare("0", "<", "(1)"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (), session=sm, shape=_shape((tf_mc_ok,)),
        ).used_d4 is True
        assert compile_plan(
            Understanding(
                (
                    Part("VALUE", "tot_var", "cat"),
                    Part("COMPARE", "x", "cat", compare=Compare("bad", "<", "(1)"), depends_on=(1,)),
                ),
                "yes_no",
            ),
            (), session=sm, shape=_shape((tf_mc_ok,)),
        ) == (None, "non_numeric_filter_value")

        # Executor overflow guards & numeric sentinel formatting ("-999.50" == -999.5).
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT -999.5 AS val",
                question_type="scalar", answer_type="decimal", op="VALUE",
                null_markers=("-999.50",),
            ),
            sm,
        ) == (None, "null_result")
        tf_long_unv = _table_facts(
            table="mc",
            row_count=1,
            date_formats=({"column": "bad_iso", "sql_type": "TEXT", "pattern": "ISO_DATE", "iso_column": ""},),
            total_rows=(SimpleNamespace(column="cat", values=("All",), group_by="", verified_sum=False),),
            units=({"column": "part_m2", "unit": "m²", "scale": "", "row_unit_map": {}, "verified": True},),
        )
        assert compile_plan(
            Understanding((Part("CHANGE", "total part_m2", "cat", old="2020", new="2024"),), "percentage"),
            (), session=sm, shape=_shape((tf_long_unv,)),
        ) == (None, "unverified_total_row")
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT 'A' AS entity, 1.0 AS val UNION ALL SELECT 'B', 1e308",
                question_type="which", answer_type="text", op="MAX", unit_scale=1e10,
            ),
            sm,
        ) == (None, "numeric_overflow")
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT 1e308 AS part_val, 1e-10 AS whole_val",
                question_type="scalar", answer_type="percentage", op="SHARE",
            ),
            sm,
        ) == (None, "numeric_overflow")
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT 1e-10 AS v_start, 1e308 AS v_end",
                question_type="change", answer_type="percentage", op="CHANGE",
            ),
            sm,
        ) == (None, "numeric_overflow")
        assert execute_compiled_plan(
            CompiledPlan(
                sql="SELECT 1e308 AS lhs_val, -1e308 AS rhs_val",
                question_type="yes_no", answer_type="yes_no", op="COMPARE",
            ),
            sm,
        ) == (None, "numeric_overflow")


# ---------------------------------------------------------------------------
# Round-2 Re-review Fixes (1..3 + clean EOF)
# ---------------------------------------------------------------------------


def test_round2_fix1_date_predicate_markers_blanks_and_value_change_share_total_rows(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_r2 = tmp_path / "r2_dates.sqlite"
    with closing(sqlite3.connect(db_r2)) as conn, conn:
        conn.execute(
            'CREATE TABLE "dt_tbl" ('
            '"_row" INTEGER, "id" TEXT, "iso_dt" TEXT, "dmy_pad" TEXT, "dmy_unpad" TEXT, '
            '"val" REAL, "part_v" REAL, "tot_v" REAL'
            ')'
        )
        conn.executemany(
            'INSERT INTO "dt_tbl" VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            [
                (1, "R1", "2023-06-15", "15/06/2023", "15/6/2023", 10.0, 2.0, 10.0),
                (2, "R2", "?", "?", "?", 20.0, 3.0, 10.0),
                (3, "R3", "", "", "", 30.0, 5.0, 10.0),
                (4, "Tot", "Total", "Total", "Total", 60.0, 10.0, 30.0),
            ],
        )
    meta_r2 = TableMeta(
        name="dt_tbl", original_name="dt_tbl.csv", row_count=4,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("iso_dt", "TEXT", "ISO Date"),
            ColumnMeta("dmy_pad", "TEXT", "DMY Pad"),
            ColumnMeta("dmy_unpad", "TEXT", "DMY Unpad"),
            ColumnMeta("val", "REAL", "Val"),
            ColumnMeta("part_v", "REAL", "Part V"),
            ColumnMeta("tot_v", "REAL", "Total V"),
        ),
        locator_kind="row",
    )
    tf_r2 = _table_facts(
        table="dt_tbl",
        row_count=4,
        row_is="1 row per id",
        unique_key_cols=("id",),
        date_formats=(
            {"column": "iso_dt", "sql_type": "TEXT", "pattern": "ISO_DATE", "iso_column": ""},
            {"column": "dmy_pad", "sql_type": "TEXT", "pattern": "DMY_SLASH_PAD", "iso_column": ""},
            {"column": "dmy_unpad", "sql_type": "TEXT", "pattern": "DMY_SLASH_NO_PAD", "iso_column": ""},
        ),
        null_markers=(
            {"column": "iso_dt", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": False},
            {"column": "dmy_pad", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": False},
            {"column": "dmy_unpad", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": False},
        ),
        total_rows=(
            SimpleNamespace(column="iso_dt", values=("Total",), group_by="", verified_sum=True),
            SimpleNamespace(column="dmy_pad", values=("Total",), group_by="", verified_sum=True),
            SimpleNamespace(column="dmy_unpad", values=("Total",), group_by="", verified_sum=True),
        ),
        total_columns=(SimpleNamespace(column="tot_v", components=("part_v",), verified_sum=True),),
    )
    with SqlSession([("S1", SourceSql("SR2", "dt_tbl.csv", "csv", db_r2, (meta_r2,)))]) as s_r2:
        # 1a. ISO_DATE ">=" must NOT match '?' ('?' >= '2024-01-01' is True in ASCII!) or 'Total'!
        out_iso = run_plan_sql(
            Understanding(
                (Part("COUNT", "dt_tbl", "id", filters=(Filter("iso_dt", "2024-01-01", comparator=">="),)),), "count",
            ),
            (Binding(1, 1, (Reading("dt_tbl", "iso_dt"),)),),
            session=s_r2, shape=_shape((tf_r2,)),
        )
        assert out_iso.used_d4 is True and out_iso.execution is not None
        assert out_iso.execution.values["count"] == 0

        # 1b. DMY_SLASH_PAD "<" must NOT match '?' ('--?' < '2024-01-01') or '' ('--' < '2024-01-01')!
        out_pad = run_plan_sql(
            Understanding(
                (Part("COUNT", "dt_tbl", "id", filters=(Filter("dmy_pad", "2024-01-01", comparator="<"),)),), "count",
            ),
            (Binding(1, 1, (Reading("dt_tbl", "dmy_pad"),)),),
            session=s_r2, shape=_shape((tf_r2,)),
        )
        assert out_pad.used_d4 is True and out_pad.execution is not None
        assert out_pad.execution.values["count"] == 1

        # 1c. DMY_SLASH_NO_PAD EXCLUDE ('!=') must NOT match '?' or ''!
        out_unpad = run_plan_sql(
            Understanding(
                (
                    Part(
                        "COUNT", "dt_tbl", "id",
                        filters=(Filter("dmy_unpad", "2023-06-15", polarity=EXCLUDE),),
                    ),
                ),
                "count",
            ),
            (Binding(1, 1, (Reading("dt_tbl", "dmy_unpad"),)),),
            session=s_r2, shape=_shape((tf_r2,)),
        )
        assert out_unpad.used_d4 is True and out_unpad.execution is not None
        assert out_unpad.execution.values["count"] == 0

        # 1d. VALUE (eff_has_sum=False) with iso_dt >= '2025-01-01' must NOT return 'Total' row (60.0)!
        out_val_tot = run_plan_sql(
            Understanding(
                (Part("VALUE", "val", "id", filters=(Filter("iso_dt", "2025-01-01", comparator=">="),)),), "decimal",
            ),
            (Binding(1, 1, (Reading("dt_tbl", "iso_dt"),)),),
            session=s_r2, shape=_shape((tf_r2,)),
        )
        assert (out_val_tot.used_d4, out_val_tot.fallback_reason) == (False, "zero_rows")

        # 1e. Unpinned verified_sum=False total_rows on VALUE / CHANGE / SHARE (has_sum=False) must fail closed!
        tf_unv = _table_facts(
            table="dt_tbl",
            row_count=4,
            row_is="1 row per id",
            unique_key_cols=("id",),
            date_formats=({"column": "iso_dt", "sql_type": "TEXT", "pattern": "ISO_DATE", "iso_column": ""},),
            null_markers=({"column": "iso_dt", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": False},),
            total_rows=(SimpleNamespace(column="id", values=("Tot",), group_by="", verified_sum=False),),
            total_columns=(SimpleNamespace(column="tot_v", components=("part_v",), verified_sum=True),),
        )
        assert compile_plan(
            Understanding((Part("VALUE", "val", "id"),), "decimal"),
            (), session=s_r2, shape=_shape((tf_unv,)),
        ) == (None, "unverified_total_row")
        assert compile_plan(
            Understanding((Part("CHANGE", "val", "id", old="2023-06-15", new="2023-06-15"),), "percentage"),
            (), session=s_r2, shape=_shape((tf_unv,)),
        ) == (None, "unverified_total_row")
        assert compile_plan(
            Understanding((Part("SHARE", "part_v", "id"),), "percentage"),
            (), session=s_r2, shape=_shape((tf_unv,)),
        ) == (None, "unverified_total_row")


def test_round2_fix2_pair_percentage_answer_type_propagates_01_scale(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_p = tmp_path / "r2_pair.sqlite"
    with closing(sqlite3.connect(db_p)) as conn, conn:
        conn.execute('CREATE TABLE "rates" ("_row" INTEGER, "grp" TEXT, "r01" REAL)')
        conn.executemany('INSERT INTO "rates" VALUES (?, ?, ?)', [(1, "A", 0.2), (2, "B", 0.5)])
    meta_p = TableMeta(
        name="rates", original_name="rates.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("grp", "TEXT", "Group"),
            ColumnMeta("r01", "REAL", "Rate"),
        ),
        locator_kind="row",
    )
    tf_p = _table_facts(
        table="rates",
        row_count=2,
        row_is="1 row per grp",
        unique_key_cols=("grp",),
        units=({"column": "r01", "unit": "", "scale": "0_1", "row_unit_map": {}},),
    )
    with SqlSession([("S1", SourceSql("SP", "rates.csv", "csv", db_p, (meta_p,)))]) as s_p:
        r_pair = Understanding(
            (
                Part("VALUE", "r01", "grp", filters=(Filter("grp", "A"),)),
                Part("VALUE", "r01", "grp", filters=(Filter("grp", "B"),)),
            ),
            "percentage",
            decimals=1,
        )
        b_pair = (
            Binding(1, 1, (Reading("rates", "grp"),), (Candidate("rates", "grp", "A"),), BOUND),
            Binding(2, 1, (Reading("rates", "grp"),), (Candidate("rates", "grp", "B"),), BOUND),
        )
        out_p = run_plan_sql(r_pair, b_pair, session=s_p, shape=_shape((tf_p,)))
        assert out_p.used_d4 is True and out_p.execution is not None
        assert out_p.execution.values["val_1"] == pytest.approx(20.0)
        assert out_p.execution.values["val_2"] == pytest.approx(50.0)
        assert "val_1 = 20.0%" in out_p.execution.facts_text
        assert "val_2 = 50.0%" in out_p.execution.facts_text


def test_round2_fix3_multi_table_join_not_masked_by_shared_column_stem(tmp_path) -> None:
    csv_depts = b"dept_id,dept_name,employee_lead,budget\nD1,Engineering,Alice,500000\n"
    csv_emps = b"emp_id,dept_id,emp_name\nE1,D1,Bob\n"
    tf_depts = _table_facts(
        table="departments", row_count=1, row_is="1 row per department", unique_key_cols=("dept_id",),
    )
    tf_emps = _table_facts(
        table="employees", row_count=1, row_is="1 row per employee", unique_key_cols=("emp_id",),
    )
    with _make_session_db(
        tmp_path, {"departments.csv": csv_depts, "employees.csv": csv_emps},
    ) as session:
        r_join = Understanding(
            (Part("SUM", "budget", "employee", filters=(Filter("dept_name", "Engineering"),)),),
            "decimal",
        )
        b_join = (
            Binding(
                1, 1,
                (Reading("departments", "dept_name"),),
                (Candidate("departments", "dept_name", "Engineering"),),
                BOUND,
            ),
        )
        assert compile_plan(r_join, b_join, session=session, shape=_shape((tf_depts, tf_emps))) == (
            None, "multi_table_join_unsupported",
        )
        assert compile_plan(r_join, b_join, session=session, shape=None) == (
            None, "missing_shape_facts",
        )


# ---------------------------------------------------------------------------
# D3-3 Shared `verified` Contract ("проверено") & D1-П `decimals_unmatched`
# ---------------------------------------------------------------------------


def test_verified_contract_blocks_grain_totals_and_gtfs(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_v = tmp_path / "ver1.sqlite"
    with closing(sqlite3.connect(db_v)) as conn, conn:
        conn.execute(
            'CREATE TABLE "blk_t" ("_row" INTEGER, "_block" TEXT, "id" TEXT, "ord_id" TEXT, '
            '"part_a" REAL, "tot_ab" REAL)'
        )
        conn.executemany(
            'INSERT INTO "blk_t" VALUES (?, ?, ?, ?, ?, ?)',
            [
                (1, "North", "I1", "O1", 30.0, 100.0),
                (2, "North", "I2", "O1", 20.0, 100.0),
                (3, "North", "Total", "O_TOT", 50.0, 200.0),
            ],
        )
    meta_v = TableMeta(
        name="blk_t", original_name="blk_t.xlsx", row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("ord_id", "TEXT", "Order ID"),
            ColumnMeta("part_a", "REAL", "Part A"),
            ColumnMeta("tot_ab", "REAL", "Total AB"),
        ),
        locator_kind="sheet_row",
        sheet_name="S1",
    )
    with SqlSession([("S1", SourceSql("SV", "blk_t.xlsx", "xlsx", db_v, (meta_v,)))]) as sv:
        b_n = (Binding(1, 1, (Reading("blk_t", "_block"),), (Candidate("blk_t", "_block", "North"),), BOUND),)
        r_sum = Understanding((Part("SUM", "part_a", "id", filters=(Filter("_block", "North"),)),), "decimal")

        # 1. Blocks: blocks_verified=False -> unverified_blocks; shape=None -> missing_shape_facts!
        tf_blk_false = _table_facts(table="blk_t", block_values=("North",), blocks_verified=False)
        assert compile_plan(r_sum, b_n, session=sv, shape=_shape((tf_blk_false,))) == (None, "unverified_blocks")
        assert compile_plan(r_sum, b_n, session=sv, shape=None) == (None, "missing_shape_facts")
        raw_no_blk_attr = SimpleNamespace(
            table="blk_t", source_alias="S1", locator_kind="sheet_row", row_count=3, row_is="1 row per id",
            verified=True, unique_key_cols=("id",), many_to_one_keys=(), block_values=("North",), layout="regular",
            wide_year_groups=(), wide_view_name="", helper_views=(), date_formats=(), split_date_cols=(),
            null_markers=(), nullable_active_end_cols=(), total_rows=(), total_columns=(), units=(),
            code_domains=(), crs="", bare_projected_geom_cols=(),
        )
        assert compile_plan(r_sum, b_n, session=sv, shape=_shape((raw_no_blk_attr,))) == (None, "unverified_blocks")

        # 2. Grain: ManyToOneKey with verified=False or missing verified, and COUNT(*) with unique_keys_verified=False!
        r_m2o = Understanding((Part("COUNT", "orders", "ord_id", filters=(Filter("_block", "North"),)),), "count")
        for bad_m2o in (
            SimpleNamespace(column="ord_id", distinct_count=2, verified=False),
            type("RawM2O", (), {"column": "ord_id", "distinct_count": 2})(),
        ):
            tf_m2o_bad = _table_facts(table="blk_t", many_to_one_keys=(bad_m2o,))
            assert compile_plan(r_m2o, b_n, session=sv, shape=_shape((tf_m2o_bad,))) == (None, "unverified_grain")

        r_cnt = Understanding((Part("COUNT", "blk_t", "id", filters=(Filter("_block", "North"),)),), "count")
        tf_uk_false = _table_facts(table="blk_t", unique_keys_verified=False)
        assert compile_plan(r_cnt, b_n, session=sv, shape=_shape((tf_uk_false,))) == (None, "unverified_grain")

        # WHICH when unique_keys_verified=False must fall back to GROUP BY instead of assuming 1 row per id!
        p_wh_unv, err_wh = compile_plan(
            Understanding((Part("MAX", "part_a", "id", filters=(Filter("_block", "North"),)),), "text"),
            b_n, session=sv, shape=_shape((tf_uk_false,)),
        )
        assert err_wh == "" and p_wh_unv is not None and 'GROUP BY "id"' in p_wh_unv.sql

        # 3. Total rows & total columns: verified=False or missing verified (even if verified_sum=True!) -> rejected!
        for bad_tr in (
            SimpleNamespace(column="id", values=("Total",), group_by="_block", verified_sum=True, verified=False),
            type("RawTR", (), {"column": "id", "values": ("Total",), "group_by": "_block", "verified_sum": True})(),
        ):
            tf_tr_bad = _table_facts(table="blk_t", total_rows=(bad_tr,))
            assert compile_plan(r_sum, b_n, session=sv, shape=_shape((tf_tr_bad,))) == (None, "unverified_total_row")
            assert compile_plan(
                Understanding((Part("VALUE", "total part_a", "id", filters=(Filter("_block", "North"),)),), "decimal"),
                b_n, session=sv, shape=_shape((tf_tr_bad,)),
            ) == (None, "unverified_total_row")
            assert compile_plan(
                Understanding(
                    (
                        Part(
                            "SHARE", "part_a", "id",
                            filters=(Filter("_block", "North"), Filter("id", "I1")),
                        ),
                    ),
                    "percentage",
                ),
                (
                    *b_n,
                    Binding(1, 2, (Reading("blk_t", "id"),), (Candidate("blk_t", "id", "I1"),), BOUND),
                ),
                session=sv, shape=_shape((tf_tr_bad,)),
            ) == (None, "unverified_total_row")

        for bad_tc in (
            SimpleNamespace(column="tot_ab", components=("part_a",), verified_sum=True, verified=False),
            type("RawTC", (), {"column": "tot_ab", "components": ("part_a",), "verified_sum": True})(),
        ):
            tf_tc_bad = _table_facts(table="blk_t", total_columns=(bad_tc,))
            assert compile_plan(
                Understanding((Part("SUM", "total", "id", filters=(Filter("_block", "North"),)),), "decimal"),
                b_n, session=sv, shape=_shape((tf_tc_bad,)),
            ) == (None, "unverified_total_column")
            assert compile_plan(
                Understanding(
                    (Part("SHARE", "part_a", "id", filters=(Filter("_block", "North"), Filter("id", "I1"))),),
                    "percentage",
                ),
                (
                    *b_n,
                    Binding(1, 2, (Reading("blk_t", "id"),), (Candidate("blk_t", "id", "I1"),), BOUND),
                ),
                session=sv, shape=_shape((tf_tc_bad,)),
            ) == (None, "unverified_total_column")

    # 4. GTFS: verified=False or missing verified -> unverified_gtfs_facts; FK table without shape -> unverified_grain!
    db_g = tmp_path / "gtfs_unv.sqlite"
    with closing(sqlite3.connect(db_g)) as conn, conn:
        conn.execute('CREATE TABLE "trips" ("_row" INTEGER, "trip_id" TEXT, "route_id" TEXT, "service_id" TEXT)')
        conn.execute('INSERT INTO "trips" VALUES (1, \'T1\', \'R1\', \'S1\')')
    m_gt = TableMeta(
        name="trips", original_name="trips.txt", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("trip_id", "TEXT", "trip_id"),
            ColumnMeta("route_id", "TEXT", "route_id"),
            ColumnMeta("service_id", "TEXT", "service_id"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("GU", "trips.zip", "gtfs", db_g, (m_gt,)))]) as sg_u:
        for bad_gf in (
            SimpleNamespace(
                verified=False, calendar_table="calendar", calendar_dates_table="calendar_dates",
                range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=0,
                active_services_view="gtfs_active_services", active_services_date_col="service_date",
                trips_view="", trips_has_route_short_name=False, direction_values=(),
            ),
            SimpleNamespace(
                calendar_table="calendar", calendar_dates_table="calendar_dates",
                range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=0,
                active_services_view="gtfs_active_services", active_services_date_col="service_date",
                trips_view="", trips_has_route_short_name=False, direction_values=(),
            ),
        ):
            assert compile_plan(
                Understanding((Part("COUNT", "trips", "trip"),), "count"),
                (), session=sg_u, shape=_shape(gtfs=(bad_gf,)),
            ) == (None, "unverified_gtfs_facts")
            assert compile_plan(
                Understanding((Part("VALUE", "service_id", "trip"),), "text"),
                (), session=sg_u, shape=_shape(gtfs=(bad_gf,)),
            ) == (None, "unverified_gtfs_facts")

        # Without D3 shape facts (`shape=None`), COUNT fails closed immediately with `missing_shape_facts`!
        assert compile_plan(
            Understanding((Part("COUNT", "trips", "trip"),), "count"),
            (), session=sg_u, shape=None,
        ) == (None, "missing_shape_facts")


def test_verified_contract_dates_null_markers_floor_minus_one_units_and_wide_years(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_f = tmp_path / "ver2.sqlite"
    with closing(sqlite3.connect(db_f)) as conn, conn:
        conn.execute(
            'CREATE TABLE "bldg" ('
            '"_row" INTEGER, "id" TEXT, "dt_raw" TEXT, "dt_iso" TEXT, "floor" INTEGER, '
            '"kw_txt" TEXT, "supp_txt" TEXT, "share_u" REAL, "e_2020" REAL, "e_2024" REAL'
            ')'
        )
        conn.executemany(
            'INSERT INTO "bldg" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            [
                (1, "B1", "28/4/2007", "2007-04-28", -1, "10.0", "[z]", 0.25, 100.0, 120.0),
                (2, "B2", "01/05/2007", "2007-05-01", 2, "?", "20.0", 0.50, 200.0, 240.0),
            ],
        )
    meta_f = TableMeta(
        name="bldg", original_name="bldg.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("dt_raw", "TEXT", "Date"),
            ColumnMeta("dt_iso", "TEXT", "Date ISO", unit="iso_date_dmy"),
            ColumnMeta("floor", "INTEGER", "Floor"),
            ColumnMeta("kw_txt", "TEXT", "KW Text"),
            ColumnMeta("supp_txt", "TEXT", "Suppressed Text"),
            ColumnMeta("share_u", "REAL", "Share"),
            ColumnMeta("e_2020", "REAL", "E 2020"),
            ColumnMeta("e_2024", "REAL", "E 2024"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SB", "bldg.csv", "csv", db_f, (meta_f,)))]) as sb:
        b_dt = (Binding(1, 1, (Reading("bldg", "dt_raw"),)),)
        r_dt = Understanding((Part("COUNT", "bldg", "id", filters=(Filter("dt_raw", "2007-04-28"),)),), "count")

        # 1. Date formats without _iso: verified=False, missing verified, all_match=False, MIXED -> fail closed!
        for bad_df in (
            {"column": "dt_raw", "pattern": "DMY_SLASH_NO_PAD", "verified": False, "all_match": True},
            {"column": "dt_raw", "pattern": "DMY_SLASH_NO_PAD", "verified": True, "all_match": False},
            {"column": "dt_raw", "pattern": "MIXED", "verified": True, "all_match": True},
        ):
            tf_df = _table_facts(table="bldg", date_formats=(bad_df,))
            assert compile_plan(r_dt, b_dt, session=sb, shape=_shape((tf_df,))) == (None, "unverified_date_format")

        # Raw dict without _table_facts (missing "verified" key entirely) also fails closed!
        from types import SimpleNamespace

        raw_df_tf = _table_facts(table="bldg")
        raw_df_tf.date_formats = ({"column": "dt_raw", "pattern": "DMY_SLASH_NO_PAD", "iso_column": ""},)
        assert compile_plan(r_dt, b_dt, session=sb, shape=_shape((raw_df_tf,))) == (None, "unverified_date_format")

        # Companion _iso column fails closed when raw date_format is unverified, and succeeds when verified!
        tf_iso_unv = _table_facts(
            table="bldg",
            date_formats=({"column": "dt_raw", "pattern": "MIXED", "iso_column": "dt_iso", "verified": False},),
        )
        assert compile_plan(r_dt, b_dt, session=sb, shape=_shape((tf_iso_unv,))) == (None, "unverified_date_format")
        tf_iso_ok = _table_facts(
            table="bldg",
            date_formats=(
                {"column": "dt_raw", "pattern": "DMY_SLASH_NO_PAD", "iso_column": "dt_iso",
                 "verified": True, "all_match": True},
            ),
        )
        assert run_plan_sql(r_dt, b_dt, session=sb, shape=_shape((tf_iso_ok,))).used_d4 is True

        # 2. Null markers with verified=False or missing "verified" -> unverified_null_markers!
        tf_nm_false = _table_facts(
            table="bldg",
            null_markers=({"column": "kw_txt", "sql_type": "TEXT", "markers": ["?"], "numeric_castable": True,
                           "verified": False},),
            units=({"column": "kw_txt", "unit": "kW", "scale": "", "row_unit_map": {}, "verified": True},),
        )
        assert compile_plan(
            Understanding((Part("AVG", "kw_txt", "id"),), "decimal"), (), session=sb, shape=_shape((tf_nm_false,)),
        ) == (None, "unverified_null_markers")
        assert compile_plan(
            Understanding((Part("VALUE", "kw_txt", "id", filters=(Filter("id", "B1"),)),), "decimal"),
            (Binding(1, 1, (Reading("bldg", "id"),), (Candidate("bldg", "id", "B1"),), BOUND),),
            session=sb, shape=_shape((tf_nm_false,)),
        ) == (None, "unverified_null_markers")
        assert compile_plan(
            Understanding((Part("COUNT", "bldg", "id", filters=(Filter("kw_txt", "5", comparator=">"),)),), "count"),
            (Binding(1, 1, (Reading("bldg", "kw_txt"),)),),
            session=sb, shape=_shape((tf_nm_false,)),
        ) == (None, "unverified_null_markers")

        # 3. CRITICAL pregled-D3-2.md 1c: floor = -1 with documented_in_source=False MUST NEVER add != -1!
        tf_floor_undoc = _table_facts(
            table="bldg",
            null_markers=({
                "column": "floor", "sql_type": "INTEGER", "markers": ["-1"],
                "verified": True, "documented_in_source": False, "from_markers_table": False,
            },),
        )
        for r_fl, b_fl in (
            (Understanding((Part("AVG", "floor", "id"),), "decimal"), ()),
            (Understanding((Part("MIN", "floor", "id"),), "decimal"), ()),
            (
                Understanding((Part("VALUE", "floor", "id", filters=(Filter("id", "B1"),)),), "decimal"),
                (Binding(1, 1, (Reading("bldg", "id"),), (Candidate("bldg", "id", "B1"),), BOUND),),
            ),
            (
                Understanding((Part("COUNT", "bldg", "id", filters=(Filter("floor", "5", comparator="<"),)),), "count"),
                (Binding(1, 1, (Reading("bldg", "floor"),)),),
            ),
        ):
            assert compile_plan(r_fl, b_fl, session=sb, shape=_shape((tf_floor_undoc,))) == (
                None, "undocumented_numeric_sentinel",
            )

        # Documented numeric sentinel (verified=True, documented_in_source=True) DOES exclude -1 -> MIN is 2!
        tf_floor_doc = _table_facts(
            table="bldg",
            null_markers=({
                "column": "floor", "sql_type": "INTEGER", "markers": ["-1"],
                "verified": True, "documented_in_source": True, "from_markers_table": False,
            },),
        )
        out_fdoc = run_plan_sql(
            Understanding((Part("MIN", "floor", "id"),), "decimal"), (), session=sb, shape=_shape((tf_floor_doc,)),
        )
        assert out_fdoc.used_d4 is True and out_fdoc.execution is not None
        assert out_fdoc.execution.values["value"] == pytest.approx(2.0)

        # Bracket suppression '[z]' in TEXT column without documented_in_source -> suppressed_markers on SUM!
        tf_brack = _table_facts(
            table="bldg",
            null_markers=(
                {
                    "column": "supp_txt", "sql_type": "TEXT", "markers": ["[z]"],
                    "numeric_castable": True, "verified": True, "documented_in_source": False,
                    "from_markers_table": False,
                },
                {
                    "column": "kw_txt", "sql_type": "TEXT", "markers": ["?"],
                    "numeric_castable": True, "verified": True, "documented_in_source": False,
                    "from_markers_table": False,
                },
            ),
        )
        assert compile_plan(
            Understanding((Part("SUM", "supp_txt", "id"),), "decimal"), (), session=sb, shape=_shape((tf_brack,)),
        ) == (None, "suppressed_markers")
        # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
        assert run_plan_sql(
            Understanding((Part("AVG", "kw_txt", "id"),), "decimal"), (), session=sb, shape=_shape((tf_brack,)),
        ).fallback_reason == "unverified_unit_fact"

        # 4. Unverified units & unverified wide_year_groups -> fail closed!
        tf_u_false = _table_facts(
            table="bldg",
            units=({"column": "share_u", "unit": "%", "scale": "0_1", "verified": False},),
        )
        assert compile_plan(
            Understanding((Part("AVG", "share_u", "id"),), "percentage"), (), session=sb, shape=_shape((tf_u_false,)),
        ) == (None, "unverified_unit_fact")

        tf_wy_false = _table_facts(
            table="bldg",
            wide_year_groups=(("e", "2020", "2024", "kWh"),),
            wide_years_verified=False,
        )
        assert compile_plan(
            Understanding((Part("CHANGE", "e", "id", old="2020", new="2024"),), "percentage"),
            (), session=sb, shape=_shape((tf_wy_false,)),
        ) == (None, "unverified_wide_years")
        assert compile_plan(
            Understanding((Part("VALUE", "e", "id", filters=(Filter("yr", "2024"),)),), "decimal"),
            (Binding(1, 1, ()),), session=sb, shape=_shape((tf_wy_false,)),
        ) == (None, "unverified_wide_years")


# ---------------------------------------------------------------------------
# Round-3 Reviewer Reproducers (6 Subtle Verified-Contract Loopholes)
# ---------------------------------------------------------------------------


def test_r3_1_missing_all_match_and_dmy_slash_no_pad_cell_verification(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    for idx, bad_cell in enumerate(("bad_cell", "01/5/2007", "1/05/2007"), start=1):
        db_p = tmp_path / f"r3_dmy_{idx}.sqlite"
        with closing(sqlite3.connect(db_p)) as conn, conn:
            conn.execute('CREATE TABLE "ev" ("_row" INTEGER, "id" TEXT, "dt" TEXT)')
            conn.executemany('INSERT INTO "ev" VALUES (?, ?, ?)', [(1, "E1", "28/4/2007"), (2, "E2", bad_cell)])
        meta = TableMeta(
            name="ev", original_name="ev.csv", row_count=2,
            columns=(ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("id", "TEXT", "ID"),
                     ColumnMeta("dt", "TEXT", "Date")),
            locator_kind="row",
        )
        with SqlSession([("S1", SourceSql("S", "ev.csv", "csv", db_p, (meta,)))]) as s:
            r = Understanding((Part("COUNT", "ev", "id", filters=(Filter("dt", "2007-04-28"),)),), "count")
            b = (Binding(1, 1, (Reading("ev", "dt"),)),)
            # Missing "all_match" key (even when verified=True) MUST fail closed!
            tf_no_am = _table_facts(table="ev")
            tf_no_am.date_formats = ({"column": "dt", "pattern": "DMY_SLASH_NO_PAD", "verified": True},)
            assert compile_plan(r, b, session=s, shape=_shape((tf_no_am,))) == (None, "unverified_date_format")

            # Real D3 shape_notes on DMY_SLASH_NO_PAD with rogue or zero-padded day/month cell fails closed!
            from genai_skopje.sql.shape_notes import build_shape_notes

            sn_ev = build_shape_notes(s, "dt 2007", ("ev",))
            assert compile_plan(r, b, session=s, shape=sn_ev) == (None, "unverified_date_format")


def test_r3_2_change_unverified_unique_key_cols_and_unverified_date_formats(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_c = tmp_path / "r3_chg.sqlite"
    with closing(sqlite3.connect(db_c)) as conn, conn:
        conn.execute('CREATE TABLE "stores" ("_row" INTEGER, "store_num" INTEGER, "val" REAL)')
        conn.executemany('INSERT INTO "stores" VALUES (?, ?, ?)', [(1, 2020, 10.0), (2, 2024, 20.0)])
        conn.execute('CREATE TABLE "obs_dt" ("_row" INTEGER, "id" TEXT, "raw_dt" TEXT, "dt_iso" TEXT, "val" REAL)')
        conn.executemany(
            'INSERT INTO "obs_dt" VALUES (?, ?, ?, ?, ?)',
            [(1, "O1", "1/1/2020", "2020-01-01", 10.0), (2, "O2", "1/1/2024", "2024-01-01", 20.0)],
        )
    m_st = TableMeta(
        name="stores", original_name="stores.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("store_num", "INTEGER", "Store Num"),
            ColumnMeta("val", "REAL", "Val"),
        ),
        locator_kind="row",
    )
    m_od = TableMeta(
        name="obs_dt", original_name="obs_dt.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("raw_dt", "TEXT", "Raw Date"),
            ColumnMeta("dt_iso", "TEXT", "ISO", unit="iso_date_dmy"),
            ColumnMeta("val", "REAL", "Val"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SC", "stores.csv", "csv", db_c, (m_st,)))]) as sc:
        tf_unv_uk = _table_facts(table="stores", unique_key_cols=("store_num",), unique_keys_verified=False)
        assert compile_plan(
            Understanding((Part("CHANGE", "val", "store", old="2020", new="2024"),), "percentage"),
            (), session=sc, shape=_shape((tf_unv_uk,)),
        ) == (None, "ambiguous_change_period_column")

    m_od_no_iso = TableMeta(
        name="obs_dt", original_name="obs_dt.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("raw_dt", "TEXT", "Raw Label"),
            ColumnMeta("val", "REAL", "Val"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SO", "obs_dt.csv", "csv", db_c, (m_od_no_iso,)))]) as so:
        tf_unv_df = _table_facts(
            table="obs_dt",
            date_formats=({"column": "raw_dt", "pattern": "DMY_SLASH_NO_PAD", "verified": False, "all_match": True},),
        )
        assert compile_plan(
            Understanding((Part("CHANGE", "val", "id", old="2020", new="2024"),), "percentage"),
            (), session=so, shape=_shape((tf_unv_df,)),
        ) == (None, "ambiguous_change_period_column")

    with SqlSession([("S1", SourceSql("SO2", "obs_dt.csv", "csv", db_c, (m_od,)))]) as so2:
        tf_iso_unv = _table_facts(
            table="obs_dt",
            date_formats=(
                {"column": "raw_dt", "pattern": "MIXED", "iso_column": "dt_iso", "verified": False, "all_match": False},
            ),
        )
        out_unv = run_plan_sql(
            Understanding((Part("CHANGE", "val", "id", old="2020", new="2024"),), "percentage"),
            (), session=so2, shape=_shape((tf_iso_unv,)),
        )
        assert (out_unv.used_d4, out_unv.fallback_reason) == (False, "ambiguous_change_period_column")
        tf_iso_ok = _table_facts(
            table="obs_dt",
            date_formats=(
                {"column": "raw_dt", "pattern": "DMY_SLASH_NO_PAD", "iso_column": "dt_iso",
                 "verified": True, "all_match": True},
            ),
        )
        assert run_plan_sql(
            Understanding((Part("CHANGE", "val", "id", old="2020", new="2024"),), "percentage"),
            (), session=so2, shape=_shape((tf_iso_ok,)),
        ).used_d4 is True


def test_r3_3_filter_on_suppressed_markers_table_or_undocumented_bracket_markers(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_s = tmp_path / "r3_supp.sqlite"
    with closing(sqlite3.connect(db_s)) as conn, conn:
        conn.execute(
            'CREATE TABLE "sec_t" ("_row" INTEGER, "id" TEXT, "cat_s" TEXT, "dt_s" TEXT, "val" REAL, "supp_txt" TEXT)'
        )
        conn.executemany(
            'INSERT INTO "sec_t" VALUES (?, ?, ?, ?, ?, ?)',
            [
                (1, "S1", "Alpha", "2024-05-01", 20.0, "15.0"),
                (2, "S2", None, None, None, "[z]"),
            ],
        )
    meta_s = TableMeta(
        name="sec_t", original_name="sec_t.xlsx", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("cat_s", "TEXT", "Cat"),
            ColumnMeta("dt_s", "TEXT", "Date", unit="iso_date"),
            ColumnMeta("val", "REAL", "Val"),
            ColumnMeta("supp_txt", "TEXT", "Supp Txt"),
        ),
        locator_kind="sheet_row",
        sheet_name="S1",
    )
    tf_s = _table_facts(
        table="sec_t",
        null_markers=(
            {"column": "val", "sql_type": "REAL", "markers": ["[c]"], "verified": True, "from_markers_table": True},
            {"column": "cat_s", "sql_type": "TEXT", "markers": ["[c]"], "verified": True, "from_markers_table": True},
            {"column": "dt_s", "sql_type": "TEXT", "markers": ["[c]"], "verified": True, "from_markers_table": True},
            {
                "column": "supp_txt", "sql_type": "TEXT", "markers": ["[z]"],
                "numeric_castable": True, "verified": True, "documented_in_source": False, "from_markers_table": False,
            },
        ),
    )
    with SqlSession([("S1", SourceSql("SS", "sec_t.xlsx", "xlsx", db_s, (meta_s,)))]) as ss:
        for flt, b in (
            (Filter("val", "10", comparator=">"), (Binding(1, 1, (Reading("sec_t", "val"),)),)),
            (
                Filter("cat_s", "Alpha"),
                (Binding(1, 1, (Reading("sec_t", "cat_s"),), (Candidate("sec_t", "cat_s", "Alpha"),), BOUND),),
            ),
            (Filter("dt_s", "2024-05-01"), (Binding(1, 1, (Reading("sec_t", "dt_s"),)),)),
            (Filter("supp_txt", "5", comparator=">"), (Binding(1, 1, (Reading("sec_t", "supp_txt"),)),)),
        ):
            assert compile_plan(
                Understanding((Part("COUNT", "sec_t", "id", filters=(flt,)),), "count"),
                b, session=ss, shape=_shape((tf_s,)),
            ) == (None, "suppressed_markers")


def test_r3_4_exclude_filter_on_text_column_with_null_markers(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_x = tmp_path / "r3_excl.sqlite"
    with closing(sqlite3.connect(db_x)) as conn, conn:
        conn.execute('CREATE TABLE "zones" ("_row" INTEGER, "id" TEXT, "zone" TEXT)')
        conn.executemany(
            'INSERT INTO "zones" VALUES (?, ?, ?)',
            [(1, "Z1", "Urban"), (2, "Z2", "Rural"), (3, "Z3", "?"), (4, "Z4", "n.a."), (5, "Z5", "")],
        )
    meta_x = TableMeta(
        name="zones", original_name="zones.csv", row_count=5,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("zone", "TEXT", "Zone"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SX", "zones.csv", "csv", db_x, (meta_x,)))]) as sx:
        tf_two = _table_facts(
            table="zones",
            null_markers=(
                {
                    "column": "zone", "sql_type": "TEXT", "markers": ["?", "n.a."],
                    "numeric_castable": False, "verified": True, "documented_in_source": True,
                },
            ),
        )
        r_ex = Understanding(
            (Part("COUNT", "zones", "id", filters=(Filter("zone", "Urban", polarity=EXCLUDE),)),), "count",
        )
        # BOUND EXCLUDE on TEXT column must exclude '?', 'n.a.', and '' -> count = 1 ('Rural'); an unbound value is no
        # verified fact and goes back to the agent (review of ctdd/d4-3).
        b_bound = (Binding(1, 1, (Reading("zones", "zone"),), (Candidate("zones", "zone", "Urban"),), BOUND),)
        b_unbound = (Binding(1, 1, (Reading("zones", "zone"),)),)
        out_ex = run_plan_sql(r_ex, b_bound, session=sx, shape=_shape((tf_two,)))
        assert out_ex.used_d4 is True and out_ex.execution is not None
        assert out_ex.execution.values["count"] == 1
        out_unb = run_plan_sql(r_ex, b_unbound, session=sx, shape=_shape((tf_two,)))
        assert out_unb.used_d4 is False and out_unb.fallback_reason == "unverified_filter_value"

        # Single-marker path ("?") also excludes '?' and ''!
        tf_one = _table_facts(
            table="zones",
            null_markers=(
                {
                    "column": "zone", "sql_type": "TEXT", "markers": ["?"],
                    "numeric_castable": False, "verified": True, "documented_in_source": True,
                },
            ),
        )
        out_one = run_plan_sql(r_ex, b_bound, session=sx, shape=_shape((tf_one,)))
        assert out_one.used_d4 is True and out_one.execution is not None
        assert out_one.execution.values["count"] == 2  # 'Rural' + 'n.a.' when only '?' is a marker

        # Unverified null_markers on filtered TEXT column fails closed!
        tf_unv = _table_facts(
            table="zones",
            null_markers=({"column": "zone", "sql_type": "TEXT", "markers": ["?"], "verified": False},),
        )
        assert compile_plan(r_ex, b_bound, session=sx, shape=_shape((tf_unv,))) == (None, "unverified_null_markers")


def test_r3_5_mk_guards_do_not_mask_multiple_rows_in_change_share_and_cte_value(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_m = tmp_path / "r3_mask.sqlite"
    with closing(sqlite3.connect(db_m)) as conn, conn:
        conn.execute(
            'CREATE TABLE "amb_q" ('
            '"_row" INTEGER, "grp" TEXT, "yr" INTEGER, '
            '"v_2020" TEXT, "v_2024" TEXT, "part_q" TEXT, "tot_q" TEXT, "val_q" TEXT'
            ')'
        )
        conn.executemany(
            'INSERT INTO "amb_q" VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            [
                (1, "G1", 2020, "?", "?", "?", "100", "?"),
                (2, "G1", 2020, "10", "20", "25", "100", "50"),
                (3, "G1", 2024, "10", "20", "25", "100", "80"),
                (4, "G_ONE_Q", 2020, "?", "20", "?", "100", "?"),
                (5, "G_ONE_Q", 2024, "10", "20", "25", "100", "80"),
            ],
        )
    meta_m = TableMeta(
        name="amb_q", original_name="amb_q.csv", row_count=5,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("grp", "TEXT", "Group"),
            ColumnMeta("yr", "INTEGER", "Year"),
            ColumnMeta("v_2020", "TEXT", "V 2020"),
            ColumnMeta("v_2024", "TEXT", "V 2024"),
            ColumnMeta("part_q", "TEXT", "Part Q"),
            ColumnMeta("tot_q", "TEXT", "Total Q"),
            ColumnMeta("val_q", "TEXT", "Val Q"),
        ),
        locator_kind="row",
    )
    nms = tuple(
        {
            "column": col_n, "sql_type": "TEXT", "markers": ["?"],
            "numeric_castable": True, "verified": True, "documented_in_source": True,
        }
        for col_n in ("v_2020", "v_2024", "part_q", "tot_q", "val_q")
    )
    tf_wide = _table_facts(
        table="amb_q",
        wide_year_groups=(("v", "2020", "2024", ""),),
        null_markers=nms,
        total_columns=(SimpleNamespace(column="tot_q", components=("part_q",), verified_sum=True, verified=True),),
    )
    tf_long = _table_facts(table="amb_q", unique_key_cols=("grp", "yr"), null_markers=nms)

    with SqlSession([("S1", SourceSql("SMQ", "amb_q.csv", "csv", db_m, (meta_m,)))]) as smq:
        smq._long_tables = {"amb_q": SimpleNamespace(kind="year_rows", value_cols=("val_q",), key_col="yr")}
        b_g1_2020 = (
            Binding(1, 1, (Reading("amb_q", "grp"),), (Candidate("amb_q", "grp", "G1"),), BOUND),
            Binding(1, 2, (Reading("amb_q", "yr"),)),
        )
        b_one_2020 = (
            Binding(1, 1, (Reading("amb_q", "grp"),), (Candidate("amb_q", "grp", "G_ONE_Q"),), BOUND),
            Binding(1, 2, (Reading("amb_q", "yr"),)),
        )

        # 1. Wide CHANGE: G1 at yr=2020 has 2 rows ('?' and '10') -> MUST fail closed with "multiple_rows"!
        out_wc_multi = run_plan_sql(
            Understanding(
                (
                    Part(
                        "CHANGE", "v", "grp", old="2020", new="2024",
                        filters=(Filter("grp", "G1"), Filter("yr", "2020")),
                    ),
                ),
                "percentage",
            ),
            b_g1_2020, session=smq, shape=_shape((tf_wide,)),
        )
        assert (out_wc_multi.used_d4, out_wc_multi.fallback_reason) == (False, "multiple_rows")

        # Wide CHANGE: G_ONE_Q at yr=2020 has 1 row with v_2020='?' -> MUST fail closed with "null_result"!
        out_wc_null = run_plan_sql(
            Understanding(
                (
                    Part(
                        "CHANGE", "v", "grp", old="2020", new="2024",
                        filters=(Filter("grp", "G_ONE_Q"), Filter("yr", "2020")),
                    ),
                ),
                "percentage",
            ),
            b_one_2020, session=smq, shape=_shape((tf_wide,)),
        )
        assert (out_wc_null.used_d4, out_wc_null.fallback_reason) == (False, "null_result")

        # 2. Long 2-period CHANGE: G1 has 2 rows in 2020 -> COUNT(*) = 2 -> "null_result"!
        out_lc_multi = run_plan_sql(
            Understanding(
                (Part("CHANGE", "val_q", "grp", old="2020", new="2024", filters=(Filter("grp", "G1"),)),),
                "percentage",
            ),
            (b_g1_2020[0],), session=smq, shape=_shape((tf_long,)),
        )
        assert (out_lc_multi.used_d4, out_lc_multi.fallback_reason) == (False, "null_result")

        # Long 2-period CHANGE: G_ONE_Q has 1 row in 2020 with val_q='?' -> "null_result" (NOT 0.0 -> division_by_zero)!
        out_lc_null = run_plan_sql(
            Understanding(
                (Part("CHANGE", "val_q", "grp", old="2020", new="2024", filters=(Filter("grp", "G_ONE_Q"),)),),
                "percentage",
            ),
            (b_one_2020[0],), session=smq, shape=_shape((tf_long,)),
        )
        assert (out_lc_null.used_d4, out_lc_null.fallback_reason) == (False, "null_result")

        # 3. Single-row SHARE (total_columns): G1 at yr=2020 has 2 rows -> "multiple_rows"; G_ONE_Q -> "null_result"!
        out_sh_multi = run_plan_sql(
            Understanding(
                (Part("SHARE", "part_q", "grp", filters=(Filter("grp", "G1"), Filter("yr", "2020"))),),
                "percentage",
            ),
            b_g1_2020, session=smq, shape=_shape((tf_wide,)),
        )
        assert (out_sh_multi.used_d4, out_sh_multi.fallback_reason) == (False, "multiple_rows")

        out_sh_null = run_plan_sql(
            Understanding(
                (Part("SHARE", "part_q", "grp", filters=(Filter("grp", "G_ONE_Q"), Filter("yr", "2020"))),),
                "percentage",
            ),
            b_one_2020, session=smq, shape=_shape((tf_wide,)),
        )
        assert (out_sh_null.used_d4, out_sh_null.fallback_reason) == (False, "null_result")

        # 4. CTE VALUE (in PAIR): G1 at yr=2020 has 2 rows -> "null_result"; G_ONE_Q at yr=2020 ('?') -> "null_result"!
        for flt_g, b_g in (("G1", b_g1_2020), ("G_ONE_Q", b_one_2020)):
            out_pair = run_plan_sql(
                Understanding(
                    (
                        Part("VALUE", "val_q", "grp", filters=(Filter("grp", flt_g), Filter("yr", "2020"))),
                        Part("VALUE", "val_q", "grp", filters=(Filter("grp", "G1"), Filter("yr", "2024"))),
                    ),
                    "decimal",
                ),
                (
                    *b_g,
                    Binding(2, 1, (Reading("amb_q", "grp"),), (Candidate("amb_q", "grp", "G1"),), BOUND),
                    Binding(2, 2, (Reading("amb_q", "yr"),)),
                ),
                session=smq, shape=_shape((tf_long,)),
            )
            assert (out_pair.used_d4, out_pair.fallback_reason) == (False, "null_result")


def test_r3_6_omitted_nm_sql_type_and_prefixed_gtfs_trips_table(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_o = tmp_path / "r3_omit.sqlite"
    with closing(sqlite3.connect(db_o)) as conn, conn:
        conn.execute('CREATE TABLE "t_omit" ("_row" INTEGER, "id" TEXT, "txt_num" TEXT)')
        conn.executemany('INSERT INTO "t_omit" VALUES (?, ?, ?)', [(1, "A", "10.5"), (2, "B", "?")])
        conn.execute('CREATE TABLE "trips" ("_row" INTEGER, "trip_id" TEXT, "service_id" TEXT)')
        conn.execute('INSERT INTO "trips" VALUES (1, \'T1\', \'S1\')')
    m_om = TableMeta(
        name="t_omit", original_name="t_omit.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "ID"),
            ColumnMeta("txt_num", "TEXT", "Txt Num"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SO", "t_omit.csv", "csv", db_o, (m_om,)))]) as so:
        # Omitted "sql_type" in null_markers dict on TEXT column must still fall back to col.sql_type ("TEXT")!
        tf_om = _table_facts(
            table="t_omit",
            null_markers=(
                {"column": "txt_num", "markers": ["?"], "numeric_castable": True, "verified": True},
            ),
        )
        out_avg = run_plan_sql(
            Understanding((Part("AVG", "txt_num", "id"),), "decimal"), (), session=so, shape=_shape((tf_om,)),
        )
        assert out_avg.used_d4 is True and out_avg.execution is not None
        assert out_avg.execution.values["value"] == pytest.approx(10.5)

        # Truthy non-bool numeric_castable="yes" must NOT be trusted (strict `is True`)!
        tf_str_nc = _table_facts(
            table="t_omit",
            null_markers=(
                {"column": "txt_num", "markers": ["?"], "numeric_castable": "yes", "verified": True},
            ),
        )
        assert compile_plan(
            Understanding((Part("AVG", "txt_num", "id"),), "decimal"), (), session=so, shape=_shape((tf_str_nc,)),
        ) == (None, "non_castable_text_measure")

    # Multi-source prefixed GTFS table s2_trips (original_name="trips.txt") with unverified GtfsShapeFacts!
    m_tr1 = TableMeta(
        name="trips", original_name="trips.txt", row_count=1,
        columns=(ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("trip_id", "TEXT", "trip_id"),
                 ColumnMeta("service_id", "TEXT", "service_id")),
        locator_kind="row",
    )
    with SqlSession([
        ("S1", SourceSql("G1", "f1.zip", "gtfs", db_o, (m_tr1,))),
        ("S2", SourceSql("G2", "f2.zip", "gtfs", db_o, (m_tr1,))),
    ]) as sg2:
        bad_gf = SimpleNamespace(
            verified=False, calendar_table="s2_calendar", calendar_dates_table="s2_calendar_dates",
            range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=0,
            active_services_view="", active_services_date_col="", trips_view="", trips_has_route_short_name=False,
            direction_values=(),
        )
        assert compile_plan(
            Understanding((Part("VALUE", "service_id", "trip", table="s2_trips"),), "text"),
            (), session=sg2, shape=_shape(gtfs=(bad_gf,)),
        ) == (None, "unverified_gtfs_facts")


def _unwrap_d4_chunks(obj: object) -> object:
    if isinstance(obj, dict):
        if set(obj) == {"_chunks"} and isinstance(obj["_chunks"], list):
            return "".join(str(x) for x in obj["_chunks"])
        return {k: _unwrap_d4_chunks(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unwrap_d4_chunks(x) for x in obj]
    return obj


def _write_d4_src(data_dir, name: str, raw: bytes, sid: str):
    import hashlib
    from genai_skopje.dataset import Source

    rel = f"sources/{name}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, rel, "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def _det_d4_zip(members: dict[str, bytes]) -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, raw in members.items():
            zi = zipfile.ZipInfo(path, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, raw)
    return buf.getvalue()


def test_d41_default_off_matches_merged_base_snapshot_and_zero_calls(tmp_path, monkeypatch) -> None:
    import io
    import json
    from pathlib import Path
    from answering.answerfixtures import chat, ready, run_settings
    from genai_skopje.answering.config import load_answering_settings
    from genai_skopje.answering.prompts import load_prompts
    from genai_skopje.answering.run import RunInputs, run_questions
    from genai_skopje.dataset import Question
    from genai_skopje.model.server import ModelServer
    import genai_skopje.sql.agent as sql_agent_mod
    import genai_skopje.sql.plan_sql as plan_sql_mod
    from model.fakeserver import FakeServer
    from packing.packingfixtures import xlsx

    defaults = load_answering_settings()
    assert defaults.sql_plan_execute is False
    assert defaults.sql_plan_answer_only is True
    assert defaults.sql_plan_max_parts == 6

    def _forbidden(*_a: object, **_kw: object) -> object:
        raise AssertionError("D4 compiler/executor must NEVER be called when sql_plan_execute is False!")

    monkeypatch.setattr(plan_sql_mod, "compile_plan", _forbidden)
    monkeypatch.setattr(plan_sql_mod, "execute_compiled_plan", _forbidden)
    monkeypatch.setattr(plan_sql_mod, "run_plan_sql", _forbidden)
    for attr in ("compile_plan", "execute_compiled_plan", "run_plan_sql"):
        if hasattr(sql_agent_mod, attr):
            monkeypatch.setattr(sql_agent_mod, attr, _forbidden)

    snap_path = Path(__file__).resolve().parent / "fixtures" / "d4_merged_base_snapshot.json"
    expected = _unwrap_d4_chunks(json.loads(snap_path.read_text(encoding="utf-8")))
    assert isinstance(expected, dict)

    actual: dict[str, object] = {}

    def _exec_case(
        name: str,
        files: list[tuple[str, bytes, str]],
        q: Question,
        replies: list[dict],
        **overrides: object,
    ) -> None:
        sc_dir = tmp_path / name
        data_dir = sc_dir / "data"
        out_dir = sc_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        sources = [_write_d4_src(data_dir, fn, raw, sid) for fn, raw, sid in files]
        manifest = {s.source_id: s for s in sources}
        srv = FakeServer()
        try:
            ready(srv, *[chat(json.dumps(r, ensure_ascii=False)) for r in replies])
            settings = run_settings(srv.url, **overrides)
            assert settings.answering.sql_plan_execute is False
            inputs = RunInputs(
                data_dir, sc_dir / "cache", manifest, settings, load_prompts(), "a" * 40, "gpu", "plat",
            )
            code = run_questions(
                [q], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None,
            )
            assert code == 0
            preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
            log_entries = [
                json.loads(ln) for ln in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            ans_entries = [e for e in log_entries if e.get("type") == "answer"]
            assert len(ans_entries) == 1
            assert not any(k.startswith("d4_") for k in ans_entries[0]["counters"])
            actual[name] = {
                "bodies": list(srv.bodies("/api/chat")),
                "predictions": preds,
                "answer_log": ans_entries[0],
            }
        finally:
            srv.close()

    _exec_case(
        "default_multi_csv",
        [
            ("parks.csv", b"park_id,park_name,area_ha\nP1,Meadow,12.5\nP2,Grove,7.0\n", "SRC_P"),
            ("trees.csv", b"tree_id,park_id,height_m\nT1,P1,14.2\nT2,P2,11.0\n", "SRC_T"),
        ],
        Question("q_csv", "c1", "parks", "What is the area_ha of Meadow park?", "", ("SRC_P", "SRC_T")),
        [
            {"action": "sql", "query": "SELECT _row, area_ha FROM parks WHERE park_name = 'Meadow'"},
            {"action": "answer", "text": "The area_ha of Meadow park is 12.5."},
        ],
    )

    wb_ops = xlsx({"Ops": {1: ["Region", "Trips"], 2: ["North", 120], 3: ["South", 80]}})
    _exec_case(
        "default_workbook_doc",
        [
            ("ops.xlsx", wb_ops, "SRC_WB"),
            ("notes.txt", b"Audit note: North and South trips were verified in June 2026.\n", "SRC_DOC"),
        ],
        Question(
            "q_wb", "c1", "transit",
            "How many trips were recorded in North according to Ops and the audit note?",
            "", ("SRC_WB", "SRC_DOC"),
        ),
        [
            {"action": "sql", "query": "SELECT _row, trips FROM ops WHERE region = 'North'"},
            {"action": "answer", "text": "North recorded 120 trips."},
        ],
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
    _exec_case(
        "default_geojson",
        [("zones.geojson", gj_bytes, "SRC_GJ")],
        Question("q_gj", "c1", "geo", "How many zones are in zones.geojson?", "", ("SRC_GJ",)),
        [
            {"action": "sql", "query": "SELECT MIN(_row) AS r, COUNT(*) AS n FROM zones"},
            {"action": "answer", "text": "There are 2 zones."},
        ],
    )

    gtfs_bytes = _det_d4_zip({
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
    _exec_case(
        "default_gtfs",
        [("transit.zip", gtfs_bytes, "SRC_GTFS")],
        Question("q_gtfs", "c1", "transit", "How many scheduled trips run on 2026-03-10?", "", ("SRC_GTFS",)),
        [
            {
                "action": "sql",
                "query": (
                    "SELECT MIN(t._row) AS r, COUNT(*) AS n FROM trips AS t "
                    "WHERE t.service_id IN (SELECT service_id FROM gtfs_active_services WHERE iso_date = '2026-03-10')"
                ),
            },
            {"action": "answer", "text": "There are 2 scheduled trips on 2026-03-10."},
        ],
    )

    _exec_case(
        "d1_d3_csv_sum",
        [(
            "parks_d.csv",
            b"park_id,district,area_ha\nP1,North,12.5\nP2,North,7.5\nP3,South,5.0\n",
            "SRC_PD",
        )],
        Question(
            "q_d13_csv", "c1", "parks",
            "What is the total area_ha of parks in North district?", "", ("SRC_PD",),
        ),
        [
            {
                "parts": [{
                    "op": "SUM",
                    "measure": "area_ha",
                    "entity": "park",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "decimal",
                "decimals": 1,
            },
            {"action": "sql", "query": "SELECT SUM(area_ha) AS total_ha FROM parks_d WHERE district = 'North'"},
            {"action": "answer", "text": "The total area_ha of parks in North district is 20.0."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
    )

    wb_energy = xlsx({
        "energy_blocks": {
            1: ["Vantaa", "gwh_2019", "gwh_2024"],
            2: ["Heating", 100.0, 90.0],
            3: ["Electricity", 50.0, 45.0],
            4: ["Transport", 30.0, 27.0],
            5: ["Yhteensä", 180.0, 162.0],
            7: ["Espoo", "gwh_2019", "gwh_2024"],
            8: ["Heating", 80.0, 70.0],
            9: ["Electricity", 40.0, 35.0],
            10: ["Transport", 20.0, 15.0],
            11: ["Yhteensä", 140.0, 120.0],
        },
    })
    _exec_case(
        "d1_d3_xlsx_block",
        [("energy_blocks.xlsx", wb_energy, "SRC_EN")],
        Question(
            "q_d13_wb", "c1", "energy",
            "By how much did total energy consumption in Vantaa change between 2019 and 2024 in GWh?",
            "", ("SRC_EN",),
        ),
        [
            {
                "parts": [{
                    "op": "CHANGE",
                    "measure": "total energy consumption",
                    "entity": "city",
                    "old": "2019",
                    "new": "2024",
                    "filters": [{"column": "city", "value": "Vantaa", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "decimal",
                "decimals": 1,
            },
            {
                "action": "sql",
                "query": (
                    "SELECT _row, (gwh_2024 - gwh_2019) AS diff "
                    "FROM energy_blocks WHERE _block = 'Vantaa' AND row_label = 'Yhteensä'"
                ),
            },
            {"action": "answer", "text": "Total energy consumption in Vantaa changed by -18.0 GWh."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
    )
    assert actual == expected


def _run_d4_e2e(
    tmp_path,
    sub: str,
    files: list[tuple[str, bytes, str]],
    question,
    replies: list[dict],
    **overrides: object,
) -> tuple[int, dict, list[dict], list[object]]:
    import io
    import json
    from answering.answerfixtures import chat, ready, run_settings
    from genai_skopje.answering.prompts import load_prompts
    from genai_skopje.answering.run import RunInputs, run_questions
    from genai_skopje.model.server import ModelServer
    from model.fakeserver import FakeServer

    sc_dir = tmp_path / sub
    data_dir = sc_dir / "data"
    out_dir = sc_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [_write_d4_src(data_dir, fn, raw, sid) for fn, raw, sid in files]
    manifest = {s.source_id: s for s in sources}
    trace_path = overrides.pop("trace_path", None)
    srv = FakeServer()
    try:
        ready(srv, *[chat(json.dumps(r, ensure_ascii=False)) for r in replies])
        settings = run_settings(srv.url, **overrides)
        inputs = RunInputs(
            data_dir, sc_dir / "cache", manifest, settings, load_prompts(), "a" * 40, "gpu", "plat",
            trace=trace_path,
        )
        code = run_questions(
            [question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
            out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None,
        )
        preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
        log_entries = [
            json.loads(ln) for ln in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        bodies = list(srv.bodies("/api/chat"))
        return code, preds, log_entries, bodies
    finally:
        srv.close()


def test_d46_telemetry_counters_and_summarize_d4_run_log(tmp_path) -> None:
    import json
    from genai_skopje.sql.plan_sql import D4Outcome, _sanitize_log_code, summarize_d4_run_log

    assert _sanitize_log_code("  Count-Type! ") == "count_type"
    assert _sanitize_log_code("99_bad") == "c_99_bad"
    assert _sanitize_log_code("!!!") == "unknown"

    ok_out = D4Outcome(used_d4=True, answer_type="count")
    assert ok_out.to_run_counters() == {
        "d4_evaluated": 1,
        "d4_executed": 1,
        "d4_fallback": 0,
        "d4_answer_type": ["count"],
        "d4_fallback_reason": [],
    }
    fb_out = D4Outcome(used_d4=False, answer_type="change", fallback_reason="op_mismatch")
    assert fb_out.to_run_counters() == {
        "d4_evaluated": 1,
        "d4_executed": 0,
        "d4_fallback": 1,
        "d4_answer_type": ["change"],
        "d4_fallback_reason": ["op_mismatch"],
    }
    empty_t = D4Outcome(used_d4=False, answer_type="", fallback_reason="")
    assert empty_t.to_run_counters() == {
        "d4_evaluated": 1,
        "d4_executed": 0,
        "d4_fallback": 1,
        "d4_answer_type": [],
        "d4_fallback_reason": ["unknown"],
    }

    log_file = tmp_path / "sample_run.jsonl"
    raw_lines = [
        json.dumps({"type": "run", "commit": "a" * 40}),
        "",
        json.dumps({"type": "call_start", "id": "q1", "num_predict": 600, "estimate": 200}),
        json.dumps({"type": "answer", "id": "q_doc", "status": "ok", "calls": 1, "tokens": 20, "counters": {
            "d4_evaluated": 0, "d4_executed": 0, "d4_fallback": 0, "d4_answer_type": [], "d4_fallback_reason": [],
        }}),
        json.dumps({"type": "answer", "id": "q1", "status": "ok", "calls": 2, "tokens": 40, "counters": {
            "d4_evaluated": 1, "d4_executed": 1, "d4_fallback": 0,
            "d4_answer_type": ["count"], "d4_fallback_reason": [],
        }}),
        json.dumps({"type": "answer", "id": "q2", "status": "ok", "calls": 3, "tokens": 90, "counters": {
            "d4_evaluated": 1, "d4_executed": 0, "d4_fallback": 1,
            "d4_answer_type": ["change"], "d4_fallback_reason": ["op_mismatch"],
        }}),
        json.dumps({"type": "answer", "id": "q3", "status": "ok", "calls": 3, "tokens": 80, "counters": {
            "d4_evaluated": 1, "d4_executed": 0, "d4_fallback": 1,
            "d4_answer_type": [], "d4_fallback_reason": [],
        }}),
    ]
    log_file.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    st_from_path = summarize_d4_run_log(log_file)
    st_from_str = summarize_d4_run_log(str(log_file))
    assert st_from_path.to_dict() == st_from_str.to_dict() == {
        "d4_evaluated": 3,
        "d4_executed": 1,
        "d4_fallback": 2,
        "d4_by_answer_type": {
            "change": {"d4": 0, "fallback": 1},
            "count": {"d4": 1, "fallback": 0},
            "unknown": {"d4": 0, "fallback": 1},
        },
        "d4_by_fallback_reason": {
            "op_mismatch": 1,
            "unknown": 1,
        },
    }
    # Direct counters mapping iterable (including string-valued legacy counters) also works:
    st_direct = summarize_d4_run_log([ok_out.to_counters(), fb_out.to_counters(), {"other": 1}])
    assert (st_direct.evaluated, st_direct.d4_executed, st_direct.agent_fallback) == (2, 1, 1)


def test_d46_e2e_happy_path_shape_reuse_and_shape_off_mode(tmp_path, monkeypatch) -> None:
    from genai_skopje.dataset import Question
    import genai_skopje.sql.agent as sql_agent_mod
    from genai_skopje.sql.shape_notes import build_shape_notes as real_build_shape
    from packing.packingfixtures import xlsx

    shape_calls: list[int] = []

    def _counted_shape(*args, **kwargs):
        shape_calls.append(1)
        return real_build_shape(*args, **kwargs)

    monkeypatch.setattr(sql_agent_mod, "build_shape_notes", _counted_shape)

    wb_energy = xlsx({
        "energy_blocks": {
            1: ["Energy consumption (GWh)"],
            2: ["Vantaa", "2019", "2021", "2024"],
            3: ["Heating", 100.0, 95.0, 90.0],
            4: ["Electricity", 50.0, 48.0, 45.0],
            5: ["Transport", 30.0, 28.0, 27.0],
            6: ["Yhteensä", 180.0, 171.0, 162.0],
            8: ["Espoo", "2019", "2021", "2024"],
            9: ["Heating", 80.0, 75.0, 70.0],
            10: ["Electricity", 40.0, 38.0, 35.0],
            11: ["Transport", 20.0, 18.0, 15.0],
            12: ["Yhteensä", 140.0, 131.0, 120.0],
        },
    })
    q_wb = Question(
        "q_wb_d4", "c1", "energy",
        "By how much did total energy consumption in Vantaa change between 2019 and 2024 in GWh (1 decimal)?",
        "Report signed change in GWh.", ("SRC_EN",),
    )
    u_reply = {
        "parts": [{
            "op": "CHANGE",
            "measure": "total energy consumption in GWh",
            "entity": "city",
            "old": "2019",
            "new": "2024",
            "filters": [{"column": "city", "value": "Vantaa", "polarity": "include", "comparator": "="}],
            "depends_on": [],
        }],
        "answer_type": "decimal",
        "decimals": 1,
    }
    # 1. With sql_shape_notes=True + sql_plan_execute=True: build_shape_notes is called ONCE and reused!
    code, preds, logs, bodies = _run_d4_e2e(
        tmp_path, "d4_on_shape_on",
        [("energy_blocks.xlsx", wb_energy, "SRC_EN")],
        q_wb,
        [
            u_reply,
            {"action": "answer", "text": "Total energy consumption in Vantaa changed by -18.0 GWh (-10.0%)."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
    )
    assert code == 0
    assert len(shape_calls) == 1
    assert len(bodies) == 2  # 1 understand + 1 answer_only (0 SQL-writing LLM calls!)
    assert preds["q_wb_d4"]["answer"] == "Total energy consumption in Vantaa changed by -18.0 GWh (-10.0%)."
    ev = preds["q_wb_d4"]["evidence"]
    assert len(ev) == 1 and "SRC_EN | energy_blocks.xlsx, energy_blocks row 6 |" in ev[0]
    ans_cnt = [e for e in logs if e.get("type") == "answer"][0]["counters"]
    assert ans_cnt["d4_evaluated"] == 1
    assert ans_cnt["d4_executed"] == 1
    assert ans_cnt["d4_fallback"] == 0
    assert ans_cnt["d4_answer_type"] == ["change"]
    assert ans_cnt["d4_fallback_reason"] == []
    assert ans_cnt["sql_calls"] == 1 and ans_cnt["sql_ok"] == 1
    assert ans_cnt["shape_notes_enabled"] == 1 and ans_cnt["shape_notes_tokens"] > 0

    # 2. With sql_shape_notes=False + sql_plan_execute=True: D4 still computes verified facts internally,
    # logging no shape_notes counters (they are logged only with sql_shape_notes on)!
    shape_calls.clear()
    code2, preds2, logs2, bodies2 = _run_d4_e2e(
        tmp_path, "d4_on_shape_off",
        [("energy_blocks.xlsx", wb_energy, "SRC_EN")],
        q_wb,
        [
            u_reply,
            {"action": "answer", "text": "Total energy consumption in Vantaa changed by -18.0 GWh (-10.0%)."},
        ],
        sql_understand=True,
        sql_shape_notes=False,
        sql_plan_execute=True,
    )
    assert code2 == 0 and len(shape_calls) == 1 and len(bodies2) == 2
    cnt2 = [e for e in logs2 if e.get("type") == "answer"][0]["counters"]
    assert cnt2["d4_executed"] == 1 and "shape_notes_enabled" not in cnt2 and "shape_notes_tokens" not in cnt2

    # 3. With sql_plan_answer_only=False: D4 seeds the verified SQL turn into _run_sql_loop, which reviews & answers!
    code3, preds3, logs3, bodies3 = _run_d4_e2e(
        tmp_path, "d4_review_turn",
        [("energy_blocks.xlsx", wb_energy, "SRC_EN")],
        q_wb,
        [
            u_reply,
            {"action": "answer", "text": "Total energy consumption in Vantaa changed by -18.0 GWh (-10.0%)."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
        sql_plan_answer_only=False,
    )
    assert code3 == 0 and len(bodies3) == 2
    cnt3 = [e for e in logs3 if e.get("type") == "answer"][0]["counters"]
    assert cnt3["d4_executed"] == 1 and cnt3["sql_calls"] == 1


def test_d46_e2e_fallbacks_provenance_rollback_docs_and_safety_net(tmp_path) -> None:
    from genai_skopje.dataset import Question

    # 1. Pure document question (no_tables) with sql_plan_execute=True logs d4_evaluated=0 cleanly.
    code_doc, _, logs_doc, _ = _run_d4_e2e(
        tmp_path, "pure_doc",
        [("memo.txt", b"Annual budget was 42 million EUR in 2025.\n", "SRC_MEMO")],
        Question("q_pure_doc", "c1", "doc", "What was the annual budget in 2025?", "", ("SRC_MEMO",)),
        [{"answer": "The annual budget in 2025 was 42 million EUR.", "citations": [{"label": "E1", "claim": "42"}]}],
        sql_understand=True,
        sql_plan_execute=True,
    )
    assert code_doc == 0
    cnt_doc = [e for e in logs_doc if e.get("type") == "answer"][0]["counters"]
    assert cnt_doc["d4_evaluated"] == 0 and cnt_doc["d4_executed"] == 0 and cnt_doc["d4_fallback"] == 0

    # 2. Missing understanding (Phase 1 exhausted without valid JSON) -> fallback "missing_understanding".
    csv_p = b"park_id,district,area_size\nP1,North,10.0\nP2,North,10.0\nP3,South,5.0\n"
    code_mu, _, logs_mu, _ = _run_d4_e2e(
        tmp_path, "missing_u",
        [("parks.csv", csv_p, "SRC_P")],
        Question("q_mu", "c1", "parks", "How many parks are in North?", "", ("SRC_P",)),
        [
            {"bad_phase1": 1},
            {"action": "sql", "query": "SELECT _row, park_id FROM parks WHERE district = 'North'"},
            {"action": "answer", "text": "There are 2 parks in North."},
        ],
        sql_understand=True,
        understand_max_attempts=1,
        sql_plan_execute=True,
    )
    assert code_mu == 0
    cnt_mu = [e for e in logs_mu if e.get("type") == "answer"][0]["counters"]
    assert (cnt_mu["d4_evaluated"], cnt_mu["d4_fallback"], cnt_mu["d4_fallback_reason"]) == (
        1, 1, ["missing_understanding"],
    )

    # 3. Standalone document passages present -> skips D4 with "doc_passages_required" and 0 wasted calls!
    code_hyb, _, logs_hyb, bodies_hyb = _run_d4_e2e(
        tmp_path, "hybrid_doc",
        [
            ("parks.csv", csv_p, "SRC_P"),
            ("audit.txt", b"Audit note: North district parks were inspected on 15 May 2026.\n", "SRC_AUD"),
        ],
        Question(
            "q_hyb", "c1", "parks",
            "How many parks are in North according to parks.csv and the audit note?",
            "", ("SRC_P", "SRC_AUD"),
        ),
        [
            {
                "parts": [{
                    "op": "COUNT", "measure": "parks", "entity": "park",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "count",
                "decimals": None,
            },
            {"action": "sql", "query": "SELECT _row, park_id FROM parks WHERE district = 'North'"},
            {"action": "answer", "text": "There are 2 parks in North."},
        ],
        sql_understand=True,
        sql_plan_execute=True,
    )
    assert code_hyb == 0 and len(bodies_hyb) == 3
    cnt_hyb = [e for e in logs_hyb if e.get("type") == "answer"][0]["counters"]
    assert cnt_hyb["d4_fallback_reason"] == ["doc_passages_required"]

    # 4. Post-check D4 failure (`multiple_rows` on VALUE returning rows 1 & 2 from SRC_WRONG):
    # MUST roll back `session._query_batches` so SRC_WRONG NEVER leaks into fallback SQL provenance!
    code_rb, preds_rb, logs_rb, _ = _run_d4_e2e(
        tmp_path, "prov_rollback",
        [
            ("parks.csv", csv_p, "SRC_WRONG"),
            ("official.csv", b"region,total_parks\nSouth,5\n", "SRC_RIGHT"),
        ],
        Question("q_rb", "c1", "parks", "What is the park value for North?", "", ("SRC_WRONG", "SRC_RIGHT")),
        [
            {
                "parts": [{
                    "op": "VALUE", "measure": "area_size", "entity": "park", "table": "parks",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "decimal",
                "decimals": 1,
            },
            {"action": "sql", "query": "SELECT _row, total_parks FROM official WHERE region = 'South'"},
            {"action": "answer", "text": "The value is 5."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
    )
    assert code_rb == 0
    ev_rb = preds_rb["q_rb"]["evidence"]
    assert len(ev_rb) == 1 and ev_rb[0].startswith("SRC_RIGHT | official.csv, row 1 |")
    cnt_rb = [e for e in logs_rb if e.get("type") == "answer"][0]["counters"]
    assert cnt_rb["d4_fallback"] == 1 and cnt_rb["d4_fallback_reason"] == ["multiple_rows"]
    assert cnt_rb["sql_calls"] == 1  # failed D4 query did NOT inflate fallback sql_calls!

    # 5. `answer_only` safety net — abstention ("The data is not available.") even on a `yes_no` question
    # rolls back D4 and falls back cleanly to `_run_sql_loop` with `answer_only_abstention`!
    code_abs, preds_abs, logs_abs, bodies_abs = _run_d4_e2e(
        tmp_path, "ao_abstain",
        [("parks.csv", csv_p, "SRC_P")],
        Question(
            "q_abs", "c1", "parks",
            "Are there more parks in North than in South? Give both counts.", "", ("SRC_P",),
        ),
        [
            {
                "parts": [
                    {
                        "op": "COUNT", "measure": "parks", "entity": "park",
                        "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                        "depends_on": [],
                    },
                    {
                        "op": "COUNT", "measure": "parks", "entity": "park",
                        "filters": [{"column": "district", "value": "South", "polarity": "include", "comparator": "="}],
                        "depends_on": [],
                    },
                    {
                        "op": "COMPARE", "measure": "parks", "entity": "park",
                        "compare": {"lhs": "(1)", "op": ">", "rhs": "(2)"},
                        "depends_on": [1, 2],
                    },
                ],
                "answer_type": "yes_no",
                "decimals": None,
            },
            # D4 answer_only reply tries to abstain -> safety net rejects and falls back to _run_sql_loop!
            {"action": "answer", "text": "The data is not available in the supplied sources."},
            {"action": "sql", "query": "SELECT district, COUNT(*) AS n FROM parks GROUP BY district"},
            {"action": "answer", "text": "Yes, North has 2 parks compared to 1 in South."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
    )
    assert code_abs == 0 and len(bodies_abs) == 4
    assert preds_abs["q_abs"]["answer"] == "Yes, North has 2 parks compared to 1 in South."
    cnt_abs = [e for e in logs_abs if e.get("type") == "answer"][0]["counters"]
    assert cnt_abs["d4_executed"] == 0 and cnt_abs["d4_fallback"] == 1
    assert cnt_abs["d4_fallback_reason"] == ["answer_only_abstention"]

    # 6. `answer_only` safety net — hallucinated number (`999`) triggers `answer_only_check_failed` & falls back!
    code_hal, preds_hal, logs_hal, _ = _run_d4_e2e(
        tmp_path, "ao_halluc",
        [("parks.csv", csv_p, "SRC_P")],
        Question("q_hal", "c1", "parks", "How many parks are in North?", "", ("SRC_P",)),
        [
            {
                "parts": [{
                    "op": "COUNT", "measure": "parks", "entity": "park",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "count",
                "decimals": None,
            },
            {"action": "answer", "text": "There are 999 parks in North."},
            {"action": "sql", "query": "SELECT COUNT(*) AS n FROM parks WHERE district = 'North'"},
            {"action": "answer", "text": "There are 2 parks in North."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
    )
    assert code_hal == 0
    assert preds_hal["q_hal"]["answer"] == "There are 2 parks in North."
    cnt_hal = [e for e in logs_hal if e.get("type") == "answer"][0]["counters"]
    assert cnt_hal["d4_fallback_reason"] == ["answer_only_check_failed"]


def test_d46_e2e_edge_branches_no_reply_empty_missing_prov_and_tight_ctx(tmp_path, monkeypatch) -> None:
    from genai_skopje.dataset import Question
    import genai_skopje.sql.agent as sql_agent_mod
    from genai_skopje.sql.engine import SqlResult
    from genai_skopje.sql.plan_sql import CompiledPlan, D4Outcome, ExecutedPlan

    csv_p = b"park_id,district,area_size\nP1,North,10.5\nP2,North,9.5\n"
    u_cnt = {
        "parts": [{
            "op": "COUNT", "measure": "parks", "entity": "park",
            "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
            "depends_on": [],
        }],
        "answer_type": "count",
        "decimals": None,
    }

    # 1. `action is None` on D4 `answer_only` (invalid JSON across retries) -> `"answer_only_no_reply"`, falls back!
    code_nr, preds_nr, logs_nr, _ = _run_d4_e2e(
        tmp_path, "ao_no_reply",
        [("parks.csv", csv_p, "SRC_P")],
        Question("q_nr", "c1", "parks", "How many parks are in North?", "", ("SRC_P",)),
        [
            u_cnt,
            {"wrong_key": 1},
            {"wrong_key": 2},
            {"action": "sql", "query": "SELECT COUNT(*) AS n FROM parks WHERE district = 'North'"},
            {"action": "answer", "text": "There are 2 parks in North."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
    )
    assert code_nr == 0 and preds_nr["q_nr"]["answer"] == "There are 2 parks in North."
    cnt_nr = [e for e in logs_nr if e.get("type") == "answer"][0]["counters"]
    assert cnt_nr["d4_fallback_reason"] == ["answer_only_no_reply"]

    # 2. `clean_answer(...) is None` (punctuation-only text `"..."`) -> `"answer_only_empty"`, falls back!
    code_em, preds_em, logs_em, _ = _run_d4_e2e(
        tmp_path, "ao_empty",
        [("parks.csv", csv_p, "SRC_P")],
        Question("q_em", "c1", "parks", "How many parks are in North?", "", ("SRC_P",)),
        [
            u_cnt,
            {"action": "answer", "text": "..."},
            {"action": "sql", "query": "SELECT COUNT(*) AS n FROM parks WHERE district = 'North'"},
            {"action": "answer", "text": "There are 2 parks in North."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
        answer_check=False,
    )
    assert code_em == 0 and preds_em["q_em"]["answer"] == "There are 2 parks in North."
    cnt_em = [e for e in logs_em if e.get("type") == "answer"][0]["counters"]
    assert cnt_em["d4_fallback_reason"] == ["answer_only_empty"]

    # 3. With `answer_check=False`, SQL code in `answer_only` STILL fails closed (`"answer_only_check_failed"`),
    # and tight context (`num_ctx`) + Context conventions (`Round to 1 decimal place.`) exercise tight history trim!
    code_sql, preds_sql, logs_sql, _ = _run_d4_e2e(
        tmp_path, "ao_sql_text",
        [("parks.csv", csv_p, "SRC_P")],
        Question(
            "q_sqlt", "c1", "parks", "What is the total area_size in North?",
            "Round to 1 decimal place.", ("SRC_P",),
        ),
        [
            {
                "parts": [{
                    "op": "SUM", "measure": "area_size", "entity": "park",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "decimal",
                "decimals": 1,
            },
            {"action": "answer", "text": "SELECT SUM(area_size) FROM parks"},
            {"action": "sql", "query": "SELECT SUM(area_size) AS s FROM parks WHERE district = 'North'"},
            {"action": "answer", "text": "The total area_size in North is 20.0."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
        answer_check=False,
        sql_think=False,
        sql_max_tokens=300,
        sql_history_tight_min_tokens=20,
        sql_history_tight_divisor=20,
        model={"num_ctx": 1785},
    )
    assert code_sql == 0 and preds_sql["q_sqlt"]["answer"] == "The total area_size in North is 20.0."
    cnt_sql = [e for e in logs_sql if e.get("type") == "answer"][0]["counters"]
    assert cnt_sql["d4_fallback_reason"] == ["answer_only_check_failed"]

    # 4. Defensive `missing_provenance` guard when a mocked D4 execution read 0 source rows in `session.provenance()`:
    def _fake_no_prov(*_a, **_kw):
        cp = CompiledPlan(sql="SELECT 2 AS val", question_type="count", answer_type="count", op="COUNT")
        ep = ExecutedPlan(
            sql="SELECT 2 AS val",
            sql_result=SqlResult(True, columns=("val",), rows=((2,),)),
            facts_text="val\n2\nVerified plan facts: count = 2",
            allowed_numbers=((2.0, 0, False),),
            values={"count": 2},
        )
        return D4Outcome(used_d4=True, answer_type="count", plan=cp, execution=ep)

    monkeypatch.setattr(sql_agent_mod, "run_plan_sql", _fake_no_prov, raising=False)
    code_mp, _, logs_mp, _ = _run_d4_e2e(
        tmp_path, "ao_missing_prov",
        [("parks.csv", csv_p, "SRC_P")],
        Question("q_mp", "c1", "parks", "How many parks are in North?", "", ("SRC_P",)),
        [
            u_cnt,
            {"action": "sql", "query": "SELECT COUNT(*) AS n FROM parks WHERE district = 'North'"},
            {"action": "answer", "text": "There are 2 parks in North."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
    )
    assert code_mp == 0
    cnt_mp = [e for e in logs_mp if e.get("type") == "answer"][0]["counters"]
    assert cnt_mp["d4_fallback_reason"] == ["missing_provenance"]


def test_d47_scoped_multisheet_bindings_gtfs_value_bound_stem_subset_and_wide_unit(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1. Multi-sheet binding scoping when `Part.table` unambiguously names one sheet (`sheet_a` vs `sheet_b`):
    db_ms = tmp_path / "multisheet.sqlite"
    with closing(sqlite3.connect(db_ms)) as conn, conn:
        for tbl_n, c_val, t_val in (("sheet_a", 577.644983, 1019.248653), ("sheet_b", 200.0, 400.0)):
            conn.execute(
                f'CREATE TABLE "{tbl_n}" ("_row" INTEGER, "year_ending_march" INTEGER, '
                f'"service_type" TEXT, "england" REAL)'
            )
            conn.executemany(
                f'INSERT INTO "{tbl_n}" VALUES (?, ?, ?, ?)',
                [(1, 2025, "Commercial", c_val), (2, 2025, "Supported", t_val - c_val), (3, 2025, "Total", t_val)],
            )
    cols_ms = (
        ColumnMeta("_row", "INTEGER", "_row"),
        ColumnMeta("year_ending_march", "INTEGER", "Year ending March"),
        ColumnMeta("service_type", "TEXT", "Service type"),
        ColumnMeta("england", "REAL", "England"),
    )
    m_sa = TableMeta(
        name="sheet_a", original_name="sheet_a", row_count=3, columns=cols_ms,
        locator_kind="sheet_row", sheet_name="sheet_a",
    )
    m_sb = TableMeta(
        name="sheet_b", original_name="sheet_b", row_count=3, columns=cols_ms,
        locator_kind="sheet_row", sheet_name="sheet_b",
    )
    tf_sa = _table_facts(
        table="sheet_a",
        row_count=3,
        total_rows=(
            SimpleNamespace(
                column="service_type", values=("Total",), group_by="year_ending_march",
                verified_sum=True, verified=True,
            ),
        ),
    )
    tf_sb = _table_facts(table="sheet_b", row_count=3)
    with SqlSession([("S1", SourceSql("SMS", "bus.ods", "ods", db_ms, (m_sa, m_sb)))]) as s_ms:
        r_share = Understanding(
            (
                Part(
                    "VALUE", "england", "service", table="sheet_a",
                    filters=(Filter("year_ending_march", "2025"), Filter("service_type", "Commercial")),
                ),
                Part(
                    "VALUE", "england", "service", table="sheet_a",
                    filters=(Filter("year_ending_march", "2025"), Filter("service_type", "Total")),
                ),
                Part("SHARE", "england", "service", part="(1)", whole="(2)", depends_on=(1, 2)),
            ),
            "percentage",
            decimals=2,
        )
        # Cross-sheet AMBIGUOUS readings and candidates from `bind_understanding`:
        amb_bindings = (
            Binding(
                1, 1,
                (Reading("sheet_a", "year_ending_march"), Reading("sheet_b", "year_ending_march")),
            ),
            Binding(
                1, 2,
                (Reading("sheet_a", "service_type"), Reading("sheet_b", "service_type")),
                (
                    Candidate("sheet_a", "service_type", "Commercial"),
                    Candidate("sheet_b", "service_type", "Commercial"),
                ),
                AMBIGUOUS,
            ),
            Binding(
                2, 1,
                (Reading("sheet_a", "year_ending_march"), Reading("sheet_b", "year_ending_march")),
            ),
            Binding(
                2, 2,
                (Reading("sheet_a", "service_type"), Reading("sheet_b", "service_type")),
                (Candidate("sheet_a", "service_type", "Total"), Candidate("sheet_b", "service_type", "Total")),
                AMBIGUOUS,
            ),
        )
        out_ms = run_plan_sql(r_share, amb_bindings, session=s_ms, shape=_shape((tf_sa, tf_sb)))
        assert out_ms.used_d4 is True and out_ms.execution is not None
        assert out_ms.execution.values["share_pct"] == pytest.approx(56.673608, rel=1e-5)

        # Within `sheet_a` itself: 2 matching values stay AMBIGUOUS, 0 values become value_unknown,
        # and CLOSEST is NEVER promoted to BOUND!
        r_one = Understanding(
            (Part("VALUE", "england", "service", table="sheet_a", filters=(Filter("service_type", "C"),)),),
            "decimal",
        )
        assert compile_plan(
            r_one,
            (
                Binding(
                    1, 1, (Reading("sheet_a", "service_type"),),
                    (Candidate("sheet_a", "service_type", "Commercial"), Candidate("sheet_a", "service_type", "Total")),
                    AMBIGUOUS,
                ),
            ),
            session=s_ms, shape=_shape((tf_sa, tf_sb)),
        ) == (None, "value_ambiguous")
        assert compile_plan(
            r_one,
            (
                Binding(
                    1, 1, (Reading("sheet_a", "service_type"),),
                    (Candidate("sheet_b", "service_type", "OnlyB"),),
                    BOUND,
                ),
            ),
            session=s_ms, shape=_shape((tf_sa, tf_sb)),
        ) == (None, "value_unknown")
        assert compile_plan(
            r_one,
            (
                Binding(
                    1, 1, (Reading("sheet_a", "service_type"),),
                    (Candidate("sheet_a", "service_type", "Commercial"),),
                    "closest",
                ),
            ),
            session=s_ms, shape=_shape((tf_sa, tf_sb)),
        ) == (None, "value_closest")
        # Unknown explicit table leaves binding untouched and fails closed cleanly:
        assert compile_plan(
            Understanding(
                (Part("VALUE", "england", "service", table="no_such_sheet", filters=(Filter("service_type", "C"),)),),
                "decimal",
            ),
            (
                Binding(
                    1, 1, (Reading("sheet_a", "service_type"),),
                    (Candidate("sheet_a", "service_type", "Commercial"),), BOUND,
                ),
            ),
            session=s_ms, shape=_shape((tf_sa, tf_sb)),
        ) == (None, "unknown_table")

    # 2. GTFS `COUNT` with `column_status == UNKNOWN` + `value_status == BOUND` (`Filter("line", "13A")` -> routes):
    db_g = tmp_path / "gtfs_line.sqlite"
    with closing(sqlite3.connect(db_g)) as conn, conn:
        conn.execute('CREATE TABLE "routes" ("_row" INTEGER, "route_id" TEXT, "route_short_name" TEXT)')
        conn.execute("INSERT INTO \"routes\" VALUES (1, 'R13A', '13A'), (2, 'RU2', 'U2')")
        conn.execute('CREATE TABLE "trips" ("_row" INTEGER, "trip_id" TEXT, "route_id" TEXT, "service_id" TEXT)')
        conn.execute("INSERT INTO \"trips\" VALUES (1, 'T1', 'R13A', 'S1'), (2, 'T2', 'RU2', 'S1')")
        conn.execute(
            'CREATE VIEW "gtfs_active_services" AS SELECT \'S1\' AS "service_id", \'2026-12-08\' AS "iso_date"'
        )
    m_rt = TableMeta(
        name="routes", original_name="routes.txt", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("route_id", "TEXT", "route_id"),
            ColumnMeta("route_short_name", "TEXT", "route_short_name"),
        ),
        locator_kind="row",
    )
    m_tr = TableMeta(
        name="trips", original_name="trips.txt", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("trip_id", "TEXT", "trip_id"),
            ColumnMeta("route_id", "TEXT", "route_id"),
            ColumnMeta("service_id", "TEXT", "service_id"),
        ),
        locator_kind="row",
    )
    gf_ok = SimpleNamespace(
        verified=True, calendar_table="calendar", calendar_dates_table="calendar_dates",
        range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=1,
        active_services_view="gtfs_active_services", active_services_date_col="iso_date",
        trips_view="gtfs_trips", trips_has_route_short_name=True, direction_values=(),
    )
    with SqlSession([("S1", SourceSql("G", "gtfs.zip", "gtfs", db_g, (m_rt, m_tr)))]) as sg:
        r_gtfs = Understanding(
            (
                Part(
                    "COUNT", "scheduled trips", "trip",
                    filters=(
                        Filter("line", "13A"),
                        Filter("date", period=Period("2026-12-08", "2026-12-08")),
                    ),
                ),
            ),
            "count",
        )
        b_gtfs = (
            Binding(1, 1, (), (Candidate("routes", "route_short_name", "13A"),), BOUND),
            Binding(1, 2, ()),
        )
        out_g = run_plan_sql(
            r_gtfs, b_gtfs, session=sg,
            shape=_shape(tables=(_table_facts(table="trips"), _table_facts(table="routes")), gtfs=(gf_ok,)),
        )
        assert out_g.used_d4 is True and out_g.execution is not None
        assert out_g.execution.values["count"] == 1

    # 3. Stem-subset value-bound filter (`Filter("zone type", "Group")` -> `tree_preservation_zone_type`)
    # vs unrelated filter label (`Filter("unrelated_col", "Group")` -> fails closed with `column_unknown`):
    db_z = tmp_path / "zones_sub.sqlite"
    with closing(sqlite3.connect(db_z)) as conn, conn:
        conn.execute(
            'CREATE TABLE "zones" ("_row" INTEGER, "feature_id" TEXT, '
            '"tree_preservation_order" TEXT, "tree_preservation_zone_type" TEXT)'
        )
        conn.executemany(
            'INSERT INTO "zones" VALUES (?, ?, ?, ?)',
            [(1, "F1", "TPO1", "Group"), (2, "F2", "TPO1", "Group"), (3, "F3", "TPO2", "Area")],
        )
    m_z = TableMeta(
        name="zones", original_name="zones.geojson", row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("feature_id", "TEXT", "feature_id"),
            ColumnMeta("tree_preservation_order", "TEXT", "tree_preservation_order"),
            ColumnMeta("tree_preservation_zone_type", "TEXT", "tree_preservation_zone_type"),
        ),
        locator_kind="feature",
    )
    tf_z = _table_facts(
        table="zones", row_count=3, row_is="1 row per feature_id", unique_key_cols=("feature_id",),
        many_to_one_keys=(SimpleNamespace(column="tree_preservation_order", distinct_count=2, verified=True),),
    )
    with SqlSession([("S1", SourceSql("SZ", "zones.geojson", "geojson", db_z, (m_z,)))]) as sz:
        out_z = run_plan_sql(
            Understanding(
                (
                    Part(
                        "COUNT", "distinct tree preservation orders", "tree preservation order",
                        filters=(Filter("zone type", "Group"),),
                    ),
                ),
                "count",
            ),
            (Binding(1, 1, (), (Candidate("zones", "tree_preservation_zone_type", "Group"),), BOUND),),
            session=sz, shape=_shape((tf_z,)),
        )
        assert out_z.used_d4 is True and out_z.execution is not None
        assert out_z.execution.values["count"] == 1

        assert compile_plan(
            Understanding(
                (Part("COUNT", "zones", "feature_id", filters=(Filter("unrelated_label", "Group"),)),),
                "count",
            ),
            (Binding(1, 1, (), (Candidate("zones", "tree_preservation_zone_type", "Group"),), BOUND),),
            session=sz, shape=_shape((tf_z,)),
        ) == (None, "column_unknown")

    # 4. Wide-year group unit disambiguation (`GWh` vs `kWh`) via `req_unit` or single non-% unit in `question`:
    db_w = tmp_path / "wide_u.sqlite"
    with closing(sqlite3.connect(db_w)) as conn, conn:
        conn.execute(
            'CREATE TABLE "tulokset" ("_row" INTEGER, "_block" TEXT, "row_label" TEXT, '
            '"energiankulutus_gwh_2019" REAL, "energiankulutus_gwh_2024" REAL, '
            '"asukasta_kohti_kwh_2019" REAL, "asukasta_kohti_kwh_2024" REAL)'
        )
        conn.execute("INSERT INTO \"tulokset\" VALUES (48, 'Vantaa', 'Yhteensä', 5581.524, 5511.837, 23875.6, 22100.0)")
    m_w = TableMeta(
        name="tulokset", original_name="Tulokset", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("row_label", "TEXT", "row_label"),
            ColumnMeta("energiankulutus_gwh_2019", "REAL", "Energiankulutus (GWh) 2019"),
            ColumnMeta("energiankulutus_gwh_2024", "REAL", "Energiankulutus (GWh) 2024"),
            ColumnMeta("asukasta_kohti_kwh_2019", "REAL", "Asukasta kohti (kWh) 2019"),
            ColumnMeta("asukasta_kohti_kwh_2024", "REAL", "Asukasta kohti (kWh) 2024"),
        ),
        locator_kind="sheet_row", sheet_name="Tulokset",
    )
    tf_w = _table_facts(
        table="tulokset", row_count=1, block_values=("Vantaa", "Espoo"),
        wide_year_groups=(
            ("energiankulutus_gwh", "2019", "2024", "GWh"),
            ("asukasta_kohti_kwh", "2019", "2024", "kWh"),
        ),
        total_rows=(
            SimpleNamespace(
                column="row_label", values=("Yhteensä",), group_by="_block",
                verified_sum=True, verified=True,
            ),
        ),
    )
    with SqlSession([("S1", SourceSql("SW", "energy.xlsx", "xlsx", db_w, (m_w,)))]) as sw:
        b_van = (Binding(1, 1, (), (Candidate("tulokset", "_block", "Vantaa"),), BOUND),)
        # Unlinked English `"total energy consumption in GWh"` fails closed (`ambiguous_wide_group`):
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "total energy consumption in GWh", "city", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "percentage",
                decimals=2,
            ),
            b_van, session=sw, shape=_shape((tf_w,)),
        ) == (None, "ambiguous_wide_group")

        # Column-linked `"total energiankulutus in GWh"` executes cleanly on CHANGE and VALUE (`year_override`):
        r_chg_gwh = Understanding(
            (
                Part(
                    "CHANGE", "total energiankulutus in GWh", "city", old="2019", new="2024",
                    filters=(Filter("city", "Vantaa"),),
                ),
            ),
            "percentage",
            decimals=2,
        )
        out_wu = run_plan_sql(r_chg_gwh, b_van, session=sw, shape=_shape((tf_w,)))
        assert out_wu.used_d4 is True and out_wu.execution is not None
        assert out_wu.execution.values["abs_diff"] == pytest.approx(-69.687, abs=1e-3)

        r_val_yr = Understanding(
            (
                Part(
                    "VALUE", "total energiankulutus in GWh", "city",
                    filters=(Filter("city", "Vantaa"), Filter("year", "2024")),
                ),
            ),
            "decimal",
            decimals=2,
        )
        b_val_yr = (b_van[0], Binding(1, 2, ()))
        out_vy = run_plan_sql(r_val_yr, b_val_yr, session=sw, shape=_shape((tf_w,)))
        assert out_vy.used_d4 is True and out_vy.execution is not None
        assert out_vy.execution.values["value"] == pytest.approx(5511.837, abs=1e-3)

        # Unlinked / incompatible unit fail closed:
        r_chg_nou = Understanding(
            (
                Part(
                    "CHANGE", "total energy consumption", "city", old="2019", new="2024",
                    filters=(Filter("city", "Vantaa"),),
                ),
            ),
            "percentage",
            decimals=2,
        )
        assert compile_plan(r_chg_nou, b_van, session=sw, shape=_shape((tf_w,))) == (None, "ambiguous_wide_group")
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "total energiankulutus in MW", "city", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_van, session=sw, shape=_shape((tf_w,)),
        ) == (None, "unit_mismatch")


def test_d47_real_train_five_examples_end_to_end(tmp_path) -> None:
    """Runs real Train examples (2, 3, 5) and optional dev examples (1, 4) using ONLY `tmp_path` for caches/outputs."""
    import io
    import json
    import os
    from pathlib import Path
    from answering.answerfixtures import chat, ready, run_settings
    from genai_skopje.answering.prompts import load_prompts
    from genai_skopje.answering.run import RunInputs, run_questions
    from genai_skopje.dataset import Question, load_manifest
    from genai_skopje.model.server import ModelServer
    from model.fakeserver import FakeServer

    raw_data = os.environ.get("GENAI_SKOPJE_DATA_DIR", "").strip()
    if not raw_data:
        pytest.skip("Set GENAI_SKOPJE_DATA_DIR to run the real Train/dev examples end-to-end.")
    train_dir = Path(raw_data)
    if not train_dir.is_dir():
        pytest.skip("GENAI_SKOPJE_DATA_DIR does not exist.")
    bench_env = os.environ.get("GENAI_SKOPJE_BENCH_DATA_DIR", "").strip()
    dev_dir = Path(bench_env) if bench_env else train_dir.parent / "ZelenKatastar-bench-data"

    m_train = load_manifest(train_dir)
    train_cache = tmp_path / "cache_train"
    dev_cache = tmp_path / "cache_dev"
    parent_before = {p.name for p in train_dir.parent.iterdir()} if train_dir.parent.is_dir() else set()

    # Examples 2, 3, and 5 are from the Zindi `Train` split (`GENAI_SKOPJE_DATA_DIR`):
    cases: list[tuple[object, ...]] = [
        (
            "ex2_train_vantaa_change", train_dir, train_cache, m_train,
            Question(
                "q_ex2", "c1", "energy",
                "By how much did total energy consumption in Vantaa change between 2019 and 2024, "
                "in GWh and as a percentage (rounded to two decimals)?",
                "", ("SRC_d0ba40e73d2c",),
            ),
            {
                "parts": [{
                    "op": "CHANGE",
                    "measure": "total energiankulutus in GWh",
                    "entity": "city",
                    "old": "2019",
                    "new": "2024",
                    "filters": [{"column": "city", "value": "Vantaa", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "percentage",
                "decimals": 2,
            },
            "Total energy consumption in Vantaa changed by -69.69 GWh (-1.25%) between 2019 and 2024.",
            "change = -69.69 GWh, pct_change = -1.25%",
            "Tulokset row 48",
        ),
        (
            "ex3_train_bus02_share", train_dir, train_cache, m_train,
            Question(
                "q_ex3", "c1", "transit",
                "In the year ending March 2025, what percentage of local bus vehicle miles in England "
                "was operated as commercial services (rounded to two decimal places)?",
                "", ("SRC_04ef0398ed5b",),
            ),
            {
                "parts": [
                    {
                        "op": "VALUE",
                        "measure": "england",
                        "entity": "service",
                        "table": "bus02a_mi",
                        "filters": [
                            {"column": "year_ending_march", "value": "2025", "polarity": "include", "comparator": "="},
                            {"column": "service_type", "value": "Commercial", "polarity": "include", "comparator": "="},
                        ],
                        "depends_on": [],
                    },
                    {
                        "op": "VALUE",
                        "measure": "england",
                        "entity": "service",
                        "table": "bus02a_mi",
                        "filters": [
                            {"column": "year_ending_march", "value": "2025", "polarity": "include", "comparator": "="},
                            {"column": "service_type", "value": "Total", "polarity": "include", "comparator": "="},
                        ],
                        "depends_on": [],
                    },
                    {
                        "op": "SHARE",
                        "measure": "england",
                        "entity": "service",
                        "part": "(1)",
                        "whole": "(2)",
                        "depends_on": [1, 2],
                    },
                ],
                "answer_type": "percentage",
                "decimals": 2,
            },
            "In the year ending March 2025, 56.67% of local bus vehicle miles in England was commercial.",
            "share = 56.67%",
            "SRC_04ef0398ed5b | bus02_mi.ods",
        ),
        (
            "ex5_train_zones_compare", train_dir, train_cache, m_train,
            Question(
                "q_ex5", "c1", "trees",
                "In zones-2026-06-23.geojson, do more distinct tree preservation orders contain "
                "Group zones than Area zones? Give both order counts.",
                "", ("SRC_4b81bb5b1c48",),
            ),
            {
                "parts": [
                    {
                        "op": "COUNT",
                        "measure": "distinct tree preservation orders",
                        "entity": "tree preservation order",
                        "filters": [
                            {"column": "zone type", "value": "Group", "polarity": "include", "comparator": "="},
                        ],
                        "depends_on": [],
                    },
                    {
                        "op": "COUNT",
                        "measure": "distinct tree preservation orders",
                        "entity": "tree preservation order",
                        "filters": [{"column": "zone type", "value": "Area", "polarity": "include", "comparator": "="}],
                        "depends_on": [],
                    },
                    {
                        "op": "COMPARE",
                        "measure": "distinct tree preservation orders",
                        "entity": "tree preservation order",
                        "compare": {"lhs": "(1)", "op": ">", "rhs": "(2)"},
                        "depends_on": [1, 2],
                    },
                ],
                "answer_type": "yes_no",
                "decimals": None,
            },
            "Yes, 145 distinct tree preservation orders contain Group zones compared to 138 for Area zones.",
            "verdict = Yes, lhs = 145, rhs = 138, diff = 7",
            "SRC_4b81bb5b1c48 | zones-2026-06-23.geojson",
        ),
    ]

    # Examples 1 and 4 are from our internal `dev` set (`ZelenKatastar-bench-data`), not Zindi `Train`:
    if dev_dir.is_dir():
        m_dev = load_manifest(dev_dir)
        cases.extend([
            (
                "ex1_dev_gtfs_13a", dev_dir, dev_cache, m_dev,
                Question(
                    "q_ex1", "c1", "transit",
                    "How many scheduled trips does bus line 13A run on Tuesday 8 December 2026?",
                    "", ("SRC_6548687a8988",),
                ),
                {
                    "parts": [{
                        "op": "COUNT",
                        "measure": "scheduled trips",
                        "entity": "trip",
                        "filters": [
                            {"column": "line", "value": "13A", "polarity": "include", "comparator": "="},
                            {
                                "column": "date",
                                "period": {"start": "2026-12-08", "end": "2026-12-08"},
                                "polarity": "include",
                                "comparator": "=",
                            },
                        ],
                        "depends_on": [],
                    }],
                    "answer_type": "count",
                    "decimals": None,
                },
                "Bus line 13A runs 506 scheduled trips on Tuesday 8 December 2026.",
                "count = 506",
                "SRC_6548687a8988 | gtfs-wien-u2-d-13a-49.zip",
            ),
            (
                "ex4_dev_household_power_avg", dev_dir, dev_cache, m_dev,
                Question(
                    "q_ex4", "c1", "energy",
                    "What was the mean Global_active_power in kW (to three decimals) across all valid "
                    "recorded minutes on 28 April 2007?",
                    "", ("SRC_4259c9d7ece5",),
                ),
                {
                    "parts": [{
                        "op": "AVG",
                        "measure": "Global_active_power",
                        "entity": "minute",
                        "filters": [
                            {"column": "Date", "value": "2007-04-28", "polarity": "include", "comparator": "="},
                        ],
                        "depends_on": [],
                    }],
                    "answer_type": "decimal",
                    "decimals": 3,
                },
                "The mean Global_active_power across all valid recorded minutes on 28 April 2007 was 1.083 kW.",
                "value = 1.083",
                "SRC_4259c9d7ece5 | household_power_consumption.txt",
            ),
        ])

    for name, d_dir, c_dir, m_map, q, u_json, ans_txt, expected_fact, expected_ev in cases:
        assert Path(c_dir).is_relative_to(tmp_path)
        for sid in q.source_ids:
            assert m_map[sid].source_set != "Test", f"Forbidden Test source {sid}"
        out_dir = tmp_path / str(name)
        out_dir.mkdir(parents=True, exist_ok=True)
        sub_manifest = {sid: m_map[sid] for sid in q.source_ids}
        srv = FakeServer()
        try:
            ready(
                srv,
                chat(json.dumps(u_json, ensure_ascii=False)),
                chat(json.dumps({"action": "answer", "text": ans_txt}, ensure_ascii=False)),
            )
            settings = run_settings(srv.url, sql_understand=True, sql_shape_notes=True, sql_plan_execute=True)
            inputs = RunInputs(d_dir, c_dir, sub_manifest, settings, load_prompts(), "a" * 40, "gpu", "plat")
            code = run_questions(
                [q], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None,
            )
            assert code == 0, f"{name} failed with exit code {code}"
            bodies = list(srv.bodies("/api/chat"))
            assert len(bodies) == 2, f"{name} expected 2 LLM calls, got {len(bodies)}"
            ao_prompt = bodies[1]["messages"][1]["content"]
            assert expected_fact in ao_prompt, f"{name} missing {expected_fact!r} in prompt"
            logs = [json.loads(ln) for ln in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
            cnt = [e for e in logs if e.get("type") == "answer"][0]["counters"]
            assert cnt["d4_evaluated"] == 1 and cnt["d4_executed"] == 1 and cnt["d4_fallback"] == 0
            preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
            assert preds[q.id]["answer"] == ans_txt
            assert any(expected_ev in ev_line for ev_line in preds[q.id]["evidence"])
        finally:
            srv.close()

    # Also verify `ex2_train_vantaa_change` with unlinked English `"total energy consumption in GWh"`:
    # D4 does NOT guess across languages (`d4_executed == 0, d4_fallback == 1`, zero `"Verified plan facts"`),
    # and the SQL agent answers cleanly via its fallback SQL turn!
    q_ex2 = cases[0][4]
    u_ex2_unlinked = {
        "parts": [{
            "op": "CHANGE",
            "measure": "total energy consumption in GWh",
            "entity": "city",
            "old": "2019",
            "new": "2024",
            "filters": [{"column": "city", "value": "Vantaa", "polarity": "include", "comparator": "="}],
            "depends_on": [],
        }],
        "answer_type": "percentage",
        "decimals": 2,
    }
    ans_ex2 = "Total energy consumption in Vantaa changed by -69.69 GWh (-1.25%) between 2019 and 2024."
    fb_dir = tmp_path / "ex2_train_vantaa_unlinked_fallback"
    fb_dir.mkdir(parents=True, exist_ok=True)
    srv_fb = FakeServer()
    try:
        ready(
            srv_fb,
            chat(json.dumps(u_ex2_unlinked, ensure_ascii=False)),
            chat(json.dumps({
                "action": "sql",
                "query": (
                    "SELECT _row, energiankulutus_gwh_2019, energiankulutus_gwh_2024 "
                    "FROM tulokset WHERE _block = 'Vantaa' AND row_label = 'Yhteensä'"
                ),
            }, ensure_ascii=False)),
            chat(json.dumps({"action": "answer", "text": ans_ex2}, ensure_ascii=False)),
        )
        settings_fb = run_settings(srv_fb.url, sql_understand=True, sql_shape_notes=True, sql_plan_execute=True)
        inputs_fb = RunInputs(
            train_dir, train_cache, {sid: m_train[sid] for sid in q_ex2.source_ids},
            settings_fb, load_prompts(), "a" * 40, "gpu", "plat",
        )
        code_fb = run_questions(
            [q_ex2], inputs_fb, ModelServer(settings_fb.model),
            fb_dir / "run.jsonl", fb_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None,
        )
        assert code_fb == 0
        fb_bodies = list(srv_fb.bodies("/api/chat"))
        for body in fb_bodies:
            assert "Verified plan facts" not in json.dumps(body, ensure_ascii=False)
        fb_logs = [json.loads(ln) for ln in (fb_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
        fb_cnt = [e for e in fb_logs if e.get("type") == "answer"][0]["counters"]
        assert fb_cnt["d4_evaluated"] == 1 and fb_cnt["d4_executed"] == 0 and fb_cnt["d4_fallback"] == 1
        fb_preds = json.loads((fb_dir / "predictions.json").read_text(encoding="utf-8"))
        assert fb_preds[q_ex2.id]["answer"] == ans_ex2
        assert any("Tulokset row 48" in ev_line for ev_line in fb_preds[q_ex2.id]["evidence"])
    finally:
        srv_fb.close()

    if train_dir.parent.is_dir():
        assert {p.name for p in train_dir.parent.iterdir()} == parent_before


def test_d47_zero_pragma_no_cover_and_sqlite_probe_exception_branches(tmp_path) -> None:
    from pathlib import Path
    import genai_skopje.sql.plan_sql as plan_sql_mod

    _ = tmp_path
    pragma_tag = "pragma" + ": no cover"
    plan_src = Path(plan_sql_mod.__file__).read_text(encoding="utf-8")
    assert pragma_tag not in plan_src
    assert "_conn" not in plan_src


# ---------------------------------------------------------------------------
# Round-1 Integrated Review Fixes (Findings 1 through 6)
# ---------------------------------------------------------------------------


def test_r4_finding1_unverified_missing_table_facts_and_non_active_sheet_caching(tmp_path, monkeypatch) -> None:
    import genai_skopje.sql.agent as sql_agent_mod
    from genai_skopje.dataset import Question
    from genai_skopje.sql.shape_notes import _extract_binding_hints, build_shape_notes as real_build_shape
    from packing.packingfixtures import xlsx

    # 1a & 1b. Unverified TableShapeFacts (`verified=False` or missing `verified`) -> `unverified_table_facts`;
    # `shape is not None` with `rel.facts is None` -> `missing_table_shape_facts` (or `truncated_shape_facts`),
    # across single-part, multi-part PAIR/COMPARE, and GTFS COUNT!
    with _make_session_db(
        tmp_path / "f1_unit",
        {"alpha.csv": b"id,val\nA,10\nB,20\n", "beta.csv": b"id,val\nX,30\n"},
    ) as sess:
        r_sum = Understanding((Part("SUM", "val", "id", table="alpha"),), "decimal")
        tf_alpha_unv = _table_facts(table="alpha", verified=False)
        tf_beta_ok = _table_facts(table="beta", verified=True)
        assert compile_plan(r_sum, (), session=sess, shape=_shape((tf_alpha_unv, tf_beta_ok))) == (
            None, "unverified_table_facts",
        )
        assert compile_plan(r_sum, (), session=sess, shape=_shape((tf_beta_ok,), truncated=False)) == (
            None, "missing_table_shape_facts",
        )
        assert compile_plan(r_sum, (), session=sess, shape=_shape((tf_beta_ok,), truncated=True)) == (
            None, "truncated_shape_facts",
        )

        # Multi-part PAIR where part 1 is verified (`beta`) and part 2 (`alpha`) is missing or unverified:
        r_pair = Understanding(
            (Part("SUM", "val", "id", table="beta"), Part("SUM", "val", "id", table="alpha")),
            "decimal",
        )
        assert compile_plan(r_pair, (), session=sess, shape=_shape((tf_beta_ok,))) == (
            None, "missing_table_shape_facts",
        )
        assert compile_plan(r_pair, (), session=sess, shape=_shape((tf_beta_ok, tf_alpha_unv))) == (
            None, "unverified_table_facts",
        )

    # GTFS COUNT when `shape is not None`: missing or unverified `trips` / `routes` TableShapeFacts fails closed!
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_g = tmp_path / "f1_gtfs.sqlite"
    with closing(sqlite3.connect(db_g)) as conn, conn:
        conn.execute('CREATE TABLE "routes" ("_row" INTEGER, "route_id" TEXT, "route_short_name" TEXT)')
        conn.execute("INSERT INTO \"routes\" VALUES (1, 'R1', '13A')")
        conn.execute('CREATE TABLE "trips" ("_row" INTEGER, "trip_id" TEXT, "route_id" TEXT, "service_id" TEXT)')
        conn.execute("INSERT INTO \"trips\" VALUES (1, 'T1', 'R1', 'S1')")
        conn.execute(
            'CREATE VIEW "gtfs_active_services" AS '
            'SELECT \'S1\' AS "service_id", \'2026-12-08\' AS "iso_date"'
        )
    m_rt = TableMeta(
        name="routes", original_name="routes.txt", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("route_id", "TEXT", "route_id"),
            ColumnMeta("route_short_name", "TEXT", "route_short_name"),
        ),
        locator_kind="row",
    )
    m_tr = TableMeta(
        name="trips", original_name="trips.txt", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("trip_id", "TEXT", "trip_id"),
            ColumnMeta("route_id", "TEXT", "route_id"),
            ColumnMeta("service_id", "TEXT", "service_id"),
        ),
        locator_kind="row",
    )
    gf_ok = SimpleNamespace(
        verified=True, calendar_table="calendar", calendar_dates_table="calendar_dates",
        range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=0,
        active_services_view="gtfs_active_services", active_services_date_col="iso_date",
        trips_view="gtfs_trips", trips_has_route_short_name=True, direction_values=(),
    )
    with SqlSession([("S1", SourceSql("G", "gtfs.zip", "gtfs", db_g, (m_rt, m_tr)))]) as sg:
        r_g = Understanding(
            (Part("COUNT", "trips", "trip", filters=(Filter("line", "13A"),)),), "count",
        )
        b_g = (Binding(1, 1, (), (Candidate("routes", "route_short_name", "13A"),), BOUND),)
        assert compile_plan(r_g, b_g, session=sg, shape=_shape(tables=(), gtfs=(gf_ok,))) == (
            None, "missing_table_shape_facts",
        )
        assert compile_plan(
            r_g, b_g, session=sg,
            shape=_shape(
                tables=(_table_facts(table="trips", verified=False), _table_facts(table="routes")),
                gtfs=(gf_ok,),
            ),
        ) == (None, "unverified_table_facts")
        assert compile_plan(
            r_g, b_g, session=sg,
            shape=_shape(
                tables=(_table_facts(table="trips"), _table_facts(table="routes", verified=False)),
                gtfs=(gf_ok,),
            ),
        ) == (None, "unverified_table_facts")

    # 1c. `_extract_binding_hints` extracts real `Binding.readings` / `Binding.values` and `Understanding.parts` tables,
    # and E2E `SqlAgent` builds shape facts for non-active sheet #8 without mutating prompt schema or cached shape!
    sheets_dict = {
        f"sheet_{idx}": {
            1: ["cat", "val"],
            2: ["ItemA", float(idx * 10)],
            3: ["ItemB", float(idx * 20)],
            4: ["Total", float(idx * 30)],
        }
        for idx in range(1, 9)
    }
    wb_8 = xlsx(sheets_dict)
    with _make_session_db(tmp_path / "f1_hints", {"eight.xlsx": wb_8}) as s8:
        hint_tbls, hint_cols = _extract_binding_hints(
            (
                Binding(
                    1, 1,
                    (Reading("sheet_7", "cat", flag="val"),),
                    (Candidate("sheet_6", "cat", "ItemA"),),
                    BOUND,
                ),
            ),
            d1=Understanding((Part("SUM", "val", "cat", table="sheet_8"),), "decimal"),
            session=s8,
        )
        assert {"sheet_8", "sheet_7", "sheet_6"} <= set(hint_tbls)
        assert {"cat", "val"} <= hint_cols["sheet_7"]
        assert "cat" in hint_cols["sheet_6"]

    shape_calls: list[tuple[str, ...]] = []

    def _spy_shape(session, question, active_tables=None, **kwargs):
        res = real_build_shape(session, question, active_tables, **kwargs)
        shape_calls.append(tuple(tf.table for tf in res.tables))
        return res

    monkeypatch.setattr(sql_agent_mod, "build_shape_notes", _spy_shape)
    q_s8 = Question(
        "q_s8", "c1", "finance",
        "Considering sheet_1, sheet_2, sheet_3, sheet_4, sheet_5, and sheet_6, what is the sum of val in sheet 8?",
        "", ("SRC_W8",),
    )
    u_s8 = {
        "parts": [{
            "op": "SUM",
            "measure": "val",
            "entity": "cat",
            "table": "sheet_8",
            "filters": [],
            "depends_on": [],
        }],
        "answer_type": "decimal",
        "decimals": 0,
    }
    code, preds, logs, bodies = _run_d4_e2e(
        tmp_path, "f1_sheet8",
        [("eight.xlsx", wb_8, "SRC_W8")],
        q_s8,
        [u_s8, {"action": "answer", "text": "The sum of val in sheet_8 is 240."}],
        sql_understand=True,
        sql_shape_notes=True,
        sql_shape_notes_max_tables=6,
        sql_plan_execute=True,
    )
    assert code == 0
    # First call was prompt `_attach_shape_notes` (6 active sheets without sheet_8);
    # second call was D4's internal augmented `build_shape_notes` including `sheet_8`!
    assert len(shape_calls) == 2
    assert "sheet_8" not in shape_calls[0]
    assert "sheet_8" in shape_calls[1]
    assert len(bodies) == 2
    # Verified total_rows on sheet_8 (`Total = 240`) excluded -> exact sum 80 + 160 = 240 (NOT 480)!
    assert "value = 240" in bodies[1]["messages"][1]["content"]
    assert preds["q_s8"]["answer"] == "The sum of val in sheet_8 is 240."
    cnt = [e for e in logs if e.get("type") == "answer"][0]["counters"]
    assert cnt["d4_evaluated"] == 1 and cnt["d4_executed"] == 1 and cnt["d4_fallback"] == 0


def test_r4_finding2_max_offered_truncated_ambiguous_value_scoping(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_t = tmp_path / "f2_trunc.sqlite"
    with closing(sqlite3.connect(db_t)) as conn, conn:
        conn.execute('CREATE TABLE "sheet_a" ("_row" INTEGER, "label" TEXT, "amount" REAL)')
        conn.executemany(
            'INSERT INTO "sheet_a" VALUES (?, ?, ?)',
            [(1, "Target", 10.0), (2, "TARGET", 20.0), (3, "target", 30.0)],
        )
        conn.execute('CREATE TABLE "sheet_b" ("_row" INTEGER, "label" TEXT, "amount" REAL)')
        conn.executemany(
            'INSERT INTO "sheet_b" VALUES (?, ?, ?)',
            [(1, "Target", 50.0), (2, "TARGET", 999.0)],
        )
        conn.execute('CREATE TABLE "sheet_c" ("_row" INTEGER, "label" TEXT, "amount" REAL)')
        conn.execute("INSERT INTO \"sheet_c\" VALUES (1, 'Target', 77.0)")
    cols_lbl = (
        ColumnMeta("_row", "INTEGER", "_row"),
        ColumnMeta("label", "TEXT", "label"),
        ColumnMeta("amount", "REAL", "amount"),
    )
    m_a = TableMeta(
        name="sheet_a", original_name="sheet_a", row_count=3, columns=cols_lbl,
        locator_kind="sheet_row", sheet_name="sheet_a",
    )
    m_b = TableMeta(
        name="sheet_b", original_name="sheet_b", row_count=2, columns=cols_lbl,
        locator_kind="sheet_row", sheet_name="sheet_b",
    )
    m_c = TableMeta(
        name="sheet_c", original_name="sheet_c", row_count=1, columns=cols_lbl,
        locator_kind="sheet_row", sheet_name="sheet_c",
    )
    tfs = (_table_facts(table="sheet_a"), _table_facts(table="sheet_b"), _table_facts(table="sheet_c"))
    with SqlSession([("S1", SourceSql("SF2", "wb.xlsx", "xlsx", db_t, (m_a, m_b, m_c)))]) as sess:
        # `sheet_a` takes 3 of `max_offered=4` slots, leaving ONLY 1 of `sheet_b`'s 2 matching values in `b_glob`!
        r_b = Understanding(
            (Part("VALUE", "amount", "label", table="sheet_b", filters=(Filter("label", "Target"),)),),
            "decimal",
        )
        b_glob = bind_understanding(r_b, sess, sess.tables, LEXICON, max_offered=4)
        assert b_glob[0].value_status == AMBIGUOUS
        assert sum(1 for v in b_glob[0].values if v.table == "sheet_b") == 1
        # Re-binding on `[st_b]` uncovers both `'Target'` and `'TARGET'` on `sheet_b` -> MUST fail (`value_ambiguous`)!
        assert compile_plan(r_b, b_glob, session=sess, shape=_shape(tfs)) == (None, "value_ambiguous")

        # Conversely, `sheet_c` had 0 slots left in `b_glob` (`3` on `sheet_a` + `1` on `sheet_b` = 4),
        # yet on `sheet_c` alone `'Target'` is unique -> re-binding on `[st_c]` resolves cleanly!
        r_c = Understanding(
            (Part("VALUE", "amount", "label", table="sheet_c", filters=(Filter("label", "Target"),)),),
            "decimal",
        )
        out_c = run_plan_sql(r_c, b_glob, session=sess, shape=_shape(tfs))
        assert out_c.used_d4 is True and out_c.execution is not None
        assert out_c.execution.values["value"] == pytest.approx(77.0)

        # When `session=None`, NEVER promote `AMBIGUOUS` value or column bindings to `BOUND`!
        assert compile_plan(r_b, b_glob, session=None, shape=_shape(tfs)) == (None, "value_ambiguous")
        b_amb_col = (
            Binding(1, 1, (Reading("sheet_a", "amount"), Reading("sheet_b", "amount"))),
        )
        assert compile_plan(
            Understanding(
                (Part("VALUE", "amount", "item", table="sheet_b", filters=(Filter("amount", "50"),)),),
                "decimal",
            ),
            b_amb_col, session=None, shape=_shape(tfs),
        ) == (None, "column_ambiguous")


def test_r4_finding3_gtfs_unbound_column_value_bound_guard(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_g = tmp_path / "f3_gtfs.sqlite"
    with closing(sqlite3.connect(db_g)) as conn, conn:
        conn.execute('CREATE TABLE "agency" ("_row" INTEGER, "agency_id" TEXT, "agency_name" TEXT)')
        conn.execute("INSERT INTO \"agency\" VALUES (1, 'A1', 'CityTransit')")
        conn.execute('CREATE TABLE "stops" ("_row" INTEGER, "stop_id" TEXT, "stop_name" TEXT)')
        conn.execute("INSERT INTO \"stops\" VALUES (1, 'ST1', 'North Station')")
        conn.execute('CREATE TABLE "routes" ("_row" INTEGER, "route_id" TEXT, "route_short_name" TEXT)')
        conn.execute("INSERT INTO \"routes\" VALUES (1, 'R1', '13A'), (2, 'R2', '49')")
        conn.execute(
            'CREATE TABLE "trips" ("_row" INTEGER, "trip_id" TEXT, "route_id" TEXT, '
            '"service_id" TEXT, "trip_headsign" TEXT)'
        )
        conn.execute(
            "INSERT INTO \"trips\" VALUES (1, 'T1', 'R1', 'S1', 'Central'), (2, 'T2', 'R2', 'S1', 'Airport')"
        )
        conn.execute(
            'CREATE VIEW "gtfs_active_services" AS '
            'SELECT \'S1\' AS "service_id", \'2026-12-08\' AS "iso_date"'
        )
    metas = (
        TableMeta(
            name="agency", original_name="agency.txt", row_count=1,
            columns=(
                ColumnMeta("_row", "INTEGER", "_row"),
                ColumnMeta("agency_id", "TEXT", "agency_id"),
                ColumnMeta("agency_name", "TEXT", "agency_name"),
            ),
            locator_kind="row",
        ),
        TableMeta(
            name="stops", original_name="stops.txt", row_count=1,
            columns=(
                ColumnMeta("_row", "INTEGER", "_row"),
                ColumnMeta("stop_id", "TEXT", "stop_id"),
                ColumnMeta("stop_name", "TEXT", "stop_name"),
            ),
            locator_kind="row",
        ),
        TableMeta(
            name="routes", original_name="routes.txt", row_count=2,
            columns=(
                ColumnMeta("_row", "INTEGER", "_row"),
                ColumnMeta("route_id", "TEXT", "route_id"),
                ColumnMeta("route_short_name", "TEXT", "route_short_name"),
            ),
            locator_kind="row",
        ),
        TableMeta(
            name="trips", original_name="trips.txt", row_count=2,
            columns=(
                ColumnMeta("_row", "INTEGER", "_row"),
                ColumnMeta("trip_id", "TEXT", "trip_id"),
                ColumnMeta("route_id", "TEXT", "route_id"),
                ColumnMeta("service_id", "TEXT", "service_id"),
                ColumnMeta("trip_headsign", "TEXT", "trip_headsign"),
            ),
            locator_kind="row",
        ),
    )
    gf = SimpleNamespace(
        verified=True, calendar_table="calendar", calendar_dates_table="calendar_dates",
        range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=0,
        active_services_view="gtfs_active_services", active_services_date_col="iso_date",
        trips_view="gtfs_trips", trips_has_route_short_name=True, direction_values=(),
    )
    tfs = tuple(_table_facts(table=t) for t in ("agency", "stops", "routes", "trips"))
    with SqlSession([("S1", SourceSql("GF3", "gtfs.zip", "gtfs", db_g, metas))]) as sg:
        # 1. `'Central'` is uniquely in `trips.trip_headsign`, while filter asks `"stop" = "Central"` -> FAIL CLOSED!
        r_stop = Understanding((Part("COUNT", "trips", "trip", filters=(Filter("stop", "Central"),)),), "count")
        b_stop = bind_understanding(r_stop, sg, sg.tables, LEXICON)
        assert b_stop[0].column_status == UNKNOWN and b_stop[0].value_status == BOUND
        assert compile_plan(r_stop, b_stop, session=sg, shape=_shape(tables=tfs, gtfs=(gf,))) == (
            None, "column_unknown",
        )

        # 2. `'13A'` is uniquely in `routes.route_short_name`, while filter asks `"agency"` or `"stop line"` -> FAIL!
        for bad_col in ("agency", "stop line"):
            r_bad = Understanding((Part("COUNT", "trips", "trip", filters=(Filter(bad_col, "13A"),)),), "count")
            b_bad = bind_understanding(r_bad, sg, sg.tables, LEXICON)
            assert compile_plan(r_bad, b_bad, session=sg, shape=_shape(tables=tfs, gtfs=(gf,))) == (
                None, "column_unknown",
            )

        # 3. Genuine GTFS route/line role (`"line"`, `"bus route"`) and unique stem-subset (`"headsign"`) -> SUCCEED!
        for ok_col, ok_val in (("line", "13A"), ("bus route", "13A"), ("headsign", "Central")):
            r_ok = Understanding((Part("COUNT", "trips", "trip", filters=(Filter(ok_col, ok_val),)),), "count")
            b_ok = bind_understanding(r_ok, sg, sg.tables, LEXICON)
            out_ok = run_plan_sql(r_ok, b_ok, session=sg, shape=_shape(tables=tfs, gtfs=(gf,)))
            assert out_ok.used_d4 is True and out_ok.execution is not None
            assert out_ok.execution.values["count"] == 1


def test_r4_finding4_stem_subset_multicolumn_ambiguity(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding

    csv_z = (
        b"feature_id,zone_type,applicant_type\n"
        b"F1,Group,Private\n"
        b"F2,Area,Public\n"
    )
    tf_z = _table_facts(table="zones", row_count=2, row_is="1 row per feature_id", unique_key_cols=("feature_id",))
    with _make_session_db(tmp_path, {"zones.csv": csv_z}) as sz:
        # `"type"` is a stem-subset of BOTH `zone_type` and `applicant_type` -> MUST fail closed (`column_unknown`)!
        r_amb = Understanding(
            (Part("COUNT", "zones", "feature_id", filters=(Filter("type", "Group"),)),), "count",
        )
        b_amb = bind_understanding(r_amb, sz, sz.tables, LEXICON)
        assert b_amb[0].column_status == UNKNOWN and b_amb[0].value_status == BOUND
        assert compile_plan(r_amb, b_amb, session=sz, shape=_shape((tf_z,))) == (None, "column_unknown")

        # `"zone"` is a stem-subset of uniquely `zone_type` -> succeeds!
        r_ok = Understanding(
            (Part("COUNT", "zones", "feature_id", filters=(Filter("zone", "Group"),)),), "count",
        )
        b_ok = bind_understanding(r_ok, sz, sz.tables, LEXICON)
        out_ok = run_plan_sql(r_ok, b_ok, session=sz, shape=_shape((tf_z,)))
        assert out_ok.used_d4 is True and out_ok.execution is not None
        assert out_ok.execution.values["count"] == 1


def test_r4_finding5_wide_year_group_selection_and_units(tmp_path) -> None:
    # 5a. `_infer_two_year_group` (`shape=None`):
    # (i) Two wide prefixes (`unemployment_2018..2022` and `population_2019..2024`) when measure asks `"unemployment"`
    #     for `2019..2024` -> MUST NOT pick `population`!
    # (ii) Single wide prefix `pop_2019..2024` plus non-key column `unemployment_rate` -> MUST NOT hijack `pop`!
    # (iii) Single wide prefix `pop_2019..2024` on `demographics` with unrelated measure `"rainfall"` -> fails closed!
    csv_two_pfx = (
        b"region,unemployment_2018,unemployment_2022,population_2019,population_2024\n"
        b"North,5.2,4.8,1000,1100\n"
    )
    csv_one_pfx = (
        b"region,unemployment_rate,pop_2019,pop_2024\n"
        b"North,5.2,1000,1100\n"
    )
    with _make_session_db(
        tmp_path / "f5_inf", {"stats.csv": csv_two_pfx, "demographics.csv": csv_one_pfx},
    ) as s_inf:
        b_reg_s = (Binding(1, 1, (Reading("stats", "region"),), (Candidate("stats", "region", "North"),), BOUND),)
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "unemployment", "region", table="stats", old="2019", new="2024",
                        filters=(Filter("region", "North"),),
                    ),
                ),
                "percentage",
            ),
            b_reg_s, session=s_inf, shape=None,
        )[0] is None

        b_reg_d = (
            Binding(1, 1, (Reading("demographics", "region"),), (Candidate("demographics", "region", "North"),), BOUND),
        )
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "unemployment rate", "region", table="demographics", old="2019", new="2024",
                        filters=(Filter("region", "North"),),
                    ),
                ),
                "percentage",
            ),
            b_reg_d, session=s_inf, shape=None,
        )[0] is None
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "rainfall", "region", table="demographics", old="2019", new="2024",
                        filters=(Filter("region", "North"),),
                    ),
                ),
                "percentage",
            ),
            b_reg_d, session=s_inf, shape=None,
        ) == (None, "missing_shape_facts")

    # 5b & 5c. `_select_wide_year_group` + wide-year CHANGE and VALUE unit conversion & mismatch!
    csv_wide = (
        b"city,revenue,energiankulutus_gwh_2019,energiankulutus_gwh_2024\n"
        b"Vantaa,999.0,5.5,6.5\n"
    )
    tf_single_gwh = _table_facts(
        table="energy",
        row_count=1,
        row_is="1 row per city",
        unique_key_cols=("city",),
        wide_year_groups=(("energiankulutus_gwh", "2019", "2024", "GWh"),),
    )
    with _make_session_db(tmp_path / "f5_sel", {"energy.csv": csv_wide}) as sw:
        b_city = (Binding(1, 1, (Reading("energy", "city"),), (Candidate("energy", "city", "Vantaa"),), BOUND),)
        # Unrelated measure matching non-key column `revenue` MUST NOT hijack `energiankulutus_gwh`!
        assert compile_plan(
            Understanding(
                (Part("CHANGE", "revenue", "city", old="2019", new="2024", filters=(Filter("city", "Vantaa"),)),),
                "decimal",
            ),
            b_city, session=sw, shape=_shape((tf_single_gwh,)),
        ) == (None, "ambiguous_wide_group")
        assert compile_plan(
            Understanding(
                (Part("VALUE", "revenue", "city", filters=(Filter("city", "Vantaa"), Filter("year", "2024"))),),
                "decimal",
            ),
            (*b_city, Binding(1, 2, ())), session=sw, shape=_shape((tf_single_gwh,)),
        ) == (None, "ambiguous_wide_group")

        # Incompatible unit (`GWh` vs `MW`) on single wide-year group MUST fail closed with `unit_mismatch`!
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "energiankulutus in MW", "city", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_city, session=sw, shape=_shape((tf_single_gwh,)),
        ) == (None, "unit_mismatch")
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "VALUE", "energiankulutus in MW", "city",
                        filters=(Filter("city", "Vantaa"), Filter("year", "2024")),
                    ),
                ),
                "decimal",
            ),
            (*b_city, Binding(1, 2, ())), session=sw, shape=_shape((tf_single_gwh,)),
        ) == (None, "unit_mismatch")

        # Compatible unit conversion (`GWh` -> `MWh`, x1000) scales properly on BOTH CHANGE and VALUE (`year_override`)!
        out_mwh_chg = run_plan_sql(
            Understanding(
                (
                    Part(
                        "CHANGE", "energiankulutus in MWh", "city", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
                decimals=1,
            ),
            b_city, session=sw, shape=_shape((tf_single_gwh,)),
        )
        assert out_mwh_chg.used_d4 is True and out_mwh_chg.execution is not None
        assert out_mwh_chg.plan is not None and out_mwh_chg.plan.unit == "MWh"
        assert out_mwh_chg.execution.values["abs_diff"] == pytest.approx(1000.0)

        out_mwh_val = run_plan_sql(
            Understanding(
                (
                    Part(
                        "VALUE", "energiankulutus in MWh", "city",
                        filters=(Filter("city", "Vantaa"), Filter("year", "2024")),
                    ),
                ),
                "decimal",
                decimals=1,
            ),
            (*b_city, Binding(1, 2, ())), session=sw, shape=_shape((tf_single_gwh,)),
        )
        assert out_mwh_val.used_d4 is True and out_mwh_val.execution is not None
        assert out_mwh_val.plan is not None and out_mwh_val.plan.unit == "MWh"
        assert out_mwh_val.execution.values["value"] == pytest.approx(6500.0)


def test_r4_finding6_seeded_loop_telemetry_consistency(tmp_path) -> None:
    from genai_skopje.dataset import Question

    csv_items = b"id,val\nA,10\nB,20\n"
    q_it = Question("q_seed", "c1", "ops", "What is the sum of val across all items?", "", ("SRC_IT",))
    u_sum = {
        "parts": [{"op": "SUM", "measure": "val", "entity": "id", "filters": [], "depends_on": []}],
        "answer_type": "decimal",
        "decimals": 0,
    }

    # 6a. `sql_plan_answer_only=False` + model answers directly from D4's seeded turn (`0` extra SQL calls):
    code_ok, preds_ok, logs_ok, _ = _run_d4_e2e(
        tmp_path, "f6_direct",
        [("items.csv", csv_items, "SRC_IT")],
        q_it,
        [u_sum, {"action": "answer", "text": "The sum of val is 30."}],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
        sql_plan_answer_only=False,
    )
    assert code_ok == 0 and preds_ok["q_seed"]["answer"] == "The sum of val is 30."
    cnt_ok = [e for e in logs_ok if e.get("type") == "answer"][0]["counters"]
    assert cnt_ok["d4_evaluated"] == 1 and cnt_ok["d4_executed"] == 1 and cnt_ok["d4_fallback"] == 0
    assert cnt_ok["d4_fallback_reason"] == []

    # 6b. `sql_plan_answer_only=False` + model executes an extra SQL query in `_run_sql_loop`:
    code_ex, preds_ex, logs_ex, _ = _run_d4_e2e(
        tmp_path, "f6_extra_sql",
        [("items.csv", csv_items, "SRC_IT")],
        q_it,
        [
            u_sum,
            {"action": "sql", "query": 'SELECT SUM("val") AS s FROM "items"'},
            {"action": "answer", "text": "The sum of val is 30."},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
        sql_plan_answer_only=False,
    )
    assert code_ex == 0 and preds_ex["q_seed"]["answer"] == "The sum of val is 30."
    cnt_ex = [e for e in logs_ex if e.get("type") == "answer"][0]["counters"]
    assert cnt_ex["d4_evaluated"] == 1 and cnt_ex["d4_executed"] == 0 and cnt_ex["d4_fallback"] == 1
    assert cnt_ex["d4_fallback_reason"] == ["seeded_loop_extra_sql"]

    # 6c. `sql_plan_answer_only=False` + `_run_sql_loop` fails (`no_action`) and falls back to `pack`:
    code_fb, preds_fb, logs_fb, _ = _run_d4_e2e(
        tmp_path, "f6_fallback_pack",
        [("items.csv", csv_items, "SRC_IT")],
        q_it,
        [
            u_sum,
            "not valid json",
            "still not valid json",
            {"answer": "The sum of val is 30.", "citations": ["E1"]},
        ],
        sql_understand=True,
        sql_shape_notes=True,
        sql_plan_execute=True,
        sql_plan_answer_only=False,
    )
    assert code_fb == 0 and preds_fb["q_seed"]["answer"] == "The sum of val is 30."
    cnt_fb = [e for e in logs_fb if e.get("type") == "answer"][0]["counters"]
    assert cnt_fb["d4_evaluated"] == 1 and cnt_fb["d4_executed"] == 0 and cnt_fb["d4_fallback"] == 1
    assert cnt_fb["d4_fallback_reason"] == ["seeded_loop_fallback"]


def test_r4_coverage_shape_none_count_two_year_and_gtfs_hints(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import resolve_d4_shape_targets
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1. Without verified D3 `wide_year_groups` (`shape=None` or 2-year CSV), 2-year columns MUST fall back!
    csv_stats = (
        b"region,unemployment_2018,unemployment_2022,population_2019,population_2024\n"
        b"North,5.2,4.8,1000,1100\n"
    )
    csv_energy = b"region,gwh_2019,gwh_2024\nNorth,10.0,15.0\n"
    with _make_session_db(
        tmp_path / "cov_s0", {"stats.csv": csv_stats, "energy.csv": csv_energy},
    ) as sess:
        b_st = (Binding(1, 1, (Reading("stats", "region"),), (Candidate("stats", "region", "North"),), BOUND),)
        out_pop = run_plan_sql(
            Understanding(
                (
                    Part(
                        "CHANGE", "population", "region", table="stats", old="2019", new="2024",
                        filters=(Filter("region", "North"),),
                    ),
                ),
                "decimal",
            ),
            b_st, session=sess, shape=_shape((_table_facts(table="stats", row_count=1, unique_key_cols=("region",)),)),
        )
        assert out_pop.used_d4 is False and out_pop.fallback_reason == "unknown_measure_column"

        b_en = (Binding(1, 1, (Reading("energy", "region"),), (Candidate("energy", "region", "North"),), BOUND),)
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "energy in MW", "region", table="energy", old="2019", new="2024",
                        filters=(Filter("region", "North"),),
                    ),
                ),
                "decimal",
            ),
            b_en, session=sess, shape=_shape((_table_facts(table="energy", row_count=1, unique_key_cols=("region",)),)),
        ) == (None, "unknown_measure_column")

    # 2. `resolve_d4_shape_targets` on a GTFS feed + empty-table `Reading`/`Candidate` branches:
    db_g = tmp_path / "cov_gtfs.sqlite"
    with closing(sqlite3.connect(db_g)) as conn, conn:
        conn.execute('CREATE TABLE "routes" ("_row" INTEGER, "route_id" TEXT)')
        conn.execute('CREATE TABLE "trips" ("_row" INTEGER, "trip_id" TEXT)')
        conn.execute('CREATE TABLE "stops" ("_row" INTEGER, "stop_id" TEXT)')
    metas_g = (
        TableMeta(
            name="routes", original_name="routes.txt", row_count=0,
            columns=(ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("route_id", "TEXT", "route_id")),
            locator_kind="row",
        ),
        TableMeta(
            name="trips", original_name="trips.txt", row_count=0,
            columns=(ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("trip_id", "TEXT", "trip_id")),
            locator_kind="row",
        ),
        TableMeta(
            name="stops", original_name="stops.txt", row_count=0,
            columns=(ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("stop_id", "TEXT", "stop_id")),
            locator_kind="row",
        ),
    )
    with SqlSession([("S1", SourceSql("GC", "gtfs.zip", "gtfs", db_g, metas_g))]) as sg:
        req_t, eff_m, need_g = resolve_d4_shape_targets(
            sg,
            ("stops",),
            6,
            d1=Understanding((Part("COUNT", "trips", "trip"),), "count"),
            d1_bindings=(Binding(1, 1, (Reading("", "x"),), (Candidate("", "x", "y"),)),),
        )
        assert set(req_t) == {"routes", "trips"} and eff_m == 6 and need_g is True


def test_r4_round2_wide_year_positive_link_and_unitless_guard(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    csv_stats = (
        b"city,population_2019,population_2020,population_2024\n"
        b"Vantaa,230000,235000,250000\n"
    )
    csv_city_energy = (
        b"city,population_2019,population_2020,population_2024\n"
        b"Vantaa,230000,235000,250000\n"
    )
    csv_city_energy_2yr = (
        b"city,population_2019,population_2024\n"
        b"Vantaa,230000,250000\n"
    )
    tf_stats = _table_facts(
        table="city_stats",
        row_count=1,
        row_is="1 row per city",
        unique_key_cols=("city",),
        wide_year_groups=(("population", "2019", "2024", ""),),
    )
    tf_city_energy = _table_facts(
        table="city_energy",
        row_count=1,
        row_is="1 row per city",
        unique_key_cols=("city",),
        wide_year_groups=(("population", "2019", "2024", ""),),
    )
    with _make_session_db(
        tmp_path / "r2_wide",
        {
            "city_stats.csv": csv_stats,
            "city_energy.csv": csv_city_energy,
            "city_energy_2yr.csv": csv_city_energy_2yr,
        },
    ) as sess:
        b_cs = (Binding(1, 1, (Reading("city_stats", "city"),), (Candidate("city_stats", "city", "Vantaa"),), BOUND),)
        b_ce = (
            Binding(1, 1, (Reading("city_energy", "city"),), (Candidate("city_energy", "city", "Vantaa"),), BOUND),
        )
        b_ce2 = (
            Binding(
                1, 1, (Reading("city_energy_2yr", "city"),),
                (Candidate("city_energy_2yr", "city", "Vantaa"),), BOUND,
            ),
        )

        # R2 PROBE A: Unrelated measure `"rainfall"` on `city_stats` (`population_2019..2024`) -> FAIL CLOSED!
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "rainfall", "city", table="city_stats", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "percentage",
            ),
            b_cs, session=sess, shape=_shape((tf_stats, tf_city_energy)),
        ) == (None, "ambiguous_wide_group")

        # R2 PROBE B1: `"energy consumption in GWh"` on `city_stats` (unitless `population_*`) -> FAIL CLOSED!
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "energy consumption in GWh", "city", table="city_stats", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_cs, session=sess, shape=_shape((tf_stats, tf_city_energy)),
        ) == (None, "ambiguous_wide_group")

        # R2 PROBE B2: `"energy consumption in GWh"` on `city_energy` (table name contains `"energy"`,
        # but `population_2019..2024` has no verified D3 unit!) -> MUST fail closed!
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "energy consumption in GWh", "city", table="city_energy", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_ce, session=sess, shape=_shape((tf_stats, tf_city_energy)),
        )[0] is None
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "VALUE", "energy consumption in GWh", "city", table="city_energy",
                        filters=(Filter("city", "Vantaa"), Filter("year", "2024")),
                    ),
                ),
                "decimal",
            ),
            (*b_ce, Binding(1, 2, ())), session=sess, shape=_shape((tf_stats, tf_city_energy)),
        )[0] is None
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "energy consumption", "city", table="city_energy_2yr", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_ce2, session=sess,
            shape=_shape((_table_facts(table="city_energy_2yr", row_count=1, unique_key_cols=("city",)),)),
        ) == (None, "unknown_measure_column")

        # R2 PROBE C: `VALUE` with `year_override` of unrelated `"rainfall"` on `city_stats` -> FAIL CLOSED!
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "VALUE", "rainfall", "city", table="city_stats",
                        filters=(Filter("city", "Vantaa"), Filter("year", "2024")),
                    ),
                ),
                "decimal",
            ),
            (*b_cs, Binding(1, 2, ())), session=sess, shape=_shape((tf_stats, tf_city_energy)),
        ) == (None, "ambiguous_wide_group")

        # Bare `"total"` (`is_pure_sum=True`) fails closed on `city_stats`, while `"population"` resolves cleanly:
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "VALUE", "total", "city", table="city_stats",
                        filters=(Filter("city", "Vantaa"), Filter("year", "2024")),
                    ),
                ),
                "decimal",
            ),
            (*b_cs, Binding(1, 2, ())), session=sess, shape=_shape((tf_stats, tf_city_energy)),
        ) == (None, "ambiguous_wide_group")
        out_tot = run_plan_sql(
            Understanding(
                (
                    Part(
                        "VALUE", "population", "city", table="city_stats",
                        filters=(Filter("city", "Vantaa"), Filter("year", "2024")),
                    ),
                ),
                "decimal",
            ),
            (*b_cs, Binding(1, 2, ())), session=sess, shape=_shape((tf_stats, tf_city_energy)),
        )
        assert out_tot.used_d4 is True and out_tot.execution is not None
        assert out_tot.execution.values["value"] == pytest.approx(250000.0)

    # Cross-lingual single wide-year group (`Tulokset`, Finnish `energiankulutus_gwh` [GWh]) + bare-year `c`:
    db_x = tmp_path / "r2_xling.sqlite"
    with closing(sqlite3.connect(db_x)) as conn, conn:
        conn.execute(
            'CREATE TABLE "tulokset" ("_row" INTEGER, "city" TEXT, '
            '"energiankulutus_gwh_2019" REAL, "energiankulutus_gwh_2020" REAL, "energiankulutus_gwh_2024" REAL)'
        )
        conn.execute("INSERT INTO \"tulokset\" VALUES (1, 'Vantaa', 5.0, 5.5, 6.0)")
        conn.execute('CREATE TABLE "bare_yr" ("_row" INTEGER, "metric" TEXT, "2019" REAL, "2020" REAL, "2024" REAL)')
        conn.execute("INSERT INTO \"bare_yr\" VALUES (1, 'Rainfall', 600.0, 620.0, 650.0)")
    m_tul = TableMeta(
        name="tulokset", original_name="Tulokset", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("city", "TEXT", "city"),
            ColumnMeta("energiankulutus_gwh_2019", "REAL", "2019"),
            ColumnMeta("energiankulutus_gwh_2020", "REAL", "2020"),
            ColumnMeta("energiankulutus_gwh_2024", "REAL", "2024"),
        ),
        locator_kind="sheet_row", sheet_name="Tulokset",
    )
    m_bare = TableMeta(
        name="bare_yr", original_name="bare_yr", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("metric", "TEXT", "metric"),
            ColumnMeta("2019", "REAL", "2019"),
            ColumnMeta("2020", "REAL", "2020"),
            ColumnMeta("2024", "REAL", "2024"),
        ),
        locator_kind="sheet_row", sheet_name="bare_yr",
    )
    tf_tul = _table_facts(
        table="tulokset", row_count=1, unique_key_cols=("city",),
        wide_year_groups=(("energiankulutus_gwh", "2019", "2024", "GWh"),),
    )
    tf_bare = _table_facts(
        table="bare_yr", row_count=1, unique_key_cols=("metric",),
        wide_year_groups=(("c", "2019", "2024", ""),),
    )
    with SqlSession([("S1", SourceSql("SX", "stats.xlsx", "xlsx", db_x, (m_tul, m_bare)))]) as sx:
        b_t = (Binding(1, 1, (Reading("tulokset", "city"),), (Candidate("tulokset", "city", "Vantaa"),), BOUND),)
        # Unlinked English `"energy consumption in MWh"` / `"energy imports in GWh"` on `Tulokset` fail closed,
        # while linked `"energiankulutus in MW"` returns `unit_mismatch` and `"energiankulutus in MWh"` scales x1000:
        for unlinked_en in ("rainfall", "energy consumption in MWh", "energy imports in GWh"):
            assert compile_plan(
                Understanding(
                    (
                        Part(
                            "VALUE", unlinked_en, "city", table="tulokset",
                            filters=(Filter("city", "Vantaa"), Filter("year", "2024")),
                        ),
                    ),
                    "decimal",
                ),
                (*b_t, Binding(1, 2, ())), session=sx, shape=_shape((tf_tul, tf_bare)),
            ) == (None, "ambiguous_wide_group")
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "energiankulutus in MW", "city", table="tulokset", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_t, session=sx, shape=_shape((tf_tul, tf_bare)),
        ) == (None, "unit_mismatch")
        out_tul = run_plan_sql(
            Understanding(
                (
                    Part(
                        "CHANGE", "energiankulutus in MWh", "city", table="tulokset", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_t, session=sx, shape=_shape((tf_tul, tf_bare)),
        )
        assert out_tul.used_d4 is True and out_tul.execution is not None
        assert out_tul.execution.values["abs_diff"] == pytest.approx(1000.0)

        # Bare-year `g[0] == "c"` succeeds when unitless, and rejects unverified physical unit `"in GWh"`:
        b_m = (Binding(1, 1, (Reading("bare_yr", "metric"),), (Candidate("bare_yr", "metric", "Rainfall"),), BOUND),)
        out_bare = run_plan_sql(
            Understanding(
                (
                    Part(
                        "CHANGE", "rainfall", "metric", table="bare_yr", old="2019", new="2024",
                        filters=(Filter("metric", "Rainfall"),),
                    ),
                ),
                "decimal",
            ),
            b_m, session=sx, shape=_shape((tf_tul, tf_bare)),
        )
        assert out_bare.used_d4 is True and out_bare.execution is not None
        assert out_bare.execution.values["abs_diff"] == pytest.approx(50.0)
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "rainfall in GWh", "metric", table="bare_yr", old="2019", new="2024",
                        filters=(Filter("metric", "Rainfall"),),
                    ),
                ),
                "decimal",
            ),
            b_m, session=sx, shape=_shape((tf_tul, tf_bare)),
        ) == (None, "unverified_unit_fact")


def test_r4_round3_finding1_sqlstore_bare_years(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    # 1. Finding 1: Real `SqlStore` (`_make_session_db`) sanitizes bare years `2019..2024` -> `c_2019..c_2024`!
    csv_bare3 = b"metric,2019,2020,2024\nRainfall,600,620,650\nTemperature,12,13,14\n"
    csv_bare2 = b"metric,2019,2024\nRainfall,600,650\nTemperature,12,14\n"
    with _make_session_db(tmp_path / "r3_f1", {"bare3.csv": csv_bare3, "bare2.csv": csv_bare2}) as s_b:
        sn_b = build_shape_notes(s_b, "Rainfall change 2019 to 2024", ("bare3", "bare2"))
        r_chg3 = Understanding(
            (
                Part(
                    "CHANGE", "rainfall", "metric", table="bare3", old="2019", new="2024",
                    filters=(Filter("metric", "Rainfall"),),
                ),
            ),
            "decimal",
        )
        b_chg3 = bind_understanding(r_chg3, s_b, s_b.tables, LEXICON)
        out_b3 = run_plan_sql(r_chg3, b_chg3, session=s_b, shape=sn_b)
        assert out_b3.used_d4 is True and out_b3.execution is not None
        assert out_b3.execution.values["abs_diff"] == pytest.approx(50.0)

        r_val3 = Understanding(
            (
                Part(
                    "VALUE", "rainfall", "metric", table="bare3",
                    filters=(Filter("metric", "Rainfall"), Filter("year", "2024")),
                ),
            ),
            "decimal",
        )
        b_val3 = bind_understanding(r_val3, s_b, s_b.tables, LEXICON)
        out_v3 = run_plan_sql(r_val3, b_val3, session=s_b, shape=sn_b)
        assert out_v3.used_d4 is True and out_v3.execution is not None
        assert out_v3.execution.values["value"] == pytest.approx(650.0)

        # 2-year bare table (`c_2019, c_2024`) has `wide_year_groups=()` in D3 -> MUST fall back (never guess):
        r_chg2 = Understanding(
            (
                Part(
                    "CHANGE", "rainfall", "metric", table="bare2", old="2019", new="2024",
                    filters=(Filter("metric", "Rainfall"),),
                ),
            ),
            "decimal",
        )
        b_chg2 = bind_understanding(r_chg2, s_b, s_b.tables, LEXICON)
        for shp in (sn_b, None):
            out_b2 = run_plan_sql(r_chg2, b_chg2, session=s_b, shape=shp)
            assert out_b2.used_d4 is False and out_b2.execution is None

        r_tot2 = Understanding(
            (
                Part(
                    "CHANGE", "total", "metric", table="bare2", old="2019", new="2024",
                    filters=(Filter("metric", "Rainfall"),),
                ),
            ),
            "decimal",
        )
        out_tot2 = run_plan_sql(r_tot2, b_chg2, session=s_b, shape=sn_b)
        assert out_tot2.used_d4 is False and out_tot2.execution is None

        # Unverified physical unit `"in GWh"` on `bare2` (`wide_year_groups=()`) also fails closed:
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "rainfall in GWh", "metric", table="bare2", old="2019", new="2024",
                        filters=(Filter("metric", "Rainfall"),),
                    ),
                ),
                "decimal",
            ),
            b_chg2, session=s_b, shape=sn_b,
        ) == (None, "unknown_measure_column")


def test_r4_round3_finding2_varies_by_row_all_columns(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    # 2. Finding 2: `varies_by_row` per-row parenthesized units attach to `measure_cols_u[0]` (`value`) in D3,
    #    so both `value` and non-additive `avg_val` on that table MUST fail closed with `mixed_row_units`!
    csv_m1 = (
        b"indicator,value,avg_val\n"
        b"Electricity (GWh),120,110\n"
        b"Renewable share (%),35,30\n"
    )
    csv_mlong = (
        b"year,indicator,value\n"
        b"2019,Electricity (GWh),100\n"
        b"2020,Electricity (GWh),110\n"
        b"2024,Electricity (GWh),120\n"
        b"2019,Renewable share (%),25\n"
        b"2020,Renewable share (%),30\n"
        b"2024,Renewable share (%),35\n"
    )
    with _make_session_db(tmp_path / "r3_f2", {"mixed_one.csv": csv_m1, "mixed_long.csv": csv_mlong}) as s_m:
        sn_m = build_shape_notes(s_m, "values in 2020 and 2024", ("mixed_one", "mixed_long"))
        assert compile_plan(
            Understanding((Part("SUM", "value", "indicator", table="mixed_one"),), "decimal"),
            (), session=s_m, shape=sn_m,
        ) == (None, "mixed_row_units")
        assert compile_plan(
            Understanding((Part("AVG", "avg_val", "indicator", table="mixed_one"),), "decimal"),
            (), session=s_m, shape=sn_m,
        ) == (None, "mixed_row_units")
        r_mv = Understanding(
            (
                Part(
                    "VALUE", "avg_val", "indicator", table="mixed_one",
                    filters=(Filter("indicator", "Electricity (GWh)"),),
                ),
            ),
            "decimal",
        )
        b_mv = bind_understanding(r_mv, s_m, s_m.tables, LEXICON)
        assert compile_plan(r_mv, b_mv, session=s_m, shape=sn_m) == (None, "mixed_row_units")

        r_mb_sum = Understanding(
            (Part("SUM", "value", "indicator", table="mixed_long"),), "decimal",
        )
        assert compile_plan(r_mb_sum, (), session=s_m, shape=sn_m) == (None, "mixed_row_units")
        r_mb_chg = Understanding(
            (
                Part(
                    "CHANGE", "value", "indicator", table="mixed_long", old="2020", new="2024",
                    filters=(Filter("indicator", "Electricity (GWh)"),),
                ),
            ),
            "decimal",
        )
        b_mb = bind_understanding(r_mb_chg, s_m, s_m.tables, LEXICON)
        assert compile_plan(r_mb_chg, b_mb, session=s_m, shape=sn_m) == (None, "mixed_row_units")


def test_r4_round3_finding3_unit_metadata_columns(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    # 3. Finding 3: Dedicated `unit` / `*_unit` TEXT metadata columns MUST fail closed (`mixed_row_units`)
    #    unless pinned by an exact `EQUALS` filter, without false-positiving on `business_unit` or `housing_units`!
    csv_reg = b"indicator,unit,value\nEnergy,GWh,10\nShare,%,25\n"
    csv_cust = b"sector,custom_unit,amount\nResidential,square metres,1200\nCommercial,ha,5\n"
    csv_biz = b"business_unit,housing_units,revenue\nRetail,50,100\nWholesale,30,200\n"
    with _make_session_db(
        tmp_path / "r3_f3", {"mixed_reg.csv": csv_reg, "custom_u.csv": csv_cust, "biz_u.csv": csv_biz},
    ) as s_u:
        sn_u = build_shape_notes(s_u, "value in MWh", ("mixed_reg", "custom_u", "biz_u"))
        # R3 PROBE 3A: Unpinned `unit` column on `SUM(value)` -> `mixed_row_units`!
        assert compile_plan(
            Understanding((Part("SUM", "value", "indicator", table="mixed_reg"),), "decimal"),
            (), session=s_u, shape=sn_u,
        ) == (None, "mixed_row_units")

        # R3 PROBE 3B: `VALUE` in `MWh` with only `Filter("indicator", "Energy")` (`unit` unpinned, or `EXCLUDE`) ->
        # MUST fail closed (`mixed_row_units`) instead of stamping `10 MWh` (1,000x wrong)!
        r_3b = Understanding(
            (
                Part(
                    "VALUE", "value in MWh", "indicator", table="mixed_reg",
                    filters=(Filter("indicator", "Energy"),),
                ),
            ),
            "decimal",
        )
        b_3b = bind_understanding(r_3b, s_u, s_u.tables, LEXICON)
        assert compile_plan(r_3b, b_3b, session=s_u, shape=sn_u) == (None, "mixed_row_units")
        r_3b_ex = Understanding(
            (
                Part(
                    "VALUE", "value", "indicator", table="mixed_reg",
                    filters=(Filter("indicator", "Energy"), Filter("unit", "%", polarity=EXCLUDE)),
                ),
            ),
            "decimal",
        )
        b_3b_ex = bind_understanding(r_3b_ex, s_u, s_u.tables, LEXICON)
        assert compile_plan(r_3b_ex, b_3b_ex, session=s_u, shape=sn_u) == (None, "mixed_row_units")

        # Pinned `Filter("unit", "GWh")` on `mixed_reg` has `units=()` in D3, so BOTH `"value in MWh"` and `"value"`
        # MUST fail closed (`mixed_row_units`); when D3 provides a verified constant `units` entry, both succeed!
        r_pin = Understanding(
            (
                Part(
                    "VALUE", "value in MWh", "indicator", table="mixed_reg",
                    filters=(Filter("indicator", "Energy"), Filter("unit", "GWh")),
                ),
            ),
            "decimal",
        )
        b_pin = bind_understanding(r_pin, s_u, s_u.tables, LEXICON)
        assert compile_plan(r_pin, b_pin, session=s_u, shape=sn_u) == (None, "mixed_row_units")
        r_pin_raw = Understanding(
            (
                Part(
                    "VALUE", "value", "indicator", table="mixed_reg",
                    filters=(Filter("indicator", "Energy"), Filter("unit", "GWh")),
                ),
            ),
            "decimal",
        )
        b_pin_raw = bind_understanding(r_pin_raw, s_u, s_u.tables, LEXICON)
        assert compile_plan(r_pin_raw, b_pin_raw, session=s_u, shape=sn_u) == (None, "mixed_row_units")

        tf_ver_gwh = _table_facts(
            table="mixed_reg",
            unique_key_cols=("indicator",),
            units=({"column": "value", "unit": "GWh", "scale": "", "row_unit_map": {}, "verified": True},),
        )
        out_pin_mwh = run_plan_sql(r_pin, b_pin, session=s_u, shape=_shape((tf_ver_gwh,)))
        assert out_pin_mwh.used_d4 is True and out_pin_mwh.plan is not None and out_pin_mwh.execution is not None
        assert out_pin_mwh.plan.unit == "MWh"
        assert out_pin_mwh.execution.values["value"] == pytest.approx(10000.0)
        out_pin = run_plan_sql(r_pin_raw, b_pin_raw, session=s_u, shape=_shape((tf_ver_gwh,)))
        assert out_pin.used_d4 is True and out_pin.execution is not None and out_pin.plan is not None
        assert out_pin.plan.unit == "GWh"
        assert out_pin.execution.values["value"] == pytest.approx(10.0)

        # `*_unit` TEXT column (`custom_unit` with `'square metres'`, `'ha'`) fails closed when unpinned:
        assert compile_plan(
            Understanding((Part("SUM", "amount", "sector", table="custom_u"),), "decimal"),
            (), session=s_u, shape=sn_u,
        ) == (None, "mixed_row_units")

        # Entity `business_unit` (`'Retail'`, `'Wholesale'`) and numeric `housing_units` (`INTEGER`) succeed cleanly:
        out_rev = run_plan_sql(
            Understanding((Part("SUM", "revenue", "business_unit", table="biz_u"),), "decimal"),
            (), session=s_u, shape=sn_u,
        )
        assert out_rev.used_d4 is True and out_rev.execution is not None
        assert out_rev.execution.values["value"] == pytest.approx(300.0)
        out_hu = run_plan_sql(
            Understanding((Part("SUM", "housing_units", "business_unit", table="biz_u"),), "decimal"),
            (), session=s_u, shape=sn_u,
        )
        assert out_hu.used_d4 is True and out_hu.execution is not None
        assert out_hu.execution.values["value"] == pytest.approx(80.0)


def test_r4_round4_finding1_pinned_pct_unit_column_unverified_scale(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    csv_pct = b"indicator,unit,value\nEnergy,GWh,12.0\nShare,%,0.5\nAltShare,percent,0.25\n"
    with _make_session_db(tmp_path / "r4_f1", {"mixed_pct.csv": csv_pct}) as sess:
        sn = build_shape_notes(sess, "What was Share?", ("mixed_pct",))
        for ind_val, u_val, atype in (
            ("Share", "%", "percentage"),
            ("Share", "%", "decimal"),
            ("AltShare", "percent", "percentage"),
        ):
            r_pct = Understanding(
                (
                    Part(
                        "VALUE", "value", "indicator", table="mixed_pct",
                        filters=(Filter("indicator", ind_val), Filter("unit", u_val)),
                    ),
                ),
                atype,
            )
            b_pct = bind_understanding(r_pct, sess, sess.tables, LEXICON)
            assert compile_plan(r_pct, b_pct, session=sess, shape=sn) == (None, "mixed_row_units")


def test_r4_round4_finding2_currency_compound_two_ucols_and_limit200(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    csv_prices = b"item,price_unit,rate_unit,amount\nElectricity,EUR,EUR/MWh,85.0\nGas,USD,$/MWh,42.0\n"
    csv_two_u = b"indicator,unit,price_unit,value\nEnergy,GWh,EUR,10.0\nGas,GWh,USD,20.0\n"
    sat_lines = ["id,code_unit,amount"] + [f"{i},K{i:03d},1.0" for i in range(200)] + ["200,EUR,1.0"]
    csv_sat = ("\n".join(sat_lines) + "\n").encode("utf-8")
    csv_ok = b"group_unit,count_val\nM/F,10\nN/A,5\nopt in/out,3\n"

    with _make_session_db(
        tmp_path / "r4_f2",
        {
            "prices.csv": csv_prices,
            "two_u.csv": csv_two_u,
            "sat205.csv": csv_sat,
            "gender_ok.csv": csv_ok,
        },
    ) as sess:
        sn = build_shape_notes(sess, "amounts", ("prices", "two_u", "sat205", "gender_ok"))
        # 1. Currency (`EUR`/`USD`) and compound (`EUR/MWh`, `$/MWh`) `*_unit` columns fail closed when unpinned:
        assert compile_plan(
            Understanding((Part("SUM", "amount", "item", table="prices"),), "decimal"),
            (), session=sess, shape=sn,
        ) == (None, "mixed_row_units")

        # 2. `two_u.csv`: pinning ONLY `unit='GWh'` while `price_unit` (`EUR`/`USD`) is unpinned -> `mixed_row_units`;
        #    pinning BOTH `unit='GWh'` and `price_unit='EUR'` (2 conflicting units) -> `mixed_row_units`!
        r_one_pin = Understanding(
            (Part("SUM", "value", "indicator", table="two_u", filters=(Filter("unit", "GWh"),)),),
            "decimal",
        )
        b_one_pin = bind_understanding(r_one_pin, sess, sess.tables, LEXICON)
        assert compile_plan(r_one_pin, b_one_pin, session=sess, shape=sn) == (None, "mixed_row_units")

        r_two_pin = Understanding(
            (
                Part(
                    "VALUE", "value", "indicator", table="two_u",
                    filters=(
                        Filter("indicator", "Energy"),
                        Filter("unit", "GWh"),
                        Filter("price_unit", "EUR"),
                    ),
                ),
            ),
            "decimal",
        )
        b_two_pin = bind_understanding(r_two_pin, sess, sess.tables, LEXICON)
        assert compile_plan(r_two_pin, b_two_pin, session=sess, shape=sn) == (None, "mixed_row_units")

        # 3. `LIMIT 200` saturation on `sat205.csv` fails closed (`mixed_row_units`) instead of missing row 201 `'EUR'`:
        assert compile_plan(
            Understanding((Part("SUM", "amount", "id", table="sat205"),), "decimal"),
            (), session=sess, shape=sn,
        ) == (None, "mixed_row_units")

        # 4. Non-unit slash codes (`M/F`, `N/A`, `opt in/out`) do NOT false-positive:
        out_ok = run_plan_sql(
            Understanding((Part("SUM", "count_val", "group_unit", table="gender_ok"),), "decimal"),
            (), session=sess, shape=sn,
        )
        assert out_ok.used_d4 is True and out_ok.execution is not None
        assert out_ok.execution.values["value"] == pytest.approx(18.0)


def test_d42_item3_units_only_from_d1_and_verified_d3_and_numeric_sentinel_guard(tmp_path) -> None:
    import ast
    import inspect
    import json
    import sqlite3
    from contextlib import closing
    from importlib import resources
    from pathlib import Path
    from types import SimpleNamespace
    import tomllib
    import genai_skopje.sql.plan_sql as plan_sql_mod
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.plan_sql import _clean_measure_and_unit, _col_null_markers
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1. Zero question-text unit scanners/regexes in `plan_sql.py` and `shape_lexicon.toml`:
    assert "question" not in inspect.signature(compile_plan).parameters
    assert "question" not in inspect.signature(run_plan_sql).parameters
    mod_src = Path(plan_sql_mod.__file__).read_text(encoding="utf-8")
    mod_tree = ast.parse(mod_src)
    fn_names = {n.name for n in ast.walk(mod_tree) if isinstance(n, ast.FunctionDef)}
    banned_fns = {
        "_extract_question_output_unit",
        "_extract_non_pct_units",
        "_non_unit_filter_spans",
        "_reading_non_unit_filter_spans",
        "_has_valid_output_unit_tail",
        "_allow_question_unit_span",
    }
    assert not (fn_names & banned_fns)
    assert "_ABBREV_DOT_RE" not in mod_src
    raw_lex = tomllib.loads(
        resources.files("genai_skopje.sql").joinpath("shape_lexicon.toml").read_text(encoding="utf-8")
    )
    usec = raw_lex["unit_columns"]
    for removed_key in (
        "lowercase_only_symbols",
        "output_unit_preps",
        "output_conjunctions",
        "output_follow_words",
    ):
        assert removed_key not in usec

    # 2. D1 `part.measure` / `part.unit` + D3 verified `units` conversion vs fallback when missing:
    assert _clean_measure_and_unit("mass in tonnes", LEXICON)[:2] == ("mass", "t")
    assert _clean_measure_and_unit("power (kilowatts)", LEXICON)[:2] == ("power", "kW")
    assert _clean_measure_and_unit("power", LEXICON, part_unit="kW")[:2] == ("power", "kW")

    gj_area = json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"zone_id": "Z1", "district": "Centar"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[21.42, 41.99], [21.43, 41.99], [21.43, 42.00], [21.42, 42.00], [21.42, 41.99]]],
            },
        }],
    }).encode("utf-8")
    csv_unitless = b"district,area\nCentar,25000.0\nKarposh,15000.0\n"
    with _make_session_db(
        tmp_path / "d42_i3", {"zones.geojson": gj_area, "plain_area.csv": csv_unitless},
    ) as sess:
        sn = build_shape_notes(sess, "area", ("zones", "plain_area"))
        # Verified `geom_area_m2` (`m2` in D3 `units`) + D1 `"geom_area_m2 in ha"` converts `/ 10000` -> `ha`!
        out_ha = run_plan_sql(
            Understanding((Part("SUM", "geom_area_m2 in ha", "zone_id", table="zones"),), "decimal"),
            (), session=sess, shape=sn,
        )
        out_m2 = run_plan_sql(
            Understanding((Part("SUM", "geom_area_m2", "zone_id", table="zones"),), "decimal"),
            (), session=sess, shape=sn,
        )
        assert out_ha.used_d4 is True and out_m2.used_d4 is True
        assert out_ha.plan is not None and out_ha.plan.unit == "ha"
        assert out_m2.execution is not None and out_ha.execution is not None
        assert out_m2.execution.values["value"] == pytest.approx(out_ha.execution.values["value"] * 10000.0)

        # Unitless CSV `plain_area` (`tf.units == ()`): D1 asking `"area in ha"` MUST NOT stamp `"ha"` — FALL BACK!
        assert compile_plan(
            Understanding((Part("SUM", "area in ha", "district", table="plain_area"),), "decimal"),
            (), session=sess, shape=sn,
        ) == (None, "unverified_unit_fact")
        assert compile_plan(
            Understanding((Part("SUM", "area in %", "district", table="plain_area"),), "percentage"),
            (), session=sess, shape=sn,
        ) == (None, "unverified_unit_fact")

    # 3. `_block` unit conflict where `ColumnMeta.unit` holds `'GWh'` on block 1 while D3 `units == ()`:
    #    D4 MUST NOT trust raw `ColumnMeta.unit` or `TableMeta.unit` — requesting `"val in MWh"` falls back!
    db_blk = tmp_path / "blk_u.sqlite"
    with closing(sqlite3.connect(db_blk)) as conn, conn:
        conn.execute('CREATE TABLE "b_tbl" ("_row" INTEGER, "_block" TEXT, "sector" TEXT, "val" REAL)')
        conn.executemany(
            'INSERT INTO "b_tbl" VALUES (?, ?, ?, ?)',
            [(1, "Energy (GWh)", "Res", 10.0), (2, "Share (%)", "Res", 25.0)],
        )
    m_bt = TableMeta(
        name="b_tbl", original_name="b_tbl", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("sector", "TEXT", "sector"),
            ColumnMeta("val", "REAL", "val (GWh)", unit="GWh"),
        ),
        locator_kind="sheet_row", sheet_name="S1", unit="GWh",
    )
    tf_bt = _table_facts(
        table="b_tbl", row_count=2, block_values=("Energy (GWh)", "Share (%)"), units=(),
    )
    with SqlSession([("S1", SourceSql("SB", "b.xlsx", "xlsx", db_blk, (m_bt,)))]) as sb:
        r_bu = Understanding(
            (
                Part(
                    "VALUE", "val in MWh", "sector", table="b_tbl",
                    filters=(Filter("_block", "Energy (GWh)"), Filter("sector", "Res")),
                ),
            ),
            "decimal",
        )
        b_bu = bind_understanding(r_bu, sb, sb.tables, LEXICON)
        assert compile_plan(r_bu, b_bu, session=sb, shape=_shape((tf_bt,))) == (None, "unverified_unit_fact")

    # 4. Numeric `-1` in `null_markers` WITHOUT `documented_in_source=True` (`pregled-D3-3.md:31`):
    #    D4 MUST NEVER treat `-1` as NULL — fails closed (`undocumented_numeric_sentinel`) across SUM, VALUE,
    #    CHANGE, and BOUND numeric filters!
    db_s = tmp_path / "neg1.sqlite"
    with closing(sqlite3.connect(db_s)) as conn, conn:
        conn.execute('CREATE TABLE "obs" ("_row" INTEGER, "station" TEXT, "yr" INTEGER, "temp_c" INTEGER)')
        conn.executemany(
            'INSERT INTO "obs" VALUES (?, ?, ?, ?)',
            [(1, "S1", 2020, -1), (2, "S1", 2024, 5), (3, "S2", 2024, 8)],
        )
    m_obs = TableMeta(
        name="obs", original_name="obs.csv", row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("station", "TEXT", "station"),
            ColumnMeta("yr", "INTEGER", "yr"),
            ColumnMeta("temp_c", "INTEGER", "temp_c"),
        ),
        locator_kind="row",
    )
    tf_undoc_neg1 = _table_facts(
        table="obs",
        row_count=3,
        unique_key_cols=("station", "yr"),
        null_markers=({
            "column": "temp_c",
            "sql_type": "INTEGER",
            "markers": [-1],
            "documented_in_source": False,
            "from_markers_table": False,
            "verified": True,
        },),
    )
    assert _col_null_markers(tf_undoc_neg1, "temp_c") == ()
    with SqlSession([("S1", SourceSql("SO", "obs.csv", "csv", db_s, (m_obs,)))]) as s_obs:
        assert compile_plan(
            Understanding((Part("AVG", "temp_c", "station", table="obs"),), "decimal"),
            (), session=s_obs, shape=_shape((tf_undoc_neg1,)),
        ) == (None, "undocumented_numeric_sentinel")
        r_v1 = Understanding(
            (
                Part(
                    "VALUE", "temp_c", "station", table="obs",
                    filters=(Filter("station", "S1"), Filter("yr", "2020")),
                ),
            ),
            "decimal",
        )
        b_v1 = bind_understanding(r_v1, s_obs, s_obs.tables, LEXICON)
        assert compile_plan(r_v1, b_v1, session=s_obs, shape=_shape((tf_undoc_neg1,))) == (
            None, "undocumented_numeric_sentinel",
        )
        r_flt_b = Understanding(
            (Part("COUNT", "obs", "station", table="obs", filters=(Filter("temp_c", "5"),)),), "count",
        )
        b_flt_b = (
            Binding(1, 1, (Reading("obs", "temp_c"),), (Candidate("obs", "temp_c", "5"),), BOUND),
        )
        assert compile_plan(r_flt_b, b_flt_b, session=s_obs, shape=_shape((tf_undoc_neg1,))) == (
            None, "undocumented_numeric_sentinel",
        )


def test_d42_items1_and_2_wide_years_only_from_d3_and_long_table_measure_link(tmp_path) -> None:
    import ast
    from pathlib import Path
    import genai_skopje.sql.plan_sql as plan_sql_mod
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    # 1. `_infer_two_year_group` MUST be completely absent from `plan_sql.py`:
    mod_tree = ast.parse(Path(plan_sql_mod.__file__).read_text(encoding="utf-8"))
    fn_names = {n.name for n in ast.walk(mod_tree) if isinstance(n, ast.FunctionDef)}
    assert "_infer_two_year_group" not in fn_names

    # 2. Item 1 reproducer: `pop_m_2019, pop_m_2024` (D3 `wide_year_groups=()`, `wide_years_verified=False`)
    #    MUST fall back (`used_d4=False`, `unknown_measure_column`) and NEVER stamp `"m"` onto population;
    #    and 3-year `pop_m_2019, pop_m_2021, pop_m_2024` (`wide_year_groups=(('pop_m', '2019', '2024', ''),)`)
    #    executes with `unit == ""` (never `"m"`!).
    csv_pop2 = b"city,pop_m_2019,pop_m_2024\nSkopje,21000,22000\nBitola,8000,7900\n"
    csv_pop3 = b"city,pop_m_2019,pop_m_2021,pop_m_2024\nSkopje,21000,21500,22000\nBitola,8000,7950,7900\n"
    csv_trees_long = (
        b"year,district,trees_planted\n"
        b"2019,Centar,120\n2020,Centar,140\n2021,Centar,150\n2024,Centar,180\n"
        b"2019,Karposh,90\n2020,Karposh,95\n2021,Karposh,100\n2024,Karposh,110\n"
    )
    with _make_session_db(
        tmp_path / "d42_i12",
        {"pop2.csv": csv_pop2, "pop3.csv": csv_pop3, "forestry.csv": csv_trees_long},
    ) as sess:
        sn = build_shape_notes(sess, "population and trees 2019 to 2024", ("pop2", "pop3", "forestry"))

        r_p2 = Understanding(
            (
                Part(
                    "CHANGE", "population", "city", table="pop2", old="2019", new="2024",
                    filters=(Filter("city", "Skopje"),),
                ),
            ),
            "decimal",
        )
        b_p2 = bind_understanding(r_p2, sess, sess.tables, LEXICON)
        out_p2 = run_plan_sql(r_p2, b_p2, session=sess, shape=sn)
        assert out_p2.used_d4 is False and out_p2.fallback_reason == "unknown_measure_column"
        assert out_p2.execution is None

        r_p3 = Understanding(
            (
                Part(
                    "CHANGE", "pop_m", "city", table="pop3", old="2019", new="2024",
                    filters=(Filter("city", "Skopje"),),
                ),
            ),
            "decimal",
        )
        b_p3 = bind_understanding(r_p3, sess, sess.tables, LEXICON)
        out_p3 = run_plan_sql(r_p3, b_p3, session=sess, shape=sn)
        # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
        assert out_p3.used_d4 is False and out_p3.fallback_reason == "unverified_unit_fact"

        # Unverified `wide_years_verified=False` even when `wide_year_groups` is populated MUST fail closed:
        tf_unv_wy = _table_facts(
            table="pop3",
            row_count=2,
            unique_key_cols=("city",),
            wide_year_groups=(("pop_m", "2019", "2024", ""),),
            wide_years_verified=False,
        )
        assert compile_plan(r_p3, b_p3, session=sess, shape=_shape((tf_unv_wy,))) == (None, "unverified_wide_years")
        r_p3_val = Understanding(
            (
                Part(
                    "VALUE", "pop_m", "city", table="pop3",
                    filters=(Filter("city", "Skopje"), Filter("year", "2024")),
                ),
            ),
            "decimal",
        )
        b_p3_val = (*b_p3, Binding(1, 2, ()))
        assert compile_plan(r_p3_val, b_p3_val, session=sess, shape=_shape((tf_unv_wy,))) == (
            None, "unverified_wide_years",
        )

        # 3. Item 2 reproducer: `CHANGE "population"` over long table `forestry` (`trees_planted`)
        #    MUST fail closed with `"unknown_measure_column"`, while linked `"trees planted"` succeeds!
        assert sess.long_tables and "forestry" in sess.long_tables
        r_wrong_long = Understanding(
            (
                Part(
                    "CHANGE", "population", "district", table="forestry", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_for = bind_understanding(r_wrong_long, sess, sess.tables, LEXICON)
        assert compile_plan(r_wrong_long, b_for, session=sess, shape=sn) == (None, "unknown_measure_column")

        r_ok_long = Understanding(
            (
                Part(
                    "CHANGE", "trees planted", "district", table="forestry", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_ok_for = bind_understanding(r_ok_long, sess, sess.tables, LEXICON)
        out_ok_long = run_plan_sql(r_ok_long, b_ok_for, session=sess, shape=sn)
        assert out_ok_long.used_d4 is True and out_ok_long.execution is not None
        assert out_ok_long.execution.values["abs_diff"] == pytest.approx(60.0)


def test_d42_item6_lexicon_constants_no_hardcoded_trips_or_aux_names() -> None:
    import ast
    from pathlib import Path
    import genai_skopje.sql.plan_sql as plan_sql_mod

    src = Path(plan_sql_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"trips", "routes", "_trips", "trips.txt", "notes"}
    found = [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in forbidden
    ]
    assert found == [], f"Hardcoded table/file names in plan_sql.py: {found}"

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_build_relations":
            fn_consts = [
                c.value for c in ast.walk(node)
                if isinstance(c, ast.Constant) and isinstance(c.value, str)
            ]
            assert "markers" not in fn_consts and "notes" not in fn_consts


def test_d42_general_unverified_d3_facts_always_fallback_without_verified_plan_facts(tmp_path, monkeypatch) -> None:
    """General contract guard (`pregled-D4.md` line 31): ANY unverified D3 fact forces `used_d4 = False`
    and guarantees zero `'Verified plan facts'` in model request bodies."""
    import json
    from types import SimpleNamespace
    from genai_skopje.dataset import Question
    import genai_skopje.sql.agent as sql_agent_mod
    from genai_skopje.sql.plan_sql import _Relation, _resolve_measure_column
    from genai_skopje.sql.shape_notes import ShapeNotesResult
    from genai_skopje.sql.store import ColumnMeta
    from packing.packingfixtures import xlsx

    # 1. Unit-level check that `shape=None` or empty `ShapeNotesResult` ALWAYS returns `used_d4=False`:
    csv_parks = (
        b"park_id,order_id,district,opened_date,area_m2,part_m2,tot_m2\n"
        b"P1,O1,North,2024-03-10,10000.0,4000.0,10000.0\n"
        b"P2,O1,North,2024-03-15,20000.0,6000.0,20000.0\n"
    )
    with _make_session_db(
        tmp_path / "u_gen", {"parks.csv": csv_parks, "depts.csv": b"dept_id,name\nD1,North\n"},
    ) as sess:
        r_cnt = Understanding((Part("COUNT", "parks", "park", table="parks"),), "count")
        out_none = run_plan_sql(r_cnt, (), session=sess, shape=None)
        assert out_none.used_d4 is False and out_none.fallback_reason == "missing_shape_facts"
        out_empty = run_plan_sql(r_cnt, (), session=sess, shape=ShapeNotesResult("", 0, False, (), ()))
        assert out_empty.used_d4 is False and out_empty.fallback_reason == "missing_table_shape_facts"

        # Multi-table grain stem check when bound table has `unique_keys_verified=False`:
        r_mt_u = Understanding(
            (Part("COUNT", "parks", "park", filters=(Filter("name", "North"),)),), "count",
        )
        b_mt_u = (Binding(1, 1, (Reading("depts", "name"),), (Candidate("depts", "name", "North"),), BOUND),)
        tf_d_unv = _table_facts(table="depts", unique_key_cols=("dept_id",), unique_keys_verified=False)
        tf_p_ver = _table_facts(table="parks", unique_key_cols=("park_id",), unique_keys_verified=True)
        assert compile_plan(r_mt_u, b_mt_u, session=sess, shape=_shape((tf_d_unv, tf_p_ver))) == (
            None, "multi_table_join_unsupported",
        )

    # Direct helper guards: `_resolve_measure_column` with `year_override` on unverified `wide_years_verified=False`
    # and `_filter_bound_col_low` when `column_status == UNKNOWN` (value-bound subset vs unbound):
    rel_unv_wy = _Relation(
        sql_name="pop3",
        columns=(ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("pop_m_2024", "REAL", "pop_m_2024")),
        has_row=True,
        facts=_table_facts(
            table="pop3", wide_year_groups=(("pop_m", "2019", "2024", ""),), wide_years_verified=False,
        ),
    )
    assert _resolve_measure_column(rel_unv_wy, "pop_m", "", False, year_override="2024") == (
        None, "unverified_wide_years",
    )

    # 2. End-to-end check across EVERY unverified D3 fact category:
    #    D4 MUST return `d4_executed == 0`, `d4_fallback == 1`, and NEVER send `'Verified plan facts'` to the model!
    wb_blk = xlsx({
        "parks": {
            1: ["North", "2019", "2021", "2024"],
            2: ["CatA", 10.0, 15.0, 20.0],
            3: ["Total", 10.0, 15.0, 20.0],
            5: ["South", "2019", "2021", "2024"],
            6: ["CatA", 5.0, 7.0, 9.0],
            7: ["Total", 5.0, 7.0, 9.0],
        },
    })
    e2e_cases = [
        (
            "shape_none",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_sn", "c1", "parks", "How many parks are in North?", "", ("SRC_P",)),
            {
                "parts": [{
                    "op": "COUNT", "measure": "parks", "entity": "park",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "count", "decimals": None,
            },
            None,
            "SELECT COUNT(*) AS n FROM parks WHERE district = 'North'",
            "There are 2 parks in North.",
        ),
        (
            "table_unverified",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_tu", "c1", "parks", "How many parks are in North?", "", ("SRC_P",)),
            {
                "parts": [{
                    "op": "COUNT", "measure": "parks", "entity": "park",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "count", "decimals": None,
            },
            _shape((_table_facts(table="parks", unique_key_cols=("park_id",), verified=False),)),
            "SELECT COUNT(*) AS n FROM parks WHERE district = 'North'",
            "There are 2 parks in North.",
        ),
        (
            "grain_unique_keys_unverified",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_gu", "c1", "parks", "How many parks are in North?", "", ("SRC_P",)),
            {
                "parts": [{
                    "op": "COUNT", "measure": "parks", "entity": "park",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "count", "decimals": None,
            },
            _shape((_table_facts(table="parks", unique_key_cols=("park_id",), unique_keys_verified=False),)),
            "SELECT COUNT(*) AS n FROM parks WHERE district = 'North'",
            "There are 2 parks in North.",
        ),
        (
            "m2o_unverified",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_m2o", "c1", "parks", "How many distinct orders are in North?", "", ("SRC_P",)),
            {
                "parts": [{
                    "op": "COUNT", "measure": "distinct orders", "entity": "order_id",
                    "filters": [{"column": "district", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "count", "decimals": None,
            },
            _shape((_table_facts(
                table="parks",
                unique_key_cols=("park_id",),
                many_to_one_keys=(SimpleNamespace(column="order_id", distinct_count=1, verified=False),),
            ),)),
            "SELECT COUNT(DISTINCT order_id) AS n FROM parks WHERE district = 'North'",
            "There is 1 distinct order in North.",
        ),
        (
            "blocks_unverified",
            [("parks.xlsx", wb_blk, "SRC_B")],
            Question("q_blk", "c1", "parks", "What is the sum of 2024 in North?", "", ("SRC_B",)),
            {
                "parts": [{
                    "op": "SUM", "measure": "c_2024", "entity": "row_label",
                    "filters": [{"column": "_block", "value": "North", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "decimal", "decimals": 0,
            },
            _shape((_table_facts(table="parks", block_values=("North", "South"), blocks_verified=False),)),
            "SELECT SUM(c_2024) AS n FROM parks WHERE _block = 'North' AND row_label != 'Total'",
            "The sum in North is 10.",
        ),
        (
            "wide_years_unverified",
            [("parks.xlsx", wb_blk, "SRC_B")],
            Question("q_wy", "c1", "parks", "How did CatA in North change from 2019 to 2024?", "", ("SRC_B",)),
            {
                "parts": [{
                    "op": "CHANGE", "measure": "CatA", "entity": "row_label", "old": "2019", "new": "2024",
                    "filters": [
                        {"column": "_block", "value": "North", "polarity": "include", "comparator": "="},
                        {"column": "row_label", "value": "CatA", "polarity": "include", "comparator": "="},
                    ],
                    "depends_on": [],
                }],
                "answer_type": "decimal", "decimals": 0,
            },
            _shape((_table_facts(
                table="parks", block_values=("North", "South"),
                wide_year_groups=(("c", "2019", "2024", ""),), wide_years_verified=False,
            ),)),
            "SELECT c_2024 - c_2019 AS d FROM parks WHERE _block = 'North' AND row_label = 'CatA'",
            "CatA in North changed by 10.",
        ),
        (
            "date_format_unverified",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_df", "c1", "parks", "How many parks opened in March 2024?", "", ("SRC_P",)),
            {
                "parts": [{
                    "op": "COUNT", "measure": "parks", "entity": "park",
                    "filters": [{
                        "column": "opened_date",
                        "period": {"start": "2024-03-01", "end": "2024-03-31"},
                        "polarity": "include",
                        "comparator": "between",
                    }],
                    "depends_on": [],
                }],
                "answer_type": "count", "decimals": None,
            },
            _shape((_table_facts(
                table="parks", unique_key_cols=("park_id",),
                date_formats=(
                    {"column": "opened_date", "sql_type": "TEXT", "pattern": "ISO_DATE", "verified": False},
                ),
            ),)),
            "SELECT COUNT(*) AS n FROM parks WHERE opened_date BETWEEN '2024-03-01' AND '2024-03-31'",
            "2 parks opened in March 2024.",
        ),
        (
            "null_markers_unverified",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_nm", "c1", "parks", "What is the sum of area_m2?", "", ("SRC_P",)),
            {
                "parts": [{"op": "SUM", "measure": "area_m2", "entity": "park", "filters": [], "depends_on": []}],
                "answer_type": "decimal", "decimals": 0,
            },
            _shape((_table_facts(
                table="parks", unique_key_cols=("park_id",),
                null_markers=({
                    "column": "area_m2", "sql_type": "REAL", "markers": ["-999"],
                    "documented_in_source": True, "verified": False,
                },),
            ),)),
            "SELECT SUM(area_m2) AS s FROM parks",
            "The sum of area_m2 is 30000.",
        ),
        (
            "total_row_unverified",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_tr", "c1", "parks", "What is the sum of area_m2?", "", ("SRC_P",)),
            {
                "parts": [{"op": "SUM", "measure": "area_m2", "entity": "park", "filters": [], "depends_on": []}],
                "answer_type": "decimal", "decimals": 0,
            },
            _shape((_table_facts(
                table="parks", unique_key_cols=("park_id",),
                total_rows=(
                    SimpleNamespace(
                        column="district", values=("Total",), group_by="", verified_sum=True, verified=False,
                    ),
                ),
            ),)),
            "SELECT SUM(area_m2) AS s FROM parks",
            "The sum of area_m2 is 30000.",
        ),
        (
            "total_col_unverified",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_tc", "c1", "parks", "What share is part_m2 of tot_m2 for P1?", "", ("SRC_P",)),
            {
                "parts": [{
                    "op": "SHARE", "measure": "part_m2", "entity": "park",
                    "filters": [{"column": "park_id", "value": "P1", "polarity": "include", "comparator": "="}],
                    "depends_on": [],
                }],
                "answer_type": "percentage", "decimals": 0,
            },
            _shape((_table_facts(
                table="parks", unique_key_cols=("park_id",),
                total_columns=(
                    SimpleNamespace(column="tot_m2", components=("part_m2",), verified_sum=True, verified=False),
                ),
            ),)),
            "SELECT part_m2 * 100.0 / tot_m2 AS sh FROM parks WHERE park_id = 'P1'",
            "part_m2 is 40% of tot_m2 for P1.",
        ),
        (
            "unit_fact_unverified",
            [("parks.csv", csv_parks, "SRC_P")],
            Question("q_uf", "c1", "parks", "What is the sum of area_m2 in hectares?", "", ("SRC_P",)),
            {
                "parts": [{
                    "op": "SUM", "measure": "area_m2 in hectares", "entity": "park", "filters": [], "depends_on": [],
                }],
                "answer_type": "decimal", "decimals": 0,
            },
            _shape((_table_facts(
                table="parks", unique_key_cols=("park_id",),
                units=({"column": "area_m2", "unit": "m2", "scale": "", "row_unit_map": {}, "verified": False},),
            ),)),
            "SELECT SUM(area_m2) / 10000.0 AS ha FROM parks",
            "The sum is 3 hectares.",
        ),
    ]

    gtfs_unv_zip = _det_d4_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\n",
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,ST1,1\nT2,09:00:00,09:00:00,ST1,1\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,0,0,20261201,20261231\n"
        ),
        "calendar_dates.txt": b"service_id,date,exception_type\nS1,20261225,2\n",
    })
    u_gtfs_cnt = {
        "parts": [{
            "op": "COUNT",
            "measure": "scheduled trips",
            "entity": "trip",
            "filters": [
                {"column": "line", "value": "13A", "polarity": "include", "comparator": "="},
                {
                    "column": "date",
                    "period": {"start": "2026-12-08", "end": "2026-12-08"},
                    "polarity": "include",
                    "comparator": "=",
                },
            ],
            "depends_on": [],
        }],
        "answer_type": "count",
        "decimals": None,
    }
    gtfs_fallback_sql = (
        "SELECT COUNT(*) AS n FROM trips AS t JOIN routes AS r ON t.route_id = r.route_id "
        "WHERE r.route_short_name = '13A' AND t.service_id IN ("
        "SELECT service_id FROM gtfs_active_services WHERE iso_date = '2026-12-08')"
    )
    csv_dmy_parks = b"park_id,opened_date,area_m2\nP1,13/2/2008,10000.0\nP2,20/2/2008,20000.0\n"
    u_dmy_cnt = {
        "parts": [{
            "op": "COUNT",
            "measure": "parks",
            "entity": "park",
            "filters": [{"column": "opened_date", "value": "2008-02-13", "polarity": "include", "comparator": "="}],
            "depends_on": [],
        }],
        "answer_type": "count",
        "decimals": None,
    }
    e2e_cases.extend([
        (
            "gtfs_unverified",
            [("transit.zip", gtfs_unv_zip, "SRC_GTFS")],
            Question("q_gu_f", "c1", "transit", "How many trips run on 13A on 2026-12-08?", "", ("SRC_GTFS",)),
            u_gtfs_cnt,
            _shape(
                tables=(
                    _table_facts(table="trips", unique_key_cols=("trip_id",)),
                    _table_facts(table="routes", unique_key_cols=("route_id",)),
                    _table_facts(table="calendar", unique_key_cols=("service_id",)),
                    _table_facts(table="calendar_dates", unique_key_cols=("service_id", "date")),
                ),
                gtfs=(SimpleNamespace(
                    verified=False, calendar_table="calendar", calendar_dates_table="calendar_dates",
                    range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=1,
                    active_services_view="gtfs_active_services", active_services_date_col="iso_date",
                    trips_view="gtfs_trips", trips_has_route_short_name=True, direction_values=("0", "1"),
                ),),
            ),
            gtfs_fallback_sql,
            "2 scheduled trips run on 13A on 2026-12-08.",
        ),
        (
            "gtfs_trips_grain_unverified",
            [("transit.zip", gtfs_unv_zip, "SRC_GTFS")],
            Question("q_gt_g", "c1", "transit", "How many trips run on 13A on 2026-12-08?", "", ("SRC_GTFS",)),
            u_gtfs_cnt,
            _shape(
                tables=(
                    _table_facts(table="trips", unique_key_cols=("trip_id",), unique_keys_verified=False),
                    _table_facts(table="routes", unique_key_cols=("route_id",)),
                    _table_facts(table="calendar", unique_key_cols=("service_id",)),
                    _table_facts(table="calendar_dates", unique_key_cols=("service_id", "date")),
                ),
                gtfs=(SimpleNamespace(
                    verified=True, calendar_table="calendar", calendar_dates_table="calendar_dates",
                    range_service_rows=1, single_day_service_rows=0, added_exception_rows=0, removed_exception_rows=1,
                    active_services_view="gtfs_active_services", active_services_date_col="iso_date",
                    trips_view="gtfs_trips", trips_has_route_short_name=True, direction_values=("0", "1"),
                ),),
            ),
            gtfs_fallback_sql,
            "2 scheduled trips run on 13A on 2026-12-08.",
        ),
        (
            "date_iso_companion_unverified",
            [("parks_dmy.csv", csv_dmy_parks, "SRC_DMY")],
            Question("q_dmy_u", "c1", "parks", "How many parks opened on 13 February 2008?", "", ("SRC_DMY",)),
            u_dmy_cnt,
            _shape((_table_facts(
                table="parks_dmy",
                unique_key_cols=("park_id",),
                date_formats=({
                    "column": "opened_date",
                    "sql_type": "TEXT",
                    "pattern": "DMY_SLASH_NO_PAD",
                    "iso_column": "opened_date_iso",
                    "verified": False,
                    "all_match": True,
                },),
            ),)),
            "SELECT COUNT(*) AS n FROM parks_dmy WHERE opened_date_iso = '2008-02-13'",
            "1 park opened on 13 February 2008.",
        ),
        (
            "date_iso_companion_missing",
            [("parks_dmy.csv", csv_dmy_parks, "SRC_DMY")],
            Question("q_dmy_m", "c1", "parks", "How many parks opened on 13 February 2008?", "", ("SRC_DMY",)),
            u_dmy_cnt,
            _shape((_table_facts(table="parks_dmy", unique_key_cols=("park_id",), date_formats=()),)),
            "SELECT COUNT(*) AS n FROM parks_dmy WHERE opened_date_iso = '2008-02-13'",
            "1 park opened on 13 February 2008.",
        ),
    ])

    for tag, files, q_item, u_json, fake_shape, fallback_sql, ans_txt in e2e_cases:
        monkeypatch.setattr(sql_agent_mod, "build_shape_notes", lambda *_a, _fs=fake_shape, **_kw: _fs)
        code, preds, logs, bodies = _run_d4_e2e(
            tmp_path, f"unv_{tag}",
            files,
            q_item,
            [
                u_json,
                {"action": "sql", "query": fallback_sql},
                {"action": "answer", "text": ans_txt},
            ],
            sql_understand=True,
            sql_shape_notes=False,
            sql_plan_execute=True,
        )
        assert code == 0, f"{tag} failed with code={code}"
        assert preds[q_item.id]["answer"] == ans_txt
        cnt = [e for e in logs if e.get("type") == "answer"][0]["counters"]
        assert cnt["d4_evaluated"] == 1 and cnt["d4_executed"] == 0 and cnt["d4_fallback"] == 1, tag
        for body in bodies:
            assert "Verified plan facts" not in json.dumps(body, ensure_ascii=False), tag


# ---------------------------------------------------------------------------
# Package D4-2 R2 Adversarial Counterexamples (Findings 1 through 5)
# ---------------------------------------------------------------------------


def test_d42_r2_finding1_clean_measure_and_unit_strict_no_guessing(tmp_path) -> None:
    import json
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.plan_sql import _clean_measure_and_unit
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 1a. Explicit trailing "in <unit>" / "(<unit>)" MUST win over earlier column-name / rate units:
    assert _clean_measure_and_unit("total geom_area m2 in hectares", LEXICON) == ("geom_area m2", "ha", True, False)
    assert _clean_measure_and_unit("geom_area m2 (hectares)", LEXICON) == ("geom_area m2", "ha", False, False)
    assert _clean_measure_and_unit("geom_area m2 (ha)", LEXICON) == ("geom_area m2", "ha", False, False)
    assert _clean_measure_and_unit("density per km2 in m2", LEXICON) == ("density per km2 in m2", "", False, False)

    # 1b. Never treat "for"/"during", single-letter prose tokens, bare trailing tokens, or all-caps SI codes as units:
    for non_unit_meas in (
        "value for T",
        "budget for W",
        "trips during May",
        "population in M",
        "population (M)",
        "area in L",
        "value in T",
        "power in W",
        "mass in g",
        "population MT",
        "district HA",
        "station KW",
        "route KT",
        "district in HA",
        "population in MT",
        "station (KW)",
        "route (KT)",
        "trips on M2",
    ):
        cleaned_m, req_u, _, _ = _clean_measure_and_unit(non_unit_meas, LEXICON)
        assert req_u == "", f"Unexpected unit {req_u!r} for {non_unit_meas!r}"
        assert cleaned_m == non_unit_meas, f"Unexpected stripping {cleaned_m!r} for {non_unit_meas!r}"

    # Spelled-out single-letter units and explicit `part_unit` ARE accepted:
    for spelled_m, exp_clean, exp_u in (
        ("length in metres", "length", "m"),
        ("length in meters", "length", "m"),
        ("mass in grams", "mass", "g"),
        ("mass in tonnes", "mass", "t"),
        ("power in watts", "power", "W"),
        ("energy in joules", "energy", "J"),
        ("volume in litres", "volume", "L"),
        ("energy in GWh", "energy", "GWh"),
        ("energy in gwh", "energy", "GWh"),
        ("energy (MWh)", "energy", "MWh"),
        ("power in kW", "power", "kW"),
        ("mass in Mt", "mass", "Mt"),
        ("mass in mt", "mass", "Mt"),
        ("heat in MJ", "heat", "MJ"),
        ("area in ha", "area", "ha"),
        ("share in %", "share", "%"),
        ("cost in EUR", "cost", "EUR"),
    ):
        assert _clean_measure_and_unit(spelled_m, LEXICON)[:2] == (exp_clean, exp_u)
    assert _clean_measure_and_unit("mass in LB", LEXICON)[:2] == ("mass in LB", "")
    assert _clean_measure_and_unit("length", LEXICON, part_unit="m")[:2] == ("length", "m")
    assert _clean_measure_and_unit("power", LEXICON, part_unit="W")[:2] == ("power", "W")
    assert _clean_measure_and_unit("area (ha)", LEXICON, part_unit="m2")[:2] == ("area", "m²")
    assert _clean_measure_and_unit("area in ha", LEXICON, part_unit="m2")[:2] == ("area", "m²")
    assert _clean_measure_and_unit("hectares", LEXICON, part_unit="m2")[:2] == ("hectares", "m²")
    assert _clean_measure_and_unit("area in hectares combined", LEXICON)[:2] == ("area", "ha")

    # 1c. Rate denominator "per <unit>" / "/ <unit>" is NEVER a scalar output unit:
    for rate_meas in ("trees per hectare", "benches per km2", "cost / m2", "trees per (hectare)"):
        c_rate, u_rate, _, _ = _clean_measure_and_unit(rate_meas, LEXICON)
        assert u_rate == "", f"Rate measure {rate_meas!r} extracted unit {u_rate!r}"
        assert "per" in c_rate or "/" in c_rate

    gj_zones = json.dumps({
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
    csv_rates = b"district,trees_per_ha\nCentar,42.5\nKarposh,37.5\n"
    with _make_session_db(tmp_path / "f1_e2e", {"zones.geojson": gj_zones, "rates.csv": csv_rates}) as sess:
        sn = build_shape_notes(sess, "area and trees per hectare", ("zones", "rates"))
        out_ha = run_plan_sql(
            Understanding((Part("SUM", "total geom_area m2 in hectares", "zone_id", table="zones"),), "decimal"),
            (), session=sess, shape=sn,
        )
        out_m2 = run_plan_sql(
            Understanding((Part("SUM", "geom_area_m2", "zone_id", table="zones"),), "decimal"),
            (), session=sess, shape=sn,
        )
        assert out_ha.used_d4 is True and out_ha.plan is not None and out_ha.execution is not None
        assert out_m2.used_d4 is True and out_m2.execution is not None
        assert out_ha.plan.unit == "ha"
        assert out_m2.execution.values["value"] == pytest.approx(out_ha.execution.values["value"] * 10000.0)

        out_rate = run_plan_sql(
            Understanding((Part("AVG", "trees per hectare", "district", table="rates"),), "decimal"),
            (), session=sess, shape=sn,
        )
        # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
        assert out_rate.used_d4 is False and out_rate.fallback_reason == "unverified_unit_fact"

    # 1c (second bullet): `raw_matched_exact` applied in `_compile_single_change` and `_compile_single_share`:
    db_ex = tmp_path / "f1_raw_exact.sqlite"
    with closing(sqlite3.connect(db_ex)) as conn, conn:
        conn.execute('CREATE TABLE "yr_area" ("_row" INTEGER, "sector" TEXT, "year" INTEGER, "area_m2" REAL)')
        conn.executemany(
            'INSERT INTO "yr_area" VALUES (?, ?, ?, ?)',
            [
                (1, "Parks", 2019, 100.0), (2, "Parks", 2021, 120.0), (3, "Parks", 2024, 150.0),
                (4, "Forests", 2019, 300.0), (5, "Forests", 2021, 320.0), (6, "Forests", 2024, 350.0),
                (7, "Total", 2019, 400.0), (8, "Total", 2021, 440.0), (9, "Total", 2024, 500.0),
            ],
        )
    m_ya = TableMeta(
        name="yr_area", original_name="yr_area.csv", row_count=9,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("sector", "TEXT", "Sector"),
            ColumnMeta("year", "INTEGER", "Year"),
            ColumnMeta("area_m2", "REAL", "Area m2"),
        ),
        locator_kind="row",
    )
    tf_ya = _table_facts(
        table="yr_area",
        row_count=9,
        unique_key_cols=("sector", "year"),
        layout="long_year_rows",
        total_rows=(SimpleNamespace(column="sector", values=("Total",), group_by="year", verified_sum=True),),
        units=({"column": "area_m2", "unit": "m²", "scale": "", "row_unit_map": {}, "verified": True},),
    )
    with SqlSession([("S1", SourceSql("SYA", "yr_area.csv", "csv", db_ex, (m_ya,)))]) as s_ya:
        r_chg_ex = Understanding(
            (Part("CHANGE", "Area m2", "sector", old="2019", new="2024", filters=(Filter("sector", "Parks"),)),),
            "decimal",
        )
        b_chg_ex = bind_understanding(r_chg_ex, s_ya, s_ya.tables, LEXICON)
        out_chg_ex = run_plan_sql(r_chg_ex, b_chg_ex, session=s_ya, shape=_shape((tf_ya,)))
        assert out_chg_ex.used_d4 is True and out_chg_ex.execution is not None
        assert out_chg_ex.execution.values["abs_diff"] == pytest.approx(50.0)

        r_sh_ex = Understanding(
            (
                Part(
                    "SHARE", "Area m2", "sector",
                    filters=(Filter("sector", "Parks"), Filter("year", "2024")),
                ),
            ),
            "percentage",
        )
        b_sh_ex = bind_understanding(r_sh_ex, s_ya, s_ya.tables, LEXICON)
        out_sh_ex = run_plan_sql(r_sh_ex, b_sh_ex, session=s_ya, shape=_shape((tf_ya,)))
        assert out_sh_ex.used_d4 is True and out_sh_ex.execution is not None
        assert out_sh_ex.execution.values["share_pct"] == pytest.approx(30.0)


def test_d42_r2_finding2_wide_year_group_strict_linking(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta
    from packing.packingfixtures import xlsx

    # 2a. Bare-year `g[0] == "c"` (`forestry_by_district.csv`): unrelated `"population"` MUST fail closed!
    csv_fbd = b"district,2019,2020,2024\nCentar,100,110,120\nKarposh,80,85,90\n"
    # 2b. `g[0] != "c"` (`forestry_stats.csv`): `"forestry rainfall"` MUST NOT match `population_*` via `tbl_stems`!
    csv_fs = b"district,population_2019,population_2020,population_2024\nCentar,1000,1050,1100\nKarposh,800,820,850\n"
    # 2c. Unit-only `eff_unit` (`land.xlsx` with `forest_2019..2024` [ha]): `"irrigated cropland in ha"` MUST fail!
    wb_land = xlsx({
        "land": {
            1: ["", "forest (ha)", "forest (ha)", "forest (ha)"],
            2: ["sector", "2019", "2020", "2024"],
            3: ["North", 50.0, 52.0, 55.0],
            4: ["South", 30.0, 31.0, 33.0],
        },
    })
    with _make_session_db(
        tmp_path / "f2_wide",
        {
            "forestry_by_district.csv": csv_fbd,
            "forestry_stats.csv": csv_fs,
            "land.xlsx": wb_land,
        },
    ) as sess:
        sn = build_shape_notes(
            sess, "forestry population forest 2019 2024", ("forestry_by_district", "forestry_stats", "land"),
        )

        # 2a: `"population"` on `forestry_by_district` (`2019..2024`) fails closed on both CHANGE and VALUE:
        r_fbd_bad = Understanding(
            (
                Part(
                    "CHANGE", "population", "district", table="forestry_by_district", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_fbd = bind_understanding(r_fbd_bad, sess, sess.tables, LEXICON)
        assert compile_plan(r_fbd_bad, b_fbd, session=sess, shape=sn) == (None, "ambiguous_wide_group")
        r_fbd_val_bad = Understanding(
            (
                Part(
                    "VALUE", "population", "district", table="forestry_by_district",
                    filters=(Filter("district", "Centar"), Filter("year", "2024")),
                ),
            ),
            "decimal",
        )
        assert compile_plan(r_fbd_val_bad, (*b_fbd, Binding(1, 2, ())), session=sess, shape=sn) == (
            None, "ambiguous_wide_group",
        )
        # Positive check on `forestry_by_district`: exact label stem-set match `"forestry by district"` succeeds:
        r_fbd_ok = Understanding(
            (
                Part(
                    "CHANGE", "forestry by district", "district", table="forestry_by_district", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        out_fbd_ok = run_plan_sql(r_fbd_ok, b_fbd, session=sess, shape=sn)
        assert out_fbd_ok.used_d4 is True and out_fbd_ok.execution is not None
        assert out_fbd_ok.execution.values["abs_diff"] == pytest.approx(20.0)

        # 2b: `"forestry rainfall"` on `forestry_stats` (`population_*`) fails closed:
        r_fs_bad = Understanding(
            (
                Part(
                    "CHANGE", "forestry rainfall", "district", table="forestry_stats", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_fs = bind_understanding(r_fs_bad, sess, sess.tables, LEXICON)
        assert compile_plan(r_fs_bad, b_fs, session=sess, shape=sn) == (None, "ambiguous_wide_group")

        # 2c: `"irrigated cropland in ha"` on `land.xlsx` (`forest_*` [ha]) fails closed:
        r_land_bad = Understanding(
            (
                Part(
                    "CHANGE", "irrigated cropland in ha", "sector", table="land", old="2019", new="2024",
                    filters=(Filter("sector", "North"),),
                ),
            ),
            "decimal",
        )
        b_land = bind_understanding(r_land_bad, sess, sess.tables, LEXICON)
        assert compile_plan(r_land_bad, b_land, session=sess, shape=sn) == (None, "ambiguous_wide_group")

        r_land_ok = Understanding(
            (
                Part(
                    "CHANGE", "forest in ha", "sector", table="land", old="2019", new="2024",
                    filters=(Filter("sector", "North"),),
                ),
            ),
            "decimal",
        )
        out_land_ok = run_plan_sql(r_land_ok, b_land, session=sess, shape=sn)
        assert out_land_ok.used_d4 is True and out_land_ok.execution is not None
        assert out_land_ok.execution.values["abs_diff"] == pytest.approx(5.0)

    # 2c + `_non_key_other_overlap` without hardcoded `_id`:
    # `"wind power in GWh"` on `Tulokset` fails closed, and non-key `project_id` blocks `"energy project in GWh"`:
    db_tul = tmp_path / "f2_tul.sqlite"
    with closing(sqlite3.connect(db_tul)) as conn, conn:
        conn.execute(
            'CREATE TABLE "tulokset" ("_row" INTEGER, "city" TEXT, "project_id" INTEGER, '
            '"energiankulutus_gwh_2019" REAL, "energiankulutus_gwh_2024" REAL)'
        )
        conn.execute("INSERT INTO \"tulokset\" VALUES (1, 'Vantaa', 99, 5.0, 6.0)")
    m_tul = TableMeta(
        name="tulokset", original_name="Tulokset", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("city", "TEXT", "city"),
            ColumnMeta("project_id", "INTEGER", "project_id"),
            ColumnMeta("energiankulutus_gwh_2019", "REAL", "2019"),
            ColumnMeta("energiankulutus_gwh_2024", "REAL", "2024"),
        ),
        locator_kind="sheet_row", sheet_name="Tulokset",
    )
    tf_tul_nokey = _table_facts(
        table="tulokset",
        row_count=1,
        unique_key_cols=("city",),
        many_to_one_keys=(),
        wide_year_groups=(("energiankulutus_gwh", "2019", "2024", "GWh"),),
    )
    tf_tul_m2o = _table_facts(
        table="tulokset",
        row_count=1,
        unique_key_cols=("city",),
        many_to_one_keys=(SimpleNamespace(column="project_id", distinct_count=1, verified=True),),
        wide_year_groups=(("energiankulutus_gwh", "2019", "2024", "GWh"),),
    )
    with SqlSession([("S1", SourceSql("STUL", "energy.xlsx", "xlsx", db_tul, (m_tul,)))]) as s_tul:
        b_van = (Binding(1, 1, (Reading("tulokset", "city"),), (Candidate("tulokset", "city", "Vantaa"),), BOUND),)
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "wind power in GWh", "city", table="tulokset", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_van, session=s_tul, shape=_shape((tf_tul_nokey,)),
        ) == (None, "ambiguous_wide_group")

        # Unlinked `"energy project in GWh"` fails closed; `"energiankulutus in GWh"` links cleanly:
        r_ep = Understanding(
            (
                Part(
                    "CHANGE", "energy project in GWh", "city", table="tulokset", old="2019", new="2024",
                    filters=(Filter("city", "Vantaa"),),
                ),
            ),
            "decimal",
        )
        assert compile_plan(r_ep, b_van, session=s_tul, shape=_shape((tf_tul_nokey,))) == (
            None, "ambiguous_wide_group",
        )
        assert compile_plan(r_ep, b_van, session=s_tul, shape=_shape((tf_tul_m2o,))) == (
            None, "ambiguous_wide_group",
        )
        r_ek_ok = Understanding(
            (
                Part(
                    "CHANGE", "energiankulutus in GWh", "city", table="tulokset", old="2019", new="2024",
                    filters=(Filter("city", "Vantaa"),),
                ),
            ),
            "decimal",
        )
        assert run_plan_sql(r_ek_ok, b_van, session=s_tul, shape=_shape((tf_tul_m2o,))).used_d4 is True

        from genai_skopje.sql.plan_sql import _Relation, _select_wide_year_group

        rel_two = _Relation(sql_name="e2", columns=m_tul.columns, has_row=True, facts=tf_tul_nokey)
        two_grps = (("energy_gwh", "2019", "2024", "GWh"), ("energy_tj", "2019", "2024", "TJ"))
        assert _select_wide_year_group(rel_two, two_grps, "total", "", is_pure_sum=True, lexicon=LEXICON) == (
            None, "ambiguous_wide_group",
        )
        assert _select_wide_year_group(rel_two, two_grps, "energy", "", lexicon=LEXICON) == (
            None, "ambiguous_wide_group",
        )
        assert _select_wide_year_group(rel_two, two_grps, "energy", "GWh", lexicon=LEXICON) == (two_grps[0], "")
        assert _select_wide_year_group(rel_two, two_grps, "energy", "ha", lexicon=LEXICON) == (
            None, "ambiguous_wide_group",
        )


def test_d42_r2_finding3_gtfs_count_verified_grain_entity_and_null_markers(tmp_path) -> None:
    from types import SimpleNamespace
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    # 3a. `Part("COUNT", "scheduled trips", "route", ...)` MUST NOT count `trips` rows as routes!
    gtfs_valid = _det_d4_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\nR2,49,0\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\nR2,S1,T3,0\n",
        "stop_times.txt": (
            b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            b"T1,08:00:00,08:00:00,ST1,1\nT2,09:00:00,09:00:00,ST1,1\nT3,10:00:00,10:00:00,ST1,1\n"
        ),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,1,1,20261201,20261231\n"
        ),
    })
    with _make_session_db(tmp_path / "f3_ent", {"feed.zip": gtfs_valid}) as s_ent:
        sn_ent = build_shape_notes(s_ent, "routes on 13A on 2026-12-08", ("trips", "routes", "calendar"))
        r_route_ent = Understanding(
            (
                Part(
                    "COUNT", "scheduled trips", "route",
                    filters=(
                        Filter("line", "13A"),
                        Filter("date", period=Period("2026-12-08", "2026-12-08")),
                    ),
                ),
            ),
            "count",
        )
        b_route_ent = bind_understanding(r_route_ent, s_ent, s_ent.tables, LEXICON)
        assert compile_plan(r_route_ent, b_route_ent, session=s_ent, shape=sn_ent)[0] is None

    # 3b. Duplicate `trip_id` in `trips.txt` (`unique_keys_verified=False` in D3) -> `"unverified_grain"`:
    gtfs_dup_trip = _det_d4_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T1,0\nR1,S1,T2,1\n",
        "stop_times.txt": b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,08:00:00,08:00:00,ST1,1\n",
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,1,1,20261201,20261231\n"
        ),
    })
    with _make_session_db(tmp_path / "f3_dupt", {"feed.zip": gtfs_dup_trip}) as s_dt:
        sn_dt = build_shape_notes(s_dt, "scheduled trips on 2026-12-08", ("trips", "routes", "calendar"))
        r_tr = Understanding(
            (
                Part(
                    "COUNT", "scheduled trips", "trip",
                    filters=(Filter("date", period=Period("2026-12-08", "2026-12-08")),),
                ),
            ),
            "count",
        )
        b_tr = bind_understanding(r_tr, s_dt, s_dt.tables, LEXICON)
        assert compile_plan(r_tr, b_tr, session=s_dt, shape=sn_dt) == (None, "unverified_grain")

    # 3c. Duplicate `route_id` in `routes.txt` when joining `routes` -> `"unverified_grain"`:
    gtfs_dup_rt = _det_d4_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\nR1,13A,3\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\nR1,S1,T3,0\n",
        "stop_times.txt": b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,08:00:00,08:00:00,ST1,1\n",
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,1,1,20261201,20261231\n"
        ),
    })
    with _make_session_db(tmp_path / "f3_dupr", {"feed.zip": gtfs_dup_rt}) as s_dr:
        sn_dr = build_shape_notes(s_dr, "scheduled trips on 13A", ("trips", "routes", "calendar"))
        r_ln = Understanding(
            (Part("COUNT", "scheduled trips", "trip", filters=(Filter("line", "13A"),)),),
            "count",
        )
        b_ln = bind_understanding(r_ln, s_dr, s_dr.tables, LEXICON)
        assert compile_plan(r_ln, b_ln, session=s_dr, shape=sn_dr) == (None, "unverified_grain")

    # 3d. Null-marker & `-1` sentinel guards on GTFS filter columns (`trips` & `routes`):
    gtfs_sent = _det_d4_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\nR2,?,3\nR3,49,0\n",
        "trips.txt": (
            b"route_id,service_id,trip_id,direction_id,bikes_allowed\n"
            b"R1,S1,T1,0,-1\nR1,S1,T2,1,2\nR2,S1,T3,0,3\nR3,S1,T4,0,4\n"
        ),
        "stop_times.txt": b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,08:00:00,08:00:00,ST1,1\n",
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            b"S1,1,1,1,1,1,1,1,20261201,20261231\n"
        ),
    })
    with _make_session_db(tmp_path / "f3_sent", {"feed.zip": gtfs_sent}) as s_sn:
        sn_sent = build_shape_notes(s_sn, "trips bikes_allowed", ("trips", "routes", "calendar"))
        r_bikes = Understanding(
            (Part("COUNT", "scheduled trips", "trip", filters=(Filter("bikes_allowed", "2", polarity=EXCLUDE),)),),
            "count",
        )
        b_bikes = (Binding(1, 1, (Reading("trips", "bikes_allowed"),)),)
        assert compile_plan(r_bikes, b_bikes, session=s_sn, shape=sn_sent) == (None, "undocumented_numeric_sentinel")

        # Documented `-1` sentinel on `bikes_allowed` + TEXT `'?'` marker on `route_short_name` with EXCLUDE:
        gf_ok = sn_sent.gtfs[0]
        tf_tr_doc = _table_facts(
            table="trips",
            unique_key_cols=("trip_id",),
            null_markers=({
                "column": "bikes_allowed", "sql_type": "INTEGER", "markers": ["-1"],
                "documented_in_source": True, "verified": True,
            },),
        )
        tf_rt_q = _table_facts(
            table="routes",
            unique_key_cols=("route_id",),
            null_markers=({
                "column": "route_short_name", "sql_type": "TEXT", "markers": ["?"],
                "numeric_castable": False, "documented_in_source": True, "verified": True,
            },),
        )
        tf_cal = _table_facts(table="calendar", unique_key_cols=("service_id",))
        out_b_doc = run_plan_sql(
            r_bikes, b_bikes, session=s_sn, shape=_shape(tables=(tf_tr_doc, tf_rt_q, tf_cal), gtfs=(gf_ok,)),
        )
        assert out_b_doc.used_d4 is True and out_b_doc.execution is not None
        assert out_b_doc.execution.values["count"] == 2  # T3 (3) and T4 (4), excluding T1 (-1) and T2 (2)

        r_ex_rt = Understanding(
            (Part("COUNT", "scheduled trips", "trip", filters=(Filter("route_short_name", "13A", polarity=EXCLUDE),)),),
            "count",
        )
        b_ex_rt = (
            Binding(
                1, 1,
                (Reading("routes", "route_short_name"),),
                (Candidate("routes", "route_short_name", "13A"),),
                BOUND,
            ),
        )
        out_rt_q = run_plan_sql(
            r_ex_rt, b_ex_rt, session=s_sn, shape=_shape(tables=(tf_tr_doc, tf_rt_q, tf_cal), gtfs=(gf_ok,)),
        )
        assert out_rt_q.used_d4 is True and out_rt_q.execution is not None
        assert out_rt_q.execution.values["count"] == 1  # Only T4 ('49'), excluding T1/T2 ('13A') and T3 ('?')

        # Unverified null_markers, suppressed markers, unverified blocks, and unverified total_rows on GTFS fail closed:
        tf_tr_unv_nm = _table_facts(
            table="trips", unique_key_cols=("trip_id",),
            null_markers=({"column": "bikes_allowed", "sql_type": "INTEGER", "markers": ["-1"], "verified": False},),
        )
        assert compile_plan(
            r_bikes, b_bikes, session=s_sn, shape=_shape(tables=(tf_tr_unv_nm, tf_rt_q), gtfs=(gf_ok,)),
        ) == (None, "unverified_null_markers")
        tf_tr_supp = _table_facts(
            table="trips", unique_key_cols=("trip_id",),
            null_markers=({
                "column": "bikes_allowed", "sql_type": "INTEGER", "markers": ["[c]"],
                "from_markers_table": True, "verified": True,
            },),
        )
        assert compile_plan(
            r_bikes, b_bikes, session=s_sn, shape=_shape(tables=(tf_tr_supp, tf_rt_q), gtfs=(gf_ok,)),
        ) == (None, "suppressed_markers")
        tf_tr_blk = _table_facts(
            table="trips", unique_key_cols=("trip_id",), block_values=("B1", "B2"), blocks_verified=False,
        )
        assert compile_plan(
            Understanding((Part("COUNT", "scheduled trips", "trip"),), "count"),
            (), session=s_sn, shape=_shape(tables=(tf_tr_blk,), gtfs=(gf_ok,)),
        ) == (None, "unverified_blocks")
        tf_tr_blk_amb = _table_facts(
            table="trips", unique_key_cols=("trip_id",), block_values=("B1", "B2"), blocks_verified=True,
        )
        assert compile_plan(
            Understanding((Part("COUNT", "scheduled trips", "trip"),), "count"),
            (), session=s_sn, shape=_shape(tables=(tf_tr_blk_amb,), gtfs=(gf_ok,)),
        ) == (None, "ambiguous_block")
        tf_tr_blk_one = _table_facts(
            table="trips", unique_key_cols=("trip_id",), block_values=("B1",), blocks_verified=True,
        )
        assert compile_plan(
            Understanding((Part("COUNT", "scheduled trips", "trip"),), "count"),
            (), session=s_sn, shape=_shape(tables=(tf_tr_blk_one,), gtfs=(gf_ok,)),
        )[0] is not None
        assert compile_plan(
            Understanding(
                (Part("COUNT", "scheduled trips", "trip", filters=(Filter("date", "2026-12-08"),)),), "count",
            ),
            (Binding(1, 1, ()),), session=s_sn, shape=_shape(tables=(tf_tr_doc,), gtfs=(gf_ok,)),
        ) == (None, "missing_table_shape_facts")
        tf_tr_tr = _table_facts(
            table="trips", unique_key_cols=("trip_id",),
            total_rows=(SimpleNamespace(column="service_id", values=("Tot",), group_by="", verified_sum=False),),
        )
        assert compile_plan(
            Understanding((Part("COUNT", "scheduled trips", "trip"),), "count"),
            (), session=s_sn, shape=_shape(tables=(tf_tr_tr,), gtfs=(gf_ok,)),
        ) == (None, "unverified_total_row")


def test_d42_r2_finding4_date_verified_lexical_safe_zero_private_sql_and_change_period(tmp_path) -> None:
    import ast
    from contextlib import closing
    from pathlib import Path
    import sqlite3
    import genai_skopje.sql.plan_sql as plan_sql_mod
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 4c. Zero private `._conn.execute` SQL queries and zero deleted probe helpers in `plan_sql.py`:
    plan_src = Path(plan_sql_mod.__file__).read_text(encoding="utf-8")
    plan_tree = ast.parse(plan_src)
    fn_names = {n.name for n in ast.walk(plan_tree) if isinstance(n, ast.FunctionDef)}
    for deleted_fn in ("_verify_text_date_cells", "_probe_suffix_unit_col", "_infer_unique_block"):
        assert deleted_fn not in fn_names, f"{deleted_fn} must be deleted from plan_sql.py"
    assert "_conn" not in plan_src, "plan_sql.py must NEVER touch private session._conn"

    # 4a. Never bypass D3 `date_formats` verification via `<col>_iso` or `ISO_DATE_UNITS`:
    csv_dmy = b"park_id,opened_date\nP1,13/2/2008\nP2,20/2/2008\n"
    csv_amb = b"park_id,opened_date\nP1,04/05/2008\nP2,06/07/2008\n"
    with _make_session_db(tmp_path / "f4_iso", {"parks_dmy.csv": csv_dmy, "parks_amb.csv": csv_amb}) as sess:
        r_dmy = Understanding(
            (Part("COUNT", "parks", "park", table="parks_dmy", filters=(Filter("opened_date", "2008-02-13"),)),),
            "count",
        )
        b_dmy = bind_understanding(r_dmy, sess, [sess.tables[0]], LEXICON)
        for unv_df in (
            ({"column": "opened_date", "pattern": "DMY_SLASH_NO_PAD", "iso_column": "opened_date_iso",
              "verified": False, "all_match": True},),
            (),
        ):
            tf_unv = _table_facts(table="parks_dmy", unique_key_cols=("park_id",), date_formats=unv_df)
            assert compile_plan(r_dmy, b_dmy, session=sess, shape=_shape((tf_unv,))) == (None, "unverified_date_format")

        sn_real = build_shape_notes(sess, "opened_date 2008", ("parks_dmy", "parks_amb"))
        out_dmy_ok = run_plan_sql(r_dmy, b_dmy, session=sess, shape=sn_real)
        assert out_dmy_ok.used_d4 is True and out_dmy_ok.execution is not None
        assert out_dmy_ok.execution.values["count"] == 1

        # Ambiguous slash dates ('04/05/2008') MUST fail closed even if an `_iso` companion column exists!
        r_amb = Understanding(
            (Part("COUNT", "parks", "park", table="parks_amb", filters=(Filter("opened_date", "2008-05-04"),)),),
            "count",
        )
        b_amb = bind_understanding(r_amb, sess, [sess.tables[1]], LEXICON)
        assert compile_plan(r_amb, b_amb, session=sess, shape=sn_real) == (None, "ambiguous_date_order")

    # 4b. `lexical_order_safe=False` on `TEXT` `INT_YYYYMMDD` (`' 20261208'`), `ISO_DATE`, `ISO_TIMESTAMP` fails closed:
    db_ws = tmp_path / "f4_ws.sqlite"
    with closing(sqlite3.connect(db_ws)) as conn, conn:
        conn.execute('CREATE TABLE "ev_ws" ("_row" INTEGER, "id" TEXT, "event_dt" TEXT, "iso_ws" TEXT, "ts_ws" TEXT)')
        conn.executemany(
            'INSERT INTO "ev_ws" VALUES (?, ?, ?, ?, ?)',
            [
                (1, "E1", " 20261208", " 2026-12-08", " 2026-12-08T08:00:00Z"),
                (2, "E2", "20261209", "2026-12-09", "2026-12-09T09:00:00Z"),
            ],
        )
    m_ws = TableMeta(
        name="ev_ws", original_name="ev_ws.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "id"),
            ColumnMeta("event_dt", "TEXT", "event_dt"),
            ColumnMeta("iso_ws", "TEXT", "iso_ws"),
            ColumnMeta("ts_ws", "TEXT", "ts_ws"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SWS", "ev_ws.csv", "csv", db_ws, (m_ws,)))]) as s_ws:
        sn_ws = build_shape_notes(s_ws, "event_dt iso_ws ts_ws 2026", ("ev_ws",))
        for col_n in ("event_dt", "iso_ws", "ts_ws"):
            r_c = Understanding(
                (Part("COUNT", "events", "id", filters=(Filter(col_n, "2026-12-08"),)),), "count",
            )
            b_c = (Binding(1, 1, (Reading("ev_ws", col_n),)),)
            assert compile_plan(r_c, b_c, session=s_ws, shape=sn_ws) == (None, "unverified_date_format")

    # 4d. Integer PK `district_id` (`2019` vs `2024`) and `construction_year` without `long_tables` fail closed:
    db_pk = tmp_path / "f4_pk.sqlite"
    with closing(sqlite3.connect(db_pk)) as conn, conn:
        conn.execute('CREATE TABLE "districts" ("_row" INTEGER, "district_id" INTEGER, "val" REAL)')
        conn.executemany('INSERT INTO "districts" VALUES (?, ?, ?)', [(1, 2019, 100.0), (2, 2024, 150.0)])
        conn.execute(
            'CREATE TABLE "buildings" ("_row" INTEGER, "bldg_id" TEXT, "construction_year" INTEGER, "val" REAL)'
        )
        conn.executemany(
            'INSERT INTO "buildings" VALUES (?, ?, ?, ?)',
            [(1, "B1", 2019, 100.0), (2, "B2", 2024, 150.0)],
        )
    m_dist = TableMeta(
        name="districts", original_name="districts.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("district_id", "INTEGER", "district_id"),
            ColumnMeta("val", "REAL", "val"),
        ),
        locator_kind="row",
    )
    m_bldg = TableMeta(
        name="buildings", original_name="buildings.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("bldg_id", "TEXT", "bldg_id"),
            ColumnMeta("construction_year", "INTEGER", "construction_year"),
            ColumnMeta("val", "REAL", "val"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SPK", "pk.sqlite", "sqlite", db_pk, (m_dist, m_bldg)))]) as s_pk:
        sn_pk = build_shape_notes(s_pk, "val 2019 2024", ("districts", "buildings"))
        assert "districts" not in s_pk.long_tables and "buildings" not in s_pk.long_tables
        assert compile_plan(
            Understanding((Part("CHANGE", "val", "district", table="districts", old="2019", new="2024"),), "decimal"),
            (), session=s_pk, shape=sn_pk,
        ) == (None, "ambiguous_change_period_column")
        assert compile_plan(
            Understanding((Part("CHANGE", "val", "building", table="buildings", old="2019", new="2024"),), "decimal"),
            (), session=s_pk, shape=sn_pk,
        ) == (None, "ambiguous_change_period_column")
        tf_pin_dt = _table_facts(
            table="districts",
            unique_key_cols=("district_id",),
            date_formats=({"column": "district_id", "sql_type": "INTEGER", "pattern": "INT_YYYYMMDD"},),
        )
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "val", "district", table="districts", old="2019", new="2024",
                        filters=(Filter("district_id", "2019-01-01"),),
                    ),
                ),
                "decimal",
            ),
            (Binding(1, 1, (Reading("districts", "district_id"),)),),
            session=s_pk, shape=_shape((tf_pin_dt,)),
        ) == (None, "ambiguous_change_period_column")


def test_d42_r2_finding5_wide_view_no_inherited_facts_and_share_unit_reconcile(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 5a. `{table}_wide` helper view MUST NOT inherit `base_st`'s `TableShapeFacts` (which misses `-1` sentinels!):
    csv_long_sent = (
        b"district,year,trees\n"
        b"Centar,2020,10\nCentar,2024,-1\n"
        b"Karposh,2020,20\nKarposh,2024,30\n"
        b"Aerodrom,2020,15\nAerodrom,2024,25\n"
    )
    with _make_session_db(tmp_path / "f5_wv", {"metrics.csv": csv_long_sent}) as s_wv:
        wv_cols = next(vc for v_name, vc, _ in s_wv.helper_views if v_name == "metrics_wide")
        sn_wv = build_shape_notes(s_wv, "trees in 2024", ("metrics",))
        assert compile_plan(
            Understanding((Part("SUM", wv_cols[-1], "district", table="metrics_wide"),), "decimal"),
            (), session=s_wv, shape=sn_wv,
        ) == (None, "missing_table_shape_facts")

    # 5b. `_compile_single_share` MUST reconcile binary units unconditionally (`du_p="kWh", du_w=""` -> fail closed!):
    db_sh = tmp_path / "f5_sh.sqlite"
    with closing(sqlite3.connect(db_sh)) as conn, conn:
        conn.execute('CREATE TABLE "energy_mix" ("_row" INTEGER, "id" TEXT, "solar_kwh" REAL, "total_energy" REAL)')
        conn.execute("INSERT INTO \"energy_mix\" VALUES (1, 'R1', 500.0, 2.0)")
    m_sh = TableMeta(
        name="energy_mix", original_name="energy_mix.csv", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "id"),
            ColumnMeta("solar_kwh", "REAL", "solar_kwh", unit="kWh"),
            ColumnMeta("total_energy", "REAL", "total_energy"),
        ),
        locator_kind="row",
    )
    tf_sh = _table_facts(
        table="energy_mix",
        row_count=1,
        unique_key_cols=("id",),
        total_columns=(
            SimpleNamespace(column="total_energy", components=("solar_kwh",), verified_sum=True, verified=True),
        ),
        units=({"column": "solar_kwh", "unit": "kWh", "scale": "", "row_unit_map": {}, "verified": True},),
    )
    with SqlSession([("S1", SourceSql("SSH", "energy_mix.csv", "csv", db_sh, (m_sh,)))]) as s_sh:
        assert compile_plan(
            Understanding(
                (Part("SHARE", "solar_kwh", "id", filters=(Filter("id", "R1"),)),),
                "percentage",
            ),
            (Binding(1, 1, (Reading("energy_mix", "id"),), (Candidate("energy_mix", "id", "R1"),), BOUND),),
            session=s_sh, shape=_shape((tf_sh,)),
        ) == (None, "incompatible_units")


# ---------------------------------------------------------------------------
# Package D4-2 Round-2 Audit Counterexamples (Defects 1 through 4)
# ---------------------------------------------------------------------------


def test_d42_r3_defect1_units_pct_milli_mega_rates_and_filter_units() -> None:
    from genai_skopje.sql.plan_sql import (
        _clean_measure_and_unit,
        _parse_numeric_filter_value,
        _reconcile_binary_units,
        _unit_conversion,
    )

    # 1.1 "percent" / "percentage" / "pct" NEVER raise KeyError:
    assert _clean_measure_and_unit("share in percent", LEXICON)[:2] == ("share", "%")
    assert _clean_measure_and_unit("rate (percentage)", LEXICON)[:2] == ("rate", "%")
    assert _clean_measure_and_unit("growth in pct", LEXICON)[:2] == ("growth", "%")

    # 1.2 Case-sensitive SI milli (`m`, 1e-3) vs mega (`M`, 1e6):
    c_ml_megal = _unit_conversion("mL", "ML")
    assert c_ml_megal is not None and c_ml_megal[0] == pytest.approx(1e-9) and c_ml_megal[1] == "ML"
    c_ml_l = _unit_conversion("ml", "L")
    assert c_ml_l is not None and c_ml_l[0] == pytest.approx(1e-3) and c_ml_l[1] == "L"
    c_mw_kw = _unit_conversion("mW", "kW")
    assert c_mw_kw is not None and c_mw_kw[0] == pytest.approx(1e-6) and c_mw_kw[1] == "kW"
    c_mwh_megawh = _unit_conversion("mWh", "MWh")
    assert c_mwh_megawh is not None and c_mwh_megawh[0] == pytest.approx(1e-9) and c_mwh_megawh[1] == "MWh"
    c_mj_megaj = _unit_conversion("mJ", "MJ")
    assert c_mj_megaj is not None and c_mj_megaj[0] == pytest.approx(1e-9) and c_mj_megaj[1] == "MJ"
    assert _unit_conversion("KM", "m") == (1000.0, "m")
    ra, rb, _, cerr = _reconcile_binary_units("mL", "ML")
    assert cerr == "" and (ra / rb) == pytest.approx(1e-9)
    assert _clean_measure_and_unit("power", LEXICON, part_unit="mW")[:2] == ("power", "mW")
    assert _clean_measure_and_unit("volume in mL", LEXICON)[:2] == ("volume", "mL")
    assert _clean_measure_and_unit("volume in ML", LEXICON)[:2] == ("volume", "ML")
    for amb_low in ("power in mw", "energy in mwh", "heat in mj"):
        assert _clean_measure_and_unit(amb_low, LEXICON) == (amb_low, "", False, False)

    # 1.3 Rate measures keep req_unit == "" & preserve rate text; "(in <unit>)" cleans properly:
    for rate_m in (
        "green space in m2 per inhabitant",
        "cost per hectare (EUR)",
        "trees per hectare",
        "density per km2 in m2",
        "benches / km2 in ha",
    ):
        cl_r, u_r, _, _ = _clean_measure_and_unit(rate_m, LEXICON)
        assert u_r == "", f"Rate {rate_m!r} extracted unit {u_r!r}"
        assert cl_r == rate_m, f"Rate {rate_m!r} stripped to {cl_r!r}"
    assert _clean_measure_and_unit("total (in ha)", LEXICON) == ("total", "ha", True, True)
    assert _clean_measure_and_unit("area (in hectares)", LEXICON)[:2] == ("area", "ha")

    # 1.4 `_parse_numeric_filter_value` rejects single-letter & all-caps SI codes, accepts valid units:
    for bad_fv in ("2 M", "5 T", "3 W", "4 g", "10 MT", "5 HA", "2 KW", "3 mw", "3 mwh"):
        assert _parse_numeric_filter_value(bad_fv, "m", LEXICON) == (None, "non_numeric_filter_value")
    assert _parse_numeric_filter_value("2 metres", "km", LEXICON) == ("0.002", "")
    assert _parse_numeric_filter_value("5 tonnes", "kg", LEXICON) == ("5000", "")
    assert _parse_numeric_filter_value("2 km", "m", LEXICON) == ("2000", "")
    assert _parse_numeric_filter_value("5 ha", "m²", LEXICON) == ("50000", "")
    assert _parse_numeric_filter_value("10 Mt", "kt", LEXICON) == ("10000", "")
    assert _parse_numeric_filter_value("2 MWh", "kWh", LEXICON) == ("2000", "")
    assert _parse_numeric_filter_value("2 mW", "W", LEXICON) == ("0.002", "")


def test_d42_r3_defect2_wide_year_group_pure_sum_title_filter_and_cognate(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 2.1 Pure-sum `is_pure_sum=True` MUST verify `part.entity` against `_relation_grain_stems`:
    csv_trees = (
        b"district,trees_planted_2019,trees_planted_2020,trees_planted_2024\n"
        b"Centar,100,110,130\nKarposh,80,85,90\n"
    )
    # 2.3 Entity filter `Filter("district", "Population")` / `"Population Center"` MUST NOT link `g[0] == "c"`:
    csv_fbd = (
        b"district,2019,2020,2024\n"
        b"Population,100,110,120\n"
        b"Population Center,80,85,90\n"
    )
    csv_bare = (
        b"district,metric,2019,2020,2024\n"
        b"Centar,Rainfall,500,510,540\n"
        b"Centar,Rainfall Intensity,10,11,12\n"
    )
    with _make_session_db(
        tmp_path / "r3_d2",
        {"trees.csv": csv_trees, "forestry_by_district.csv": csv_fbd, "bare3.csv": csv_bare},
    ) as sess:
        sn = build_shape_notes(
            sess, "trees forestry rainfall 2019 2024", ("trees", "forestry_by_district", "bare3"),
        )
        assert compile_plan(
            Understanding(
                (Part("SUM", "total", "population", table="trees", filters=(Filter("year", "2024"),)),), "decimal",
            ),
            (Binding(1, 1, ()),), session=sess, shape=sn,
        ) == (None, "ambiguous_wide_group")
        r_pop_chg = Understanding(
            (
                Part(
                    "CHANGE", "total", "population", table="trees", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_centar = bind_understanding(r_pop_chg, sess, [sess.tables[0]], LEXICON)
        assert compile_plan(r_pop_chg, b_centar, session=sess, shape=sn) == (None, "ambiguous_wide_group")
        r_dist_tot = Understanding(
            (
                Part(
                    "CHANGE", "total", "district", table="trees", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        assert compile_plan(r_dist_tot, b_centar, session=sess, shape=sn) == (None, "ambiguous_wide_group")
        r_trees_ok = Understanding(
            (
                Part(
                    "CHANGE", "total trees planted", "district", table="trees", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        assert run_plan_sql(r_trees_ok, b_centar, session=sess, shape=sn).used_d4 is True

        for bad_dist in ("Population", "Population Center"):
            r_ent_hijack = Understanding(
                (
                    Part(
                        "CHANGE", "population", "district", table="forestry_by_district", old="2019", new="2024",
                        filters=(Filter("district", bad_dist),),
                    ),
                ),
                "decimal",
            )
            b_eh = bind_understanding(r_ent_hijack, sess, [sess.tables[1]], LEXICON)
            assert compile_plan(r_ent_hijack, b_eh, session=sess, shape=sn) == (None, "ambiguous_wide_group")

        # Indicator column `metric` matches ONLY on exact stem-set equality (`Rainfall`, NOT `Rainfall Intensity`):
        r_rain_ok = Understanding(
            (
                Part(
                    "CHANGE", "rainfall", "district", table="bare3", old="2019", new="2024",
                    filters=(Filter("district", "Centar"), Filter("metric", "Rainfall")),
                ),
            ),
            "decimal",
        )
        b_ro = bind_understanding(r_rain_ok, sess, [sess.tables[2]], LEXICON)
        out_ro = run_plan_sql(r_rain_ok, b_ro, session=sess, shape=sn)
        assert out_ro.used_d4 is True and out_ro.execution is not None
        assert out_ro.execution.values["abs_diff"] == pytest.approx(40.0)

        r_rain_int = Understanding(
            (
                Part(
                    "CHANGE", "rainfall", "district", table="bare3", old="2019", new="2024",
                    filters=(Filter("district", "Centar"), Filter("metric", "Rainfall Intensity")),
                ),
            ),
            "decimal",
        )
        b_ri = bind_understanding(r_rain_int, sess, [sess.tables[2]], LEXICON)
        assert compile_plan(r_rain_int, b_ri, session=sess, shape=sn) == (None, "ambiguous_wide_group")

    # 2.2 Multi-topic `rel.title` on `g[0] == "c"` AND 2.4 unlinked qualifier stems on compound cognate:
    db_t = tmp_path / "r3_d2_title.sqlite"
    with closing(sqlite3.connect(db_t)) as conn, conn:
        conn.execute('CREATE TABLE "sheet1" ("_row" INTEGER, "sector" TEXT, "c_2019" REAL, "c_2024" REAL)')
        conn.execute("INSERT INTO \"sheet1\" VALUES (1, 'North', 10.0, 15.0)")
        conn.execute(
            'CREATE TABLE "tulokset" ("_row" INTEGER, "city" TEXT, '
            '"energiankulutus_gwh_2019" REAL, "energiankulutus_gwh_2024" REAL, '
            '"asukasta_kohti_kwh_2019" REAL, "asukasta_kohti_kwh_2024" REAL)'
        )
        conn.execute("INSERT INTO \"tulokset\" VALUES (1, 'Vantaa', 5581.5, 5511.8, 24000.0, 22000.0)")
    for bad_title, bad_meas in (
        ("forestry (ha) · Report on Population and Forestry", "population in ha"),
        ("Table 1: Energy and Forestry Overview", "energy"),
        ("Table 1: Energy and Forestry Overview", "forestry"),
    ):
        m_s1 = TableMeta(
            name="sheet1", original_name="Sheet1", row_count=1,
            columns=(
                ColumnMeta("_row", "INTEGER", "_row"),
                ColumnMeta("sector", "TEXT", "sector"),
                ColumnMeta("c_2019", "REAL", "2019"),
                ColumnMeta("c_2024", "REAL", "2024"),
            ),
            locator_kind="sheet_row", sheet_name="Sheet1", title=bad_title,
        )
        tf_s1 = _table_facts(
            table="sheet1", row_count=1, unique_key_cols=("sector",),
            wide_year_groups=(("c", "2019", "2024", "ha"),),
        )
        with SqlSession([("S1", SourceSql("SS1", "rep.xlsx", "xlsx", db_t, (m_s1,)))]) as s_s1:
            b_n = (Binding(1, 1, (Reading("sheet1", "sector"),), (Candidate("sheet1", "sector", "North"),), BOUND),)
            assert compile_plan(
                Understanding(
                    (Part("CHANGE", bad_meas, "sector", old="2019", new="2024", filters=(Filter("sector", "North"),)),),
                    "decimal",
                ),
                b_n, session=s_s1, shape=_shape((tf_s1,)),
            ) == (None, "ambiguous_wide_group")

    m_tul = TableMeta(
        name="tulokset", original_name="Tulokset", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("city", "TEXT", "city"),
            ColumnMeta("energiankulutus_gwh_2019", "REAL", "2019"),
            ColumnMeta("energiankulutus_gwh_2024", "REAL", "2024"),
            ColumnMeta("asukasta_kohti_kwh_2019", "REAL", "2019"),
            ColumnMeta("asukasta_kohti_kwh_2024", "REAL", "2024"),
        ),
        locator_kind="sheet_row", sheet_name="Tulokset",
    )
    tf_tul2 = _table_facts(
        table="tulokset", row_count=1, unique_key_cols=("city",),
        wide_year_groups=(
            ("energiankulutus_gwh", "2019", "2024", "GWh"),
            ("asukasta_kohti_kwh", "2019", "2024", "kWh"),
        ),
    )
    with SqlSession([("S1", SourceSql("ST2", "en.xlsx", "xlsx", db_t, (m_tul,)))]) as s_tul2:
        b_van = (Binding(1, 1, (Reading("tulokset", "city"),), (Candidate("tulokset", "city", "Vantaa"),), BOUND),)
        for bad_cog in (
            "solar energy generation in GWh",
            "wind energy production in MWh",
            "nuclear energy imports in GWh",
        ):
            assert compile_plan(
                Understanding(
                    (Part("CHANGE", bad_cog, "city", old="2019", new="2024", filters=(Filter("city", "Vantaa"),)),),
                    "decimal",
                ),
                b_van, session=s_tul2, shape=_shape((tf_tul2,)),
            ) == (None, "ambiguous_wide_group")


def test_d42_r3_defect3_row_unit_metadata_columns_require_verified_d3_unit(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    csv_eobs = (
        b"site,val,unit\n"
        b"S1,500,kWh\n"
        b"S2,2,MWh\n"
        b"S3,0.4,proportion\n"
        b"Tot,2500,kWh\n"
    )
    csv_unif = b"site,val,unit\nS1,10,kg\nS2,20,kg\nS3,30,kg\n"
    with _make_session_db(
        tmp_path / "r3_d3", {"energy_obs.csv": csv_eobs, "uniform_kg.csv": csv_unif},
    ) as sess:
        sn = build_shape_notes(sess, "val unit site", ("energy_obs", "uniform_kg"))

        # 3.1 Cross-unit COMPARE (500 kWh vs 2 MWh with pinned `unit` filters) MUST fail closed (`mixed_row_units`)!
        r_cmp = Understanding(
            (
                Part(
                    "VALUE", "val", "site", table="energy_obs",
                    filters=(Filter("site", "S1"), Filter("unit", "kWh")),
                ),
                Part(
                    "VALUE", "val", "site", table="energy_obs",
                    filters=(Filter("site", "S2"), Filter("unit", "MWh")),
                ),
                Part("COMPARE", "val", "site", compare=Compare("#1", ">", "#2"), depends_on=(1, 2)),
            ),
            "yes_no",
        )
        b_cmp = bind_understanding(r_cmp, sess, [sess.tables[0]], LEXICON)
        assert compile_plan(r_cmp, b_cmp, session=sess, shape=sn) == (None, "mixed_row_units")

        # 3.2 Cross-unit multipart SHARE (2 MWh / 2500 kWh) MUST fail closed (`mixed_row_units`)!
        r_sh = Understanding(
            (
                Part(
                    "VALUE", "val", "site", table="energy_obs",
                    filters=(Filter("site", "S2"), Filter("unit", "MWh")),
                ),
                Part(
                    "VALUE", "val", "site", table="energy_obs",
                    filters=(Filter("site", "Tot"), Filter("unit", "kWh")),
                ),
                Part("SHARE", "val", "site", part="#1", whole="#2", depends_on=(1, 2)),
            ),
            "percentage",
        )
        b_sh = bind_understanding(r_sh, sess, [sess.tables[0]], LEXICON)
        assert compile_plan(r_sh, b_sh, session=sess, shape=sn) == (None, "mixed_row_units")

        # 3.3 Pinned `Filter("unit", "proportion")` MUST fail closed (`mixed_row_units`)!
        r_prop = Understanding(
            (
                Part(
                    "VALUE", "val", "site", table="energy_obs",
                    filters=(Filter("site", "S3"), Filter("unit", "proportion")),
                ),
            ),
            "percentage",
        )
        b_prop = bind_understanding(r_prop, sess, [sess.tables[0]], LEXICON)
        assert compile_plan(r_prop, b_prop, session=sess, shape=sn) == (None, "mixed_row_units")

        # Positive check: when D3 verifies a uniform constant unit (`kg`), query succeeds with `unit == "kg"`:
        tf_kg = _table_facts(
            table="uniform_kg",
            unique_key_cols=("site",),
            units=({"column": "val", "unit": "kg", "scale": "", "row_unit_map": {}, "verified": True},),
        )
        r_kg = Understanding((Part("SUM", "val", "site", table="uniform_kg"),), "decimal")
        out_kg = run_plan_sql(r_kg, (), session=sess, shape=_shape((tf_kg,)))
        assert out_kg.used_d4 is True and out_kg.plan is not None and out_kg.execution is not None
        assert out_kg.plan.unit == "kg"
        assert out_kg.execution.values["value"] == pytest.approx(60.0)


def test_d42_r3_defect4_dmy_trim_and_long_year_rows_verified_key(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 4.1 Untrimmed whitespace in `TEXT` `DMY_SLASH_NO_PAD` and `DMY_SLASH_PAD` without `_iso`:
    db_dmy = tmp_path / "r3_d4_dmy.sqlite"
    with closing(sqlite3.connect(db_dmy)) as conn, conn:
        conn.execute('CREATE TABLE "dmy_ws" ("_row" INTEGER, "id" TEXT, "d_unpad" TEXT, "d_pad" TEXT)')
        conn.executemany(
            'INSERT INTO "dmy_ws" VALUES (?, ?, ?, ?)',
            [
                (1, "E1", " 28/4/2007", " 29/04/2007"),
                (2, "E2", "15/5/2007", " 30/04/2007"),
            ],
        )
    m_dmy = TableMeta(
        name="dmy_ws", original_name="dmy_ws.csv", row_count=2,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "id"),
            ColumnMeta("d_unpad", "TEXT", "d_unpad"),
            ColumnMeta("d_pad", "TEXT", "d_pad"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SDMY", "dmy_ws.csv", "csv", db_dmy, (m_dmy,)))]) as s_dmy:
        sn_dmy = build_shape_notes(s_dmy, "d_unpad d_pad 2007", ("dmy_ws",))
        out_u1 = run_plan_sql(
            Understanding((Part("COUNT", "events", "id", filters=(Filter("d_unpad", "2007-04-28"),)),), "count"),
            (Binding(1, 1, (Reading("dmy_ws", "d_unpad"),)),), session=s_dmy, shape=sn_dmy,
        )
        assert out_u1.used_d4 is True and out_u1.execution is not None and out_u1.execution.values["count"] == 1
        out_uy = run_plan_sql(
            Understanding((Part("COUNT", "events", "id", filters=(Filter("d_unpad", "2007"),)),), "count"),
            (Binding(1, 1, (Reading("dmy_ws", "d_unpad"),)),), session=s_dmy, shape=sn_dmy,
        )
        assert out_uy.used_d4 is True and out_uy.execution is not None and out_uy.execution.values["count"] == 2
        out_pr = run_plan_sql(
            Understanding(
                (
                    Part(
                        "COUNT", "events", "id",
                        filters=(Filter("d_pad", period=Period("2007-04-01", "2007-04-30"), comparator="between"),),
                    ),
                ),
                "count",
            ),
            (Binding(1, 1, (Reading("dmy_ws", "d_pad"),)),), session=s_dmy, shape=sn_dmy,
        )
        assert out_pr.used_d4 is True and out_pr.execution is not None and out_pr.execution.values["count"] == 2

    # 4.2 `staff.csv` (`employees = 2019, 2024` getting `kind="year_rows"` in `session.long_tables`) MUST fail closed!
    csv_staff = (
        b"district,employees,budget\n"
        b"Centar,2019,100.0\nCentar,2024,150.0\n"
        b"Karposh,2019,80.0\nKarposh,2024,95.0\n"
        b"Aerodrom,2019,70.0\nAerodrom,2024,85.0\n"
    )
    csv_trees_long = (
        b"district,year,trees_planted\n"
        b"Centar,2019,100\nCentar,2024,150\n"
        b"Karposh,2019,80\nKarposh,2024,95\n"
        b"Aerodrom,2019,70\nAerodrom,2024,85\n"
    )
    with _make_session_db(
        tmp_path / "r3_d4_long", {"staff.csv": csv_staff, "trees_long.csv": csv_trees_long},
    ) as s_lng:
        assert "staff" in s_lng.long_tables and s_lng.long_tables["staff"].kind == "year_rows"
        sn_lng = build_shape_notes(s_lng, "budget trees_planted 2019 2024", ("staff", "trees_long"))
        r_staff = Understanding(
            (
                Part(
                    "CHANGE", "budget", "district", table="staff", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_staff = bind_understanding(r_staff, s_lng, [s_lng.tables[0]], LEXICON)
        assert compile_plan(r_staff, b_staff, session=s_lng, shape=sn_lng) == (None, "ambiguous_change_period_column")

        r_tl = Understanding(
            (
                Part(
                    "CHANGE", "trees_planted", "district", table="trees_long", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_tl = bind_understanding(r_tl, s_lng, [s_lng.tables[1]], LEXICON)
        out_tl = run_plan_sql(r_tl, b_tl, session=s_lng, shape=sn_lng)
        assert out_tl.used_d4 is True and out_tl.execution is not None
        assert out_tl.execution.values["abs_diff"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Package D4-2 Round-3 Audit Counterexamples (Defects 1 through 4)
# ---------------------------------------------------------------------------


def test_d42_r4_defect1_category_slash_vs_rate_and_rate_unit_stems(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.plan_sql import _clean_measure_and_unit
    from genai_skopje.sql.shape_notes import build_shape_notes
    from packing.packingfixtures import xlsx

    # 1.1 Category slash ("Forest/Woodland (ha)") is NOT a rate; unit slash ("EUR/ha", "cost / m2") IS a rate:
    assert _clean_measure_and_unit("Forest/Woodland (ha)", LEXICON)[:2] == ("Forest/Woodland", "ha")
    assert _clean_measure_and_unit("Import/Export (tonnes)", LEXICON)[:2] == ("Import/Export", "t")
    assert _clean_measure_and_unit("Forest/Woodland in hectares", LEXICON)[:2] == ("Forest/Woodland", "ha")
    for rate_slash in ("EUR/ha", "cost / m2 in ha", "kWh/m2", "benches / km2"):
        assert _clean_measure_and_unit(rate_slash, LEXICON)[:2] == (rate_slash, "")

    wb_slash = xlsx({
        "land_slash": {
            1: ["sector", "Forest/Woodland (m2)"],
            2: ["North", 80000.0],
            3: ["South", 40000.0],
        },
    })
    csv_slash_unv = b"sector,Forest/Woodland\nNorth,80000.0\nSouth,40000.0\n"
    # 1.2 Rate unit stems ("trees per km2" vs `trees_per_ha`) MUST NOT be stripped:
    csv_rates = b"district,trees_per_ha\nCentar,42.5\nKarposh,37.5\n"
    csv_rates_wide = b"district,trees_per_ha_2019,trees_per_ha_2020,trees_per_ha_2024\nCentar,40.0,41.0,45.0\n"

    with _make_session_db(
        tmp_path / "r4_d1",
        {
            "land_slash.xlsx": wb_slash,
            "land_unv.csv": csv_slash_unv,
            "rates.csv": csv_rates,
            "rates_wide.csv": csv_rates_wide,
        },
    ) as sess:
        sn = build_shape_notes(
            sess, "Forest/Woodland and trees per ha 2019 2024",
            ("land_slash", "land_unv", "rates", "rates_wide"),
        )
        r_ls = Understanding(
            (
                Part(
                    "VALUE", "Forest/Woodland (ha)", "sector", table="land_slash",
                    filters=(Filter("sector", "North"),),
                ),
            ),
            "decimal",
        )
        b_ls = bind_understanding(r_ls, sess, [sess.tables[0]], LEXICON)
        out_ls = run_plan_sql(r_ls, b_ls, session=sess, shape=sn)
        assert out_ls.used_d4 is True and out_ls.plan is not None and out_ls.execution is not None
        assert out_ls.plan.unit == "ha"
        assert out_ls.execution.values["value"] == pytest.approx(8.0)

        r_lu = Understanding(
            (Part("VALUE", "Forest/Woodland (ha)", "sector", table="land_unv", filters=(Filter("sector", "North"),)),),
            "decimal",
        )
        b_lu = bind_understanding(r_lu, sess, [sess.tables[1]], LEXICON)
        assert compile_plan(r_lu, b_lu, session=sess, shape=sn) == (None, "unverified_unit_fact")

        for wrong_rate in ("trees per km2", "trees per m2", "trees per square kilometre"):
            assert compile_plan(
                Understanding((Part("AVG", wrong_rate, "district", table="rates"),), "decimal"),
                (), session=sess, shape=sn,
            ) == (None, "unknown_measure_column")
        for ok_rate in ("trees per hectare", "trees per ha"):
            out_ok_r = run_plan_sql(
                Understanding((Part("AVG", ok_rate, "district", table="rates"),), "decimal"),
                (), session=sess, shape=sn,
            )
            # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
            assert out_ok_r.used_d4 is False and out_ok_r.fallback_reason == "unverified_unit_fact"

        r_rw_bad = Understanding(
            (
                Part(
                    "CHANGE", "trees per km2", "district", table="rates_wide", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_rw = bind_understanding(r_rw_bad, sess, [sess.tables[3]], LEXICON)
        assert compile_plan(r_rw_bad, b_rw, session=sess, shape=sn) == (None, "ambiguous_wide_group")
        r_rw_ok = Understanding(
            (
                Part(
                    "CHANGE", "trees per hectare", "district", table="rates_wide", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        out_rw_ok = run_plan_sql(r_rw_ok, b_rw, session=sess, shape=sn)
        # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
        assert out_rw_ok.used_d4 is False and out_rw_ok.fallback_reason == "unverified_unit_fact"

    # 1.3 Word-alias + non-unit lexicon phrase (`"tonnes per year"` vs `emissions_t_per_year`) and `ML` vs `mL`:
    csv_ry = b"district,emissions_t_per_year,Cells per ML\nCentar,12.0,500.0\nKarposh,8.0,300.0\n"
    with _make_session_db(tmp_path / "r4_d1_ry", {"ry.csv": csv_ry}) as s_ry:
        sn_ry = build_shape_notes(s_ry, "emissions cells", ("ry",))
        out_ty = run_plan_sql(
            Understanding((Part("AVG", "emissions tonnes per year", "district", table="ry"),), "decimal"),
            (), session=s_ry, shape=sn_ry,
        )
        # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
        assert out_ty.used_d4 is False and out_ty.fallback_reason == "unverified_unit_fact"
        assert compile_plan(
            Understanding((Part("AVG", "trees per HA", "district", table="ry"),), "decimal"),
            (), session=s_ry, shape=sn_ry,
        ) == (None, "unknown_measure_column")
        assert compile_plan(
            Understanding((Part("AVG", "cells per mL", "district", table="ry"),), "decimal"),
            (), session=s_ry, shape=sn_ry,
        ) == (None, "unknown_measure_column")


def test_d42_r4_defect2_wide_year_no_cognate_and_no_pure_sum_guessing(tmp_path) -> None:
    import ast
    from pathlib import Path
    import sqlite3
    from contextlib import closing
    import genai_skopje.sql.plan_sql as plan_sql_mod
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    plan_tree = ast.parse(Path(plan_sql_mod.__file__).read_text(encoding="utf-8"))
    fn_names = {n.name for n in ast.walk(plan_tree) if isinstance(n, ast.FunctionDef)}
    assert "_has_compound_cognate" not in fn_names

    # 2.1 Unlinked English phrases MUST NOT guess Finnish `energiankulutus_gwh` or `forestation_*`:
    db_f = tmp_path / "r4_d2.sqlite"
    with closing(sqlite3.connect(db_f)) as conn, conn:
        conn.execute(
            'CREATE TABLE "tulokset" ("_row" INTEGER, "city" TEXT, '
            '"energiankulutus_gwh_2019" REAL, "energiankulutus_gwh_2024" REAL)'
        )
        conn.execute("INSERT INTO \"tulokset\" VALUES (1, 'Vantaa', 5.0, 6.0)")
        conn.execute(
            'CREATE TABLE "land_f" ("_row" INTEGER, "sector" TEXT, '
            '"forestation_2019" REAL, "forestation_2024" REAL)'
        )
        conn.execute("INSERT INTO \"land_f\" VALUES (1, 'North', 100.0, 120.0)")
    m_tul = TableMeta(
        name="tulokset", original_name="Tulokset", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("city", "TEXT", "city"),
            ColumnMeta("energiankulutus_gwh_2019", "REAL", "2019"),
            ColumnMeta("energiankulutus_gwh_2024", "REAL", "2024"),
        ),
        locator_kind="sheet_row", sheet_name="Tulokset",
    )
    m_lf = TableMeta(
        name="land_f", original_name="land_f", row_count=1,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("sector", "TEXT", "sector"),
            ColumnMeta("forestation_2019", "REAL", "2019"),
            ColumnMeta("forestation_2024", "REAL", "2024"),
        ),
        locator_kind="sheet_row", sheet_name="land_f",
    )
    tf_tul = _table_facts(
        table="tulokset", row_count=1, unique_key_cols=("city",),
        wide_year_groups=(("energiankulutus_gwh", "2019", "2024", "GWh"),),
    )
    tf_lf = _table_facts(
        table="land_f", row_count=1, unique_key_cols=("sector",),
        wide_year_groups=(("forestation", "2019", "2024", "ha"),),
    )
    with SqlSession([("S1", SourceSql("SF", "f.xlsx", "xlsx", db_f, (m_tul, m_lf)))]) as s_f:
        b_van = (Binding(1, 1, (Reading("tulokset", "city"),), (Candidate("tulokset", "city", "Vantaa"),), BOUND),)
        for unlinked_m in (
            "energy imports in GWh",
            "energy exports in GWh",
            "energy losses in GWh",
            "total energy consumption in GWh",
        ):
            assert compile_plan(
                Understanding(
                    (
                        Part(
                            "CHANGE", unlinked_m, "city", table="tulokset", old="2019", new="2024",
                            filters=(Filter("city", "Vantaa"),),
                        ),
                    ),
                    "decimal",
                ),
                b_van, session=s_f, shape=_shape((tf_tul, tf_lf)),
            ) == (None, "ambiguous_wide_group")

        b_nth = (Binding(1, 1, (Reading("land_f", "sector"),), (Candidate("land_f", "sector", "North"),), BOUND),)
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "CHANGE", "forest fires in ha", "sector", table="land_f", old="2019", new="2024",
                        filters=(Filter("sector", "North"),),
                    ),
                ),
                "decimal",
            ),
            b_nth, session=s_f, shape=_shape((tf_tul, tf_lf)),
        ) == (None, "ambiguous_wide_group")

        out_fin = run_plan_sql(
            Understanding(
                (
                    Part(
                        "CHANGE", "energiankulutus in MWh", "city", table="tulokset", old="2019", new="2024",
                        filters=(Filter("city", "Vantaa"),),
                    ),
                ),
                "decimal",
            ),
            b_van, session=s_f, shape=_shape((tf_tul, tf_lf)),
        )
        assert out_fin.used_d4 is True and out_fin.execution is not None
        assert out_fin.execution.values["abs_diff"] == pytest.approx(1000.0)

    # 2.2 Pure `"total"` (`not m_stems`) MUST NOT blindly sum `births_2024` or bare `2024`:
    csv_births = b"district,births_2019,births_2020,births_2024\nCentar,100,105,110\nKarposh,80,82,85\n"
    csv_bare = b"district,2019,2020,2024\nCentar,10,11,12\nKarposh,8,9,10\n"
    with _make_session_db(tmp_path / "r4_d2_ps", {"metrics.csv": csv_births, "bare_m.csv": csv_bare}) as sess:
        sn = build_shape_notes(sess, "2019 2024", ("metrics", "bare_m"))
        assert compile_plan(
            Understanding(
                (Part("SUM", "total", "district", table="metrics", filters=(Filter("year", "2024"),)),), "decimal",
            ),
            (Binding(1, 1, ()),), session=sess, shape=sn,
        ) == (None, "ambiguous_wide_group")
        r_b_chg = Understanding(
            (
                Part(
                    "CHANGE", "total", "district", table="metrics", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_cen = bind_understanding(r_b_chg, sess, [sess.tables[0]], LEXICON)
        assert compile_plan(r_b_chg, b_cen, session=sess, shape=sn) == (None, "ambiguous_wide_group")
        r_b_empty = Understanding(
            (
                Part(
                    "CHANGE", "---", "district", table="metrics", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        assert compile_plan(r_b_empty, b_cen, session=sess, shape=sn) == (None, "ambiguous_wide_group")
        assert compile_plan(
            Understanding(
                (Part("SUM", "total", "district", table="bare_m", filters=(Filter("year", "2024"),)),), "decimal",
            ),
            (Binding(1, 1, ()),), session=sess, shape=sn,
        ) == (None, "ambiguous_wide_group")


def test_d42_r4_defect3_numeric_filter_rejects_varies_by_row_and_unit_metadata(tmp_path) -> None:
    from genai_skopje.sql.shape_notes import build_shape_notes

    csv_eav = (
        b"park_id,metric,val\n"
        b"P1,Area (m2),500\nP2,Area (ha),2\n"
        b"P3,Area (m2),300\nP4,Area (ha),5\n"
    )
    csv_eobs = b"site,val,unit\nS1,500,kWh\nS2,2,MWh\nS3,300,kWh\n"
    with _make_session_db(
        tmp_path / "r4_d3", {"parks_eav.csv": csv_eav, "energy_obs.csv": csv_eobs},
    ) as sess:
        sn = build_shape_notes(sess, "val > 100", ("parks_eav", "energy_obs"))
        assert compile_plan(
            Understanding(
                (
                    Part(
                        "COUNT", "parks", "park_id", table="parks_eav",
                        filters=(Filter("val", "100", comparator=">"),),
                    ),
                ),
                "count",
            ),
            (Binding(1, 1, (Reading("parks_eav", "val"),)),), session=sess, shape=sn,
        ) == (None, "mixed_row_units")

        assert compile_plan(
            Understanding(
                (Part("COUNT", "sites", "site", table="energy_obs", filters=(Filter("val", "100", comparator=">"),)),),
                "count",
            ),
            (Binding(1, 1, (Reading("energy_obs", "val"),)),), session=sess, shape=sn,
        ) == (None, "mixed_row_units")

        tf_unv_uf = _table_facts(
            table="energy_obs",
            unique_key_cols=("site",),
            units=({"column": "val", "unit": "kWh", "scale": "", "row_unit_map": {}, "verified": False},),
        )
        assert compile_plan(
            Understanding(
                (Part("COUNT", "sites", "site", table="energy_obs", filters=(Filter("val", "100", comparator=">"),)),),
                "count",
            ),
            (Binding(1, 1, (Reading("energy_obs", "val"),)),), session=sess, shape=_shape((tf_unv_uf,)),
        ) == (None, "unverified_unit_fact")


def test_d42_r4_defect4_trim_null_markers_in_text_and_date_guards(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_nm = tmp_path / "r4_d4.sqlite"
    with closing(sqlite3.connect(db_nm)) as conn, conn:
        conn.execute('CREATE TABLE "obs_nm" ("_row" INTEGER, "id" TEXT, "cat" TEXT, "dt_unpad" TEXT, "power" TEXT)')
        conn.executemany(
            'INSERT INTO "obs_nm" VALUES (?, ?, ?, ?, ?)',
            [
                (1, "O1", "A", " 28/4/2007", "10.0"),
                (2, "O2", "B", " 29/4/2007", "20.0"),
                (3, "O3", "B", " 30/4/2007", "30.0"),
                (4, "O4", " ? ", " ? ", " ? "),
            ],
        )
    m_nm = TableMeta(
        name="obs_nm", original_name="obs_nm.csv", row_count=4,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "id"),
            ColumnMeta("cat", "TEXT", "cat"),
            ColumnMeta("dt_unpad", "TEXT", "dt_unpad"),
            ColumnMeta("power", "TEXT", "power"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SNM", "obs_nm.csv", "csv", db_nm, (m_nm,)))]) as s_nm:
        sn_nm = build_shape_notes(s_nm, "power cat dt_unpad 2007", ("obs_nm",))
        out_avg = run_plan_sql(
            Understanding((Part("AVG", "power", "id", table="obs_nm"),), "decimal"),
            (), session=s_nm, shape=sn_nm,
        )
        assert out_avg.used_d4 is True and out_avg.execution is not None
        assert out_avg.execution.values["value"] == pytest.approx(20.0)
        assert out_avg.execution.values["valid_rows"] == 3

        out_min = run_plan_sql(
            Understanding((Part("MIN", "power", "id", table="obs_nm"),), "decimal"),
            (), session=s_nm, shape=sn_nm,
        )
        assert out_min.used_d4 is True and out_min.execution is not None
        assert out_min.execution.values["value"] == pytest.approx(10.0)

        out_pwr_ex = run_plan_sql(
            Understanding(
                (Part("COUNT", "obs", "id", table="obs_nm", filters=(Filter("power", "10.0", polarity=EXCLUDE),)),),
                "count",
            ),
            (Binding(1, 1, (Reading("obs_nm", "power"),)),), session=s_nm, shape=sn_nm,
        )
        assert out_pwr_ex.used_d4 is True and out_pwr_ex.execution is not None
        assert out_pwr_ex.execution.values["count"] == 2

        tf_cat_nm = _table_facts(
            table="obs_nm",
            row_count=4,
            unique_key_cols=("id",),
            null_markers=(
                {
                    "column": "cat", "sql_type": "TEXT", "markers": ["?", "N/A"],
                    "documented_in_source": True, "verified": True,
                },
            ),
        )
        out_cat_ex = run_plan_sql(
            Understanding(
                (Part("COUNT", "obs", "id", table="obs_nm", filters=(Filter("cat", "A", polarity=EXCLUDE),)),),
                "count",
            ),
            (Binding(1, 1, (Reading("obs_nm", "cat"),), (Candidate("obs_nm", "cat", "A"),), BOUND),),
            session=s_nm, shape=_shape((tf_cat_nm,)),
        )
        assert out_cat_ex.used_d4 is True and out_cat_ex.execution is not None
        assert out_cat_ex.execution.values["count"] == 2

        for dt_mks in (["?"], ["?", "N/A"]):
            tf_dt_nm = _table_facts(
                table="obs_nm",
                row_count=4,
                unique_key_cols=("id",),
                date_formats=(
                    {
                        "column": "dt_unpad", "sql_type": "TEXT", "pattern": "DMY_SLASH_NO_PAD",
                        "iso_column": "", "sec_column": "", "verified": True, "all_match": True,
                    },
                ),
                null_markers=(
                    {
                        "column": "dt_unpad", "sql_type": "TEXT", "markers": dt_mks,
                        "documented_in_source": True, "verified": True,
                    },
                ),
            )
            out_dt_ex = run_plan_sql(
                Understanding(
                    (
                        Part(
                            "COUNT", "obs", "id", table="obs_nm",
                            filters=(Filter("dt_unpad", "2007-04-28", polarity=EXCLUDE),),
                        ),
                    ),
                    "count",
                ),
                (Binding(1, 1, (Reading("obs_nm", "dt_unpad"),)),), session=s_nm, shape=_shape((tf_dt_nm,)),
            )
            assert out_dt_ex.used_d4 is True and out_dt_ex.plan is not None and out_dt_ex.execution is not None
            assert 'TRIM("dt_unpad")' in out_dt_ex.plan.sql
            assert out_dt_ex.execution.values["count"] == 2


def test_d42_r5_defect1_category_slashes_reciprocal_rates_and_strict_rate_units(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.plan_sql import _clean_measure_and_unit
    from genai_skopje.sql.shape_notes import build_shape_notes
    from packing.packingfixtures import xlsx

    # 1.1 Category slashes (`In/Out`, `W/E`, `M/F`, `T/F`, `R/L`, `W/L`, `walk/in`, `Trees / HA`) are NOT rates:
    for raw_cat, exp_clean, exp_u in (
        ("In/Out Area (ha)", "In/Out Area", "ha"),
        ("W/E Corridor (ha)", "W/E Corridor", "ha"),
        ("M/F Area (ha)", "M/F Area", "ha"),
        ("T/F Count (ha)", "T/F", "ha"),
        ("R/L Balance (EUR)", "R/L Balance", "EUR"),
        ("W/L Score (percent)", "W/L Score", "%"),
        ("r/s Zone (ha)", "r/s Zone", "ha"),
        ("N/A Buffer (ha)", "N/A Buffer", "ha"),
        ("c/o Parcel (ha)", "c/o Parcel", "ha"),
        ("w/o Permit Area (ha)", "w/o Permit Area", "ha"),
        ("walk/in shipments (tonnes)", "walk/in shipments", "t"),
        ("check/in baggage (kg)", "check/in baggage", "kg"),
        ("opt/in area (m2)", "opt/in area", "m²"),
        ("Trees / HA (ha)", "Trees / HA", "ha"),
    ):
        assert _clean_measure_and_unit(raw_cat, LEXICON)[:2] == (exp_clean, exp_u)

    # Genuine unit-rate slashes keep `req_unit == ""`:
    for raw_rate in (
        "speed in m/s",
        "speed in km/h",
        "concentration (g/L)",
        "concentration (mg/L)",
        "power (J/s)",
        "flux (W/m)",
        "trees/h",
        "trips/d",
        "torque (lb/in)",
        "spend (EUR/capita)",
        "intensity (kWh/m2)",
    ):
        assert _clean_measure_and_unit(raw_rate, LEXICON)[1] == ""

    wb_io = xlsx({
        "io": {
            1: ["district", "In/Out Area (m2)"],
            2: ["Centar", 80000.0],
            3: ["Karposh", 20000.0],
        },
    })
    with _make_session_db(tmp_path / "r5_d1_io", {"io.xlsx": wb_io}) as s_io:
        sn_io = build_shape_notes(s_io, "in/out area ha", ("io",))
        out_io = run_plan_sql(
            Understanding((Part("SUM", "In/Out Area (ha)", "district", table="io"),), "decimal"),
            (), session=s_io, shape=sn_io,
        )
        assert out_io.used_d4 is True and out_io.plan is not None and out_io.execution is not None
        assert out_io.plan.unit == "ha"
        assert out_io.execution.values["value"] == pytest.approx(10.0)

    # 1.2 Reciprocal/inverted rates (`A per B != B per A`, `A/B != B/A`), `"kWh per m2" == "kWh/m2"`,
    # and NO single-letter/all-caps unit guessing (`"trees per M"`, `"trees per HA"`):
    csv_rates = (
        b"district,m2_per_person,ha_per_tree,kWh/m2,trees_per_m,m/s\n"
        b"Centar,25.0,0.02,120.0,0.5,10.0\n"
        b"Karposh,35.0,0.04,80.0,1.5,14.0\n"
    )
    csv_wide_inv = (
        b"district,ha_per_tree_2019,ha_per_tree_2020,ha_per_tree_2024\n"
        b"Centar,0.05,0.04,0.02\n"
        b"Karposh,0.06,0.05,0.04\n"
    )
    with _make_session_db(
        tmp_path / "r5_d1_rates", {"rates_r5.csv": csv_rates, "wide_inv.csv": csv_wide_inv},
    ) as s_rt:
        sn_rt = build_shape_notes(s_rt, "m2 person tree kWh 2019 2024", ("rates_r5", "wide_inv"))
        for bad_rate_m in (
            "persons per m2",
            "trees per ha",
            "trees per hectare",
            "m2/kWh",
            "m2 per kWh",
            "trees per M",
            "trees per HA",
            "s/m",
        ):
            assert compile_plan(
                Understanding((Part("AVG", bad_rate_m, "district", table="rates_r5"),), "decimal"),
                (), session=s_rt, shape=sn_rt,
            ) == (None, "unknown_measure_column")

        for ok_rate_m, exp_avg in (
            ("kWh per m2", 100.0),
            ("kWh/m2", 100.0),
            ("m2 per person", 30.0),
            ("hectares per tree", 0.03),
            ("trees per metre", 1.0),
            ("m/s", 12.0),
            ("metres per second", 12.0),
        ):
            out_ok = run_plan_sql(
                Understanding((Part("AVG", ok_rate_m, "district", table="rates_r5"),), "decimal"),
                (), session=s_rt, shape=sn_rt,
            )
            # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
            assert out_ok.used_d4 is False and out_ok.fallback_reason == "unverified_unit_fact", exp_avg

        assert compile_plan(
            Understanding((Part("AVG", "trees per ()", "district", table="rates_r5"),), "decimal"),
            (), session=s_rt, shape=sn_rt,
        ) == (None, "unknown_measure_column")

        r_wi_bad = Understanding(
            (
                Part(
                    "CHANGE", "trees per hectare", "district", table="wide_inv", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_wi = bind_understanding(r_wi_bad, s_rt, [s_rt.tables[1]], LEXICON)
        assert compile_plan(r_wi_bad, b_wi, session=s_rt, shape=sn_rt) == (None, "ambiguous_wide_group")

        r_wi_ok = Understanding(
            (
                Part(
                    "CHANGE", "hectares per tree", "district", table="wide_inv", old="2019", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        out_wi_ok = run_plan_sql(r_wi_ok, b_wi, session=s_rt, shape=sn_rt)
        # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
        assert out_wi_ok.used_d4 is False and out_wi_ok.fallback_reason == "unverified_unit_fact"


def test_d42_r5_defect2_target_col_null_guards_in_count_distinct_which_and_list(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # 2.1 Real D3 `build_shape_notes` on `zones_int.csv` with undocumented `-1` in `tree_order`:
    list_cfg = PlanSqlConfig(allow_list_op=True)
    csv_zi = (
        b"zone_id,tree_order,area_m2\n"
        b"Z1,101,50.0\nZ2,101,60.0\n"
        b"Z3,202,80.0\nZ4,202,90.0\n"
        b"Z5,-1,500.0\n"
    )
    with _make_session_db(tmp_path / "r5_d2_zi", {"zones_int.csv": csv_zi}) as s_zi:
        sn_zi = build_shape_notes(s_zi, "tree_order area_m2 distinct", ("zones_int",))
        assert compile_plan(
            Understanding((Part("COUNT", "orders", "tree_order", table="zones_int"),), "count"),
            (), session=s_zi, shape=sn_zi,
        ) == (None, "undocumented_numeric_sentinel")
        assert compile_plan(
            Understanding((Part("MAX", "area_m2", "tree_order", table="zones_int"),), "text"),
            (), session=s_zi, shape=sn_zi,
        ) == (None, "unverified_unit_fact")  # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
        assert compile_plan(
            Understanding((Part("LIST", "tree_order", "zone_id", table="zones_int"),), "list"),
            (), session=s_zi, shape=sn_zi, cfg=list_cfg,
        ) == (None, "undocumented_numeric_sentinel")

        # Documented `-1` sentinel is excluded in COUNT(DISTINCT), which (GROUP BY), and LIST:
        tf_doc = _table_facts(
            table="zones_int",
            row_count=5,
            unique_key_cols=("zone_id",),
            many_to_one_keys=(SimpleNamespace(column="tree_order", distinct_count=3, verified=True),),
            null_markers=(
                {
                    "column": "tree_order", "sql_type": "INTEGER", "markers": ["-1"],
                    "documented_in_source": True, "verified": True,
                },
            ),
            units=({"column": "area_m2", "unit": "m²", "verified": True},),
        )
        out_cd = run_plan_sql(
            Understanding((Part("COUNT", "orders", "tree_order", table="zones_int"),), "count"),
            (), session=s_zi, shape=_shape((tf_doc,)),
        )
        assert out_cd.used_d4 is True and out_cd.execution is not None
        assert out_cd.execution.values["count"] == 2

        out_wh = run_plan_sql(
            Understanding((Part("MAX", "area_m2", "tree_order", table="zones_int"),), "text"),
            (), session=s_zi, shape=_shape((tf_doc,)),
        )
        assert out_wh.used_d4 is True and out_wh.execution is not None
        assert str(out_wh.execution.values["entity"]) == "202"

        out_ls = run_plan_sql(
            Understanding((Part("LIST", "tree_order", "zone_id", table="zones_int"),), "list"),
            (), session=s_zi, shape=_shape((tf_doc,)), cfg=list_cfg,
        )
        assert out_ls.used_d4 is True and out_ls.execution is not None
        assert [str(x) for x in out_ls.execution.values["items"]] == ["101", "202"]

        tf_clean_int = _table_facts(table="zones_int", row_count=5, unique_key_cols=("zone_id",))
        assert compile_plan(
            Understanding((Part("LIST", "tree_order", "zone_id", table="zones_int"),), "list"),
            (), session=s_zi, shape=_shape((tf_clean_int,)), cfg=list_cfg,
        )[0] is not None

    # 2.2 TEXT `null_markers` (`' ? '`) and whitespace-only `'   '` excluded in COUNT(DISTINCT), which, and LIST:
    db_tx = tmp_path / "r5_d2_txt.sqlite"
    with closing(sqlite3.connect(db_tx)) as conn, conn:
        conn.execute('CREATE TABLE "obs_grp" ("_row" INTEGER, "id" TEXT, "grp" TEXT, "score" REAL)')
        conn.executemany(
            'INSERT INTO "obs_grp" VALUES (?, ?, ?, ?)',
            [
                (1, "I1", "Oak", 10.0),
                (2, "I2", "Pine", 25.0),
                (3, "I3", " ? ", 500.0),
                (4, "I4", "   ", 400.0),
            ],
        )
    m_tx = TableMeta(
        name="obs_grp", original_name="obs_grp.csv", row_count=4,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("id", "TEXT", "id"),
            ColumnMeta("grp", "TEXT", "grp"),
            ColumnMeta("score", "REAL", "score"),
        ),
        locator_kind="row",
    )
    tf_tx = _table_facts(
        table="obs_grp",
        row_count=4,
        unique_key_cols=("grp",),
        many_to_one_keys=(SimpleNamespace(column="grp", distinct_count=4, verified=True),),
        null_markers=(
            {
                "column": "grp", "sql_type": "TEXT", "markers": ["?"],
                "documented_in_source": True, "verified": True,
            },
        ),
    )
    with SqlSession([("S1", SourceSql("STX", "obs_grp.csv", "csv", db_tx, (m_tx,)))]) as s_tx:
        out_tc = run_plan_sql(
            Understanding((Part("COUNT", "groups", "grp", table="obs_grp"),), "count"),
            (), session=s_tx, shape=_shape((tf_tx,)),
        )
        assert out_tc.used_d4 is True and out_tc.execution is not None
        assert out_tc.execution.values["count"] == 2

        out_tw = run_plan_sql(
            Understanding((Part("MAX", "score", "grp", table="obs_grp"),), "text"),
            (), session=s_tx, shape=_shape((tf_tx,)),
        )
        assert out_tw.used_d4 is True and out_tw.execution is not None
        assert out_tw.execution.values["entity"] == "Pine"

        out_tl = run_plan_sql(
            Understanding((Part("LIST", "grp", "id", table="obs_grp"),), "list"),
            (), session=s_tx, shape=_shape((tf_tx,)), cfg=list_cfg,
        )
        assert out_tl.used_d4 is True and out_tl.execution is not None
        assert list(out_tl.execution.values["items"]) == ["Oak", "Pine"]

        for bad_nm, exp_rsn in (
            ({"column": "grp", "sql_type": "TEXT", "markers": ["?"], "verified": False}, "unverified_null_markers"),
            (
                {"column": "grp", "sql_type": "TEXT", "markers": ["[c]"], "from_markers_table": True, "verified": True},
                "suppressed_markers",
            ),
        ):
            tf_bad = _table_facts(table="obs_grp", row_count=4, unique_key_cols=("id",), null_markers=(bad_nm,))
            assert compile_plan(
                Understanding((Part("LIST", "grp", "id", table="obs_grp"),), "list"),
                (), session=s_tx, shape=_shape((tf_bad,)), cfg=list_cfg,
            ) == (None, exp_rsn)


def test_d42_r5_defect3_trimmed_total_row_labels_in_exclude_pin_and_share(tmp_path) -> None:
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.shape_notes import build_shape_notes
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_ws = tmp_path / "r5_d3_ws.sqlite"
    with closing(sqlite3.connect(db_ws)) as conn, conn:
        conn.execute('CREATE TABLE "land_ws" ("_row" INTEGER, "sector" TEXT, "area" REAL)')
        conn.executemany(
            'INSERT INTO "land_ws" VALUES (?, ?, ?)',
            [
                (1, "Parks", 30.0),
                (2, "Forests", 70.0),
                (3, " Total ", 100.0),
            ],
        )
    m_ws = TableMeta(
        name="land_ws", original_name="land_ws.csv", row_count=3,
        columns=(
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("sector", "TEXT", "sector"),
            ColumnMeta("area", "REAL", "area"),
        ),
        locator_kind="row",
    )
    with SqlSession([("S1", SourceSql("SWS", "land_ws.csv", "csv", db_ws, (m_ws,)))]) as s_ws:
        sn_ws = build_shape_notes(s_ws, "total area share sector", ("land_ws",))
        assert sn_ws.tables[0].total_rows and sn_ws.tables[0].total_rows[0].values == ("Total",)

        # 3.1 `SUM` excludes `' Total '` via `TRIM("sector") != 'Total'` -> 100.0 (not 200.0):
        out_sum = run_plan_sql(
            Understanding((Part("SUM", "area", "sector", table="land_ws"),), "decimal"),
            (), session=s_ws, shape=sn_ws,
        )
        assert out_sum.used_d4 is True and out_sum.execution is not None
        assert out_sum.execution.values["value"] == pytest.approx(100.0)
        assert out_sum.execution.values["valid_rows"] == 2

        # 3.2 `VALUE("total area")` pins `' Total '` via `TRIM("sector") = 'Total'` -> 100.0:
        out_val = run_plan_sql(
            Understanding((Part("VALUE", "total area", "sector", table="land_ws"),), "decimal"),
            (), session=s_ws, shape=sn_ws,
        )
        assert out_val.used_d4 is True and out_val.execution is not None
        assert out_val.execution.values["value"] == pytest.approx(100.0)

        # 3.3 Single-part `SHARE` matches `' Total '` denominator -> 30.0%:
        r_sh = Understanding(
            (Part("SHARE", "area", "sector", table="land_ws", filters=(Filter("sector", "Parks"),)),),
            "percentage",
            decimals=1,
        )
        b_sh = bind_understanding(r_sh, s_ws, s_ws.tables, LEXICON)
        out_sh = run_plan_sql(r_sh, b_sh, session=s_ws, shape=sn_ws)
        assert out_sh.used_d4 is True and out_sh.execution is not None
        assert out_sh.execution.values["share_pct"] == pytest.approx(30.0)

        from types import SimpleNamespace

        tf_multi_tr = _table_facts(
            table="land_ws",
            row_count=3,
            unique_key_cols=("sector",),
            total_rows=(
                SimpleNamespace(column="sector", values=("Subtotal", "Total"), group_by="", verified_sum=True),
            ),
        )
        assert compile_plan(
            Understanding((Part("VALUE", "total area", "sector", table="land_ws"),), "decimal"),
            (), session=s_ws, shape=_shape((tf_multi_tr,)),
        ) == (None, "unverified_total_row")
        out_ms = run_plan_sql(
            Understanding((Part("SUM", "area", "sector", table="land_ws"),), "decimal"),
            (), session=s_ws, shape=_shape((tf_multi_tr,)),
        )
        assert out_ms.used_d4 is True and out_ms.execution is not None
        assert out_ms.execution.values["value"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Package D4-2 Round-5 Audit Counterexamples (Defects 1 through 3)
# ---------------------------------------------------------------------------


def test_d42_r6_defect1_milli_mega_case_in_raw_exact_stem_and_wide_groups(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes
    from packing.packingfixtures import xlsx

    # 1.1 `.xlsx` `"vol (mL)"` (`250 + 750 = 1000 mL -> 1e-6 ML`, NOT `1000.0 mL`!):
    wb_ml = xlsx({
        "samples": {
            1: ["id", "vol (mL)"],
            2: ["S1", 250.0],
            3: ["S2", 750.0],
        },
        "wide_ml": {
            1: ["id", "vol (mL) 2020", "vol (mL) 2022", "vol (mL) 2024"],
            2: ["S1", 250.0, 500.0, 1250.0],
            3: ["S2", 100.0, 200.0, 300.0],
        },
    })
    csv_unv_mm = (
        b"id,vol (mL),power (mW),energy (mWh),heat (mJ)\n"
        b"S1,250.0,100.0,50.0,20.0\n"
        b"S2,750.0,300.0,150.0,80.0\n"
    )
    csv_low_mw = b"id,power_mw\nS1,12.0\nS2,18.0\n"
    with _make_session_db(
        tmp_path / "r6_d1", {"lab.xlsx": wb_ml, "unv_mm.csv": csv_unv_mm, "low_mw.csv": csv_low_mw},
    ) as sess:
        sn = build_shape_notes(sess, "vol power energy heat 2020 2024", ("samples", "wide_ml", "unv_mm", "low_mw"))

        out_sum_ml = run_plan_sql(
            Understanding((Part("SUM", "vol (ML)", "id", table="samples"),), "decimal"),
            (), session=sess, shape=sn,
        )
        assert out_sum_ml.used_d4 is True and out_sum_ml.plan is not None and out_sum_ml.execution is not None
        assert out_sum_ml.plan.unit == "ML"
        assert out_sum_ml.execution.values["value"] == pytest.approx(1e-6)

        r_val_ml = Understanding(
            (Part("VALUE", "vol (ML)", "id", table="samples", filters=(Filter("id", "S1"),)),), "decimal",
        )
        b_s1 = bind_understanding(r_val_ml, sess, [sess.tables[0]], LEXICON)
        out_val_ml = run_plan_sql(r_val_ml, b_s1, session=sess, shape=sn)
        assert out_val_ml.used_d4 is True and out_val_ml.plan is not None and out_val_ml.execution is not None
        assert out_val_ml.plan.unit == "ML"
        assert out_val_ml.execution.values["value"] == pytest.approx(2.5e-7)

        # Stem/underscore `"vol_ML"` MUST NOT match `vol (mL)` unscaled:
        assert compile_plan(
            Understanding((Part("SUM", "vol_ML", "id", table="samples"),), "decimal"),
            (), session=sess, shape=sn,
        ) == (None, "unknown_measure_column")

        # Wide-year `"vol_ML"` MUST NOT match `vol (mL) 2020..2024` unscaled, while `"vol in ML"` scales by 1e-9:
        r_w_bad = Understanding(
            (
                Part(
                    "CHANGE", "vol_ML", "id", table="wide_ml", old="2020", new="2024",
                    filters=(Filter("id", "S1"),),
                ),
            ),
            "decimal",
        )
        b_w_s1 = bind_understanding(r_w_bad, sess, [sess.tables[1]], LEXICON)
        assert compile_plan(r_w_bad, b_w_s1, session=sess, shape=sn) == (None, "ambiguous_wide_group")

        r_w_ok = Understanding(
            (
                Part(
                    "CHANGE", "vol in ML", "id", table="wide_ml", old="2020", new="2024",
                    filters=(Filter("id", "S1"),),
                ),
            ),
            "decimal",
        )
        out_w_ok = run_plan_sql(r_w_ok, b_w_s1, session=sess, shape=sn)
        assert out_w_ok.used_d4 is True and out_w_ok.plan is not None and out_w_ok.execution is not None
        assert out_w_ok.plan.unit == "ML"
        assert out_w_ok.execution.values["abs_diff"] == pytest.approx(1e-6)

        # 1.2 CSV `units=()`: `vol (ML)`, `power (MW)`, `energy (MWh)`, `heat (MJ)` MUST fail closed!
        for mega_m in ("vol (ML)", "power (MW)", "energy (MWh)", "heat (MJ)"):
            assert compile_plan(
                Understanding((Part("SUM", mega_m, "id", table="unv_mm"),), "decimal"),
                (), session=sess, shape=sn,
            ) == (None, "unverified_unit_fact")

        # 1.3 Lowercase `power_mw`: `power_MW` and `power_mW` fail closed, exact `power_mw` succeeds:
        for clash_m in ("power_MW", "power_mW"):
            assert compile_plan(
                Understanding((Part("SUM", clash_m, "id", table="low_mw"),), "decimal"),
                (), session=sess, shape=sn,
            ) == (None, "unknown_measure_column")
        assert compile_plan(
            Understanding((Part("SUM", "power (MW)", "id", table="low_mw"),), "decimal"),
            (), session=sess, shape=sn,
        ) == (None, "unverified_unit_fact")
        out_pmw = run_plan_sql(
            Understanding((Part("SUM", "power_mw", "id", table="low_mw"),), "decimal"),
            (), session=sess, shape=sn,
        )
        # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
        assert out_pmw.used_d4 is False and out_pmw.fallback_reason == "unverified_unit_fact"


def test_d42_r6_defect2_total_row_hierarchical_subtotals_and_group_by_scope(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    # 2.1 Hierarchical `Subtotal` + `Total` (`len(tr.values) == 2`):
    csv_hier = (
        b"region,sector,area_size\n"
        b"North,Park A,10\nNorth,Park B,20\nNorth,Subtotal,30\nNorth,Park C,40\n"
        b"South,Park D,50\nAll,Total,120\n"
    )
    # 2.2 Whole-table `Total` carrying `region='North'` (`group_by == ''`):
    csv_gr = (
        b"region,sector,area_size\n"
        b"North,Park A,10\nNorth,Park B,5\nSouth,Park C,20\nNorth,Total,35\n"
    )
    # 2.3 Per-region `Total` (`group_by == 'region'`):
    csv_by_reg = (
        b"region,sector,area_size\n"
        b"North,Park A,10\nNorth,Park B,5\nNorth,Total,15\n"
        b"South,Park C,20\nSouth,Park D,30\nSouth,Total,50\n"
    )
    with _make_session_db(
        tmp_path / "r6_d2",
        {"parks_hier.csv": csv_hier, "parks_gr.csv": csv_gr, "parks_by_reg.csv": csv_by_reg},
    ) as sess:
        sn = build_shape_notes(sess, "total share area_size region sector", ("parks_hier", "parks_gr", "parks_by_reg"))

        # Hierarchical table: `VALUE("total area_size")` fails closed (`unverified_total_row`), `SUM` returns 70.0:
        r_h_val = Understanding(
            (Part("VALUE", "total area_size", "sector", table="parks_hier", filters=(Filter("region", "North"),)),),
            "decimal",
        )
        b_h = bind_understanding(r_h_val, sess, [sess.tables[0]], LEXICON)
        assert compile_plan(r_h_val, b_h, session=sess, shape=sn) == (None, "unverified_total_row")
        assert compile_plan(
            Understanding((Part("VALUE", "total area_size", "sector", table="parks_hier"),), "decimal"),
            (), session=sess, shape=sn,
        ) == (None, "unverified_total_row")

        r_h_sum = Understanding(
            (Part("SUM", "area_size", "sector", table="parks_hier", filters=(Filter("region", "North"),)),),
            "decimal",
        )
        out_h_sum = run_plan_sql(r_h_sum, b_h, session=sess, shape=sn)
        assert out_h_sum.used_d4 is True and out_h_sum.execution is not None
        assert out_h_sum.execution.values["value"] == pytest.approx(70.0)

        # Whole-table `Total` (`group_by == ''`): sliced `VALUE("total ...")` and sliced `SHARE` MUST fail closed!
        r_gr_val = Understanding(
            (Part("VALUE", "total area_size", "sector", table="parks_gr", filters=(Filter("region", "North"),)),),
            "decimal",
        )
        b_gr = bind_understanding(r_gr_val, sess, [sess.tables[1]], LEXICON)
        assert compile_plan(r_gr_val, b_gr, session=sess, shape=sn) == (None, "unverified_total_row")

        assert compile_plan(
            Understanding(
                (
                    Part(
                        "VALUE", "total area_size", "sector", table="parks_gr",
                        filters=(Filter("area_size", "5", comparator=">"),),
                    ),
                ),
                "decimal",
            ),
            (Binding(1, 1, (Reading("parks_gr", "area_size"),)),), session=sess, shape=sn,
        ) == (None, "unverified_total_row")

        out_gr_all = run_plan_sql(
            Understanding((Part("VALUE", "total area_size", "sector", table="parks_gr"),), "decimal"),
            (), session=sess, shape=sn,
        )
        assert out_gr_all.used_d4 is True and out_gr_all.execution is not None
        assert out_gr_all.execution.values["value"] == pytest.approx(35.0)

        r_gr_sh_bad = Understanding(
            (
                Part(
                    "SHARE", "area_size", "sector", table="parks_gr",
                    filters=(Filter("region", "North"), Filter("sector", "Park A")),
                ),
            ),
            "percentage",
        )
        b_gr_sh_bad = bind_understanding(r_gr_sh_bad, sess, [sess.tables[1]], LEXICON)
        assert compile_plan(r_gr_sh_bad, b_gr_sh_bad, session=sess, shape=sn) == (None, "unverified_total_row")

        r_gr_sh_ok = Understanding(
            (Part("SHARE", "area_size", "sector", table="parks_gr", filters=(Filter("sector", "Park A"),)),),
            "percentage",
        )
        b_gr_sh_ok = bind_understanding(r_gr_sh_ok, sess, [sess.tables[1]], LEXICON)
        out_gr_sh = run_plan_sql(r_gr_sh_ok, b_gr_sh_ok, session=sess, shape=sn)
        assert out_gr_sh.used_d4 is True and out_gr_sh.execution is not None
        assert out_gr_sh.execution.values["share_pct"] == pytest.approx(10.0 * 100.0 / 35.0)

        # Per-region `Total` (`group_by == 'region'`): `SHARE` with `region='North'` -> 10/15, without `region` fails!
        r_br_ok = Understanding(
            (
                Part(
                    "SHARE", "area_size", "sector", table="parks_by_reg",
                    filters=(Filter("region", "North"), Filter("sector", "Park A")),
                ),
            ),
            "percentage",
        )
        b_br_ok = bind_understanding(r_br_ok, sess, [sess.tables[2]], LEXICON)
        out_br_ok = run_plan_sql(r_br_ok, b_br_ok, session=sess, shape=sn)
        assert out_br_ok.used_d4 is True and out_br_ok.execution is not None
        assert out_br_ok.execution.values["share_pct"] == pytest.approx(10.0 * 100.0 / 15.0)

        r_br_bad = Understanding(
            (Part("SHARE", "area_size", "sector", table="parks_by_reg", filters=(Filter("sector", "Park A"),)),),
            "percentage",
        )
        b_br_bad = bind_understanding(r_br_bad, sess, [sess.tables[2]], LEXICON)
        assert compile_plan(r_br_bad, b_br_bad, session=sess, shape=sn) == (None, "unverified_total_row")


def test_d42_r6_defect3_multipart_wide_year_indicator_branch_and_zero_asserts(tmp_path) -> None:
    import ast
    from pathlib import Path
    import genai_skopje.sql.plan_sql as plan_sql_mod
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    csv_ind_wide = (
        b"district,metric,2019,2020,2024\n"
        b"Centar,Rainfall,100.0,110.0,140.0\n"
        b"Karposh,Rainfall,80.0,90.0,120.0\n"
    )
    with _make_session_db(tmp_path / "r6_d3", {"clim.csv": csv_ind_wide}) as sess:
        sn = build_shape_notes(sess, "rainfall 2019 2024", ("clim",))
        r_cmp = Understanding(
            (
                Part(
                    "VALUE", "rainfall", "district", table="clim",
                    filters=(Filter("district", "Centar"), Filter("metric", "Rainfall"), Filter("year", "2024")),
                ),
                Part(
                    "VALUE", "rainfall", "district", table="clim",
                    filters=(Filter("district", "Karposh"), Filter("metric", "Rainfall"), Filter("year", "2024")),
                ),
                Part("COMPARE", "rainfall", "district", compare=Compare("#1", ">", "#2"), depends_on=(1, 2)),
            ),
            "yes_no",
        )
        b_cmp = bind_understanding(r_cmp, sess, sess.tables, LEXICON)
        out_cmp = run_plan_sql(r_cmp, b_cmp, session=sess, shape=sn)
        assert out_cmp.used_d4 is True and out_cmp.execution is not None
        assert out_cmp.execution.values["verdict"] is True

        r_pair = Understanding((r_cmp.parts[0], r_cmp.parts[1]), "decimal")
        out_pair = run_plan_sql(r_pair, b_cmp, session=sess, shape=sn)
        assert out_pair.used_d4 is True and out_pair.execution is not None
        assert out_pair.execution.values["val_1"] == pytest.approx(140.0)
        assert out_pair.execution.values["val_2"] == pytest.approx(120.0)

    plan_tree = ast.parse(Path(plan_sql_mod.__file__).read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(plan_tree) if isinstance(n, ast.Assert)]


# ---------------------------------------------------------------------------
# Package D4-2 Round-6 Audit Counterexamples (Defects 1 through 3)
# ---------------------------------------------------------------------------


def test_d42_r7_defect1_single_part_share_validates_part_and_whole(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    csv_land = (
        b"sector,area\n"
        b"Parks,30\nForests,50\nGardens,20\nTotal,100\n"
    )
    csv_cols = (
        b"park_id,trees_m2,grass_m2,paved_m2,tot_m2\n"
        b"P1,40.0,20.0,40.0,100.0\n"
        b"P2,10.0,30.0,60.0,100.0\n"
    )
    with _make_session_db(
        tmp_path / "r7_d1", {"land.csv": csv_land, "park_areas.csv": csv_cols},
    ) as sess:
        sn = build_shape_notes(sess, "share area sector trees_m2 tot_m2", ("land", "park_areas"))

        # 1.1 Total-row table: subset `whole` or mismatched `part` MUST fail closed (`ambiguous_share_denominator`):
        for bad_part, bad_whole in (
            ("Parks", "Parks and Forests"),
            ("Parks", "Parks"),
            ("Forests", "Total"),
            ("---", "Total"),
            ("Parks", "---"),
        ):
            r_bad_tr = Understanding(
                (
                    Part(
                        "SHARE", "area", "sector", table="land",
                        filters=(Filter("sector", "Parks"),),
                        part=bad_part, whole=bad_whole,
                    ),
                ),
                "percentage",
            )
            b_tr = bind_understanding(r_bad_tr, sess, [sess.tables[0]], LEXICON)
            assert compile_plan(r_bad_tr, b_tr, session=sess, shape=sn) == (None, "ambiguous_share_denominator")

        for ok_part, ok_whole in (
            ("", ""),
            ("Parks", "Total"),
            ("Parks area", "all sectors"),
        ):
            r_ok_tr = Understanding(
                (
                    Part(
                        "SHARE", "area", "sector", table="land",
                        filters=(Filter("sector", "Parks"),),
                        part=ok_part, whole=ok_whole,
                    ),
                ),
                "percentage",
            )
            b_ok_tr = bind_understanding(r_ok_tr, sess, [sess.tables[0]], LEXICON)
            out_ok_tr = run_plan_sql(r_ok_tr, b_ok_tr, session=sess, shape=sn)
            assert out_ok_tr.used_d4 is True and out_ok_tr.execution is not None
            assert out_ok_tr.execution.values["share_pct"] == pytest.approx(30.0)

        # 1.2 Total-column table: subset `whole` (`trees_m2 and grass_m2`) or mismatched `part` MUST fail closed:
        for bad_tc_part, bad_tc_whole in (
            ("trees_m2", "trees_m2 and grass_m2"),
            ("trees_m2", "vegetated_m2"),
            ("grass_m2", "tot_m2"),
            ("---", "tot_m2"),
            ("trees_m2", "---"),
        ):
            r_bad_tc = Understanding(
                (
                    Part(
                        "SHARE", "trees_m2", "park_id", table="park_areas",
                        filters=(Filter("park_id", "P1"),),
                        part=bad_tc_part, whole=bad_tc_whole,
                    ),
                ),
                "percentage",
            )
            b_tc = bind_understanding(r_bad_tc, sess, [sess.tables[1]], LEXICON)
            assert compile_plan(r_bad_tc, b_tc, session=sess, shape=sn) == (None, "ambiguous_share_denominator")

        for ok_tc_part, ok_tc_whole in (
            ("", ""),
            ("trees_m2", "tot_m2"),
            ("trees_m2", "total park_areas"),
        ):
            r_ok_tc = Understanding(
                (
                    Part(
                        "SHARE", "trees_m2", "park_id", table="park_areas",
                        filters=(Filter("park_id", "P1"),),
                        part=ok_tc_part, whole=ok_tc_whole,
                    ),
                ),
                "percentage",
            )
            b_ok_tc = bind_understanding(r_ok_tc, sess, [sess.tables[1]], LEXICON)
            out_ok_tc = run_plan_sql(r_ok_tc, b_ok_tc, session=sess, shape=sn)
            # Review of ctdd/d4-3: a unit in a column's name without a verified D3 unit fact goes back to the agent.
            assert out_ok_tc.used_d4 is False and out_ok_tc.fallback_reason == "unverified_unit_fact"


def test_d42_r7_defect2_multipart_operand_refs_and_terminal_part_units(tmp_path) -> None:
    import json
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    csv_yr = (
        b"yr,sector,val\n"
        b"2019,Parks,100.0\n2024,Parks,200.0\n"
        b"2024,Total,500.0\n"
    )
    gj_zones = json.dumps({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"zone_id": "Z1", "yr": "2019"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[21.42, 41.99], [21.43, 41.99], [21.43, 42.00], [21.42, 42.00], [21.42, 41.99]]],
                },
            },
            {
                "type": "Feature",
                "properties": {"zone_id": "Z2", "yr": "2024"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[21.42, 41.99], [21.44, 41.99], [21.44, 42.00], [21.42, 42.00], [21.42, 41.99]]],
                },
            },
        ],
    }).encode("utf-8")

    with _make_session_db(
        tmp_path / "r7_d2", {"yr_panel.csv": csv_yr, "zones.geojson": gj_zones},
    ) as sess:
        sn = build_shape_notes(sess, "val geom_area_m2 2019 2024", ("yr_panel", "zones"))

        # 2.1 Part 1 = 2024 (200.0), Part 2 = 2019 (100.0): `old="2019", new="2024"` MUST NOT guess (1, 2) = -50%!
        p_2024 = Part(
            "VALUE", "val", "sector", table="yr_panel",
            filters=(Filter("yr", "2024"), Filter("sector", "Parks")),
        )
        p_2019 = Part(
            "VALUE", "val", "sector", table="yr_panel",
            filters=(Filter("yr", "2019"), Filter("sector", "Parks")),
        )
        r_chg_unres = Understanding(
            (p_2024, p_2019, Part("CHANGE", "val", "sector", old="2019", new="2024", depends_on=(1, 2))),
            "percentage",
        )
        b_chg = bind_understanding(r_chg_unres, sess, [sess.tables[0]], LEXICON)
        assert compile_plan(r_chg_unres, b_chg, session=sess, shape=sn) == (None, "unresolved_multipart_operands")

        r_chg_rev = Understanding(
            (p_2024, p_2019, Part("CHANGE", "val", "sector", old="part 2", new="Part 1", depends_on=(1, 2))),
            "percentage",
        )
        out_chg_rev = run_plan_sql(r_chg_rev, b_chg, session=sess, shape=sn)
        assert out_chg_rev.used_d4 is True and out_chg_rev.execution is not None
        assert out_chg_rev.execution.values["pct_diff"] == pytest.approx(100.0)

        # Reversed `SHARE`: Part 1 = Total (500), Part 2 = Parks (200); `(part 2)/(part 1)` = 40%:
        p_tot = Part(
            "VALUE", "val", "sector", table="yr_panel",
            filters=(Filter("yr", "2024"), Filter("sector", "Total")),
        )
        r_sh_unres = Understanding(
            (p_tot, p_2024, Part("SHARE", "val", "sector", part="Parks", whole="Total", depends_on=(1, 2))),
            "percentage",
        )
        b_sh = bind_understanding(r_sh_unres, sess, [sess.tables[0]], LEXICON)
        assert compile_plan(r_sh_unres, b_sh, session=sess, shape=sn) == (None, "unresolved_multipart_operands")

        r_sh_rev = Understanding(
            (p_tot, p_2024, Part("SHARE", "val", "sector", part="(part 2)", whole="(part 1)", depends_on=(1, 2))),
            "percentage",
        )
        out_sh_rev = run_plan_sql(r_sh_rev, b_sh, session=sess, shape=sn)
        assert out_sh_rev.used_d4 is True and out_sh_rev.execution is not None
        assert out_sh_rev.execution.values["share_pct"] == pytest.approx(40.0)

        assert compile_plan(
            Understanding(
                (p_tot, p_2024, Part("SHARE", "share in kg", "sector", part="2", whole="1", depends_on=(1, 2))),
                "percentage",
            ),
            b_sh, session=sess, shape=sn,
        ) == (None, "unit_mismatch")

        # 2.2 Terminal `last` unit conversion & fail-closed validation on 3-part `CHANGE` and `COMPARE`:
        pz_19 = Part("SUM", "geom_area_m2", "zone_id", table="zones", filters=(Filter("yr", "2019"),))
        pz_24 = Part("SUM", "geom_area_m2", "zone_id", table="zones", filters=(Filter("yr", "2024"),))
        r_z_ha = Understanding(
            (pz_19, pz_24, Part("CHANGE", "area in ha", "zone_id", old="(1)", new="(2)", depends_on=(1, 2))),
            "decimal",
        )
        b_z = bind_understanding(r_z_ha, sess, [sess.tables[1]], LEXICON)
        out_z_ha = run_plan_sql(r_z_ha, b_z, session=sess, shape=sn)
        r_z_m2 = Understanding(
            (pz_19, pz_24, Part("CHANGE", "area", "zone_id", old="(1)", new="(2)", depends_on=(1, 2))),
            "decimal",
        )
        out_z_m2 = run_plan_sql(r_z_m2, b_z, session=sess, shape=sn)
        assert out_z_ha.used_d4 is True and out_z_ha.plan is not None and out_z_ha.execution is not None
        assert out_z_m2.used_d4 is True and out_z_m2.execution is not None
        assert out_z_ha.plan.unit == "ha"
        assert out_z_m2.execution.values["abs_diff"] == pytest.approx(out_z_ha.execution.values["abs_diff"] * 10000.0)

        out_z_pct = run_plan_sql(
            Understanding(
                (pz_19, pz_24, Part("CHANGE", "change in percent", "zone_id", old="(1)", new="(2)", depends_on=(1, 2))),
                "percentage",
            ),
            b_z, session=sess, shape=sn,
        )
        assert out_z_pct.used_d4 is True and out_z_pct.plan is not None and out_z_pct.plan.unit == "m²"

        assert compile_plan(
            Understanding(
                (pz_19, pz_24, Part("CHANGE", "area in kg", "zone_id", old="(1)", new="(2)", depends_on=(1, 2))),
                "decimal",
            ),
            b_z, session=sess, shape=sn,
        ) == (None, "unit_mismatch")

        # Unverified CSV `yr_panel` (`units=()`): 3-part `CHANGE` or `COMPARE` requesting `"in ha"` fails closed!
        assert compile_plan(
            Understanding(
                (p_2019, p_2024, Part("CHANGE", "val in ha", "sector", old="1", new="2", depends_on=(1, 2))),
                "decimal",
            ),
            b_chg, session=sess, shape=sn,
        ) == (None, "unverified_unit_fact")
        assert compile_plan(
            Understanding(
                (
                    p_2019, p_2024,
                    Part("COMPARE", "val in ha", "sector", compare=Compare("(1)", "<", "(2)"), depends_on=(1, 2)),
                ),
                "yes_no",
            ),
            b_chg, session=sess, shape=sn,
        ) == (None, "unverified_unit_fact")

        # `COMPARE` with `last.measure = "area in ha"` converts `m² -> ha` (and `"in kg"` fails closed):
        out_cmp_ha = run_plan_sql(
            Understanding(
                (
                    pz_19, pz_24,
                    Part("COMPARE", "area in ha", "zone_id", compare=Compare("(2)", ">", "(1)"), depends_on=(1, 2)),
                ),
                "yes_no",
            ),
            b_z, session=sess, shape=sn,
        )
        assert out_cmp_ha.used_d4 is True and out_cmp_ha.plan is not None and out_cmp_ha.execution is not None
        assert out_cmp_ha.plan.unit == "ha"
        assert out_cmp_ha.execution.values["diff"] == pytest.approx(out_z_ha.execution.values["abs_diff"])
        assert compile_plan(
            Understanding(
                (
                    pz_19, pz_24,
                    Part("COMPARE", "area in kg", "zone_id", compare=Compare("(2)", ">", "(1)"), depends_on=(1, 2)),
                ),
                "yes_no",
            ),
            b_z, session=sess, shape=sn,
        ) == (None, "unit_mismatch")


def test_d42_r7_defect3_single_change_rejects_competing_unpinned_temporal_columns(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    # 3.1 Verified `issued_date` + unverified/ambiguous `closed_date` -> `ambiguous_change_period_column`:
    csv_permits = (
        b"permit_id,issued_date,closed_date,fee\n"
        b"P1,2020-01-10,1/2/2020,100.0\n"
        b"P2,2024-01-10,3/4/2024,150.0\n"
    )
    # 3.2 Unpinned `built_year` (`INTEGER`) + `inspected_date` (`ISO_DATE`):
    csv_insp = (
        b"bldg_id,built_year,inspected_date,score\n"
        b"B1,1995,2020-05-01,80.0\n"
        b"B2,1995,2024-05-01,92.0\n"
        b"B3,2005,2024-05-01,88.0\n"
    )
    # 3.3 Split `year,month,day` + `issued_date`:
    csv_split = (
        b"rec_id,year,month,day,issued_date,amount\n"
        b"R1,2019,3,1,2020-01-10,40.0\n"
        b"R2,2023,6,2,2024-01-10,60.0\n"
    )
    # 3.4 Pure time-of-day `obs_time` (`HMS_TIME`) alongside `obs_date` (`ISO_DATE`) is NOT a competing calendar column:
    csv_obs_dt = (
        b"station,obs_date,obs_time,temp\n"
        b"S1,2020-05-01,08:00:00,15.0\n"
        b"S1,2024-05-01,08:00:00,18.0\n"
    )
    with _make_session_db(
        tmp_path / "r7_d3",
        {
            "permits.csv": csv_permits,
            "insp.csv": csv_insp,
            "split_dt.csv": csv_split,
            "obs_dt.csv": csv_obs_dt,
        },
    ) as sess:
        sn = build_shape_notes(
            sess, "fee score amount temp 2020 2024", ("permits", "insp", "split_dt", "obs_dt"),
        )
        assert compile_plan(
            Understanding(
                (Part("CHANGE", "fee", "permit_id", table="permits", old="2020-01-10", new="2024-01-10"),),
                "decimal",
            ),
            (), session=sess, shape=sn,
        ) == (None, "ambiguous_change_period_column")

        assert compile_plan(
            Understanding(
                (Part("CHANGE", "score", "bldg_id", table="insp", old="2020", new="2024"),),
                "decimal",
            ),
            (), session=sess, shape=sn,
        ) == (None, "ambiguous_change_period_column")

        # Pinning `built_year = 1995` leaves `inspected_date` as the sole unpinned temporal column -> succeeds!
        r_insp_pin = Understanding(
            (
                Part(
                    "CHANGE", "score", "bldg_id", table="insp", old="2020-05-01", new="2024-05-01",
                    filters=(Filter("built_year", "1995"),),
                ),
            ),
            "decimal",
        )
        b_insp_pin = bind_understanding(r_insp_pin, sess, [sess.tables[1]], LEXICON)
        out_insp_pin = run_plan_sql(r_insp_pin, b_insp_pin, session=sess, shape=sn)
        assert out_insp_pin.used_d4 is True and out_insp_pin.execution is not None
        assert out_insp_pin.execution.values["abs_diff"] == pytest.approx(12.0)

        assert compile_plan(
            Understanding(
                (Part("CHANGE", "amount", "rec_id", table="split_dt", old="2020-01-10", new="2024-01-10"),),
                "decimal",
            ),
            (), session=sess, shape=sn,
        ) == (None, "ambiguous_change_period_column")

        r_obs_ok = Understanding(
            (
                Part(
                    "CHANGE", "temp", "station", table="obs_dt", old="2020-05-01", new="2024-05-01",
                    filters=(Filter("station", "S1"),),
                ),
            ),
            "decimal",
        )
        b_obs_ok = bind_understanding(r_obs_ok, sess, [sess.tables[3]], LEXICON)
        out_obs_ok = run_plan_sql(r_obs_ok, b_obs_ok, session=sess, shape=sn)
        assert out_obs_ok.used_d4 is True and out_obs_ok.execution is not None
        assert out_obs_ok.execution.values["abs_diff"] == pytest.approx(3.0)


def test_d42_r8_defect1_pinned_iso_companion_does_not_block_change_period_column(tmp_path) -> None:
    from genai_skopje.sql.binding import bind_understanding
    from genai_skopje.sql.shape_notes import build_shape_notes

    csv_iso_panel = (
        b"district,opened_date,inspection_year,fee\n"
        b"Centar,13/2/2008,2020,100.0\n"
        b"Centar,13/2/2008,2024,160.0\n"
        b"Karposh,13/2/2008,2020,80.0\n"
        b"Karposh,13/2/2008,2024,95.0\n"
        b"Aerodrom,20/2/2008,2020,70.0\n"
        b"Aerodrom,20/2/2008,2024,85.0\n"
    )
    with _make_session_db(tmp_path / "r8_d1", {"permits_iso.csv": csv_iso_panel}) as sess:
        sn = build_shape_notes(sess, "fee opened_date inspection_year 2020 2024", ("permits_iso",))

        # Unpinned `opened_date` + `inspection_year` fails closed (`ambiguous_change_period_column`):
        r_unpin = Understanding(
            (
                Part(
                    "CHANGE", "fee", "district", table="permits_iso", old="2020", new="2024",
                    filters=(Filter("district", "Centar"),),
                ),
            ),
            "decimal",
        )
        b_unpin = bind_understanding(r_unpin, sess, sess.tables, LEXICON)
        assert compile_plan(r_unpin, b_unpin, session=sess, shape=sn) == (None, "ambiguous_change_period_column")

        # Pinning `opened_date` via Period (`bind_understanding` -> `opened_date_iso`) marks `opened_date` pinned too!
        r_pin_iso = Understanding(
            (
                Part(
                    "CHANGE", "fee", "district", table="permits_iso", old="2020", new="2024",
                    filters=(
                        Filter("district", "Centar"),
                        Filter("opened_date", period=Period("2008-02-13", "2008-02-13")),
                    ),
                ),
            ),
            "decimal",
        )
        b_pin_iso = bind_understanding(r_pin_iso, sess, sess.tables, LEXICON)
        assert b_pin_iso[1].readings[0].column == "opened_date_iso"
        out_pin = run_plan_sql(r_pin_iso, b_pin_iso, session=sess, shape=sn)
        assert out_pin.used_d4 is True and out_pin.execution is not None
        assert out_pin.execution.values["abs_diff"] == pytest.approx(60.0)
