"""Package E3 on the SQL route (29.11.2026): a share of 100 % or 0 % from a query over one table with a WHERE gets the
numerator and the denominator counted by the program, as a fact for the model. Invented sources and questions; the
model is the fake server."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.budget import check_run_log
from genai_skopje.config import ConfigError
from genai_skopje.dataset import Question, Source
from genai_skopje.model.server import ModelServer
from genai_skopje.sql.agent import _share_counts
from genai_skopje.sql.engine import SqlSession
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

PERMITS = b"permit,district,issued,area\nP1,Centar,13/2/2008,120\nP2,Aerodrom,1/3/2008,80\nP3,Centar,25/12/2009,40\n"
SHARE = "What percentage of the permits is in Centar?"
FULL = "SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits WHERE district = 'Centar'"
NOTE = "NOTE (share_fix)"
FACT = "NOTE (share_fix): numerator 2 of 3 rows; share = 66.67 %"


def _write_source(data_dir: Path, raw: bytes) -> Source:
    full = data_dir / "sources" / "permits.csv"
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source("S_PM", "sources/permits.csv", "test", "permits.csv", "pub", "CC0", len(raw),
                  hashlib.sha256(raw).hexdigest())


def _sql(payload: dict) -> object:
    return chat(json.dumps(payload, ensure_ascii=False))


def _run(tmp_path: Path, fake: FakeServer, text: str, query: str, answer: str, raw: bytes = PERMITS,
         **answering: object) -> tuple[dict, dict, list[str]]:
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    source = _write_source(data_dir, raw)
    ready(fake, _sql({"action": "sql", "query": query}), _sql({"action": "answer", "text": answer}),
          _sql({"action": "answer", "text": answer}))
    settings = run_settings(fake.url, agent=True, sql_agent=True, sql_think=False, **answering)
    question = Question("q1", "c1", "permits", text, "", ("S_PM",))
    inputs = RunInputs(data_dir, tmp_path / "cache", {"S_PM": source}, settings, load_prompts(), "a" * 40, "gpu", "p")
    code = run_questions([question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                         out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None)
    assert code == 0
    assert check_run_log(out_dir / "run.jsonl") == []
    preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
    lines = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    answer_line = next(entry for entry in lines if entry["type"] == "answer")
    prompts = [body["messages"][1]["content"] for body in fake.bodies("/api/chat")]
    return preds["q1"], answer_line, prompts


def test_the_switch_is_on_by_default_and_true_or_false(tmp_path: Path) -> None:
    assert load_answering_settings().sql_share_denominator_fix is True
    local = tmp_path / "config.local.toml"
    local.write_text("[answering]\nsql_share_denominator_fix = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"\[answering\] sql_share_denominator_fix must be true or false"):
        load_answering_settings(local)


def test_a_share_of_100_gets_the_counts_of_the_program(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, SHARE, FULL, "66.67 % of the permits are in Centar.")

    assert FACT in prompts[1]
    assert line["counters"]["sql_share_fixes"] == 1
    # The model gives the answer; the number of the fact is a number from SQL, so it is not sent back.
    assert "number_not_from_sql" not in line["counters"]["answer_check_rejects"]
    assert pred["answer"] == "66.67 % of the permits are in Centar."


def test_the_where_ends_before_order_by_and_limit(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, SHARE, f"{FULL} ORDER BY 1 LIMIT 1", "66.67 %.")

    assert FACT in prompts[1]


def test_a_share_of_0_gets_the_counts_too(tmp_path: Path, fake: FakeServer) -> None:
    # Review of 29.11.2026: the condition of CASE is not in WHERE, so WHERE is the frame; the division is integer.
    _, line, prompts = _run(tmp_path, fake, "What share of the permits in Centar have an area above 100?",
                            "SELECT SUM(CASE WHEN area > 100 THEN 1 ELSE 0 END) / COUNT(*) AS share FROM permits "
                            "WHERE district = 'Centar'", "50.00 %.")

    assert "NOTE (share_fix): numerator 1 of 2 rows; share = 50.00 %" in prompts[1]
    assert line["counters"]["sql_share_fixes"] == 1


def test_the_decimals_are_a_setting(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, SHARE, FULL, "66.7 %.", answer_default_decimals=1)

    assert "share = 66.7 %" in prompts[1]


@pytest.mark.parametrize("query", [
    "SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits",
    "SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits p JOIN permits q ON p.permit = q.permit "
    "WHERE p.district = 'Centar'",
    "SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits p, permits q WHERE p.permit = q.permit "
    "AND p.district = 'Centar'",
    "SELECT COUNT(*) * 100.0 / (SELECT COUNT(*) FROM permits WHERE district = 'Centar') AS pct FROM permits "
    "WHERE district = 'Centar'",
    "SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits WHERE district = 'Centar' GROUP BY district",
    # The share really is 100 %: every permit has an area.
    "SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits WHERE area > 0",
])
def test_no_fact_outside_one_table_with_a_where_or_for_a_true_100(tmp_path: Path, fake: FakeServer,
                                                                  query: str) -> None:
    _, line, prompts = _run(tmp_path, fake, SHARE, query, "100 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_no_fact_without_a_share_question(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, "How large is the area of the permits in Centar?", FULL, "100 m².")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_no_fact_when_a_count_fails(tmp_path: Path, fake: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SqlSession, "count_rows", lambda self, source, where="": None)
    _, line, prompts = _run(tmp_path, fake, SHARE, FULL, "100 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_guard_without_the_switch_nothing_is_counted(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with sql_share_denominator_fix = false the result is shown as before and no counter is written.
    _, line, prompts = _run(tmp_path, fake, SHARE, FULL, "100 %.", sql_share_denominator_fix=False)

    assert NOTE not in prompts[1] and "sql_share_fixes" not in line["counters"]


# The change of the plan approved on 29.11.2026: the conditions of WHERE that the numerator repeats are the condition of
# the share; the others are its frame, and the denominator keeps them.

def test_the_frame_of_the_share_stays_in_the_denominator(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, "What percentage of the permits in Centar have an area above 100?",
                            "SELECT SUM(CASE WHEN area > 100 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS pct "
                            "FROM permits WHERE district = 'Centar' AND area > 100", "50.00 %.")

    assert "NOTE (share_fix): numerator 1 of 2 rows; share = 50.00 %" in prompts[1]
    assert line["counters"]["sql_share_fixes"] == 1


def test_the_frame_stays_with_a_filter_of_the_numerator(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, "What percentage of the permits in Centar have an area above 100?",
                         "SELECT COUNT(*) FILTER (WHERE area > 100) * 100.0 / COUNT(*) AS pct "
                         "FROM permits WHERE (district = 'Centar') AND area  >  100", "50.00 %.")

    assert "NOTE (share_fix): numerator 1 of 2 rows; share = 50.00 %" in prompts[1]


def test_guard_one_condition_in_the_numerator_counts_the_whole_table(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: one condition, repeated in the numerator, gives the denominator without WHERE, as before.
    _, _, prompts = _run(tmp_path, fake, SHARE,
                         "SELECT SUM(CASE WHEN district = 'Centar' THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS pct "
                         "FROM permits WHERE district = 'Centar'", "66.67 %.")

    assert FACT in prompts[1]


def test_guard_between_is_one_condition(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: the AND of BETWEEN does not split the condition.
    _, _, prompts = _run(tmp_path, fake, SHARE, "SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits "
                         "WHERE area BETWEEN 100 AND 130", "33.33 %.")

    assert "NOTE (share_fix): numerator 1 of 3 rows; share = 33.33 %" in prompts[1]


@pytest.mark.parametrize("where", ["district = 'Centar' AND area > 100", "district = 'Centar' OR area > 100"])
def test_no_fact_for_more_conditions_none_in_the_numerator_or_an_or(tmp_path: Path, fake: FakeServer,
                                                                   where: str) -> None:
    _, line, prompts = _run(tmp_path, fake, SHARE,
                            f"SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits WHERE {where}", "100 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


# Review of 29.11.2026: a condition of the numerator that WHERE does not hold makes WHERE the frame; the conditions of
# the denominator are never the numerator's; and only a count of rows over a count of rows is a share.

FRAME_Q = "What percentage of the permits in Centar have an area above 500?"


def test_a_real_0_with_a_condition_outside_where_gets_no_fact(tmp_path: Path, fake: FakeServer) -> None:
    # The narrowing of 29.11.2026: a 0 % from real arithmetic is none of the three forms.
    _, line, prompts = _run(tmp_path, fake, FRAME_Q, "SELECT SUM(CASE WHEN area > 500 THEN 1 ELSE 0 END) * 100.0 / "
                            "COUNT(*) AS pct FROM permits WHERE district = 'Centar'", "0.00 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_a_true_100_with_the_frame_in_where_gets_no_fact(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, FRAME_Q, "SELECT SUM(CASE WHEN area > 10 THEN 1 ELSE 0 END) * 100.0 / "
                            "COUNT(*) AS pct FROM permits WHERE district = 'Centar'", "100 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


@pytest.mark.parametrize("query", [
    # The condition of the denominator's CASE is not the numerator's.
    "SELECT COUNT(*) * 100.0 / SUM(CASE WHEN area > 100 THEN 1 ELSE 0 END) AS pct FROM permits "
    "WHERE district = 'Centar' AND area > 100",
    # A denominator's CASE that WHERE does not hold (no fact before the review either: a guard among the others).
    "SELECT COUNT(*) * 100.0 / SUM(CASE WHEN area > 50 THEN 1 ELSE 0 END) AS pct FROM permits "
    "WHERE district = 'Centar' AND area > 100",
    "SELECT SUM(area) * 100.0 / SUM(area) AS pct FROM permits WHERE district = 'Centar'",
    "SELECT COUNT(DISTINCT permit) * 100.0 / COUNT(DISTINCT permit) AS pct FROM permits WHERE district = 'Centar'",
    "SELECT COUNT(area) * 100.0 / COUNT(area) AS pct FROM permits WHERE district = 'Centar'",
    "SELECT 100 AS pct FROM permits WHERE district = 'Centar' LIMIT 1",
    "SELECT COUNT(*) / 3 AS share FROM permits WHERE district = 'Centar'",
])
def test_no_fact_unless_rows_over_rows(tmp_path: Path, fake: FakeServer, query: str) -> None:
    _, line, prompts = _run(tmp_path, fake, SHARE, query, "100 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_an_average_of_a_case_gets_no_fact(tmp_path: Path, fake: FakeServer) -> None:
    # The narrowing of 29.11.2026: AVG(CASE ...) is none of the three forms.
    _, line, prompts = _run(tmp_path, fake, "What percentage of the permits in Centar have an area above 100?",
                            "SELECT AVG(CASE WHEN area > 100 THEN 1 ELSE 0 END) * 100 AS pct FROM permits "
                            "WHERE district = 'Centar' AND area > 100", "50.00 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_a_second_aggregate_in_the_select_list_gets_no_fact(tmp_path: Path, fake: FakeServer) -> None:
    # Review 3 of 29.11.2026: the share must be the one aggregate item of the select list.
    _, line, prompts = _run(tmp_path, fake, SHARE, "SELECT COUNT(*) AS n, ROUND(100.0 * COUNT(*) / COUNT(*), 2) AS pct "
                            "FROM permits WHERE district = 'Centar'", "66.67 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


# The narrowing approved on 29.11.2026: the fact only in three exact forms; the examples of the second review get none.

@pytest.mark.parametrize("query", [
    # A: the numerator's CASE has a condition that WHERE does not hold.
    "SELECT SUM(CASE WHEN district = 'Centar' AND area > 10 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS pct "
    "FROM permits WHERE district = 'Centar'",
    # B: the denominator is a CASE, not a bare COUNT(*).
    "SELECT COUNT(*) * 100.0 / SUM(CASE WHEN district = 'Centar' THEN 1 ELSE 0 END) AS pct FROM permits "
    "WHERE district = 'Centar'",
    # The denominator is a FILTER, not a bare COUNT(*).
    "SELECT COUNT(*) * 100.0 / COUNT(*) FILTER (WHERE district = 'Centar') AS pct FROM permits "
    "WHERE district = 'Centar'",
])
def test_the_examples_of_the_second_review_get_no_fact(tmp_path: Path, fake: FakeServer, query: str) -> None:
    _, line, prompts = _run(tmp_path, fake, SHARE, query, "100 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_the_classic_form_with_integer_division_keeps_the_frame(tmp_path: Path, fake: FakeServer) -> None:
    # Form 2: the condition of CASE is in WHERE, the rest of WHERE is the frame; 1 / 1 in integers is a share of 1.
    _, _, prompts = _run(tmp_path, fake, "What share of the permits in Centar have an area above 100?",
                         "SELECT SUM(CASE WHEN area > 100 THEN 1 ELSE 0 END) / COUNT(*) AS share FROM permits "
                         "WHERE district = 'Centar' AND area > 100", "50.00 %.")

    assert "NOTE (share_fix): numerator 1 of 2 rows; share = 50.00 %" in prompts[1]


def test_an_integer_100_with_a_condition_outside_where_gets_no_fact(tmp_path: Path, fake: FakeServer) -> None:
    # Form 3 is only a 0 %; an integer division of 100 with a condition outside WHERE is none of the forms.
    _, line, prompts = _run(tmp_path, fake, "What percentage of the permits in Centar have an area above 10?",
                            "SELECT SUM(CASE WHEN area > 10 THEN 1 ELSE 0 END) * 100 / COUNT(*) AS pct FROM permits "
                            "WHERE district = 'Centar'", "100 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


# Review 3 of 29.11.2026: one aggregate item in the select list; form 3 only for a 0 of an integer division whose
# multiplier is 100 or none.

def test_two_shares_in_the_select_list_get_no_fact(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, "What percentage of the permits in Centar have an area above 100?",
                            "SELECT SUM(CASE WHEN area > 100 THEN 1 ELSE 0 END) * 100 / COUNT(*) AS pct_big, "
                            "SUM(CASE WHEN permit <> '' THEN 1 ELSE 0 END) * 100 / COUNT(*) AS pct_typed FROM permits "
                            "WHERE district = 'Centar' AND area > 100 AND permit <> ''", "50 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_guard_a_plain_column_beside_the_share_keeps_the_fact(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: a column without an aggregate does not count as a second aggregate item.
    _, _, prompts = _run(tmp_path, fake, SHARE, "SELECT 'Centar' AS name, COUNT(*) * 100.0 / COUNT(*) AS pct "
                         "FROM permits WHERE district = 'Centar'", "66.67 %.")

    assert FACT in prompts[1]


# 60 permits in Centar, one of them above 100: 1 * 100 / 60 is 1 in integers.
MANY = b"permit,district,issued,area\n" + b"".join(
    f"P{i},Centar,1/3/2008,{200 if i == 1 else 50}\n".encode("ascii") for i in range(1, 61))


def test_an_integer_1_with_a_condition_outside_where_gets_no_fact(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, "What percentage of the permits in Centar have an area above 100?",
                            "SELECT SUM(CASE WHEN area > 100 THEN 1 ELSE 0 END) * 100 / COUNT(*) AS pct FROM permits "
                            "WHERE district = 'Centar'", "1 %.", raw=MANY)

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


@pytest.mark.parametrize("multiplier", ["0", "1000"])
def test_an_integer_0_with_another_multiplier_gets_no_fact(tmp_path: Path, fake: FakeServer, multiplier: str) -> None:
    condition = "area > 100" if multiplier == "0" else "area > 500"
    _, line, prompts = _run(tmp_path, fake, "What percentage of the permits in Centar have a large area?",
                            f"SELECT SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) * {multiplier} / COUNT(*) AS pct "
                            "FROM permits WHERE district = 'Centar'", "0 %.")

    assert NOTE not in prompts[1] and line["counters"]["sql_share_fixes"] == 0


def test_guard_an_integer_0_multiplied_by_100_after_the_division_is_form_3(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: 1 / 2 is 0 in integers, times 100 still 0; the fact gives the counts in real arithmetic.
    _, _, prompts = _run(tmp_path, fake, "What percentage of the permits in Centar have an area above 100?",
                         "SELECT SUM(CASE WHEN area > 100 THEN 1 ELSE 0 END) / COUNT(*) * 100 AS pct FROM permits "
                         "WHERE district = 'Centar'", "50.00 %.")

    assert "NOTE (share_fix): numerator 1 of 2 rows; share = 50.00 %" in prompts[1]



# Review 4 of 29.11.2026, a closed list: every item beside the share is a plain column or a literal with an optional
# alias; and the 100 of form 3 multiplies the share, never the denominator in its parentheses. The engine refuses most
# of these queries as ungrouped (a bare column or a function it does not know beside an aggregate), so the parser is
# tested on its own.

BIG_SHARE = "SUM(CASE WHEN area > 100 THEN 1 ELSE 0 END) * 100 / COUNT(*) AS pct_big"
BIG_FROM = " FROM permits p WHERE p.district = 'Centar' AND area > 100"


@pytest.mark.parametrize("other", [
    "json_group_array(permit) AS ids",
    '"SUM"(area) AS total',
    "[count](*) AS n",
    "`max`(area) AS top",
    "string_agg(permit, ',') AS ids",
    "area + 1 AS bigger",
    "CASE WHEN area > 0 THEN 1 END AS flag",
    "-area",
])
def test_an_item_beside_the_share_that_is_no_plain_column_gives_no_counts(other: str) -> None:
    assert _share_counts(f"SELECT {BIG_SHARE}, {other}{BIG_FROM}", 0, 100) is None


@pytest.mark.parametrize("other", ["district", "p.district AS d", 'p."district"', "[district] d", "'Centar' AS name",
                                   "7", "NULL AS nothing", "-1.5 AS x"])
def test_guard_a_plain_column_or_literal_beside_the_share_keeps_the_counts(other: str) -> None:
    # Guard test: a plain column reference or a literal, with an optional alias, keeps the counts.
    assert _share_counts(f"SELECT {other}, {BIG_SHARE}{BIG_FROM}", 1, 100) == (
        "permits p", "p.district = 'Centar' AND area > 100", "(p.district = 'Centar')")


def test_form_3_with_100_inside_the_denominator_gives_no_counts() -> None:
    assert _share_counts("SELECT SUM(CASE WHEN area > 500 THEN 1 ELSE 0 END) / (COUNT(*) * 100) AS pct "
                         "FROM permits WHERE district = 'Centar'", 0, 0) is None


def test_guard_form_3_with_100_after_the_denominator_keeps_the_counts() -> None:
    # Guard test: SUM(...) / COUNT(*) * 100 multiplies the share by 100.
    assert _share_counts("SELECT SUM(CASE WHEN area > 500 THEN 1 ELSE 0 END) / COUNT(*) * 100 AS pct "
                         "FROM permits WHERE district = 'Centar'", 0, 0) == (
        "permits", "(district = 'Centar') AND (area > 500)", "district = 'Centar'")
