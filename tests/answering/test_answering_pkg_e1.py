"""Package E1 on the SQL route (29.11.2026): a SELECT with no row is fixed with the one stored value its condition
means, or the model is told which condition empties it. Invented sources; the model is the fake server."""

from pathlib import Path

from answering.test_answering_pkg_b import _answer, _query, _question, _run
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

QUESTION = "How many permits were issued in Centar?"
LOWER = "SELECT permit FROM permits WHERE district = 'centar'"
COUNT = "SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar'"


def test_an_empty_result_is_fixed_and_counted(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, _question(QUESTION), _query(LOWER), _answer("2 permits."))

    assert "NOTE (empty_fix): replaced 'centar' with 'Centar' in district\npermit\nP1\nP3" in prompts[1]
    assert line["counters"]["sql_empty_fixes"] == 1


def test_an_unfixable_condition_is_named(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, _question(QUESTION),
                            _query("SELECT permit FROM permits WHERE district = 'Centr'"), _query(COUNT),
                            _answer("2 permits."))

    assert "district = 'Centr' alone matches no row; closest stored values of permits.district: 'Centar'" in prompts[1]
    assert line["counters"]["sql_empty_fixes"] == 0


def test_guard_without_the_switch_nothing_is_fixed(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with sql_empty_diagnose = false the empty result goes to the model as before, not counted.
    _, line, prompts = _run(tmp_path, fake, _question(QUESTION), _query(LOWER), _query(COUNT),
                            _answer("2 permits."), sql_empty_diagnose=False)

    assert "OK (0 rows returned" in prompts[1] and "empty_fix" not in prompts[1]
    assert "sql_empty_fixes" not in line["counters"]


# The extension of 29.11.2026: one row of only 0 or NULL from a top-level aggregate without GROUP BY.

def test_a_count_of_0_is_fixed(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, _question(QUESTION),
                            _query("SELECT COUNT(*) AS n FROM permits WHERE district = 'CENTAR'"), _answer("2 permits."))

    assert "NOTE (empty_fix): replaced 'CENTAR' with 'Centar' in district\nn\n2" in prompts[1]
    assert line["counters"]["sql_empty_fixes"] == 1


def test_a_sum_of_null_gets_the_hint(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, _question("How large is the area of the permits in Centar?"),
                            _query("SELECT SUM(area) AS a FROM permits WHERE district = 'Centr'"),
                            _query("SELECT SUM(area) AS a FROM permits WHERE district = 'Centar'"),
                            _answer("160."))

    assert "NOTE (empty_diagnose): district = 'Centr' alone matches no row; closest stored values" in prompts[1]
    assert line["counters"]["sql_empty_fixes"] == 0


def test_a_count_that_is_truly_0_is_left_alone(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, _question(QUESTION),
                            _query("SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar' AND area = 80"),
                            _query(COUNT), _answer("2 permits."))

    assert "empty_fix" not in prompts[1] and "empty_diagnose" not in prompts[1] and "n\n0" in prompts[1]
    assert line["counters"]["sql_empty_fixes"] == 0


def test_guard_a_grouped_count_is_left_alone(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: a non-zero result is never touched.
    _, _, prompts = _run(tmp_path, fake, _question(QUESTION), _query(COUNT), _answer("2 permits."))

    assert "empty_fix" not in prompts[1] and "empty_diagnose" not in prompts[1]


# Review 1 (29.11.2026): the hint of E1 is added to the stored-values hint, never instead of it.

def test_the_hint_keeps_the_stored_values(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question(QUESTION),
                         _query("SELECT permit FROM permits WHERE district LIKE 'Cent'"), _query(COUNT),
                         _answer("2 permits."))

    assert "permits.district examples: 'Centar'" in prompts[1]
    assert "district LIKE 'Cent' alone matches no row" in prompts[1]


def test_the_distinct_limit_is_a_setting(tmp_path: Path, fake: FakeServer) -> None:
    # Review 2 (29.11.2026): with sql_empty_diagnose_max_distinct below the column's distinct values, no fix.
    _, line, prompts = _run(tmp_path, fake, _question(QUESTION), _query(LOWER), _query(COUNT), _answer("2 permits."),
                            sql_empty_diagnose_max_distinct=1)

    assert "empty_fix" not in prompts[1] and "district = 'centar' alone matches no row" in prompts[1]
    assert line["counters"]["sql_empty_fixes"] == 0
