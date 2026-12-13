"""Package B on the SQL store, schema and engine (25.11.2026): an ISO companion column for dates written day-first or
month-first, the schema's note on it, and the small unambiguous repairs of a failing query. Invented sources."""

import hashlib
import sqlite3
from pathlib import Path

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.sql.store import SourceSql, SqlStore
from genai_skopje.tools.config import load_tool_settings


def _source(data_dir: Path, name: str, raw: bytes, sid: str = "S1") -> Source:
    full = data_dir / "sources" / name
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def _materialize(tmp_path: Path, raw: bytes, *, iso: bool = True, name: str = "permits.csv") -> SourceSql:
    data_dir = tmp_path / "data"
    source = _source(data_dir, name, raw)
    with SqlStore(data_dir, load_reader_settings(None), load_tool_settings(None), tmp_path / "cache",
                  date_iso_columns=iso) as store:
        return store.materialize(source)


def _columns(mat: SourceSql) -> dict[str, tuple[str, str]]:
    return {c.name: (c.sql_type, c.unit) for c in mat.tables[0].columns}


def _values(mat: SourceSql, column: str) -> list[object]:
    assert mat.db_path is not None
    with sqlite3.connect(mat.db_path) as conn:
        return [row[0] for row in conn.execute(f'SELECT "{column}" FROM "{mat.tables[0].name}" ORDER BY _row')]


# Step 1: the ISO companion column.

def test_day_first_dates_get_an_iso_column(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued\nA,1/2/2008\nB,25/12/2008\nC,\n")

    assert _columns(mat)["issued_iso"] == ("TEXT", "iso_date_dmy")
    assert _values(mat, "issued_iso") == ["2008-02-01", "2008-12-25", None]
    assert _values(mat, "issued") == ["1/2/2008", "25/12/2008", None]


def test_month_first_dates_get_an_iso_column(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued\nA,1/2/2008\nB,12/25/2008\n")

    assert _columns(mat)["issued_iso"] == ("TEXT", "iso_date_mdy")
    assert _values(mat, "issued_iso") == ["2008-01-02", "2008-12-25"]


def test_dots_dashes_and_a_time_are_read_too(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued,stamp\nA,13.02.2008,13-02-2008 9:05\n"
                                 b"B,01.03.2008,01-03-2008 10:30:15\n")

    assert _values(mat, "issued_iso") == ["2008-02-13", "2008-03-01"]
    assert _values(mat, "stamp_iso") == ["2008-02-13 09:05", "2008-03-01 10:30:15"]


def test_an_ambiguous_column_gets_no_iso_column(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued\nA,1/2/2008\nB,3/4/2008\n")

    assert "issued_iso" not in _columns(mat)


def test_a_column_with_both_orders_gets_none(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued\nA,13/2/2008\nB,2/13/2008\n")

    assert "issued_iso" not in _columns(mat)


def test_a_mixed_or_damaged_column_gets_none(tmp_path: Path) -> None:
    mixed = _materialize(tmp_path / "m", b"permit,issued\nA,13/2/2008\nB,soon\n")
    impossible = _materialize(tmp_path / "i", b"permit,issued\nA,13/2/2008\nB,31/2/2008\n")
    two_seps = _materialize(tmp_path / "s", b"permit,issued\nA,13/2/2008\nB,14.2.2008\n")
    short_year = _materialize(tmp_path / "y", b"permit,issued\nA,13/2/08\nB,14/2/08\n")
    bad_time = _materialize(tmp_path / "t", b"permit,issued\nA,13/2/2008 25:00\nB,14/2/2008 10:00\n")

    for mat in (mixed, impossible, two_seps, short_year, bad_time):
        assert "issued_iso" not in _columns(mat)


def test_missing_markers_are_left_empty(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued\nA,13/2/2008\nB,n/a\n")

    assert _values(mat, "issued_iso") == ["2008-02-13", None]


def test_an_iso_column_is_unchanged_and_gets_no_twin(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued\nA,2008-02-13\nB,2008-03-01\n")

    assert [c.name for c in mat.tables[0].columns] == ["_row", "permit", "issued"]


def test_a_name_clash_gets_a_unique_name(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued,issued_iso\nA,13/2/2008,x\nB,1/3/2008,y\n")

    assert _columns(mat)["issued_iso"] == ("TEXT", "")
    assert _columns(mat)["issued_iso_2"] == ("TEXT", "iso_date_dmy")
    assert _values(mat, "issued_iso") == ["x", "y"]
    assert _values(mat, "issued_iso_2") == ["2008-02-13", "2008-03-01"]


def test_the_cached_database_keeps_the_iso_column(tmp_path: Path) -> None:
    _materialize(tmp_path, b"permit,issued\nA,13/2/2008\n")
    again = _materialize(tmp_path, b"permit,issued\nA,13/2/2008\n")

    assert _columns(again)["issued_iso"] == ("TEXT", "iso_date_dmy")


def test_the_setting_off_adds_no_column(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued\nA,13/2/2008\n", iso=False)

    assert [c.name for c in mat.tables[0].columns] == ["_row", "permit", "issued"]


def test_guard_numeric_columns_are_untouched(tmp_path: Path) -> None:
    # Guard test: numbers, dotted numbers and codes are never dates.
    mat = _materialize(tmp_path, b"permit,area,code\nA,12.5,1/2\nB,13.25,3/4\n")

    assert [c.name for c in mat.tables[0].columns] == ["_row", "permit", "area", "code"]


def test_the_iso_column_has_no_unit_for_conversions(tmp_path: Path) -> None:
    from genai_skopje.sql.engine import SqlSession

    mat = _materialize(tmp_path, b"permit,issued\nA,13/2/2008\n")
    assert _columns(mat)["issued_iso"] == ("TEXT", "iso_date_dmy")
    with SqlSession([("S1", mat)]) as session:
        assert "issued_iso" not in session.column_units()


# Step 2: the schema says to compare dates through the ISO column.

def _schema(mat: SourceSql, max_tokens: int = 4500) -> tuple[str, int]:
    from genai_skopje.packing.config import load_packing_settings
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.schema import render_schema

    with SqlSession([("S1", mat)]) as session:
        rendered = render_schema(session, "How many permits were issued after 1/3/2008?", load_packing_settings(None),
                                 max_tokens=max_tokens, sample_rows=1)
    return rendered.text, rendered.tokens


def test_the_schema_notes_the_iso_column(tmp_path: Path) -> None:
    text, _ = _schema(_materialize(tmp_path, b"permit,issued\nA,13/2/2008\nB,1/3/2008\n"))

    assert "issued_iso (TEXT, YYYY-MM-DD)" in text
    assert "  Note: compare dates through issued_iso (YYYY-MM-DD)" in text


def test_the_schema_has_no_note_without_an_iso_column(tmp_path: Path) -> None:
    text, _ = _schema(_materialize(tmp_path, b"permit,issued\nA,13/2/2008\nB,1/3/2008\n", iso=False))

    assert "compare dates" not in text


def test_the_note_stays_within_the_token_budget(tmp_path: Path) -> None:
    mat = _materialize(tmp_path, b"permit,issued,valid\nA,13/2/2008,1/2/2009\nB,1/3/2008,13/3/2009\n")
    text, tokens = _schema(mat, max_tokens=160)

    assert "  Note: compare dates through issued_iso, valid_iso (YYYY-MM-DD)" in text and tokens <= 160


# Step 3: small SQL repairs, only unambiguous ones.

PERMITS = b"permit,district,area_2008,area_2009\nA,Centar,10,12\nB,Aerodrom,20,22\n"


def _repair(tmp_path: Path, query: str, raw: bytes = PERMITS, name: str = "permits.csv",
            similarity: float = 0.85) -> tuple[object, object]:
    """The repair of `query` on the session of one source, and the result of the repaired query when there is one."""
    from genai_skopje.sql.engine import SqlSession

    mat = _materialize(tmp_path, raw, name=name)
    with SqlSession([("S1", mat)]) as session:
        failed = session.execute(query)
        fix = session.repair(query, failed, column_similarity=similarity)
        return fix, (session.execute(fix.query) if fix is not None and fix.query else None)


def _zip(members: dict[str, bytes]) -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for member, data in members.items():
            archive.writestr(member, data)
    return buf.getvalue()


def test_a_file_name_used_as_a_table_becomes_its_one_table(tmp_path: Path) -> None:
    fix, fixed = _repair(tmp_path, 'SELECT COUNT(*) AS n FROM "permits.csv"')

    assert fix.query == "SELECT COUNT(*) AS n FROM permits" and fix.note == 'replaced "permits.csv" with permits'
    assert fixed.ok and fixed.rows == ((2,),)


def test_a_file_name_with_a_path_becomes_its_one_table(tmp_path: Path) -> None:
    fix, fixed = _repair(tmp_path, "SELECT COUNT(*) AS n FROM sources/permits.csv")

    assert fix.query == "SELECT COUNT(*) AS n FROM permits" and fixed.ok


def test_a_file_name_in_a_text_literal_stays(tmp_path: Path) -> None:
    fix, fixed = _repair(tmp_path, "SELECT COUNT(*) AS n FROM \"permits.csv\" WHERE permit <> 'from permits.csv'")

    assert fix.query == "SELECT COUNT(*) AS n FROM permits WHERE permit <> 'from permits.csv'" and fixed.ok


def test_a_file_name_only_in_a_text_literal_gets_no_repair(tmp_path: Path) -> None:
    fix, _ = _repair(tmp_path, "SELECT COUNT(*) AS n FROM permitz WHERE permit <> 'from permits.csv'")

    assert fix is None


def test_a_file_name_of_no_source_gets_no_repair(tmp_path: Path) -> None:
    fix, _ = _repair(tmp_path, "SELECT COUNT(*) AS n FROM parks.csv")

    assert fix is None


def test_a_file_of_several_tables_gives_only_a_hint(tmp_path: Path) -> None:
    raw = _zip({"a.csv": b"x\n1\n", "b.csv": b"y\n2\n"})
    fix, fixed = _repair(tmp_path, "SELECT * FROM pack.zip", raw=raw, name="pack.zip")

    assert fix.query == "" and fixed is None
    assert fix.hint == "pack.zip holds the tables a, b; write one of them instead of the file name."


def test_a_stray_trailing_brace_is_removed(tmp_path: Path) -> None:
    fix, fixed = _repair(tmp_path, "SELECT COUNT(*) AS n FROM permits}")

    assert fix.query == "SELECT COUNT(*) AS n FROM permits" and fix.note == "removed a stray trailing }"
    assert fixed.ok


def test_markdown_fences_are_removed(tmp_path: Path) -> None:
    fix, fixed = _repair(tmp_path, "```sql\nSELECT COUNT(*) AS n FROM permits\n```")

    assert fix.query == "SELECT COUNT(*) AS n FROM permits" and fix.note == "removed the Markdown fences"
    assert fixed.ok


def test_one_missing_closing_parenthesis_is_added_at_the_end(tmp_path: Path) -> None:
    query = "SELECT COUNT(*) AS n FROM permits WHERE district IN ('Centar or Aerodrom', 'Aerodrom';"
    fix, fixed = _repair(tmp_path, query)

    assert fix.query == query[:-1] + ")" and fix.note == "added a missing closing parenthesis at the end"
    assert fixed.ok and fixed.rows == ((1,),)


def test_a_missing_parenthesis_before_a_clause_gets_no_repair(tmp_path: Path) -> None:
    # Review 1 (25.11.2026): closing it at the end would change the grouping of the query.
    for query in ("SELECT COUNT(*) AS n FROM permits WHERE (area_2008 > 100 OR area_2008 < 50 AND district = 'Centar'",
                  "SELECT ROUND(AVG(area_2008), 2 FROM permits",
                  "SELECT COUNT(*) AS n FROM permits WHERE district IN (SELECT district FROM permits "
                  "WHERE area_2008 > 15"):
        fix, _ = _repair(tmp_path / str(len(query)), query)
        assert fix is None, query


def test_two_missing_parentheses_get_no_repair(tmp_path: Path) -> None:
    fix, _ = _repair(tmp_path, "SELECT COUNT(*) AS n FROM permits WHERE district IN (SELECT district FROM (SELECT "
                               "district FROM permits")

    assert fix is None


def test_an_unknown_column_with_one_close_match_is_replaced(tmp_path: Path) -> None:
    fix, fixed = _repair(tmp_path, "SELECT p.distrct, COUNT(*) AS n FROM permits p WHERE distrct = 'distrct' "
                                   "GROUP BY p.distrct")

    assert fix.query == ("SELECT p.district, COUNT(*) AS n FROM permits p WHERE district = 'distrct' "
                         "GROUP BY p.district")
    assert fix.note == "replaced distrct with district" and fixed.ok


def test_an_unknown_column_with_two_close_matches_gets_no_repair(tmp_path: Path) -> None:
    fix, _ = _repair(tmp_path, "SELECT area_200 FROM permits")

    assert fix is None


def test_an_unknown_column_below_the_similarity_gets_no_repair(tmp_path: Path) -> None:
    fix, _ = _repair(tmp_path, "SELECT dist FROM permits")
    close, _ = _repair(tmp_path / "s", "SELECT distrct FROM permits", similarity=0.95)

    assert fix is None and close is None


def test_guard_a_valid_query_is_never_repaired(tmp_path: Path) -> None:
    # Guard test: a query that runs is left as it is, a brace in a text literal included.
    fix, _ = _repair(tmp_path, "SELECT COUNT(*) AS n FROM permits WHERE permit <> '}'")

    assert fix is None


def test_guard_a_value_that_is_no_text_makes_no_date_order() -> None:
    # Guard test: a TEXT column may hold a number or bytes copied from a database; such a column is no date column.
    from genai_skopje.sql import store

    assert store._date_order(iter(["13/2/2008", 2008])) is None
    assert store._date_order(iter(["13/2/2008", b"1/2/2008"])) is None
    assert store._date_order(iter(["13/2/2008"])) == "dmy"


# Review 1 (25.11.2026), fix 3: a column repair never changes the meaning.

def test_a_column_that_differs_in_digits_gets_no_repair(tmp_path: Path) -> None:
    fix, _ = _repair(tmp_path, "SELECT area_2021 FROM permits", raw=b"permit,area_2020\nA,10\n")

    assert fix is None


def test_a_column_that_is_the_other_plus_a_word_gets_no_repair(tmp_path: Path) -> None:
    longer, _ = _repair(tmp_path / "l", "SELECT approval_date_iso FROM permits", raw=b"permit,approval_date\nA,x\n")
    shorter, _ = _repair(tmp_path / "s", "SELECT approval_date FROM permits", raw=b"permit,approval_date_iso\nA,x\n")

    assert longer is None and shorter is None


def test_guard_a_real_typo_is_still_repaired(tmp_path: Path) -> None:
    # Guard test: a letter missing at the end is a typo, not another column.
    fix, fixed = _repair(tmp_path, "SELECT flaech FROM permits", raw=b"permit,flaeche\nA,10\n")

    assert fix.query == "SELECT flaeche FROM permits" and fixed.ok


def test_guard_the_last_unclosed_parenthesis_skips_a_stray_closing_one() -> None:
    # Guard test: a ")" without its "(" closes nothing.
    from genai_skopje.sql import engine

    assert engine._last_unclosed("x) (b (c) d") == 3


# Package E2 (29.11.2026): an unknown column of a wide sheet becomes the one column with the same years and quarters.

WIDE = b"district,2023_Q1,2023_Q2,pop_m_2019,pop_m_2020\nCentar,5,6,100,110\n"


def _wide(tmp_path: Path, query: str, raw: bytes = WIDE, hint_max: int = 0) -> tuple[object, object]:
    from genai_skopje.sql.engine import SqlSession

    mat = _materialize(tmp_path, raw)
    with SqlSession([("S1", mat)]) as session:
        failed = session.execute(query)
        fix = session.repair(query, failed, column_similarity=0.85, wide_columns=True, wide_hint_max=hint_max)
        return fix, (session.execute(fix.query) if fix is not None and fix.query else None)


def test_a_quarter_written_the_other_way_becomes_its_column(tmp_path: Path) -> None:
    fix, fixed = _wide(tmp_path, "SELECT Q1_2023 AS n FROM permits WHERE district = 'Centar'")

    assert fix.query == "SELECT c_2023_q1 AS n FROM permits WHERE district = 'Centar'"
    assert fix.note == "replaced Q1_2023 with c_2023_q1" and fixed.rows == ((5,),)


def test_a_quarter_in_words_becomes_its_column(tmp_path: Path) -> None:
    # A name in double quotes that is no column is a text literal in SQLite, so it gives no error to repair.
    fix, fixed = _wide(tmp_path, "SELECT Quarter_2_2023 AS n FROM permits")

    assert fix.query == "SELECT c_2023_q2 AS n FROM permits" and fixed.rows == ((6,),)


def test_a_name_with_other_separators_and_case_becomes_its_column() -> None:
    from genai_skopje.sql.engine import _wide_candidates

    assert _wide_candidates("pop_m_2019", ["region", "Pop M 2019", "Pop M 2020"]) == ["Pop M 2019"]
    assert _wide_candidates("2019-Pop-M", ["region", "Pop M 2019", "Pop M 2020"]) == ["Pop M 2019"]


def test_two_columns_with_the_same_quarter_get_no_repair(tmp_path: Path) -> None:
    fix, _ = _wide(tmp_path, "SELECT Q1_2023 FROM permits", raw=b"district,pop_2023_q1,area_2023_q1\nCentar,1,2\n")

    assert fix is None


def test_a_column_with_an_extra_year_or_quarter_or_no_common_word_is_no_candidate() -> None:
    from genai_skopje.sql.engine import _wide_candidates

    assert _wide_candidates("pop_2019", ["pop_2019_2020", "pop_2019_q1"]) == []
    assert _wide_candidates("area_2019", ["pop_2019"]) == []
    assert _wide_candidates("pop_2019_5", ["pop_2019_6"]) == []


def test_a_name_without_a_year_or_quarter_keeps_the_old_repair(tmp_path: Path) -> None:
    typo, fixed = _wide(tmp_path, "SELECT distrct FROM permits")
    other, _ = _wide(tmp_path / "o", "SELECT popul FROM permits")

    assert typo.query == "SELECT district FROM permits" and fixed.ok and other is None


def test_guard_without_the_switch_a_wide_name_gets_no_repair(tmp_path: Path) -> None:
    # Guard test: with sql_auto_repair_wide_columns = false only the similarity repairs a column, as before.
    fix, _ = _repair(tmp_path, "SELECT Q1_2023 FROM permits", raw=WIDE)

    assert fix is None


# Package E2, step 2: without one such column the error names the columns with that year or quarter.

def test_two_candidates_give_a_hint_with_their_names(tmp_path: Path) -> None:
    raw = b"district,pop_2023_q1,area_2023_q1,pop_2023_q2\nC,1,2,3\n"
    fix, _ = _wide(tmp_path, "SELECT Q1_2023 FROM permits", raw=raw, hint_max=10)

    assert fix.query == ""
    assert fix.hint == "No single column matches Q1_2023; the columns with 2023 Q1: pop_2023_q1, area_2023_q1."


def test_a_year_no_column_has_gives_a_hint_with_the_columns_with_a_year(tmp_path: Path) -> None:
    fix, _ = _wide(tmp_path, "SELECT pop_m_2025 FROM permits", hint_max=10)

    assert fix.hint == ("No column has 2025; the columns with a year or quarter: c_2023_q1, c_2023_q2, pop_m_2019, "
                        "pop_m_2020.")


def test_a_hint_lists_at_most_its_limit_of_columns(tmp_path: Path) -> None:
    header = ",".join(f"pop_{year}_q1" for year in range(2010, 2025))
    raw = f"district,{header}\nC,{','.join('1' * 15)}\n".encode()
    many, _ = _wide(tmp_path / "m", "SELECT pop_q1 FROM permits", raw=raw, hint_max=10)
    exact, _ = _wide(tmp_path / "e", "SELECT x_2025 FROM permits", hint_max=4)
    over, _ = _wide(tmp_path / "o", "SELECT x_2025 FROM permits", hint_max=3)

    assert many.hint == ("No single column matches pop_q1; the columns with Q1: "
                         + ", ".join(f"pop_{year}_q1" for year in range(2010, 2020)) + " (and 5 more).")
    assert exact.hint.endswith("c_2023_q1, c_2023_q2, pop_m_2019, pop_m_2020.")
    assert over.hint.endswith("c_2023_q1, c_2023_q2, pop_m_2019 (and 1 more).")


def test_a_hint_limit_of_0_gives_no_hint(tmp_path: Path) -> None:
    fix, _ = _wide(tmp_path, "SELECT Q1_2023 FROM permits", raw=b"district,pop_2023_q1,area_2023_q1\nC,1,2\n")

    assert fix is None


def test_a_hint_lists_the_columns_that_have_the_year_among_others(tmp_path: Path) -> None:
    raw = b"district,pop_2023_q1,pop_2023_q2,pop_2022_q1\nC,1,2,3\n"
    fix, _ = _wide(tmp_path, "SELECT pop_2023 FROM permits", raw=raw, hint_max=10)

    assert fix.hint == "No single column matches pop_2023; the columns with 2023: pop_2023_q1, pop_2023_q2."


def test_a_table_without_a_year_column_gives_no_hint(tmp_path: Path) -> None:
    fix, _ = _wide(tmp_path, "SELECT pop_2023 FROM permits", raw=b"district,pop\nC,1\n", hint_max=10)

    assert fix is None


# Review 1 of E2 (29.11.2026), finding 1: a name of only digits is no column to replace, since the same digits stand
# unquoted elsewhere in the query as numbers.

def test_a_name_of_only_digits_is_never_replaced_and_gets_only_a_hint(tmp_path: Path) -> None:
    raw = b"district,year_built,2023,2024\nCentar,2023,5,6\n"
    query = "SELECT district, `2023` FROM permits WHERE year_built = 2023"
    fix, _ = _wide(tmp_path / "h", query, raw=raw, hint_max=10)
    silent, _ = _wide(tmp_path / "s", query, raw=raw)

    assert fix.query == "" and fix.hint == "No single column matches 2023; the columns with 2023: c_2023."
    assert silent is None


# Review 1 of E2 (29.11.2026), findings 2 and 3 (decision of 29.11.2026): a candidate has no word the name has not,
# and the prefix "c" of a name that starts with a digit, "q" and "quarter" are no common words.

def test_a_column_with_a_word_the_name_has_not_is_no_candidate_and_gets_only_a_hint(tmp_path: Path) -> None:
    raw = b"district,area_2022,area_2022_pct,area_2023_pct\nCentar,100,10,12\n"
    fix, _ = _wide(tmp_path, "SELECT area_2023 FROM permits", raw=raw, hint_max=10)

    assert fix.query == "" and fix.hint == "No single column matches area_2023; the columns with 2023: area_2023_pct."


def test_the_prefix_c_is_no_common_word(tmp_path: Path) -> None:
    raw = b"district,2023 budget,2024 budget\nCentar,100,200\n"
    fix, _ = _wide(tmp_path, "SELECT c_2023_spent FROM permits", raw=raw, hint_max=10)

    assert fix.query == ""
    assert fix.hint == "No single column matches c_2023_spent; the columns with 2023: c_2023_budget."


def test_q_and_quarter_are_no_common_words() -> None:
    from genai_skopje.sql.engine import _wide_candidates

    assert _wide_candidates("q_spent_2023", ["q_budget_2023"]) == []
    assert _wide_candidates("quarter_spent_2023", ["quarter_budget_2023"]) == []


def test_a_column_with_fewer_words_is_no_candidate_and_only_the_prefix_c_is_no_word() -> None:
    # Decision of 29.11.2026: a candidate has exactly the words of the name.
    from genai_skopje.sql.engine import _wide_candidates

    assert _wide_candidates("revenue_total_2023", ["revenue_2023", "revenue_2023_ytd"]) == []
    assert _wide_candidates("Q1_2023", ["c_2023_q1", "c_2023_q2"]) == ["c_2023_q1"]
    assert _wide_candidates("2023_total_revenue", ["Revenue-Total 2023"]) == ["Revenue-Total 2023"]


def test_a_column_with_fewer_words_gets_only_a_hint(tmp_path: Path) -> None:
    raw = b"district,permits_2023,permits_2024\nCentar,5,6\n"
    fix, _ = _wide(tmp_path, "SELECT rejected_permits_2023 FROM permits", raw=raw, hint_max=10)

    assert fix.query == ""
    assert fix.hint == "No single column matches rejected_permits_2023; the columns with 2023: permits_2023."
