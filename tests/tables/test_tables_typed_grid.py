from datetime import date

from tables.fixtures import README_TEXT, build_fixture

from genai_skopje.tables.base import DateKey, Tables
from genai_skopje.tables.typed_grid import GRID_TYPES
from genai_skopje.tables.typedbase import PartQuery, TypedContext

D = date


def run(name, ctx, **named):
    facts = GRID_TYPES[name](ctx, PartQuery(text="a part of a question", **named))
    assert all(f.sentence for f in facts)
    return facts


def sentences(facts):
    return [f.sentence for f in facts]


def inline(**texts):
    return TypedContext(Tables.from_csv_texts(texts))


def fixture_ctx(documents=()):
    return TypedContext(build_fixture(), documents=documents)


def test_every_type_is_registered():
    assert set(GRID_TYPES) == {"date_grid", "grid_overall", "period", "record_count_vs_stated", "row_flags",
                               "index_meaning", "identity", "agreement"}


def test_every_type_survives_tables_without_dates_and_an_empty_query():
    ctx = inline(plain="a,b\n1,2\n")
    empty = TypedContext(Tables({}))
    query = PartQuery("x", dates=(D(2025, 1, 1),), columns=("a",), measures=("a",), numbers=(("a", 1.0),),
                      stated_counts=(5,))
    for name, fn in GRID_TYPES.items():
        for c in (ctx, empty):
            assert isinstance(fn(c, query), list), name
            assert isinstance(fn(c, PartQuery("x")), list), name


# --- date_grid ---

def test_date_grid_missing_slots_are_the_answer():
    facts = run("date_grid", fixture_ctx(), dates=(D(2025, 3, 4),))
    assert facts[0].sentence == "On 2025-03-04, table hourly has 22 rows (of the usual 24 labels); absent labels: 3-4."
    assert facts[0].value == 22
    assert sentences(facts)[1:] == [
        "On 2025-03-04, the first label present in table hourly is 0 and the last is 23.",
        "On 2025-03-04, table daily has a row for that date."]


def test_date_grid_single_missing_last_slot_and_edges():
    facts = run("date_grid", fixture_ctx(), dates=(D(2025, 3, 8),))
    assert facts[0].sentence == "On 2025-03-08, table hourly has 23 rows (of the usual 24 labels); absent labels: 23."
    assert facts[1].sentence == "On 2025-03-08, the first label present in table hourly is 0 and the last is 22."


def test_date_grid_complete_date_says_none():
    facts = run("date_grid", fixture_ctx(), dates=(D(2025, 3, 1),))
    assert facts[0].sentence == ("On 2025-03-01, table hourly has 24 rows (of the usual 24 labels); "
                                 "absent labels: none.")


def test_date_grid_date_outside_the_tables():
    facts = run("date_grid", fixture_ctx(), dates=(D(2030, 1, 1),))
    assert sentences(facts) == [
        "On 2030-01-01, table hourly has 0 rows (of the usual 24 labels); absent labels: 0-23.",
        "On 2030-01-01, no label is present in table hourly.",
        "On 2030-01-01, table daily has no row for that date."]


def test_date_grid_up_to_three_dates_and_none():
    many = tuple(D(2025, 3, n) for n in (1, 2, 3, 4))
    assert len(run("date_grid", fixture_ctx(), dates=many)) == 9
    assert run("date_grid", fixture_ctx()) == []
    assert run("date_grid", TypedContext(Tables({})), dates=many) == []


def test_date_grid_text_labels_one_row_and_coarse_only():
    ctx = inline(c="day,v\n2025-05-01,1\n2025-05-02,2\n",
                 f="day,part,v\n2025-05-01,a,1\n2025-05-01,b,1\n2025-05-01,c,1\n2025-05-02,a,1\n")
    facts = run("date_grid", ctx, dates=(D(2025, 5, 2),))
    assert facts[0].sentence == "On 2025-05-02, table f has 1 row (of the usual 3 labels); absent labels: b, c."
    assert facts[1].sentence == "On 2025-05-02, the first label present in table f is a and the last is a."
    only = run("date_grid", inline(c="day,v\n2025-05-01,1\n"), dates=(D(2025, 5, 1), D(2025, 5, 9)))
    assert sentences(only) == ["On 2025-05-01, table c has 1 row.", "On 2025-05-09, table c has 0 rows."]


# --- grid_overall ---

def test_grid_overall_fixture():
    facts = run("grid_overall", fixture_ctx())
    assert facts[0].sentence == ("In table hourly, 3 of the 240 expected (stamp_day, slot) pairs are absent "
                                 "(10 dates x 24 labels).")
    assert facts[0].value == 3
    assert sentences(facts)[1:] == [
        "2 dates of table hourly lack some labels: 2025-03-04 (2 absent), 2025-03-08 (1 absent).",
        "Table hourly has 0 duplicate pairs of (stamp_day, slot).",
        "Blank cells: daily 0, hourly 0.",
        "Table daily has no calendar date without a row between 2025-03-01 and 2025-03-10.",
        "Table hourly has no calendar date without a row between 2025-03-01 and 2025-03-10.",
        "Tables daily and hourly have the same dates."]


def test_grid_overall_gaps_blanks_and_different_dates():
    ctx = inline(c="day,v\n2025-01-01,1\n2025-01-02,2\n2025-01-03,3\n2025-01-04,4\n",
                 f="day,h,v\n2025-01-01,0,1\n2025-01-01,1,2\n2025-01-03,0,3\n2025-01-03,1,\n2025-01-06,0,5\n")
    facts = run("grid_overall", ctx)
    # fine: dates 01, 03, 06 and labels 0, 1: 6 expected pairs, 5 rows, so 1 absent pair (2025-01-06 lacks label 1)
    assert facts[0].sentence == "In table f, 1 of the 6 expected (day, h) pairs are absent (3 dates x 2 labels)."
    assert sentences(facts)[1] == "1 date of table f lacks some labels: 2025-01-06 (1 absent)."
    text = sentences(facts)
    assert "Table c has no calendar date without a row between 2025-01-01 and 2025-01-04." in text
    assert ("Table f has 3 calendar dates without a row between 2025-01-01 and 2025-01-06: "
            "2025-01-02, 2025-01-04, 2025-01-05.") in text
    assert ("Of the dates of tables c and f, 3 are in only one table: 2025-01-02 (only in c), "
            "2025-01-04 (only in c), 2025-01-06 (only in f).") in text
    assert "Blank cells: c 0, f 1 (v 1)." in text
    assert text.index("Blank cells: c 0, f 1 (v 1).") < text.index(
        "Table c has no calendar date without a row between 2025-01-01 and 2025-01-04.")


def test_grid_overall_duplicates_when_the_key_is_forced():
    ctx = inline(f="d,h,v\n2025-01-01,0,1\n2025-01-01,1,2\n2025-01-02,0,3\n2025-01-02,0,4\n")
    ctx._cache.setdefault("key", {})["f"] = DateKey("f", "d", "h")
    facts = run("grid_overall", ctx)
    assert "Table f has 1 duplicate pair of (d, h)." in sentences(facts)
    assert facts[0].sentence == "In table f, 1 of the 4 expected (d, h) pairs are absent (2 dates x 2 labels)."


def test_grid_overall_coarse_only_and_nothing():
    facts = run("grid_overall", inline(c="day,v\n2025-01-01,1\n2025-01-03,\n"))
    assert sentences(facts) == [
        "Blank cells: c 1 (v 1).",
        "Table c has 1 calendar date without a row between 2025-01-01 and 2025-01-03: 2025-01-02."]
    assert run("grid_overall", TypedContext(Tables({}))) == []


# --- period ---

def test_period_fixture_ranges_and_counts():
    facts = run("period", fixture_ctx())
    assert sentences(facts) == [
        "Table daily runs from 2025-03-01 to 2025-03-10.",
        "Table hourly runs from 2025-03-01 (slot 0) to 2025-03-10 (slot 23).",
        "Table daily has 10 rows on 10 distinct dates.",
        "Table hourly has 237 rows on 10 distinct dates."]
    assert facts[0].value == "2025-03-01 to 2025-03-10"


def test_period_codes_per_year_and_legend():
    docs = (("readme.txt", "year_code: 1 = first year, 2 = second year\n"),)
    base = inline(c="day,year_code,grp\n2024-07-05,1,7\n2024-07-20,1,7\n2025-07-09,2,7\n2025-08-01,2,8\n")
    ctx = TypedContext(base.tables, documents=docs)
    facts = run("period", ctx, columns=("year_code", "grp", "day", "missing"))
    text = sentences(facts)
    assert text[0] == "In table c, column year_code: 1 -> year 2024; 2 -> year 2025."
    assert "Table c runs from 2024-07-05 to 2025-08-01." in text
    assert "In table c, column year_code: 1 -> year 2024; 2 -> year 2025." in text
    assert "In table c, column grp: 7 -> years 2024, 2025 (always month 7); 8 -> year 2025." in text
    assert "Document readme.txt says the codes of year_code are: 1 = first year; 2 = second year." in text
    assert not any("column day" in s or "missing" in s for s in text)
    per_year = {f.name: f.value for f in facts if f.name.startswith("year of each code")}
    assert sorted(per_year.values()) == ["no", "yes"]


def test_period_code_on_several_months_and_too_many_codes():
    rows = "\n".join(f"2025-{m:02d}-01,{m},{m % 2}" for m in range(1, 13))
    rows += "\n2024-05-01,13,0\n2025-06-15,14,0"
    ctx = inline(c="day,mon,odd\n" + rows + "\n")
    text = sentences(run("period", ctx, columns=("mon", "odd")))
    # 14 distinct codes in mon: skipped; odd has codes 0 and 1 over two years and several months
    assert not any("column mon" in s for s in text)
    assert "In table c, column odd: 0 -> years 2024, 2025 (months 2, 4, 5, 6, 8, 10, 12); 1 -> year 2025." in text


def test_period_guard_fixture_idx_is_a_code_of_daily_only():
    facts = run("period", fixture_ctx(), columns=("idx", "scaled", "stamp_day"))
    codes = [s for s in sentences(facts) if "column" in s]
    assert len(codes) == 1 and codes[0].startswith("In table daily, column idx: 1 -> year 2025; 2 -> year 2025;")


# --- record_count_vs_stated ---

def test_record_count_stated_closest_table_and_difference():
    facts = run("record_count_vs_stated", fixture_ctx(), stated_counts=(240,))
    assert facts[0].sentence == ("The stated count 240 is closest to table hourly (237 rows); "
                                 "stated minus actual = 3.")
    assert facts[0].value == 3
    assert sentences(facts)[1:] == ["Table daily has 10 rows.", "Table hourly has 237 rows."]
    below = run("record_count_vs_stated", fixture_ctx(), stated_counts=(8, 237))
    assert below[0].sentence == "The stated count 8 is closest to table daily (10 rows); stated minus actual = -2."
    assert below[1].sentence == "The stated count 237 is closest to table hourly (237 rows); stated minus actual = 0."


def test_record_count_documents_state_a_count_within_one_percent():
    docs = (("readme", README_TEXT),
            ("notes.txt", "The hourly file holds 238 records, from 2025-03-01 to 2025-03-10, in 4 groups. 1,000 x."),
            ("meta.json", '{"record_count": 240, "rows": 237, "dates": 2025}'))
    facts = run("record_count_vs_stated", TypedContext(build_fixture(), documents=docs))
    text = sentences(facts)
    assert text[0] == "Document notes.txt states 238, about the 237 rows of table hourly (stated minus actual = 1)."
    assert text[1] == "Document meta.json states 237, about the 237 rows of table hourly (stated minus actual = 0)."
    # 240 is 1.27% above 237: not near enough; 4, 1000 and the parts of dates are not counts of records
    assert len(text) == 4 and text[2:] == ["Table daily has 10 rows.", "Table hourly has 237 rows."]


def test_record_count_edges():
    assert run("record_count_vs_stated", TypedContext(Tables({}))) == []
    empty = run("record_count_vs_stated", inline(e="a,b\n"), stated_counts=(0,))
    assert empty[0].sentence == "The stated count 0 is closest to table e (0 rows); stated minus actual = 0."


# --- row_flags ---

FLAG_DOCS = (("readme.md", "alarm: 0 = quiet, 1 = alert\nlevel: 1 = low, 2 = medium, 3 = high\n"),)


def flag_ctx():
    return TypedContext(Tables.from_csv_texts({
        "coarse": ("day,alarm,level,total\n2025-02-01,0,2,100\n2025-02-02,1,3,150\n"
                   "2025-02-03,0,2,120\n2025-02-04,0,1,90\n"),
        "fine": ("day,slot,alarm,level,v\n2025-02-02,0,1,3,5\n2025-02-02,1,1,3,6\n2025-02-02,2,1,2,7\n"
                 "2025-02-03,0,0,2,1\n")}), documents=FLAG_DOCS)


def test_row_flags_named_flag_first_with_legend_and_fine_comparison():
    facts = run("row_flags", flag_ctx(), dates=(D(2025, 2, 2),), flags=("level",))
    assert sentences(facts) == [
        "On 2025-02-02, level in table coarse is 3 (high).",
        "On 2025-02-02, alarm in table coarse is 1 (alert).",
        "On 2025-02-02, table fine (3 rows) differs from table coarse in: level (3, 2 vs 3); same for: alarm."]
    assert facts[0].value == "3"


def test_row_flags_automatic_columns_skip_unique_measures_and_two_dates():
    facts = run("row_flags", flag_ctx(), dates=(D(2025, 2, 3), D(2025, 2, 9)))
    assert sentences(facts) == [
        "On 2025-02-09, table coarse has no row.",
        "On 2025-02-03, alarm in table coarse is 0 (quiet).",
        "On 2025-02-03, level in table coarse is 2 (medium).",
        "On 2025-02-03, table fine (1 row) carries the same values as table coarse for: alarm, level."]


def test_row_flags_without_legend_without_fine_rows_and_blank_value():
    ctx = inline(c="day,flag,code\n2025-04-01,1,\n2025-04-02,0,3\n2025-04-03,1,3\n",
                 f="day,h,flag\n2025-04-02,0,0\n2025-04-02,1,0\n")
    facts = run("row_flags", ctx, dates=(D(2025, 4, 1),), columns=("code",))
    assert sentences(facts) == ["On 2025-04-01, code in table c is blank.", "On 2025-04-01, flag in table c is 1.",
                                "On 2025-04-01, table f has no rows."]


def test_row_flags_nothing_to_say():
    assert run("row_flags", flag_ctx()) == []
    assert run("row_flags", inline(p="a,b\n1,2\n"), dates=(D(2025, 1, 1),)) == []
    many = tuple(D(2025, 2, n) for n in (1, 2, 3))
    assert len(run("row_flags", flag_ctx(), dates=many)) <= 8


# --- index_meaning ---

def test_index_meaning_running_number_and_the_numbered_row_of_each_table():
    facts = run("index_meaning", fixture_ctx(), columns=("idx",), numbers=(("idx", 5.0),))
    assert sentences(facts) == [
        "In table daily, idx = 5 is the row of 2025-03-05.",
        "In table hourly, idx = 5 is the row of 2025-03-01 (slot 4).",
        "idx = 5 is not the same record in tables daily and hourly: table daily 2025-03-05; "
        "table hourly 2025-03-01 (slot 4).",
        "Tables daily and hourly share the date column stamp_day; it identifies a row of table daily alone and a "
        "row of table hourly together with slot.",
        "Column idx is a running record number in table daily (1 to 10) and in table hourly (1 to 237)."]
    assert facts[0].value == "2025-03-05" and facts[2].value == "no"


def test_index_meaning_automatic_columns_and_missing_number():
    facts = run("index_meaning", fixture_ctx())
    assert facts[0].sentence == ("Column idx is a running record number in table daily (1 to 10) "
                                 "and in table hourly (1 to 237).")
    assert len(facts) == 2
    missing = run("index_meaning", fixture_ctx(), numbers=(("records", 500),))
    assert sentences(missing)[:2] == ["In table daily, no row has idx = 500.", "In table hourly, no row has idx = 500."]
    assert len(missing) == 4


def test_index_meaning_same_record_and_not_running():
    ctx = inline(a="day,n,k\n2025-01-01,1,1\n2025-01-02,2,1\n2025-01-03,3,7\n",
                 b="day,n,k\n2025-01-01,1,2\n2025-01-02,5,3\n2025-01-03,6,4\n")
    facts = run("index_meaning", ctx, columns=("n", "k"), numbers=(("n", 1),))
    text = sentences(facts)
    assert text[:3] == ["In table a, n = 1 is the row of 2025-01-01.", "In table b, n = 1 is the row of 2025-01-01.",
                        "n = 1 is the same record in tables a and b: 2025-01-01."]
    assert text[3] == ("Tables a and b share the date column day; it identifies a row of table a alone and a row "
                       "of table b alone.")
    assert "Column n is a running record number in table a (1 to 3) but not in table b." in text
    assert "Column k is not a running record number in table a and table b." in text


def test_index_meaning_different_date_columns():
    ctx = inline(a="day,n\n2025-01-01,1\n2025-01-02,2\n", b="when,n\n2025-01-01,1\n2025-01-02,2\n")
    text = sentences(run("index_meaning", ctx))
    assert ("The date columns are day in table a and when in table b; they identify a row of table a alone and a "
            "row of table b alone.") in text


def test_index_meaning_edges():
    assert run("index_meaning", TypedContext(Tables({}))) == []
    one = inline(a="n,v\n1,5\n2,6\n")
    assert run("index_meaning", one, columns=("n",))[0].sentence == (
        "Column n is a running record number in table a (1 to 2).")
    odd = run("index_meaning", one, numbers=(("n", 2),), columns=("n",))
    assert odd[0].sentence == "In table a, n = 2 is row 2."


# --- identity ---

def test_identity_named_columns_each_table():
    facts = run("identity", fixture_ctx(), columns=("alpha", "beta", "gamma"))
    assert sentences(facts) == [
        "In table daily, gamma = alpha + beta holds in all 10 rows.",
        "In table hourly, gamma = alpha + beta fails in 1 of 237 rows (first: row 131, alpha=18, beta=24, gamma=43)."]
    assert facts[0].value == 0 and facts[1].value == 1


def test_identity_found_automatically_and_by_one_column():
    for named in ({}, {"measures": ("gamma",)}, {"columns": ("alpha", "beta", "nothing")}):
        facts = run("identity", fixture_ctx(), **named)
        assert facts[0].sentence == "In table daily, gamma = alpha + beta holds in all 10 rows."
        assert len(facts) == 2


def test_identity_none_found_and_missing_columns():
    facts = run("identity", fixture_ctx(), columns=("idx",))
    assert facts[0].sentence == ("No identity of the form c = a + b holds in at least 90% of the rows "
                                 "among the columns considered.")
    assert facts[0].value == "none"
    assert run("identity", TypedContext(Tables({})), columns=("a", "b", "c"))[0].value == "none"


def test_identity_with_blank_cells_floats_and_a_table_that_lacks_a_column():
    ctx = inline(t="day,a,b,c\n2025-01-01,1,2,3\n2025-01-02,2,,5\n2025-01-03,0.1,0.2,0.3\n2025-01-04,4,4,9\n",
                 u="day,a,b\n2025-01-01,1,1\n")
    facts = run("identity", ctx, columns=("a", "b", "c"))
    # holds in 2 of 3 rows with all three values: below 90%, still the best arrangement is reported
    assert sentences(facts) == ["In table t, c = a + b fails in 1 of 3 rows (first: row 4, a=4, b=4, c=9)."]


# --- agreement ---

def test_agreement_named_measures_answer_first_then_totals():
    facts = run("agreement", fixture_ctx(), measures=("alpha", "beta", "gamma"))
    assert sentences(facts) == [
        "For alpha, the per-date sums of tables daily and hourly differ on 1 of 10 shared dates: "
        "2025-03-07 (454 vs 444, diff 10).",
        "For beta, the per-date sums of tables daily and hourly agree on all 10 shared dates.",
        "For gamma, the per-date sums of tables daily and hourly differ on 2 of 10 shared dates: "
        "2025-03-06 (972 vs 973, diff -1); 2025-03-07 (1006 vs 996, diff 10).",
        "Total of alpha: 4044 in table daily, 4034 in table hourly.",
        "Total of beta: 5460 in table daily, 5460 in table hourly.",
        "Total of gamma: 9504 in table daily, 9495 in table hourly."]
    assert [f.value for f in facts[:3]] == [1, 0, 2]


def test_agreement_all_shared_measures_when_none_named():
    facts = run("agreement", fixture_ctx())
    assert len(facts) == 8
    assert facts[0].sentence.startswith("For alpha, the per-date sums")
    assert any(s.startswith("For idx, the per-date sums") and "differ on 10 of 10" in s for s in sentences(facts))


def test_agreement_lists_at_most_five_dates_floats_and_unknown_measures():
    days = [f"2025-02-{n:02d}" for n in range(1, 8)]
    ctx = inline(c="day,v,w\n" + "\n".join(f"{d},1,0.1" for d in days) + "\n",
                 f="day,h,v,w\n" + "\n".join(f"{d},{h},1,0.15" for d in days for h in (0, 1)) + "\n")
    facts = run("agreement", ctx, measures=("v", "w", "ghost"))
    assert facts[0].value == 7
    assert facts[0].sentence.endswith("; and 2 more.")
    assert facts[0].sentence.count("diff -1") == 5
    assert facts[1].sentence.startswith("For w, the per-date sums of tables c and f differ on 7 of 7 shared dates")
    assert "(0.10 vs 0.30, diff -0.20)" in facts[1].sentence
    sums = run("agreement", inline(c="day,w\n2025-02-01,0.3\n", f="day,h,w\n2025-02-01,0,0.1\n2025-02-01,1,0.2\n"),
               measures=("w",))
    assert sums[0].sentence == "For w, the per-date sums of tables c and f agree on all 1 shared date."


def test_agreement_edges():
    assert run("agreement", fixture_ctx(), measures=("ghost",)) == []
    assert run("agreement", inline(c="day,v\n2025-01-01,1\n")) == []
    no_shared = run("agreement", inline(c="day,v\n2025-01-01,1\n", f="day,h,v\n2025-01-05,0,1\n2025-01-05,1,1\n"))
    assert no_shared[0].sentence == "For v, tables c and f share no date."
    assert no_shared[0].value == "none"


# --- grid_overall: what the documents say about missing values ---

def test_grid_overall_adds_the_statements_of_the_documents_about_missing_values_after_the_absent_pairs():
    docs = (("readme.txt", "Notes on the files.\nThe notes report that no value is missing from either file.\nThe rows are sorted."),
            ("meta.json", '{"note": "A missing reading is left out, not zero."}'))
    facts = run("grid_overall", fixture_ctx(docs))
    assert facts[0].value == 3 and facts[1].name == "what the documents say about missing values"
    assert facts[1].sentence == ('Document readme.txt says: "The notes report that no value is missing from either file."; '
                                 'meta.json states: note = A missing reading is left out, not zero.')
    assert sentences(facts)[2].startswith("2 dates of table hourly lack some labels")


def test_grid_overall_without_such_a_statement_or_without_documents_is_unchanged():
    plain = fixture_ctx((("readme.txt", "Notes on the files.\nThe rows are sorted."),))
    assert not any("missing values" in f.name for f in run("grid_overall", plain))
    assert not any("missing values" in f.name for f in run("grid_overall", fixture_ctx()))
    only_coarse = inline(c="day,v\n2025-01-01,1\n2025-01-03,\n")
    facts = run("grid_overall", TypedContext(only_coarse.tables, documents=(("n.txt", "Missing values are blank.\n"),)))
    assert facts[0].name == "what the documents say about missing values"
    assert "\n" not in facts[0].sentence and "\t" not in facts[0].sentence


# --- the answer comes first (D2) ---

def test_date_grid_puts_the_first_and_last_label_first_when_the_part_asks_for_them():
    asked = GRID_TYPES["date_grid"](fixture_ctx(), PartQuery("Name the earliest and the latest label on 4 March.",
                                                              dates=(D(2025, 3, 4),)))
    assert sentences(asked)[0] == "On 2025-03-04, the first label present in table hourly is 0 and the last is 23."
    assert asked[1].value == 22 and "absent labels: 3-4" in asked[1].sentence
    latest = GRID_TYPES["date_grid"](fixture_ctx(), PartQuery("Which is the latest slot on 4 March?",
                                                               dates=(D(2025, 3, 4),)))
    assert latest[0].name.startswith("first and last label")
    plain = GRID_TYPES["date_grid"](fixture_ctx(), PartQuery("Which slots are missing on 4 March?",
                                                              dates=(D(2025, 3, 4),)))
    assert plain[0].value == 22
    nothing_present = GRID_TYPES["date_grid"](fixture_ctx(), PartQuery("What is the first slot on 2030-01-01?",
                                                                       dates=(D(2030, 1, 1),)))
    assert nothing_present[0].value == 0


def test_period_puts_the_code_mapping_of_a_named_column_first_and_the_ranges_otherwise():
    base = inline(c="day,year_code\n2024-07-05,1\n2025-07-09,2\n")
    named = run("period", base, columns=("year_code",))
    assert named[0].name.startswith("year of each code of column year_code") and named[1].name == "period of table c"
    other = run("period", base, columns=("nothing",))
    assert other[0].name == "period of table c"


# --- round 2: a JSON field about missing values, the order of the first facts, balanced sentences ---

def test_grid_overall_counts_a_json_field_about_missing_values_and_renders_it_as_stated():
    docs = (("meta.json", '{"title": "Sample", "has_missing_values": false, "nullable": {"alpha": true}}'),)
    facts = run("grid_overall", fixture_ctx(docs))
    assert facts[1].name == "what the documents say about missing values"
    assert facts[1].sentence == "meta.json states: has_missing_values = false; meta.json states: nullable.alpha = true."
    assert facts[1].value == 2


def test_period_puts_the_range_first_when_the_part_asks_for_it_before_the_code():
    ctx = fixture_ctx()
    code_first = GRID_TYPES["period"](ctx, PartQuery("What year does each code of idx map to, and over which period?",
                                                    columns=("idx",)))
    assert code_first[0].name.startswith("year of each code")
    range_first = GRID_TYPES["period"](ctx, PartQuery("Over which period do the tables run, and what year does each "
                                                     "code of idx map to?", columns=("idx",)))
    assert range_first[0].name == "period of table daily"
    assert any(f.name.startswith("year of each code") for f in range_first)
    plain = GRID_TYPES["period"](ctx, PartQuery("What are the codes of idx?", columns=("idx",)))
    assert plain[0].name.startswith("year of each code")


def test_date_grid_orders_the_counts_and_the_first_and_last_label_by_the_part():
    day = (D(2025, 3, 4),)
    counts = GRID_TYPES["date_grid"](fixture_ctx(), PartQuery("Count the rows absent on 4 March, then name the "
                                                              "earliest and latest label.", dates=day))
    assert counts[0].name == "rows of table hourly on 2025-03-04"
    edges = GRID_TYPES["date_grid"](fixture_ctx(), PartQuery("Name the earliest and latest label on 4 March, then "
                                                             "count the rows absent.", dates=day))
    assert edges[0].name.startswith("first and last label")


def _balanced(text):
    depth = 0
    for char in text:
        depth += (char == "(") - (char == ")")
        if depth < 0:
            return False
    return depth == 0


def test_no_sentence_of_a_grid_type_has_unbalanced_parentheses():
    docs = (("guide.txt", "mode: 1 = idle\n= 2031).\nA missing value was 2031).\nEach day is aggregated (daily)).\n"),
            ("meta.json", '{"note": "missing reading = 2031)"}'))
    query = PartQuery("What is the first period? Which code is missing?", dates=(D(2025, 3, 4), D(2025, 3, 7)),
                      columns=("alpha", "idx"), measures=("alpha",), flags=("idx",), numbers=(("idx", 5.0),),
                      stated_counts=(240,), row_position="first")
    for name, function in GRID_TYPES.items():
        for fact in function(fixture_ctx(docs), query):
            assert _balanced(fact.sentence), (name, fact.sentence)


def test_grid_overall_keeps_the_blank_cells_of_every_table_inside_the_limit_of_facts():
    ctx = inline(c="day,v\n2025-01-01,1\n2025-01-04,\n",
                 f="day,h,v\n2025-01-01,0,1\n2025-01-01,1,2\n2025-01-03,0,3\n2025-01-07,0,\n")
    texts = sentences(run("grid_overall", ctx))
    assert "Blank cells: c 1 (v 1), f 1 (v 1)." in texts
    assert sum(t.startswith("Blank cells") for t in texts) == 1


def test_identity_with_many_named_columns_tries_only_the_limit_of_them_and_stops_early():
    from dataclasses import replace

    from genai_skopje.tables.base import TableLimits
    import genai_skopje.tables.typed_grid as grid

    count = 30
    header = "day," + ",".join(f"c{i}" for i in range(count))
    rows = [f"2025-01-{d:02d}," + ",".join(str(d * (i + 1) + i * i) for i in range(count)) for d in range(1, 9)]
    ctx = TypedContext(Tables.from_csv_texts({"t": header + "\n" + "\n".join(rows) + "\n"}),
                       limits=replace(TableLimits(), max_identity_columns=4))
    tried = []
    original = grid._evaluate
    grid._evaluate = lambda *args, **kwargs: tried.append(args[2]) or original(*args, **kwargs)
    try:
        names = tuple(f"c{i}" for i in range(count))
        facts = GRID_TYPES["identity"](ctx, PartQuery("Which identity holds?", columns=names))
    finally:
        grid._evaluate = original
    assert facts and len(tried) <= 4 * 3 * 2 + 4 * 3 * 2
    assert all({"c4", "c5"}.isdisjoint(t) for t in tried)
    rows = [f"2025-01-{d:02d},{d},{d},{d * 7}" for d in range(1, 9)]
    broken = TypedContext(Tables.from_csv_texts({"t": "day,a,b,c\n" + "\n".join(rows) + "\n"}))
    assert grid._evaluate(broken, "t", ("a", "b", "c"), 0.9) is None
    assert grid._evaluate(broken, "t", ("a", "b", "c")) == (8, 8, 0)


# --- one answer fact per asked item first (3.12.2026) ---

def test_row_flags_gives_the_named_flags_of_every_date_before_the_others():
    ctx = flag_ctx()
    facts = run("row_flags", ctx, dates=(D(2025, 2, 2), D(2025, 2, 3)), flags=("level",))
    assert sentences(facts)[:2] == ["On 2025-02-02, level in table coarse is 3 (high).",
                                    "On 2025-02-03, level in table coarse is 2 (medium)."]
    assert [f.name for f in facts[2:4]] == ["alarm in table coarse on 2025-02-02", "alarm in table coarse on 2025-02-03"]
    by_question = GRID_TYPES["row_flags"](ctx, PartQuery("What are they?", dates=(D(2025, 2, 2),),
                                                         question_columns=("alarm",)))
    assert by_question[0].name == "alarm in table coarse on 2025-02-02"


def test_grid_overall_orders_the_items_by_the_words_of_the_part():
    docs = (("n.txt", "A missing value is left blank.\n"),)
    ctx = fixture_ctx(docs)
    blank_first = GRID_TYPES["grid_overall"](ctx, PartQuery("How many blank cells are there, and which dates lack "
                                                           "labels?"))
    assert [f.name for f in blank_first[:2]] == ["blank cells", "dates of table hourly that lack some slot labels"]
    docs_first = GRID_TYPES["grid_overall"](ctx, PartQuery("What do the documents say, and how many pairs are absent?"))
    assert [f.name for f in docs_first[:2]] == ["what the documents say about missing values",
                                                "absent (date, slot) pairs in table hourly"]


def test_period_keeps_the_range_the_count_and_the_code_mapping_within_the_first_three_facts():
    ctx = fixture_ctx()
    asked = GRID_TYPES["period"](ctx, PartQuery("How many rows has each table, over which period, and what year "
                                                "does each code of idx map to?", columns=("idx",)))
    assert [f.name.split(" of ")[0] for f in asked[:3]] == ["rows and distinct dates", "period", "year"]
    assert asked[0].name.endswith("table daily") and asked[1].name.endswith("table daily")
    assert len(asked) >= 5


# --- the order of the facts by the part (1.12.2026) ---

def test_row_flags_orders_the_named_flags_by_the_part_not_by_the_extraction():
    facts = GRID_TYPES["row_flags"](flag_ctx(), PartQuery("What are the level and the alarm on 2 February?",
                                                          dates=(D(2025, 2, 2),), flags=("alarm", "level")))
    assert [f.name for f in facts[:2]] == ["level in table coarse on 2025-02-02", "alarm in table coarse on 2025-02-02"]


def test_row_flags_counts_the_coded_weekday_column_as_named_when_the_part_asks_for_the_weekday():
    ctx = TypedContext(Tables.from_csv_texts({
        "coarse": ("day,alarm,wd,level,total\n2025-02-01,0,6,2,100\n2025-02-02,1,7,3,150\n"
                   "2025-02-03,0,1,2,120\n2025-02-04,0,2,1,90\n")}),
        glossary={"wd": "code of the day of the week"})
    asked = GRID_TYPES["row_flags"](ctx, PartQuery("What are the level and the day of the week on 2 February?",
                                                   dates=(D(2025, 2, 2),), flags=("level",)))
    assert [f.name for f in asked[:2]] == ["level in table coarse on 2025-02-02", "wd in table coarse on 2025-02-02"]
    plain = GRID_TYPES["row_flags"](ctx, PartQuery("What is the level on 2 February?", dates=(D(2025, 2, 2),),
                                                   flags=("level",)))
    assert plain[1].name == "alarm in table coarse on 2025-02-02"


def test_period_puts_the_range_the_code_mapping_and_the_records_first_in_the_order_the_part_asks():
    ctx = fixture_ctx()
    first = GRID_TYPES["period"](ctx, PartQuery("Give the date range, the code mapping of idx and the number of "
                                                "records in the coarse table.", columns=("idx",)))
    assert [f.name for f in first[:3]] == ["period of table daily", "year of each code of column idx in table daily",
                                           "rows and distinct dates of table daily"]
    records_first = GRID_TYPES["period"](ctx, PartQuery("Report the records, the dates covered and the code mapping "
                                                        "of idx.", columns=("idx",)))
    assert [f.name for f in records_first[:3]] == ["rows and distinct dates of table daily", "period of table daily",
                                                   "year of each code of column idx in table daily"]
    assert first[3].name == "period of table hourly"
