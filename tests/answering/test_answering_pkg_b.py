"""Package B on the SQL route (25.11.2026): fewer zero answers from dates compared as text, failing SQL, arithmetic
done outside SQL and give-ups while SQL returned rows. Every part has its own switch; off, the route is the base's.
Invented sources and questions; the model is the fake server."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from answering.answerfixtures import chat, ready, reply, run_settings
from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.budget import check_run_log
from genai_skopje.config import ConfigError
from genai_skopje.dataset import Question, Source
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture

PERMITS = b"permit,district,issued,area\nP1,Centar,13/2/2008,120\nP2,Aerodrom,1/3/2008,80\nP3,Centar,25/12/2009,40\n"


def _write_source(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    full = data_dir / "sources" / name
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def _sql(payload: dict) -> object:
    return chat(json.dumps(payload, ensure_ascii=False))


def _query(query: str) -> object:
    return _sql({"action": "sql", "query": query})


def _answer(text: str) -> object:
    return _sql({"action": "answer", "text": text})


def _run(tmp_path: Path, fake: FakeServer, question: Question, *replies: object, raw: bytes = PERMITS,
         name: str = "permits.csv", **answering: object) -> tuple[dict, dict, list[str]]:
    """The prediction and the answer line of one question with the SQL agent, and the user prompt of each chat."""
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    source = _write_source(data_dir, name, raw, "S_PM")
    ready(fake, *replies)
    settings = run_settings(fake.url, agent=True, sql_agent=True, sql_think=False, **answering)
    inputs = RunInputs(data_dir, tmp_path / "cache", {"S_PM": source}, settings, load_prompts(), "a" * 40, "gpu", "p")
    code = run_questions([question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                         out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None)
    assert code == 0
    assert check_run_log(out_dir / "run.jsonl") == []
    preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
    lines = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    answer_line = next(entry for entry in lines if entry["type"] == "answer")
    prompts = [body["messages"][1]["content"] for body in fake.bodies("/api/chat")]
    return preds[question.id], answer_line, prompts


def _question(text: str, context: str = "", qid: str = "q1") -> Question:
    return Question(qid, "c1", "permits", text, context, ("S_PM",))


def _local(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(text, encoding="utf-8")
    return path


SWITCHES = ["sql_date_iso_columns", "question_values", "expected_answer_type", "sql_auto_repair",
            "share_hundred_hint", "answer_check_number_from_sql", "answer_check_gave_up_with_rows",
            "answer_check_question_types", "answer_check_share_extreme"]


@pytest.mark.parametrize("name", SWITCHES)
def test_every_switch_of_package_b_is_on_by_default(name: str) -> None:
    assert getattr(load_answering_settings(), name) is True


@pytest.mark.parametrize("name", SWITCHES)
@pytest.mark.parametrize("value", ["1", '"true"'])
def test_every_switch_of_package_b_is_true_or_false(tmp_path: Path, name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=rf"\[answering\] {name} must be true or false"):
        load_answering_settings(_local(tmp_path, f"[answering]\n{name} = {value}\n"))


# Step 1: the store of the run makes the ISO column when its switch is on.

def test_the_run_shows_the_iso_column_of_dates_in_the_schema(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question("How many permits were issued in Centar?"),
                         _query("SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar'"),
                         _answer("2 permits were issued in Centar."))

    assert "issued_iso" in prompts[0]


def test_the_run_without_the_switch_has_no_iso_column(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question("How many permits were issued in Centar?"),
                         _query("SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar'"),
                         _answer("2 permits were issued in Centar."), sql_date_iso_columns=False)

    assert "issued_iso" not in prompts[0]


# Step 1b: the values of the question go below it, read in the order of the source's dates.

COUNT_AFTER = "How many permits were issued after 1/3/2008 in Centar?"


def test_the_values_of_the_question_go_below_it(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question(COUNT_AFTER),
                         _query("SELECT COUNT(*) AS n FROM permits WHERE issued_iso > '2008-03-01'"),
                         _answer("1 permit was issued."), expected_answer_type=False)

    assert (f"{COUNT_AFTER}\nValues in the question: 1/3/2008 = 2008-03-01 (day-first, as the dates of the source)"
            "\n\nAll sources") in prompts[0]


def test_guard_without_the_switch_the_question_is_as_before(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with question_values = false the question part of the prompt is that of the base.
    _, _, prompts = _run(tmp_path, fake, _question(COUNT_AFTER),
                         _query("SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar'"),
                         _answer("2 permits were issued."), question_values=False, expected_answer_type=False)

    assert prompts[0].startswith(f"Question and instructions:\n{COUNT_AFTER}\n\nAll sources of this question:")


# Step 1c: the expected type of answer goes below the question and into the answer check.

NUMBER_OF = "What is the number of permits in Centar?"
CENTAR = "SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar'"


def test_the_expected_answer_goes_below_the_question(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question(COUNT_AFTER), _query(CENTAR), _answer("2 permits."))

    assert "(day-first, as the dates of the source)\nExpected answer: integer count\n\nAll sources" in prompts[0]


def test_a_fraction_for_an_expected_count_is_repaired(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question(NUMBER_OF), _query(CENTAR),
                               _answer("There are 2.5 permits."), _answer("There are 2 permits."),
                               answer_check_number_from_sql=False)

    assert pred["answer"] == "There are 2 permits." and len(prompts) == 3
    assert "the count is negative or not a whole number" in prompts[2]
    assert line["counters"]["answer_check_rejects"] == ["count_not_integer"]


def test_a_percentage_without_a_number_is_repaired(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question("What percentage of the permits is in Centar?"),
                               _query("SELECT COUNT(*) * 100.0 / (SELECT COUNT(*) FROM permits) AS pct FROM permits "
                                      "WHERE district = 'Centar'"),
                               _answer("Most of them."), _answer("66.67 % of the permits are in Centar."))

    assert pred["answer"] == "66.67 % of the permits are in Centar." and len(prompts) == 3
    assert "asks for a percentage, but the answer has no number" in prompts[2]
    assert line["counters"]["answer_check_rejects"] == ["type_mismatch"]


def test_guard_without_the_switch_there_is_no_expected_answer(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with expected_answer_type = false the prompt has no such line and the check is that of package A.
    pred, line, prompts = _run(tmp_path, fake, _question(NUMBER_OF), _query(CENTAR),
                               _answer("There are 2.5 permits."), expected_answer_type=False,
                               answer_check_number_from_sql=False)

    assert pred["answer"] == "There are 2.5 permits." and len(prompts) == 2
    assert "Expected answer" not in prompts[0] and line["counters"]["answer_check_rejects"] == []


# Step 3: a failing query gets one small repair without a model call.

TYPO = "SELECT COUNT(*) AS n FROM permits WHERE distrct = 'Centar'"


@pytest.mark.parametrize("value, error", [("0.0", ""), ("1.0", ""), ("1.5", "must be between 0 and 1"),
                                          ("-0.1", "must be between 0 and 1"), ('"0.9"', "must be a finite number")])
def test_the_column_similarity_of_a_repair_is_a_ratio(tmp_path: Path, value: str, error: str) -> None:
    config = _local(tmp_path, f"[answering]\nsql_auto_repair_column_similarity = {value}\n")
    if not error:
        assert load_answering_settings(config).sql_auto_repair_column_similarity == float(value)
    else:
        with pytest.raises(ConfigError, match=rf"sql_auto_repair_column_similarity {error}"):
            load_answering_settings(config)


def test_the_column_similarity_is_085_by_default() -> None:
    assert load_answering_settings().sql_auto_repair_column_similarity == 0.85


def test_a_repaired_query_runs_and_the_model_is_told(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question("How many permits were issued in Centar?"),
                               _query(TYPO), _answer("2 permits were issued in Centar."))

    assert pred["answer"] == "2 permits were issued in Centar." and len(prompts) == 2
    assert "NOTE (auto_repair): replaced distrct with district\nn\n2" in prompts[1]
    counters = line["counters"]
    assert counters["sql_auto_repairs"] == 1 and counters["sql_ok"] == 1 and counters["sql_errors"] == 0
    assert line["calls"] == 2


def test_a_repair_that_fails_again_reports_the_original_error(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, _question("How many permits were issued in Centar?"),
                            _query("SELECT COUNT(*) AS n FROM permits WHERE nope IN ('P1', 'P2'"),
                            _query(TYPO.replace("distrct", "district")), _answer("2 permits."))

    assert "ERROR (syntax)" in prompts[1] and "auto_repair" not in prompts[1]
    counters = line["counters"]
    assert counters["sql_auto_repairs"] == 0 and counters["sql_errors"] == 1
    assert counters["sql_error_codes"] == ["syntax"]


def test_guard_without_the_switch_the_error_goes_to_the_model(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with sql_auto_repair = false the failing query is reported as before and nothing is counted.
    _, line, prompts = _run(tmp_path, fake, _question("How many permits were issued in Centar?"),
                            _query(TYPO), _query(TYPO.replace("distrct", "district")), _answer("2 permits."),
                            sql_auto_repair=False)

    assert "ERROR (no_such_column)" in prompts[1] and "sql_auto_repairs" not in line["counters"]


def test_a_query_without_a_repair_reports_its_error(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, _question("How many permits were issued in Centar?"),
                            _query("SELECT nope FROM permits"), _query(CENTAR), _answer("2 permits."))

    assert "ERROR (no_such_column)" in prompts[1] and "auto_repair" not in prompts[1]
    assert line["counters"]["sql_auto_repairs"] == 0


def test_a_file_of_several_tables_used_as_a_table_gets_a_hint(tmp_path: Path, fake: FakeServer) -> None:
    import io as _io
    import zipfile

    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("permits.csv", PERMITS)
        archive.writestr("parks.csv", b"park,trees\nCentral,42\n")
    _, line, prompts = _run(tmp_path, fake, _question("How many permits were issued in Centar?"),
                            _query("SELECT COUNT(*) AS n FROM pack.zip"), _query(CENTAR), _answer("2 permits."),
                            raw=buf.getvalue(), name="pack.zip")

    assert "Hint: pack.zip holds the tables" in prompts[1] and line["counters"]["sql_auto_repairs"] == 0


# Step 4: a share of exactly 100 % gets a hint on where the condition goes.

SHARE = "What percentage of the permits is in Centar?"
FULL_SHARE = "SELECT COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits WHERE district = 'Centar'"
HINT = "NOTE (share_hundred)"


def test_a_share_of_100_gets_the_hint(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question(SHARE), _query(FULL_SHARE), _answer("100 %."))

    assert HINT in prompts[1] and "SUM(CASE WHEN … THEN 1 ELSE 0 END) * 100.0 / COUNT(*)" in prompts[1]


def test_a_ratio_of_1_in_a_share_column_gets_the_hint(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question("What share of the permits is in Centar?"),
                         _query("SELECT COUNT(*) * 1.0 / COUNT(*) AS share FROM permits WHERE district = 'Centar'"),
                         _answer("1.0 of the permits."))

    assert HINT in prompts[1]


def test_100_without_a_share_question_gets_no_hint(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question("How large is the area of the permits in Centar?"),
                         _query(FULL_SHARE), _answer("100 m²."))

    assert HINT not in prompts[1]


def test_a_share_below_100_gets_no_hint(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question(SHARE),
                         _query("SELECT 57.0 AS pct, COUNT(*) AS n FROM permits WHERE district = 'Centar'"),
                         _answer("57 %."))

    assert HINT not in prompts[1]


def test_guard_without_the_switch_a_share_of_100_gets_no_hint(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with share_hundred_hint = false the result is shown as before.
    _, _, prompts = _run(tmp_path, fake, _question(SHARE), _query(FULL_SHARE), _answer("100 %."),
                         share_hundred_hint=False)

    assert HINT not in prompts[1]


# Step 5: the main number of an answer must come from SQL when SQL returned rows.

TOTAL = "What is the total area of the permits in Centar?"
ROWS = "SELECT _row, area FROM permits WHERE district = 'Centar'"


def test_a_number_computed_in_text_is_repaired(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question(TOTAL), _query(ROWS), _answer("The total area is 160 m²."),
                               _query("SELECT SUM(area) AS total FROM permits WHERE district = 'Centar'"),
                               _answer("The total area is 160 m²."))

    assert pred["answer"] == "The total area is 160 m²." and len(prompts) == 4
    assert "compute this number in SQL and quote it" in prompts[2]
    assert line["counters"]["answer_check_rejects"] == ["number_not_from_sql"]


def test_a_percentage_from_a_sql_ratio_counts_as_from_sql(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question(SHARE),
                               _query("SELECT COUNT(*) * 1.0 / (SELECT COUNT(*) FROM permits) AS ratio FROM permits "
                                      "WHERE district = 'Centar'"),
                               _answer("66.67 % of the permits are in Centar."))

    assert pred["answer"] == "66.67 % of the permits are in Centar." and len(prompts) == 2
    assert line["counters"]["answer_check_rejects"] == []


def test_guard_without_the_switch_a_number_computed_in_text_is_kept(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with answer_check_number_from_sql = false the answer is that of package A.
    pred, line, prompts = _run(tmp_path, fake, _question(TOTAL), _query(ROWS), _answer("The total area is 160 m²."),
                               answer_check_number_from_sql=False)

    assert pred["answer"] == "The total area is 160 m²." and len(prompts) == 2
    assert line["counters"]["answer_check_rejects"] == []


# Step 6: an answer that gives up while SQL returned rows gets a repair.

def test_the_give_up_phrases_are_a_list_of_text(tmp_path: Path) -> None:
    assert "not available" in load_answering_settings().answer_check_give_up_phrases
    with pytest.raises(ConfigError, match="answer_check_give_up_phrases must be a list of non-empty strings"):
        load_answering_settings(_local(tmp_path, '[answering]\nanswer_check_give_up_phrases = ["cannot", " "]\n'))


def test_a_give_up_with_rows_is_repaired(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question(TOTAL), _query(ROWS), _answer("The data is not available."),
                               _answer("The areas are 120 m² and 40 m²."))

    assert pred["answer"] == "The areas are 120 m² and 40 m²." and len(prompts) == 3
    assert "SQL returned 2 rows; answer from them or say which part is missing" in prompts[2]
    assert line["counters"]["answer_check_rejects"] == ["gave_up_with_rows"]


def test_an_answer_with_a_number_is_no_give_up(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question(TOTAL), _query(ROWS),
                               _answer("The total cannot be given, but the areas are 120 m² and 40 m²."))

    assert len(prompts) == 2 and line["counters"]["answer_check_rejects"] == []


def test_guard_without_the_switch_a_give_up_is_kept(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with answer_check_gave_up_with_rows = false the give-up is the answer, as in package A.
    pred, line, prompts = _run(tmp_path, fake, _question(TOTAL), _query(ROWS), _answer("The data is not available."),
                               answer_check_gave_up_with_rows=False)

    assert pred["answer"] == "The data is not available." and len(prompts) == 2


def test_an_answer_cited_from_a_document_is_no_give_up(tmp_path: Path, fake: FakeServer) -> None:
    from packing.packingfixtures import xlsx

    raw = xlsx({"Supply": {1: ["Quarter", "GWh"], 2: ["Q1 2026", "[x]"]},
                "Notes": {1: ["Note", "Text"], 2: ["1", "Symbol [x] means data not available for this quarter."]}})
    text = "Symbol [x] means data not available for Q1 2026."
    pred, line, prompts = _run(
        tmp_path, fake, _question("What does [x] mean in Supply for Q1 2026?"),
        _query("SELECT _row, quarter, gwh FROM supply"),
        _sql({"action": "answer", "text": text,
              "doc_citations": [{"label": "D1", "claim": "Symbol [x] means data not available"}]}),
        raw=raw, name="uk_grid.xlsx")

    assert pred["answer"] == text and len(prompts) == 2 and line["counters"]["answer_check_rejects"] == []


# Review 1 (25.11.2026), fix 1: the repair of a give-up needs no number.

def test_a_repair_of_a_give_up_without_a_number_is_the_answer(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question("Which district holds the permit P3?"),
                               _query("SELECT _row, permit, district FROM permits WHERE permit = 'P3'"),
                               _answer("The data is not available."), _answer("Centar."))

    assert pred["answer"] == "Centar." and len(prompts) == 3
    assert line["counters"]["answer_check_rejects"] == ["gave_up_with_rows"]


def test_a_repair_that_gives_up_again_keeps_the_first_answer(tmp_path: Path, fake: FakeServer) -> None:
    pred, _, prompts = _run(tmp_path, fake, _question("Which district holds the permit P3?"),
                            _query("SELECT _row, permit, district FROM permits WHERE permit = 'P3'"),
                            _answer("The data is not available."), _answer("It cannot be found in the data."))

    assert pred["answer"] == "The data is not available." and len(prompts) == 3


# Review 1, fix 2: a real Yes or No answer is never sent back as a give-up.

def test_a_no_answer_with_a_give_up_word_is_the_answer(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question("Can a permit be issued in Aerodrom for P3?"),
                               _query("SELECT _row, permit, district FROM permits WHERE permit = 'P3'"),
                               _answer("No, such a permit cannot be issued in Aerodrom."))

    assert pred["answer"] == "No, such a permit cannot be issued in Aerodrom." and len(prompts) == 2
    assert line["counters"]["answer_check_rejects"] == []


# Review 1, fix 8: the count of the rows SQL returned is a number from SQL.

def test_a_count_of_the_rows_shown_is_from_sql(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question("How many permits were issued in Centar?"),
                               _query("SELECT _row, permit FROM permits WHERE district = 'Centar'"),
                               _answer("2 permits were issued in Centar."))

    assert pred["answer"] == "2 permits were issued in Centar." and len(prompts) == 2
    assert line["counters"]["answer_check_rejects"] == []


# Review 1, fix 9: 100 is a full share only in a share column or from a division.

PARKS = b"permit,district,issued,area\n" + b"".join(
    f"P{i},{'Centar' if i <= 100 else 'Aerodrom'},13/2/2008,{i}\n".encode() for i in range(1, 251))


def test_a_plain_count_of_100_gets_no_share_hint(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question("What percentage of the 250 parks have benches?"),
                         _query("SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar'"), _answer("40 %."),
                         raw=PARKS)

    assert "n\n100" in prompts[1] and HINT not in prompts[1]


def test_a_division_of_100_gets_the_share_hint(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question("What percentage of the 250 parks have benches?"),
                         _query("SELECT SUM(CASE WHEN district = 'Centar' THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS v "
                                "FROM permits WHERE district = 'Centar'"), _answer("100 %."), raw=PARKS)

    assert HINT in prompts[1]


def test_the_share_columns_are_a_list_of_words(tmp_path: Path) -> None:
    assert load_answering_settings().share_hundred_column_words == ("pct", "percent", "share", "ratio", "proportion")
    with pytest.raises(ConfigError, match="share_hundred_column_words must be a list of non-empty strings"):
        load_answering_settings(_local(tmp_path, '[answering]\nshare_hundred_column_words = [""]\n'))


def test_guard_a_text_beside_a_share_of_100_still_gets_the_hint(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: a text value of the row is skipped, the share next to it is read.
    _, _, prompts = _run(tmp_path, fake, _question(SHARE),
                         _query("SELECT 'Centar' AS district, COUNT(*) * 100.0 / COUNT(*) AS pct FROM permits "
                                "WHERE district = 'Centar'"), _answer("100 %."))

    assert HINT in prompts[1]


# Review 2 (25.11.2026), fix A2: share words are whole parts of a column name; "/" in a comment is no division.

def test_share_words_match_whole_parts_of_a_column_name() -> None:
    from genai_skopje.sql.agent import _full_share
    from genai_skopje.sql.engine import SqlResult

    words = ("pct", "percent", "share", "ratio", "proportion")
    for column in ("registration_count", "registrations", "duration_days", "operation"):
        assert not _full_share(SHARE, SqlResult(True, columns=(column,), rows=((1,),)), "SELECT 1", words), column
        assert not _full_share(SHARE, SqlResult(True, columns=(column,), rows=((100,),)), "SELECT 1", words), column
    for column in ("share", "share_of_total", "pct", "Ratio 2020"):
        assert _full_share(SHARE, SqlResult(True, columns=(column,), rows=((1,),)), "SELECT 1", words), column


def test_a_slash_in_a_comment_is_no_division() -> None:
    from genai_skopje.sql.agent import _full_share
    from genai_skopje.sql.engine import SqlResult

    words = ("pct", "share")
    result = SqlResult(True, columns=("n",), rows=((100,),))
    for query in ("SELECT COUNT(*) AS n FROM permits -- per 100 / all\n", "SELECT /* a/b */ COUNT(*) AS n FROM t",
                  "SELECT COUNT(*) AS n FROM t WHERE note = 'a/b'"):
        assert not _full_share(SHARE, result, query, words), query
    assert _full_share(SHARE, result, "SELECT 200 / 2 AS n -- note", words)


# Review 2, fix A3: the yes/no exemption reads the question itself, whatever expected_answer_type is.

def test_an_answer_to_a_yes_no_question_is_no_give_up_without_the_expected_type(tmp_path: Path,
                                                                                fake: FakeServer) -> None:
    text = "Data on oak trees is not available for Centar."
    pred, line, prompts = _run(tmp_path, fake, _question("Is data on oak trees available for Centar?"),
                               _query(ROWS), _answer(text), expected_answer_type=False)

    assert pred["answer"] == text and len(prompts) == 2 and line["counters"]["answer_check_rejects"] == []


# Owner, 25.11.2026 („измери ги двете на .19“): with answer_check_question_types = false, the checks guessed from the
# question text are hints only and never send an answer back; the checks of the data stay.

HOW_MANY = "How many permits were issued in Centar?"
TWELVE_AND_A_HALF = "SELECT COUNT(*) * 6.25 AS n FROM permits WHERE district = 'Centar'"


def test_without_question_types_a_fraction_for_how_many_is_kept(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question(HOW_MANY), _query(TWELVE_AND_A_HALF), _answer("12.5 permits."),
                               _answer("12 permits."), answer_check_question_types=False)

    assert pred["answer"] == "12.5 permits." and len(prompts) == 2
    assert line["counters"]["answer_check_rejects"] == []
    assert "Expected answer: integer count" in prompts[0]


def test_without_question_types_a_percentage_without_a_number_is_kept(tmp_path: Path, fake: FakeServer) -> None:
    pred, _, prompts = _run(tmp_path, fake, _question("What percentage of the permits is in Centar?"),
                            _query("SELECT COUNT(*) * 100.0 / (SELECT COUNT(*) FROM permits) AS pct FROM permits "
                                   "WHERE district = 'Centar'"),
                            _answer("Most of them."), _answer("66.67 %."), answer_check_question_types=False)

    assert pred["answer"] == "Most of them." and len(prompts) == 2
    assert "Expected answer: percentage" in prompts[0]


def test_guard_with_question_types_a_fraction_for_how_many_is_repaired(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: the default, true, is the behaviour before the switch.
    pred, line, prompts = _run(tmp_path, fake, _question(HOW_MANY), _query(TWELVE_AND_A_HALF), _answer("12.5 permits."),
                               _answer("12 permits."))

    assert pred["answer"] == "12 permits." and len(prompts) == 3
    assert line["counters"]["answer_check_rejects"] == ["count_not_integer"]


def test_without_question_types_a_number_not_from_sql_is_still_repaired(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question(HOW_MANY), _query(CENTAR), _answer("12.5 permits."),
                               _answer("2 permits."), answer_check_question_types=False)

    assert pred["answer"] == "2 permits." and len(prompts) == 3
    assert line["counters"]["answer_check_rejects"] == ["number_not_from_sql"]


# Package B2 (27.11.2026), step 2: the "Expected answer" line names every part a question asks for.

TWO_PARTS = "How many permits were issued in Centar and what percentage of all permits is that?"
CENTAR_AND_SHARE = ("SELECT COUNT(*) AS n, COUNT(*) * 100.0 / (SELECT COUNT(*) FROM permits) AS pct FROM permits "
                    "WHERE district = 'Centar'")


def test_the_expected_answer_of_two_parts_names_both(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question(TWO_PARTS, "Round to 2 decimals."), _query(CENTAR_AND_SHARE),
                         _answer("2 permits, 66.67 % of all permits."))

    assert "\nExpected answer: integer count; percentage with 2 decimals\n" in prompts[0]


def test_guard_without_parts_the_expected_answer_of_two_parts_has_one_type(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with expected_answer_parts = false the line is that of package B.
    _, _, prompts = _run(tmp_path, fake, _question(TWO_PARTS, "Round to 2 decimals."), _query(CENTAR_AND_SHARE),
                         _answer("2 permits, 66.67 % of all permits."), expected_answer_parts=False)

    assert "\nExpected answer: integer count\n" in prompts[0]


# Package B2 (27.11.2026), step 7: a share of exactly 100 % or 0 % goes back once with its reason; it is only marked.

SHARE_REASON = "the share came out as exactly 100 % or 0 %"
RIGHT_SHARE = ("SELECT SUM(CASE WHEN district = 'Centar' THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS pct FROM permits")


def test_a_share_of_100_is_repaired_on_the_sql_route(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, prompts = _run(tmp_path, fake, _question(SHARE), _query(FULL_SHARE),
                               _answer("100 % of the permits are in Centar."), _query(RIGHT_SHARE),
                               _answer("66.67 % of the permits are in Centar."))

    assert pred["answer"] == "66.67 % of the permits are in Centar." and len(prompts) == 4
    assert SHARE_REASON in prompts[2] and "multiply by 100.0" in prompts[2]
    assert line["counters"]["answer_check_rejects"] == ["share_whole_or_none"]


def test_guard_without_the_switch_a_share_of_100_is_the_answer(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with answer_check_share_extreme = false the answer is that of package B.
    pred, line, prompts = _run(tmp_path, fake, _question(SHARE), _query(FULL_SHARE),
                               _answer("100 % of the permits are in Centar."), _query(RIGHT_SHARE),
                               answer_check_share_extreme=False)

    assert pred["answer"] == "100 % of the permits are in Centar." and len(prompts) == 2
    assert line["counters"]["answer_check_rejects"] == []


def test_a_repair_that_gives_100_again_is_the_answer(tmp_path: Path, fake: FakeServer) -> None:
    # The answer is only marked; after the repair a share of 100 % again is kept.
    again = "100 %: every permit of the list is in Centar."
    pred, line, prompts = _run(tmp_path, fake, _question(SHARE), _query(FULL_SHARE), _answer("100 %."),
                               _answer(again))

    assert pred["answer"] == again and len(prompts) == 3
    assert line["counters"]["answer_check_rejects"] == ["share_whole_or_none"]


def test_a_repair_without_a_number_keeps_the_first_answer(tmp_path: Path, fake: FakeServer) -> None:
    # A repair that comes back worse, with no number, leaves the first answer.
    pred, _, prompts = _run(tmp_path, fake, _question(SHARE), _query(FULL_SHARE), _answer("100 %."),
                            _answer("All of them."))

    assert pred["answer"] == "100 %." and len(prompts) == 3


# Package B2, the approach after review 3 (decision of 27.11.2026): a request never makes a part, and only the question
# words of the setting expected_answer_part_words start one.

COUNT_ONLY = "How many permits were issued in Centar? Provide the count only."
CENTAR_COUNT = "SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar'"
TOP_DISTRICT = "Which district issued the most permits? Give the permit count."


@pytest.mark.parametrize("question, line", [
    (COUNT_ONLY, "integer count"),
    ("How many permits were issued in Centar? Give the number.", "integer count"),
    (TOP_DISTRICT, "text/name"),
])
def test_a_request_keeps_one_type(tmp_path: Path, fake: FakeServer, question: str, line: str) -> None:
    _, _, prompts = _run(tmp_path, fake, _question(question), _query(CENTAR_COUNT), _answer("2 permits."))

    assert f"\nExpected answer: {line}\n" in prompts[0]


def test_the_part_words_come_from_the_settings(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question(TWO_PARTS, "Round to 2 decimals."), _query(CENTAR_AND_SHARE),
                         _answer("2 permits, 66.67 % of all permits."), expected_answer_part_words=("how many",))

    assert "\nExpected answer: integer count\n" in prompts[0]


# Review 1 of package B2 (27.11.2026), fix 3: the checks read the kind of the whole question, with parts or without.

AREA_AND_CENTAR = ("What is the total area of the permits, and what percentage of it is in Centar? "
                   "Round to 2 decimals.")


@pytest.mark.parametrize("parts", [True, False])
def test_the_checks_read_the_kind_of_the_whole_question(tmp_path: Path, fake: FakeServer, parts: bool) -> None:
    _, line, prompts = _run(tmp_path, fake, _question(AREA_AND_CENTAR), _query("SELECT SUM(area) AS a FROM permits"),
                            _answer("It was measured in 2020."), _answer("240 m², 66.67 % of it in Centar."),
                            expected_answer_parts=parts)

    assert line["counters"]["answer_check_rejects"] == ["type_mismatch"] and len(prompts) == 3


# Package E2 (29.11.2026): a wide sheet's column written another way.

WIDE = b"permit,district,2023_Q1,2023_Q2\nP1,Centar,5,6\n"


def test_the_wide_column_repair_is_on_by_default_and_a_switch(tmp_path: Path) -> None:
    assert load_answering_settings().sql_auto_repair_wide_columns is True
    with pytest.raises(ConfigError, match="sql_auto_repair_wide_columns"):
        load_answering_settings(_local(tmp_path, "[answering]\nsql_auto_repair_wide_columns = 1\n"))


def test_a_wide_column_is_repaired_and_the_model_is_told(tmp_path: Path, fake: FakeServer) -> None:
    _, line, prompts = _run(tmp_path, fake, _question("How many in Q1 2023?"),
                            _query("SELECT Q1_2023 AS n FROM permits"), _answer("5."), raw=WIDE)

    assert "NOTE (auto_repair): replaced Q1_2023 with c_2023_q1\nn\n5" in prompts[1]
    assert line["counters"]["sql_auto_repairs"] == 1


def test_guard_without_the_wide_switch_the_error_goes_to_the_model(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with sql_auto_repair_wide_columns = false the error is reported as before.
    _, _, prompts = _run(tmp_path, fake, _question("How many in Q1 2023?"),
                         _query("SELECT Q1_2023 AS n FROM permits"), _query("SELECT c_2023_q1 AS n FROM permits"),
                         _answer("5."), raw=WIDE, sql_auto_repair_wide_columns=False)

    assert "ERROR (no_such_column)" in prompts[1] and "auto_repair" not in prompts[1]


def test_the_wide_hint_lists_10_columns_by_default_and_is_a_count(tmp_path: Path) -> None:
    assert load_answering_settings().sql_auto_repair_wide_hint_max_columns == 10
    assert load_answering_settings(_local(tmp_path, "[answering]\nsql_auto_repair_wide_hint_max_columns = 0\n"))\
        .sql_auto_repair_wide_hint_max_columns == 0
    with pytest.raises(ConfigError, match="sql_auto_repair_wide_hint_max_columns must be 0 or more"):
        load_answering_settings(_local(tmp_path, "[answering]\nsql_auto_repair_wide_hint_max_columns = -1\n"))


def test_a_wide_column_of_no_one_column_gets_a_hint_in_the_error(tmp_path: Path, fake: FakeServer) -> None:
    _, _, prompts = _run(tmp_path, fake, _question("How many in 2023?"),
                         _query("SELECT n_2023 AS n FROM permits"), _query("SELECT c_2023_q1 AS n FROM permits"),
                         _answer("5."), raw=WIDE)

    assert "Hint: No single column matches n_2023; the columns with 2023: c_2023_q1, c_2023_q2." in prompts[1]
