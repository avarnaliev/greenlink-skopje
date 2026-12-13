"""The dev tool that writes the sheets of a family for questions, on the invented files of the codetables tests."""

import io
import json

import family_sheets
from codetablesfixtures import FILES, question_of, settings, write_sources


def test_the_tool_writes_one_line_per_question_with_the_kinds_the_facts_and_the_sheet_and_no_question(tmp_path):
    sources = write_sources(tmp_path, FILES)
    text = "Which encoding does benches.csv use? How many records of WIDTH_CM are blank?"
    other = question_of("What is it?", sources)
    out = io.StringIO()
    count, recognised, _ = family_sheets.run([question_of(text, sources), other], sources, tmp_path, settings(), None,
                                             "codetables", True, out)
    first, second = (json.loads(line) for line in out.getvalue().splitlines())
    assert (count, recognised) == (2, 1)
    assert first["recognized"] is True and first["code"] == "" and [part["n"] for part in first["parts"]] == [1, 2]
    assert first["parts"][0]["kinds"] == ["format"]
    assert first["parts"][0]["facts"]["format"] == [first["parts"][0]["sheet"][0]]
    assert first["parts"][1]["kinds"] == ["values", "counts"]
    assert second == {"id": "q1", "recognized": False, "code": "no_anchor", "seconds": second["seconds"]}
    assert "encoding" not in out.getvalue() and "WIDTH_CM is blank in" in out.getvalue()


def test_the_all_mode_writes_only_the_id_the_result_and_the_time(tmp_path):
    sources = write_sources(tmp_path, FILES)
    out = io.StringIO()
    family_sheets.run([question_of("How many records of WIDTH_CM are blank?", sources)], sources, tmp_path, settings(),
                      None, "codetables", False, out)
    assert sorted(json.loads(out.getvalue())) == ["code", "id", "recognized", "seconds"]


def test_the_ids_file_ignores_comments_and_blank_lines(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("a1\n\n# nothing\nb2 # note\n", encoding="utf-8")
    assert family_sheets.read_ids(path) == ["a1", "b2"]


def test_the_tool_needs_ids_or_all(tmp_path):
    out = io.StringIO()
    assert family_sheets.main(["--out", str(tmp_path / "x.jsonl")], {}, out) == 2
    assert "--ids or --all" in out.getvalue()
