"""The part-sheets tool: which questions a provider recognises and the sheet of every part, without a model, and never
the text of a question, on a small invented challenge folder."""

import hashlib
import io
import json
import runpy
import sys
from pathlib import Path

import pytest
from pdffixtures import text_pdf

import part_sheets
from conftest import MANIFEST_COLUMNS, TEST_COLUMNS, manifest_row, question_row, write_csv
from genai_skopje.config import ENV_VAR
from genai_skopje.families.provider import Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact
from genai_skopje.retrieval.guides import Guide

MARKER = "ZZ-SECRET-7f3a"
LINES = ["Halvorsen et al. 2029. Weir passes on the Ardle river.",
         "Of the 150 logbooks returned, 6.0% listed a pike.",
         "Among the 60 youth logbooks, 15.0% listed a pike.",
         "No weir older than 90 years was drained during the survey period."]


def source_row(source_id: str, name: str, data: bytes) -> dict:
    return manifest_row(source_id, name, len(data), "Test", hashlib.sha256(data).hexdigest())


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    (root / "sources").mkdir(parents=True)
    files = {"SRC_p": ("paper.pdf", text_pdf([LINES])), "SRC_c": ("table.csv", b"a,b\n1,2\n"),
             "SRC_g": ("guide notes.txt", f"Guide text {MARKER}.\n".encode())}
    rows = []
    for source_id, (name, content) in files.items():
        (root / "sources" / f"{source_id}__{name}").write_bytes(content)
        rows.append(source_row(source_id, name, content))
    write_csv(root / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    cites = f"The study Halvorsen et al. (2029) {MARKER} is the one to use."
    questions = [
        question_row("q-1", ["SRC_p", "SRC_g"]) | {
            "Question": f"Is 9 consistent with 6.0% and 15.0%? Was a weir older than 90 years drained {MARKER}?",
            "Context": cites},
        question_row("q-2", ["SRC_p"]) | {"Question": f"What about {MARKER}?", "Context": "No work cited."},
        question_row("q-3", ["SRC_c"]) | {"Question": "What is in the table?", "Context": cites},
        question_row("q-4", ["SRC_p"]) | {"Question": "What happened?", "Context": cites},
        question_row("q-5", ["SRC_p"]) | {"Question": "Show the tables of totals.", "Context": "Not cited."},
    ]
    write_csv(root / "Test.csv", TEST_COLUMNS, questions)
    return root


def files(tmp_path: Path, ids: str = "q-1\nq-2\nq-3\nq-4\n", config: str = "family_articles = true\n"
          "family_part_facts = 5\n") -> tuple[Path, Path, Path]:
    toml, id_file, out = tmp_path / "x.toml", tmp_path / "ids.txt", tmp_path / "out" / "sheets.jsonl"
    toml.write_text(f"[answering]\n{config}", encoding="utf-8")
    id_file.write_text(ids, encoding="utf-8")
    return toml, id_file, out


def run(data: Path, tmp_path: Path, *extra: str, ids: str = "q-1\nq-2\nq-3\nq-4\n", registry=None,
        config: str = "family_articles = true\nfamily_part_facts = 5\n") -> tuple[int, str, list[dict]]:
    toml, id_file, out = files(tmp_path, ids, config)
    stream = io.StringIO()
    kwargs = {} if registry is None else {"registry": registry}
    code = part_sheets.main(["--config", str(toml), "--ids", str(id_file), "--out", str(out), *extra],
                            {ENV_VAR: str(data)}, tmp_path / "absent.toml", stream, **kwargs)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.is_file() else []
    return code, stream.getvalue(), rows


# ------------------------------------------------------------------------------------------------ the sheets

def test_the_articles_sheets_of_the_listed_questions(data, tmp_path):
    code, text, rows = run(data, tmp_path, "--provider", "articles")
    assert code == 0
    assert [(row["id"], row["recognized"], row["code"], row["provider"]) for row in rows] == [
        ("q-1", True, "ok", "articles"), ("q-2", False, "no_citation", ""),
        ("q-3", False, "no_cited_paper", ""), ("q-4", False, "no_sure_facts", "")]
    assert [row["parts"] for row in rows[1:3]] == [[], []]
    parts = rows[0]["parts"]
    assert [part["n"] for part in parts] == [1, 2]
    assert parts[0]["sure"] == ["figures", "passage"] == parts[0]["kinds"]
    assert parts[1]["sure"] == ["passage"]
    first = parts[0]["sheet"][0]
    assert first == {"kind": "figures", "sentence": "9 fits both: 9/150 = 6.0%, 9/60 = 15.0%.",
                     "keys": ["9", "150", "60"], "refs": ["page 1"]}
    assert [fact["kind"] for fact in parts[0]["sheet"]] == ["figures", "passage", "passage", "passage"]
    # every part of the sheet is a plain record: kind, sentence, keys, refs
    assert all(set(fact) == {"kind", "sentence", "keys", "refs"} for part in parts for fact in part["sheet"])
    # the question without a number or a named row has no sure fact: it is not recognised, and has no parts
    assert rows[3]["parts"] == []
    # counts only on the screen
    assert "Questions: 4; recognized 1; codes no_citation 1, no_cited_paper 1, no_sure_facts 1, ok 1; facts by kind " in text
    assert "figures 1" in text and "passage" in text


def test_the_question_and_its_parts_are_never_written(data, tmp_path):
    code, text, rows = run(data, tmp_path, "--provider", "articles")
    written = (tmp_path / "out" / "sheets.jsonl").read_text(encoding="utf-8")
    for secret in (MARKER, "Is 9 consistent", "Was a weir older"):
        assert secret not in written and secret not in text
    assert set(rows[0]) == {"id", "provider", "recognized", "code", "parts"}


def test_the_sheet_is_cut_to_the_facts_of_the_config(data, tmp_path):
    _, _, few = run(data, tmp_path, "--provider", "articles", config="family_articles = true\nfamily_part_facts = 2\n")
    assert [len(part["sheet"]) for part in few[0]["parts"]] == [2, 2]
    _, _, many = run(data, tmp_path, "--provider", "articles")
    assert [len(part["sheet"]) for part in many[0]["parts"]] == [4, 3]


def test_the_file_has_unix_line_ends_and_one_line_per_question(data, tmp_path):
    run(data, tmp_path, "--provider", "articles")
    raw = (tmp_path / "out" / "sheets.jsonl").read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n") and raw.count(b"\n") == 4


def test_a_provider_that_is_off_is_still_used_when_it_is_named(data, tmp_path):
    code, _, rows = run(data, tmp_path, "--provider", "articles", config="family_part_facts = 5\n")
    assert code == 0 and rows[0]["recognized"] is True


def test_without_a_provider_the_providers_that_are_on_are_tried_as_the_run_does(data, tmp_path):
    code, text, rows = run(data, tmp_path)
    assert code == 0
    assert [(row["id"], row["recognized"], row["code"]) for row in rows] == [
        ("q-1", True, "ok"), ("q-2", False, "no_citation"), ("q-3", False, "no_cited_paper"),
        ("q-4", False, "no_sure_facts")]
    assert rows[0]["provider"] == "articles" and rows[0]["parts"][0]["sure"] == ["figures", "passage"]
    assert MARKER not in text


# ------------------------------------------------------------------------------------------------ several providers

class Refuses:
    name = "refuses"

    def enabled(self, settings) -> bool:
        return True

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        raise NotRecognized("nothing")


class Crashes(Refuses):
    name = "crashes"

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        raise RuntimeError("boom")


class Silent(Refuses):
    name = "silent"

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        return None


class OneSheet:
    """A recognised question without a menu."""
    notes = ""

    def facts(self, ask):
        return []

    def locate(self, ref):
        return None


class TakesAll(Refuses):
    name = "takes"

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        self.guides = guides
        return OneSheet()


class Words:
    """A menu with no sure kinds: the kinds are chosen by the words of the part, as the generic part does without a
    model."""
    notes = ""
    rerank_by_words = False

    def kinds(self):
        return (Kind("alpha", "sentences about cycling respondents"), Kind("beta", "tables of totals"),
                Kind("gamma", "something else entirely"))

    def facts_for(self, kind, part, ask, limit):
        return [Fact("t", f"{kind} {n}", n, sentence=f"{kind} fact {n}", keys=(str(n),)) for n in (1, 2)][:limit]

    def facts(self, ask):
        return []

    def locate(self, ref):
        return None


class Ranks(Refuses):
    name = "ranks"

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        return Words()


def test_codes_of_several_providers_name_the_provider_and_the_last_refusal_counts(data, tmp_path):
    code, text, rows = run(data, tmp_path, registry=lambda: (Refuses(), Silent()), ids="q-1\n")
    assert code == 0 and rows[0]["code"] == "refuses:nothing" and rows[0]["recognized"] is False
    assert "codes refuses:nothing 1" in text
    _, _, rows = run(data, tmp_path, registry=lambda: (Silent(),), ids="q-1\n")
    assert rows[0]["code"] == "not_recognized"


def test_a_crash_is_reported_and_stops_the_providers_for_that_question(data, tmp_path):
    _, text, rows = run(data, tmp_path, registry=lambda: (Crashes(), TakesAll()), ids="q-1\nq-2\n")
    assert [row["code"] for row in rows] == ["crashes:CRASH:RuntimeError"] * 2
    assert "codes crashes:CRASH:RuntimeError 2" in text


def test_a_recognised_question_without_a_menu_has_no_parts_and_gets_the_guides_of_its_sources(data, tmp_path):
    takes = TakesAll()
    _, _, rows = run(data, tmp_path, registry=lambda: (Refuses(), takes), ids="q-1\n")
    assert rows[0]["provider"] == "takes" and rows[0]["recognized"] is True and rows[0]["parts"] == []
    # the guide source of the question (its own sources only) is read as the run does
    assert [type(guide) for guide in takes.guides] == [Guide]
    assert takes.guides[0].source_id == "SRC_g"
    _, _, rows = run(data, tmp_path, "--provider", "takes", registry=lambda: (Refuses(), takes), ids="q-1\n")
    assert takes.guides == () and rows[0]["recognized"] is True


def test_a_part_without_a_sure_kind_takes_the_kinds_by_words_and_their_facts_by_turns(data, tmp_path):
    _, _, rows = run(data, tmp_path, "--provider", "ranks", registry=lambda: (Ranks(),), ids="q-4\nq-5\n")
    by_words, shared = rows[0]["parts"][0], rows[1]["parts"][0]
    assert by_words["sure"] == [] and shared["sure"] == []
    # no word is shared: the order of the menu; the words of "tables of totals": that kind first
    assert by_words["kinds"] == ["alpha", "beta", "gamma"]
    assert shared["kinds"] == ["beta", "alpha", "gamma"]
    # the facts of the kinds by turns, at most family_part_facts (5), each with the kind it came from
    assert [(fact["kind"], fact["sentence"], fact["keys"]) for fact in shared["sheet"]] == [
        ("beta", "beta fact 1", ["1"]), ("alpha", "alpha fact 1", ["1"]), ("gamma", "gamma fact 1", ["1"]),
        ("beta", "beta fact 2", ["2"]), ("alpha", "alpha fact 2", ["2"])]


# ------------------------------------------------------------------------------------------------ errors and helpers

def test_unknown_ids_provider_and_bad_inputs_are_errors_with_no_file(data, tmp_path):
    for extra, ids in ((("--provider", "nobody"), "q-1\n"), ((), "q-1\nq-9\nq-8\n")):
        code, text, rows = run(data, tmp_path, *extra, ids=ids)
        assert code == 2 and rows == []
        assert text.startswith("Error: ")
    assert "no such provider or none is on" in run(data, tmp_path, "--provider", "nobody")[1]
    assert "2 unknown question ids" in run(data, tmp_path, "--provider", "articles", ids="q-1\nq-9\nq-8\n")[1]
    # no provider is on
    code, text, _ = run(data, tmp_path, config="family_part_facts = 5\n")
    assert code == 2 and "none is on" in text
    # a config with an unknown setting
    code, text, _ = run(data, tmp_path, config="no_such_setting = 1\n")
    assert code == 2 and "no_such_setting" in text
    # a missing ids file and a missing data folder
    toml, _, out = files(tmp_path)
    stream = io.StringIO()
    assert part_sheets.main(["--config", str(toml), "--ids", str(tmp_path / "none.txt"), "--out", str(out)],
                            {ENV_VAR: str(data)}, tmp_path / "absent.toml", stream) == 2
    assert part_sheets.main(["--config", str(toml), "--ids", str(tmp_path / "ids.txt"), "--out", str(out)],
                            {ENV_VAR: str(tmp_path / "nowhere")}, tmp_path / "absent.toml", stream) == 2
    assert not out.exists()


def test_the_data_folder_and_the_arguments_are_required(data, tmp_path):
    with pytest.raises(SystemExit):
        part_sheets.main([], {ENV_VAR: str(data)}, tmp_path / "absent.toml", io.StringIO())


def test_a_guide_that_cannot_be_read_is_left_out(data, tmp_path):
    from genai_skopje.answering.config import load_run_settings
    from genai_skopje.dataset import load_manifest, load_test
    from genai_skopje.retrieval.store import SourceProblem

    class Broken:
        def get(self, source):
            return SourceProblem(source.source_id, "unreadable")
    manifest = load_manifest(data)
    first = load_test(data, manifest)[0]
    assert part_sheets.guides_of(first, manifest, Broken(), load_run_settings(None)) == ()


def test_read_ids_leaves_out_blank_and_comment_lines_and_repeats():
    assert part_sheets.read_ids("a\n\n # note\n b \na\n#c\n") == ["a", "b"]
    assert part_sheets.read_ids("") == []


def test_no_ask_gives_nothing():
    assert part_sheets.NoAsk()("system", "prompt", {}, 10) is None


def test_the_tool_runs_as_a_script(data, tmp_path, monkeypatch, capsys):
    toml, id_file, out = files(tmp_path)
    monkeypatch.setenv(ENV_VAR, str(data))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["part_sheets.py", "--config", str(toml), "--ids", str(id_file), "--out",
                                      str(out), "--provider", "articles"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(part_sheets.__file__, run_name="__main__")
    assert stopped.value.code == 0
    assert "recognized 1" in capsys.readouterr().out and out.is_file()
