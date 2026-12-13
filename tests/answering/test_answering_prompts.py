"""The prompts (package D2 plan, step 1.2, 16.11.2026): text files with fields that the code fills, each with its
SHA256 for the run log. Only invented examples; no eight words in a row from Train."""

import hashlib
import os
import re
import shutil
from pathlib import Path

import pytest

import genai_skopje.answering
from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import (AGENT_PROMPTS, EMPTY, PROMPT_NAMES, SQL_PROMPTS,
                                            UNDERSTAND_SUBPHASE_PROMPTS, PromptError, load_prompts)
from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import load_manifest, load_train
from genai_skopje.packing import estimate_tokens

FOLDER = Path(genai_skopje.answering.__file__).parent / "prompts"
FIELDS = {"question": "Q?", "sources": "S1 = a.txt (text)", "guides": EMPTY, "evidence": "[E1] S1 a.txt, line 1\nx"}
_WORD = re.compile(r"[a-z0-9]+")
RUN = 8


def copy(tmp_path: Path) -> Path:
    target = tmp_path / "prompts"
    shutil.copytree(FOLDER, target)
    return target


def test_every_prompt_is_read_with_the_sha256_of_its_file() -> None:
    prompts = load_prompts()

    # The agent's prompts since #680 (20.11.2026), and its revision since #681 (20.11.2026).
    assert PROMPT_NAMES == ("system", "answer", "follow_up", "no_source", "repair", "agent_system", "select", "plan",
                            "revise", "sql_system", "sql_turn", "answer_check", "understand_system", "understand",
                            *UNDERSTAND_SUBPHASE_PROMPTS, "understand_parts_system", "understand_parts_split",
                            "understand_parts_ops", "understand_parts_block", "understand_parts_again",
                            "choose_table_system", "choose_table", "choose_columns_system", "choose_columns",
                            "period_pick_system", "period_pick", "family_answer_system", "family_answer",
                            "family_kinds_system", "family_kinds", "family_part_system", "family_part",
                            "gtfs_pick_system", "gtfs_pick", "tables_request_system", "tables_request",
                            "linked_ask_system", "linked_ask", "linked_choose_system", "linked_choose")
    assert AGENT_PROMPTS == ("agent_system", "select", "plan", "revise")
    assert SQL_PROMPTS == ("sql_system", "sql_turn")
    assert prompts.hashes == {name: hashlib.sha256((FOLDER / f"{name}.txt").read_bytes()).hexdigest()
                              for name in PROMPT_NAMES}


def test_each_prompt_has_its_fields() -> None:
    prompts = load_prompts()

    assert {name: prompts.fields(name) for name in PROMPT_NAMES} == {
        "system": set(), "answer": {"question", "sources", "guides", "evidence"},
        "follow_up": {"question", "sources", "guides", "evidence", "added"},
        "no_source": {"question", "sources", "guides", "no_source_text"}, "repair": {"prompt"},
        "agent_system": set(), "select": {"question", "listing", "most"}, "plan": {"question", "catalogues"},
        "revise": {"question", "catalogues", "plan", "errors"},
        "sql_system": set(), "sql_turn": {"question", "sources", "guides", "schema", "history", "next_step"},
        "answer_check": {"reasons"}, "understand_system": set(),
        "understand": {"question", "notes", "ops", "attempt", "attempts", "previous"},
        "understand_p3_system": set(),
        "understand_p3": {"question", "literals", "attempt", "attempts", "previous"},
        "understand_p4_system": set(),
        "understand_p4": {"question", "parts", "literals", "ops", "attempt", "attempts", "previous"},
        "understand_p5_system": set(),
        "understand_p5": {"question", "parts", "notes", "date_columns", "attempt", "attempts", "previous"},
        "understand_parts_system": set(),
        "understand_parts_split": {"question", "options", "attempt", "attempts", "previous"},
        "understand_parts_ops": {"question", "parts", "options", "ops", "attempt", "attempts", "previous"},
        "understand_parts_block": {"count", "parts"},
        "understand_parts_again": {"count"},
        "choose_table_system": set(), "choose_table": {"question", "parts", "attempt", "attempts", "previous"},
        "choose_columns_system": set(), "choose_columns": {"question", "parts", "attempt", "attempts", "previous"},
        "period_pick_system": set(), "period_pick": {"question", "parts", "attempt", "attempts", "previous"},
        "family_answer_system": set(), "family_answer": {"question", "guide", "notes", "sheet"},
        "family_kinds_system": set(), "family_kinds": {"parts", "context", "menu", "most"},
        "family_part_system": set(),
        "family_part": {"question", "part", "context", "guide", "notes", "sheet"},
        "gtfs_pick_system": set(), "gtfs_pick": {"question", "guide", "period", "modes"},
        "tables_request_system": set(), "tables_request": {"question", "tables", "documents"},

        "linked_ask_system": set(),
        "linked_ask": {"question", "guide", "tables", "ways", "terms", "kinds", "previous"},
        "linked_choose_system": set(), "linked_choose": {"part", "field", "options"}}


def test_fill_puts_each_value_in_its_place_once() -> None:
    text = load_prompts().fill("answer", **FIELDS | {"evidence": "[E1] {{question}}"})

    assert "Q?" in text and "S1 = a.txt (text)" in text and EMPTY in text
    assert "[E1] {{question}}" in text and text.count("Q?") == 1
    assert not re.search(r"\{\{[a-z_]+\}\}", text.replace("[E1] {{question}}", ""))


def test_a_missing_field_is_an_error() -> None:
    with pytest.raises(PromptError, match="answer.*missing.*evidence"):
        load_prompts().fill("answer", **{k: v for k, v in FIELDS.items() if k != "evidence"})


@pytest.mark.parametrize("value", ["", "  \n", None])
def test_an_empty_field_is_an_error(value: object) -> None:
    with pytest.raises(PromptError, match="answer.*empty.*guides"):
        load_prompts().fill("answer", **FIELDS | {"guides": value})


def test_a_field_the_prompt_does_not_have_is_an_error() -> None:
    with pytest.raises(PromptError, match="repair.*unknown.*question"):
        load_prompts().fill("repair", prompt="P", question="Q?")


@pytest.mark.parametrize("name", ["repair", "revise"])
def test_a_missing_file_is_an_error(tmp_path: Path, name: str) -> None:
    folder = copy(tmp_path)
    (folder / f"{name}.txt").unlink()

    with pytest.raises(PromptError, match=f"{name}.txt is missing"):
        load_prompts(folder)


@pytest.mark.parametrize("content", [b"", b" \n\n", b"\xff\xfe x"])
def test_an_empty_or_unreadable_file_is_an_error(tmp_path: Path, content: bytes) -> None:
    folder = copy(tmp_path)
    (folder / "system.txt").write_bytes(content)

    with pytest.raises(PromptError, match="system.txt"):
        load_prompts(folder)


def test_a_prompt_folder_of_its_own_is_read(tmp_path: Path) -> None:
    folder = copy(tmp_path)
    (folder / "repair.txt").write_bytes(b"Again: {{prompt}}\n")

    prompts = load_prompts(folder)

    assert prompts.fill("repair", prompt="P") == "Again: P"
    assert prompts.hashes["repair"] == hashlib.sha256(b"Again: {{prompt}}\n").hexdigest()


def test_the_instructions_fit_their_budget() -> None:
    # The system prompt with the largest user prompt around its fields, and the repair note around that: what the
    # reserve of instructions_max_tokens must hold.
    prompts, settings = load_prompts(), load_run_settings(None)
    bare = {name: re.sub(r"\{\{[a-z_]+\}\}", "", prompts.texts[name]) for name in PROMPT_NAMES}
    largest = max(estimate_tokens(bare[name], settings.packing) for name in ("answer", "follow_up", "no_source"))

    used = (estimate_tokens(bare["system"], settings.packing) + largest
            + estimate_tokens(bare["repair"], settings.packing)
            + estimate_tokens(bare["answer_check"], settings.packing)
            + estimate_tokens(settings.answering.no_source_text, settings.packing))
    assert used <= settings.model.instructions_max_tokens


def test_the_agent_s_instructions_fit_the_same_budget() -> None:
    prompts, settings = load_prompts(), load_run_settings(None)
    bare = {name: re.sub(r"\{\{[a-z_]+\}\}", "", prompts.texts[name]) for name in PROMPT_NAMES}
    largest = max(estimate_tokens(bare[name], settings.packing) for name in ("select", "plan", "revise"))

    used = sum(estimate_tokens(bare[name], settings.packing) for name in ("agent_system", "repair")) + largest
    assert used <= settings.model.instructions_max_tokens


def test_the_files_are_lf_text() -> None:
    for name in PROMPT_NAMES:
        data = (FOLDER / f"{name}.txt").read_bytes()
        assert b"\r" not in data and data.endswith(b"\n")


def test_the_revise_prompt_puts_the_errors_and_the_previous_plan_in_their_places() -> None:
    # B4 (#681, 20.11.2026): invented labels only.
    text = load_prompts().fill("revise", question="Q?", catalogues="S1 · Sheet A", plan='{"steps": []}',
                               errors="step 1, row: unknown_row 'Lakse'; closest: 'Lakes'")

    assert all(part in text for part in ("Q?", "S1 · Sheet A", '{"steps": []}', "closest: 'Lakes'"))


def test_the_revision_prompt_counts_in_the_run_s_hashes_only_with_the_agent(tmp_path: Path) -> None:
    hashes = load_prompts().hashes
    off = tmp_path / "off.toml"
    off.write_text("[answering]\nagent = false\n", encoding="utf-8")
    on_dsl = tmp_path / "dsl.toml"
    on_dsl.write_text("[answering]\nagent = true\nsql_agent = false\n", encoding="utf-8")

    assert "revise" not in load_run_settings(off).prompt_hashes(hashes)
    assert "sql_system" in load_run_settings(None).prompt_hashes(hashes)
    assert load_run_settings(on_dsl).prompt_hashes(hashes)["revise"] == hashes["revise"]


def _runs(text: str) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i:i + RUN]) for i in range(len(words) - RUN + 1)}


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"{ENV_VAR} is not set")
def test_no_eight_words_in_a_row_from_train_are_in_the_prompts() -> None:
    data = Path(os.environ[ENV_VAR])
    train = set()
    for example in load_train(data, load_manifest(data)):
        q = example.question
        for text in (q.question, q.context, example.answer, *example.evidence):
            train |= _runs(text)
    prompts = load_prompts()

    shared = sum(len(_runs(prompts.texts[name]) & train) for name in PROMPT_NAMES)
    # Only the count: the runs themselves stay out of the output.
    assert shared == 0, f"{shared} runs of {RUN} words from Train are in the prompts"


def test_the_answer_check_prompt_counts_in_the_run_s_hashes_only_with_the_check(tmp_path: Path) -> None:
    hashes = load_prompts().hashes
    off = tmp_path / "off.toml"
    off.write_text("[answering]\nanswer_check = false\n", encoding="utf-8")

    assert load_run_settings(None).prompt_hashes(hashes)["answer_check"] == hashes["answer_check"]
    assert "answer_check" not in load_run_settings(off).prompt_hashes(hashes)
