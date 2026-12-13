"""The agent in a run (#680 plan, step 9, 20.11.2026): with the agent off nothing changes and no tool is loaded; with it
on, the tools are made once from the run's own index store, the run line lists them, the answer lines keep the
hashes, and a dev or Train run writes the trace. The model server and the tools are fakes; the sources invented."""

import io
import json
from pathlib import Path

import pytest

import genai_skopje.answering.run as run_module
from answerfixtures import DIGEST, challenge_files, chat, folder, ready, reply, run_settings, train_row
from genai_skopje.answering.prompts import (CHOOSE_LINKS_PROMPTS, FAMILY_PROMPTS, GTFS_PROMPTS, LINKED_PROMPTS,
                                            PERIOD_PROMPTS, PROGRAM_PARTS_PROMPTS, SQL_PROMPTS, TABLES_PROMPTS,
                                            UNDERSTAND_PROMPTS, UNDERSTAND_SUBPHASE_PROMPTS, load_prompts)
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.budget import check_run_log
from genai_skopje.dataset import load_manifest, load_train
from genai_skopje.model.server import ModelServer
from genai_skopje.retrieval.store import IndexStore
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture
from test_answering_agent import NOTES, SPEND, Tools, plan_reply


@pytest.fixture
def setup(tmp_path: Path, fake: FakeServer, monkeypatch: pytest.MonkeyPatch):
    data, _ = folder(tmp_path)
    challenge_files(data, [train_row("t1"), train_row("t2")])
    manifest = load_manifest(data)
    questions = [example.question for example in load_train(data, manifest)]
    out_dir = tmp_path / "out"
    contexts: list = []

    def run(*replies, trace: bool = True, toolset=None, **answering: object) -> tuple[int, str]:
        ready(fake, *replies)
        settings = run_settings(fake.url, **answering)

        def load(context, *args):
            contexts.append(context)
            if isinstance(toolset, Exception):
                raise toolset
            return toolset if toolset is not None else Tools(sheets=(SPEND, NOTES)).toolset()

        monkeypatch.setattr(run_module, "load_toolset", load)
        inputs = RunInputs(data, None, manifest, settings, load_prompts(), "c" * 40, "gpu-x", "platform-y",
                           out_dir / "trace.jsonl" if trace else None)
        out = io.StringIO()
        code = run_questions(questions, inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                             out_dir / "predictions.json", out, sleep=lambda seconds: None)
        return code, out.getvalue()

    run.out_dir, run.contexts, run.manifest = out_dir, contexts, manifest
    return run


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_without_the_agent_no_tool_is_loaded_and_the_lines_are_as_before(setup, fake: FakeServer) -> None:
    code, _ = setup(chat(reply("It covers 12.5 hectares.")), agent=False)

    assert code == 0 and setup.contexts == []
    log = lines(setup.out_dir / "run.jsonl")
    # The whole run line is as before #680 but for the settings hash (review round 1, 20.11.2026): the prompts of
    # the pack only, no tools.
    pack_prompts = {name: load_prompts().hashes[name]
                    for name in ("system", "answer", "follow_up", "no_source", "repair", "answer_check")}
    assert log[0] == {"type": "run", "model_digest": DIGEST, "runtime_version": "0.9.1",
                      "settings_hash": run_settings(fake.url, agent=False).run_hash(pack_prompts),
                      "prompt_hashes": pack_prompts,
                      "commit": "c" * 40, "gpu": "gpu-x", "platform": "platform-y"}
    assert {frozenset(line) for line in log if line["type"] == "call_start"} == {
        frozenset({"type", "id", "num_predict", "estimate"})}
    assert all("stage" not in line for line in log) and all("hashes" not in line for line in log)
    assert not (setup.out_dir / "trace.jsonl").exists()
    assert {body["messages"][0]["content"] for body in fake.bodies("/api/chat")} == {load_prompts().fill("system")}


def test_the_agent_makes_the_tools_once_from_the_run_s_store_and_answers_through_them(setup) -> None:
    code, out = setup(plan_reply(), agent=True, sql_agent=False)

    assert code == 0, out
    assert len(setup.contexts) == 1
    context = setup.contexts[0]
    assert isinstance(context.index, IndexStore) and context.sources == setup.manifest
    assert context.tool_settings == run_settings().tools and context.cache_dir is None
    log = lines(setup.out_dir / "run.jsonl")
    assert log[0]["tools"] == ["catalogue", "fit", "cell", "difference"]
    # The understanding prompts run only on the SQL route (package D1 / D1-P), and so do those of the program's parts
    # (experiment of 29.11.2026), of phases 5 and 6 (29.11.2026) and the pick of the program's periods (exp/p4); the
    # prompts of the families of facts run only with a family on (30.11.2026).
    sql_only = (*SQL_PROMPTS, *UNDERSTAND_PROMPTS, *UNDERSTAND_SUBPHASE_PROMPTS, *PROGRAM_PARTS_PROMPTS,
                *CHOOSE_LINKS_PROMPTS, *PERIOD_PROMPTS, *FAMILY_PROMPTS, *GTFS_PROMPTS, *TABLES_PROMPTS, *LINKED_PROMPTS)
    expected_prompts = {k: v for k, v in load_prompts().hashes.items() if k not in sql_only}
    assert log[0]["prompt_hashes"] == expected_prompts
    answers = [line for line in log if line["type"] == "answer"]
    assert [answer["counters"]["route"] for answer in answers] == [["agent"], ["agent"]]
    assert all(set(answer["hashes"]) == {"pack", "catalogue", "plan"} for answer in answers)
    assert check_run_log(setup.out_dir / "run.jsonl") == []
    predictions = json.loads((setup.out_dir / "predictions.json").read_text(encoding="utf-8"))
    assert predictions["t1"]["answer"] == "50"
    assert [record["id"] for record in lines(setup.out_dir / "trace.jsonl")] == ["t1", "t2"]


def test_without_a_trace_path_the_agent_writes_none(setup) -> None:
    code, _ = setup(plan_reply(), agent=True, sql_agent=False, trace=False)

    assert code == 0 and not (setup.out_dir / "trace.jsonl").exists()


def test_tools_that_cannot_be_made_refuse_the_run_before_any_question(setup, fake: FakeServer) -> None:
    code, out = setup(plan_reply(), agent=True, sql_agent=False,
                      toolset=ValueError("genai_skopje.tools.x registers cell twice."))

    assert code == 2 and "registers cell twice" in out
    assert fake.bodies("/api/chat") == []
    assert not (setup.out_dir / "predictions.json").exists()
