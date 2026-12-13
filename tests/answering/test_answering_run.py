"""A run over many questions (package D2 plan, step 3.1, 16.11.2026): the guard first, the run log and its resume,
predictions.json, the stop after server failures in a row, and check_run_log at the end."""

import io
import json
import shutil
from pathlib import Path

import pytest

import genai_skopje.answering.run as run_module
from answerfixtures import DIGEST, challenge_files, chat, folder, ready, reply, run_settings, train_row
from genai_skopje.answering.prompts import Prompts, load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.budget import RunLog, check_run_log
from genai_skopje.dataset import DataError, Question, load_manifest, load_train
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture

DOWN = Reply({"error": "down"}, 503)


@pytest.fixture
def setup(tmp_path: Path, fake: FakeServer):
    data, _ = folder(tmp_path)
    challenge_files(data, [train_row("t1"), train_row("t2"), train_row("t3"), train_row("t4")])
    manifest = load_manifest(data)
    questions = [example.question for example in load_train(data, manifest)]
    out_dir = tmp_path / "out"

    def run(*replies: Reply, ask: list[Question] | None = None, prompts: Prompts | None = None,
            **answering: object) -> tuple[int, str]:
        answering.setdefault("agent", False)
        if replies:
            ready(fake, *replies)
        settings = run_settings(fake.url, **answering)
        inputs = RunInputs(data, None, manifest, settings, prompts or load_prompts(), "c" * 40, "gpu-x",
                           "platform-y")
        out = io.StringIO()
        code = run_questions(questions[:2] if ask is None else ask, inputs, ModelServer(settings.model),
                             out_dir / "run.jsonl", out_dir / "predictions.json", out, sleep=lambda seconds: None)
        return code, out.getvalue()

    run.questions, run.out_dir = questions, out_dir
    run.settings = lambda **answering: run_settings(fake.url, **({"agent": False} | answering))
    run.run_hash = lambda **answering: run_settings(fake.url, **({"agent": False} | answering)).run_hash(
        load_prompts().hashes)
    return run


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def chats(fake: FakeServer) -> int:
    return len(fake.bodies("/api/chat"))


def test_every_question_is_answered_into_the_log_and_the_predictions(setup, fake: FakeServer) -> None:
    code, out = setup(chat(reply("It covers 12.5 hectares.")))

    assert code == 0
    log = lines(setup.out_dir / "run.jsonl")
    assert [line["type"] for line in log] == ["run", "call_start", "call_finish", "answer", "call_start",
                                              "call_finish", "answer"]
    settings = setup.settings()
    # The prompts of the pack only: a run without the agent cannot use the agent's (review round 1 of #680).
    hashes = {name: load_prompts().hashes[name] for name in ("system", "answer", "follow_up", "no_source", "repair",
                                                                 "answer_check")}
    assert log[0] == {"type": "run", "model_digest": DIGEST, "runtime_version": "0.9.1",
                      "settings_hash": settings.run_hash(hashes), "prompt_hashes": hashes,
                      "commit": "c" * 40, "gpu": "gpu-x", "platform": "platform-y"}
    predictions = json.loads((setup.out_dir / "predictions.json").read_text(encoding="utf-8"))
    assert list(predictions) == ["t1", "t2"]
    assert predictions["t1"]["answer"] == "It covers 12.5 hectares."
    assert predictions["t1"]["evidence"][0].startswith("SRC_t | notes.txt, line 1 | ")
    assert check_run_log(setup.out_dir / "run.jsonl") == []
    assert "2 of 2 questions answered, 0 failed" in out
    assert "meadow" not in out and "meadow" not in (setup.out_dir / "run.jsonl").read_text(encoding="utf-8")


def test_the_guard_runs_before_the_first_question(setup, fake: FakeServer) -> None:
    setup(chat(reply()))

    paths = fake.paths()
    assert paths.index("/api/version") < paths.index("/api/generate") < paths.index("/api/ps") < \
        paths.index("/api/chat")


def test_a_model_the_guard_refuses_is_a_usage_error(setup, fake: FakeServer) -> None:
    ready(fake, chat(reply()))
    fake.on("/api/tags", Reply({"models": [{"name": "m:3b", "digest": "e" * 64}]}))

    code, out = setup()

    assert code == 2 and "digest" in out and chats(fake) == 0


def test_a_server_down_at_the_guard_is_exit_3(setup, fake: FakeServer) -> None:
    ready(fake)
    fake.on("/api/version", DOWN)

    assert setup()[0] == 3


def test_a_question_that_failed_is_counted_and_the_run_exits_1(setup, fake: FakeServer) -> None:
    code, out = setup(chat("not json"))

    assert code == 1
    assert [line["status"] for line in lines(setup.out_dir / "run.jsonl") if line["type"] == "answer"] == [
        "unanswered", "unanswered"]
    assert "0 of 2 questions answered, 2 failed" in out


def resumed_log(setup, settings_hash: str | None = None, digest: str = DIGEST) -> RunLog:
    """A log that stopped after two calls of t2, with t1 answered before."""
    log = RunLog(setup.out_dir / "run.jsonl")
    log.run(model_digest=digest, runtime_version="0.9.1", settings_hash=settings_hash or setup.run_hash(),
            prompt_hashes=load_prompts().hashes, commit="c", gpu="g", platform="p")
    path = setup.out_dir / "run.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for entry in ({"type": "call_start", "id": "t1", "num_predict": 1024, "estimate": 900},
                      {"type": "call_finish", "id": "t1", "status": "ok", "generated": 30, "estimate": 900},
                      {"type": "answer", "id": "t1", "status": "ok", "calls": 1, "tokens": 30, "counters": {}},
                      {"type": "call_start", "id": "t2", "num_predict": 1024, "estimate": 900},
                      {"type": "call_finish", "id": "t2", "status": "ok", "generated": 40, "estimate": 900},
                      {"type": "call_start", "id": "t2", "num_predict": 1024, "estimate": 900},
                      {"type": "call_finish", "id": "t2", "status": "ok", "generated": 50, "estimate": 900}):
            handle.write(json.dumps(entry) + "\n")
    (setup.out_dir / "predictions.json").write_text(json.dumps({"t1": {"answer": "Before.", "evidence": []}}),
                                                    encoding="utf-8")
    return log


def test_a_resumed_run_skips_the_answered_and_goes_on_with_the_calls_used(setup, fake: FakeServer) -> None:
    resumed_log(setup)

    code, _ = setup(chat(reply("After.")))

    assert code == 0 and chats(fake) == 1
    answers = [line for line in lines(setup.out_dir / "run.jsonl") if line["type"] == "answer"]
    assert [(a["id"], a["calls"], a["tokens"]) for a in answers] == [("t1", 1, 30), ("t2", 3, 110)]
    predictions = json.loads((setup.out_dir / "predictions.json").read_text(encoding="utf-8"))
    assert predictions["t1"] == {"answer": "Before.", "evidence": []} and predictions["t2"]["answer"] == "After."
    assert check_run_log(setup.out_dir / "run.jsonl") == []


def test_a_resume_cannot_pass_the_call_limit(setup, fake: FakeServer) -> None:
    resumed_log(setup, setup.run_hash(max_calls_per_question=2))

    code, _ = setup(chat(reply("After.")), max_calls_per_question=2)

    assert code == 1 and chats(fake) == 0
    assert lines(setup.out_dir / "run.jsonl")[-1]["status"] == "budget_exhausted"


def test_a_broken_last_line_is_dropped_before_the_run_goes_on(setup, fake: FakeServer) -> None:
    resumed_log(setup)
    with (setup.out_dir / "run.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"type": "call_st')

    code, _ = setup(chat(reply("After.")))

    assert code == 0 and check_run_log(setup.out_dir / "run.jsonl") == []


@pytest.mark.parametrize("settings_hash, digest, word", [("0" * 64, DIGEST, "settings"), (None, "e" * 64, "digest")])
def test_a_log_of_other_settings_or_another_model_is_refused(setup, fake: FakeServer, settings_hash: str | None,
                                                              digest: str, word: str) -> None:
    resumed_log(setup, settings_hash, digest)

    code, out = setup(chat(reply()))

    assert code == 2 and word in out and chats(fake) == 0


def test_an_answered_question_missing_from_the_predictions_is_an_error(setup, fake: FakeServer) -> None:
    resumed_log(setup)
    (setup.out_dir / "predictions.json").write_text("{}", encoding="utf-8")

    code, out = setup(chat(reply()))

    assert code == 2 and "t1" in out and chats(fake) == 0


def test_broken_predictions_are_an_error(setup, fake: FakeServer) -> None:
    resumed_log(setup)
    (setup.out_dir / "predictions.json").write_text('{"t1": {"answer": "a"}, "t1": {"answer": "b"}}',
                                                    encoding="utf-8")

    code, out = setup(chat(reply()))

    assert code == 2 and "twice" in out


def test_predictions_that_are_not_utf8_are_an_error(setup, fake: FakeServer) -> None:
    resumed_log(setup)
    (setup.out_dir / "predictions.json").write_bytes(b'{"t1": {"answer": "\xff"}}')

    code, out = setup(chat(reply()))

    assert code == 2 and "not UTF-8" in out and chats(fake) == 0


def test_a_duplicate_question_id_is_an_error(setup) -> None:
    with pytest.raises(DataError, match="t1 twice"):
        setup(chat(reply()), ask=[setup.questions[0], setup.questions[1], setup.questions[0]])


def test_failures_of_the_server_in_a_row_stop_the_run_with_exit_3(setup, fake: FakeServer) -> None:
    code, out = setup(DOWN, ask=setup.questions)

    # Three questions of two attempts each (transport_retries 1); the fourth is not asked.
    assert code == 3 and chats(fake) == 6
    assert "3 questions in a row" in out
    assert [line["type"] for line in lines(setup.out_dir / "run.jsonl")].count("answer") == 0


def test_a_question_between_failures_resets_their_count(setup, fake: FakeServer) -> None:
    code, out = setup(DOWN, DOWN, chat(reply()), DOWN, ask=setup.questions[:3], max_consecutive_failures=2)

    assert code == 1 and chats(fake) == 5
    assert [a["id"] for a in lines(setup.out_dir / "run.jsonl") if a["type"] == "answer"] == ["t2"]
    assert "t1: calls without an answer line." in out
    assert json.loads((setup.out_dir / "predictions.json").read_text(encoding="utf-8")).keys() == {"t2"}


def test_after_a_reset_the_limit_counts_from_nothing_again(setup, fake: FakeServer) -> None:
    code, _ = setup(DOWN, DOWN, chat(reply()), DOWN, ask=setup.questions, max_consecutive_failures=2)

    assert code == 3 and chats(fake) == 7


def test_one_failure_under_the_limit_goes_on(setup, fake: FakeServer) -> None:
    code, _ = setup(DOWN, DOWN, chat(reply()), ask=setup.questions[:2], max_consecutive_failures=2)

    assert code == 1 and chats(fake) == 3


def test_predictions_are_written_whole_after_each_question(setup, fake: FakeServer) -> None:
    setup(chat(reply("It covers 12.5 hectares.")))

    data = (setup.out_dir / "predictions.json").read_bytes()
    assert b"\r" not in data and data.endswith(b"\n")
    assert not list(setup.out_dir.glob("*.tmp"))


def test_each_call_logs_its_estimate_and_the_server_count_for_the_calibration(setup) -> None:
    # Protective: budgeted_chat writes both into call_finish (package D1); the report reads the first of each question.
    setup(chat(reply()))

    finishes = [line for line in lines(setup.out_dir / "run.jsonl") if line["type"] == "call_finish"]
    assert [line["id"] for line in finishes] == ["t1", "t2"]
    assert all(line["prompt_eval_count"] == 900 and line["estimate"] > 0 for line in finishes)


def test_the_prediction_is_on_disk_before_the_answer_line(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    # Review round 1, 16.11.2026 (mutant M5): a crash between the two answers the question again; it never leaves an
    # answered question without its prediction.
    seen = []
    write = run_module.write_predictions

    def spy(path: Path, predictions: dict) -> None:
        seen.append(sum(line["type"] == "answer" for line in lines(setup.out_dir / "run.jsonl")))
        write(path, predictions)

    monkeypatch.setattr(run_module, "write_predictions", spy)

    setup(chat(reply()))

    assert seen == [0, 1]


def test_run_questions_passes_tool_settings_to_index_store(setup, fake: FakeServer,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    seen_tools: list[object] = []
    real_store = run_module.IndexStore

    def spy(*args: object, **kwargs: object):
        seen_tools.append(args[4] if len(args) > 4 else kwargs.get("tool_settings"))
        return real_store(*args, **kwargs)

    monkeypatch.setattr(run_module, "IndexStore", spy)
    setup(chat(reply()))
    base = setup.settings()
    assert seen_tools == [base.tools]

    seen_tools.clear()
    ready(fake, chat(reply()))
    custom_tools = replace(base.tools, catalogue_note_chars=25)
    settings = replace(base, tools=custom_tools)
    data = setup.out_dir.parent / "data"
    inputs = RunInputs(data, None, load_manifest(data), settings, load_prompts(), "c" * 40, "gpu-x", "platform-y")
    out = io.StringIO()
    code = run_questions(setup.questions[:1], inputs, ModelServer(settings.model), setup.out_dir / "r2.jsonl",
                         setup.out_dir / "p2.json", out, sleep=lambda s: None)
    assert code == 0 and seen_tools == [custom_tools]


def test_other_prompts_refuse_the_resume_and_touch_nothing(setup, fake: FakeServer, tmp_path: Path) -> None:
    # The owner's decision of 16.11.2026: one run, one version of the prompts.
    folder = tmp_path / "prompts"
    shutil.copytree(Path(run_module.__file__).parent / "prompts", folder)
    assert setup(chat(reply()), ask=setup.questions[:1], prompts=load_prompts(folder))[0] == 0
    files = {path.name: path.read_bytes() for path in setup.out_dir.iterdir()}
    (folder / "repair.txt").write_bytes((folder / "repair.txt").read_bytes() + b"Keep it short.\n")

    code, out = setup(ask=setup.questions, prompts=load_prompts(folder))

    assert code == 2 and "settings hash" in out and "prompt" in out
    assert {path.name: path.read_bytes() for path in setup.out_dir.iterdir()} == files
    assert len(fake.bodies("/api/chat")) == 1
