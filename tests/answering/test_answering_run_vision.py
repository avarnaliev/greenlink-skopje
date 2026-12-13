"""The image descriptions in a run (round 013, 23.11.2026): the capability asked once per run, a description before
the answer within the question's budget (decision Z5 of 23.11.2026: the call limit grows only by the descriptions
used), its counters in the answer line, evidence that cites it, and a question without images as before."""

import io
import json
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

import genai_skopje.answering.run as run_module
from answerfixtures import FILES, chat, folder, label_of, packed_for, ready, reply, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.budget import check_run_log
from genai_skopje.dataset import Question, load_manifest
from genai_skopje.locators import Description
from genai_skopje.model.server import ModelServer
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.vision.view import View, admitted
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture

DESCRIPTION = "A plan with two green areas and a blue pond between them."
SHOW = {"model_info": {"general.parameter_count": 3_000_000_000}, "details": {"quantization_level": "F16"},
        "license": "Licence v1"}


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 32), (20, 140, 40)).save(buffer, "PNG")
    return buffer.getvalue()


IMAGE_FILES = FILES | {"SRC_i": ("plan.png", png())}
IMAGE_QUESTION = Question("q1", "case", "domain", "Which green areas does the plan show?", "", ("SRC_t", "SRC_i"))
TEXT_QUESTION = Question("q2", "case", "domain", "How large is the meadow park in hectares?", "",
                         ("SRC_t", "SRC_g", "SRC_w"))


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def setup(tmp_path: Path, fake: FakeServer):
    data, sources = folder(tmp_path, IMAGE_FILES)
    manifest = load_manifest(data)
    out_dir = tmp_path / "out"

    def settings_of(answering: dict | None = None, **vision: object):
        settings = run_settings(fake.url, **({"agent": False} | (answering or {})))
        return replace(settings, vision=replace(settings.vision, **vision))

    def run(*replies: Reply, ask: list[Question], capabilities: object = ["completion", "vision"],
            out: Path = out_dir, answering: dict | None = None, **vision: object) -> tuple[int, str]:
        ready(fake, *replies)
        fake.on("/api/show", Reply(SHOW | ({} if capabilities is None else {"capabilities": capabilities})))
        settings = settings_of(answering, **vision)
        inputs = RunInputs(data, None, manifest, settings, load_prompts(), "c" * 40, "gpu-x", "platform-y")
        text = io.StringIO()
        code = run_questions(ask, inputs, ModelServer(settings.model), out / "run.jsonl", out / "predictions.json",
                             text, sleep=lambda seconds: None)
        return code, text.getvalue()

    def label(description: str = DESCRIPTION) -> str:
        """The label the pack gives the description, as the run packs it."""
        settings = settings_of()
        view = View({sources["SRC_i"].sha256: ((Description(None), description),)}, settings.readers.max_chunk_chars)
        with IndexStore(data, settings.readers, settings.retrieval, None, settings.tools) as store, admitted(view):
            packed, _ = packed_for(IMAGE_QUESTION, data, sources, store, settings)
        return label_of(packed, "SRC_i", description)

    run.out_dir, run.label, run.data = out_dir, label, data
    return run


def max_calls_seen(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The call limit of each question's budget when its answering starts."""
    seen: list[int] = []
    real = run_module.answer_question

    def spy(*args: object, budget, **kwargs: object):
        seen.append(budget.max_calls)
        return real(*args, budget=budget, **kwargs)

    monkeypatch.setattr(run_module, "answer_question", spy)
    return seen


def test_an_image_question_gets_its_description_before_the_answer_and_cites_it(setup, fake: FakeServer,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    label = setup.label()
    seen = max_calls_seen(monkeypatch)

    code, out = setup(chat(DESCRIPTION, eval_count=30),
                      chat(reply("Two green areas.", [{"label": label, "claim": "two green areas"}])),
                      ask=[IMAGE_QUESTION])

    assert code == 0 and "1 of 1 questions answered" in out
    bodies = fake.bodies("/api/chat")
    assert len(bodies) == 2 and "images" in bodies[0]["messages"][0] and bodies[0]["think"] is False
    assert all("images" not in message for message in bodies[1]["messages"])
    assert DESCRIPTION in bodies[1]["messages"][-1]["content"]
    # One answering call more than the run's ten, for the one description used.
    assert seen == [11]
    log = lines(setup.out_dir / "run.jsonl")
    assert [(line["type"], line.get("stage")) for line in log[1:]] == [
        ("call_start", "vision"), ("call_finish", "vision"), ("call_start", None), ("call_finish", None),
        ("answer", None)]
    answer = log[-1]
    assert (answer["calls"], answer["tokens"]) == (2, 50)
    assert {key: answer["counters"][key] for key in ("vision_calls", "vision_cached", "vision_tokens",
                                                     "vision_skipped")} == {
        "vision_calls": 1, "vision_cached": 0, "vision_tokens": 30, "vision_skipped": []}
    predictions = json.loads((setup.out_dir / "predictions.json").read_text(encoding="utf-8"))
    assert predictions["q1"]["evidence"] == ["SRC_i | plan.png, description | two green areas"]
    assert check_run_log(setup.out_dir / "run.jsonl") == []
    assert check_run_log(setup.out_dir / "run.jsonl", max_calls=1) == ["q1: 2 calls, over 1."]
    assert "green areas" not in out


def test_the_capability_is_asked_once_per_run(setup, fake: FakeServer) -> None:
    setup(chat(DESCRIPTION), chat(reply()), ask=[IMAGE_QUESTION, replace(IMAGE_QUESTION, id="q3"), TEXT_QUESTION])

    # The guard's own look, and the capability once.
    assert len(fake.bodies("/api/show")) == 2


@pytest.mark.parametrize("capabilities", [["completion"], None, "vision"], ids=["without-vision", "missing",
                                                                                  "wrong-shape"])
def test_a_model_that_cannot_see_gets_no_description(setup, fake: FakeServer, monkeypatch: pytest.MonkeyPatch,
                                                     capabilities: object) -> None:
    seen = max_calls_seen(monkeypatch)

    code, _ = setup(chat(reply()), ask=[IMAGE_QUESTION], capabilities=capabilities)

    assert code == 0 and len(fake.bodies("/api/chat")) == 1 and seen == [10]
    answer = lines(setup.out_dir / "run.jsonl")[-1]
    assert answer["calls"] == 1 and answer["counters"]["vision_skipped"] == ["vision_no_capability"]


def test_with_vision_off_the_capability_is_not_asked_and_the_image_is_skipped(setup, fake: FakeServer,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    seen = max_calls_seen(monkeypatch)

    code, _ = setup(chat(reply()), ask=[IMAGE_QUESTION], enabled=False)

    assert code == 0 and len(fake.bodies("/api/show")) == 1 and seen == [10]
    assert lines(setup.out_dir / "run.jsonl")[-1]["counters"]["vision_skipped"] == ["vision_off"]


def test_a_description_that_failed_still_counts_its_call(setup, fake: FakeServer,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    seen = max_calls_seen(monkeypatch)

    code, _ = setup(Reply({"error": "bad image"}, 400), chat(reply()), ask=[IMAGE_QUESTION])

    assert code == 0 and seen == [11]
    answer = lines(setup.out_dir / "run.jsonl")[-1]
    assert (answer["calls"], answer["counters"]["vision_skipped"]) == (2, ["vision_model_error"])
    assert check_run_log(setup.out_dir / "run.jsonl") == []


def test_the_call_limit_never_passes_the_model_s_limit(setup, fake: FakeServer,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    seen = max_calls_seen(monkeypatch)

    setup(chat(DESCRIPTION), chat(reply()), ask=[IMAGE_QUESTION], answering={"max_calls_per_question": 15})

    # Fifteen answering calls and one description would be sixteen: the model's fifteen hold.
    assert seen == [15]


# Guard test: a question without images is logged and answered exactly as without vision.
def test_a_question_without_images_is_as_without_vision(setup, fake: FakeServer, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    seen = max_calls_seen(monkeypatch)
    setup(chat(reply("It covers 12.5 hectares.")), ask=[TEXT_QUESTION], out=tmp_path / "on")
    setup(chat(reply("It covers 12.5 hectares.")), ask=[TEXT_QUESTION], out=tmp_path / "off", enabled=False)

    def calls(folder: Path) -> list[dict]:
        return [{key: value for key, value in line.items() if key != "seconds"}
                for line in lines(folder / "run.jsonl")[1:]]

    assert calls(tmp_path / "on") == calls(tmp_path / "off")
    assert not any(key.startswith("vision") for key in calls(tmp_path / "on")[-1]["counters"])
    assert seen == [10, 10]
    assert (tmp_path / "on" / "predictions.json").read_bytes() == (tmp_path / "off" / "predictions.json").read_bytes()
