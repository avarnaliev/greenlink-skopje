"""Helpers for the answering tests (package D2 plan, 16.11.2026): a small invented data folder with a text source, a
guide and a workbook, its real retrieval and pack, the run settings, and a fake model server that passes the guard.
No source, question or answer of the challenge is used."""

import json
from dataclasses import replace
from pathlib import Path

from conftest import TEST_COLUMNS, TRAIN_COLUMNS, question_row, write_csv
from genai_skopje.answering.config import RunSettings, load_run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.packing import Packed, pack
from genai_skopje.retrieval import RetrievalResult, retrieve
from genai_skopje.retrieval.store import IndexStore
from model.fakeserver import FakeServer, Reply, chat_body
from packing.packingfixtures import data_folder, xlsx

DIGEST = "d" * 64
PINS = {"name": "m:3b", "digest": DIGEST, "runtime_version": "0.9.1", "retry_wait_seconds": 0}
# Two paragraphs: line 1 and line 3.
NOTES = b"The meadow park covers 12.5 hectares.\n\nThe pond holds 3,400 cubic metres of water.\n"
GUIDE = b"Areas are given in hectares. The budget workbook lists spending by item and year.\n"
BOOK = xlsx({"Spend": {1: ["Item", 2031, 2032], 2: ["Parks", 1250, 1300], 3: ["Roads", 900, 950]},
             "Notes": {1: ["Note"], 2: ["Draft figures."]}})
FILES = {"SRC_t": ("notes.txt", NOTES), "SRC_g": ("ReadingGuide.txt", GUIDE), "SRC_w": ("budget.xlsx", BOOK)}
QUESTION_TEXT = "How large is the meadow park in hectares?"


def run_settings(endpoint: str = "http://127.0.0.1:11434", model: dict | None = None,
                 **answering: object) -> RunSettings:
    """The default run settings with the fake server's endpoint and pins, `model` over the model settings (not checked
    again) and `answering` over the defaults."""
    settings = load_run_settings(None, {"endpoint": endpoint} | PINS)
    return replace(settings, model=replace(settings.model, **(model or {})),
                   answering=replace(settings.answering, **answering))


def label_of(packed: Packed, source_id: str, text: str) -> str:
    """The label of the first place of a source whose text holds `text`."""
    return next(name for name, label in packed.labels.items() if label.source_id == source_id and text in label.text)


def folder(tmp_path: Path, files: dict[str, tuple[str, bytes]] | None = None) -> tuple[Path, dict[str, Source]]:
    return data_folder(tmp_path, FILES if files is None else files)


def question(source_ids: tuple[str, ...] = ("SRC_t", "SRC_g", "SRC_w"), text: str = QUESTION_TEXT,
             qid: str = "q1", context: str = "") -> Question:
    return Question(qid, "case", "domain", text, context, source_ids)


def packed_for(q: Question, data: Path, sources: dict[str, Source], store: IndexStore,
               settings: RunSettings) -> tuple[Packed, RetrievalResult]:
    found = retrieve(q, sources, data, store=store, settings=settings.retrieval)
    return pack(q, found, sources, store=store, settings=settings.packing), found


def reply(answer: str = "The park covers 12.5 hectares.", citations: list | None = None,
          requests: list | None = None, **extra: object) -> str:
    return json.dumps({"answer": answer, "citations": [] if citations is None else citations,
                       "requests": [] if requests is None else requests} | extra)


def chat(content: str, eval_count: int = 20, done_reason: str = "stop", prompt_eval_count: int = 900) -> Reply:
    return Reply(chat_body(content, eval_count=eval_count, prompt_eval_count=prompt_eval_count,
                           done_reason=done_reason))


def ready(fake: FakeServer, *chats: Reply) -> FakeServer:
    """A server the guard accepts (the pinned name, digest and version, loaded fully on the GPU), with these chat
    replies in order; the last one repeats."""
    fake.on("/api/version", Reply({"version": "0.9.1"}))
    fake.on("/api/tags", Reply({"models": [{"name": "m:3b", "digest": DIGEST}]}))
    fake.on("/api/show", Reply({"model_info": {"general.parameter_count": 3_000_000_000},
                                "details": {"quantization_level": "F16"}, "license": "Licence v1"}))
    fake.on("/api/generate", Reply({"response": ""}))
    fake.on("/api/ps", Reply({"models": [{"name": "m:3b", "size": 10, "size_vram": 10}]}))
    fake.on("/api/chat", *(chats or (chat(reply()),)))
    return fake


def challenge_files(data: Path, train: list[dict[str, str]], test: list[dict[str, str]] | None = None) -> None:
    """Train.csv and Test.csv next to the manifest of `folder`: rows of conftest.question_row."""
    write_csv(data / "Train.csv", TRAIN_COLUMNS, [row | {"Answer": "x", "Evidence": "[]"} for row in train])
    write_csv(data / "Test.csv", TEST_COLUMNS, test or [question_row("q9", ["SRC_t"])])


def train_row(qid: str, sources: tuple[str, ...] = ("SRC_t", "SRC_g", "SRC_w")) -> dict[str, str]:
    return question_row(qid, list(sources)) | {"Question": QUESTION_TEXT}
