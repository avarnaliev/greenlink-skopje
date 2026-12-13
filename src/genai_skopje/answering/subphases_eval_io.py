"""Phase-1 JSONL diagnostic exporter and CLI for `single` and `subphases` modes (package D1-P, 27.11.2026).

Produces JSONL records compatible with `phase1_eval.py` (`--ab` and `--check-identical`), recording `id`, `ok`,
`calls`, `tokens`, `failures`, `raw`, `corrected`, `marks`, and per-call `attempts` for both monolithic D1
(`understand_mode = "single"`) and subphased D1-P (`understand_mode = "subphases"`).

Standalone runs via `export_phase1_jsonl` / `run_phase1_cli` operate without a SQL session (`sources=()` and
`tables=()`, so no `SessionTable` tables or columns are supplied) and therefore measure Phase-1 prompts in
isolation rather than P4/P5's live-session table/column grounding.

CLI usage:
    python -m genai_skopje.answering.subphases_eval_io <config.toml> <inputs.json> <out.jsonl> \\
        [--mode single|subphases] [--fallback monolithic_if_early|none]
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TextIO

from genai_skopje.answering.config import RunSettings, load_run_settings
from genai_skopje.answering.correction import correct_understanding
from genai_skopje.answering.lexicon import Lexicon, lexicon_path, load_lexicon
from genai_skopje.answering.prompts import Prompts, load_prompts
from genai_skopje.answering.subphases_call import FALLBACK_MODES, SubphaseLimits, ask_understanding_subphases
from genai_skopje.answering.understanding import ask_understanding, reading_record, understanding_notes
from genai_skopje.budget import QuestionBudget
from genai_skopje.config import ConfigError
from genai_skopje.dataset import Question, Source
from genai_skopje.model.guard import check_model
from genai_skopje.model.server import ChatReply, ModelServer
from genai_skopje.sql.agent import _room
from genai_skopje.sql.engine import SessionTable

EVAL_MODES = ("single", "subphases")


def evaluate_question_phase1(
    question: Question,
    settings: RunSettings,
    server: ModelServer,
    *,
    prompts: Prompts | None = None,
    lexicon: Lexicon | None = None,
    sources: Sequence[Source] = (),
    tables: Sequence[SessionTable] = (),
    top_source_ids: frozenset[str] = frozenset(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, object]:
    """Run Phase-1 understanding on `question` in `single` or `subphases` mode and return its eval record."""
    answering = settings.answering
    if answering.understand_mode not in EVAL_MODES:
        raise ConfigError(
            f"Phase-1 evaluation requires understand_mode in {EVAL_MODES}, not {answering.understand_mode!r}."
        )
    active_prompts = prompts or load_prompts()
    active_lexicon = lexicon or load_lexicon(
        lexicon_path(answering.understand_lexicon), max_decimals=answering.understand_max_decimals,
    )
    budget = QuestionBudget(question.id, settings.question_max_calls, settings.model.max_tokens)
    notes = understanding_notes(question.question, question.context, answering.sql_date_notes_max_lines)
    attempts_log: list[dict[str, object]] = []
    original_chat = server.chat

    def recording_chat(
        messages: list[dict], schema: dict | None, num_predict: int, *args: object, **kwargs: object,
    ) -> ChatReply:
        reply = original_chat(messages, schema, num_predict, *args, **kwargs)  # type: ignore[arg-type]
        attempts_log.append({
            "num_predict": num_predict,
            "think": kwargs.get("think", args[0] if args else None),
            "content": reply.content,
            "thinking": reply.thinking,
            "eval_count": reply.eval_count,
            "prompt_eval_count": reply.prompt_eval_count,
            "done_reason": reply.done_reason,
            "seconds": round(reply.seconds, 2),
            "user_prompt": messages[-1]["content"],
        })
        return reply

    started = clock()
    server.chat = recording_chat  # type: ignore[method-assign]
    try:
        if answering.understand_mode == "subphases":
            limits = SubphaseLimits(
                max_calls=answering.understand_subphase_max_calls,
                max_tokens=answering.understand_subphase_max_tokens,
                retries=answering.understand_subphase_retries,
                p3_max_tokens=answering.understand_p3_max_tokens,
                p4_max_tokens=answering.understand_p4_max_tokens,
                p5_max_tokens=answering.understand_p5_max_tokens,
                p3_max_parts=answering.understand_p3_max_parts,
                quote_max_chars=answering.understand_quote_max_chars,
                early_call_limit=answering.understand_sub_early_call_limit,
                max_tables=answering.understand_sub_max_tables,
                max_cols=answering.understand_sub_max_cols,
                max_decimals=answering.understand_max_decimals,
                fallback=answering.understand_fallback,
                monolithic_max_tokens=answering.understand_max_tokens,
            )
            reading, counters = ask_understanding_subphases(
                question, active_lexicon, active_prompts, server, budget,
                room=lambda cap: _room(budget, settings, cap)(),
                limits=limits, notes=notes, packing=settings.packing,
                sources=sources, tables=tables, top_source_ids=top_source_ids,
                sleep=sleep, clock=clock,
            )
        else:
            reading, counters = ask_understanding(
                question, active_lexicon, active_prompts, server, budget,
                cap=_room(budget, settings, answering.understand_max_tokens),
                attempts=answering.understand_max_attempts,
                notes=notes, packing=settings.packing, sleep=sleep,
            )
    finally:
        server.chat = original_chat  # type: ignore[method-assign]

    row: dict[str, object] = {
        "id": question.id,
        "mode": answering.understand_mode,
        "notes": notes,
        "ok": counters.ok,
        "calls": counters.calls,
        "tokens": counters.tokens,
        "failures": list(counters.failures),
        "raw": None,
        "corrected": None,
        "marks": [],
        "attempts": attempts_log,
        "seconds": round(max(0.0, clock() - started), 2),
    }
    if reading is not None:
        corrected, marks = correct_understanding(reading, question.question, active_lexicon)
        row["raw"] = json.loads(json.dumps(reading_record(reading), ensure_ascii=False))
        row["corrected"] = json.loads(json.dumps(reading_record(corrected), ensure_ascii=False))
        row["marks"] = list(dict.fromkeys((*counters.marks, *marks)))
    return row


def export_phase1_jsonl(
    items: Sequence[Mapping[str, object]],
    out_path: Path,
    settings: RunSettings,
    server: ModelServer,
    *,
    prompts: Prompts | None = None,
    lexicon: Lexicon | None = None,
    on_row: Callable[[dict[str, object]], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> list[dict[str, object]]:
    """Run Phase-1 evaluation over `items` and write pure-LF JSONL records to `out_path`."""
    active_prompts = prompts or load_prompts()
    active_lexicon = lexicon or load_lexicon(
        lexicon_path(settings.answering.understand_lexicon),
        max_decimals=settings.answering.understand_max_decimals,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            question = Question(
                str(item["id"]),
                str(item.get("case_id", "")),
                str(item.get("domain", "")),
                str(item["question"]),
                str(item.get("context", "")),
                (),
            )
            row = evaluate_question_phase1(
                question, settings, server,
                prompts=active_prompts, lexicon=active_lexicon, sleep=sleep, clock=clock,
            )
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            rows.append(row)
            if on_row is not None:
                on_row(row)
    return rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="subphases_eval_io")
    parser.add_argument("config", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=EVAL_MODES, default=None)
    parser.add_argument("--fallback", choices=FALLBACK_MODES, default=None)
    return parser


def run_phase1_cli(
    argv: Sequence[str],
    *,
    stdout: TextIO = sys.stdout,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """CLI entrypoint for Phase-1 JSONL diagnostic runs (`0` on success, `2` on invalid input/config)."""
    args = _build_parser().parse_args(argv)
    try:
        settings = load_run_settings(args.config)
        raw_items = json.loads(args.inputs.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ConfigError) as error:
        print(f"error: {error}", file=stdout, flush=True)
        return 2
    if not isinstance(raw_items, list) or not raw_items:
        print("error: inputs must be a non-empty JSON array.", file=stdout, flush=True)
        return 2
    overrides: dict[str, object] = {"sql_understand": True}
    if args.mode is not None:
        overrides["understand_mode"] = args.mode
    if args.fallback is not None:
        overrides["understand_fallback"] = args.fallback
    settings = replace(settings, answering=replace(settings.answering, **overrides))
    server = ModelServer(settings.model)
    identity = check_model(server)
    print(
        f"model: {settings.model.name} {identity.digest} {identity.runtime_version} "
        f"mode={settings.answering.understand_mode} fallback={settings.answering.understand_fallback}",
        file=stdout,
        flush=True,
    )
    export_phase1_jsonl(
        raw_items,
        args.out,
        settings,
        server,
        on_row=lambda r: print(
            f"{r['id']} {'ok' if r['ok'] else 'FAIL'} calls={r['calls']} tokens={r['tokens']} "
            f"failures={r['failures']} marks={r['marks']}",
            file=stdout,
            flush=True,
        ),
        sleep=sleep,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(run_phase1_cli(sys.argv[1:]))
