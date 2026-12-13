"""The part sheets of a family provider without a model (1.12.2026, experiment): for each listed Test question, whether
a provider recognises it and, for a provider with a menu, the sheet of every part of the question: the kinds the
program is sure of (or, when there are none, the ranking by words, as the generic part does without a model) and the
facts the generic part would take from them, in the order of the sheet.

    python dev/tools/part_sheets.py --config x.toml --ids ids.txt --out sheets.jsonl [--provider articles]

`x.toml` holds `[answering]` overrides (e.g. the flag of the family and family_part_facts); the data and cache folders
come from the environment and config.local.toml as for every run. `--provider` names one provider (it is used even when
its flag is off); without it the providers that are on are tried in the order of the registry, as the run does. No
model is called. One JSON line per question: {"id", "provider", "recognized", "code", "parts": [{"n", "sure", "kinds",
"sheet": [{"kind", "sentence", "keys", "refs"}]}]}. The question and the text of its parts are never written; a
sentence of a fact is a sentence of the files. The summary printed has counts only.
"""

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TextIO

from genai_skopje.answering.config import RunSettings, load_run_settings
from genai_skopje.config import DEFAULT_CONFIG_FILE, ConfigError, resolve_cache_dir, resolve_data_dir
from genai_skopje.dataset import DataError, Question, Source, load_manifest, load_test
from genai_skopje.families.by_part import _key, part_facts, rank_kinds, sure_kinds_of
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyProvider, Menu, NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.retrieval.guides import Guide, guide_of, is_guide
from genai_skopje.retrieval.query import parse_query
from genai_skopje.retrieval.store import IndexStore, SourceProblem


class NoAsk:
    """The `ask` of the family without a model: no call is ever made, every call gives None."""
    prompts = None

    def __call__(self, system: str, prompt: str, schema: dict, max_tokens: int) -> dict | None:
        return None


def read_ids(text: str) -> list[str]:
    """The question ids of a file: one per line, blank lines and lines that start with # left out, once each."""
    lines = (line.strip() for line in text.splitlines())
    return list(dict.fromkeys(line for line in lines if line and not line.startswith("#")))


def sheet_of_parts(recognized: object, question: Question, settings: RunSettings) -> list[dict]:
    """The parts of a recognised question with their sure kinds, chosen kinds and sheets; none without a menu."""
    if not isinstance(recognized, Menu):
        return []
    answering = settings.answering
    texts = split_parts(question.question, answering.family_parts_max, answering.family_abbreviations) \
        or [question.question]
    menu = list(recognized.kinds())
    ids = [kind.id for kind in menu]
    sure = sure_kinds_of(recognized, texts, ids)
    parts = []
    for number, (text, sure_here) in enumerate(zip(texts, sure), 1):
        kinds = sure_here or rank_kinds(text, menu, answering.family_kinds_per_part, answering.family_stop_words)
        origin: dict[tuple, str] = {}
        facts = part_facts(recognized, text, kinds, NoAsk(), answering, origin)
        parts.append({"n": number, "sure": sure_here, "kinds": kinds, "sheet": [
            {"kind": origin.get(_key(fact), ""), "sentence": fact.sentence or f"{fact.name}: {fact.value}",
             "keys": list(fact.keys), "refs": [ref.field for ref in fact.refs]} for fact in facts]})
    return parts


def guides_of(question: Question, manifest: Mapping[str, Source], store: IndexStore,
              settings: RunSettings) -> tuple[Guide, ...]:
    """The guides of the question's own sources, as the run computes them for the providers."""
    own = [manifest[source_id] for source_id in dict.fromkeys(question.source_ids) if source_id in manifest]
    query = parse_query(question.question, own, settings.retrieval)
    found = []
    for source in own:
        if is_guide(source, settings.retrieval):
            index = store.get(source)
            if not isinstance(index, SourceProblem):
                found.append(guide_of(source, index, query, settings.retrieval))
    return tuple(found)


def recognize(question: Question, chosen: Sequence[FamilyProvider], manifest: Mapping[str, Source], data_dir: Path,
              guides: Sequence[Guide], settings: RunSettings, cache_dir: Path | None) -> tuple[str, object | None, str]:
    """The first provider that recognises the question: (its name, what it recognised, "ok"), or ("", None, the code
    of the last refusal, prefixed by its provider when several are tried)."""
    code = "not_recognized"
    for provider in chosen:
        try:
            found = provider.recognize(question, manifest, data_dir, tuple(guides), settings, cache_dir)
        except NotRecognized as error:
            code = error.code if len(chosen) == 1 else f"{provider.name}:{error.code}"
            continue
        except Exception as error:  # the run falls back on a crash; the tool reports it
            return "", None, f"{provider.name}:CRASH:{type(error).__name__}"
        if found is not None:
            return provider.name, found, "ok"
    return "", None, code


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO,
         registry=providers) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/part_sheets.py")
    parser.add_argument("--config", required=True, type=Path, help="a toml file with [answering] overrides")
    parser.add_argument("--ids", required=True, type=Path, help="a file of question ids")
    parser.add_argument("--out", required=True, type=Path, help="the JSON lines to write")
    parser.add_argument("--provider", default="", help="the one provider to use")
    args = parser.parse_args(argv)
    try:
        settings = load_run_settings(args.config)
        data_dir = resolve_data_dir(environ, config_file)
        cache_dir = resolve_cache_dir(environ, config_file, data_dir)
        manifest = load_manifest(data_dir)
        questions = {question.id: question for question in load_test(data_dir, manifest)}
        ids = read_ids(args.ids.read_text(encoding="utf-8"))
    except (OSError, ConfigError, DataError) as error:
        print(f"Error: {error}", file=out)
        return 2
    every = registry()
    chosen = [p for p in every if p.name == args.provider] if args.provider else \
        [p for p in every if p.enabled(settings.answering)]
    unknown = [item for item in ids if item not in questions]
    if not chosen or unknown:
        print(f"Error: {'no such provider or none is on' if not chosen else f'{len(unknown)} unknown question ids'}.",
              file=out)
        return 2
    lines, codes, kinds = [], Counter(), Counter()
    # The guides are computed (and the sources indexed) only when several providers are tried: the articles family
    # does not read them.
    opened = nullcontext() if args.provider else IndexStore(data_dir, settings.readers, settings.retrieval, cache_dir,
                                                            settings.tools)
    with opened as store:
        for question_id in ids:
            question = questions[question_id]
            guides = guides_of(question, manifest, store, settings) if store is not None else ()
            name, found, code = recognize(question, chosen, manifest, data_dir, guides, settings, cache_dir)
            parts = sheet_of_parts(found, question, settings) if found is not None else []
            codes[code] += 1
            kinds.update(fact["kind"] for part in parts for fact in part["sheet"])
            lines.append(json.dumps({"id": question_id, "provider": name, "recognized": found is not None,
                                     "code": code, "parts": parts}, ensure_ascii=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")
    print(f"Questions: {len(ids)}; recognized {codes['ok']}; codes " + ", ".join(
        f"{code} {count}" for code, count in sorted(codes.items())) + "; facts by kind " + ", ".join(
        f"{kind or '?'} {count}" for kind, count in sorted(kinds.items())) + f". Wrote {args.out}.", file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
