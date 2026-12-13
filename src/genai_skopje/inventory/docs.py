"""The catalogue metadata and the text documents of an inventory question (family K19, 1.12.2026, experiment): the
description of the dataset, the record count the catalogue lists, the code lists and the sentences that state rules."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.answering.postprocess import cut_at_word
from genai_skopje.dataset import Source
from genai_skopje.families.by_part import _base_words
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.inventory.entities import Entities, field_pattern, has_word
from genai_skopje.inventory.schema import CODE, Inventory

META = "meta"
DOC_PREFIX = "doc:"
_TEXT_SUFFIXES = (".md", ".txt")
_PAIR = re.compile(r"(?<![\w.])(-?\d+)\s*[=:]\s*([^\W\d_][^;,|]*)")
_TABLE_ROW = re.compile(r"^\s*\|?\s*(-?\d+)\s*\|\s*([^\W\d_][^|]*?)\s*\|?\s*$")
_SENTENCES = re.compile(r"(?<=[.!?;])\s+")
_WITHOUT = re.compile(r"\bwithout\s+[A-Za-z][A-Za-z0-9-]*", re.IGNORECASE)
_INCLUDING = re.compile(r"\bincluding\s+[A-Za-z][A-Za-z0-9-]*", re.IGNORECASE)
_NOT_START = re.compile(r"\bnot\s+", re.IGNORECASE)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9-]*")
_HYPHEN_WORD = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")
_CLAUSE_STOP = frozenset({
    "of", "in", "to", "for", "on", "as", "or", "and", "from", "with", "by", "that", "which", "than", "at", "be", "the",
})


def _rule_keys(sentence: str, code_words: Sequence[str] = ()) -> tuple[str, ...]:
    """Extract up to 4 short literal convention phrases from a document or catalogue sentence."""
    keys: list[str] = []

    def push(phrase: str) -> None:
        if phrase and phrase in sentence and phrase not in keys:
            keys.append(phrase)

    for pattern in (_WITHOUT, _INCLUDING):
        for match in pattern.finditer(sentence):
            push(match.group(0).strip())
    for match in _NOT_START.finditer(sentence):
        pos = match.end()
        # Scan consecutive words after "not" until punctuation or a clause boundary.
        tokens: list[tuple[str, int]] = []
        cursor = pos
        while cursor < len(sentence):
            tok = _TOKEN.match(sentence, cursor)
            if not tok:
                break
            tokens.append((tok.group(0), tok.end()))
            cursor = tok.end()
            while cursor < len(sentence) and sentence[cursor] == " ":
                cursor += 1
            if cursor == tok.end():
                break
            if len(tokens) >= 5:
                break
        if not tokens:
            continue
        first_low = tokens[0][0].lower()
        if first_low in ("a", "an"):
            end = None
            taken = 0
            for word, word_end in tokens[1:]:
                if word.lower() in _CLAUSE_STOP or taken >= 3:
                    break
                end = word_end
                taken += 1
            if end is not None:
                push(sentence[match.start():end])
        elif first_low not in _CLAUSE_STOP:
            push(sentence[match.start():tokens[0][1]])
    code_set = {word.lower() for word in code_words}
    if code_set:
        for match in _HYPHEN_WORD.finditer(sentence):
            token = match.group(0)
            if any(part.lower() in code_set for part in token.split("-")):
                push(token)
    return tuple(keys[:4])


@dataclass(frozen=True)
class Doc:
    source: Source
    lines: tuple[str, ...]

    @property
    def tag(self) -> str:
        return DOC_PREFIX + self.source.source_id


def read_metadata(path: Path, max_bytes: int) -> dict | None:
    """The `result` of a catalogue package_show response, None for any other file. The keys read (title, notes,
    resources with total_record_count) are those of a CKAN package_show response."""
    try:
        if path.stat().st_size > max_bytes:
            return None
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    result = document.get("result") if isinstance(document, dict) else None
    if isinstance(result, dict) and any(key in result for key in ("title", "notes", "resources")):
        return result
    return None


def read_doc(source: Source, data_dir: Path, max_bytes: int) -> Doc | None:
    if PurePath(source.original_file or source.file).suffix.lower() not in _TEXT_SUFFIXES:
        return None
    try:
        path = data_dir / source.file
        if path.stat().st_size > max_bytes:
            return None
        return Doc(source, tuple(path.read_text(encoding="utf-8-sig", errors="replace").splitlines()))
    except OSError:
        return None


def _flat(text: object) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.replace("*", "").replace("#", "").split())


def _safe_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        try:
            str(value)
        except ValueError:
            return None
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            try:
                parsed = int(stripped)
                str(parsed)
            except ValueError:
                return None
            return parsed
    return None


def about_facts(meta: Mapping, exported: int, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    """The description of the dataset (cut) and the record count the catalogue lists against the export's."""
    facts: list[Fact] = []
    title, notes = _flat(meta.get("title")), _flat(meta.get("notes"))
    if title or notes:
        text = cut_at_word(f"{title}. {notes}" if title and notes else title or notes, cfg.inventory_about_chars)
        sentence = f"The catalogue describes the dataset: {text}"
        facts.append(Fact("about", "description of the dataset", cut_at_word(title or text, 60), "",
                          (RowRef(META, None, "result/notes"),), sentence=sentence,
                          keys=_rule_keys(text, cfg.inventory_code_words)))
    raw_resources = meta.get("resources")
    resources = raw_resources if isinstance(raw_resources, list) else []
    listed = []
    for place, resource in enumerate(resources):
        if not isinstance(resource, Mapping):
            continue
        count = _safe_int(resource.get("total_record_count"))
        if count is not None:
            listed.append((place, count, _flat(resource.get("name"))))
    if listed:
        said = "; ".join(f"the catalogue lists {count} records" + (f" for the resource {name}" if name else "")
                         for _, count, name in listed)
        gap = ""
        if len(listed) == 1:
            more = listed[0][1] - exported
            try:
                gap_str = str(abs(more))
            except ValueError:
                gap_str = ""
            if gap_str:
                gap = (f", so the catalogue lists {gap_str} {'more' if more > 0 else 'fewer'} records than the export "
                       f"holds" if more else ", the same number as the catalogue lists")
        facts.append(Fact("about", "records listed by the catalogue", listed[0][1], "count",
                          tuple(RowRef(META, None, f"result/resources/{place}/total_record_count")
                                for place, _, _ in listed),
                          sentence=f"{said[0].upper()}{said[1:]}; the export holds {exported} records{gap}.",
                          keys=(str(listed[0][1]), str(exported))))
    return facts[:limit]


def code_lists(docs: Sequence[Doc], inventory: Inventory, names: Sequence[str]) -> dict[str, tuple[str, int, str]]:
    """For each field, the first inline code-meaning list (line naming the field with at least two "<int> = <words>" or
    "<int>: <words>" pairs) or Markdown table under a line naming the field with at least two "<code> | <meaning>" rows:
    (document tag, line number, text)."""
    found: dict[str, tuple[str, int, str]] = {}
    for name in names:
        pattern = field_pattern(inventory, name)
        for doc in docs:
            if name in found:
                break
            for number, line in enumerate(doc.lines, 1):
                if pattern.search(line) and len(_PAIR.findall(line)) >= 2:
                    found[name] = (doc.tag, number, " ".join(line.split()))
                    break
            if name in found:
                break
            for idx, line in enumerate(doc.lines):
                if not pattern.search(line):
                    continue
                pairs: list[tuple[str, str]] = []
                first_line = idx + 1
                for offset in range(1, min(20, len(doc.lines) - idx)):
                    candidate = doc.lines[idx + offset]
                    if not candidate.strip():
                        if pairs:
                            break
                        continue
                    match = _TABLE_ROW.match(candidate)
                    if match:
                        pairs.append((match.group(1), " ".join(match.group(2).split())))
                    elif pairs:
                        break
                if len(pairs) >= 2:
                    summary = ", ".join(f"{code} = {label}" for code, label in pairs[:12])
                    found[name] = (doc.tag, first_line, f"{name}: {summary}")
                    break
    return found


def rules_facts(docs: Sequence[Doc], inventory: Inventory, ents: Entities, part: str, cfg: AnsweringSettings,
                limit: int) -> list[Fact]:
    """The sentences of the documents that share most base words with the part, a bonus for each field name and matched
    value of the question that a sentence holds (and a role bonus for code-word sentences when a code column is named);
    at most inventory_rules_sentences, each with its line."""
    stops, irregular = cfg.family_stop_words, cfg.family_irregular_plurals
    wanted = _base_words(part, stops, irregular)
    has_code_field = any(inventory.role(name) == CODE for name in ents.fields)
    # Every sentence of every document in order: (document tag, line, sentence, paragraph); a blank line ends a paragraph.
    flat: list[tuple[str, int, str, int]] = []
    for doc in docs:
        paragraph = 0
        for number, line in enumerate(doc.lines, 1):
            if not line.strip():
                paragraph += 1
                continue
            for sentence in _SENTENCES.split(line):
                sentence = " ".join(sentence.split())
                if len(sentence.split()) >= 3:
                    flat.append((doc.tag, number, sentence, paragraph))
    found: list[tuple[int, int, int, int, int]] = []
    for place, (_, _, sentence, _) in enumerate(flat):
        shared = len(wanted & _base_words(sentence, stops, irregular))
        bonus = sum(1 for name in ents.fields if field_pattern(inventory, name).search(sentence))
        bonus += sum(1 for item in ents.values if item.value.lower() in sentence.lower())
        if has_code_field:
            bonus += sum(1 for word in cfg.inventory_code_words if has_word(sentence, (word,)))
        if shared or bonus:
            found.append((-(shared + bonus), len(sentence), place, bonus, shared))
    found.sort()
    filter_groups = (cfg.inventory_zero_words, cfg.inventory_positive_words, cfg.inventory_blank_words,
                     cfg.inventory_remove_words)

    def unasked_filter(sentence: str) -> bool:
        return any(has_word(sentence, group) and not has_word(part, group) for group in filter_groups)

    room = min(limit, cfg.inventory_rules_sentences)
    chosen: list[int] = []
    for _, _, place, bonus, shared in found:
        if len(chosen) >= room:
            break
        if place in chosen:
            continue
        # A sentence chosen by a field or value of the question brings the next one of its paragraph. When the sentence
        # only matched by field/value (no shared words) and states a filter rule the part did not ask about, put an
        # unconditional following rule from the same paragraph ahead of it.
        follow = place + 1
        has_follow = (bonus and follow < len(flat) and follow not in chosen
                      and flat[follow][0] == flat[place][0] and flat[follow][3] == flat[place][3])
        if has_follow and not shared and unasked_filter(flat[place][2]) and not unasked_filter(flat[follow][2]):
            chosen.append(follow)
            if len(chosen) < room:
                chosen.append(place)
            continue
        chosen.append(place)
        if has_follow and len(chosen) < room:
            chosen.append(follow)
    return [Fact("rules", "sentence of the documents", f"line {flat[place][1]}", "",
                 (RowRef(flat[place][0], flat[place][1]),),
                 sentence=f"The documents say: {cut_at_word(flat[place][2], cfg.inventory_about_chars)}",
                 keys=_rule_keys(cut_at_word(flat[place][2], cfg.inventory_about_chars), cfg.inventory_code_words))
            for place in chosen]
