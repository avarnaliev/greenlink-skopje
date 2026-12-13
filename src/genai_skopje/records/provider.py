"""The record family (1.12.2026, experiment): the provider of record tables for the generic part (families/). It
recognises a question whose files are JSON record tables with their metadata and text documents, reads what each part
of the question names, decides the kinds of facts each part needs, and computes them; the model only writes."""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import LocatorError, format_locator, parse_locator
from genai_skopje.records.load import Files, load_files
from genai_skopje.records.menu import KINDS, FactLimits, Facts, asks_missing, decide_kinds, weights_of
from genai_skopje.records.mentions import Part, ReadLimits, Reader, has_phrase, split_sentences, tokens, words_of
from genai_skopje.retrieval.guides import Guide

_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_SYMBOL_OPS = {">": "gt", "<": "lt", ">=": "ge", "<=": "le", "=": "eq", "!=": "ne", "≥": "ge", "≤": "le"}

NOTES = ("The files are exports of record tables. Every number in a fact is computed by the program over all records; "
         "\"null\" means the field has no value, which is not zero. The sentences of the documents state how the "
         "records are to be read; follow them for a part that asks for an interpretation.")


class _Recognized:
    # The facts of a part are put in the order of the words they share with the part (the family was built and
    # measured so, before the reranking became a choice of the provider).
    rerank_by_words = True

    def __init__(self, files: Files, question: Question, settings: RunSettings) -> None:
        cfg = settings.answering
        self.files, self.question, self.settings = files, question, settings
        self.notes = NOTES
        self.words = words_of(cfg.family_records_words) | {"stop": tuple(cfg.family_stop_words)}
        self.reader = Reader(files, self.words, cfg.family_records_max_categories, cfg.family_records_prefix_links,
                             cfg.family_records_rule_words, cfg.family_records_rule_operators,
                             cfg.family_records_rule_negations,
                             limits=ReadLimits(cfg.family_records_min_value_chars, cfg.family_records_min_code_chars,
                                               cfg.family_records_min_stem_chars,
                                               cfg.family_records_prefix_window_chars),
                             number_links=cfg.family_records_number_links)
        self.measure_words = words_of(cfg.family_records_measure_words)
        self.yes_no_words = frozenset(word.lower() for word in cfg.family_records_yes_no_words)
        self.compare_symbols = tuple(cfg.family_records_compare_symbols)
        self.most = cfg.family_kinds_per_part + cfg.family_sure_extra
        self.parts: dict[str, Part] = {}
        whole = question.question
        texts = split_parts(whole, cfg.family_parts_max, cfg.family_abbreviations) or [whole]
        earlier: list = []
        prev, prev_fields = "", []
        for text in texts:
            part = self._part(text, earlier, prev, prev_fields)
            earlier = [*earlier, *part.conds]
            prev, prev_fields = text, [*prev_fields, *(item for item in part.fields if item not in prev_fields)]
            self.parts[text] = part
        self.facts_of = Facts(files, self.reader, list(self.parts.values()), decimals=cfg.family_records_decimals,
                              list_values=cfg.family_records_list_values,
                              doc_sentences=cfg.family_records_doc_sentences,
                              limits=FactLimits(
                                  long_text=cfg.family_records_long_text_chars,
                                  fact_value=cfg.family_records_fact_value_chars,
                                  top_fields=cfg.family_records_top_fields,
                                  band_fields=cfg.family_records_band_fields,
                                  rule_followup=cfg.family_records_rule_followup_fields,
                                  evidence_refs=cfg.family_records_evidence_refs,
                                  date_sample=cfg.family_records_date_sample_records,
                                  meta_depth=cfg.family_records_meta_depth,
                                  list_fields=cfg.family_records_docs_list_fields,
                                  anchor_weights=weights_of(cfg.family_records_docs_anchor_weights)))

    def _part(self, text: str, earlier: Sequence, prev: str = "", prev_fields: Sequence = ()) -> Part:
        reader, whole = self.reader, self.question.question
        tables = reader.tables_in(text) or reader.tables_in(whole) or [table.name for table in self.files.tables]
        refers = has_phrase(text, self.words.get("refer", ()))
        rule = reader.rule_in(text)
        if rule is None and (refers or has_phrase(text, self.words.get("top", ()))):
            rule = reader.rule_in(whole)
        conds = reader.values_in(text, tables, skip=[rule.name] if rule is not None else [])
        part = Part(text, tables=tables, fields=reader.fields_in(text, tables), conds=conds,
                    carried=[cond for cond in earlier if refers and cond not in conds], rule=rule, prev=prev,
                    prev_fields=list(prev_fields))
        part.kinds = decide_kinds(part, reader, self.words, self.most)
        return part

    def asked_measures(self, text: str) -> set[str]:
        """The measures a part asks, read from its sentences that are not yes/no sentences (those ask an
        interpretation); a comparison or an extreme is read from every sentence, whatever its form."""
        every = split_sentences(text)
        sentences = [item for item in every if (tokens(item) or [""])[0].lower() not in self.yes_no_words]
        found = {measure for measure, entries in self.measure_words.items()
                 if any(has_phrase(item, entries) for item in sentences)}
        part = self.parts[text]
        for item in every:
            found |= self._shapes(item, part, joint=item in sentences)
        return found

    def _shapes(self, sentence: str, part: Part, joint: bool = True) -> set[str]:
        """The shapes no kind computes in one sentence: a compare symbol and a number after a numeric field with no
        condition of that operator and value (compare_value), an extreme word followed within three tokens by a numeric
        field (extreme), and a missing word with two fields of one table (joint_missing)."""
        profiles = self.reader.profiles
        numeric = [item for name in part.tables for item in profiles[name].table.fields if profiles[name].numeric(item)]
        found: set[str] = set()
        symbols = "|".join(re.escape(item) for item in sorted(self.compare_symbols, key=len, reverse=True))
        top = "|".join(re.escape(item) for item in self.words.get("top", ()))
        for item in dict.fromkeys(numeric):
            name = re.escape(item)
            for match in re.finditer(rf"\b{name}\s*({symbols})\s*({_NUMBER})", sentence, re.IGNORECASE) if symbols else ():
                op, number = _SYMBOL_OPS.get(match.group(1), ""), float(match.group(2))
                held = any(cond.field == item and cond.op == op and any(
                    isinstance(value, (int, float)) and float(value) == number for value in cond.values)
                    for cond in [*part.conds, *part.carried])
                if not held:
                    found.add("compare_value")
            if top and re.search(rf"\b(?:{top})\b(?:\W+\w+){{0,3}}?\W+{name}\b", sentence, re.IGNORECASE):
                found.add("extreme")
        by_table = Counter(name for name, _ in dict.fromkeys(part.fields))
        if joint and asks_missing(sentence, self.words) and any(count >= 2 for count in by_table.values()):
            found.add("joint_missing")
        return found

    def part(self, text: str) -> Part:
        if text not in self.parts:
            self.parts[text] = self._part(text, [])
        return self.parts[text]

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        return list(self.part(part).kinds)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        found = self.part(part)
        if kind not in found.kinds:
            return []
        return self.facts_of.of(kind, found)[:limit]

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        found: list[Fact] = []
        for text, part in self.parts.items():
            for kind in part.kinds:
                found.extend(item for item in self.facts_for(kind, text, ask, self.settings.answering.family_part_facts)
                             if item not in found)
        return found

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self.files.by_id.get(ref.file)
        if source is None or not ref.field:
            return None
        try:
            return source, format_locator(parse_locator(ref.field))
        except (LocatorError, ValueError):
            return None


def _uncovered_part(recognized: _Recognized, accept_guide_parts: bool) -> int | None:
    """The index of the first part with no fact of a sure kind, None when every part is covered. A part is covered by
    a fact of a computed kind (any kind but docs); with accept_guide_parts, a part with only docs facts is covered too,
    when another part is covered by a computed kind (a question is never taken on docs facts alone). Every measure a
    part asks (a mean, a share, a range, zero, a remainder) must also be computed by one of its facts."""
    computed, guide = [], []
    for text, part in recognized.parts.items():
        done = {measure for kind in part.kinds if kind != "docs" for measure in recognized.facts_of.measures(kind, part)}
        asked = recognized.asked_measures(text)
        has_fact = any(recognized.facts_of.of(kind, part) for kind in part.kinds if kind != "docs")
        computed.append(has_fact and asked <= done)
        guide.append(not has_fact and not asked and bool(recognized.facts_of.of("docs", part)))
    for index, covered in enumerate(computed):
        if not covered and not (accept_guide_parts and guide[index] and any(computed)):
            return index
    return None


class RecordsProvider:
    name = "records"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_records

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized:
        cfg = settings.answering
        files = load_files(question, sources, data_dir, max_bytes=cfg.family_records_max_bytes,
                           doc_max_chars=cfg.family_records_doc_max_chars,
                           hash_block_bytes=settings.readers.hash_block_bytes, cache_dir=cache_dir,
                           flat_check_records=cfg.family_records_flat_check_records)
        recognized = _Recognized(files, question, settings)
        uncovered = _uncovered_part(recognized, cfg.family_records_accept_guide_parts)
        if uncovered is not None:
            raise NotRecognized(f"records_part_{uncovered + 1}_has_no_fact_of_a_sure_kind")
        return recognized
