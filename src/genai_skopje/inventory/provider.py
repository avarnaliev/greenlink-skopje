"""The inventory family (K19, 1.12.2026, experiment): a question whose sources hold one big JSON file of flat records
(a datastore-style export), maybe its catalogue metadata and text documents with analysis conventions. It recognises
the files of the question, reads what the question names of the records, computes the facts and says where each is."""

from collections.abc import Mapping, Sequence
from pathlib import Path, PurePath

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.inventory import docs, facts
from genai_skopje.inventory.entities import Entities, code_fields, has_word, long_coordinate_words, names_something, part_entities, read_entities
from genai_skopje.inventory.facts import numeric_fields
from genai_skopje.inventory.menu import KINDS, _yes_no, sure_kinds_of
from genai_skopje.inventory.schema import TEXT, Inventory, build_inventory, read_records
from genai_skopje.locators import Key, Line, LocatorError, Pointer, format_locator
from genai_skopje.retrieval.guides import Guide

NO_RECORDS = "no_records"
NO_ENTITIES = "no_entities"
SEVERAL = "several_record_files"
COMPUTED_KINDS = frozenset({"stats", "records", "counts", "blank", "codes"})
_SPATIAL_WORDS = ("map", "spatial")
_DISTINCT_WORDS = ("distinct", "unique", "duplicate", "duplicated", "repeated", "deduplication", "deduplicate")
_NORM_WORDS = ("normalisation", "normalization", "normalise", "normalize", "normalised", "normalized")
_PREFIX_WORDS = ("starts", "starting", "begins", "beginning")
_TOP_WORDS = ("most", "largest", "highest", "top", "maximum")


class _Recognized:
    def __init__(self, inventory: Inventory, data: Source, meta: tuple[Source, dict] | None,
                 documents: Sequence[docs.Doc], question: Question, settings: RunSettings) -> None:
        self.inventory, self.data, self.meta, self.docs = inventory, data, meta, documents
        self.question, self.settings = question, settings
        self.notes = settings.answering.inventory_notes
        self.whole = f"{question.question}\n{question.context}"
        self._whole = read_entities(inventory, self.whole, settings.answering)

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def _entities(self, part: str) -> Entities:
        return part_entities(self.inventory, part, self._whole, self.settings.answering)

    def sure_kinds(self, part: str) -> list[str]:
        return sure_kinds_of(self.inventory, self._entities(part), self._whole, part, self.settings.answering)

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        """The one-sheet path: the sure kinds of the whole question, the first facts of each by turns."""
        kinds = self.sure_kinds(self.question.question) or ["dataset", "rules"]
        turns = self.settings.answering.inventory_sheet_turns
        found = [self.facts_for(kind, self.question.question, ask, turns) for kind in kinds]
        merged = [item[turn] for turn in range(turns) for item in found if turn < len(item)]
        return merged[:self.settings.answering.family_part_facts]

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        cfg = self.settings.answering
        inventory, ents = self.inventory, self._entities(part)
        if kind == "stats":
            return facts.stats_facts(inventory, ents, limit, part, cfg)
        if kind == "records":
            return facts.records_facts(inventory, ents, part, cfg, limit)
        if kind == "blank":
            return facts.blank_facts(inventory, ents, limit, part)
        if kind == "counts":
            return facts.counts_facts(inventory, ents, part, cfg, limit)
        if kind == "codes":
            return facts.codes_facts(inventory, ents, self._whole, docs.code_lists(
                self.docs, inventory, code_fields(inventory, ents)), limit)
        if kind == "dataset":
            columns = facts.fields_facts(inventory, cfg, limit, part)
            about = docs.about_facts(self.meta[1], len(inventory.records), cfg, limit) if self.meta else []
            geometry = has_word(part, (*long_coordinate_words(cfg), *_SPATIAL_WORDS))
            return (columns + about if geometry else about + columns)[:limit]
        if kind == "rules":
            return docs.rules_facts(self.docs, inventory, ents, part, cfg, limit)
        return []

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self._source(ref.file)
        if source is None:
            return None
        if ref.file.startswith(docs.DOC_PREFIX) or ref.file == "code_list":
            return self._format(source, Line(ref.row)) if ref.row else None
        if ref.file == docs.META:
            return self._format(source, Pointer(tuple(ref.field.split("/")))) if ref.field else None
        if ref.file == facts.AGGREGATE:
            inside = 1 <= ref.row <= len(self.inventory.records) and self.inventory.info(ref.field) is not None
            return self._format(source, Pointer((str(ref.row - 1), ref.field))) if inside else None
        if ref.file == facts.KEYED:
            column, _, value = ref.field.partition(facts.SEP)
            return self._format(source, Key(column, value))
        if ref.row is not None:
            row = self.inventory.records[ref.row - 1] if 1 <= ref.row <= len(self.inventory.records) else None
            if row is None:
                return None
            keys = self.inventory.keys()
            for name in ([ref.field] if ref.field in keys else []) + keys:
                found = self._format(source, Key(name, str(row[name])))
                if found:
                    return found
            return None
        return self._format(source, Pointer())

    def _source(self, tag: str) -> Source | None:
        if tag in (facts.DATA, facts.AGGREGATE, facts.KEYED):
            return self.data
        if tag == docs.META:
            return self.meta[0] if self.meta else None
        wanted = tag[len(docs.DOC_PREFIX):] if tag.startswith(docs.DOC_PREFIX) else None
        return next((doc.source for doc in self.docs if doc.source.source_id == wanted), None)

    @staticmethod
    def _format(source: Source, locator: object) -> tuple[Source, str] | None:
        try:
            return source, format_locator(locator)
        except LocatorError:
            return None


def _uncomputed_request(inventory: Inventory, ents: Entities, sure: Sequence[str], part: str) -> bool:
    """True when the part asks for a quantity that no kind of this provider computes: distinct/duplicate counts on
    non-code fields, case/space normalisation, prefix matching, or the most-frequent category of a text column."""
    if has_word(part, _DISTINCT_WORDS) and "codes" not in sure:
        return True
    if has_word(part, _NORM_WORDS) or has_word(part, _PREFIX_WORDS):
        return True
    if has_word(part, _TOP_WORDS) and not numeric_fields(inventory, ents) and "records" not in sure:
        return True
    return False


def _uncovered_part(recognized: _Recognized) -> int | None:
    """The 0-based index of the first part not covered by a fact that computes its requested quantity, or None when
    every part is covered. A part with only guide/dataset facts is covered only when it asks no uncomputed quantity,
    names no uncovered text column of its own, and another part of the same question has a computed fact."""
    cfg = recognized.settings.answering
    whole = recognized.question.question
    parts = split_parts(whole, cfg.family_parts_max, cfg.family_abbreviations) or [whole]
    computed: list[bool] = []
    guide: list[bool] = []
    for text in parts:
        sure = recognized.sure_kinds(text)
        ents = recognized._entities(text)
        uncomputed = _uncomputed_request(recognized.inventory, ents, sure, text)
        has_fact = any(recognized.facts_for(kind, text, None, 1) for kind in sure if kind in COMPUTED_KINDS)
        computed.append(has_fact and not uncomputed)
        uncovered_text = any(recognized.inventory.role(name) == TEXT for name in ents.own_fields)
        asks_number = has_word(text, (*cfg.inventory_count_words, *cfg.inventory_mean_words, "range"))
        has_guide = any(recognized.facts_for(kind, text, None, 1) for kind in sure if kind in ("rules", "dataset"))
        guide.append(not has_fact and not uncomputed and not uncovered_text and _yes_no(text, cfg)
                     and not asks_number and has_guide)
    for index, covered in enumerate(computed):
        if not covered and not (guide[index] and any(computed)):
            return index
    return None


class InventoryProvider:
    name = "inventory"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_inventory

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        cfg = settings.answering
        # `sources` is the whole manifest: only the sources of the question count.
        own = [sources[source_id] for source_id in dict.fromkeys(question.source_ids) if source_id in sources]
        data: tuple[Source, list[dict]] | None = None
        meta: tuple[Source, dict] | None = None
        documents: list[docs.Doc] = []
        for source in own:
            suffix = PurePath(source.original_file or source.file).suffix.lower()
            if suffix == ".json" and source.bytes <= cfg.inventory_max_bytes:
                path = data_dir / source.file
                records = read_records(path, cfg.inventory_max_bytes, cfg.inventory_min_records)
                if records is not None and data is not None:
                    raise NotRecognized(SEVERAL)
                if records is not None:
                    data = (source, records)
                elif meta is None and (found := docs.read_metadata(path, cfg.inventory_max_bytes)) is not None:
                    meta = (source, found)
            elif document := docs.read_doc(source, data_dir, cfg.inventory_max_bytes):
                documents.append(document)
        if data is None:
            raise NotRecognized(NO_RECORDS)
        inventory = build_inventory(data[1], cfg.inventory_code_max_values, cfg.inventory_key_words,
                                    cfg.inventory_blank_strip_chars)
        if not names_something(inventory, f"{question.question}\n{question.context}"):
            raise NotRecognized(NO_ENTITIES)
        recognized = _Recognized(inventory, data[0], meta, documents, question, settings)
        uncovered = _uncovered_part(recognized)
        if uncovered is not None:
            raise NotRecognized(f"inventory_part_{uncovered + 1}_has_no_fact_of_a_sure_kind")
        return recognized
