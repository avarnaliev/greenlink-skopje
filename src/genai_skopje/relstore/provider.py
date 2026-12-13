"""The relstore family provider: relational property-graph SQLite stores with companion guides/projection notes.

Discovers schema at runtime, enforces read-only access and strict query timeouts, accepts a question ONLY when
every part has a sure operation kind that computes at least one verified fact, and resolves evidence locators to
real database rows (`table.key=value`).
"""

import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Key, LocatorError, TableHeader, format_locator
from genai_skopje.relstore.catalog import LoadedStore, load_store
from genai_skopje.relstore.db import QueryTimeoutError, StoreError
from genai_skopje.relstore.entities import Mentions, WordBank, extract_mentions, parse_word_bank
from genai_skopje.relstore.kinds import KINDS, facts_for_kind, sure_kinds
from genai_skopje.retrieval.guides import Guide

NOTES = (
    "The facts were computed directly from a read-only relational SQLite database and its companion notes. "
    "Copy every number, identifier, date, and unit exactly as stated in the facts; missing values were excluded "
    "from averages rather than treated as zero."
)


class _Recognized:
    rerank_by_words = False

    def __init__(
        self,
        store: LoadedStore,
        question: Question,
        mentions: Mentions,
        bank: WordBank,
        settings: RunSettings,
        part_kinds: Mapping[str, tuple[str, ...]],
        part_facts_cache: Mapping[tuple[str, str], tuple[Fact, ...]],
    ) -> None:
        self.store = store
        self.question = question
        self.mentions = mentions
        self.bank = bank
        self.settings = settings
        self.notes = NOTES
        self._part_kinds = dict(part_kinds)
        self._part_facts = dict(part_facts_cache)

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        cached = self._part_kinds.get(part)
        if cached is not None:
            return list(cached)
        return sure_kinds(part, self.question.question, self.store, self.mentions, self.bank)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        key = (kind, part)
        if key in self._part_facts:
            return list(self._part_facts[key])[:limit]
        cfg = self.settings.answering
        keep = cfg.family_refs_per_fact
        try:
            raw = facts_for_kind(
                kind, part, self.store, self.mentions, self.bank, limit, cfg.relstore_default_decimals
            )
        except (StoreError, QueryTimeoutError, sqlite3.Error, ValueError, RecursionError, OSError, KeyError, TypeError):
            return []
        out = [replace(f, refs=tuple(f.refs)[:keep]) for f in raw]
        self._part_facts[key] = tuple(out)
        return out[:limit]

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        cfg = self.settings.answering
        parts = split_parts(self.question.question, cfg.family_parts_max, cfg.family_abbreviations)
        out: list[Fact] = []
        seen: set[str] = set()
        for part in parts:
            for kind in self.sure_kinds(part):
                for fact in self.facts_for(kind, part, ask, cfg.family_part_facts):
                    if fact.sentence not in seen:
                        seen.add(fact.sentence)
                        out.append(fact)
        return out

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        if ref.file != self.store.db_source.source_id:
            return None
        try:
            if ref.field and "=" in ref.field:
                field_name, value = ref.field.split("=", 1)
                return self.store.db_source, format_locator(Key(field_name, value))
            if ref.field:
                return self.store.db_source, format_locator(TableHeader(ref.field))
            return None
        except LocatorError:
            return None


class RelstoreProvider:
    name = "relstore"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_relstore

    def recognize(
        self,
        question: Question,
        sources: Mapping[str, Source],
        data_dir: Path,
        guides: Sequence[Guide],
        settings: RunSettings,
        cache_dir: Path | None = None,
    ) -> _Recognized | None:
        cfg = settings.answering
        # Fast pre-filter before touching disk: require at least one .sqlite/.sqlite3/.db source and no .gpkg
        has_db = False
        for sid in question.source_ids:
            src = sources.get(sid)
            if src is None:
                raise NotRecognized("missing_source")
            sfx = Path(src.file).suffix.lower()
            if sfx == ".gpkg":
                raise NotRecognized("geopackage")
            if sfx in (".sqlite", ".sqlite3", ".db"):
                has_db = True
        if not has_db:
            raise NotRecognized("no_sqlite_source")

        try:
            query_ms = max(1, int(round(cfg.relstore_query_timeout_seconds * 1000)))
            catalog_ms = max(query_ms, int(round(cfg.relstore_catalog_timeout_seconds * 1000)))
            store = load_store(
                question,
                sources,
                data_dir,
                cache_dir,
                max_db_bytes=cfg.relstore_max_db_bytes,
                max_rows=cfg.relstore_max_rows,
                max_doc_bytes=cfg.relstore_max_doc_bytes,
                timeout_ms=query_ms,
                catalog_timeout_ms=catalog_ms,
                max_tables=cfg.relstore_max_tables,
            )
            bank = parse_word_bank(cfg.relstore_words)
            mentions = extract_mentions(question.question, question.context, store, bank)
            parts = split_parts(question.question, cfg.family_parts_max, cfg.family_abbreviations)
            if not parts:
                raise NotRecognized("empty_question")

            part_kinds: dict[str, tuple[str, ...]] = {}
            part_facts_cache: dict[tuple[str, str], tuple[Fact, ...]] = {}
            keep = cfg.family_refs_per_fact
            for part in parts:
                sk = sure_kinds(part, question.question, store, mentions, bank)
                if not sk:
                    raise NotRecognized("unhandled_part")
                part_facts_found = False
                for kind in sk:
                    computed = facts_for_kind(
                        kind, part, store, mentions, bank, cfg.family_part_facts, cfg.relstore_default_decimals
                    )
                    if computed:
                        trimmed = tuple(replace(f, refs=tuple(f.refs)[:keep]) for f in computed)
                        part_facts_cache[(kind, part)] = trimmed
                        part_facts_found = True
                if not part_facts_found:
                    raise NotRecognized("no_facts_for_part")
                part_kinds[part] = tuple(sk)

            return _Recognized(store, question, mentions, bank, settings, part_kinds, part_facts_cache)
        except NotRecognized:
            raise
        except StoreError as exc:
            raise NotRecognized(exc.code) from exc
        except (sqlite3.Error, ValueError, RecursionError, OSError, KeyError, TypeError) as exc:
            raise NotRecognized(f"read_error:{type(exc).__name__}") from exc
