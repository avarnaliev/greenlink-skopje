"""The GTFS family (30.11.2026, experiment): the provider of the generic fact sheet (families/). It recognises the feed
of the question, reads what the question mentions, asks the optional call for what the program cannot read, computes the
facts, and says where each comes from (a row of a file of the feed, as the locator of its source or zip member)."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.answering.loop import question_text
from genai_skopje.answering.question_values import question_dates
from genai_skopje.dataset import Question, Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.entities import Picked, extract_mentions, has_entities, merge_picked, with_models
from genai_skopje.gtfs.facts import Fact, Mentions, RowRef
from genai_skopje.gtfs.menu import KINDS, facts_of_kind, sure_kinds_of
from genai_skopje.gtfs.gather import gather_facts
from genai_skopje.gtfs.load import AMBIGUOUS_FEED, FeedError, LoadedFeed, add_stop_times, find_feed
from genai_skopje.gtfs.multifeed import recognize_multi_feed
from genai_skopje.gtfs.reference import not_of_the_feed
from genai_skopje.gtfs.pick import guide_text, pick, wants
from genai_skopje.gtfs.stream import stop_time_filter
from genai_skopje.gtfs.yearless import yearless_dates
from genai_skopje.locators import Header, LocatorError, Member, Row, format_locator
from genai_skopje.retrieval.guides import Guide

NO_ENTITIES = "no_entities"
# What the facts of this family mean, by the GTFS reference; given to the model with the facts.
NOTES = ("The files are a GTFS feed. A time past 24:00:00 is a time on the day after the service day, not an error. "
         "An empty field is not zero. Coded values are explained in the note of their fact.")


class _Recognized:
    rerank_by_words = True

    def __init__(self, loaded: LoadedFeed, found: Mentions, question: Question, guides: Sequence[Guide],
                 settings: RunSettings) -> None:
        self.loaded, self.found, self.question, self.guides, self.settings = loaded, found, question, guides, settings
        self.notes = NOTES
        self._picked: dict[str, Picked] = {}

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        cfg = self.settings.answering
        text = f"{self.question.question}\n{self.question.context}"
        wanted = wants(self.loaded.feed, self.found, text, cfg)
        found = self.found
        if cfg.gtfs_pick and wanted.any():
            picked = pick(ask, question_text(self.question), guide_text(self.guides, cfg.family_guide_max_chars),
                          self.loaded.feed, wanted, cfg.gtfs_pick_max_tokens)
            found = merge_picked(found, picked)
        return gather_facts(self.loaded.feed, found, cfg, text)

    def kinds(self) -> Sequence[Kind]:
        """The menu of skeleton v2: the kinds of facts the model may choose for a part of the question."""
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        """Kinds the program is sure a part needs from the entities it names, best first; [] when not sure."""
        return sure_kinds_of(self.loaded.feed, self.found, self.settings.answering, part, self._earlier(part))

    def _earlier(self, part: str) -> tuple[str, ...]:
        """The parts of the question before `part`, the nearest first; () when `part` is not one of its parts."""
        cfg = self.settings.answering
        parts = split_parts(self.question.question, cfg.family_parts_max, cfg.family_abbreviations)
        return tuple(reversed(parts[:parts.index(part)])) if part in parts else ()

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """At most `limit` facts of `kind` about the entities of the question that bear on `part`, most important
        first, each with its sentence; [] for an unknown kind."""
        return facts_of_kind(self.loaded.feed, self.found, self.settings.answering, kind, part, limit,
                             lambda own: self._pick_for(part, own, ask), self._earlier(part))

    def _pick_for(self, part: str, own: Mentions, ask: FamilyAsk) -> Picked:
        """The optional call for one part, once per part: only for what its words say is there and the program did
        not read itself."""
        cfg = self.settings.answering
        if part in self._picked:
            return self._picked[part]
        mentioned = replace(self.found, dates=own.dates, buffer_s=own.buffer_s, depart_at=own.depart_at)
        wanted = wants(self.loaded.feed, mentioned, part, cfg)
        picked = (pick(ask, part, guide_text(self.guides, cfg.family_guide_max_chars), self.loaded.feed, wanted,
                       cfg.gtfs_pick_max_tokens) if cfg.gtfs_pick and wanted.any() else Picked())
        self._picked[part] = picked
        return picked

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        entry = self.loaded.files.get(ref.file)
        if entry is None:
            return None
        source, member = entry
        inner = Header() if ref.row is None else Row(ref.row)
        try:
            return source, format_locator(Member(member, inner) if member else inner)
        except LocatorError:
            return None


class GtfsProvider:
    name = "gtfs"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_gtfs

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        cfg = settings.answering
        dates = sorted(set(question_dates(question.question, question.context))
                       | set(yearless_dates(question.question, question.context, None, cfg.gtfs_max_entities)))
        try:
            loaded = find_feed(question, sources, data_dir, settings.readers, settings.retrieval, dates,
                               max_file_bytes=cfg.gtfs_max_file_bytes, max_rows=cfg.gtfs_max_rows,
                               cache_dir=cache_dir, skip_ids=frozenset(guide.source_id for guide in guides), mention_cfg=cfg)
        except FeedError as error:
            if error.code == AMBIGUOUS_FEED and cfg.family_gtfs and cfg.family_gtfs_multifeed:
                return recognize_multi_feed(question, sources, data_dir, guides, settings, cache_dir)
            raise NotRecognized(error.code) from error
        found = extract_mentions(loaded.feed, question.question, question.context, cfg)
        if guides:  # the models of the guides join those of the Context (the program reads them; no model is called)
            found = with_models(found, f"{question.context}\n{guide_text(guides, cfg.family_guide_max_chars)}", cfg)
        if (code := not_of_the_feed(question, sources, loaded, found, guides, cfg, settings.retrieval)) is not None:
            raise NotRecognized(code)
        text = f"{question.question}\n{question.context}"
        # Phase two: of the big stop_times only the rows the mentions need.
        flt = stop_time_filter(loaded.feed, found, cfg.gtfs_fact_limit, cfg.gtfs_max_stop_time_rows)
        try:
            loaded = add_stop_times(loaded, flt, data_dir, settings.readers, max_file_bytes=cfg.gtfs_max_file_bytes,
                                    cache_dir=cache_dir)
        except FeedError as error:
            raise NotRecognized(error.code) from error
        return _Recognized(loaded, found, question, guides, settings)
