"""The period-series family (line K12, 1.12.2026): the provider of the generic fact sheet for spreadsheets of period
labels against numeric columns, with a data dictionary or a catalogue record. It recognises the files, finds what the
question mentions (periods, columns, thresholds), computes the facts in the program and says where each comes from (a
row or a cell of a workbook, a page of the dictionary, a field of the catalogue record, a line of the guide).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Cell, Line, LocatorError, Page, Pointer, SheetRow, format_locator
from genai_skopje.retrieval.guides import Guide
from genai_skopje.series.load import Loaded, guide_texts, has_series, load
from genai_skopje.series.menu import KINDS, facts_of_kind, sure_kinds_of

NOT_SERIES = "not_series"
SHEET_FACTS = 24
# What the facts of this family mean; given to the model with the facts.
NOTES = ("The files are spreadsheets of values by period, with a data dictionary and a catalogue record. A percent "
         "column is stored as a fraction and the facts show it as a percent. A blank cell holds no value, which is "
         "not zero. Derived figures are rounded to two decimals from the stored values; counts are exact.")


class _Recognized:
    def __init__(self, loaded: Loaded, question: Question, guides: Sequence[Guide],
                 guide_sources: Mapping[str, Source]) -> None:
        self.loaded, self.question, self.guides = loaded, question, tuple(guides)
        self._sources = dict(guide_sources)
        self.notes = NOTES
        self.texts = guide_texts(self.guides)
        self._guide_sources = {guide.source_id: guide for guide in self.guides}

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        return sure_kinds_of(self.loaded, self.question.question, part)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        return facts_of_kind(self.loaded, self.guides, self.texts, self.question.question, kind, part, limit)

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        text = self.question.question
        kinds = self.sure_kinds(text) or ["values", "doc"]
        found: list[Fact] = []
        for kind in kinds:
            found.extend(f for f in self.facts_for(kind, text, ask, SHEET_FACTS) if f not in found)
        return found[:SHEET_FACTS]

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self.loaded.sources.get(ref.file) or self._sources.get(ref.file)
        if source is None:
            return None
        try:
            place = self._place(ref)
            return None if place is None else (source, format_locator(place))
        except LocatorError:
            return None

    def _place(self, ref: RowRef):
        loaded = self.loaded
        table = next((item for item in loaded.tables if item.key == ref.file), None)
        if table is not None:
            if ref.row is None:
                return SheetRow(table.sheet, 1)
            return Cell(table.sheet, f"{ref.field}{ref.row}") if ref.field else SheetRow(table.sheet, ref.row)
        if ref.file in loaded.dictionary_sources:
            return Page(ref.row or 1)
        if loaded.catalogue is not None and ref.file == loaded.catalogue.key:
            return Pointer(self._tokens(ref.field))
        guide = self._guide_sources.get(ref.file)
        if guide is not None:
            chunks = [chunk for chunk in guide.chunks if chunk.piece.text.strip()]
            index = (ref.row or 1) - 1
            if 0 <= index < len(chunks):
                return chunks[index].piece.locator
            return Line(1)
        return None

    def _tokens(self, field: str) -> tuple[str, ...]:
        """The JSON Pointer tokens of a field of the catalogue record, under "result" when the record has it."""
        tokens = tuple(item for item in field.replace(".", "/").split("/") if item)
        document = self.loaded.catalogue_document
        if isinstance(document, dict) and isinstance(document.get("result"), dict):
            tokens = ("result", *tokens)
        return tokens


class SeriesProvider:
    name = "series"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_series

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        skip = {guide.source_id for guide in guides}
        own = {key: sources[key] for key in question.source_ids if key in sources and key not in skip}
        loaded = load(own, data_dir, settings.readers, cache_dir)
        if not any(has_series(table) for table in loaded.tables) or not (loaded.catalogue or loaded.entries):
            raise NotRecognized(NOT_SERIES)
        return _Recognized(loaded, question, guides, {guide.source_id: sources[guide.source_id] for guide in guides
                                                      if guide.source_id in sources})
