"""The GeoJSON-catalogue family (line K03, experiment): the provider of the generic fact sheet (families/). It recognises a
question whose sources hold GeoJSON FeatureCollections with a point register and a CKAN catalogue record, reads what the
question mentions, computes facts in the program (counts, shares, distances, areas, comparisons of keys) and says where
each comes from."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.geocat.entities import World
from genai_skopje.geocat.load import Found, find_sources
from genai_skopje.geocat.menu import KINDS, facts_of_kind, sure_kinds_of
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Feature, Line, LocatorError, Pointer, format_locator
from genai_skopje.retrieval.guides import Guide

NOT_GEOCAT = "not_geocat"
DAMAGED_SOURCE = "damaged_source"
NO_ENTITIES = "no_entities"
MIN_POINTS = 20
WHOLE_FACTS = 3
NOTES = "Each count is a count of records of the named file."


def _is_geocat(found: Found) -> bool:
    """The structure of the family: a GeoJSON point collection with an id field and a year column, and a catalogue
    record (a CKAN-style package record); a reading guide is optional."""
    return bool(found.catalogues) and any(
        c.geom_kind == "point" and c.n >= MIN_POINTS and c.id_field is not None and bool(c.year_columns())
        for c in found.collections)


class _Recognized:
    def __init__(self, world: World, question: Question) -> None:
        self.world, self.question, self.notes = world, question, NOTES

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        return sure_kinds_of(self.world, part, self.question.question)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        return facts_of_kind(self.world, self.question.question, kind, part, limit)

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        text = self.question.question
        kinds = self.sure_kinds(text) or [kind.id for kind in KINDS[:-2]]
        found: list[Fact] = []
        for kind in kinds:
            found += facts_of_kind(self.world, text, kind, text, WHOLE_FACTS)
        return found

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self.world.files.get(ref.file)
        if source is None:
            return None
        kind = self.world.kind_of(ref.file)
        if kind == "guide":
            locator = Line(ref.row) if ref.row is not None else None
        elif kind == "catalogue" or kind == "hits":
            tokens = tuple(t.replace("~1", "/").replace("~0", "~") for t in ref.field.strip("/").split("/") if t) \
                if ref.field.startswith("/") else ()
            locator = Pointer(tokens)
        else:
            locator = Feature(ref.row if ref.row is not None else 1)
        if locator is None:
            return None
        try:
            return source, format_locator(locator)
        except LocatorError:
            return None


class GeocatProvider:
    name = "geocat"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_geocat

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        try:
            found = find_sources(question, sources, data_dir, guides, settings.readers, settings.retrieval, cache_dir)
            if found.damaged_geojson:
                raise NotRecognized(DAMAGED_SOURCE)
            if not _is_geocat(found):
                raise NotRecognized(NOT_GEOCAT)
            world = World(found, question.question, question.context)
            if not world.extract(question.question).named():
                raise NotRecognized(NO_ENTITIES)
        except (ValueError, RecursionError, ArithmeticError) as exc:
            raise NotRecognized(DAMAGED_SOURCE) from exc
        return _Recognized(world, question)
