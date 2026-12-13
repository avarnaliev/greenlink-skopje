"""The `classgrid` family provider: classified land-cover rasters with vector boundaries and companion docs.

Recognizes questions whose own sources contain single-band integer classified GeoTIFF rasters with a verified CRS and
class legend, plus optional polygon GeoJSON boundaries and metadata/documentation files. Never reads outside
`question.source_ids`, never calls a generative model (`ask` is unused), and accepts a question only when every part
produces at least one computed fact from a sure kind.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.classgrid.entities import ParsedMentions, extract_mentions
from genai_skopje.classgrid.facts import REF_FEATURE, REF_LINE, REF_PTR, REF_RASTER
from genai_skopje.classgrid.kinds import FUNCTIONS, KINDS, sure_kinds
from genai_skopje.classgrid.load import ClassGridDataset, ClassGridError, load_dataset
from genai_skopje.dataset import Question, Source
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Feature, Line, LocatorError, Pointer, TableRow, format_locator
from genai_skopje.readers import ReadError
from genai_skopje.retrieval.guides import Guide

NOTES = (
    "The facts were computed by the program from the supplied classified rasters, vector boundaries, and companion "
    "documents. Pixel selection inside a vector boundary uses pixel centres strictly inside the polygon "
    "(all_touched=False) and excludes nodata; the area method and rounding are stated in each fact. Copy every "
    "number, class name, tile ID, and date exactly as written in the facts without recalculating."
)


class _Recognized:
    rerank_by_words: bool = False

    def __init__(self, dataset: ClassGridDataset, question: Question, settings: RunSettings,
                 parts: Sequence[str], part_mentions: Mapping[str, ParsedMentions],
                 part_kinds: Mapping[str, list[str]]) -> None:
        self.dataset = dataset
        self.question = question
        self.settings = settings
        self.notes = NOTES
        self._parts = tuple(parts)
        self._mentions = dict(part_mentions)
        self._kinds = dict(part_kinds)

    def _mentions_for(self, part: str) -> ParsedMentions:
        cached = self._mentions.get(part)
        if cached is not None:
            return cached
        parsed = extract_mentions(self.dataset, part, self.question.question, self.question.context,
                                  self.settings.answering)
        self._mentions[part] = parsed
        return parsed

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        cached = self._kinds.get(part)
        if cached is not None:
            return list(cached)
        found = sure_kinds(self.dataset, self._mentions_for(part), part, self.settings.answering)
        self._kinds[part] = found
        return list(found)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        fn = FUNCTIONS.get(kind)
        if fn is None:
            return []
        keep = self.settings.answering.family_refs_per_fact
        try:
            items = fn(self.dataset, self._mentions_for(part), part, self.settings.answering, limit)
        except (ValueError, ArithmeticError, RecursionError, MemoryError, ReadError, OSError):
            return []
        return [replace(item, refs=tuple(item.refs)[:keep]) for item in items[:limit]]

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        cfg = self.settings.answering
        text = self.question.question
        ks = self.sure_kinds(text)
        return part_facts(self, text, ks, ask, cfg)

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self.dataset.sources.get(ref.file)
        if source is None:
            return None
        try:
            if ref.field == REF_RASTER:
                return source, format_locator(TableRow("raster_info", ref.row or 1))
            if ref.field == REF_FEATURE and ref.row is not None and ref.row >= 1:
                return source, format_locator(Feature(ref.row))
            if ref.field == REF_LINE and ref.row is not None and ref.row >= 1:
                return source, format_locator(Line(ref.row))
            if ref.field.startswith(REF_PTR):
                key = ref.field[len(REF_PTR):]
                tokens = (key,) if key else ()
                return source, format_locator(Pointer(tokens))
            return source, format_locator(Pointer(()))
        except LocatorError:
            return None


class ClassGridProvider:
    name = "classgrid"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_classgrid

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        try:
            dataset = load_dataset(question, sources, data_dir, settings)
            ans = settings.answering
            parts = split_parts(question.question, ans.family_parts_max, ans.family_abbreviations)
            if not parts:
                raise NotRecognized("no_parts")
            part_mentions: dict[str, ParsedMentions] = {}
            part_kinds: dict[str, list[str]] = {}
            for pt in parts:
                m = extract_mentions(dataset, pt, question.question, question.context, ans)
                ks = sure_kinds(dataset, m, pt, ans)
                if not ks:
                    raise NotRecognized("no_sure_kind")
                # Verify that the primary kind actually produces a computed fact for this part (Rule 3).
                primary_fn = FUNCTIONS.get(ks[0])
                if primary_fn is None or not primary_fn(dataset, m, pt, ans, 1):
                    raise NotRecognized("no_part_fact")
                part_mentions[pt] = m
                part_kinds[pt] = ks
            return _Recognized(dataset, question, settings, parts, part_mentions, part_kinds)
        except NotRecognized:
            raise
        except ClassGridError as err:
            raise NotRecognized(err.code) from err
        except (ValueError, ArithmeticError, RecursionError, MemoryError, ReadError, OSError) as err:
            raise NotRecognized("unreadable_input") from err
