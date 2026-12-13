"""The georeg family (geographic building-register extract): the provider of the generic fact sheet (families/).
It recognises the extract among the question's sources, reads what the question and each part mention, and computes the
facts of the kinds in kinds.py. It never calls the model (`ask` is unused). Each fact says where it comes from: a
JSON Pointer into the records or details file, a feature of the GeoJSON, a line of the guide, a field of the
collection record.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.locators import Feature, Line, LocatorError, Pointer, format_locator
from genai_skopje.retrieval.guides import Guide
from genai_skopje.georeg.entities import Mentions, mentions
from genai_skopje.georeg.kinds import GUIDE_KIND, KINDS, facts_of, sure_kinds
from genai_skopje.georeg.load import COLLECTION, FEATURES, GUIDE, Extract, find_extract
from genai_skopje.georeg.render import Fact, RowRef, whole
from genai_skopje.georeg.words import words

# What the facts of this family mean; given to the model with the facts. No data values.
NOTES = ("The files are an extract of a national building register. The facts were computed by the program from the "
         "files: copy every number, id and name verbatim from a fact — keep all decimal places including trailing "
         "zeros and do not insert thousands commas — and do not compute anything yourself.")


class _Recognized:
    def __init__(self, extract: Extract, question: Question, settings: RunSettings) -> None:
        self.extract, self.settings, self.notes = extract, settings, NOTES
        self.question_text = f"{question.question}\n{question.context}"
        self.parts = split_parts(question.question, settings.answering.family_parts_max,
                                 settings.answering.family_abbreviations)
        self.q = replace(mentions(extract, self.question_text),
                         question_fields=mentions(extract, question.question).fields)
        self._parts: dict[str, Mentions] = {}

    def _part(self, text: str) -> Mentions:
        if text not in self._parts:
            self._parts[text] = mentions(self.extract, text)
        return self._parts[text]

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        """The sure kinds of a part; a part with no data kind of its own (a follow-up) takes the data kinds of the
        nearest earlier part of the question that has some. The guide kind stays last."""
        own = sure_kinds(self.extract, self.q, self._part(part), part, words())
        data = [item for item in own if item != GUIDE_KIND]
        if data or part not in self.parts:
            return own
        for earlier in reversed(self.parts[:self.parts.index(part)]):
            found = [item for item in sure_kinds(self.extract, self.q, self._part(earlier), earlier, words())
                     if item != GUIDE_KIND]
            if found:
                return [*found, *(item for item in own if item == GUIDE_KIND)]
        return own

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """The facts of a kind about a part, each with its places: a fact without any is about the records file as
        a whole; at most family_refs_per_fact places."""
        keep = self.settings.answering.family_refs_per_fact
        out = []
        for item in facts_of(kind, self.extract, self.q, self._part(part), part, words(), limit):
            refs = item.refs or whole(self.extract)
            out.append(replace(item, refs=tuple(refs)[:keep]))
        return out

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        """The one-sheet path: the facts of the kinds the program is sure of for the whole question."""
        cfg = self.settings.answering
        kinds = sure_kinds(self.extract, self.q, self.q, self.question_text, words())
        return part_facts(self, self.question_text, kinds, ask, cfg)

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        info = next((item for item in self.extract.files if item.key == ref.file), None)
        if info is None:
            return None
        if info.role == FEATURES:
            inner = Feature(ref.row) if ref.row else Pointer()
        elif info.role == GUIDE:
            inner = Line(ref.row) if ref.row else Pointer()
        elif info.role == COLLECTION:
            inner = Pointer(tuple(ref.field.split("."))) if ref.field else Pointer()
        else:
            tokens = (str(ref.row - 1),) if ref.row else ()
            inner = Pointer((*tokens, *(ref.field.split("/") if ref.field and ref.row else ())))
        try:
            return info.source, format_locator(inner)
        except LocatorError:
            return None


class GeoregProvider:
    name = "georeg"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_georeg

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        extract = find_extract(question, sources, data_dir, words().max_file_bytes,
                               frozenset(guide.source_id for guide in guides))
        if not extract.buildings:
            raise NotRecognized("no_georeg_records")
        return _Recognized(extract, question, settings)
