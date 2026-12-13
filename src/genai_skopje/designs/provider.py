"""The designs family (a variable catalogue and design tables): the provider of the generic fact sheet (families/). It
recognises the catalogue and the design table(s) among the question's sources, reads what the question and each part
mention, and computes the facts of the kinds in kinds.py. It never calls the model (`ask` is unused). Each fact says where
it comes from: a worksheet row or cell, a CSV row, a JSON Pointer of the catalogue or a line of a text document.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.designs.entities import Part, make_part, mentions
from genai_skopje.designs.kinds import GUIDE_KIND, KINDS, facts_of, sure_kinds
from genai_skopje.designs.load import CATALOGUE, CSV, GUIDE, SEP, WORKBOOK, Design, find_design, header_ref
from genai_skopje.designs.words import words
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Cell, Header, Line, LocatorError, Pointer, Row, SheetRow, format_locator
from genai_skopje.retrieval.guides import Guide

# What the facts of this family mean; given to the model with the facts. No data values.
NOTES = ("The files are a table of settings of an experiment (a design) with a catalogue of its variables, given as a "
         "workbook and as a delimited text file, and notes. The facts were computed by the program from the files: copy "
         "every number, name and code exactly as written in a fact and do not compute anything yourself.")


class _Recognized:
    def __init__(self, design: Design, question: Question, settings: RunSettings) -> None:
        self.design, self.settings, self.notes = design, settings, NOTES
        self.w = words()
        # The kinds are chosen from the Question only; the Context is read for parameters (the decimals).
        self.question_text = question.question
        self.parts = split_parts(question.question, settings.answering.family_parts_max,
                                 settings.answering.family_abbreviations)
        self.whole = mentions(design, self.question_text, self.w)
        self.context = mentions(design, question.context, self.w)
        self._parts: dict[str, Part] = {}

    def _part(self, text: str) -> Part:
        if text not in self._parts:
            self._parts[text] = make_part(self.design, text, self.whole, self.w, self.context, self.question_text)
        return self._parts[text]

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        """The sure kinds of a part; a part with no data kind of its own (a follow-up) takes the data kinds of the
        nearest earlier part of the question that has some. The guide kind stays last."""
        own = sure_kinds(self.design, self._part(part), self.w)
        data = [item for item in own if item != GUIDE_KIND]
        if data or part not in self.parts:
            return own
        for earlier in reversed(self.parts[:self.parts.index(part)]):
            found = [item for item in sure_kinds(self.design, self._part(earlier), self.w) if item != GUIDE_KIND]
            if found:
                return [*found, *(item for item in own if item == GUIDE_KIND)]
        return own

    def reserve_kinds(self, part: str) -> list[str]:
        """The sure kinds of a part held only as a reserve: the guide kind, which every part with a guide has."""
        return [item for item in self.sure_kinds(part) if item == GUIDE_KIND]

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """The facts of a kind about a part, each with its places (a fact without any is about the header of the data
        table); at most `refs_per_fact` places."""
        out = []
        for item in facts_of(kind, self.design, self._part(part), self.w, limit):
            refs = item.refs or (header_ref(self.design.primary),)
            out.append(replace(item, refs=tuple(refs)[:self.w.refs_per_fact]))
        return out

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        """The one-sheet path: the facts of the kinds the program is sure of for the whole question."""
        text = self.question_text
        kinds = sure_kinds(self.design, self._part(text), self.w)
        return part_facts(self, text, kinds, ask, self.settings.answering)

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        info = self.design.info(ref.file)
        if info is None:
            return None
        tag, *rest = ref.field.split(SEP) if ref.field else [""]
        try:
            if info.role == CSV:
                inner = Header() if ref.row is None else Row(ref.row)
            elif info.role == WORKBOOK and tag == "cell" and len(rest) == 2:
                inner = Cell(rest[0], rest[1])
            elif info.role == WORKBOOK and tag == "row" and rest and ref.row:
                inner = SheetRow(rest[0], ref.row)
            elif info.role == CATALOGUE:
                inner = Pointer(tuple(rest)) if tag == "ptr" else Pointer()
            elif info.role == GUIDE and ref.row:
                inner = Line(ref.row)
            else:
                return None
            return info.source, format_locator(inner)
        except (LocatorError, ValueError):
            return None


class DesignsProvider:
    name = "designs"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_designs

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        design = find_design(question, sources, data_dir, settings.readers, words(), cache_dir)
        return _Recognized(design, question, settings)
