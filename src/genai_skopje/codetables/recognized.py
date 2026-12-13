"""What the codetables family recognised in the files of a question: the tables and documents, what the question names,
and the menu of kinds of facts (skeleton v2) with the kinds the program is sure of for each part."""

from collections.abc import Sequence

from genai_skopje.answering.config import RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Column, Header, Line, LocatorError, Page, Pointer, Row, format_locator
from genai_skopje.codetables.anchors import Anchors, Corpus, anchors_for, merged
from genai_skopje.codetables.menu import KINDS, SURE_ORDER, facts_of_kind, sure_and_reserve_of, sure_kinds_of

# What the facts of this family mean; given to the model with the facts.
NOTES = ("Each fact below is computed directly from the data tables and their documentation. "
         "A blank cell is counted separately from zero. Use the computed numbers and definitions as stated.")


class CodeTablesRecognized:
    def __init__(self, corpus: Corpus, question: Question, settings: RunSettings) -> None:
        self.corpus, self.question, self.settings = corpus, question, settings
        self.notes = NOTES
        # Kinds and anchors come from the question text itself; Context never triggers a kind.
        self.whole_text = question.question
        self.whole = anchors_for(corpus, self.whole_text)
        self._own: dict[str, Anchors] = {}
        self._parts: dict[str, Anchors] = {}
        self._facts: dict[tuple[str, str, int], list[Fact]] = {}

    def own_anchors(self, part: str) -> Anchors:
        """What `part` itself names, without falling back to the rest of the question."""
        if part not in self._own:
            self._own[part] = anchors_for(self.corpus, part)
        return self._own[part]

    def anchors(self, part: str) -> Anchors:
        """What the part names, each kind falling back to what the whole question names."""
        if part not in self._parts:
            self._parts[part] = merged(self.own_anchors(part), self.whole)
        return self._parts[part]

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        """The kinds the program is sure a part needs (from Question only); a follow-up part with none inherits the
        sure kinds computed individually on the parts of Question (never concatenating unrelated parts)."""
        return self._sure_and_reserve(part)[0]

    def reserve_kinds(self, part: str) -> list[str]:
        """The sure kinds of a part held only as a reserve (`entity` sure for lack of any other kind); a kind a
        follow-up part inherits is a reserve only when it is a reserve in every part it comes from."""
        return self._sure_and_reserve(part)[1]

    def _sure_and_reserve(self, part: str) -> tuple[list[str], list[str]]:
        cfg = self.settings.answering
        found, reserve = sure_and_reserve_of(self.corpus, self.anchors(part), cfg, part, own=self.own_anchors(part))
        if found or part == self.whole_text:
            return found, reserve
        parts = split_parts(self.whole_text, cfg.family_parts_max, cfg.family_abbreviations)
        reserved: dict[str, bool] = {}
        for other in parts:
            if other == part:
                continue
            kinds, held = sure_and_reserve_of(self.corpus, self.anchors(other), cfg, other, own=self.own_anchors(other))
            for kind in kinds:
                reserved[kind] = reserved.get(kind, True) and kind in held
        return list(reserved), [kind for kind, only in reserved.items() if only]

    def facts_for(self, kind: str, part: str, ask: FamilyAsk | None, limit: int) -> list[Fact]:
        """The facts of a kind for a part, computed once (recognition asks for them too)."""
        key = (kind, part, limit)
        if key not in self._facts:
            self._facts[key] = facts_of_kind(self.corpus, self.anchors(part), self.settings.answering, kind, part,
                                             limit, own=self.own_anchors(part))
        return list(self._facts[key])

    def has_sure_facts(self) -> bool:
        """Whether a part of the question, or the whole question, has a sure kind that gives a fact."""
        cfg = self.settings.answering
        texts = [*split_parts(self.question.question, cfg.family_parts_max, cfg.family_abbreviations),
                 self.question.question]
        return any(self.facts_for(kind, text, None, cfg.family_part_facts)
                   for text in dict.fromkeys(texts) for kind in self.sure_kinds(text))

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        """The one-sheet path: the facts of the kinds sure for the whole question, by turns, within the limit."""
        cfg = self.settings.answering
        kinds = sure_kinds_of(self.corpus, self.whole, cfg, self.whole_text) or list(SURE_ORDER)
        found: list[Fact] = []
        for kind in kinds:
            found.extend(facts_of_kind(self.corpus, self.whole, cfg, kind, self.whole_text, cfg.family_part_facts))
        return found[:cfg.family_part_facts]

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self.corpus.sources.get(ref.file)
        if source is None:
            return None
        if ref.field == "#page" and ref.row is not None:
            place = Page(ref.row)
        elif ref.field == "#line" and ref.row is not None:
            place = Line(ref.row)
        elif ref.field == "#doc":
            place = Pointer()
        elif self.corpus.table(ref.file) is None:
            return None
        elif ref.row is not None:
            place = Row(ref.row)
        else:
            place = Column(ref.field) if ref.field else Header()
        try:
            return source, format_locator(place)
        except LocatorError:
            return None
