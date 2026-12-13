"""The articles family's menu (1.12.2026, experiment): three kinds of facts about a cited paper, the kinds the program is
sure of for a part (a kind is sure only when it gives a fact: a table row and column named, a computation, a number of
the part in the best sentence) and the Recognized the provider returns."""

from collections.abc import Sequence

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.articles.cells import cell_facts
from genai_skopje.articles.paper import Paper
from genai_skopje.articles.passage import Plan, candidate_sentences, passage_facts, passage_is_sure, plan_passage
from genai_skopje.articles.quantities import Figures
from genai_skopje.articles.words import Words
from genai_skopje.dataset import Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import LocatorError, format_locator, parse_locator

KINDS = (
    Kind("cells", "values printed in a table of the paper for the rows and the column the part names, with their "
                  "printed ranges, and what follows from them: 100 minus a share, the order, a comparison with a "
                  "number the part gives"),
    Kind("figures", "numbers printed in the text of the paper that the part asks about and the arithmetic between "
                    "them: the share of a count in its whole, 100 minus a share, a count that fits printed "
                    "percentages, a printed count checked against its total, a quantity checked against a "
                    "requirement"),
    Kind("passage", "sentences of the paper that bear on the part, with their pages"),
)
NOTES = ("The files are a scientific article. Pages are the physical pages of the PDF. A range printed in brackets is "
         "the paper's own interval. Every derived value (100 minus a share, a share, an order, a comparison "
         "with a limit) is computed by the program from the printed numbers.")


class ArticleMenu:
    """What the provider recognised: one paper, and the facts of its three kinds for the parts of the question."""
    # The sentences of the facts use the paper's own words: the order of the provider stays.
    rerank_by_words = False

    def __init__(self, paper: Paper, question_text: str, settings: AnsweringSettings, source: Source) -> None:
        self.paper, self.source, self.settings = paper, source, settings
        self.notes = NOTES
        self.words = Words.of(settings)
        self.question_text = question_text
        self.candidates = candidate_sentences(paper, self.words)
        self._figures = Figures(paper, self.words)
        self._made: dict[tuple[str, str], list[Fact]] = {}
        self._sure: dict[str, list[str]] = {}
        self._plans: dict[str, Plan] = {}

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        """The kinds that give a fact for the part and that the program is sure of: cells and figures when they have a
        fact; the passage when its best sentence prints a number of the part."""
        part = part[:self.words.max_sentence_chars]
        if part not in self._sure:
            found = [kind for kind in ("cells", "figures") if self.facts_for(kind, part, None, 1)]
            self._sure[part] = [*found, *(["passage"] if passage_is_sure(
                self.paper, part, self.words, self.question_text, self.candidates, self._plan(part)) else [])]
        return list(self._sure[part])

    def _plan(self, part: str) -> Plan:
        """The ranking of the sentences for a part, made once (the sure kinds and the facts both use it)."""
        if part not in self._plans:
            self._plans[part] = plan_passage(self.paper, part, self.words, self.question_text, self.candidates)
        return self._plans[part]

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        part = part[:self.words.max_sentence_chars]      # a part longer than a sentence is cut
        key = (kind, part)
        if key not in self._made:
            if kind == "cells":
                self._made[key] = cell_facts(self.paper, part, self.words)
            elif kind == "figures":
                self._made[key] = self._figures.facts(part)
            elif kind == "passage":
                self._made[key] = passage_facts(self.paper, part, self.words, self.question_text, self.candidates,
                                                self._plan(part))
            else:
                return []
        return self._made[key][:limit]

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        """The sheet of the one-sheet path: the facts of the sure kinds of every part of the question."""
        cfg = self.settings
        parts = split_parts(self.question_text, cfg.family_parts_max, cfg.family_abbreviations) or [self.question_text]
        found: list[Fact] = []
        for part in parts:
            for kind in self.sure_kinds(part):
                found.extend(item for item in self.facts_for(kind, part, ask, cfg.family_part_facts)
                             if item not in found)
        return found

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        if ref.file != self.source.source_id or not ref.field:
            return None
        try:
            return self.source, format_locator(parse_locator(ref.field))
        except (LocatorError, ValueError):
            return None
