"""The plug-in point of a family of facts (30.11.2026). A family (GTFS feeds, tables, code lists, ...) is a
FamilyProvider: it says whether it may answer (its flag in the settings), recognises the files of a question, and gives
the facts about what the question mentions and where each fact comes from. The generic part (answer.py) does the rest:
the sheet, the model's answer, the evidence lines, the fallback, the trace and the counters. A family never sees the
model server: its optional call goes through FamilyAsk, within the question's budget.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.answering.prompts import Prompts
from genai_skopje.dataset import Question, Source
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.retrieval.guides import Guide

if TYPE_CHECKING:
    from genai_skopje.families.sheet import Sheet


class NotRecognized(Exception):
    """A provider raises it to say why the question is not of its family (`code`: a short code for the trace)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class FamilyAsk(Protocol):
    """One small optional call with a JSON schema, within the question's budget. `prompts` are the run's prompts, to
    fill the family's own. The call gets `system` and `prompt`, generates at most `max_tokens`, never thinks, and gives
    the JSON object of the reply, or None when no usable reply came or no budget is left for it."""
    prompts: Prompts

    def __call__(self, system: str, prompt: str, schema: dict, max_tokens: int) -> dict | None: ...


class Recognized(Protocol):
    # A short text for the answer prompt: what the family's facts mean (conventions of the family); may be "".
    notes: str

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        """The facts about what the question mentions, in the order of the sheet; [] when there is nothing to say."""
        ...

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        """The source and the locator text (format_locator) of a place in the files, None when it has none."""
        ...


@dataclass(frozen=True)
class Kind:
    """Skeleton v2 (30.11.2026): one kind of fact a provider can compute, for the model's choice per part of the
    question. `id` is a short code ([a-z][a-z0-9_]{0,31}, it goes into the counters); `description` is one line in
    plain words of what the facts of this kind answer (no ids or names of any particular data)."""
    id: str
    description: str


# The choice for a part that needs only the reading guide (an interpretation), not facts.
GUIDE_ONLY = "guide"


@runtime_checkable
class Menu(Protocol):
    """Skeleton v2, optional: a Recognized that also has a menu answers part by part. The generic part splits the
    Question into parts, lets one call choose at most family_kinds_per_part kinds per part (or GUIDE_ONLY), asks
    facts_for for each chosen kind, keeps at most family_part_facts facts per part, and asks one short answer per part.
    A Recognized without a menu keeps the one-sheet path of `facts`."""

    def kinds(self) -> Sequence[Kind]:
        """The menu, in a stable order; ids unique."""
        ...

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """At most `limit` facts of `kind` about the entities of the question (anchored as the provider decides) that
        bear on `part` (the text of that part of the Question), most important first, each with its `sentence`;
        [] when the kind has nothing here. An unknown kind gives []."""
        ...

    # Optional (a Menu without it is asked nothing; the generic part reads it with getattr):
    #
    # def sure_kinds(self, part: str) -> list[str]:
    #     """Kinds the program is sure a part needs from the entities it names (e.g. a date and a line), best first;
    #     [] when it is not sure."""
    #
    # def reserve_kinds(self, part: str) -> list[str]:
    #     """The sure kinds of a part held only as a reserve (a subset of sure_kinds(part): the guide kind of designs,
    #     `entity` of codetables when nothing else is sure); with family_program_sure_only they never make a part
    #     sure for the program."""
    #
    # rerank_by_words: bool = False   (an attribute; absent means False)
    #     True: the facts of a part are put in the order of the words they share with the part before the cut to
    #     family_part_facts. False: the order of the provider stays (the sure kinds by turns, then the others by
    #     turns), for a provider whose sentences use their own words.


# Who writes the answer (1.12.2026). By default the model writes it from the facts, and nothing below happens. Two
# optional steps let the program take part; each has its own setting, off by default, and off it is not in the run hash:
#
# - family_program_answer (the one-sheet path, a Recognized without a menu): the program writes the whole answer from
#   the sheet with ProgramAnswer.program_answer, and the model is not called; None goes on with the model.
# - family_value_guard (the path part by part, a Menu): the model writes the answer of a part, and the generic part
#   checks it against Fact.keys of the first fact of the part (family_value_guard_top) or of every sure kind; when a key
#   value is missing, the sentence of that fact replaces the answer or follows it (family_value_guard_mode); no new call.
#
# A provider opts into the first by having program_answer, into the second by filling Fact.keys; the evidence lines
# always come from the facts the answer was written from.


class ProgramAnswer(Protocol):
    """Optional, on a Recognized without a menu: the program writes the answer itself. After the sheet is built and
    not empty the generic part calls `program_answer(sheet)`; `(text, fact indexes)` is the answer, with the evidence
    from those facts and no model call; None (or an exception) goes on with the model. Counter family_program_answer."""

    def program_answer(self, sheet: "Sheet") -> tuple[str, Sequence[int]] | None: ...


class FamilyProvider(Protocol):
    name: str

    def enabled(self, settings: AnsweringSettings) -> bool: ...

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> Recognized | None:
        """What the family finds in the question's sources, or None (or NotRecognized) when they are not its files."""
        ...
