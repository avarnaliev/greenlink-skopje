"""What packing gives the answering model and takes back from it (package V2, 16.11.2026).

Labels: `E<n>` a piece of text or a row of a sheet, `E<n>:<COL>` a cell of that row, `G<n>` a section of a guide;
`S<n>` names a source of the question in the order of its Source_IDs. Package D consumes these names and
signatures: they do not change without a plan.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from genai_skopje.dataset import Source
from genai_skopje.locators import Locator
from genai_skopje.retrieval.query import Query

# Why a request of the model was not followed; codes only, never content of a source.
REQUEST_PROBLEMS = ("malformed", "unknown_kind", "not_yet", "over_requests", "over_rounds", "unknown_source",
                    "not_a_workbook", "unknown_sheet", "bad_cell", "over_cells", "empty_cell", "over_tokens",
                    "already_shown")


@dataclass(frozen=True)
class Label:
    label: str
    source_id: str
    file: str
    locator: Locator
    text: str


@dataclass(frozen=True)
class SourceAlias:
    alias: str
    source_id: str
    file: str
    # The reader's name, None when the source cannot be read.
    reader: str | None
    # The reader's error kind (or "source"), None when it can be read.
    problem: str | None
    # A workbook's sheet names, in workbook order.
    sheets: tuple[str, ...]


@dataclass(frozen=True)
class Counts:
    # Evidence items given (pieces and rows), and those left out or cut for the limits.
    included: int
    dropped: int
    cut: int
    # The source list and the evidence; the guides apart.
    evidence_tokens: int
    guide_tokens: int


@dataclass(frozen=True)
class RequestProblem:
    # 1 for the first request, 0 for the whole answer.
    position: int
    reason: str


@dataclass(frozen=True)
class SheetRequest:
    source: str
    sheet: str
    # 1 for the first request of the model's list (the owner's decision of 16.11.2026).
    position: int


@dataclass(frozen=True)
class CellsRequest:
    source: str
    sheet: str
    cells: tuple[str, ...]
    position: int


Request = SheetRequest | CellsRequest


@dataclass(frozen=True)
class Citations:
    lines: tuple[str, ...]
    # The cited labels that name nothing of the pack, cut short.
    unknown: tuple[str, ...]


@dataclass(frozen=True)
class Packed:
    question_id: str
    query: Query
    sources_text: str
    guides_text: str
    evidence_text: str
    # What the follow-up rounds added, in order.
    added_text: str
    labels: Mapping[str, Label]
    aliases: tuple[SourceAlias, ...]
    counts: Counts
    rounds: int
    follow_up_tokens: int
    # The problems of the last follow-up round.
    problems: tuple[RequestProblem, ...]
    # What a follow-up round needs again: the question's sources by ID, the maps of its workbooks read so far, and
    # the sheets already shown as (source ID, sheet).
    _sources: Mapping[str, Source] = field(default_factory=dict, compare=False, repr=False)
    _books: Mapping[str, object] = field(default_factory=dict, compare=False, repr=False)
    _shown: frozenset[tuple[str, str]] = field(default=frozenset(), compare=False, repr=False)
