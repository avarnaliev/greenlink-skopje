"""The menu of the designs family, the kinds the program is sure of for a part, and the dispatch from a kind to the
function that computes its facts.

A kind is a computation with parameters, not a question: each of the nine kinds takes its parameters from the entities
the part mentions (variables of the catalogue, conditions, two values of one variable, comparators, rows, cells and ranges,
defined scores, identities, a tolerance, decimals; see entities.py) and from general words of the quantity asked (count,
distinct, mean, percent, smallest, largest, spread, missing, unit, ...) that live in words.toml. No kind is chosen by a
phrase of one question.

EXTENSION POINT: `DISPATCH` maps a kind id to `function(design, part, words) -> list[Fact]`, `part` being an
`entities.Part`. `analysis_facts.py` holds the four analysis kinds.
"""

import re
from collections.abc import Callable

from genai_skopje.designs import analysis_facts, catalogue_facts, files_facts, guide_facts, layout_facts, structure_facts
from genai_skopje.designs.entities import Part, cue, stems_of
from genai_skopje.designs.load import FEATURE, TARGET, WORKBOOK, Design
from genai_skopje.designs.words import Words
from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact

# The id of the reading-material kind ("guide" itself is the id of the choice of the guide alone in families/).
GUIDE_KIND = "guide_notes"

KINDS: tuple[Kind, ...] = (
    Kind("layout", "the workbook layout: the tab that holds the table, its rows of data, filled columns and cell range; "
                   "the declared and formatted extent against the data range, empty formatted rows and columns, tabs "
                   "with no values, and blank cells inside a range"),
    Kind("files", "the workbook compared with its copy as a delimited file: settings found in both, duplicates, cells "
                  "whose difference exceeds a tolerance, with their rows, and the value of a named cell in each file"),
    Kind("catalogue", "what the variable catalogue says of the variables named: description, role, type, units, missing "
                      "values, and the data-set fields such as the numbers of instances and features"),
    Kind("structure", "the structure of the design: distinct values of a variable with row counts, distinct "
                      "combinations out of the possible, values that occur only with one value of another variable, "
                      "and groups of rows by a set of variables with their sizes and coverage"),
    Kind("compare", "one variable at two values with the other conditions fixed: the rows, counts and means of each "
                    "response in each group, the other varying variables, the difference and the percent change"),
    Kind("extremes", "the minimum and maximum of a response or a defined score across the settings of one variable "
                     "within the rows that match conditions, with the settings where they occur, ties and spread"),
    Kind("arithmetic", "expressions of the variables of one row, the rows where one response exceeds another, checks "
                       "of an identity between columns with the largest deviation, and the total of a column"),
    Kind("ranking", "rows that meet constraints on responses and the best of them by another response, the Pareto "
                    "set of two responses, and the weight at which two rows tie under a weighted score"),
    Kind(GUIDE_KIND, "what the guide and notes of the question say about the words of the part"),
)

def _reference(w: Words) -> re.Pattern:
    sheets = "|".join(re.escape(item) for item in (*w.sheet_words, "workbook"))
    rows = "|".join(re.escape(item) for item in w.row_words)
    return re.compile(rf"(?<!\w)(?:{sheets})\s+(?:{rows}|cells?)(?!\w)", re.IGNORECASE)


Function = Callable[[Design, Part, Words], list[Fact]]

DISPATCH: dict[str, Function] = {
    "layout": layout_facts.layout, "files": files_facts.files, "catalogue": catalogue_facts.catalogue,
    "structure": structure_facts.structure, "compare": analysis_facts.compare, "extremes": analysis_facts.extremes,
    "arithmetic": analysis_facts.arithmetic, "ranking": analysis_facts.ranking, GUIDE_KIND: guide_facts.guide_notes,
}


def facts_of(kind: str, design: Design, part: Part, w: Words, limit: int) -> list[Fact]:
    """At most `limit` facts of a kind about a part; [] for an unknown kind."""
    function = DISPATCH.get(kind)
    return function(design, part, w)[:limit] if function else []


def has_guide(design: Design) -> bool:
    return bool(design.documents or design.catalogue.texts)


def counts_rows(part: Part, w: Words, design: Design) -> bool:
    """Whether the part asks how many rows have the settings it gives (a count word, conditions, and no variable named
    without a condition)."""
    m = part.m
    named = {item.variable for item in m.conditions}
    return (bool(m.conditions) and not m.pairs and cue(part.text, stems_of(part.text), w.group_count_words)
            and all(name in named for name in m.variables))


def sure_kinds(design: Design, part: Part, w: Words) -> list[str]:
    """The kinds the program is sure a part needs, most important first; the guide kind is always last when the question
    has text to read (and the only one for a part without a data kind). Entities and general words decide, in this order
    of the data kinds:

    - layout: the workbook has sheets and the part has a word of sheets or formatting (sheet, range, extent, blank, ...)
      or names a cell range or a sheet;
    - files: the question has a copy of the table and the part has a word of files (csv, copy, ...) with a word of
      difference (differ, match, same, ...) or a named cell or row, or names a cell with a word of difference;
    - catalogue: a variable is named with a word of the catalogue (description, role, type, units, missing, ...), or
      the part asks for the numbers of instances or features;
    - structure: a variable is named with a word of structure (distinct, combination, group, occur, ...), or the part
      names a span of variables, or every feature except some;
    - ranking: a weighted score, or comparators on variables with a word of constraints (satisfy, Pareto, ...), or at
      least two comparators, or two responses with a word of dominance (Pareto, dominated, ...), or a comparator with a
      word of extremes (the best row among those that satisfy it);
    - compare: one variable at two values;
    - extremes: a variable or a defined score with a word of extremes (smallest, largest, spread, ...);
    - ranking also: a comparator with a word of counting (how many rows have R above 3);
    - arithmetic: the mean of a named variable, how many rows have the settings given, two variables with a word of below or above, an identity, a defined score with a row or a word of
      arithmetic, a named row (when the part is not a
      question of files), or a variable with a word of arithmetic (percentage, total, sum, ...).
    """
    m = part.m
    text, found = part.text, stems_of(part.text)

    def has(words: tuple[str, ...]) -> bool:
        return cue(text, found, words)

    workbook = any(item.kind == WORKBOOK for item in design.tables)
    variables = bool(m.variables)
    kinds: list[str] = []
    # A sheet word next to a row or a cell ("worksheet row 14") says where it is; it is not a question of the layout.
    plain = _reference(w).sub(" ", text)
    if workbook and (cue(plain, stems_of(plain), w.layout_words) or m.ranges):
        kinds.append("layout")
    files = len(design.tables) > 1 and ((has(w.file_words) and (has(w.diff_words) or bool(m.cells or m.rows)))
                                        or (bool(m.cells) and has(w.diff_words)))
    if files:
        kinds.append("files")
    asks_meaning = has(w.meaning_verb_words) and not analysis_facts.mean_names(design, part, w)
    if (variables and (has(w.catalogue_words) or asks_meaning)) or has(w.dataset_words):
        kinds.append("catalogue")
    responses = [name for name in m.variables if design.catalogue.role_of(name) == TARGET]
    if (m.weighted or (m.comparators and has(w.ranking_words)) or len(m.comparators) >= 2
            or (len(responses) >= 2 and has(w.pareto_words)) or (m.comparators and (has(w.extreme_words) or has(w.group_count_words)))):
        kinds.append("ranking")
    if m.pairs:
        kinds.append("compare")
    if (variables or m.definitions) and has(w.extreme_words):
        kinds.append("extremes")
    # Structure is about the settings (Feature variables): a response named does not make it sure, and the analysis
    # kinds above come first.
    settings = [name for name in m.variables if design.catalogue.role_of(name) == FEATURE]
    if ((settings or m.all_features) and has(w.structure_words)) or m.spans or (m.all_features and m.excluded):
        kinds.append("structure")
    if (m.identities or (m.definitions and (m.rows or has(w.arithmetic_words))) or (m.rows and not files)
            or (variables and has(w.arithmetic_words))
            or (len(m.variables) >= 2 and has((*w.below_words, *w.above_words)))
            or (not m.pairs and bool(analysis_facts.mean_names(design, part, w)))
            or counts_rows(part, w, design)):
        kinds.append("arithmetic")
    kinds = list(dict.fromkeys(kinds))
    if m.rows and not files and "arithmetic" in kinds and "structure" in kinds:
        # A part that names a row asks for numbers of it before the shape of the design.
        kinds.remove("arithmetic")
        kinds.insert(kinds.index("structure"), "arithmetic")
    if has_guide(design):
        kinds.append(GUIDE_KIND)
    return kinds
