"""The menu of the inventory family: the kinds of facts and the kinds the program is sure a part needs (family K19,
1.12.2026, experiment). The kind comes from the entities the part names (columns of the file, values of its text
columns, comparisons) and from general words of the quantity asked, never from a phrase of one question."""

import re

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.families.provider import Kind
from genai_skopje.inventory.entities import Entities, code_fields, has_word, long_coordinate_words
from genai_skopje.inventory.facts import numeric_fields
from genai_skopje.inventory.schema import CODE, NUMBER, TEXT, Inventory

KINDS = (
    Kind("stats", "count of records, mean, minimum and maximum (range) of a numeric field, for all records or for a "
                  "subset chosen by a text value or a comparison, and the comparison of two subsets"),
    Kind("records", "the records the question picks, by a key or record number or by the maximum or minimum of a "
                    "numeric field, with their fields, and how many records attain the extreme"),
    Kind("counts", "number of records that meet conditions: a comparison with a number such as above zero or equal to "
                   "zero, a named text value or a value left out, the records that remain after removing values, and the "
                   "difference between counts"),
    Kind("blank", "how many values of a text field are null, empty or only spaces, and the share that is filled in"),
    Kind("codes", "the distinct values of a coded field with their counts, and whether the documents list a meaning "
                  "for the codes"),
    Kind("dataset", "the columns of the export with their roles, whether any column holds coordinates or geometry, "
                    "the description of the dataset from the catalogue and the number of records it lists against "
                    "the export"),
    Kind("rules", "sentences of the supplied documents that state conventions or rules of the analysis"),
)


_SENTENCE_END = re.compile(r"(?<=[.?!])\s+")
_FIRST_WORD = re.compile(r"[^\W_]+")
_RANGE_WORDS = ("range",)
_SPATIAL_WORDS = ("map", "spatial")


def _yes_no(part: str, cfg: AnsweringSettings) -> bool:
    """True when a sentence of the part starts with an auxiliary verb."""
    for sentence in _SENTENCE_END.split(part.strip()):
        first = _FIRST_WORD.match(sentence.strip().lstrip("\"'("))
        if first and first.group().lower() in cfg.inventory_auxiliary_words:
            return True
    return False


def sure_kinds_of(inventory: Inventory, ents: Entities, whole: Entities, part: str, cfg: AnsweringSettings
                  ) -> list[str]:
    """The kinds a part needs, best first; [] when the entities and words say nothing sure. `ents` are the entities of
    the part (with the fields of the whole question when it names none), `whole` those of the whole question."""
    kinds: list[str] = []
    core: list[str] = []  # the kinds that answer a question about the numbers, not a key or a code

    def add(kind: str, counts: bool = True) -> None:
        if kind not in kinds:
            kinds.append(kind)
        if counts and kind not in core:
            core.append(kind)

    numeric = numeric_fields(inventory, ents)
    own = [name for name in numeric if name in ents.own_fields]
    # Values and comparisons count for the kind of a part only when the part itself names them (or, for a comparison,
    # says "positive" or "zero"); those two words make no threshold when the part asks for a mean.
    mean_word = has_word(part, cfg.inventory_mean_words)
    range_word = has_word(part, _RANGE_WORDS)
    count_word = has_word(part, cfg.inventory_count_words)
    yes_no = _yes_no(part, cfg)
    values = ents.values if "values" in ents.here else ()
    comparisons = [item for item in (ents.comparisons if "comparisons" in ents.here else ())
                   if not (item.word and mean_word)]
    included = [item for item in values if not item.excluded]
    texts = [name for name in ents.fields if inventory.role(name) == TEXT]
    own_codes = [name for name in ents.own_fields if inventory.role(name) == CODE]
    by_column: dict[str, int] = {}
    for item in included:
        by_column[item.column] = by_column.get(item.column, 0) + 1
    # A number field named by the part, not only inside a comparison; a code field only with a word for a mean.
    subject = [name for name in own if inventory.role(name) == NUMBER
               and not any(item.field == name for item in comparisons)]
    stats = bool(subject) or (mean_word and bool(numeric)) or (range_word and bool(subject))
    code_eq = any(item.op == "=" and inventory.role(item.field) == CODE for item in comparisons)
    whole_code_eq = code_eq or any(item.op == "=" and item.field in own_codes for item in whole.comparisons)
    spatial = has_word(part, (*long_coordinate_words(cfg), *_SPATIAL_WORDS))

    if "records" in ents.here:
        add("records", False)
    if texts and has_word(part, cfg.inventory_blank_words):
        add("blank")
    if mean_word and stats:
        add("stats")
    if numeric and (has_word(part, cfg.inventory_max_words) or has_word(part, cfg.inventory_min_words)):
        add("records")
    if whole_code_eq and range_word and bool(subject):
        add("codes")
    elif code_eq and yes_no and not count_word and not subject:
        add("rules", False)
        add("codes", False)
    else:
        if (max(by_column.values(), default=0) > 1 and (not subject or has_word(part, cfg.inventory_remove_words))) or (
                len(included) == 1 and not numeric and has_word(part, cfg.inventory_remove_words)):
            add("counts")
        if comparisons:
            add("counts")
        if stats and not core and "records" not in kinds:
            add("stats")
        if own_codes and "records" not in kinds and not (comparisons and not code_eq):
            add("codes", False)
        elif code_eq:
            add("codes", False)
    if spatial:
        add("dataset")
    if not own and "records" not in ents.here and not core:
        if values:
            add("counts")
        else:
            # An interpretation: the documents, then the catalogue and the columns, then the keys and codes of the
            # question.
            for kind in ("rules", "dataset"):
                add(kind)
            if whole.records:
                add("records", False)
            if code_fields(inventory, whole):
                add("codes", False)
    if yes_no:
        had_core = bool(core)
        add("rules")
        if not had_core and "codes" not in kinds:
            add("dataset")
    return kinds
