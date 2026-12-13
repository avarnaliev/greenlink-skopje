"""Menu of fact kinds for the IFC family (K11, 1.12.2026): deterministic kind selection and fact dispatch per part."""

import re
from collections.abc import Collection, Sequence

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.families.by_part import _base_word
from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact
from genai_skopje.ifcfam.book import Book
from genai_skopje.ifcfam.entities import Mentions, Rules, extract_mentions
from genai_skopje.ifcfam.facts import (
    _STANDARD_CATEGORY,
    flag_facts,
    flat_space_facts,
    footprint_facts,
    inventory_facts,
    requirement_facts,
    schema_unit_facts,
    separation_facts,
    source_limit_facts,
    storey_area_facts,
    vertical_facts,
)
from genai_skopje.ifcfam.model import IfcModel

KINDS: tuple[Kind, ...] = (
    Kind("plan_geometry", "Plan geometry of spaces: the footprint area, the bounding rectangle, a charge at a rate "
                          "per m², the recorded area label, and the gap in plan between two spaces."),
    Kind("vertical", "Lowest and highest Z of a space and its height, a storey's declared elevation and the Z of its "
                     "placement, the difference between two storeys."),
    Kind("storey_areas", "Area labels under a storey: the valid ones added up, the invalid ones named."),
    Kind("flat_spaces", "The spaces of a flat label, their names, and the area-label sums with and without a "
                        "category."),
    Kind("inventory", "Counts of spaces, flat labels, categories, storeys and the elements storeys contain."),
    Kind("flags", "Boolean properties counted over the spaces, and the category, a custom property or a named value "
                  "of one space."),
    Kind("requirements", "The workbook read against the model: property names, the required location and data type, "
                         "the example values."),
    Kind("model_info", "The file and the model as a whole: the IFC schema version, the units of length and area "
                       "with their factors, the project label and phase, and which property names hold an energy "
                       "term."),
)

_MAX_KINDS = 2
_NAME_WORDS = re.compile(r"[^\W\d_]+")
_SPLIT = re.compile(r"[\W_]+")


def _base(word: str, irregular: dict[str, str]) -> str:
    """A word in its base form: the plural "s" is cut from every word longer than three letters."""
    base = _base_word(word, irregular)
    if base == word and len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return base


def _irregular(cfg: AnsweringSettings) -> dict[str, str]:
    return dict(item.split(":", 1) for item in cfg.family_irregular_plurals if ":" in item)


def part_words(text: str, cfg: AnsweringSettings) -> list[str]:
    """The words of a text in order: lower case, letters and digits only ("-", "_", "." and spaces split), each in
    its base form."""
    irregular = _irregular(cfg)
    return [_base(word, irregular) for word in _SPLIT.split(text.lower()) if word]


def has_word(words: Sequence[str], entries: Collection[str]) -> bool:
    """Whether one of the `entries` is among the `words` as a whole word; an entry with a space is a run of words."""
    for entry in entries:
        run = entry.lower().split()
        if run and any(list(words[at:at + len(run)]) == run for at in range(len(words) - len(run) + 1)):
            return True
    return False


def _kinds_by_rules(merged: Mentions, book: Book | None, words: Sequence[str], cfg: AnsweringSettings) -> list[str]:
    """The kinds of the rules, in the order of the rules, at most two: from the entities and the general words."""
    chosen: list[str] = []
    spaces, storeys = bool(merged.spaces), bool(merged.storeys)

    def add(kind: str, condition: bool) -> None:
        if condition and kind not in chosen:
            chosen.append(kind)

    add("requirements", book is not None and has_word(words, cfg.ifc_workbook_words))
    add("model_info", has_word(words, cfg.ifc_energy_words))
    add("plan_geometry", len(merged.spaces) >= 2)
    add("vertical", len(merged.storeys) >= 2)
    add("flat_spaces", bool(merged.flats))
    add("storey_areas", storeys and has_word(words, cfg.ifc_sum_words))
    add("vertical", storeys and (spaces or has_word(words, cfg.ifc_height_words)))
    add("plan_geometry", spaces and merged.rate is not None)
    add("vertical", spaces and has_word(words, cfg.ifc_height_words))
    add("plan_geometry", spaces and has_word(words, cfg.ifc_geometry_words))
    add("flags", spaces and bool(merged.props or merged.quoted))
    add("inventory", storeys and has_word(words, cfg.ifc_count_words))
    if not (spaces or storeys or merged.flats):
        add("flags", has_word(words, cfg.ifc_flag_words))
        add("inventory", has_word(words, cfg.ifc_count_words))
        add("model_info", has_word(words, cfg.ifc_file_words))
    return chosen[:_MAX_KINDS]


def sure_kinds_of(model: IfcModel, book: Book | None, found: Mentions, rules: Rules,
                  cfg: AnsweringSettings, part: str, terms: Collection[str] = (), question: str = "") -> list[str]:
    """Deterministically choose the kind(s) a part needs from its entities and general words of the quantity it asks
    for; a part that gives no kind leans on the words of the whole question."""
    merged = extract_mentions(part, model, terms, rules, cfg, _STANDARD_CATEGORY).merged(found)
    kinds = _kinds_by_rules(merged, book, part_words(part, cfg), cfg)
    if not kinds:
        kinds = _kinds_by_rules(merged, book, part_words(question or found.words, cfg), cfg)
    return kinds


def _entity_values(model: IfcModel, mentions: Mentions) -> list[str]:
    """The texts of the entities a part mentions (names of spaces and storeys, flat labels, properties, quoted)."""
    values = [model.spaces[eid].name for eid in mentions.spaces if eid in model.spaces]
    values += [model.storeys[eid].name for eid in mentions.storeys if eid in model.storeys]
    values += [*mentions.flats, *mentions.props, *mentions.quoted, *mentions.categories]
    return sorted({value for value in values if value}, key=lambda value: (-len(value), value))


def _content_words(text: str, values: Sequence[str], cfg: AnsweringSettings) -> set[str]:
    """The base words of a text made of letters only, without the stop words and the entity values."""
    for value in values:
        text = re.sub(rf"(?<![\w.]){re.escape(value)}(?!\w)", " ", text, flags=re.IGNORECASE)
    irregular = _irregular(cfg)
    stops = set(cfg.family_stop_words)
    return {_base(word, irregular) for word in _NAME_WORDS.findall(text.lower()) if word not in stops}


def _position(part: str, value: str) -> int | None:
    match = re.search(rf"(?<![\w.]){re.escape(value)}(?!\w)", part, re.IGNORECASE)
    return match.start() if match else None


def _book_has_number(model: IfcModel, book: Book | None, numbers: Sequence[float]) -> bool:
    """Whether a number of the part is a value of a requirement row of the workbook."""
    if book is None or not numbers:
        return False
    for req in book.requirements([name for _, name in model.property_names]):
        for _, value in req.fields:
            try:
                number = float(value.replace(",", "."))
            except ValueError:
                continue
            if any(abs(number - wanted) < 1e-6 for wanted in numbers):
                return True
    return False


def _ranked(facts: list[Fact], kind: str, part: str, own: Mentions, merged: Mentions, model: IfcModel,
            book: Book | None, cfg: AnsweringSettings) -> list[Fact]:
    """The facts in the order of meaning (a stable sort): first by the rule of the entities, then by the number of
    base words the part shares with the name of the fact."""
    values = _entity_values(model, merged)
    wanted = _content_words(part, values, cfg)
    first: str | None = None
    if kind == "plan_geometry" and merged.rate is not None:
        first = "charge at rate"
    elif kind == "plan_geometry" and len(merged.spaces) >= 2:
        first = "separation of"
    elif kind == "model_info" and has_word(part_words(part, cfg), cfg.ifc_energy_words):
        first = "energy data"
    elif kind == "requirements" and merged.spaces and _book_has_number(model, book, own.numbers):
        first = "workbook example value"
    elif kind == "flat_spaces" and merged.categories:
        first = "filtered area sum"
    by_entity = kind == "vertical" and len(merged.storeys) >= 2
    spots = [value for value in (*(model.storeys[eid].name for eid in merged.storeys if eid in model.storeys),
                                 *(model.spaces[eid].name for eid in merged.spaces if eid in model.spaces)) if value]

    def at_spots(fact: Fact) -> list[int]:
        """Where the part names the storeys and spaces the fact is about."""
        return [at for value in spots if _position(fact.name, value) is not None
                if (at := _position(part, value)) is not None]

    def key(fact: Fact) -> tuple[int, int, int]:
        rank = 0 if first is None or fact.name.startswith(first) else 1
        order = 0
        if by_entity:
            rank = 0 if fact.name.startswith("elevation difference") else 1
            found = at_spots(fact)
            order = min(found) if found else len(part)
        return rank, order, -len(wanted & _content_words(fact.name, values, cfg))

    def chosen(fact: Fact) -> bool:
        """Whether an entity rule picked the fact, not only the words it shares with the part."""
        if first is not None and fact.name.startswith(first):
            return True
        return kind == "vertical" and (fact.name.startswith("elevation difference") and by_entity
                                       or bool(at_spots(fact)))

    ordered = sorted(facts, key=key)
    return ordered[:1] + [fact for fact in ordered[1:]
                          if chosen(fact) or wanted & _content_words(fact.name, values, cfg)]


def facts_of_kind(model: IfcModel, book: Book | None, found: Mentions, rules: Rules,
                  cfg: AnsweringSettings, kind: str, part: str, limit: int,
                  terms: Collection[str] = ()) -> list[Fact]:
    """Compute at most `limit` facts of `kind` for `part`."""
    own = extract_mentions(part, model, terms, rules, cfg, _STANDARD_CATEGORY)
    merged = own.merged(found)
    if kind == "plan_geometry":
        out = footprint_facts(model, merged, rules)
        if len(merged.spaces) >= 2:
            seen = {fact.name for fact in out}
            out += [fact for fact in separation_facts(model, merged, rules) if fact.name not in seen]
    elif kind == "vertical":
        out = vertical_facts(model, merged, rules)
    elif kind == "storey_areas":
        out = storey_area_facts(model, merged, rules, cfg.ifc_max_list_items)
    elif kind == "flat_spaces":
        out = flat_space_facts(model, merged, rules, cfg)
    elif kind == "inventory":
        out = inventory_facts(model, merged, rules, cfg)
    elif kind == "flags":
        out = flag_facts(model, merged, rules, cfg)
    elif kind == "requirements":
        out = requirement_facts(model, book, merged, rules, cfg)
    elif kind == "model_info":
        version, label = schema_unit_facts(model, merged, rules)
        out = [label, version, *source_limit_facts(model, merged, rules, cfg)]
    else:
        return []
    return _ranked(out, kind, part, own, merged, model, book, cfg)[:limit]


def gather_all_facts(model: IfcModel, book: Book | None, found: Mentions, rules: Rules,
                     cfg: AnsweringSettings, question_text: str, limit: int,
                     terms: Collection[str] = ()) -> list[Fact]:
    """Fallback one-sheet fact list when a caller uses `Recognized.facts()` instead of the menu path."""
    kinds = sure_kinds_of(model, book, found, rules, cfg, question_text, terms) or ["inventory", "model_info"]
    facts: list[Fact] = []
    for kind in kinds:
        facts.extend(facts_of_kind(model, book, found, rules, cfg, kind, question_text, limit, terms))
    return facts[:limit]
