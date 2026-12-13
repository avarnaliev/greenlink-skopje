"""What a question of the IFC family mentions (K11, 1.12.2026), each value checked against the model or the workbook:
spaces by their name, storeys by their name, flat labels after the words of a flat label, quoted category values,
quoted values, property names, workbook terms, a rate per square metre and a budget, and bare numbers. Also the rules of
the Context: which property is the flat label and which the area label, the decimal mark of a valid area label, and the
decimals of the results. Nothing here knows a value of a particular model: the words come from the settings."""

import re
from collections.abc import Collection
from dataclasses import dataclass, field

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.ifcfam.book import norm_name
from genai_skopje.ifcfam.model import IfcModel

_QUOTED = re.compile(r"[\"“”„«»]([^\"“”„«»]{1,80})[\"“”„«»]|(?<!\w)[‘']([^‘’']{1,80})[’'](?!\w)")
_TOKEN = re.compile(r"(?<![\w.,\-])([A-Za-z]{0,3}(?:\d+|[A-Za-z]+[-/.]\d+)(?:[-/.]\d+)*[A-Za-z]{0,3})(?![\w\-]|[.,]\d)")
_NUMBER = re.compile(r"(?<![\w.,\-])(\d+(?:\.\d+)?)(?![\w\-]|[.,]\d)")
_MONEY = re.compile(r"([€$£])\s?(\d+(?:[.,]\d+)*)|(\d+(?:[.,]\d+)*)\s?(?:EUR|eur|euros?|USD|GBP)\b")
_REF = re.compile(r"([A-Za-z][\w\-]*)\.([\w\-]+)")
_WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_DECIMALS = re.compile(r"(\w+)\s+decimal(?:s|\s+places)?\b", re.IGNORECASE)
DEFAULT_DECIMALS = 2
_RATE_WINDOW = 25
_BUDGET_WINDOW = 40
_ROLE_WINDOW = 60
_SPACE_WORD_GAP = 2


@dataclass(frozen=True)
class Rules:
    """The rules of the Context: the flat-label and area-label properties as (property set, name), the decimal mark a
    valid area label has ("," or "." or "" for either) and the decimals of a result."""
    flat: tuple[str, str] | None = None
    area: tuple[str, str] | None = None
    mark: str = ""
    decimals: int = DEFAULT_DECIMALS

    def valid_label(self, raw: object) -> float | None:
        """The number of a valid area label by the decimal mark, None for an invalid one."""
        if not isinstance(raw, str):
            return None
        text = raw.strip()
        marks = {",": r",", ".": r"\.", "": r"[.,]"}[self.mark]
        if re.fullmatch(rf"\d+{marks}\d+", text) or (self.mark == "" and re.fullmatch(r"\d+", text)):
            return float(text.replace(",", "."))
        return None

    def mark_text(self) -> str:
        return {",": "decimal-comma", ".": "decimal-point", "": "decimal"}[self.mark]


@dataclass(frozen=True)
class Mentions:
    spaces: tuple[int, ...] = ()
    storeys: tuple[int, ...] = ()
    flats: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    quoted: tuple[str, ...] = ()
    props: tuple[str, ...] = ()
    terms: tuple[str, ...] = ()
    numbers: tuple[float, ...] = ()
    rate: float | None = None
    currency: str = ""
    budget: float | None = None
    words: str = field(default="", compare=False)

    def merged(self, other: "Mentions") -> "Mentions":
        """These mentions, with those of `other` for each kind of entity this one lacks (a part leans on its
        question)."""
        return Mentions(self.spaces or other.spaces, self.storeys or other.storeys, self.flats or other.flats,
                        self.categories or other.categories, self.quoted or other.quoted, self.props or other.props,
                        self.terms or other.terms, self.numbers or other.numbers,
                        self.rate if self.rate is not None else other.rate, self.currency or other.currency,
                        self.budget if self.budget is not None else other.budget, self.words)


def _stem(word: str) -> str:
    """A word without its plural "s" (kept for a word of three letters or less and for one that ends with "ss")."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _has_word_before(text: str, start: int, words: Collection[str]) -> bool:
    before = re.findall(r"[^\W\d_][\w\-]*", text[:start].lower())[-_SPACE_WORD_GAP:]
    stems = {_stem(word) for word in words}
    return any(_stem(word) in stems for word in before)


def _has_budget_word(text: str, words: Collection[str]) -> bool:
    """Whether `text` holds one of `words` as a whole word (a plural cut): "capacity" is not "cap"."""
    stems = {_stem(word) for word in words}
    return any(_stem(word) in stems for word in re.findall(r"[^\W\d_]+", text))


def _is_rate(after: str, cfg: AnsweringSettings) -> bool:
    """Whether the text right after an amount reads "<rate word> <area unit>", each as a whole word or sign."""
    rate = "|".join(_whole(word) for word in cfg.ifc_rate_words)
    unit = "|".join(_whole(word) for word in cfg.ifc_area_unit_words)
    return re.match(rf"\s*(?:{rate})\s*(?:{unit})", after) is not None


def _whole(word: str) -> str:
    """The pattern of a word (or a run of words) that must not run on into a longer word (a sign such as "/" has no
    such guard)."""
    pattern = r"\s+".join(re.escape(part) for part in word.lower().split())
    return rf"(?<!\w){pattern}(?!\w)" if word[:1].isalnum() else pattern


def _number(text: str) -> float:
    """An amount as written: a "," or "." followed by exactly three digits, with no decimal mark after it, is a
    thousands separator ("1,200" is 1200, "1.200,50" is 1200.5); any other one is the decimal mark."""
    if "," in text and "." in text:
        mark = max(text.rfind(","), text.rfind("."))
        return float(re.sub(r"[.,]", "", text[:mark]) + "." + text[mark + 1:])
    parts = re.split(r"[.,]", text)
    if len(parts) > 1 and parts[0] != "0" and all(len(part) == 3 for part in parts[1:]):
        return float("".join(parts))
    return float(".".join(("".join(parts[:-1]), parts[-1]))) if len(parts) > 1 else float(text)


def standard_category_values(model: IfcModel, pset: str, prop: str) -> set[str]:
    return {str(value) for space in model.spaces.values() if (value := space.prop(pset, prop)) not in (None, "")}


def extract_mentions(text: str, model: IfcModel, terms: Collection[str], rules: Rules, cfg: AnsweringSettings,
                     category: tuple[str, str] | None) -> Mentions:
    """What `text` (a Question or one of its parts) mentions, in the order of the text, each value of the model."""
    low = text.lower()
    quoted_spans = [(match.start(), match.end()) for match in _QUOTED.finditer(text)]
    quoted = tuple(dict.fromkeys((match.group(1) or match.group(2)).strip() for match in _QUOTED.finditer(text)))
    names = {space.name: eid for eid, space in model.spaces.items() if space.name}
    used: list[tuple[int, int]] = []
    spaces: list[int] = []
    for match in _TOKEN.finditer(text):
        token = match.group(1)
        if token not in names or any(a <= match.start() < b for a, b in quoted_spans):
            continue
        if token.isdigit() and not _has_word_before(text, match.start(), cfg.ifc_space_words):
            continue
        spaces.append(names[token])
        used.append(match.span())
    storeys: list[int] = []
    for eid, storey in sorted(model.storeys.items()):
        if not storey.name:
            continue
        for match in re.finditer(rf"(?<![\w.]){re.escape(storey.name)}(?!\w)", text, re.IGNORECASE):
            storeys.append((match.start(), eid))
            used.append(match.span())
    ordered_storeys = tuple(dict.fromkeys(eid for _, eid in sorted(storeys)))
    flats: list[str] = []
    if rules.flat is not None:
        values = {str(value) for space in model.spaces.values()
                  if (value := space.prop(*rules.flat)) not in (None, "")}
        for word in cfg.ifc_flat_words:
            for match in re.finditer(rf"\b{re.escape(word)}s?\s*(?:=|:)?\s*[\"“']?([\w\-/]+)", text, re.IGNORECASE):
                if match.group(1) in values:
                    flats.append(match.group(1))
                    used.append(match.span(1))
    categories: tuple[str, ...] = ()
    if category is not None:
        known = {value.casefold(): value for value in standard_category_values(model, *category)}
        categories = tuple(dict.fromkeys(known[item.casefold()] for item in quoted if item.casefold() in known))
    prop_names = {norm_name(name): name for _, name in model.property_names}
    props = tuple(dict.fromkeys(prop_names[norm_name(token)] for token in re.findall(r"[\w\-]*_[\w\-]+", text)
                                if norm_name(token) in prop_names))
    found_terms = tuple(dict.fromkeys(term for term in terms if len(term) >= 4
                                      and re.search(rf"(?<![\w.]){re.escape(term)}(?![\w])", text)))
    rate = budget = None
    currency = ""
    for match in _MONEY.finditer(text):
        amount = _number(match.group(2) or match.group(3))
        symbol = match.group(1) or ""
        after = low[match.end():match.end() + _RATE_WINDOW]
        around = low[max(match.start() - _BUDGET_WINDOW, 0):match.end() + _BUDGET_WINDOW]
        if rate is None and _is_rate(after, cfg):
            rate, currency = amount, symbol or currency
        elif budget is None and _has_budget_word(around, cfg.ifc_budget_words):
            budget, currency = amount, currency or symbol
        used.append(match.span())
    # A plain number keeps its mark as a decimal mark ("12.500" is 12.5), as a workbook cell is read; only an amount
    # (above) reads a group of three digits as thousands.
    numbers = tuple(float(match.group(1)) for match in _NUMBER.finditer(text)
                    if not any(a <= match.start() < b for a, b in used))
    return Mentions(tuple(dict.fromkeys(spaces)), ordered_storeys, tuple(dict.fromkeys(flats)), categories, quoted,
                    props, found_terms, numbers, rate, currency, budget, low)


def read_rules(context: str, model: IfcModel, cfg: AnsweringSettings) -> Rules:
    """The rules a Context states: a property it names as <set>.<name> is the flat label when the words before it
    hold a flat word, the area label when they hold an area word; the decimal mark by its words; the decimals of a
    result ("to two decimals"). An area label the Context does not name is the property of the spaces whose values
    look most like decimal numbers."""
    low = context.lower()
    flat = area = None
    psets = {pset for space in model.spaces.values() for pset in space.psets}
    for match in _REF.finditer(context):
        pset, prop = match.group(1), match.group(2)
        if pset not in psets:
            continue
        before = low[max(match.start() - _ROLE_WINDOW, 0):match.start()]
        clause = re.split(r"[;]|\.\s", before)[-1]
        if flat is None and any(word in clause for word in cfg.ifc_flat_words):
            flat = (pset, prop)
        elif area is None and any(word in clause for word in cfg.ifc_area_words):
            area = (pset, prop)
    mark = ("," if any(word in low for word in cfg.ifc_comma_words)
            else "." if any(word in low for word in cfg.ifc_point_words) else "")
    decimals = DEFAULT_DECIMALS
    for match in _DECIMALS.finditer(context):
        word = match.group(1).lower()
        if word.isdigit() or word in _WORD_NUMBERS:
            decimals = int(word) if word.isdigit() else _WORD_NUMBERS[word]
            break
    rules = Rules(flat, area, mark, decimals)
    return rules if area is not None else Rules(flat, _likely_area(model), mark, decimals)


def _likely_area(model: IfcModel) -> tuple[str, str] | None:
    counts: dict[tuple[str, str], int] = {}
    for space in model.spaces.values():
        for pset, props in space.psets.items():
            for name, value in props.items():
                if isinstance(value, str) and re.fullmatch(r"\d+[.,]\d+", value.strip()):
                    counts[(pset, name)] = counts.get((pset, name), 0) + 1
    return max(counts, key=lambda key: (counts[key], key)) if counts else None
