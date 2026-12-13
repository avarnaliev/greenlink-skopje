"""What a text (the whole Question with its Context, or one part of it) mentions of a geographic building-register extract: building ids, parcel
ids, house numbers with their street, the list fields and sources it names, and the numbers with their units and
comparators. Each id, street or source is checked against the extract; nothing here knows any value of a particular
extract. The cue words come from words.toml.
"""

import re
from dataclasses import dataclass
from functools import cache

from genai_skopje.georeg.load import Address, Extract, fold
from genai_skopje.georeg.words import Words, words

_TOKEN = re.compile(r"[\w-]+")
_WORD = re.compile(r"[\w²]+")
_EPSG = re.compile(r"epsg\s*:?\s*(\d{4,5})", re.IGNORECASE)
_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUOTED = re.compile(r"[`'\"“‘]([A-Za-z_][A-Za-z0-9_]*)[`'\"”’]")
LIST_FIELDS = ("addresses", "ext_ids", "plots")
M2, METRES, PERCENT, COUNT = "m2", "m", "%", "count"


def stem(word: str) -> str:
    """The base form of a word in lower case: a plural "s" cut ("addresses" and "address" meet)."""
    word = fold(word)
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def stems_of(text: str) -> frozenset[str]:
    """The base words of a text."""
    return frozenset(stem(item) for item in _WORD.findall(text))


def ordered_stems(text: str) -> list[str]:
    return [stem(item) for item in _WORD.findall(text)]


def cue(found: frozenset[str] | set[str], cues: tuple[str, ...]) -> bool:
    """Whether any cue word (as a base word) is among the base words `found`."""
    return any(stem(item) in found for item in cues)


@dataclass(frozen=True)
class Quantity:
    """A number with its unit canonical (m2 for areas, m for distances, % for percentages, count) and its comparator
    (">", ">=", "<", "<=", "==" or None)."""
    value: float
    unit: str
    op: str | None
    text: str


@dataclass(frozen=True)
class Money:
    """An amount with its currency sign as written and the noun after "per" / "for each", base form ("" when none)."""
    amount: float
    sign: str
    noun: str
    text: str
    op: str | None = None


@dataclass(frozen=True)
class AddressMention:
    """A house number (with its rep) before a street of the extract, resolved to the address links that match it:
    (rnb_id, address) in the order of the extract."""
    number: str
    rep: str | None
    street: str
    text: str
    hits: tuple[tuple[str, Address], ...]

    @property
    def buildings(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item[0] for item in self.hits))


@dataclass(frozen=True)
class Mentions:
    buildings: tuple[str, ...] = ()
    parcels: tuple[str, ...] = ()
    addresses: tuple[AddressMention, ...] = ()
    streets: tuple[str, ...] = ()
    list_fields: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    quantities: tuple[Quantity, ...] = ()
    money: tuple[Money, ...] = ()
    epsg: int | None = None
    decimals: int = 2
    hectare_decimals: int = 5
    fields: tuple[str, ...] = ()
    plain_fields: tuple[str, ...] = ()
    # The literal field names of the Question text alone (set by the provider on the mentions of Question + Context).
    question_fields: tuple[str, ...] = ()

    @property
    def areas(self) -> tuple[Quantity, ...]:
        return tuple(item for item in self.quantities if item.unit == M2)

    @property
    def distances(self) -> tuple[Quantity, ...]:
        return tuple(item for item in self.quantities if item.unit == METRES)

    @property
    def percents(self) -> tuple[Quantity, ...]:
        return tuple(item for item in self.quantities if item.unit == PERCENT)

    @property
    def counts(self) -> tuple[Quantity, ...]:
        return tuple(item for item in self.quantities if item.unit == COUNT)

    @property
    def conditions(self) -> int:
        """How many numbers carry a comparator."""
        return sum(item.op is not None for item in self.quantities) + sum(item.op is not None for item in self.money)


def _ids_in(text: str, known: set[str] | frozenset[str]) -> tuple[str, ...]:
    """The tokens of the text that are in `known`, case-sensitive, in order, once each (a possessive 's is no part of a
    token: the apostrophe ends it)."""
    return tuple(dict.fromkeys(item for item in _TOKEN.findall(text) if item in known))


def _norm_source(text: str) -> str:
    return "".join(char for char in fold(text) if char.isalnum())


def _sources_in(extract: Extract, text: str) -> tuple[str, ...]:
    """The sources of the extract (of address links and of external references) the text names: after removing spaces
    and punctuation and lower-casing, one to three words together equal the source."""
    pieces = [_norm_source(item) for item in _WORD.findall(text)]
    wanted = {_norm_source(name): name for name in (*extract.address_sources, *extract.ext_sources) if name}
    found: dict[str, None] = {}
    for start in range(len(pieces)):
        for size in (1, 2, 3):
            joined = "".join(pieces[start:start + size])
            if joined in wanted:
                found[wanted[joined]] = None
    return tuple(found)


def _list_fields(text: str, w: Words) -> tuple[str, ...]:
    found = stems_of(text)
    literal = set(_FIELD.findall(text))
    out = []
    for name, cues in (("addresses", w.list_addresses), ("ext_ids", w.list_ext_ids), ("plots", w.list_plots)):
        if name in literal or cue(found, cues):
            out.append(name)
    return tuple(out)


def _fields(extract: Extract, text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    known = set(extract.field_names)
    literal = [item for item in dict.fromkeys(_FIELD.findall(text)) if item in known]
    quoted = {item for item in _QUOTED.findall(text) if item in known}
    strict = tuple(item for item in literal if "_" in item or item in quoted)
    return strict, tuple(item for item in literal if item not in strict)


def _number(text: str, w: Words) -> float:
    if text.lower() in w.number_words:
        return float(w.number_words.index(text.lower()) + 1)
    return float(text.replace(",", ""))


_SYM_OPS = {"<=": "<=", "≤": "<=", ">=": ">=", "≥": ">=", "==": "==", "=": "==", "<": "<", ">": ">"}


def _op_forms(phrase: str) -> list[str]:
    """A comparator word or phrase plus its regular passive inflection for single-word bounds (e.g. limit -> limited)."""
    forms = [phrase]
    if phrase.isalpha() and len(phrase) >= 3:
        if len(phrase) == 3 and phrase[-1] in "ptdnm" and phrase[-2] in "aeiou" and phrase[-3] not in "aeiou":
            forms.append(phrase + phrase[-1] + "ed")
        elif not phrase.endswith("e"):
            forms.append(phrase + "ed")
    return forms


@cache
def _op_map(w: Words) -> dict[str, str]:
    mapping = dict(_SYM_OPS)
    for op, group in ((">", w.op_gt), (">=", w.op_ge), ("<", w.op_lt), ("<=", w.op_le), ("==", w.op_eq)):
        for phrase in group:
            for form in _op_forms(phrase):
                mapping[form] = op
    return mapping


@cache
def _patterns(w: Words) -> tuple[re.Pattern, re.Pattern, re.Pattern]:
    phrases = [item for item in _op_map(w) if item not in _SYM_OPS]
    op_word_re = "|".join(re.escape(item) for item in sorted(phrases, key=len, reverse=True))
    sym_re = "|".join(re.escape(item) for item in sorted(_SYM_OPS, key=len, reverse=True))
    sign_re = "|".join(re.escape(item) for item in w.currency_signs)
    code_re = "|".join(rf"\b{re.escape(item)}\b" for item in (*w.currency_codes, *w.currency_words))
    num_re = "|".join(re.escape(item) for item in w.number_words)
    op_re = rf"(?:(?P<sym>{sym_re})\s*|(?P<op>\b(?:{op_word_re})\b)\s+(?:(?:of|at|to)\s+)?)"
    head = re.compile(rf"(?:{op_re})?(?:(?P<pre>{sign_re}|{code_re})\s*)?"
                      rf"(?<![\w.])(?P<num>\d{{1,3}}(?:,\d{{3}}(?!\d))+(?:\.\d+)?|\d+(?:\.\d+)?|\b(?:{num_re})\b)(?![A-Za-z]{7,})", re.IGNORECASE)
    unit = re.compile(rf"\s*(?:(?P<pct>%|percent\b|per\s+cent\b)|(?P<area>m²|m2\b|sqm\b|sq\.?\s?m\b|"
                      rf"square\s+met(?:re|er)s?\b)|(?P<ha>hectares?\b|ha\b)|(?P<km>km\b|kilomet(?:re|er)s?\b)|"
                      rf"(?P<m>m\b|met(?:re|er)s?\b)|(?P<cur>{sign_re}|{code_re}))", re.IGNORECASE)
    per = "|".join(rf"\b{re.escape(item)}\b" for item in sorted(w.per_words, key=len, reverse=True))
    distinct = "|".join(w.distinct_words)
    noun = re.compile(rf"[\s,]*(?:{per})\s+(?:(?:{distinct})\s+)?",
                      re.IGNORECASE)
    return head, unit, noun


_WINDOW = 5
_CLAUSE_END = re.compile(r"[,;.:?!]")
_WORD_OR_STOP = re.compile(r"[A-Za-z]+|\d+|[€$£]")


def _count_noun(rest: str, w: Words) -> str:
    """The first known count noun within the next five words after a per-word ("" when none): the words in between
    (of, its, their, the, an adjective, ...) are skipped; a clause end, a number, a currency sign or one of the
    stop words ends the search."""
    known = {stem(item) for item in (*w.noun_building, *w.noun_link, *w.row_words)}
    stops = {item for item in w.noun_stops if item != "of"} | {stem(item) for item in w.per_words}
    words = _WORD_OR_STOP.findall(_CLAUSE_END.split(rest, 1)[0])[:_WINDOW]
    for number, word in enumerate(words):
        if not word.isalpha() or word.lower() in stops:
            break
        if stem(word) in known:
            # The noun is the known word with the known words right after it ("address link").
            run = [stem(word)]
            for after in words[number + 1:]:
                if not after.isalpha() or stem(after) not in known:
                    break
                run.append(stem(after))
            return " ".join(run)
    return ""


def _noun(raw: str, w: Words) -> str:
    parts = raw.split()
    if len(parts) > 1 and parts[1].lower() in w.noun_stops:
        parts = parts[:1]
    return " ".join(stem(item) for item in parts)


def _quantities(text: str, w: Words) -> tuple[tuple[Quantity, ...], tuple[Money, ...]]:
    head, unit_re, noun_re = _patterns(w)
    phrases = _op_map(w)
    quantities: list[Quantity] = []
    money: list[Money] = []
    for found in head.finditer(text):
        raw_op = found["sym"] or (found["op"].lower() if found["op"] else "")
        op = phrases.get(raw_op) if raw_op else None
        value = _number(found["num"], w)
        unit = unit_re.match(text, found.end())
        end = unit.end() if unit else found.end()
        written = text[found.start():end].strip()
        sign = found["pre"] or (unit["cur"] if unit and unit["cur"] else "")
        if sign:
            after = noun_re.match(text, end)
            rest = text[after.end():] if after else ""
            fallback = re.match(r"[a-zA-Z]+(?:\s+[a-zA-Z]+)?", rest)
            noun = _count_noun(rest, w) or (_noun(fallback[0], w) if fallback else "")
            money.append(Money(value, sign, noun, written, op))
        elif unit and unit["pct"]:
            quantities.append(Quantity(value, PERCENT, op, written))
        elif unit and unit["area"]:
            quantities.append(Quantity(value, M2, op, written))
        elif unit and unit["ha"]:
            quantities.append(Quantity(value * 10000, M2, op, written))
        elif unit and unit["km"]:
            quantities.append(Quantity(value * 1000, METRES, op, written))
        elif unit and unit["m"]:
            quantities.append(Quantity(value, METRES, op, written))
        elif op is not None:
            quantities.append(Quantity(value, COUNT, op, written))
    return tuple(quantities), tuple(money)


def _decimals(text: str, w: Words) -> tuple[int, int]:
    """The decimals the text asks for, for numbers in general and for hectares (defaults from words.toml)."""
    plain, hectare = w.default_decimals, w.default_hectare_decimals
    names = "|".join(re.escape(item) for item in sorted(w.decimal_words, key=len, reverse=True))
    nums = "|".join(w.number_words)
    pattern = re.compile(rf"\b(?P<n>\d+|{nums}|zero)\s+(?:{names})\b", re.IGNORECASE)
    hec = {stem(item) for item in w.hectare_words}
    for found in pattern.finditer(text):
        raw = found["n"].lower()
        count = 0 if raw == "zero" else (w.number_words.index(raw) + 1 if raw in w.number_words else int(raw))
        before = ordered_stems(text[max(0, found.start() - 60):found.start()])
        if any(item in hec for item in before):
            hectare = count
        else:
            plain = count
    return plain, hectare


def _addresses(extract: Extract, text: str, w: Words) -> tuple[tuple[AddressMention, ...], tuple[str, ...]]:
    """The house numbers written just before a street of the extract, in the same clause, each resolved."""
    folded = fold(text)
    taken: list[tuple[int, int, str]] = []
    for name in sorted(extract.by_street, key=len, reverse=True):
        if not name:
            continue
        pattern = r"(?<![^\W_])" + r"\s+".join(re.escape(item) for item in name.split()) + r"(?![^\W_])"
        for found in re.finditer(pattern, folded):
            if not any(found.start() < end and start < found.end() for start, end, _ in taken):
                taken.append((found.start(), found.end(), name))
    taken.sort()
    reps = sorted({fold(a.street_rep) for rows in extract.by_street.values() for _, a in rows if a.street_rep}
                  | set(w.rep_words), key=len, reverse=True)
    rep_re = "|".join(re.escape(item) for item in reps)
    item = rf"\d+(?:\s*(?:{rep_re})\b)?" if rep_re else r"\d+"
    seps = "|".join(rf"\b{re.escape(s)}\b" if s.isalpha() else re.escape(s) for s in w.number_separators)
    tail = re.compile(rf"(?:{item})(?:\s*(?:{seps})\s*(?:{item}))*\s*$")
    one = re.compile(rf"(?P<n>\d+)(?:\s*(?P<r>{rep_re})\b)?" if rep_re else r"(?P<n>\d+)")
    mentions: list[AddressMention] = []
    streets: list[str] = []
    previous = 0
    for start, end, name in taken:
        segment = folded[previous:start]
        cut = max((segment.rfind(mark) for mark in w.clause_stops), default=-1)
        segment = segment[cut + 1:]
        streets.append(name)
        found = tail.search(segment)
        previous = end
        if not found:
            continue
        for number in one.finditer(found.group()):
            rep = number["r"] if rep_re and number["r"] else None
            hits = tuple((rnb_id, a) for rnb_id, a in extract.by_street[name] if (a.street_number or "").strip() ==
                         number["n"] and (fold(a.street_rep) if a.street_rep else None) == rep)
            street = hits[0][1].street if hits else extract.by_street[name][0][1].street
            label = f"{number['n']}{' ' + rep.upper() if rep else ''} {street}"
            mention = AddressMention(number["n"], rep, street, label, hits)
            if all((m.number, m.rep, m.street) != (mention.number, mention.rep, mention.street) for m in mentions):
                mentions.append(mention)
    return tuple(mentions), tuple(dict.fromkeys(streets))


def mentions(extract: Extract, text: str) -> Mentions:
    """Everything `text` mentions of the extract (see the module docstring)."""
    w = words()
    quantities, money = _quantities(text, w)
    plain, hectare = _decimals(text, w)
    epsg = _EPSG.search(text)
    addresses, streets = _addresses(extract, text, w)
    strict, plain_fields = _fields(extract, text)
    return Mentions(_ids_in(text, extract.by_id.keys()), _ids_in(text, extract.plot_ids), addresses, streets,
                    _list_fields(text, w), _sources_in(extract, text), quantities, money,
                    int(epsg[1]) if epsg else None, plain, hectare, strict, plain_fields)
