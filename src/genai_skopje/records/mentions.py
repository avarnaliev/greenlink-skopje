"""What a question about record tables mentions (1.12.2026, experiment): the tables, the fields, the values of the
fields, a prefix of a text field, a rule of the reading documents, and which kinds of facts each part asks for. All of it
is read at answer time from the question and the files: no name, value or rule of any particular data is in the code.
The words that say what a part asks are the setting family_records_words (\"kind:word\", single words)."""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from genai_skopje.records.load import Doc, Files, Table

_TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+|[^\w\s]")
_DASHES = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2019": "'", "\u2018": "'"})
_LETTER = re.compile(r"[^\W\d_]")
_DIGIT = re.compile(r"\d")
_QUOTED = re.compile(r"[\"\u201c]([^\"\u201d]{1,120})[\"\u201d]")
# A band of a measure: \"2 to 4m\", \"1-3 ft (Width)\", \"Up to 2m\", \"Over 9m\" (a note in brackets may follow).
_NUM = r"(\d+(?:\.\d+)?)"
_BAND = re.compile(rf"^\s*(?:{_NUM}\s*(?:to|-)\s*{_NUM}|(up to|under|below|less than)\s*{_NUM}|"
                   rf"(over|above|more than)\s*{_NUM})\s*([^\W\d_]*)\s*(?:\([^)]*\))?\s*$", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
# A rule may run over a semicolon, so a sentence of a rule ends only at a full stop, \"!\", \"?\" or a line break.
_RULE_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_NAME_WORDS = r"[\w-]+(?:\s+[\w-]+){0,4}"
_ARTICLES = ("the", "a", "an")
# What an operator of a rule is followed by: one or more quoted strings, a number, or two numbers.
_VALUE_KINDS = {"eq": "any", "ne": "any", "in": "list", "notin": "list", "lt": "number", "le": "number",
                "gt": "number", "ge": "number", "between": "range", "notbetween": "range"}
_OPPOSITE = {"eq": "ne", "ne": "eq", "in": "notin", "notin": "in", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le",
             "between": "notbetween", "notbetween": "between"}
_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_QUOTE_AT = re.compile(r"\s*(?:\"([^\"]*)\"|“([^”]*)”)")
_LIST_SEP = re.compile(r"\s*(?:,\s*(?:(?:or|and)\b\s*)?|(?:or|and)\b\s*)", re.IGNORECASE)
_NUMBER_AT = re.compile(rf"\s*({_NUMBER})")
_RANGE_AT = re.compile(rf"\s*({_NUMBER})\s*(?:and|to)\s+({_NUMBER})", re.IGNORECASE)

KINDS_ORDER = ("rule", "fold", "cross", "value", "missing", "distinct", "rows", "bands", "fields", "profile", "docs")
NUMBER_LINKS = ("code", "value", "class", "of", "=", "equal to")


@dataclass(frozen=True)
class ReadLimits:
    """The sizes of what the reader takes as a mention (settings family_records_min_*_chars and
    family_records_prefix_window_chars): the shortest value of a field a question may name, the shortest code-like value,
    the field name length above which its plural is read, and the characters after a prefix looked at for a space word."""
    min_value_chars: int = 2
    min_code_chars: int = 4
    min_stem_chars: int = 4
    prefix_window_chars: int = 40


def words_of(setting: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """The words of each kind from the entries \"kind:word\" (an entry without a colon is left out)."""
    found: dict[str, list[str]] = {}
    for entry in setting:
        kind, sep, phrase = entry.partition(":")
        if sep and phrase.strip():
            found.setdefault(kind.strip(), []).append(phrase.strip().lower())
    return {kind: tuple(items) for kind, items in found.items()}


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.translate(_DASHES))


def _find(haystack: Sequence[str], needle: Sequence[str]) -> list[int]:
    size = len(needle)
    if not size:
        return []
    return [index for index in range(len(haystack) - size + 1) if list(haystack[index:index + size]) == list(needle)]


def _base(word: str) -> str:
    """The simple base form of a word: lower case, and a plural \"-s\" cut from a word of more than 3 letters that does
    not end in \"ss\", \"us\" or \"is\"."""
    low = word.lower()
    return low[:-1] if len(low) > 3 and low.endswith("s") and not low.endswith(("ss", "us", "is")) else low


def _bases_of(text: str) -> list[str]:
    return [_base(item) for item in tokens(text)]


def has_phrase(text: str, phrases: Sequence[str]) -> bool:
    """True when one of the phrases is in the text as whole tokens, in their simple base form (so \"column\" is also
    \"columns\"), ignoring case."""
    low = _bases_of(text)
    return any(_find(low, _bases_of(phrase)) for phrase in phrases)


@dataclass(frozen=True)
class Band:
    label: str
    lower: float
    upper: float | None
    unit: str


def band_of(value: object) -> Band | None:
    if not isinstance(value, str):
        return None
    match = _BAND.match(value.translate(_DASHES))
    if match is None:
        return None
    first, second, below, below_value, above, above_value, unit = match.groups()
    if first is not None:
        return Band(value, float(first), float(second), unit or "")
    if below is not None:
        return Band(value, 0.0, float(below_value), unit or "")
    return Band(value, float(above_value), None, unit or "")


@dataclass(frozen=True)
class Cond:
    """A condition on a field of a table: op is eq, ne, in, notin, prefix, fold (equal ignoring case and spaces),
    null (no value), blank (no value or only spaces), nonblank, or a numeric compare lt, le, gt, ge, between and
    notbetween (between holds its two edges; a value that is not a number, a bool or None never passes)."""
    table: str
    field: str
    op: str
    values: tuple[object, ...] = ()

    def test(self, record: Mapping[str, object]) -> bool:
        value = record.get(self.field)
        if self.op == "eq":
            return value in self.values and value is not None and _same_type(value, self.values)
        if self.op == "ne":
            return value not in self.values
        if self.op == "in":
            return value is not None and value in self.values
        if self.op == "notin":
            return value not in self.values
        if self.op == "prefix":
            return isinstance(value, str) and any(value.startswith(str(item)) for item in self.values)
        if self.op == "fold":
            return isinstance(value, str) and fold(value) in {fold(str(item)) for item in self.values}
        if self.op == "null":
            return value is None
        if self.op == "blank":
            return value is None or (isinstance(value, str) and not value.strip())
        if self.op == "nonblank":
            return value is not None and not (isinstance(value, str) and not value.strip())
        return self._compare(value)

    def _compare(self, value: object) -> bool:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        edges = [item for item in self.values if isinstance(item, (int, float)) and not isinstance(item, bool)]
        if self.op in ("between", "notbetween"):
            return len(edges) >= 2 and (edges[0] <= value <= edges[1]) == (self.op == "between")
        if not edges:
            return False
        return {"lt": value < edges[0], "le": value <= edges[0], "gt": value > edges[0],
                "ge": value >= edges[0]}.get(self.op, False)

    def text(self) -> str:
        shown = ", ".join(_show(item) for item in self.values)
        pair = " and ".join(_show(item) for item in self.values)
        return {"eq": f"{self.field} = {shown}", "ne": f"{self.field} not {shown}", "in": f"{self.field} in {shown}",
                "notin": f"{self.field} not in {shown}", "prefix": f"{self.field} starting with {shown}",
                "fold": f"{self.field} = {shown} regardless of upper/lower case and spaces",
                "null": f"{self.field} null (no value)", "blank": f"{self.field} blank or null",
                "nonblank": f"{self.field} not blank", "lt": f"{self.field} < {shown}",
                "le": f"{self.field} at most {shown}", "gt": f"{self.field} > {shown}",
                "ge": f"{self.field} at least {shown}", "between": f"{self.field} between {pair}",
                "notbetween": f"{self.field} not between {pair}"}.get(self.op, self.field)


def _operator_patterns(entries: Sequence[str]) -> list[tuple[str, re.Pattern]]:
    """The operators of the entries \"op:phrase\", the longest phrase first, each as a pattern that matches the phrase
    right at a position (an entry with an unknown op or an empty phrase is left out)."""
    found: list[tuple[int, str, re.Pattern]] = []
    for entry in entries:
        op, sep, phrase = entry.partition(":")
        words = phrase.split()
        if not sep or op.strip() not in _VALUE_KINDS or not words:
            continue
        lead = r"\s+" if re.match(r"\w", words[0]) else r"\s*"
        tail = r"(?!\w)" if re.search(r"\w$", words[-1]) else ""
        pattern = re.compile(lead + r"\s+".join(re.escape(word) for word in words) + tail, re.IGNORECASE)
        found.append((len(" ".join(words)), op.strip(), pattern))
    found.sort(key=lambda item: -item[0])
    return [(op, pattern) for _, op, pattern in found]


def _number_of(text: str) -> int | float:
    return float(text) if "." in text else int(text)


def _values(kind: str, sentence: str, start: int) -> tuple[tuple[object, ...], int] | None:
    """The values that follow an operator at `start`: quoted strings joined by a comma, \"or\" or \"and\" (kind list or
    any), a number (number or any) or two numbers (range); the values and where they end, or None."""
    if kind in ("any", "list"):
        values: list[object] = []
        end = start
        matched = _QUOTE_AT.match(sentence, start)
        while matched is not None:
            values.append(matched[1] if matched[1] is not None else matched[2])
            end = matched.end()
            sep = _LIST_SEP.match(sentence, end)
            matched = _QUOTE_AT.match(sentence, sep.end()) if sep is not None else None
        if values:
            return tuple(values), end
    if kind in ("number", "any"):
        number = _NUMBER_AT.match(sentence, start)
        if number is not None:
            return (_number_of(number[1]),), number.end()
    if kind == "range":
        pair = _RANGE_AT.match(sentence, start)
        if pair is not None:
            return (_number_of(pair[1]), _number_of(pair[2])), pair.end()
    return None


def _same_type(value: object, values: Sequence[object]) -> bool:
    return any(type(value) is type(item) or (isinstance(value, (int, float)) and isinstance(item, (int, float))
                                             and not isinstance(value, bool)) for item in values)


def _show(value: object) -> str:
    return f'"{value}"' if isinstance(value, str) else str(value)


def fold(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True)
class Rule:
    name: str
    conds: tuple[Cond, ...]
    doc: str
    line: int
    sentence: str
    word: str = "rule"


@dataclass
class Part:
    text: str
    tables: list[str] = field(default_factory=list)
    fields: list[tuple[str, str]] = field(default_factory=list)
    conds: list[Cond] = field(default_factory=list)
    carried: list[Cond] = field(default_factory=list)
    rule: Rule | None = None
    kinds: list[str] = field(default_factory=list)
    # The text and the fields of the parts before it, for a part that refers back (\"those\", \"the bands named before\").
    prev: str = ""
    prev_fields: list[tuple[str, str]] = field(default_factory=list)


class Profile:
    """The values of the fields of a table, counted once: distinct values, types, bands."""

    def __init__(self, table: Table, max_categories: int) -> None:
        self.table = table
        self.counts: dict[str, Counter] = {name: Counter() for name in table.fields}
        for record in table.records:
            for name in table.fields:
                value = record.get(name)
                self.counts[name][value if not isinstance(value, (dict, list)) else repr(value)] += 1
        self.max_categories = max_categories
        self._bands: dict[str, list[Band] | None] = {}

    def text_values(self, name: str) -> list[str]:
        return [value for value in self.counts.get(name, {}) if isinstance(value, str)]

    def numeric(self, name: str) -> bool:
        values = [value for value in self.counts.get(name, {}) if value is not None]
        return bool(values) and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values)

    def bands(self, name: str) -> list[Band] | None:
        """The bands of a field whose every text value is a band, in order of their lower edge; None otherwise."""
        if name in self._bands:
            return self._bands[name]
        values = [value for value in self.counts.get(name, {}) if value is not None]
        found = [band_of(value) for value in values]
        result = None if not values or any(item is None for item in found) else sorted(
            (item for item in found if item is not None), key=lambda item: (item.lower, item.upper or 1e300))
        self._bands[name] = result
        return result

    def categorical(self, name: str) -> bool:
        return len(self.counts.get(name, {})) <= self.max_categories


def _value_forms(value: str, min_chars: int) -> list[tuple[list[str], bool]]:
    """The token forms of a text value to look for, with whether case must match: the value itself (any case when it
    has two words or more), and the words before a note in brackets (\"Fair (some note)\" -> \"Fair\")."""
    forms: list[tuple[list[str], bool]] = []
    whole = tokens(value)
    words = [item for item in whole if _LETTER.search(item)]
    if whole:
        forms.append((whole, len(words) < 2))
    head = value.split(" (", 1)[0].strip()
    if head != value.strip() and len(head) >= min_chars and (_LETTER.search(head) or _DIGIT.search(head)):
        forms.append((tokens(head), True))
    return forms


class Reader:
    """Reads the mentions of a question in its files."""

    def __init__(self, files: Files, words: Mapping[str, Sequence[str]], max_categories: int,
                 prefix_links: Sequence[str] = ("with",), rule_words: Sequence[str] = (),
                 rule_operators: Sequence[str] = (), rule_negations: Sequence[str] = (),
                 limits: ReadLimits = ReadLimits(), number_links: Sequence[str] = NUMBER_LINKS) -> None:
        self.files, self.words, self.prefix_links = files, words, tuple(prefix_links)
        self.limits, self.number_links = limits, tuple(number_links)
        self.rule_words = tuple(item.lower() for item in rule_words if item.strip())
        self.rule_negations = {item.lower() for item in rule_negations}
        self.rule_operators = _operator_patterns(rule_operators)
        self.profiles = {table.name: Profile(table, max_categories) for table in files.tables}
        self.rules = self._rules()

    # ----- tables, fields
    def tables_in(self, text: str) -> list[str]:
        found = tokens(text)
        return [table.name for table in self.files.tables if _find(found, tokens(table.name))]

    def fields_in(self, text: str, tables: Sequence[str]) -> list[tuple[str, str]]:
        low = [item.lower() for item in tokens(text)]
        found: list[tuple[str, str]] = []
        for name in tables:
            for item in self.files.table(name).fields:
                if item.startswith("_"):
                    continue
                forms = {item.lower(), item.lower().replace("_", " ")}
                if any(_find(low, tokens(form)) for form in forms) or (
                        len(item) > self.limits.min_stem_chars and _find(low, [item.lower() + "s"])):
                    found.append((name, item))
        return found

    # ----- rules of the documents
    def _rules(self) -> list[Rule]:
        fields = sorted({item for table in self.files.tables for item in table.fields if item}, key=lambda item: -len(item))
        pattern = re.compile(rf"(?<!\w)(?:{'|'.join(re.escape(item) for item in fields)})(?!\w)") if fields else None
        found: list[Rule] = []
        for doc in self.files.docs:
            for number, line in enumerate(doc.lines, start=1):
                for sentence in _RULE_SENTENCE.split(line):
                    rule = self._rule(sentence.strip(), pattern, doc, number)
                    if rule is not None:
                        found.append(rule)
        return found

    def _rule_name(self, sentence: str) -> tuple[str, str] | None:
        """The name of a rule a sentence states and the rule word the document used: one to five words before a rule
        word, at the start of the sentence or after an article, or the words after a rule word that starts the sentence
        with \"of\" or \"for\"."""
        if not self.rule_words:
            return None
        rule_word = "|".join(re.escape(item) for item in self.rule_words)
        for form in (rf"^(?P<word>{rule_word})\s+(?:of|for)\s+(?P<name>{_NAME_WORDS})\s*[:,]",
                     rf"\b(?:the|a|an)\s+(?P<name>{_NAME_WORDS}?)\s+(?P<word>{rule_word})\b",
                     rf"^(?P<name>{_NAME_WORDS}?)\s+(?P<word>{rule_word})\b"):
            match = re.search(form, sentence, re.IGNORECASE)
            if match is not None:
                words = match["name"].split()
                while words and words[0].lower() in _ARTICLES:
                    words = words[1:]
                if words:
                    return " ".join(words), match["word"].lower()
        return None

    def _rule(self, sentence: str, pattern: re.Pattern | None, doc: Doc, number: int) -> Rule | None:
        named = self._rule_name(sentence)
        if named is None or pattern is None:
            return None
        name, word = named
        found: list[tuple[str, str, tuple[object, ...]]] = []
        taken = 0
        for match in pattern.finditer(sentence):
            if match.start() < taken:
                continue
            read = self._operation(sentence, match.end())
            if read is None:
                continue
            op, values, taken = read
            near = [item.lower() for item in tokens(sentence[:match.start()])[-2:]]
            if self.rule_negations & set(near):
                op = _OPPOSITE[op]
            found.append((match[0], op, values))
        if not found:
            return None
        # All conditions of a rule are on one table: the first table that holds the field of the first condition.
        table = next(item for item in self.files.tables if found[0][0] in item.fields)
        conds = tuple(Cond(table.name, item, op, values) for item, op, values in found if item in table.fields)
        return Rule(name, conds, doc.name, number, sentence, word)

    def _operation(self, sentence: str, start: int) -> tuple[str, tuple[object, ...], int] | None:
        """The operator that follows a field at `start` (the longest phrase wins) with its values: the operator, the
        values and where they end; the next phrase is tried when the values of a longer one do not read."""
        for op, pattern in self.rule_operators:
            matched = pattern.match(sentence, start)
            if matched is None:
                continue
            read = _values(_VALUE_KINDS[op], sentence, matched.end())
            if read is None:
                continue
            values, end = read
            many = op in ("eq", "ne") and len(values) > 1 and isinstance(values[0], str)
            return ({"eq": "in", "ne": "notin"}[op] if many else op), values, end
        return None

    def is_diameter(self, table: str, item: str) -> bool:
        """True when the field is a diameter by its own name, by a band label that names a diameter, or by a sentence of
        the documents or of the metadata that holds the field's name and a word for a diameter."""
        diameter = {word.lower() for word in self.words.get("diameter", ())}
        found = self.files.table(table)
        if not diameter or found is None:
            return False
        if {word.lower() for word in tokens(item.replace("_", " "))} & diameter:
            return True
        if any({word.lower() for word in tokens(label)} & diameter for label in self.profiles[table].counts[item]
               if isinstance(label, str)):
            return True
        name = [word.lower() for word in tokens(item.replace("_", " "))]
        texts = [line for doc in self.files.docs for line in doc.lines]
        texts += [value for meta in self.files.metas_of(found) for _, value in meta.entries if isinstance(value, str)]
        return any(_find(low, name) and set(low) & diameter
                   for text in texts for sentence in split_sentences(text)
                   for low in [[word.lower() for word in tokens(sentence)]])

    def rule_in(self, text: str) -> Rule | None:
        low = [item.lower() for item in tokens(text)]
        return next((rule for rule in self.rules if _find(low, [item.lower() for item in tokens(rule.name)])), None)

    # ----- values
    def values_in(self, text: str, tables: Sequence[str], skip: Sequence[str] = ()) -> list[Cond]:
        """The conditions the text names: quoted values, values of text fields, a code-like value of any text field, a
        number after the name of a numeric field, and a prefix after the words of kind \"prefix\"."""
        for phrase in skip:
            text = re.sub(re.escape(phrase), " ", text, flags=re.IGNORECASE)
        raw = tokens(text)
        low = [item.lower() for item in raw]
        found: list[Cond] = []
        taken: set[tuple[int, int]] = set()
        candidates: list[tuple[int, int, Cond]] = []
        for name in tables:
            profile = self.profiles[name]
            for item in profile.table.fields:
                if item.startswith("_"):
                    continue
                values = profile.text_values(item)
                if not profile.categorical(item):
                    for value in values:
                        if (len(value) >= self.limits.min_code_chars and _LETTER.search(value) and _DIGIT.search(value)
                                and re.search(rf"(?<![\w.+-]){re.escape(value)}(?![\w+])", text)):
                            candidates.append((0, len(tokens(value)), Cond(name, item, "eq", (value,))))
                    continue
                for value in values:
                    if len(value.strip()) < self.limits.min_value_chars or not (
                            _LETTER.search(value) or _DIGIT.search(value)):
                        continue
                    for form, exact in _value_forms(value, self.limits.min_value_chars):
                        hay = raw if exact else low
                        needle = form if exact else [token.lower() for token in form]
                        if not any(_LETTER.search(token) for token in form) and not profile.bands(item):
                            continue
                        for start in _find(hay, needle):
                            candidates.append((start, len(form), Cond(name, item, "eq", (value,))))
        # The longest mention first; a shorter one inside it is not a mention of its own. The same words naming values
        # of several fields name the field where that value is held by the largest number of records.
        weights: Counter = Counter()
        for start, size, cond in candidates:
            weights[(start, size, cond.table, cond.field)] += self.profiles[cond.table].counts[cond.field].get(
                cond.values[0], 0)
        fields_of: dict[tuple[int, int], tuple[str, str]] = {}
        for (start, size, table, item), weight in sorted(weights.items(), key=lambda pair: -pair[1]):
            fields_of.setdefault((start, size), (table, item))
        candidates = [(start, size, cond) for start, size, cond in candidates
                      if fields_of.get((start, size)) == (cond.table, cond.field)]
        placed: list[tuple[int, Cond]] = []
        for start, size, cond in sorted(candidates, key=lambda item: (-item[1], item[0])):
            span = set(range(start, start + size))
            if any(span & set(range(a, b)) for a, b in taken if (a, b) != (start, start + size)):
                continue
            taken.add((start, start + size))
            if cond not in found:
                found.append(cond)
                placed.append((start, cond))
        # Preserve the order in which values appear in the part.
        found = [cond for _, cond in sorted(placed, key=lambda item: item[0])]
        found.extend(self._numbers(text, tables))
        found.extend(self._prefixes(text, tables))
        for quoted in _QUOTED.findall(text):
            for name in tables:
                for item in self.profiles[name].table.fields:
                    if quoted in self.profiles[name].counts[item]:
                        cond = Cond(name, item, "eq", (quoted,))
                        if cond not in found:
                            found.append(cond)
        return _merge(found)

    def _numbers(self, text: str, tables: Sequence[str]) -> list[Cond]:
        found: list[Cond] = []
        links = f"(?:{'|'.join(re.escape(item) for item in self.number_links)})?" if self.number_links else ""
        for name in tables:
            profile = self.profiles[name]
            for item in profile.table.fields:
                if item.startswith("_") or not profile.numeric(item):
                    continue
                pattern = rf"\b{re.escape(item)}\s+{links}\s*(-?\d+(?:\.\d+)?)\b"
                for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                    number = float(match[1])
                    value = int(number) if number.is_integer() else number
                    if value in profile.counts[item]:
                        found.append(Cond(name, item, "eq", (value,)))
        return found

    def _prefixes(self, text: str, tables: Sequence[str]) -> list[Cond]:
        found: list[Cond] = []
        # The verb, at most one link word, then the prefix.
        link = (f"(?:(?:{'|'.join(re.escape(item) for item in self.prefix_links)})\\s+)?"
                if self.prefix_links else "")
        for phrase in self.words.get("prefix", ()):
            for match in re.finditer(rf"\b{re.escape(phrase)}\b\s+{link}([\"']?)([^\s\"',.;?]+)", text,
                                     flags=re.IGNORECASE):
                quoted, prefix = match[1], match[2]
                if not quoted and not (prefix[0].isupper() or prefix[0].isdigit()):
                    continue
                rest = text[match.end():]
                if has_phrase(rest[:self.limits.prefix_window_chars],self.words.get("space", ())):
                    prefix += " "
                named = [item for item in self.fields_in(text[:match.start()], tables)]
                best: tuple[int, Cond] | None = None
                for name in tables:
                    for item in self.profiles[name].table.fields:
                        if named and (name, item) not in named:
                            continue
                        hits = sum(count for value, count in self.profiles[name].counts[item].items()
                                   if isinstance(value, str) and value.startswith(prefix))
                        if hits and (best is None or hits > best[0]):
                            best = (hits, Cond(name, item, "prefix", (prefix,)))
                if best is not None:
                    found.append(best[1])
        return found


def _merge(conds: Sequence[Cond]) -> list[Cond]:
    """One condition per field: the values named for the same field of a table are kept as separate conditions only
    when they are different values (each is counted on its own)."""
    found: list[Cond] = []
    for cond in conds:
        if cond not in found:
            found.append(cond)
    return found


def split_sentences(text: str) -> list[str]:
    return [item.strip() for item in _SENTENCE.split(text) if item.strip()]
