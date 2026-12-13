"""What a question (or a part of it) mentions of a design: the variables of the catalogue, conditions and comparators on
them, one variable at two values, worksheet rows, cells and ranges, expressions the question defines or states, a
tolerance and the decimals asked. Nothing here knows any variable name or value: the names come from the catalogue.

THE DATA THE FACT FUNCTIONS USE (documented for every kind; all are frozen dataclasses of `Mentions`):

- `Mentions.variables`: catalogue names in order of first mention, found by the name as a whole token (case-sensitive
  for names of up to three characters, else any case) or by the words of the catalogue description (case-insensitive,
  hyphen, underscore or space between the words, an optional plural s; a description shared by two variables is
  not used). Every name is a key of `catalogue.by_name`.
- `Mentions.conditions`: `Condition(variable, "=", value, text)` for `NAME = number` (also "NAME equals number", "set
  to", "fixed at", "at"), `text` is the number as written. `Mentions.comparators`: the same with `op` in
  "<", "<=", ">", ">=" for the symbols and the words of words.toml ("at most", "no more than", "below", ...).
- `Mentions.pairs`: `TwoValues(variable, first, second, first_text, second_text)`, one variable at two values: from
  "F from a to b", "F = a versus b", or two conditions on the same variable (the order they are written in). The
  conditions of a variable that is in a pair are not fixed: `Mentions.fixed()` gives the other conditions.
- `Mentions.rows`: worksheet row numbers ("row 14", "rows 14 and 17", "rows 14 to 17" as a range), in order, no repeats.
- `Mentions.cells`: cell references such as "B3" that are not variable names; `Mentions.ranges`: `CellRange(text,
  first_column, first_row, last_column, last_row)` for "B3:H40" and for whole columns "M:N" (rows None); columns
  are numbers from 1. `Mentions.sheets`: names of the workbook sheets the part names ("sheet NAME", "NAME sheet").
- `Mentions.definitions`: `Definition(name, expression)` for a score defined in the question, `Q = (R1 + 3·R2) / 4`:
  the left side is not a variable and the right side is an expression of variables. `Mentions.identities`:
  `Identity(variable, expression)` for `A = B + 3 × C`: the left side is a variable and the right side has variables.
  `Mentions.weighted`: `Weighted(symbol, first, second)` for `aR1 + (1 − a)R2` (the weight symbol and its
  complement; `first` carries the weight).
- An `Expression` has `source` (as written), `text` (a string for `genai_skopje.tables.expr.evaluate`, where the i-th
  variable of `variables` is the name `x{i}`) and `variables` (catalogue names). `Expression.value(lookup)` evaluates
  it with `lookup(name) -> float | None` (a function of a catalogue name) and gives None when a value is missing or
  the arithmetic fails. Units in the question are not parsed; "·", "×", "−" and "÷" are normalised first.
- `Mentions.tolerance` (a float) and `tolerance_text` (as written, e.g. "1e-6"); `Mentions.decimals` (int) as asked
  ("four decimals", "3 decimal places").
- `Mentions.spans`: the variables of "F1 to F4" in catalogue order; `Mentions.all_features` / `all_targets`: the part
  says every / all features / targets; `Mentions.excluded`: variables written after "except", "other than", ...
  Together they give "every feature except F2" = all Feature variables minus `excluded`.

A part uses its own mentions first and those of the question when it has none (`inherit`).
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace

from genai_skopje.designs.load import Catalogue, Design
from genai_skopje.designs.words import Words
from genai_skopje.tables.expr import ExprError, evaluate, names_in

_UNICODE = str.maketrans({"−": "-", "–": "-", "—": "-", "‑": "-", "×": "*", "·": "*", "⋅": "*", "∙": "*", "÷": "/",
                          "≤": "<=", "≥": ">=", "“": '"', "”": '"', "’": "'", "‘": "'"})
_NUMBER = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_NAME = re.compile(r"[A-Za-z_]\w*")
_FUNCTIONS = ("round", "abs", "min", "max")
_OPERATORS = {"<=": "<=", ">=": ">=", "=<": "<=", "=>": ">=", "==": "=", "<": "<", ">": ">", "=": "="}
_MIN_DESCRIPTION_LETTERS = 3
_MIN_DISTINCTIVE = 4
_SHORT_NAME = 3
_WINDOW = 90


def normalise(text: str) -> str:
    """The text with the Unicode minus, dots, times, division, less-or-equal and greater-or-equal as ASCII, and an
    "x" between two operands as a times sign."""
    return re.sub(r"(?<=[\w)])\s+[xX]\s+(?=[\w(])", " * ", text.translate(_UNICODE))


# ----------------------------------------------------------------------------------------------- cue words


def stem(word: str) -> str:
    """A word in lower case with a plural ending cut (not from a word of up to four letters)."""
    word = word.lower()
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def stems_of(text: str) -> frozenset[str]:
    return frozenset(stem(item) for item in re.findall(r"[^\W_]+", text.lower()))


def cue(text: str, found: frozenset[str], words: Sequence[str]) -> bool:
    """Whether the text has one of the words (by stem) or phrases (as written, any case, whole words); a word ending in
    "*" is a prefix that any word of the text may start with."""
    lowered = " ".join(re.findall(r"[^\W_]+", text.lower()))
    for word in words:
        if " " in word:
            if re.search(r"(?<!\w)" + re.escape(word.lower()) + r"(?!\w)", lowered):
                return True
        elif word.endswith("*"):
            if any(item.startswith(word[:-1]) for item in found):
                return True
        elif stem(word) in found:
            return True
    return False


# ----------------------------------------------------------------------------------------------- the data


@dataclass(frozen=True)
class Expression:
    source: str
    text: str
    variables: tuple[str, ...]

    def value(self, lookup: Callable[[str], float | None]) -> float | None:
        values = {}
        for number, name in enumerate(self.variables):
            found = lookup(name)
            if found is None:
                return None
            values[f"x{number}"] = found
        try:
            return evaluate(self.text, values)
        except ExprError:
            return None



@dataclass(frozen=True)
class Condition:
    variable: str
    op: str
    value: float
    text: str


@dataclass(frozen=True)
class TwoValues:
    variable: str
    first: float
    second: float
    first_text: str
    second_text: str


@dataclass(frozen=True)
class Definition:
    name: str
    expression: Expression


@dataclass(frozen=True)
class Identity:
    variable: str
    expression: Expression


@dataclass(frozen=True)
class Weighted:
    symbol: str
    first: str
    second: str


@dataclass(frozen=True)
class CellRange:
    text: str
    first_column: int
    first_row: int | None
    last_column: int
    last_row: int | None


@dataclass(frozen=True)
class Mentions:
    variables: tuple[str, ...] = ()
    conditions: tuple[Condition, ...] = ()
    comparators: tuple[Condition, ...] = ()
    pairs: tuple[TwoValues, ...] = ()
    rows: tuple[int, ...] = ()
    cells: tuple[str, ...] = ()
    ranges: tuple[CellRange, ...] = ()
    sheets: tuple[str, ...] = ()
    definitions: tuple[Definition, ...] = ()
    identities: tuple[Identity, ...] = ()
    weighted: tuple[Weighted, ...] = ()
    spans: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    all_features: bool = False
    all_targets: bool = False
    tolerance: float | None = None
    tolerance_text: str = ""
    decimals: int | None = None

    def fixed(self) -> tuple[Condition, ...]:
        """The conditions on variables that are not at two values."""
        varied = {item.variable for item in self.pairs}
        return tuple(item for item in self.conditions if item.variable not in varied)

    @property
    def empty(self) -> bool:
        return all(_blank(getattr(self, item.name)) for item in fields(self) if item.name != "decimals")


def _blank(value: object) -> bool:
    return value is None or value is False or value == () or value == ""


def inherit(own: Mentions, whole: Mentions) -> Mentions:
    """`own` where it has something, else the question's mentions, field by field."""
    return replace(own, **{item.name: getattr(whole, item.name) for item in fields(own)
                           if _blank(getattr(own, item.name))})


# ----------------------------------------------------------------------------------------------- variables


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    name: str


def _name_pattern(name: str) -> re.Pattern:
    flags = 0 if len(name) <= _SHORT_NAME else re.IGNORECASE
    return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", flags)


def _description_pattern(description: str, words_max: int) -> re.Pattern | None:
    parts = re.findall(r"[A-Za-z0-9]+", description)
    if not parts or len(parts) > words_max or len("".join(parts)) < _MIN_DESCRIPTION_LETTERS:
        return None
    body = r"[\s_-]+".join(re.escape(item) for item in parts)
    return re.compile(r"(?<![A-Za-z0-9])" + body + r"s?(?![A-Za-z0-9])", re.IGNORECASE)


def variable_spans(catalogue: Catalogue, text: str, w: Words) -> list[_Span]:
    """Where the text names a variable of the catalogue, by name, by its description or by one word of it that no other
    description has, left to right; of two places that overlap the longer one stays."""
    found: list[_Span] = []
    by_description: dict[str, list[str]] = {}
    for item in catalogue.variables:
        for match in _name_pattern(item.name).finditer(text):
            found.append(_Span(match.start(), match.end(), item.name))
        key = " ".join(re.findall(r"[a-z0-9]+", item.description.lower()))
        if key:
            by_description.setdefault(key, []).append(item.name)
    for key, names in by_description.items():
        if len(set(names)) != 1:
            continue
        pattern = _description_pattern(key, w.description_max_words)
        if pattern is None or key == names[0].lower():
            continue
        for match in pattern.finditer(text):
            found.append(_Span(match.start(), match.end(), names[0]))
    stops = set(w.guide_stop_words)
    owners: dict[str, set[str]] = {}
    for item in catalogue.variables:
        for word in set(re.findall(r"[a-z]+", item.description.lower())):
            if len(word) >= _MIN_DISTINCTIVE and word not in stops:
                owners.setdefault(word, set()).add(item.name)
    for word, names in owners.items():
        # A word of one description only names that variable; a word two descriptions share names none.
        if len(names) == 1:
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(word) + r"s?(?![A-Za-z0-9])", re.IGNORECASE)
            found.extend(_Span(match.start(), match.end(), next(iter(names))) for match in pattern.finditer(text))
    found.sort(key=lambda item: (item.start, -(item.end - item.start)))
    kept: list[_Span] = []
    for item in found:
        if kept and item.start < kept[-1].end:
            continue
        kept.append(item)
    return kept


def _number(text: str) -> float:
    return float(text)


def _phrases(items: Sequence[str]) -> str:
    return "|".join(re.escape(item) for item in sorted(items, key=len, reverse=True))


def _comparison(tail: str, w: Words, ops: re.Pattern, phrase_ops: Mapping[str, str], phrases: re.Pattern
                ) -> tuple[str, str] | None:
    """(operator, number text) right after a variable, or None."""
    guard = r"(?!\s*[*/+^(]|\s*-\s*[\w(]|\d|\.\d)"
    match = re.match(rf"\s*({ops.pattern})\s*({_NUMBER}){guard}", tail)
    if match:
        return _OPERATORS[match[1]], match[2]
    match = re.match(rf"\s*(?:(?:is|be|are|stays?|remains?|stay|must be|should be)\s+)?({phrases.pattern})\s+({_NUMBER}){guard}",
                     tail, re.IGNORECASE)
    if match:
        return phrase_ops[" ".join(match[1].lower().split())], match[2]
    return None


def _tokens(text: str, variables: Mapping[str, str]) -> list[tuple[str, str]] | None:
    """The tokens of an expression at the start of `text` (numbers, variables, + - * / ( ) and round, abs, min, max)
    up to the first word that is none of them; a word or number right after another operand is a product."""
    out: list[tuple[str, str]] = []
    position, depth = 0, 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        number = re.match(r"\d+(?:\.\d+)?", text[position:])
        if number:
            out.append(("num", number[0]))
            position += number.end()
            continue
        name = _NAME.match(text[position:])
        if name:
            word = name[0]
            if word in variables:
                out.append(("var", word))
            elif word in _FUNCTIONS and text[position + name.end():].lstrip().startswith("("):
                out.append(("func", word))
            else:
                break
            position += name.end()
            continue
        char = text[position]
        if char in "+-*/":
            out.append(("op", char))
        elif char == "(":
            depth += 1
            out.append(("(", char))
        elif char == ")":
            if depth == 0:
                break
            depth -= 1
            out.append((")", char))
        elif char == "," and depth > 0:
            out.append((",", char))
        else:
            break
        position += 1
    while True:
        while out and out[-1][0] in ("op", "(", "func", ","):
            out.pop()
            if out and out[-1][0] == "func":
                out.pop()
        if sum(kind == "(" for kind, _ in out) <= sum(kind == ")" for kind, _ in out):
            break
        # unbalanced: cut back to the last position where the brackets balance
        depth, best = 0, 0
        for number, (kind, _) in enumerate(out, 1):
            depth += (kind == "(") - (kind == ")")
            if depth == 0:
                best = number
        out = out[:best]
    return out or None


def _expression(tokens: list[tuple[str, str]], variables: Mapping[str, str]) -> Expression | None:
    names: list[str] = []
    parts: list[str] = []
    previous = ""
    for kind, text in tokens:
        operand = kind in ("num", "var", "(", "func")
        if previous in ("num", "var", ")") and operand and kind != ")":
            parts.append("*")
        if kind == "var":
            if text not in names:
                names.append(text)
            parts.append(f"x{names.index(text)}")
        else:
            parts.append(text)
        previous = kind
    if not names:
        return None
    text = "".join(parts)
    try:
        names_in(text)
    except ExprError:
        return None
    return Expression(" ".join("".join(item for _, item in tokens).split()), text, tuple(variables[item] for item in names))


def _expressions(text: str, variables: Mapping[str, str], spans: list[_Span]
                 ) -> tuple[list[Definition], list[Identity]]:
    definitions: list[Definition] = []
    identities: list[Identity] = []
    for match in re.finditer(r"(?<![<>=!])=(?!=)", text):
        left = re.search(r"([A-Za-z_]\w*)\s*$", text[:match.start()])
        if not left:
            continue
        tokens = _tokens(text[match.end():], variables)
        expression = _expression(tokens, variables) if tokens else None
        if expression is None:
            continue
        name = left[1]
        if name in variables:
            identities.append(Identity(variables[name], expression))
        elif not any(item.start <= left.start(1) < item.end for item in spans):
            definitions.append(Definition(name, expression))
    return definitions, identities


def _weighted(text: str, variables: Mapping[str, str]) -> list[Weighted]:
    names = _phrases(list(variables))
    pattern = re.compile(rf"(?<![\w.])(?P<w>[^\W\d_][A-Za-z0-9_]{{0,5}}?)\s*\*?\s*(?P<a>{names})\s*\+\s*\(\s*1\s*-\s*(?P=w)\s*\)"
                         rf"\s*\*?\s*(?P<b>{names})(?![\w])")
    found = []
    for match in pattern.finditer(text):
        if match["w"] not in variables and match["a"] != match["b"]:
            found.append(Weighted(match["w"], variables[match["a"]], variables[match["b"]]))
    return found


def _rows(text: str, w: Words) -> tuple[int, ...]:
    found: list[int] = []
    pattern = re.compile(rf"(?<![A-Za-z0-9_])(?:{_phrases(w.row_words)})\s+(\d+(?:\s*(?:,|and|&|to|-|through)\s*\d+)*)",
                         re.IGNORECASE)
    for match in pattern.finditer(text):
        for number in re.finditer(r"(\d+)(?:\s*(to|-|through)\s*(\d+))?", match[1]):
            first = int(number[1])
            if number[2] and number[3]:
                last = int(number[3])
                found.extend(range(first, min(last, first + w.max_row_refs - 1) + 1))
            else:
                found.append(first)
    return tuple(dict.fromkeys(found))[:w.max_row_refs]


def _cells(text: str, variables: Mapping[str, str], spans: list[_Span]) -> tuple[tuple[str, ...], tuple[CellRange, ...]]:
    from genai_skopje.designs.load import column_number
    cells: list[str] = []
    ranges: list[CellRange] = []
    covered = [(item.start, item.end) for item in spans]
    pattern = re.compile(r"(?<![\w.:])([A-Z]{1,3})(\d+)?(?::([A-Z]{1,3})(\d+)?)?(?![\w:])")
    for match in pattern.finditer(text):
        first_col, first_row, last_col, last_row = match[1], match[2], match[3], match[4]
        whole = match[0]
        if whole in variables or any(start <= match.start() < end for start, end in covered):
            continue
        if last_col:
            if bool(first_row) != bool(last_row):
                continue
            ranges.append(CellRange(whole, column_number(first_col), int(first_row) if first_row else None,
                                    column_number(last_col), int(last_row) if last_row else None))
        elif first_row and int(first_row) >= 1:
            cells.append(whole)
    return tuple(dict.fromkeys(cells)), tuple(dict.fromkeys(ranges))


def _tolerance(text: str, w: Words) -> tuple[float | None, str]:
    pattern = rf"(?<![\w.])(?:{_phrases(w.tolerance_words)})\b[^\d\n]{{0,40}}?({_NUMBER})"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return float(match[1]), match[1]
    match = re.search(r"(?<![\w.])(\d+(?:\.\d+)?[eE]-?\d+)(?![\w])", text)
    return (float(match[1]), match[1]) if match else (None, "")


def _decimals(text: str, w: Words) -> int | None:
    numbers = {word: number for number, word in enumerate(w.number_words, 1)}
    numbers.update({"zero": 0, "no": 0})
    pattern = rf"(?<![\w.])(\d+|{_phrases(list(numbers))})[\s-]+(?:{_phrases(w.decimal_words)})"
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None
    token = match[1].lower()
    return min(int(token) if token.isdigit() else numbers[token], w.max_decimals)


def _sheets(text: str, names: Sequence[str], w: Words) -> tuple[str, ...]:
    found = []
    lead = _phrases(w.sheet_words)
    for name in names:
        quoted = re.escape(name)
        if re.search(rf"(?<!\w)(?:{lead})\s+[\"']?{quoted}[\"']?(?!\w)|(?<!\w)[\"']?{quoted}[\"']?\s+(?:{lead})(?!\w)",
                     text, re.IGNORECASE):
            found.append(name)
    return tuple(dict.fromkeys(found))


def mean_variables(design: Design, text: str, w: Words) -> tuple[str, ...]:
    """The variables a word of a mean directly governs ("mean R1", "average of R1", "averaged the yield"), never the verb
    "means" (which is not a word of the list) and never a variable that stands before the word."""
    text = normalise(text)
    found = []
    for item in variable_spans(design.catalogue, text, w):
        before = text[:item.start].lower()
        if re.search(rf"(?<!\w)(?:{_phrases(w.mean_words)})(?:\s+(?:of|the|for|in))*\s*$", before):
            found.append(item.name)
    return tuple(dict.fromkeys(found))


def mentions(design: Design, text: str, w: Words) -> Mentions:
    """What `text` mentions of the design (see the module text)."""
    catalogue = design.catalogue
    text = normalise(text)
    spans = variable_spans(catalogue, text, w)
    names = {item.name: item.name for item in catalogue.variables}
    order = {item.name: number for number, item in enumerate(catalogue.variables)}
    ops = re.compile("|".join(re.escape(item) for item in sorted(_OPERATORS, key=len, reverse=True)))
    phrase_ops: dict[str, str] = {}
    for op, items in (("<", w.op_lt), ("<=", w.op_le), (">", w.op_gt), (">=", w.op_ge), ("=", w.op_eq)):
        phrase_ops.update({" ".join(item.lower().split()): op for item in items})
    phrases = re.compile(_phrases(list(phrase_ops)))
    pair_lead = _phrases([*w.pair_lead_words, "="])
    pair_join = _phrases(w.pair_join_words)
    conditions: list[Condition] = []
    comparators: list[Condition] = []
    pairs: list[TwoValues] = []
    for item in spans:
        tail = text[item.end:item.end + _WINDOW]
        shown = re.escape(text[item.start:item.end])
        pair = re.match(rf"\s*(?:(?:{pair_lead})\s*)?({_NUMBER})\s*(?:{pair_join})\s*(?:{shown}\s*(?:=|at)\s*)?({_NUMBER})"
                        r"(?!\d|\.\d|\s*[*/+(])", tail, re.IGNORECASE)
        if pair and pair[1] != pair[2]:
            pairs.append(TwoValues(item.name, _number(pair[1]), _number(pair[2]), pair[1], pair[2]))
            continue
        found = _comparison(tail, w, ops, phrase_ops, phrases)
        if found:
            op, number = found
            target = conditions if op == "=" else comparators
            target.append(Condition(item.name, op, _number(number), number))
    by_variable: dict[str, list[Condition]] = {}
    for condition in conditions:
        by_variable.setdefault(condition.variable, []).append(condition)
    for name, items in by_variable.items():
        values = list(dict.fromkeys(item.value for item in items))
        if len(values) >= 2 and not any(item.variable == name for item in pairs):
            first, second = next(item for item in items if item.value == values[0]), next(
                item for item in items if item.value == values[1])
            pairs.append(TwoValues(name, first.value, second.value, first.text, second.text))
    # variables in "F1 to F4" and the groups of words
    chosen: list[str] = []
    for before, after in zip(spans, spans[1:]):
        gap = text[before.end:after.start]
        ends = (catalogue.role_of(before.name), catalogue.role_of(after.name))
        ratio = re.search(rf"(?<!\w)(?:{_phrases(w.ratio_words)})\s*$", text[:before.start].lower())
        if (not ratio and re.fullmatch(rf"\s*(?:{_phrases(w.span_words)})\s*", gap, re.IGNORECASE) and before.name != after.name
                and ends == ("Feature", "Feature")):
            low, high = sorted((order[before.name], order[after.name]))
            chosen.extend(item.name for item in catalogue.variables[low:high + 1])
    excluded: list[str] = []
    for match in re.finditer(rf"(?<!\w)(?:{_phrases(w.except_words)})(?!\w)", text, re.IGNORECASE):
        window = re.split(r"[?.!;]\s", text[match.end():match.end() + _WINDOW], maxsplit=1)[0]
        limit = match.end() + len(window)
        excluded.extend(item.name for item in spans if match.end() <= item.start < limit)
    lowered = " ".join(re.findall(r"[^\W_]+", text.lower()))
    quantifier = rf"(?<!\w)(?:{_phrases(w.all_words)})\s+(?:(?:the|other|remaining|of the)\s+)*"
    all_features = bool(re.search(quantifier + rf"(?:{_phrases(w.role_feature_words)})(?!\w)", lowered))
    all_targets = bool(re.search(quantifier + rf"(?:{_phrases(w.role_target_words)})(?!\w)", lowered))
    definitions, identities = _expressions(text, names, spans)
    cells, ranges = _cells(text, names, spans)
    tolerance, tolerance_text = _tolerance(text, w)
    return Mentions(
        variables=tuple(dict.fromkeys(item.name for item in spans)), conditions=tuple(conditions),
        comparators=tuple(comparators), pairs=tuple(pairs), rows=_rows(text, w), cells=cells, ranges=ranges,
        sheets=_sheets(text, [item.name for item in design.sheets], w), definitions=tuple(definitions),
        identities=tuple(identities), weighted=tuple(_weighted(text, names)),
        spans=tuple(dict.fromkeys(chosen)), excluded=tuple(dict.fromkeys(excluded)), all_features=all_features,
        all_targets=all_targets, tolerance=tolerance, tolerance_text=tolerance_text, decimals=_decimals(text, w))


@dataclass(frozen=True)
class Part:
    """What a fact function gets about a part of the question: its text, its own mentions (`own`), the mentions of the
    whole Question (`whole`; its Context is read only for the decimals), the two merged (`m`: the part's own where it has some), the decimals
    the Context or the question asked (`asked_decimals`, None when not) and the decimals to write (`decimals`)."""
    text: str
    own: Mentions
    whole: Mentions
    m: Mentions
    asked_decimals: int | None
    decimals: int
    # The text of the whole Question (not its Context), for the kinds that read the earlier parts of a follow-up.
    question: str = ""


def make_part(design: Design, text: str, whole: Mentions, w: Words, context: Mentions | None = None,
              question: str = "") -> Part:
    """The part `text`; `whole` are the mentions of the Question, `context` those of its Context, read only for the
    decimals (the kinds are chosen from the Question)."""
    own = mentions(design, text, w)
    merged = inherit(own, whole)
    asked = merged.decimals
    if asked is None and context is not None:
        asked = context.decimals
    if asked is not None:
        asked = min(asked, w.max_decimals)
    return Part(text, own, whole, merged, asked, w.default_decimals if asked is None else asked, question)
