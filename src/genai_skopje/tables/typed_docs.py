"""Types that read the documents beside the tables (family F02, experiment): `doc_conversion` turns a stored
(normalised) value back to its original scale by the rule each document states, and `docs_only` quotes the documents
without computing. Everything is general: the rules are read from the documents at answer time, nothing about a real
data set is known here. Pure functions, no I/O, no model.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from genai_skopje.tables.base import ROW_KEY, Fact, Row, RowRef, column_names, parse_number, row_subkey
from genai_skopje.tables.documents import flatten_json
from genai_skopje.tables.glossary import build_glossary, legend
from genai_skopje.tables.typedbase import PartQuery, TypedContext, TypedFn, answer_fact, shown

__all__ = ["Rule", "conversion_rules", "doc_conversion", "docs_only", "statement_lines", "DOC_TYPES"]

_STOP = frozenset("""that this with from have been were what which when where will would could should their there they
them then than also into only over such some each does both about after before while your more most other many much very
here just""".split())
_NUM = r"[+-]?\s*\d+(?:\.\d+)?"
_DIVIDE = re.compile(r"(?:\bdivided\s+(?:by|to)|\s/)\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_MULTIPLY = re.compile(r"\bmultiplied\s+(?:by|with)\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_MINMAX = re.compile(r"\(\s*\w+\s*-\s*(\w+)\s*\)\s*/\s*\(\s*(\w+)\s*-\s*(\w+)\s*\)")
_SCALE_WORDS = re.compile(r"normali[sz]|scal|min.?max|\(\s*\w+\s*-", re.IGNORECASE)
_UNIT_KEY = re.compile(r"\bunits?\s*[:=]\s*([^,;\n)]+)", re.IGNORECASE)
_UNIT_PHRASE = re.compile(
    r"(?:(?:degrees?\s+[A-Za-z]+|°\s*[A-Za-z])|[A-Za-z]{1,5}/[A-Za-z]{1,5}|(?:(?:square|cubic)\s+)?"
    r"(?:kilo|milli|centi|micro|mega)?(?:metre|meter|gram|litre|liter|watt|volt|ampere|pascal|hertz|joule|second|minute|"
    r"hour|day|week|month|year|tonne|ton|mile|knot|kelvin|celsius|fahrenheit|percent)s?)(?![A-Za-z/])",
    re.IGNORECASE)
# Words of a question that ask about the files themselves and name nothing in the data.
_ASKING = frozenset("""does describe described describes document documents mention mentions mentioned state states
stated tell tells table tables column columns file files value values data give given number name names called record
records there whether show shows list notes note say says said report reported contain contains include includes
included any anything something which whose please explain explained exactly really actually precisely mean means
meant refer refers regarding according""".split())
# Filler of a question about the documents: verbs of asking and needing, adjectives of degree and necessity, and the
# words of the type vocabularies. They are never the missing thing. General English, no word of any data set.
_FILLER = frozenset("""need needs needed require requires required want wants wanted ask asks asked supply supplied
supplies provide provided provides available necessary essential important relevant still already ever even yet
maybe likely usually generally typically mean means average total count daily hourly weekly monthly row rows date
dates being make makes made using used uses find found know known specify specified specifies identify indicate
indicates indicated enough needed able across within without between during compare compared""".split())
_DETERMINERS = frozenset("a an the which what any every each this that these those some no".split())
_MAX_MISSING_TERMS = 3
_LOOKAHEAD = 2
_LINE_CHARS = 200
_TOP_LINES = 3
_MIN_SHARED = 2
_GRAIN = re.compile(
    r"(?=.*\b(?:aggregat\w*|basis|per|each|daily|hourly|weekly|monthly|by\s+(?:the\s+)?"
    r"(?:day|date|hour|week|month|minute|year)s?)\b)"
    r"(?=.*\b(?:days?|dates?|hours?|hourly|daily|weeks?|weekly|months?|monthly|minutes?|years?|slots?)\b)",
    re.IGNORECASE)
_MAX_GRAIN_LINES = 2
# The part asks whether the data can answer something: the documents' statement of granularity is then a fact.
_ASKS_WHETHER = re.compile(r"\b(?:can|could|whether|possible|possibly|need\w*|enough|suffice\w*)\b", re.IGNORECASE)
_MAX_ABSENT_DATES = 2
_ASKS_ABSENT = re.compile(r"\b(?:absent|missing|lack\w*|without|closed|closures?|gaps?|unrecorded)\b", re.IGNORECASE)
_EXPLAINS_ABSENT = r"(?:absent|missing|closed|closure|closing|outage|unavailable|not recorded|no row|gap)"


@dataclass(frozen=True)
class Rule:
    """How one document says to turn the stored value of a column back to its original scale: original = stored *
    `scale` + `shift`. `unit` is None when the document states none."""
    document: str
    scale: float
    shift: float
    unit: str | None
    text: str

    def convert(self, stored: float) -> float:
        return stored * self.scale + self.shift


def _clean(text: str) -> str:
    return text.replace("−", "-").replace("–", "-")


def _num(text: str) -> float:
    return float(text.replace(" ", ""))


def _named(column: str, line: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(column)}(?!\w)", line, re.IGNORECASE) is not None


def _unit_after(text: str, end: int) -> str | None:
    """An explicit unit phrase right after a number (`%`, `degrees Celsius`, `m/s`, `km/h`, a named unit such as
    `metres`), or None: a bare word in a parenthesis like "(max)" is not a unit."""
    rest = text[end:].lstrip(" ,;(")
    if rest.startswith("%"):
        return "%"
    match = _UNIT_PHRASE.match(rest)
    return " ".join(match.group(0).split()) if match else None


def _bound(name: str, snippet: str) -> re.Match | None:
    return re.search(rf"(?<!\w){re.escape(name)}\s*[=:]\s*({_NUM})", snippet)


def _minmax_rule(document: str, formula: re.Match, snippet: str, ahead: str, unit: str | None) -> Rule | None:
    matches = []
    for name in (formula.group(1), formula.group(2)):
        found = _bound(name, snippet)
        from_snippet = found is not None
        found = found or _bound(name, ahead)
        if found is None:
            return None
        matches.append((found, from_snippet))
    low, high = (_num(m.group(1)) for m, _ in matches)
    if unit is None:
        ends = [m.end() for m, in_snippet in matches if in_snippet]
        unit = _unit_after(snippet, max(ends)) if ends else None
    text = f"stored x ({shown(high, 6, pad=False)} - {shown(low, 6, pad=False)}) + {shown(low, 6, pad=False)}"
    return Rule(document, high - low, low, unit, text)


def _rule_from_text(document: str, snippet: str, ahead: str, unit_hint: str | None) -> Rule | None:
    snippet = _clean(snippet)
    ahead = _clean(ahead)
    unit_match = _UNIT_KEY.search(snippet)
    unit = unit_hint or (unit_match.group(1).strip() if unit_match else None)
    formula = _MINMAX.search(snippet)
    if formula:
        return _minmax_rule(document, formula, snippet, ahead, unit)
    divide = _DIVIDE.search(snippet)
    if divide and _num(divide.group(1)) != 0:
        factor = _num(divide.group(1))
        unit = unit or _unit_after(snippet, divide.end())
        return Rule(document, factor, 0.0, unit, f"stored x {shown(factor, 6, pad=False)} (stated as divided by {shown(factor, 6, pad=False)})")
    multiply = _MULTIPLY.search(snippet)
    if multiply and _num(multiply.group(1)) != 0:
        factor = _num(multiply.group(1))
        unit = unit or _unit_after(snippet, multiply.end())
        return Rule(document, 1 / factor, 0.0, unit,
                    f"stored / {shown(factor, 6, pad=False)} (stated as multiplied by {shown(factor, 6, pad=False)})")
    return None


def _text_rule(document: str, text: str, column: str) -> Rule | None:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if _named(column, line):
            rule = _rule_from_text(document, line, "\n".join(lines[index + 1:index + 1 + _LOOKAHEAD]), None)
            if rule:
                return rule
    return None


def _objects(node: object, key: str = ""):
    if isinstance(node, dict):
        yield key, node
        for k, value in node.items():
            yield from _objects(value, str(k))
    elif isinstance(node, list):
        for value in node:
            yield from _objects(value, key)


def _bound_key(obj: dict, suffix: str) -> float | None:
    for k, value in obj.items():
        if str(k).lower().endswith(suffix) and isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _json_unit(obj: dict) -> str | None:
    for k in ("units", "unit"):
        if isinstance(obj.get(k), str) and obj[k].strip():
            return obj[k].strip()
    return None


def _object_rule(document: str, obj: dict) -> Rule | None:
    strings = " ; ".join(v for v in obj.values() if isinstance(v, str))
    unit = _json_unit(obj)
    low, high = _bound_key(obj, "min"), _bound_key(obj, "max")
    if low is not None and high is not None and (_SCALE_WORDS.search(strings) or re.search(r"\b\w_min\b", " ".join(obj))):
        text = f"stored x ({shown(high, 6, pad=False)} - {shown(low, 6, pad=False)}) + {shown(low, 6, pad=False)}"
        return Rule(document, high - low, low, unit, text)
    return _rule_from_text(document, strings, "", unit)


def _json_rule(document: str, node: object, column: str) -> Rule | None:
    for key, obj in _objects(node):
        names = [obj[k] for k in ("name", "field", "id") if isinstance(obj.get(k), str)] + [key]
        if any(n.strip().lower() == column.lower() for n in names):
            rule = _object_rule(document, obj)
            if rule:
                return rule
    for line in flatten_json(json.dumps(node)) or []:
        value = line.partition(" = ")[2]
        if _named(column, value):
            rule = _rule_from_text(document, value, "", None)
            if rule:
                return rule
    return None


def conversion_rules(documents: Sequence[tuple[str, str]], column: str) -> list[Rule]:
    """The rule each document states for turning the stored value of `column` back to its original scale (at most one
    per document; documents without a rule are left out)."""
    out = []
    for name, text in documents:
        if flatten_json(text) is not None:
            rule = _json_rule(name, json.loads(text), column)
        else:
            rule = _text_rule(name, text, column)
        if rule:
            out.append(rule)
    return out


def _content_words(text: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOP)


def _row_of(ctx: TypedContext, q: PartQuery) -> tuple[str, Row, str] | None:
    if q.row_position in ("first", "last"):
        stem = q.row_table or ctx.fine() or ctx.coarse()
        rows = ctx.tables.rows(stem) if stem else ()
        if not rows:
            return None
        return stem, rows[0] if q.row_position == "first" else rows[-1], f"the {q.row_position} row"
    stem = ctx.coarse()
    if q.dates and stem:
        rows = ctx.rows_on(stem, q.dates[0])
        if rows:
            return stem, rows[0], q.dates[0].isoformat()
    return None


def _row_number(row: Row) -> int | None:
    text = row.get(ROW_KEY, "")
    return int(text) if text.isdigit() else None


_ASKS_UNIT = re.compile(r"\b(?:units?|physical|met(?:re|er)s?|seconds?|degrees?)\b", re.IGNORECASE)


def _with_unit(text: str, unit: str | None) -> str:
    if not unit:
        return text
    return f"{text}{unit}" if unit == "%" else f"{text} {unit}"


def doc_conversion(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    found = _row_of(ctx, q)
    if found is None:
        return []
    stem, row, where = found
    number = _row_number(row)
    answers: list[Fact] = []
    extra: list[Fact] = []
    units: list[Fact] = []
    asks_unit = _ASKS_UNIT.search(q.text) is not None
    stored_facts: list[Fact] = []
    for wanted in dict.fromkeys(q.columns + q.measures):
        column = wanted if wanted in row else wanted.lower()
        stored = parse_number(row.get(column, "").strip())
        if stored is None:
            continue
        ref = (RowRef(stem, number, column),)
        stored_facts.append(answer_fact(
            "analysis", f"stored value of {column} in {where} of table {stem}", stored, "", ref, "",
            f"The stored value of {column} in {where} of table {stem} is {shown(stored, q.decimals)}."))
        rules = conversion_rules(ctx.documents, column)
        if not rules:
            extra.append(answer_fact(
                "analysis", f"no conversion rule for {column}", "not stated", "", ref, "",
                f"No document states a rule to convert the stored value of {column}."))
            continue
        results = []
        for rule in rules:
            value = rule.convert(stored)
            results.append((rule, value))
            answers.append(answer_fact(
                "analysis", f"{column} in {where} of table {stem}, converted by {rule.document}", value,
                rule.unit or "", ref, rule.text,
                f"By {rule.document}, {column} in {where} of table {stem} is "
                f"{_with_unit(shown(value, q.decimals), rule.unit)} (stored {shown(stored, q.decimals)}, "
                f"rule: {rule.text})."))
        first_rule, first_value = results[0]
        for rule, value in results[1:]:
            if abs(value - first_value) > 1e-9 * max(1.0, abs(value), abs(first_value)):
                diff = abs(value - first_value)
                extra.append(answer_fact(
                    "analysis", f"difference of {column} between {first_rule.document} and {rule.document}", diff,
                    "", ref, "",
                    f"The documents disagree on {column}: {first_rule.document} gives "
                    f"{shown(first_value, q.decimals)} and {rule.document} gives {shown(value, q.decimals)}, "
                    f"a difference of {shown(diff, q.decimals)}."))
        stated = list(dict.fromkeys(rule.unit for rule in rules if rule.unit))
        if not stated:
            (units if asks_unit else extra).append(answer_fact(
                "analysis", f"unit of {column}", "not stated", "", ref, "",
                f"No document states a unit for {column}."))
        elif asks_unit:
            units.append(answer_fact(
                "analysis", f"unit of {column}", ", ".join(stated), "", ref, "",
                f"The unit of {column} stated by the documents is {', '.join(stated)}."))
    # A part that asks for the unit has it right after the converted values.
    return answers + units + extra + stored_facts


def _tidy(text: str) -> str:
    """The text on one line: every run of whitespace (a return, a line feed, a tab) is one space."""
    return " ".join(text.split())


def _descriptions(documents: Sequence[tuple[str, str]], column: str) -> list[tuple[str, str]]:
    out = []
    for name, text in documents:
        description = build_glossary([(name, text)], [column]).get(column)
        if description:
            out.append((name, _tidy(description[len(name) + 2:])))
    return out


def _legend_text(codes: dict[str, str]) -> str:
    return "; ".join(f"{code} = {_tidy(meaning)}" for code, meaning in codes.items())


def _legend_disagreement(column: str, legends: list[tuple[str, dict[str, str]]], cap: int) -> Fact | None:
    if len(legends) < 2:
        return None
    base_name, base = legends[0]
    notes = []
    for name, codes in legends[1:]:
        for code in dict.fromkeys([*base, *codes]):
            if code not in codes:
                notes.append(f"code {code} is only in {base_name} ({base[code]})")
            elif code not in base:
                notes.append(f"code {code} is only in {name} ({codes[code]})")
            elif base[code] != codes[code]:
                notes.append(f"for code {code}, {base_name} says \"{base[code]}\" and {name} says \"{codes[code]}\"")
    if not notes:
        return None
    shown_notes = notes[:cap] + ([f"and {len(notes) - cap} more"] if len(notes) > cap else [])
    names = ", ".join(n for n, _ in legends)
    return answer_fact("inventory", f"documents disagree on the legend of {column}", len(notes), "", (), "",
                       f"The documents ({names}) disagree on the legend of {column}: " + "; ".join(shown_notes) + ".")


def _doc_lines(documents: Sequence[tuple[str, str]], words: frozenset[str]) -> list[tuple[int, int, str, str]]:
    scored = []
    for d, (name, text) in enumerate(documents):
        flat = flatten_json(text)
        for line in (text.splitlines() if flat is None else flat):
            line = _tidy(line)
            shared = len(_content_words(line) & words)
            if line and shared >= _MIN_SHARED:
                scored.append((-shared, d, name, line[:_LINE_CHARS]))
    scored.sort(key=lambda item: (item[0], item[1]))
    return scored


def _unmentioned(ctx: TypedContext, text: str) -> list[str]:
    """The content words of the part that no column name of any table, no glossary entry and no document text holds (a
    word and its stem count as held), at most `_MAX_MISSING_TERMS`. Filler words are skipped, and the nouns come first
    (a word after a determiner, or a plural), each group in the order of the part."""
    held = {token for stem in ctx.tables.tables for column in column_names(ctx.tables.rows(stem))
            for token in re.findall(r"[a-z0-9]{3,}", column.lower())}
    for _, document in ctx.documents:
        held.update(re.findall(r"[a-z0-9]{3,}", document.lower()))
    for description in ctx.glossary.values():
        held.update(re.findall(r"[a-z0-9]{3,}", description.lower()))
    nouns: list[str] = []
    others: list[str] = []
    after_determiner = False
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _DETERMINERS:
            after_determiner = True
            continue
        if len(word) < 4 or word in _STOP or word in _ASKING or word in _FILLER:
            continue
        noun = after_determiner or (word.endswith("s") and not word.endswith("ss") and len(word) >= 5)
        after_determiner = False
        stem = word[:max(4, len(word) - 2)]
        if any(t.startswith(stem) or (len(t) >= 4 and stem.startswith(t)) for t in held):
            continue
        (nouns if noun else others).append(word)
    return list(dict.fromkeys(nouns + others))[:_MAX_MISSING_TERMS]


def statement_lines(documents: Sequence[tuple[str, str]], pattern: re.Pattern, cap: int) -> list[tuple[str, str]]:
    """(document, line) of the lines or fields of the documents that match `pattern`, on one line each and at most
    `_LINE_CHARS` long, in the order of the documents, at most `cap`."""
    found = []
    for name, text in documents:
        flat = flatten_json(text)
        for line in (text.splitlines() if flat is None else flat):
            line = _tidy(line)
            if line and pattern.search(line):
                found.append((name, line[:_LINE_CHARS]))
    return found[:cap]


def _absent_facts(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    """When the part asks about absent rows: on each date it names (or, naming none, the dates of the previous part),
    how many labels of the fine table are absent, and whether a document line that names the table explains absent
    rows."""
    fine, days = ctx.fine(), (q.dates or q.previous_dates)[:_MAX_ABSENT_DATES]
    if fine is None or not days or not _ASKS_ABSENT.search(q.text):
        return []
    key = ctx.key(fine)
    labels = {label for row in ctx.tables.rows(fine) if (label := row_subkey(row, key)) is not None}
    near = re.compile(rf"(?=.*(?<!\w){re.escape(fine)}(?!\w))(?=.*{_EXPLAINS_ABSENT})", re.IGNORECASE)
    explained = statement_lines(ctx.documents, near, 1)
    out = []
    for day in days:
        present = {label for row in ctx.rows_on(fine, day) if (label := row_subkey(row, key)) is not None}
        count = len(labels - present)
        if not count:
            continue
        why = f"{explained[0][0]} says: {explained[0][1]}" if explained else "no document explains absent rows."
        verb = "label is" if count == 1 else "labels are"
        out.append(answer_fact("inventory", f"labels absent on {day.isoformat()}", count, "labels", (), "",
                               f"On {day.isoformat()}, {count} {verb} absent; {why}"))
    return out


def docs_only(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    words = _content_words(q.text)
    all_columns = [c for stem in ctx.tables.tables for c in column_names(ctx.tables.rows(stem))]
    glossary = ctx.glossary or build_glossary(ctx.documents, all_columns)
    named = q.columns + q.measures or q.question_columns + tuple(column for column, _ in q.question_codes)
    wanted = list(dict.fromkeys(c.lower() for c in named))
    # A column the part writes as a word is named too, but a description that merely shares words with the part is not.
    spoken = set(re.findall(r"[a-z0-9_]+", q.text.lower()))
    wanted += [c.lower() for c in glossary if c.lower() in spoken and c.lower() not in wanted]
    # A column is described only when the part itself names it; the legend of a column the question names is enough
    # for a part that names none.
    in_part = {c.lower() for c in (*q.columns, *q.measures)} | spoken
    facts: list[Fact] = _absent_facts(ctx, q)
    for term in _unmentioned(ctx, q.text):
        facts.append(answer_fact("inventory", f"no mention of {term}", "not mentioned", "", (), "",
                                 f"No column of any table and no document line mentions {term}."))
    described: list[Fact] = []
    for column in wanted:
        for name, description in (_descriptions(ctx.documents, column) if column in in_part else ()):
            described.append(answer_fact("inventory", f"{column} described in {name}", description, "", (), "",
                                         f"{name} describes {column} as: {description}."))
        legends = legend(ctx.documents, column)
        for name, codes in legends:
            facts.append(answer_fact("inventory", f"legend of {column} in {name}", len(codes), "", (), "",
                                     f"The legend of {column} in {name}: {_legend_text(codes)}."))
        clash = _legend_disagreement(column, legends, ctx.limits.max_shown)
        if clash:
            facts.append(clash)
    # The legend of each document and their disagreement answer first; the descriptions come after them.
    facts.extend(described)
    grain = statement_lines(ctx.documents, _GRAIN, _MAX_GRAIN_LINES) if _ASKS_WHETHER.search(q.text) else []
    for name, line in grain:
        facts.append(answer_fact("inventory", f"granularity stated in {name}", line, "", (), "",
                                 f"{name} says: {line}"))
    for stem in ctx.tables.tables:
        key = ctx.key(stem)
        if key is not None:
            what = key.date_column + (f" and one {key.subkey_column}" if key.subkey_column else "")
            facts.append(answer_fact("inventory", f"one row of table {stem}", what, "", (), "",
                                     f"One row of table {stem} is one {what}."))
    for _, _, name, line in _doc_lines(ctx.documents, words)[:_TOP_LINES]:
        facts.append(answer_fact("inventory", f"line of {name}", line, "", (), "", f"{name} says: {line}"))
    for stem in ctx.tables.tables:
        names = column_names(ctx.tables.rows(stem))
        cap = ctx.limits.max_prompt_columns
        listed = ", ".join(names[:cap]) + (f", and {len(names) - cap} more" if len(names) > cap else "")
        facts.append(answer_fact("inventory", f"columns of table {stem}", len(names), "", (), "",
                                 f"Table {stem} has columns: {listed}."))
    return facts


DOC_TYPES: dict[str, TypedFn] = {"doc_conversion": doc_conversion, "docs_only": docs_only}
