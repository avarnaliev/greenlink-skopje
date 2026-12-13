"""Package E1 (29.11.2026): the WHERE of one SELECT that returned no row, split into the conditions joined by AND at
its top level, so that each can be counted alone over the same FROM. Only a query that splits safely is split: no
OR at the top level, no subquery, no compound SELECT; everything else gets no diagnosis."""

import re
from dataclasses import dataclass

# A word or a parenthesis of the masked query.
_WORD_RE = re.compile(r"[A-Za-z_]\w*|[()]")
# What ends the WHERE at the top level.
_AFTER_WHERE = frozenset({"group", "order", "having", "limit", "window"})
_COMPOUND = frozenset({"with", "union", "intersect", "except"})
_AGGREGATES = frozenset({"count", "sum", "avg", "min", "max", "total"})
_IDENT = r'"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_]\w*'
_LITERAL = r"'(?:[^']|'')*'"
# `column = 'text'` or `column IN ('text')`, the column perhaps qualified.
_EQ_TEXT_RE = re.compile(
    rf"^\s*(?:(?P<qual>{_IDENT})\s*\.\s*)?(?P<col>{_IDENT})\s*"
    rf"(?:==?\s*(?P<lit>{_LITERAL})|IN\s*\(\s*(?P<one>{_LITERAL})\s*\))\s*$",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class WhereSplit:
    """A statement, the text of its FROM clause and the places of its top-level AND conditions in it."""
    statement: str
    from_clause: str
    conditions: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class TextEquality:
    """A condition `column = 'text'`: its column (unquoted), qualifier (unquoted, or empty), the text and the place
    of the literal, quotes included, inside the condition."""
    qualifier: str
    column: str
    text: str
    start: int
    end: int


def mask_sql(sql: str) -> str:
    """`sql` of the same length with the inside of its literals and quoted names replaced by "_" and its comments
    by spaces, so that keywords and parentheses are found only in its code."""
    out = list(sql)
    i, n = 0, len(sql)
    closing = {"'": "'", '"': '"', "`": "`", "[": "]"}
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch in closing:
            end_ch = closing[ch]
            j = i + 1
            while j < n:
                if sql[j] == end_ch:
                    if end_ch != "]" and j + 1 < n and sql[j + 1] == end_ch:
                        j += 2
                        continue
                    break
                j += 1
            for k in range(i + 1, min(j, n)):
                out[k] = "_"
            i = j + 1
        elif ch == "-" and nxt == "-":
            j = sql.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif ch == "/" and nxt == "*":
            j = sql.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                out[k] = " "
            i = j
        else:
            i += 1
    return "".join(out)


def split_where(statement: str) -> WhereSplit | None:
    """The FROM clause and the top-level AND conditions of the WHERE of one SELECT; None when the statement has no
    WHERE, an OR at the top level of its WHERE, a subquery or a compound SELECT, or does not start with SELECT."""
    mask = mask_sql(statement)
    tops: list[tuple[str, int, int]] = []
    depth = 0
    selects = 0
    for match in _WORD_RE.finditer(mask):
        word = match[0]
        if word == "(":
            depth += 1
            continue
        if word == ")":
            depth -= 1
            continue
        low = word.lower()
        if low == "select":
            selects += 1
        if depth == 0:
            tops.append((low, match.start(), match.end()))
    if selects != 1 or not tops or tops[0][0] != "select" or depth != 0:
        return None
    words = [w for w, _, _ in tops]
    if not _COMPOUND.isdisjoint(words) or words.count("where") != 1 or "from" not in words:
        return None
    from_at, where_at = words.index("from"), words.index("where")
    if from_at > where_at:
        return None
    stop = next((i for i in range(where_at + 1, len(tops)) if tops[i][0] in _AFTER_WHERE), len(tops))
    where_end = tops[stop][1] if stop < len(tops) else len(statement)
    cuts: list[int] = []
    case = 0
    between = False
    for word, start, end in tops[where_at + 1:stop]:
        if word == "case":
            case += 1
        elif word == "end" and case:
            case -= 1
        elif case:
            continue
        elif word == "between":
            between = True
        elif word == "or":
            return None
        elif word == "and":
            if between:
                between = False
            else:
                cuts.extend((start, end))
    bounds = [tops[where_at][2], *cuts, where_end]
    spans: list[tuple[int, int]] = []
    for lo, hi in zip(bounds[::2], bounds[1::2]):
        text = statement[lo:hi]
        stripped = text.strip()
        if not stripped:
            return None
        first = lo + len(text) - len(text.lstrip())
        spans.append((first, first + len(stripped)))
    from_clause = statement[tops[from_at][2]:tops[where_at][1]].strip()
    return WhereSplit(statement, from_clause, tuple(spans)) if from_clause else None


def aggregate_without_group(statement: str) -> bool:
    """True when `statement` calls an aggregate (also inside another function, as in ROUND(SUM(x), 2)) and has no
    top-level GROUP BY, so that it returns one row even when its WHERE matches none (package E1, 29.11.2026). A
    statement with a subquery gets no diagnosis anyway."""
    mask = mask_sql(statement)
    depth = 0
    aggregate = False
    previous = ""
    for match in _WORD_RE.finditer(mask):
        word = match[0]
        if word == "(":
            aggregate = aggregate or previous in _AGGREGATES
            depth += 1
        elif word == ")":
            depth -= 1
        elif depth == 0 and word.lower() == "group":
            return False
        previous = word.lower()
    return aggregate


def unquote_ident(raw: str) -> str:
    if raw[:1] == '"':
        return raw[1:-1].replace('""', '"')
    if raw[:1] in "`[":
        return raw[1:-1]
    return raw


def text_equality(condition: str) -> TextEquality | None:
    """The condition `column = 'text'` or `column IN ('text')`; None for any other."""
    match = _EQ_TEXT_RE.match(condition)
    if match is None:
        return None
    group = "lit" if match["lit"] is not None else "one"
    literal = match[group]
    return TextEquality(unquote_ident(match["qual"]) if match["qual"] else "", unquote_ident(match["col"]),
                        literal[1:-1].replace("''", "'"), match.start(group), match.end(group))


def sql_text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
