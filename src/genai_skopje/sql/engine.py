"""Safe read-only multi-source SQLite executor with native Auto-Provenance (Round 001).

Attaches up to `MAX_ATTACH_SOURCES` per-source cached databases read-only (`?mode=ro&immutable=1`) and copies any
overflow sources into `:memory:` before locking down the connection with `PRAGMA query_only = ON`, a strict
`SELECT`-only authorizer, and a wall-clock `set_progress_handler` timeout. Every table actually touched by the
SQLite query planner is captured directly via `SQLITE_READ` callbacks to produce verified evidence lines.
"""

import difflib
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from genai_skopje.dataset import Source
from genai_skopje.evidence import evidence_line
from genai_skopje.locators import (Cell, Entity, Feature, Header, InnerLocator, Locator, Member, PageTable,
                                   PageTableRow, Pointer, Row, SheetRow, TableCell, TableHeader, TableRow, can_format,
                                   format_locator)
from genai_skopje.packing import PackingSettings, load_packing_settings
from genai_skopje.sql.shape import DEFAULT_FULL_BUDGET_SHARE, LongTableInfo
from genai_skopje.sql.emptywhere import WhereSplit, split_where, sql_text, text_equality
from genai_skopje.sql.store import ISO_DATE_UNITS, SourceSql, TableMeta, _quote, parse_hms_seconds, sanitize_ident

# SQLite's default SQLITE_MAX_ATTACHED is 10; reserve 1 slot for safety and copy overflow sources into :memory:.
MAX_ATTACH_SOURCES = 9
_PROGRESS_STEPS = 1000
_MAX_ROW_CITES = 3
_MAX_STATEMENTS = 4
_MAX_SQL_LENGTH = 32768
_MAX_VALUE_BYTES = 65536
_MAX_RESULT_BYTES = 262144
_EXPR_DEPTH_LIMIT = 100
_EMPTY_HINT_MAX_TABLES = 2
_EMPTY_HINT_MAX_COLS = 3
_EMPTY_HINT_MAX_VALS = 8
_EMPTY_HINT_MAX_CHARS = 40
_EMPTY_HINT_LIKE_CHARS = 24
_LINK_MAX_CANDS = 200
_LINK_MAX_TABLES = 6
_LINK_MAX_COLS = 4
_LINK_MAX_VAL_CHARS = 60
_DEFAULT_LINK_MAX_VM_STEPS = 50000000
_DEFAULT_EXECUTE_MAX_VM_STEPS = 100000000
_LINK_MAX_VALS_PER_COL = 4
_LINK_MAX_BLOCK_VALS = 32
_LINK_DISTINCT_CAP = 400
_LINK_PROBE_MAX_FORMS = 32
_DEFAULT_LINK_PROBE_MAX_ROWS = 250000
_JOIN_MIN_SHARED = 6
_JOIN_MIN_OVERLAP = 0.3
_JOIN_SAMPLE_DISTINCT = 250
_JOIN_KEY_MIN_LEN = 2
_JOIN_KEY_MAX_LEN = 40
_JOIN_MAX_LINES = 3
_DEFAULT_DISTINCT_SAMPLE_ROWS = 5000
_DEFAULT_ERROR_MAX_COLS = 60
_DEFAULT_GTFS_MAX_SPAN_DAYS = 3660
_DEFAULT_KEY_EXACT_NAMES = ("id",)
_DEFAULT_KEY_SUFFIXES = ("_id", "_code", "_key", "_no", "_num", "_ref", "_sec")
_DEFAULT_KEY_PREFIXES = ("id_", "num_", "cod_")
_GTFS_TRIPS_COLS = (
    "trip_id", "service_id", "route_id", "route_short_name", "route_type",
    "direction_id", "trip_headsign", "first_stop_id", "first_stop_name",
    "last_stop_id", "last_stop_name", "first_departure_time", "first_departure_sec",
    "last_arrival_time", "last_arrival_sec", "stop_count",
)
_GENERIC_KEY_TOKENS = frozenset({"id", "code", "key", "ref", "no", "num", "fk", "pk"})
_DATE_LIKE_VAL_RE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:\s|$)")
_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
_DENIED_FUNCTIONS = frozenset({
    "load_extension", "randomblob", "zeroblob", "sqlite_compileoption_used", "sqlite_compileoption_get",
    "sqlite_source_id", "sqlite_version", "fts3_tokenizer",
})
_AGG_NAMES = frozenset({"count", "sum", "avg", "min", "max", "total", "group_concat"})
_SQL_AGG_WORDS = frozenset({
    "count", "sum", "avg", "average", "min", "minimum", "max", "maximum", "total", "mean",
})
_SQL_EXPR_KEYWORDS = frozenset({
    "null", "true", "false", "case", "when", "then", "else", "end", "and", "or", "not", "is", "in",
    "like", "glob", "regexp", "match", "between", "escape", "cast", "as", "distinct", "all", "collate",
    "nocase", "binary", "rtrim", "filter", "where", "nulls", "first", "last", "asc", "desc",
})
_FROM_CLAUSE_KEYWORDS = frozenset({
    "where", "group", "having", "order", "limit", "union", "intersect", "except", "window",
    "join", "inner", "left", "right", "full", "cross", "natural", "on", "using", "values",
})
_NO_SUCH_TABLE = re.compile(r"no such table:\s*([^\s]+)", re.IGNORECASE)
_NO_SUCH_COLUMN = re.compile(r"no such column:\s*([^\s]+)", re.IGNORECASE)
_AMBIGUOUS_COLUMN = re.compile(r"ambiguous column name:\s*([^\s]+)", re.IGNORECASE)
_FROM_JOIN_START_RE = re.compile(r"\b(from|join)\b", re.IGNORECASE)
_SINGLE_TBL_ITEM_RE = re.compile(
    r"\s*([a-z_][a-z0-9_]*|\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`)"
    r"(?:(\s+as\s+|\s+)([a-z_][a-z0-9_]*|\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`))?",
    re.IGNORECASE,
)
_PRED_CMP_LIT_RE = re.compile(
    r"(?:[a-z_][a-z0-9_]*\.)?([a-z_][a-z0-9_]*|\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`)"
    r"\s*(?:=|!=|<>|\blike\b|\bglob\b|\bin\s*\()\s*'((?:''|[^'])*)'",
    re.IGNORECASE,
)
_AGG_CALL_RE = re.compile(r"\b(?:count|sum|avg|min|max|total|group_concat)\s*\(", re.IGNORECASE)
_EXPLORATORY_DISTINCT_RE = re.compile(r"^\s*select\s+distinct\b", re.IGNORECASE)
_BARE_ROW_ITEM_RE = re.compile(
    r"^(?:\*|[a-z_][a-z0-9_]*\.\*|(?:(?:[a-z_][a-z0-9_]*|\"[^\"]+\")\.)?(?:_row|\"_row\"|`_row`|\[_row\]))"
    r"(?:\s+as\s+(?:_row|\"_row\"|`_row`|\[_row\]))?$",
    re.IGNORECASE,
)
_ROW_ALIAS_RE = re.compile(r"\bas\s+(?:_row|\"_row\"|`_row`|\[_row\])\s*$", re.IGNORECASE)
_RAW_BASE_FROM_RE = re.compile(
    r"^\s*([a-z_][a-z0-9_]*|\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`)"
    r"(?:(\s+as\s+|\s+)([a-z_][a-z0-9_]*|\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`))?"
    r"\s*(?:$|where\b|order\b|limit\b|window\b)",
    re.IGNORECASE,
)


def fold_latin_accents(text: str) -> str:
    """Casefolds Unicode text (preserving Cyrillic Ѓ/Ќ distinct from Г/К) and strips marks on Latin chars only."""
    cf = text.casefold()
    out: list[str] = []
    for ch in cf:
        if ord(ch) < 128:
            out.append(ch)
        elif "LATIN" in unicodedata.name(ch, ""):
            base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
            out.append(base or ch)
        else:
            out.append(ch)
    return "".join(out)


def _norm_value(text: str) -> str:
    """A stored or written value compared without case, outer spaces, repeated spaces and Latin marks (package E1)."""
    return " ".join(fold_latin_accents(text).split())


def _stem_word(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ses", "xes", "zes", "ches", "shes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _unquote_sql_ident(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('""', '"')
    if len(s) >= 2 and s[0] == "`" and s[-1] == "`":
        return s[1:-1].replace("``", "`")
    if len(s) >= 2 and s[0] == "[" and s[-1] == "]":
        return s[1:-1]
    return s


def _strip_sql_comments(sql: str) -> str:
    """Replaces `--` and `/* ... */` comments outside quoted literals with single spaces."""
    out: list[str] = []
    quote: str | None = None
    in_b = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_b:
            out.append(ch)
            if ch == "]":
                in_b = False
            i += 1
        elif quote is not None:
            out.append(ch)
            if ch == quote:
                if nxt == quote:
                    out.append(nxt)
                    i += 2
                    continue
                quote = None
            i += 1
        elif ch == "[":
            in_b = True
            out.append(ch)
            i += 1
        elif ch in ("'", '"', "`"):
            quote = ch
            out.append(ch)
            i += 1
        elif ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _split_select_from(stmt: str) -> tuple[list[str], str] | None:
    """Splits a direct `SELECT <items> FROM <tail>` statement at top-level depth 0, respecting quotes and `_`."""
    stmt = _strip_sql_comments(stmt)
    m_sel = re.match(r"^\s*select\s+(?:distinct\s+|all\s+)?", stmt, re.IGNORECASE)
    if m_sel is None:
        return None
    rest = stmt[m_sel.end():]
    depth = 0
    quote: str | None = None
    in_b = False
    items: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(rest)
    while i < n:
        ch = rest[i]
        nxt = rest[i + 1] if i + 1 < n else ""
        if in_b:
            buf.append(ch)
            if ch == "]":
                in_b = False
        elif quote is not None:
            buf.append(ch)
            if ch == quote:
                if nxt == quote:
                    buf.append(nxt)
                    i += 1
                else:
                    quote = None
        elif ch == "[":
            in_b = True
            buf.append(ch)
        elif ch in ("'", '"', "`"):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch == ",":
            items.append("".join(buf).strip())
            buf = []
        elif depth == 0 and rest[i:i + 4].lower() == "from" and (
                i == 0 or not _is_ident_char(rest[i - 1])) and (i + 4 == n or not _is_ident_char(rest[i + 4])):
            items.append("".join(buf).strip())
            return items, rest[i + 4:]
        else:
            buf.append(ch)
        i += 1
    return None


def _top_level_text(sql_part: str) -> str:
    depth = 0
    quote: str | None = None
    in_b = False
    out: list[str] = []
    i = 0
    n = len(sql_part)
    while i < n:
        ch = sql_part[i]
        nxt = sql_part[i + 1] if i + 1 < n else ""
        if in_b:
            if ch == "]":
                in_b = False
        elif quote is not None:
            if ch == quote:
                if nxt == quote:
                    i += 1
                else:
                    quote = None
        elif ch == "[":
            in_b = True
        elif ch in ("'", '"', "`"):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
        i += 1
    return "".join(out)


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 1
    quote: str | None = None
    in_b = False
    i = open_idx + 1
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_b:
            if ch == "]":
                in_b = False
        elif quote is not None:
            if ch == quote:
                if nxt == quote:
                    i += 1
                else:
                    quote = None
        elif ch == "[":
            in_b = True
        elif ch in ("'", '"', "`"):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        i += 1
    return i


def _mask_strings_and_subqueries(expr: str) -> str:
    """Replaces `'...'` literals with `'s'` and `(SELECT ...)` subqueries with `0` outside quotes."""
    out: list[str] = []
    quote: str | None = None
    in_b = False
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        nxt = expr[i + 1] if i + 1 < n else ""
        if in_b:
            out.append(ch)
            if ch == "]":
                in_b = False
            i += 1
        elif quote == "'":
            if ch == "'":
                if nxt == "'":
                    i += 2
                    continue
                quote = None
                out.append("'s'")
            i += 1
        elif quote is not None:
            out.append(ch)
            if ch == quote:
                if nxt == quote:
                    out.append(nxt)
                    i += 2
                    continue
                quote = None
            i += 1
        elif ch == "[":
            in_b = True
            out.append(ch)
            i += 1
        elif ch == "'":
            quote = "'"
            i += 1
        elif ch in ('"', "`"):
            quote = ch
            out.append(ch)
            i += 1
        elif ch == "(" and re.match(r"\(\s*(?:select|with)\b", expr[i:], re.IGNORECASE):
            i = _find_matching_paren(expr, i)
            out.append("0")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _analyze_select_item(raw_item: str) -> tuple[list[tuple[str, str]], bool]:
    """Returns `(outer_agg_calls, has_bare_col_outside_agg)` for a single `SELECT` item."""
    clean = _strip_sql_comments(raw_item).strip()
    core = re.sub(
        r"\s+as\s+(?:[a-z_][a-z0-9_]*|\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`)\s*$",
        "",
        clean,
        flags=re.IGNORECASE,
    ).strip()
    masked = _mask_strings_and_subqueries(core)
    aggs: list[tuple[str, str]] = []
    res_parts: list[str] = []
    i = 0
    n = len(masked)
    quote: str | None = None
    in_b = False
    while i < n:
        ch = masked[i]
        nxt = masked[i + 1] if i + 1 < n else ""
        if in_b:
            res_parts.append(ch)
            if ch == "]":
                in_b = False
            i += 1
            continue
        if quote is not None:
            res_parts.append(ch)
            if ch == quote:
                if nxt == quote:
                    res_parts.append(nxt)
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch == "[":
            in_b = True
            res_parts.append(ch)
            i += 1
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            res_parts.append(ch)
            i += 1
            continue
        m_fn = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", masked[i:])
        if m_fn is not None and (i == 0 or not _is_ident_char(masked[i - 1])):
            fname = m_fn.group(1).lower()
            open_p = i + m_fn.end() - 1
            end_p = _find_matching_paren(masked, open_p)
            after_p = end_p
            m_filt = re.match(r"\s*filter\s*\(", masked[after_p:], re.IGNORECASE)
            if m_filt is not None:
                after_p = _find_matching_paren(masked, after_p + m_filt.end() - 1)
            m_over = re.match(
                r"\s*over\s*(\(|[A-Za-z_][A-Za-z0-9_]*|\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`)",
                masked[after_p:],
                re.IGNORECASE,
            )
            if m_over is not None:
                if m_over.group(1) == "(":
                    after_over = _find_matching_paren(masked, after_p + m_over.end() - 1)
                else:
                    after_over = after_p + m_over.end()
                res_parts.append("0")
                i = after_over
                continue
            if fname in _AGG_NAMES:
                inner_arg = " ".join(masked[open_p + 1:max(open_p + 1, end_p - 1)].lower().split())
                aggs.append((fname, inner_arg))
                res_parts.append("0")
                i = after_p
                continue
        res_parts.append(ch)
        i += 1

    residual = "".join(res_parts).strip()
    if re.fullmatch(r"\*|(?:[A-Za-z_][A-Za-z0-9_]*|\"[^\"]+\"|\[[^\]]+\]|`[^`]+`)\.\*", residual):
        return aggs, True
    m_imp = re.search(
        r"(?:(?<=[0-9.'\)])|(?<=\bend)|(?<=\bnull)|(?<=\btrue)|(?<=\bfalse))"
        r"\s+([A-Za-z_][A-Za-z0-9_]*|\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`)\s*$",
        residual,
        flags=re.IGNORECASE,
    )
    if m_imp is not None:
        alias_tok = m_imp.group(1)
        if alias_tok[0] in ('"', "[", "`") or alias_tok.lower() not in (_SQL_EXPR_KEYWORDS | _FROM_CLAUSE_KEYWORDS):
            residual = residual[:m_imp.start()].strip()
    residual = re.sub(
        r"\bas\s+[A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)?(?:\s*\([^)]*\))?",
        " ",
        residual,
        flags=re.IGNORECASE,
    )
    residual = re.sub(r"\bcollate\s+[A-Za-z_][A-Za-z0-9_]*", " ", residual, flags=re.IGNORECASE)
    residual_no_str = re.sub(r"'(?:''|[^'])*'", "0", residual)
    if re.search(r"\"(?:[^\"]|\"\")+\"|\[[^\]]+\]|`(?:[^`]|``)+`", residual_no_str):
        return aggs, True
    token_re = re.compile(r"0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*")
    for m_tok in token_re.finditer(residual_no_str):
        tok = m_tok.group(0)
        if tok[0].isdigit() or tok[0] == ".":
            continue
        tail_after = residual_no_str[m_tok.end():]
        if re.match(r"\s*\(", tail_after):
            continue
        if tok.lower() in _SQL_EXPR_KEYWORDS:
            continue
        return aggs, True
    return aggs, False


def _has_bare_row_select(stmt: str, columns: tuple[str, ...], expected_table: str = "") -> bool:
    """True ONLY when raw `FROM` is a single base table (zero `(` / derived tables / joins) and `_row` is unaliased."""
    if "_row" not in columns:
        return False
    clean_stmt = _strip_sql_comments(stmt)
    parsed = _split_select_from(clean_stmt)
    if parsed is None:
        return False
    items, raw_tail = parsed
    m_from = _RAW_BASE_FROM_RE.match(raw_tail)
    if m_from is None:
        return False
    raw_tbl = _unquote_sql_ident(m_from.group(1))
    if expected_table and raw_tbl.lower() != expected_table.lower():
        return False
    alias_sep, alias_raw = m_from.group(2), m_from.group(3)
    if alias_raw is not None:
        assert alias_sep is not None
        if "as" not in alias_sep.lower() and alias_raw[0] not in ('"', "[", "`") and alias_raw.lower() in _FROM_CLAUSE_KEYWORDS:
            return False
    top_tail = _top_level_text(raw_tail)
    if re.search(r"\b(?:group\s+by|having|union|intersect|except)\b", top_tail, re.IGNORECASE):
        return False
    clean_items = [it.strip() for it in items]
    if any(_analyze_select_item(it)[0] for it in clean_items):
        return False
    if any(_ROW_ALIAS_RE.search(it) and not _BARE_ROW_ITEM_RE.fullmatch(it) for it in clean_items):
        return False
    return any(_BARE_ROW_ITEM_RE.fullmatch(it) is not None for it in clean_items)


def _check_ungrouped_aggregate(stmt: str) -> str | None:
    """Rejects SQLite's silent ungrouped-aggregate trap while allowing `MIN`/`MAX`, `OVER w`, and constants."""
    clean_stmt = _strip_sql_comments(stmt)
    parsed = _split_select_from(clean_stmt)
    if parsed is None:
        return None
    items, tail = parsed
    top_tail = _top_level_text(tail)
    if re.search(r"\b(?:group\s+by|union|intersect|except)\b", top_tail, re.IGNORECASE):
        return None
    all_aggs: list[tuple[str, str]] = []
    any_bare = False
    for it in items:
        aggs, has_bare = _analyze_select_item(it)
        all_aggs.extend(aggs)
        if has_bare:
            any_bare = True
    if not all_aggs or not any_bare:
        return None
    if all(fn in ("min", "max") for fn, _ in all_aggs) and len(set(all_aggs)) == 1:
        return None
    return (
        "SQLite GROUP BY trap: SELECT mixes non-aggregated column(s) with aggregate function(s) without "
        "GROUP BY, collapsing all rows into 1 arbitrary row. Add GROUP BY, or use ORDER BY ... LIMIT 1 "
        "to pick an extreme row, or keep only aggregate expressions (e.g. SUM(CASE WHEN ...)) in SELECT."
    )


def _is_int_key_col(
    col_name: str,
    exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
) -> bool:
    cn_low = col_name.lower()
    return cn_low in exact_names or cn_low.endswith(suffixes) or cn_low.startswith(prefixes)


def _key_tokens(ident: str) -> set[str]:
    return {
        _stem_word(p) for p in ident.lower().split("_")
        if p and not p.isdigit() and p not in _GENERIC_KEY_TOKENS
    }


def _col_references_table(col_name: str, other_table: str) -> bool:
    c_toks = _key_tokens(col_name)
    t_toks = {_stem_word(p) for p in other_table.lower().split("_") if p and not p.isdigit()}
    return bool(c_toks) and c_toks == t_toks


def _has_named_join_affinity(t1: str, c1: str, t2: str, c2: str) -> bool:
    k1, k2 = _key_tokens(c1), _key_tokens(c2)
    if k1 and k2:
        return bool(k1 & k2)
    if k1 and not k2:
        return _col_references_table(c1, t2)
    if k2 and not k1:
        return _col_references_table(c2, t1)
    return False


def _find_top_level_keyword(sql: str, keyword: str) -> int | None:
    """Returns the start index of the first depth-0 occurrence of `keyword` outside quotes/comments, else None."""
    kw_low = keyword.lower()
    klen = len(kw_low)
    n = len(sql)
    depth = 0
    quote: str | None = None
    in_b = False
    i = 0
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_b:
            if ch == "]":
                in_b = False
            i += 1
        elif quote is not None:
            if ch == quote:
                if nxt == quote:
                    i += 2
                    continue
                quote = None
            i += 1
        elif ch == "[":
            in_b = True
            i += 1
        elif ch in ("'", '"', "`"):
            quote = ch
            i += 1
        elif ch == "(":
            depth += 1
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            i += 1
        elif depth == 0 and sql[i:i + klen].lower() == kw_low and (
            i == 0 or not _is_ident_char(sql[i - 1])
        ) and (i + klen == n or not _is_ident_char(sql[i + klen])):
            return i
        else:
            i += 1
    return None


def _ensure_file_order(stmt: str, base_tables: Mapping[str, "SessionTable"]) -> str:
    """Appends deterministic `ORDER BY <tbl>._row` to unordered single-base-table SELECTs so indexes never alter order."""
    clean = _strip_sql_comments(stmt)
    parsed = _split_select_from(clean)
    if parsed is None:
        return stmt
    items, tail = parsed
    if any(_analyze_select_item(it)[0] for it in items):
        return stmt
    if re.search(r"\bover\s*\(", clean, re.IGNORECASE):
        return stmt
    top_tail = _top_level_text(tail)
    if re.search(r"\b(?:order\s+by|group\s+by|union|intersect|except|join)\b", top_tail, re.IGNORECASE):
        return stmt
    m_tbl = _SINGLE_TBL_ITEM_RE.match(tail)
    if m_tbl is None:
        return stmt
    tbl_raw = m_tbl.group(1)
    if tbl_raw[0] not in ('"', "[", "`") and tbl_raw.lower() in _FROM_CLAUSE_KEYWORDS:
        return stmt
    tbl_name = _unquote_sql_ident(tbl_raw)
    st = base_tables.get(tbl_name.lower())
    if st is None or not any(c.name == "_row" for c in st.meta.columns):
        return stmt
    sep, raw_al = m_tbl.group(2), m_tbl.group(3)
    ref = tbl_name
    after_pos = m_tbl.end(1)
    if raw_al is not None:
        assert sep is not None
        cand = _unquote_sql_ident(raw_al)
        if "as" in sep.lower() or raw_al[0] in ('"', "[", "`") or cand.lower() not in _FROM_CLAUSE_KEYWORDS:
            ref = cand
            after_pos = m_tbl.end()
    if tail[after_pos:].lstrip().startswith(","):
        return stmt
    qref = _quote(ref)
    lim_pos = _find_top_level_keyword(clean, "limit")
    if lim_pos is not None:
        return f"{clean[:lim_pos].rstrip()} ORDER BY {qref}._row {clean[lim_pos:]}"
    return f"{clean.rstrip()} ORDER BY {qref}._row"


def _is_dense_one_to_n(vals: set[str]) -> bool:
    """True when `vals` is a dense `0..N` / `1..N` auto-increment integer sequence without leading zeros."""
    if not vals or not all(s.isdigit() and not (len(s) > 1 and s.startswith("0")) for s in vals):
        return False
    nums = [int(s) for s in vals]
    return min(nums) <= 2 and max(nums) <= len(vals) * 2


def _extract_table_aliases(stmt: str) -> list[tuple[str, str | None]]:
    """Extracts `(table_name, alias_or_none)` pairs declared in `FROM` (including comma joins) and `JOIN` clauses."""
    clean = re.sub(r"'(?:''|[^'])*'", "'s'", _strip_sql_comments(stmt))
    refs: list[tuple[str, str | None]] = []
    pos = 0
    n = len(clean)
    while pos < n:
        m_kw = _FROM_JOIN_START_RE.search(clean, pos)
        if m_kw is None:
            break
        is_from = m_kw.group(1).lower() == "from"
        cur = m_kw.end()
        pos = cur
        while cur < n:
            m_item = _SINGLE_TBL_ITEM_RE.match(clean, cur)
            if m_item is None:
                pos = cur + 1
                break
            tbl_raw = m_item.group(1)
            if tbl_raw[0] not in ('"', "[", "`") and tbl_raw.lower() in _FROM_CLAUSE_KEYWORDS:
                pos = m_item.end(1)
                break
            tbl = _unquote_sql_ident(tbl_raw)
            sep, raw_al = m_item.group(2), m_item.group(3)
            alias: str | None = None
            next_cur = m_item.end(1)
            if raw_al is not None:
                assert sep is not None
                cand = _unquote_sql_ident(raw_al)
                if "as" in sep.lower() or raw_al[0] in ('"', "[", "`") or cand.lower() not in _FROM_CLAUSE_KEYWORDS:
                    alias = cand
                    next_cur = m_item.end()
            refs.append((tbl, alias))
            m_comma = re.match(r"\s*,", clean[next_cur:]) if is_from else None
            if m_comma is not None:
                cur = next_cur + m_comma.end()
                pos = cur
            else:
                pos = next_cur
                break
    return refs


def _extract_col_literals(stmt: str) -> dict[str, str]:
    """Maps lowercased column names to folded string literals from `col = 'lit'` / `col LIKE 'lit'` predicates."""
    out: dict[str, str] = {}
    for m in _PRED_CMP_LIT_RE.finditer(_strip_sql_comments(stmt)):
        col_k = _unquote_sql_ident(m.group(1)).lower()
        lit_v = m.group(2).replace("''", "'").strip("%_")
        if lit_v:
            out.setdefault(col_k, fold_latin_accents(lit_v))
    return out


def _extract_filter_predicates(stmt: str) -> tuple[set[str], list[str]]:
    """Extracts column identifier candidates and string literals appearing in `WHERE`/`ON`/`HAVING` clauses."""
    stmt = _strip_sql_comments(stmt)
    idents: set[str] = set()
    literals: list[str] = []
    in_pred = False
    depth = 0
    i = 0
    n = len(stmt)
    while i < n:
        ch = stmt[i]
        if ch == "'":
            i += 1
            buf: list[str] = []
            while i < n:
                if stmt[i] == "'":
                    if i + 1 < n and stmt[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(stmt[i])
                i += 1
            if in_pred:
                lit = "".join(buf)
                if lit:
                    literals.append(lit)
            continue
        if ch in ('"', "`", "["):
            end_q = "]" if ch == "[" else ch
            i += 1
            qbuf: list[str] = []
            while i < n:
                if stmt[i] == end_q:
                    if end_q != "]" and i + 1 < n and stmt[i + 1] == end_q:
                        qbuf.append(end_q)
                        i += 2
                        continue
                    i += 1
                    break
                qbuf.append(stmt[i])
                i += 1
            if in_pred and qbuf:
                idents.add("".join(qbuf).lower())
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if _is_ident_char(ch) and not ch.isdigit():
            j = i + 1
            while j < n and _is_ident_char(stmt[j]):
                j += 1
            tok = stmt[i:j].lower()
            if tok in ("where", "on", "having"):
                in_pred = True
            elif depth == 0 and in_pred and tok in ("group", "order", "limit", "window", "union", "intersect", "except"):
                in_pred = False
            elif in_pred:
                idents.add(tok)
            i = j
            continue
        i += 1
    return idents, literals
_IDENT_TOKEN = re.compile(r"[a-z_][a-z0-9_]*")
_SPACES = re.compile(r"\s+")
_MANIFEST_COLS = "source_alias, source_id, original_file, table_name, sheet_or_member, row_count, title, unit, columns"
_MANIFEST_DDL = """
CREATE TABLE _manifest (
    source_alias TEXT NOT NULL,
    source_id TEXT NOT NULL,
    original_file TEXT NOT NULL,
    table_name TEXT NOT NULL,
    sheet_or_member TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    title TEXT NOT NULL,
    unit TEXT NOT NULL,
    columns TEXT NOT NULL
)
"""


@dataclass(frozen=True)
class SessionTable:
    sql_name: str
    source_alias: str
    source_id: str
    original_file: str
    meta: TableMeta


@dataclass(frozen=True)
class ProvenanceItem:
    source_id: str
    locator: Locator
    claim: str


@dataclass(frozen=True)
class SqlResult:
    ok: bool
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[object, ...], ...] = ()
    truncated: bool = False
    error_code: str = ""
    error_message: str = ""
    empty_hint: str = ""


@dataclass(frozen=True)
class SqlRepair:
    """One unambiguous repair of a failing query (package B, 25.11.2026): the repaired query and what changed in it;
    or, without a query, only a hint for the model."""
    query: str = ""
    note: str = ""
    hint: str = ""


@dataclass(frozen=True)
class SqlEmptyDiagnosis:
    """Why a SELECT returned no row (package E1, 29.11.2026): the conditions of its WHERE that alone match no row;
    the query with the one stored value that each of them means, with the note of what changed, when there is one;
    and the hint that names the conditions with the stored values closest to them."""
    conditions: tuple[str, ...] = ()
    query: str = ""
    note: str = ""
    hint: str = ""


# A table after FROM or JOIN, quoted or not; unquoted it may be a file name with a path.
_FROM_TARGET_RE = re.compile(r"\b(?:from|join)\s+(?P<target>\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[\w./\\\-]+)",
                             re.IGNORECASE)
_FENCES_RE = re.compile(r"^\s*```[A-Za-z]*\s*\n?(?P<sql>.*?)\n?\s*```\s*$", re.DOTALL)
_SQL_STRING_RE = re.compile(r"'(?:[^']|'')*'")
# A clause after the last unclosed "(": closing it at the end would change the grouping (review 1, 25.11.2026).
_CLAUSE_AFTER_RE = re.compile(r"\b(?:and|or|from|where|group|order|having|limit|union)\b", re.IGNORECASE)


def _file_key(name: str) -> str:
    """A file name without its folders, as an identifier: "sources/Parks 2020.csv" is "parks_2020_csv"."""
    return sanitize_ident(name.replace("\\", "/").rsplit("/", 1)[-1], "file")


def _replace_outside_literals(sql: str, pattern: re.Pattern[str], new: str | Callable[[re.Match[str]], str]) -> str:
    """`sql` with `pattern` replaced by `new` everywhere but in its text literals."""
    out: list[str] = []
    last = 0
    for literal in _SQL_STRING_RE.finditer(sql):
        out.append(pattern.sub(new, sql[last:literal.start()]))
        out.append(literal[0])
        last = literal.end()
    out.append(pattern.sub(new, sql[last:]))
    return "".join(out)


def _other_column(first: str, second: str) -> bool:
    """True when two alike column names still name other things (review 1, 25.11.2026): their digits differ
    ("area_2021", "area_2020"), or one is the other and a whole "_word" ("approval_date_iso", "approval_date")."""
    shorter, longer = sorted((first, second), key=len)
    return (re.findall(r"\d+", first) != re.findall(r"\d+", second)
            or re.fullmatch(rf"{re.escape(shorter)}_[^\W_]+", longer) is not None)


# A part of a column name: a run of letters or of digits (package E2, 29.11.2026).
_WIDE_PART_RE = re.compile(r"[^\W\d_]+|\d+")
_QUARTER_WORDS = ("q", "quarter")
# Words that tell nothing about a column (review 1 of E2, 29.11.2026): the prefix "c" that sanitize_ident gives a name
# that starts with a digit, and the words of a quarter.
_WIDE_EMPTY_WORDS = frozenset({"c", *_QUARTER_WORDS})
_WIDE_LETTER_RE = re.compile(r"[^\W\d_]")


def _wide_parts(name: str) -> tuple[frozenset[str], frozenset[str]]:
    """The numbers of a column name (a year as its four digits, a quarter as "Q1" to "Q4", any other number without
    its leading zeros) and its other words, case and separators aside (package E2, 29.11.2026): "Q1_2023",
    "2023 quarter 1" and "c_2023_q1" all have the numbers {"2023", "Q1"}. The words leave out "c", "q" and
    "quarter"."""
    parts = _WIDE_PART_RE.findall(name.lower())
    numbers: set[str] = set()
    words: set[str] = set()
    i = 0
    while i < len(parts):
        part = parts[i]
        following = parts[i + 1] if i + 1 < len(parts) else ""
        if part in _QUARTER_WORDS and following in ("1", "2", "3", "4"):
            numbers.add(f"Q{following}")
            i += 2
            continue
        if part.isdigit():
            numbers.add(part if len(part) == 4 else str(int(part)))
        elif part not in _WIDE_EMPTY_WORDS:
            words.add(part)
        i += 1
    return frozenset(numbers), frozenset(words)


def _periods(numbers: frozenset[str]) -> frozenset[str]:
    """The years and quarters among the numbers of a column name."""
    return frozenset(n for n in numbers if n.startswith("Q") or len(n) == 4)


def _wide_candidates(bad: str, columns: Iterable[str]) -> list[str]:
    """The columns with exactly the numbers of `bad`, which must hold a year or a quarter, and exactly its words, in
    any order (package E2, its review 1 and the decision of 29.11.2026); none for a name without a year or quarter."""
    numbers, words = _wide_parts(bad)
    if not _periods(numbers):
        return []
    found: list[str] = []
    for column in columns:
        col_numbers, col_words = _wide_parts(column)
        if col_numbers == numbers and col_words == words:
            found.append(column)
    return found


def _wide_hint(bad: str, columns: list[str], limit: int) -> str:
    """For a column name with a year or quarter and no one column to replace it (package E2, 29.11.2026): the exact
    names of the columns with all its years and quarters or, when none has them, of the columns with any year or
    quarter, at most `limit` of them; empty when there is none or `limit` is 0."""
    periods = _periods(_wide_parts(bad)[0])
    if not periods or limit <= 0:
        return ""
    label = " ".join(sorted(periods, key=lambda p: (p.startswith("Q"), p)))
    having = [c for c in columns if periods <= _wide_parts(c)[0]]
    if having:
        head = f"No single column matches {bad}; the columns with {label}: "
    else:
        having = [c for c in columns if _periods(_wide_parts(c)[0])]
        head = f"No column has {label}; the columns with a year or quarter: "
    if not having:
        return ""
    more = f" (and {len(having) - limit} more)" if len(having) > limit else ""
    return f"{head}{', '.join(having[:limit])}{more}."


def _replace_column(query: str, bad: str, column: str) -> SqlRepair:
    """`query` with the unknown column `bad`, quoted or not, replaced by `column` outside its text literals."""
    repaired = _replace_outside_literals(query, re.compile(rf'(?<![\w"])(?:"{re.escape(bad)}"|{re.escape(bad)})'
                                                           rf'(?![\w"])', re.IGNORECASE), column)
    return SqlRepair(repaired, f"replaced {bad} with {column}")


def _repair_syntax(query: str) -> SqlRepair | None:
    """Markdown fences or a stray trailing "}" removed, or the one closing parenthesis a query misses added at its
    end; None when none of them fits."""
    fenced = _FENCES_RE.match(query)
    if fenced is not None:
        return SqlRepair(fenced["sql"].strip(), "removed the Markdown fences")
    code = _SQL_STRING_RE.sub("''", query)
    body = query.rstrip().rstrip(";").rstrip()
    if body.endswith("}") and code.count("}") > code.count("{"):
        return SqlRepair(body.rstrip("}").rstrip(), "removed a stray trailing }")
    if code.count("(") == code.count(")") + 1 and not _CLAUSE_AFTER_RE.search(code[_last_unclosed(code):]):
        return SqlRepair(f"{body})", "added a missing closing parenthesis at the end")
    return None


def _last_unclosed(code: str) -> int:
    """The place of the last "(" of `code` that no ")" closes; `code` has one such."""
    opened: list[int] = []
    for place, ch in enumerate(code):
        if ch == "(":
            opened.append(place)
        elif ch == ")" and opened:
            opened.pop()
    return opened[-1]


def _split_statements(sql: str) -> list[str]:
    """Splits semicolon-separated SQL statements outside quoted/bracketed literals and SQL comments."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    in_bracket = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                i += 1
                in_block_comment = False
        elif in_bracket:
            buf.append(ch)
            if ch == "]":
                in_bracket = False
        elif quote is not None:
            buf.append(ch)
            if ch == quote:
                if nxt == quote:
                    buf.append(nxt)
                    i += 1
                else:
                    quote = None
        elif ch == "-" and nxt == "-":
            buf.append(ch)
            buf.append(nxt)
            i += 1
            in_line_comment = True
        elif ch == "/" and nxt == "*":
            buf.append(ch)
            buf.append(nxt)
            i += 1
            in_block_comment = True
        elif ch == "[":
            in_bracket = True
            buf.append(ch)
        elif ch in ("'", '"', "`"):
            quote = ch
            buf.append(ch)
        elif ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                parts.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _row_bytes(row: tuple[object, ...]) -> int:
    total = 0
    for val in row:
        if isinstance(val, str):
            total += len(val.encode("utf-8"))
        elif isinstance(val, bytes):
            total += len(val)
        else:
            total += 16
    return total


def _clean_claim(text: str, limit: int) -> str:
    cleaned = _SPACES.sub(" ", text.replace("|", "/")).strip()
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit + 1].rfind(" ")
    return (cleaned[:cut] if cut > 0 else cleaned[:limit]).rstrip()


def _inner_locator(meta: TableMeta, row_num: int | None, col_ref: str = "") -> InnerLocator:
    kind = meta.locator_kind.removeprefix("member_")
    if kind == "row":
        return Row(row_num) if row_num is not None and row_num >= 1 else Header()
    if kind == "table_row":
        name = meta.sheet_name or meta.original_name
        return TableRow(name, row_num) if row_num is not None and row_num >= 1 else TableHeader(name)
    if kind == "html_table":
        table_no = meta.sheet_name or "1"
        if row_num is None or row_num < 1:
            return TableHeader(table_no)
        if col_ref and can_format(TableCell(table_no, row_num, col_ref)):
            return TableCell(table_no, row_num, col_ref)
        return TableRow(table_no, row_num)
    if kind == "pdf_table":
        p_str, t_str = (meta.sheet_name or "1:1").split(":", 1)
        page_no, tbl_no = int(p_str), int(t_str)
        if row_num is not None and row_num >= 1:
            return PageTableRow(page_no, tbl_no, row_num)
        return PageTable(page_no, tbl_no)
    if kind == "feature":
        return Feature(row_num if row_num is not None and row_num >= 1 else max(meta.sample_row, 1))
    if kind == "entity":
        return Entity(row_num if row_num is not None and row_num >= 1 else max(meta.sample_row, 1))
    if kind == "pointer_prefix":
        return Pointer(meta.pointer_prefix)
    if kind == "pointer":
        if row_num is not None and row_num >= 0:
            return Pointer((*meta.pointer_prefix, str(row_num)))
        return Pointer(meta.pointer_prefix)
    if kind == "sheet_row":
        return SheetRow(meta.sheet_name, row_num if row_num is not None and row_num >= 1 else max(meta.sample_row, 1))
    return Cell(meta.sheet_name, meta.sample_cell or f"A{max(meta.sample_row, 1)}")


def _make_locator(meta: TableMeta, row_num: int | None, col_ref: str = "") -> Locator:
    inner = _inner_locator(meta, row_num, col_ref)
    if meta.member_path:
        return Member(meta.member_path, inner)
    return inner


def _assign_sql_names(items: Sequence[tuple[str, SourceSql]]) -> list[tuple[str, SourceSql, TableMeta, str]]:
    """Assigns clean unique SQL names; collides only get prefixed with their source alias."""
    raw_counts = Counter(tbl.name for _, src in items for tbl in src.tables)
    used: set[str] = {"_manifest", "_sql_meta", "_sql_source"}
    assigned: list[tuple[str, SourceSql, TableMeta, str]] = []
    for alias, src in items:
        for tbl in src.tables:
            base = tbl.name if raw_counts[tbl.name] == 1 else sanitize_ident(f"{alias}_{tbl.name}", "table")
            cand = base
            n = 2
            while cand in used:
                cand = f"{base}_{n}"
                n += 1
            used.add(cand)
            assigned.append((alias, src, tbl, cand))
    return assigned


def _extract_question_candidates(question: str, max_cands: int) -> tuple[dict[str, str], dict[str, str]]:
    """Returns `(high_precision_folded_to_raw, low_1gram_folded_to_raw)` without domain word lists.

    - `high_precision`: quoted strings, multi-word 2..4-grams, letter+digit codes (`NO2`, `B2`), ALL-CAPS acronyms,
      and mid-sentence capitalized proper nouns (`Espoo`, `Центар`). Pure numbers and `<digit>...` thresholds excluded.
    - `low_1gram`: lowercase unquoted single words (`len >= 4`, non-numeric, non-SQL-aggregate) for rare/stem matching.
    """
    high: dict[str, str] = {}
    low1: dict[str, str] = {}

    for m_q in re.finditer(r"['\"\u201c\u201e«]([^'\"\u201d\u201f»\n]{2,60})['\"\u201d\u201f»]", question):
        qtxt = m_q.group(1).strip()
        if qtxt and not qtxt.isdigit():
            high.setdefault(fold_latin_accents(qtxt), qtxt)

    for m_tok in re.finditer(r"[^\s,;()\"'?!]+", question):
        tok = m_tok.group(0).strip(".,;:()[]\"'?!")
        if len(tok) >= 2 and any(ch.isalpha() for ch in tok) and any(ch.isdigit() for ch in tok):
            if tok[0].isalpha() or any(ch.isupper() for ch in tok) or any(sep in tok for sep in ("/", "-", "_")):
                high.setdefault(fold_latin_accents(tok), tok)

    word_matches = [(m.group(0), m.start()) for m in re.finditer(r"[^\W_]+", question)]
    words = [w for w, _ in word_matches]
    for ng in (2, 3, 4):
        for i in range(len(words) - ng + 1):
            gram_words = words[i:i + ng]
            if all(w.isdigit() for w in gram_words):
                continue
            phrase = " ".join(gram_words)
            high.setdefault(fold_latin_accents(phrase), phrase)
            if len(high) >= max_cands:
                break

    for w, pos in word_matches:
        if w.isdigit() or any(ch.isdigit() for ch in w):
            continue
        folded = fold_latin_accents(w)
        before = question[:pos].rstrip()
        is_sent_start = (not before) or before[-1] in ".?!:\n"
        if (len(w) >= 2 and w.isupper() and any(c.isalpha() for c in w)) or (
            len(w) >= 3 and w[0].isupper() and not is_sent_start
        ):
            high.setdefault(folded, w)
        elif len(folded) >= 4 and folded not in _SQL_AGG_WORDS:
            low1.setdefault(folded, w)

    if len(high) > max_cands:
        high = dict(list(high.items())[:max_cands])
    if len(low1) > max_cands:
        low1 = dict(list(low1.items())[:max_cands])
    return high, low1


def _idx_join_on(lhs_expr: str, lhs_type: str, rhs_col_expr: str, rhs_type: str) -> str:
    if lhs_type == rhs_type:
        return f"{rhs_col_expr} = {lhs_expr}"
    if rhs_type == "TEXT":
        return f"{rhs_col_expr} = CAST({lhs_expr} AS TEXT)"
    if rhs_type == "INTEGER":
        return f"{rhs_col_expr} = CAST({lhs_expr} AS INTEGER)"
    return f"CAST({rhs_col_expr} AS TEXT) = CAST({lhs_expr} AS TEXT)"


def _gtfs_iso_date_sql(col_expr: str) -> str:
    txt = f"trim(CAST({col_expr} AS TEXT))"
    return (
        f"CASE WHEN length({txt}) = 8 "
        f"THEN substr({txt}, 1, 4) || '-' || substr({txt}, 5, 2) || '-' || substr({txt}, 7, 2) "
        f"ELSE substr({txt}, 1, 10) END"
    )


def _gtfs_table_stem(st: SessionTable) -> str:
    if st.meta.member_path:
        return sanitize_ident(Path(st.meta.member_path).stem, "table")
    return st.meta.name.lower()


class SqlSession:
    """One read-only multi-source SQLite session for a single question."""

    def __init__(
        self,
        sources: Sequence[tuple[str, SourceSql]],
        *,
        max_rows: int = 50,
        timeout_ms: int = 5000,
        max_attach_sources: int = MAX_ATTACH_SOURCES,
        progress_steps: int = _PROGRESS_STEPS,
        max_row_cites: int = _MAX_ROW_CITES,
        max_statements: int = _MAX_STATEMENTS,
        max_sql_length: int = _MAX_SQL_LENGTH,
        max_value_bytes: int = _MAX_VALUE_BYTES,
        max_result_bytes: int = _MAX_RESULT_BYTES,
        expr_depth_limit: int = _EXPR_DEPTH_LIMIT,
        empty_hint_max_tables: int = _EMPTY_HINT_MAX_TABLES,
        empty_hint_max_cols: int = _EMPTY_HINT_MAX_COLS,
        empty_hint_max_vals: int = _EMPTY_HINT_MAX_VALS,
        empty_hint_max_chars: int = _EMPTY_HINT_MAX_CHARS,
        link_max_cands: int = _LINK_MAX_CANDS,
        link_max_tables: int = _LINK_MAX_TABLES,
        link_max_cols: int = _LINK_MAX_COLS,
        link_max_val_chars: int = _LINK_MAX_VAL_CHARS,
        link_max_vm_steps: int = _DEFAULT_LINK_MAX_VM_STEPS,
        execute_max_vm_steps: int = _DEFAULT_EXECUTE_MAX_VM_STEPS,
        join_min_shared: int = _JOIN_MIN_SHARED,
        join_min_overlap: float = _JOIN_MIN_OVERLAP,
        value_linking: bool = True,
        distinct_sample_rows: int = _DEFAULT_DISTINCT_SAMPLE_ROWS,
        error_max_cols: int = _DEFAULT_ERROR_MAX_COLS,
        gtfs_max_span_days: int = _DEFAULT_GTFS_MAX_SPAN_DAYS,
        link_probe_max_rows: int = _DEFAULT_LINK_PROBE_MAX_ROWS,
        key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
        key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
        key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
        gtfs_trips_view: bool = True,
        gtfs_indexes: bool = True,
        long_tables: bool = True,
        long_table_views: bool = True,
        long_view_max_rows: int = 2000,
        long_max_keys: int = 16,
        long_max_wide_cols: int = 48,
        long_max_eav_cols: int = 24,
        long_max_ent_cands: int = 12,
        long_year_min_ratio: float = 1.5,
        long_year_min_distinct: float = 0.85,
        long_eav_min_ratio: float = 1.8,
        long_eav_min_distinct: float = 0.9,
        long_eav_min_avg_keys: float = 2.0,
        long_eav_min_grid_fill: float = 2.0 / 3.0,
        long_eav_min_repeat_share: float = 0.5,
        spatial_functions: bool = True,
        spatial_max_seg_ops: int = 100000,
        spatial_cache_max_vertices: int = 200000,
        spatial_geodesic_fine_pairs: int = 2500,
        spatial_bare_proj_min_coord: float = 1000.0,
        schema_max_tokens: int = 4500,
        schema_full_budget_share: float = DEFAULT_FULL_BUDGET_SHARE,
        packing: PackingSettings | None = None,
        default_crs: str | None = None,
        crs_marks: Sequence[str] = (),
    ) -> None:
        self.max_rows = max_rows
        self.timeout_ms = timeout_ms
        self.max_attach_sources = max_attach_sources
        self.progress_steps = progress_steps
        self.max_row_cites = max_row_cites
        self.max_statements = max_statements
        self.max_sql_length = max_sql_length
        self.max_value_bytes = max_value_bytes
        self.max_result_bytes = max_result_bytes
        self.expr_depth_limit = expr_depth_limit
        self.empty_hint_max_tables = empty_hint_max_tables
        self.empty_hint_max_cols = empty_hint_max_cols
        self.empty_hint_max_vals = empty_hint_max_vals
        self.empty_hint_max_chars = empty_hint_max_chars
        self.link_max_cands = link_max_cands
        self.link_max_tables = link_max_tables
        self.link_max_cols = link_max_cols
        self.link_max_val_chars = link_max_val_chars
        self.link_max_vm_steps = link_max_vm_steps
        self.execute_max_vm_steps = execute_max_vm_steps
        self.join_min_shared = join_min_shared
        self.join_min_overlap = join_min_overlap
        self.value_linking = value_linking
        self.distinct_sample_rows = distinct_sample_rows
        self.error_max_cols = error_max_cols
        self.gtfs_max_span_days = gtfs_max_span_days
        self.link_probe_max_rows = link_probe_max_rows
        self.key_exact_names = key_exact_names
        self.key_suffixes = key_suffixes
        self.key_prefixes = key_prefixes
        self.gtfs_trips_view = gtfs_trips_view
        self.gtfs_indexes = gtfs_indexes
        self.long_tables_enabled = long_tables
        self.long_table_views = long_table_views
        self.long_view_max_rows = long_view_max_rows
        self.long_max_keys = long_max_keys
        self.long_max_wide_cols = long_max_wide_cols
        self.long_max_eav_cols = long_max_eav_cols
        self.long_max_ent_cands = long_max_ent_cands
        self.long_year_min_ratio = long_year_min_ratio
        self.long_year_min_distinct = long_year_min_distinct
        self.long_eav_min_ratio = long_eav_min_ratio
        self.long_eav_min_distinct = long_eav_min_distinct
        self.long_eav_min_avg_keys = long_eav_min_avg_keys
        self.long_eav_min_grid_fill = long_eav_min_grid_fill
        self.long_eav_min_repeat_share = long_eav_min_repeat_share
        self.spatial_functions = spatial_functions
        self.spatial_max_seg_ops = spatial_max_seg_ops
        self.spatial_cache_max_vertices = spatial_cache_max_vertices
        self.spatial_geodesic_fine_pairs = spatial_geodesic_fine_pairs
        self.spatial_bare_proj_min_coord = spatial_bare_proj_min_coord
        self.schema_max_tokens = schema_max_tokens
        self.schema_full_budget_share = schema_full_budget_share
        self.packing = packing if packing is not None else load_packing_settings()
        self.default_crs = default_crs
        self._crs_marks: list[str] = list(dict.fromkeys(crs_marks))
        self._conn: sqlite3.Connection | None = None
        self._spatial_cache: object | None = None
        self._tables: list[SessionTable] = []
        self._helper_views: list[tuple[str, tuple[str, ...], str]] = []
        self._gtfs_raw_tables: set[str] = set()
        self._long_tables: dict[str, LongTableInfo] = {}
        self._lookup: dict[tuple[str, str], SessionTable] = {}
        self._current_read: list[SessionTable] = []
        self._current_read_cols: set[tuple[str, str]] = set()
        self._query_batches: list[tuple[bool, list[ProvenanceItem]]] = []
        self._sources = [(alias, src) for alias, src in sources if src.db_path is not None and src.tables]

    @property
    def tables(self) -> tuple[SessionTable, ...]:
        return tuple(self._tables)

    @property
    def helper_views(self) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        return tuple(self._helper_views)

    @property
    def gtfs_raw_tables(self) -> frozenset[str]:
        return frozenset(self._gtfs_raw_tables)

    @property
    def long_tables(self) -> Mapping[str, LongTableInfo]:
        return dict(self._long_tables)

    @property
    def crs_marks(self) -> tuple[str, ...]:
        return tuple(self._crs_marks)

    def __enter__(self) -> "SqlSession":
        conn = sqlite3.connect("file::memory:", uri=True)
        self._conn = conn
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, self.max_sql_length)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, self.max_value_bytes)
        conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, self.expr_depth_limit)
        conn.create_function("time_to_sec", 1, parse_hms_seconds, deterministic=True)
        if self.spatial_functions:
            from genai_skopje.sql.spatial import SpatialCache, register_spatial_functions
            sp_cache = SpatialCache(max_vertices=self.spatial_cache_max_vertices)
            self._spatial_cache = sp_cache
            register_spatial_functions(
                conn,
                default_crs=self.default_crs,
                max_seg_ops=self.spatial_max_seg_ops,
                max_cache_vertices=self.spatial_cache_max_vertices,
                geodesic_fine_pairs=self.spatial_geodesic_fine_pairs,
                bare_proj_min_coord=self.spatial_bare_proj_min_coord,
                cache=sp_cache,
            )
            self._crs_marks = list(dict.fromkeys((*self._crs_marks, *sp_cache.marks)))
        conn.execute(_MANIFEST_DDL)

        # Prioritize largest sources for zero-copy read-only ATTACH; overflow small sources copy into :memory:.
        ranked = sorted(
            range(len(self._sources)),
            key=lambda i: sum(t.row_count for t in self._sources[i][1].tables),
            reverse=True,
        )
        attach_indices = set(ranked[:self.max_attach_sources])
        attached_db: dict[int, str] = {}
        for slot, idx in enumerate(sorted(attach_indices)):
            _, src = self._sources[idx]
            assert src.db_path is not None
            db_alias = f"db_{slot}"
            uri = f"{src.db_path.resolve().as_uri()}?mode=ro&immutable=1"
            conn.execute(f"ATTACH DATABASE ? AS {db_alias}", (uri,))
            attached_db[idx] = db_alias

        src_index = {src.source_id: idx for idx, (_, src) in enumerate(self._sources)}
        assigned = _assign_sql_names(self._sources)
        overflow_seq = 0
        for alias, src, meta, sql_name in assigned:
            idx = src_index[src.source_id]
            st = SessionTable(sql_name, alias, src.source_id, src.original_file, meta)
            self._tables.append(st)
            if idx in attached_db:
                db_alias = attached_db[idx]
                conn.execute(
                    f"CREATE TEMP VIEW {_quote(sql_name)} AS SELECT * FROM {db_alias}.{_quote(meta.name)}"
                )
                self._lookup[(db_alias, meta.name)] = st
            else:
                assert src.db_path is not None
                ov_name = f"_ov_{overflow_seq}"
                overflow_seq += 1
                self._copy_table_into_memory(conn, src.db_path, meta, ov_name, gtfs_indexes=self.gtfs_indexes)
                conn.execute(f"CREATE TEMP VIEW {_quote(sql_name)} AS SELECT * FROM main.{_quote(ov_name)}")
                self._lookup[("main", ov_name)] = st

            cols_str = ", ".join(f"{c.name} ({c.sql_type})" for c in meta.columns)
            sheet_or_member = meta.member_path or meta.sheet_name or meta.original_name
            conn.execute(
                "INSERT INTO _manifest VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (alias, src.source_id, src.original_file, sql_name, sheet_or_member, meta.row_count,
                 meta.title, meta.unit, cols_str),
            )

        self._register_gtfs_views(conn)
        if self.long_tables_enabled:
            from genai_skopje.sql.shape import analyze_long_tables, register_wide_views
            src_db_paths = {
                src.source_id: src.db_path for _, src in self._sources if src.db_path is not None
            }
            self._long_tables = analyze_long_tables(
                conn,
                self._tables,
                source_db_paths=src_db_paths,
                gtfs_raw_tables=frozenset(self._gtfs_raw_tables),
                long_tables=True,
                long_max_keys=self.long_max_keys,
                long_max_eav_cols=self.long_max_eav_cols,
                long_max_ent_cands=self.long_max_ent_cands,
                long_year_min_ratio=self.long_year_min_ratio,
                long_year_min_distinct=self.long_year_min_distinct,
                long_eav_min_ratio=self.long_eav_min_ratio,
                long_eav_min_distinct=self.long_eav_min_distinct,
                long_eav_min_avg_keys=self.long_eav_min_avg_keys,
                long_eav_min_grid_fill=self.long_eav_min_grid_fill,
                long_eav_min_repeat_share=self.long_eav_min_repeat_share,
                sample_limit=max(self.distinct_sample_rows, 500),
                key_exact_names=self.key_exact_names,
                key_suffixes=self.key_suffixes,
                key_prefixes=self.key_prefixes,
            )
            used_vnames = (
                {t.sql_name.lower() for t in self._tables}
                | {v[0].lower() for v in self._helper_views}
                | {"_manifest", "_sql_meta", "_sql_source"}
            )
            self._helper_views.extend(
                register_wide_views(
                    conn,
                    self._tables,
                    self._long_tables,
                    used_names=used_vnames,
                    long_table_views=self.long_table_views,
                    long_view_max_rows=self.long_view_max_rows,
                    long_max_keys=self.long_max_keys,
                    long_max_wide_cols=self.long_max_wide_cols,
                    schema_max_tokens=self.schema_max_tokens,
                    schema_full_budget_share=self.schema_full_budget_share,
                    packing=self.packing,
                    key_exact_names=self.key_exact_names,
                    key_suffixes=self.key_suffixes,
                    key_prefixes=self.key_prefixes,
                )
            )
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(self._authorizer)
        return self

    def _register_gtfs_views(self, conn: sqlite3.Connection) -> None:
        used_names = {t.sql_name.lower() for t in self._tables} | {"_manifest", "_sql_meta", "_sql_source"}
        by_src: dict[str, list[SessionTable]] = {}
        for st in self._tables:
            by_src.setdefault(st.source_id, []).append(st)

        gtfs_groups: list[tuple[str, list[SessionTable]]] = []
        loose: list[SessionTable] = []
        stem_fn = _gtfs_table_stem if self.gtfs_trips_view else (lambda t: t.meta.name.lower())
        for tbls in by_src.values():
            by_dir: dict[str, list[SessionTable]] = {}
            for t in tbls:
                parent = (
                    Path(t.meta.member_path).parent.as_posix().strip("./")
                    if (self.gtfs_trips_view and t.meta.member_path) else ""
                )
                by_dir.setdefault(parent, []).append(t)
            valid_subs: list[tuple[str, list[SessionTable]]] = []
            for parent, sub_tbls in by_dir.items():
                rnames = {stem_fn(t) for t in sub_tbls}
                if len(sub_tbls) > 1 and (
                    {"trips", "stop_times"} <= rnames or bool({"calendar", "calendar_dates"} & rnames)
                ):
                    valid_subs.append((parent, sub_tbls))
                else:
                    loose.extend(sub_tbls)
            if len(valid_subs) >= 2:
                for parent, sub_tbls in valid_subs:
                    raw_al = Path(parent).name if parent else sub_tbls[0].source_alias
                    gtfs_groups.append((sanitize_ident(raw_al.lower(), "feed"), sub_tbls))
            elif len(valid_subs) == 1:
                _, sub_tbls = valid_subs[0]
                al = (
                    sanitize_ident(sub_tbls[0].source_alias.lower(), "feed")
                    if self.gtfs_trips_view else sub_tbls[0].source_alias.lower()
                )
                gtfs_groups.append((al, sub_tbls))
        if loose:
            loose_counts = Counter(stem_fn(t) for t in loose)
            loose_names = set(loose_counts)
            if ({"trips", "stop_times"} <= loose_names or bool({"calendar", "calendar_dates"} & loose_names)) and all(
                loose_counts.get(k, 0) <= 1
                for k in ("trips", "stop_times", "routes", "stops", "calendar", "calendar_dates")
            ):
                loose_al = sanitize_ident(loose[0].source_alias.lower(), "feed") if self.gtfs_trips_view else ""
                gtfs_groups.append((loose_al, loose))

        multi_gtfs = len(gtfs_groups) > 1
        used_prefixes: set[str] = set()
        for grp_alias, tbls in gtfs_groups:
            if self.gtfs_trips_view and multi_gtfs:
                cand_al = grp_alias or sanitize_ident(tbls[0].source_alias.lower(), "feed")
                if cand_al in used_prefixes:
                    cand_al = sanitize_ident(f"{tbls[0].source_alias.lower()}_{cand_al}", "feed")
                used_prefixes.add(cand_al)
                alias_pfx = f"{cand_al}_"
            else:
                alias_pfx = f"{grp_alias}_" if (multi_gtfs and grp_alias) else ""

            raw_map: dict[str, SessionTable] = {}
            for t in tbls:
                raw_map.setdefault(stem_fn(t), t)
            col_map = {k: {c.name.lower(): c for c in t.meta.columns} for k, t in raw_map.items()}

            cal = raw_map.get("calendar")
            cal_cols = col_map.get("calendar", {})
            has_cal = cal is not None and cal.meta.row_count > 0 and {
                "service_id", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
                "start_date", "end_date",
            } <= set(cal_cols)

            cal_d = raw_map.get("calendar_dates")
            cal_d_cols = col_map.get("calendar_dates", {})
            has_cal_d = cal_d is not None and cal_d.meta.row_count > 0 and {
                "service_id", "date", "exception_type",
            } <= set(cal_d_cols)

            sid_cols = [
                c.sql_type
                for c in (
                    col_map.get("trips", {}).get("service_id"),
                    cal_cols.get("service_id") if has_cal else None,
                    cal_d_cols.get("service_id") if has_cal_d else None,
                )
                if c is not None and c.sql_type in ("INTEGER", "TEXT")
            ]
            if self.gtfs_trips_view:
                sid_cast_type = "INTEGER" if (sid_cols and all(tp == "INTEGER" for tp in sid_cols)) else "TEXT"
            else:
                # Off, the type of the first of trips, calendar and calendar_dates, as before round 019 (round 019b).
                sid_cast_type = sid_cols[0] if sid_cols else "TEXT"

            trips = raw_map.get("trips")
            stimes = raw_map.get("stop_times")
            tr_cols = col_map.get("trips", {})
            st_cols = col_map.get("stop_times", {})

            if (
                self.gtfs_trips_view
                and trips is not None
                and stimes is not None
                and "trip_id" in tr_cols
                and {"trip_id", "stop_id"} <= set(st_cols)
            ):
                v_tr = f"{alias_pfx}gtfs_trips"
                if v_tr not in used_names:
                    used_names.add(v_tr)
                    self._build_gtfs_trips_view(
                        conn, v_tr, trips, stimes, tr_cols, st_cols, raw_map, col_map, sid_cast_type,
                    )
                    self._gtfs_raw_tables.add(trips.sql_name)
                    self._gtfs_raw_tables.add(stimes.sql_name)

            if has_cal or has_cal_d:
                v_act = f"{alias_pfx}gtfs_active_services"
                if v_act not in used_names:
                    used_names.add(v_act)
                    if self.gtfs_trips_view:
                        if has_cal and cal is not None:
                            self._gtfs_raw_tables.add(cal.sql_name)
                        if has_cal_d and cal_d is not None:
                            self._gtfs_raw_tables.add(cal_d.sql_name)
                    cal_truncated = False
                    if has_cal:
                        assert cal is not None
                        q_cal = _quote(cal.sql_name)
                        s_iso = _gtfs_iso_date_sql("c.start_date")
                        e_iso = _gtfs_iso_date_sql("c.end_date")
                        any_day = (
                            "(CAST(c.monday AS INTEGER) = 1 OR CAST(c.tuesday AS INTEGER) = 1 OR "
                            "CAST(c.wednesday AS INTEGER) = 1 OR CAST(c.thursday AS INTEGER) = 1 OR "
                            "CAST(c.friday AS INTEGER) = 1 OR CAST(c.saturday AS INTEGER) = 1 OR "
                            "CAST(c.sunday AS INTEGER) = 1)"
                        )
                        span_row = conn.execute(
                            f"SELECT CAST(julianday(MAX({e_iso})) - julianday(MIN({s_iso})) AS INTEGER) "
                            f"FROM {q_cal} c WHERE c.start_date IS NOT NULL AND c.end_date IS NOT NULL AND {any_day}"
                        ).fetchone()
                        cal_truncated = (
                            span_row is not None and span_row[0] is not None
                            and int(span_row[0]) > self.gtfs_max_span_days
                        )
                        cte = (
                            f"WITH RECURSIVE _bounds(min_d, max_d) AS ("
                            f"SELECT MIN(s_i), MIN(MAX(e_i), date(MIN(s_i), '+{self.gtfs_max_span_days} days')) "
                            f"FROM (SELECT {s_iso} AS s_i, {e_iso} AS e_i FROM {q_cal} c "
                            f"WHERE c.start_date IS NOT NULL AND c.end_date IS NOT NULL AND {any_day})), "
                            f"_spine(d_iso) AS ("
                            f"SELECT min_d FROM _bounds WHERE min_d IS NOT NULL AND max_d IS NOT NULL AND min_d <= max_d "
                            f"UNION ALL SELECT date(d_iso, '+1 day') FROM _spine, _bounds WHERE d_iso < max_d), "
                            f"_cal_act(service_id, service_date, iso_date) AS ("
                            f"SELECT CAST(c.service_id AS {sid_cast_type}), "
                            f"CAST(replace(s.d_iso, '-', '') AS INTEGER), CAST(s.d_iso AS TEXT) FROM {q_cal} c "
                            f"JOIN _spine s ON s.d_iso BETWEEN {s_iso} AND {e_iso} WHERE ("
                            f"(CAST(strftime('%w', s.d_iso) AS INTEGER) = 0 AND CAST(c.sunday AS INTEGER) = 1) OR "
                            f"(CAST(strftime('%w', s.d_iso) AS INTEGER) = 1 AND CAST(c.monday AS INTEGER) = 1) OR "
                            f"(CAST(strftime('%w', s.d_iso) AS INTEGER) = 2 AND CAST(c.tuesday AS INTEGER) = 1) OR "
                            f"(CAST(strftime('%w', s.d_iso) AS INTEGER) = 3 AND CAST(c.wednesday AS INTEGER) = 1) OR "
                            f"(CAST(strftime('%w', s.d_iso) AS INTEGER) = 4 AND CAST(c.thursday AS INTEGER) = 1) OR "
                            f"(CAST(strftime('%w', s.d_iso) AS INTEGER) = 5 AND CAST(c.friday AS INTEGER) = 1) OR "
                            f"(CAST(strftime('%w', s.d_iso) AS INTEGER) = 6 AND CAST(c.saturday AS INTEGER) = 1))) "
                        )
                        if has_cal_d:
                            assert cal_d is not None
                            q_cd = _quote(cal_d.sql_name)
                            cd_iso = _gtfs_iso_date_sql("cd.date")
                            body = (
                                f"SELECT CAST(u.service_id AS {sid_cast_type}) AS service_id, "
                                f"CAST(u.service_date AS INTEGER) AS service_date, "
                                f"CAST(u.iso_date AS TEXT) AS iso_date FROM ("
                                f"{cte}SELECT a.service_id, a.service_date, a.iso_date FROM _cal_act a "
                                f"WHERE NOT EXISTS (SELECT 1 FROM {q_cd} cd "
                                f"WHERE CAST(cd.service_id AS {sid_cast_type}) = a.service_id "
                                f"AND {cd_iso} = a.iso_date AND CAST(cd.exception_type AS INTEGER) = 2) "
                                f"UNION SELECT CAST(cd.service_id AS {sid_cast_type}), "
                                f"CAST(replace({cd_iso}, '-', '') AS INTEGER), CAST({cd_iso} AS TEXT) "
                                f"FROM {q_cd} cd WHERE cd.date IS NOT NULL AND CAST(cd.exception_type AS INTEGER) = 1"
                                f") u"
                            )
                        else:
                            body = (
                                f"{cte}SELECT CAST(service_id AS {sid_cast_type}) AS service_id, "
                                f"CAST(service_date AS INTEGER) AS service_date, "
                                f"CAST(iso_date AS TEXT) AS iso_date FROM _cal_act"
                            )
                    else:
                        assert cal_d is not None
                        q_cd = _quote(cal_d.sql_name)
                        cd_iso = _gtfs_iso_date_sql("cd.date")
                        body = (
                            f"SELECT DISTINCT CAST(cd.service_id AS {sid_cast_type}) AS service_id, "
                            f"CAST(replace({cd_iso}, '-', '') AS INTEGER) AS service_date, "
                            f"CAST({cd_iso} AS TEXT) AS iso_date "
                            f"FROM {q_cd} cd WHERE cd.date IS NOT NULL AND CAST(cd.exception_type AS INTEGER) = 1"
                        )
                    conn.execute(f"CREATE TEMP VIEW {_quote(v_act)} AS {body}")
                    act_desc = (
                        f"active GTFS services per date (calendar schedule truncated to {self.gtfs_max_span_days} days, "
                        f"incomplete; + calendar_dates +/- exceptions)"
                        if cal_truncated else
                        "active GTFS services per date (calendar weekday schedule + calendar_dates +/- exceptions)"
                    )
                    self._helper_views.append((v_act, ("service_id", "service_date", "iso_date"), act_desc))

            if trips is not None and stimes is not None and "trip_id" in tr_cols and {"trip_id", "stop_id"} <= set(st_cols):
                v_ts = f"{alias_pfx}gtfs_trip_stops"
                if v_ts not in used_names:
                    used_names.add(v_ts)
                    sel: list[str] = ["st.trip_id AS trip_id"]
                    vcols: list[str] = ["trip_id"]
                    joins: list[str] = []
                    tid_on = _idx_join_on("st.trip_id", st_cols["trip_id"].sql_type, "tr.trip_id", tr_cols["trip_id"].sql_type)
                    joins.append(f"JOIN {_quote(trips.sql_name)} tr ON {tid_on}")
                    if "service_id" in tr_cols:
                        sel.append("tr.service_id AS service_id")
                        vcols.append("service_id")
                    if "route_id" in tr_cols:
                        sel.append("tr.route_id AS route_id")
                        vcols.append("route_id")
                        routes = raw_map.get("routes")
                        rt_cols = col_map.get("routes", {})
                        if routes is not None and "route_id" in rt_cols:
                            rid_on = _idx_join_on(
                                "tr.route_id", tr_cols["route_id"].sql_type,
                                "rt.route_id", rt_cols["route_id"].sql_type,
                            )
                            joins.append(f"LEFT JOIN {_quote(routes.sql_name)} rt ON {rid_on}")
                            for rc in ("route_short_name", "route_long_name", "route_type"):
                                if rc in rt_cols:
                                    sel.append(f"rt.{_quote(rt_cols[rc].name)} AS {rc}")
                                    vcols.append(rc)
                    for tc in ("trip_headsign", "direction_id"):
                        if tc in tr_cols:
                            sel.append(f"tr.{_quote(tr_cols[tc].name)} AS {tc}")
                            vcols.append(tc)
                    if "stop_sequence" in st_cols:
                        sel.append(f"st.{_quote(st_cols['stop_sequence'].name)} AS stop_sequence")
                        vcols.append("stop_sequence")
                    sel.append(f"st.{_quote(st_cols['stop_id'].name)} AS stop_id")
                    vcols.append("stop_id")
                    stops = raw_map.get("stops")
                    sp_cols = col_map.get("stops", {})
                    if stops is not None and "stop_id" in sp_cols:
                        spid_on = _idx_join_on(
                            "st.stop_id", st_cols["stop_id"].sql_type,
                            "sp.stop_id", sp_cols["stop_id"].sql_type,
                        )
                        joins.append(f"LEFT JOIN {_quote(stops.sql_name)} sp ON {spid_on}")
                        for sc in ("stop_name", "stop_lat", "stop_lon"):
                            if sc in sp_cols:
                                sel.append(f"sp.{_quote(sp_cols[sc].name)} AS {sc}")
                                vcols.append(sc)
                    for tmc in ("arrival_time", "departure_time"):
                        if tmc in st_cols:
                            sel.append(f"st.{_quote(st_cols[tmc].name)} AS {tmc}")
                            vcols.append(tmc)
                            sec_col = f"{tmc}_sec"
                            if sec_col in st_cols:
                                sel.append(f"st.{_quote(st_cols[sec_col].name)} AS {sec_col}")
                            else:
                                sel.append(f"time_to_sec(st.{_quote(st_cols[tmc].name)}) AS {sec_col}")
                            vcols.append(sec_col)
                    conn.execute(
                        f"CREATE TEMP VIEW {_quote(v_ts)} AS "
                        f"SELECT {', '.join(sel)} FROM {_quote(stimes.sql_name)} st {' '.join(joins)}"
                    )
                    self._helper_views.append((
                        v_ts,
                        tuple(vcols),
                        "pre-joined GTFS stop_times + trips (+ routes/stops) with *_sec integer seconds",
                    ))

    def _build_gtfs_trips_view(
        self,
        conn: sqlite3.Connection,
        view_name: str,
        trips: SessionTable,
        stimes: SessionTable,
        tr_cols: Mapping[str, object],
        st_cols: Mapping[str, object],
        raw_map: Mapping[str, SessionTable],
        col_map: Mapping[str, Mapping[str, object]],
        sid_cast_type: str,
    ) -> None:
        q_trips = _quote(trips.sql_name)
        q_stimes = _quote(stimes.sql_name)
        tr_tid_c = tr_cols["trip_id"]
        st_tid_c = st_cols["trip_id"]
        st_sid_c = st_cols["stop_id"]
        q_tr_tid = _quote(tr_tid_c.name)  # type: ignore[attr-defined]
        q_st_tid = _quote(st_tid_c.name)  # type: ignore[attr-defined]
        q_st_sid = _quote(st_sid_c.name)  # type: ignore[attr-defined]
        tid_match = _idx_join_on(
            f"tr.{q_tr_tid}", tr_tid_c.sql_type,  # type: ignore[attr-defined]
            f"st.{q_st_tid}", st_tid_c.sql_type,  # type: ignore[attr-defined]
        )
        if "stop_sequence" in st_cols:
            st_seq_c = st_cols["stop_sequence"]
            q_seq = _quote(st_seq_c.name)  # type: ignore[attr-defined]
            seq_ref = (
                f"st.{q_seq}"
                if (self.gtfs_indexes and st_seq_c.sql_type == "INTEGER")  # type: ignore[attr-defined]
                else f"CAST(st.{q_seq} AS INTEGER)"
            )
            ord_asc = f"{seq_ref} ASC, st._row ASC"
            ord_desc = f"{seq_ref} DESC, st._row DESC"
        else:
            ord_asc = "st._row ASC"
            ord_desc = "st._row DESC"

        if "service_id" in tr_cols:
            tr_svc_c = tr_cols["service_id"]
            q_tr_svc = _quote(tr_svc_c.name)  # type: ignore[attr-defined]
            service_expr = (
                f"tr.{q_tr_svc}"
                if (self.gtfs_indexes and tr_svc_c.sql_type == sid_cast_type)  # type: ignore[attr-defined]
                else f"CAST(tr.{q_tr_svc} AS {sid_cast_type})"
            )
        else:
            service_expr = "NULL"
        route_expr = f"tr.{_quote(tr_cols['route_id'].name)}" if "route_id" in tr_cols else "NULL"  # type: ignore[attr-defined]
        dir_expr = f"tr.{_quote(tr_cols['direction_id'].name)}" if "direction_id" in tr_cols else "NULL"  # type: ignore[attr-defined]
        head_expr = f"tr.{_quote(tr_cols['trip_headsign'].name)}" if "trip_headsign" in tr_cols else "NULL"  # type: ignore[attr-defined]

        if "departure_time" in st_cols:
            q_dep = _quote(st_cols["departure_time"].name)  # type: ignore[attr-defined]
            f_dep_t = f"(SELECT st.{q_dep} FROM {q_stimes} st WHERE {tid_match} ORDER BY {ord_asc} LIMIT 1)"
            dep_sec = (
                f"st.{_quote(st_cols['departure_time_sec'].name)}"  # type: ignore[attr-defined]
                if "departure_time_sec" in st_cols else f"time_to_sec(st.{q_dep})"
            )
            f_dep_s = f"(SELECT {dep_sec} FROM {q_stimes} st WHERE {tid_match} ORDER BY {ord_asc} LIMIT 1)"
        else:
            f_dep_t = "NULL"
            f_dep_s = "NULL"

        if "arrival_time" in st_cols:
            q_arr = _quote(st_cols["arrival_time"].name)  # type: ignore[attr-defined]
            l_arr_t = f"(SELECT st.{q_arr} FROM {q_stimes} st WHERE {tid_match} ORDER BY {ord_desc} LIMIT 1)"
            arr_sec = (
                f"st.{_quote(st_cols['arrival_time_sec'].name)}"  # type: ignore[attr-defined]
                if "arrival_time_sec" in st_cols else f"time_to_sec(st.{q_arr})"
            )
            l_arr_s = f"(SELECT {arr_sec} FROM {q_stimes} st WHERE {tid_match} ORDER BY {ord_desc} LIMIT 1)"
        else:
            l_arr_t = "NULL"
            l_arr_s = "NULL"

        routes = raw_map.get("routes")
        rt_cols = col_map.get("routes", {})
        if routes is not None and "route_id" in tr_cols and "route_id" in rt_cols:
            q_routes = _quote(routes.sql_name)
            rid_match = _idx_join_on(
                "base.route_id", tr_cols["route_id"].sql_type,  # type: ignore[attr-defined]
                f"rt.{_quote(rt_cols['route_id'].name)}", rt_cols["route_id"].sql_type,  # type: ignore[attr-defined]
            )
            r_short = (
                f"(SELECT rt.{_quote(rt_cols['route_short_name'].name)} FROM {q_routes} rt "  # type: ignore[attr-defined]
                f"WHERE {rid_match} ORDER BY rt._row LIMIT 1)"
                if "route_short_name" in rt_cols else "NULL"
            )
            r_type = (
                f"(SELECT rt.{_quote(rt_cols['route_type'].name)} FROM {q_routes} rt "  # type: ignore[attr-defined]
                f"WHERE {rid_match} ORDER BY rt._row LIMIT 1)"
                if "route_type" in rt_cols else "NULL"
            )
        else:
            r_short = "NULL"
            r_type = "NULL"

        stops = raw_map.get("stops")
        sp_cols = col_map.get("stops", {})
        if stops is not None and "stop_id" in sp_cols and "stop_name" in sp_cols:
            q_stops = _quote(stops.sql_name)
            q_sp_id = _quote(sp_cols["stop_id"].name)  # type: ignore[attr-defined]
            q_sp_nm = _quote(sp_cols["stop_name"].name)  # type: ignore[attr-defined]
            sp_type = sp_cols["stop_id"].sql_type  # type: ignore[attr-defined]
            st_sp_type = st_sid_c.sql_type  # type: ignore[attr-defined]
            f_sp_on = _idx_join_on("base.first_stop_id", st_sp_type, f"sp.{q_sp_id}", sp_type)
            l_sp_on = _idx_join_on("base.last_stop_id", st_sp_type, f"sp.{q_sp_id}", sp_type)
            f_sname = f"(SELECT sp.{q_sp_nm} FROM {q_stops} sp WHERE {f_sp_on} ORDER BY sp._row LIMIT 1)"
            l_sname = f"(SELECT sp.{q_sp_nm} FROM {q_stops} sp WHERE {l_sp_on} ORDER BY sp._row LIMIT 1)"
        else:
            f_sname = "NULL"
            l_sname = "NULL"

        sql_view = (
            f"CREATE TEMP VIEW {_quote(view_name)} AS "
            f"SELECT "
            f"base.trip_id AS trip_id, "
            f"base.service_id AS service_id, "
            f"base.route_id AS route_id, "
            f"{r_short} AS route_short_name, "
            f"{r_type} AS route_type, "
            f"base.direction_id AS direction_id, "
            f"base.trip_headsign AS trip_headsign, "
            f"base.first_stop_id AS first_stop_id, "
            f"{f_sname} AS first_stop_name, "
            f"base.last_stop_id AS last_stop_id, "
            f"{l_sname} AS last_stop_name, "
            f"base.first_departure_time AS first_departure_time, "
            f"base.first_departure_sec AS first_departure_sec, "
            f"base.last_arrival_time AS last_arrival_time, "
            f"base.last_arrival_sec AS last_arrival_sec, "
            f"COALESCE(base.stop_count, 0) AS stop_count "
            f"FROM ("
            f"SELECT "
            f"tr.{q_tr_tid} AS trip_id, "
            f"{service_expr} AS service_id, "
            f"{route_expr} AS route_id, "
            f"{dir_expr} AS direction_id, "
            f"{head_expr} AS trip_headsign, "
            f"(SELECT st.{q_st_sid} FROM {q_stimes} st WHERE {tid_match} ORDER BY {ord_asc} LIMIT 1) AS first_stop_id, "
            f"(SELECT st.{q_st_sid} FROM {q_stimes} st WHERE {tid_match} ORDER BY {ord_desc} LIMIT 1) AS last_stop_id, "
            f"{f_dep_t} AS first_departure_time, "
            f"{f_dep_s} AS first_departure_sec, "
            f"{l_arr_t} AS last_arrival_time, "
            f"{l_arr_s} AS last_arrival_sec, "
            f"(SELECT COUNT(*) FROM {q_stimes} st WHERE {tid_match}) AS stop_count "
            f"FROM {q_trips} tr"
            f") base"
        )
        conn.execute(sql_view)
        self._helper_views.append((
            view_name,
            _GTFS_TRIPS_COLS,
            "one row per trip: route, headsign, first/last stop, departure/arrival (+ *_sec), stop_count",
        ))

    def __exit__(self, *exc: object) -> None:
        conn = self._conn
        self._conn = None
        sp_cache = self._spatial_cache
        self._spatial_cache = None
        if sp_cache is not None:
            sp_cache.clear()  # type: ignore[attr-defined]
        if conn is not None:  # pragma: no branch
            conn.set_authorizer(None)
            conn.set_progress_handler(None, 0)
            conn.close()

    @staticmethod
    def _copy_table_into_memory(
        dest: sqlite3.Connection,
        db_path: Path,
        meta: TableMeta,
        target_name: str,
        *,
        gtfs_indexes: bool = True,
    ) -> None:
        col_defs = ", ".join(f"{_quote(c.name)} {c.sql_type}" for c in meta.columns)
        dest.execute(f"CREATE TABLE main.{_quote(target_name)} ({col_defs})")
        col_list = ", ".join(_quote(c.name) for c in meta.columns)
        placeholders = ", ".join("?" for _ in meta.columns)
        insert_sql = f"INSERT INTO main.{_quote(target_name)} ({col_list}) VALUES ({placeholders})"
        with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as src_conn:
            cursor = src_conn.execute(f"SELECT {col_list} FROM {_quote(meta.name)}")
            while batch := cursor.fetchmany(2000):
                dest.executemany(insert_sql, batch)
        if gtfs_indexes:
            from genai_skopje.sql.shape import create_gtfs_indexes
            create_gtfs_indexes(dest, target_name, meta.columns)

    def _authorizer(self, action: int, arg1: str | None, arg2: str | None,
                    db_name: str | None, _trigger: str | None) -> int:
        if action == sqlite3.SQLITE_SELECT or action == _SQLITE_RECURSIVE:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if arg1 in ("_sql_meta", "_sql_source"):
                return sqlite3.SQLITE_DENY
            if db_name is not None and arg1 is not None:
                st = self._lookup.get((db_name, arg1))
                if st is not None:
                    if st not in self._current_read:
                        self._current_read.append(st)
                    if arg2 is not None:
                        self._current_read_cols.add((st.sql_name, arg2.lower()))
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            fname = (arg2 or "").lower()
            return sqlite3.SQLITE_DENY if fname in _DENIED_FUNCTIONS else sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def sample_rows(self, sql_name: str, limit: int) -> tuple[tuple[object, ...], ...]:
        """Reads up to `limit` sample rows of a table without polluting query provenance."""
        assert self._conn is not None
        if limit <= 0:
            return ()
        saved = list(self._current_read)
        self._current_read.clear()
        try:
            cur = self._conn.execute(f"SELECT * FROM {_quote(sql_name)} LIMIT ?", (limit,))
            return tuple(tuple(r) for r in cur.fetchall())
        finally:
            self._current_read = saved

    def distinct_values(
        self, sql_name: str, col_name: str, *, max_values: int = 16, sample_rows: int | None = None,
    ) -> tuple[str, ...] | None:
        """Returns distinct non-null string values if cardinality <= `max_values`, else None (no provenance side-effect)."""
        assert self._conn is not None
        saved = list(self._current_read)
        self._current_read.clear()
        qcol = _quote(col_name)
        qtbl = _quote(sql_name)
        try:
            if sample_rows is not None and sample_rows > 0:
                cur = self._conn.execute(
                    f"SELECT {qcol} FROM (SELECT _row, {qcol} FROM {qtbl} LIMIT ?) "
                    f"WHERE {qcol} IS NOT NULL GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?",
                    (sample_rows, max_values + 1),
                )
            else:
                cur = self._conn.execute(
                    f"SELECT {qcol} FROM {qtbl} WHERE {qcol} IS NOT NULL "
                    f"GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?",
                    (max_values + 1,),
                )
            rows = cur.fetchall()
            if not rows or len(rows) > max_values:
                return None
            return tuple(str(r[0]) for r in rows)
        finally:
            self._current_read = saved

    def sample_column_values(
        self,
        sql_name: str,
        col_name: str,
        *,
        max_values: int = 64,
        max_val_chars: int = 80,
        sample_rows: int | None = None,
    ) -> tuple[tuple[str, ...], bool]:
        """Returns `(distinct_values_up_to_cap, is_complete)` for a TEXT column without provenance side-effects."""
        assert self._conn is not None
        if max_values <= 0 or max_val_chars <= 0:
            return (), False
        saved = list(self._current_read)
        self._current_read.clear()
        qcol = _quote(col_name)
        qtbl = _quote(sql_name)
        try:
            if sample_rows is not None and sample_rows > 0:
                cur = self._conn.execute(
                    f"SELECT {qcol} FROM (SELECT _row, {qcol} FROM {qtbl} LIMIT ?) "
                    f"WHERE {qcol} IS NOT NULL AND length({qcol}) <= ? "
                    f"GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?",
                    (sample_rows, max_val_chars, max_values + 1),
                )
            else:
                cur = self._conn.execute(
                    f"SELECT {qcol} FROM {qtbl} "
                    f"WHERE {qcol} IS NOT NULL AND length({qcol}) <= ? "
                    f"GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?",
                    (max_val_chars, max_values + 1),
                )
            rows = cur.fetchall()
            complete = len(rows) <= max_values
            return tuple(str(r[0]) for r in rows[:max_values]), complete
        finally:
            self._current_read = saved

    def find_values(self, sql_name: str, col_name: str, value: str, *, limit: int) -> tuple[str, ...] | None:
        """The distinct values of a column equal to `value` in any (ASCII) case, over the whole column, as a parameter
        and without provenance (package D1, review 1, 26.11.2026); None when the search went over link_max_vm_steps."""
        assert self._conn is not None
        max_ticks = max(1, (self.link_max_vm_steps + self.progress_steps - 1) // self.progress_steps)
        ticks = 0

        def _vm_budget() -> int:
            nonlocal ticks
            ticks += 1
            return 1 if ticks > max_ticks else 0

        saved_r, saved_c = list(self._current_read), set(self._current_read_cols)
        self._conn.set_progress_handler(_vm_budget, self.progress_steps)
        qcol = _quote(col_name)
        try:
            cur = self._conn.execute(
                f"SELECT {qcol} FROM {_quote(sql_name)} WHERE lower(CAST({qcol} AS TEXT)) = lower(?) "
                f"GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?", (value, limit))
            return tuple(str(row[0]) for row in cur.fetchall())
        except sqlite3.Error:
            return None
        finally:
            self._conn.set_progress_handler(None, 0)
            self._current_read, self._current_read_cols = saved_r, saved_c

    def count_rows(self, source: str, where: str = "") -> int | None:
        """The rows of `SELECT COUNT(*) FROM <source> [WHERE <where>]`, with the text of a query that already ran,
        read-only under the authorizer and within execute_max_vm_steps, and without provenance (package E3,
        29.11.2026); None when it fails."""
        assert self._conn is not None
        vm_budget = max(0, self.execute_max_vm_steps)
        steps_done = 0

        def _progress() -> int:
            nonlocal steps_done
            steps_done += self.progress_steps
            return 1 if steps_done > vm_budget else 0

        saved_r, saved_c = list(self._current_read), set(self._current_read_cols)
        self._conn.set_progress_handler(_progress, self.progress_steps)
        stmt = f"SELECT COUNT(*) FROM {source}" + (f" WHERE {where}" if where else "")
        try:
            return int(self._conn.execute(stmt).fetchone()[0])
        except (sqlite3.Error, ValueError):
            return None
        finally:
            self._conn.set_progress_handler(None, 0)
            self._current_read, self._current_read_cols = saved_r, saved_c

    def _row_exists(self, sql_name: str, row_num: int) -> bool:
        assert self._conn is not None
        saved_r, saved_c = list(self._current_read), set(self._current_read_cols)
        self._current_read.clear()
        self._current_read_cols.clear()
        try:
            cur = self._conn.execute(f"SELECT 1 FROM {_quote(sql_name)} WHERE _row = ? LIMIT 1", (row_num,))
            return cur.fetchone() is not None
        finally:
            self._current_read, self._current_read_cols = saved_r, saved_c

    def _fmt_hint_val(self, val: object) -> str:
        s = str(val)
        if len(s) > self.empty_hint_max_chars:
            return repr(s[:self.empty_hint_max_chars] + "…")
        return repr(s)

    def _empty_result_hint(self, stmt: str) -> str:
        """Samples stored values of TEXT/ID columns filtered in `WHERE`/`ON`/`HAVING` when a query returns 0 rows."""
        assert self._conn is not None
        if not self._current_read or self.empty_hint_max_tables <= 0 or self.empty_hint_max_cols <= 0:
            return ""
        pred_idents, pred_literals = _extract_filter_predicates(stmt)
        if not pred_idents:
            return ""
        col_lits = _extract_col_literals(stmt)
        lit0 = fold_latin_accents(pred_literals[0]) if pred_literals else ""
        saved_r, saved_c = list(self._current_read), set(self._current_read_cols)
        self._current_read.clear()
        self._current_read_cols.clear()
        parts: list[str] = []
        sample_lim = self.distinct_sample_rows
        try:
            for st in saved_r[:self.empty_hint_max_tables]:
                filtered_cols = [
                    c.name for c in st.meta.columns
                    if (
                        c.sql_type == "TEXT"
                        or (c.sql_type == "INTEGER" and _is_int_key_col(
                            c.name, self.key_exact_names, self.key_suffixes, self.key_prefixes,
                        ))
                    )
                    and c.name != "_row" and c.name.lower() in pred_idents
                ]
                for col_name in filtered_cols[:self.empty_hint_max_cols]:
                    qcol = _quote(col_name)
                    qtbl = _quote(st.sql_name)
                    src_rel = f"(SELECT _row, {qcol} FROM {qtbl} LIMIT ?)" if sample_lim > 0 else qtbl
                    params: tuple[object, ...] = (sample_lim, _LINK_DISTINCT_CAP) if sample_lim > 0 else (_LINK_DISTINCT_CAP,)
                    cur = self._conn.execute(
                        f"SELECT {qcol} FROM {src_rel} WHERE {qcol} IS NOT NULL "
                        f"GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?",
                        params,
                    )
                    raw_vals = [str(r[0]) for r in cur.fetchall()]
                    target_lit = col_lits.get(col_name.lower(), lit0)
                    if target_lit and raw_vals:
                        sub = target_lit[:_EMPTY_HINT_LIKE_CHARS]
                        raw_vals.sort(key=lambda v, tl=target_lit, sb=sub: (
                            0 if fold_latin_accents(v) == tl else (1 if sb in fold_latin_accents(v) else 2)
                        ))
                    vals = [self._fmt_hint_val(v) for v in raw_vals[:self.empty_hint_max_vals]]
                    if vals:
                        parts.append(f"{st.sql_name}.{col_name} examples: {', '.join(vals)}")
        except sqlite3.Error:
            return ""
        finally:
            self._current_read, self._current_read_cols = saved_r, saved_c
        return "; ".join(parts)

    def link_values_by_table(self, target_tables: Sequence[SessionTable], question: str) -> tuple[dict[str, str], str]:
        """Returns `(per_table_candidate_str, foreign_key_section)` with Unicode/Cyrillic + IDF filtering."""
        assert self._conn is not None
        if not target_tables or self.link_max_tables <= 0:
            return {}, ""
        high_cands, low1_cands = (
            _extract_question_candidates(question, self.link_max_cands) if (self.value_linking and self.link_max_cols > 0)
            else ({}, {})
        )
        low1_stems: dict[str, str] = {_stem_word(k): k for k in low1_cands}
        all_block_cands = set(high_cands) | set(low1_cands)

        probe_forms: list[str] = []
        for raw_c in high_cands.values():
            for form in (raw_c, raw_c.title(), raw_c.upper(), raw_c.lower()):
                if form not in probe_forms:
                    probe_forms.append(form)
            if len(probe_forms) >= _LINK_PROBE_MAX_FORMS:
                probe_forms = probe_forms[:_LINK_PROBE_MAX_FORMS]
                break

        max_ticks = max(1, (self.link_max_vm_steps + self.progress_steps - 1) // self.progress_steps)
        ticks = 0

        def _vm_budget() -> int:
            nonlocal ticks
            ticks += 1
            return 1 if ticks > max_ticks else 0

        self._conn.set_progress_handler(_vm_budget, self.progress_steps)
        saved_r, saved_c = list(self._current_read), set(self._current_read_cols)
        self._current_read.clear()
        self._current_read_cols.clear()
        per_table: dict[str, str] = {}
        join_lines: list[str] = []
        sample_lim = self.distinct_sample_rows

        try:
            active_tbls = [
                t for t in target_tables[:self.link_max_tables]
                if t.meta.original_name.lower() not in ("notes", "markers")
            ]
            # 1. Collect bounded distinct values per TEXT column across active tables (fast O(sample_lim), Unicode-safe).
            col_samples: dict[tuple[str, str], list[str]] = {}
            global_val_df: Counter[str] = Counter()
            if high_cands or low1_cands:
                for st in active_tbls:
                    for col in st.meta.columns:
                        if col.sql_type != "TEXT" or col.name in ("_row", "_block"):
                            continue
                        qcol = _quote(col.name)
                        qtbl = _quote(st.sql_name)
                        src_rel = f"(SELECT _row, {qcol} FROM {qtbl} LIMIT ?)" if sample_lim > 0 else qtbl
                        s_args: tuple[object, ...] = (sample_lim,) if sample_lim > 0 else ()
                        rows = self._conn.execute(
                            f"SELECT {qcol} FROM {src_rel} "
                            f"WHERE {qcol} IS NOT NULL AND length({qcol}) <= ? "
                            f"GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?",
                            (*s_args, self.link_max_val_chars, _LINK_DISTINCT_CAP),
                        ).fetchall()
                        vals = [str(r[0]) for r in rows]
                        need_probe = len(vals) >= _LINK_DISTINCT_CAP or (sample_lim > 0 and st.meta.row_count > sample_lim)
                        if probe_forms and need_probe and st.meta.row_count <= self.link_probe_max_rows:
                            ph = ",".join("?" for _ in probe_forms)
                            extra = self._conn.execute(
                                f"SELECT DISTINCT {qcol} FROM {qtbl} "
                                f"WHERE {qcol} IN ({ph}) LIMIT ?",
                                (*probe_forms, _LINK_MAX_VALS_PER_COL),
                            ).fetchall()
                            seen_v = set(vals)
                            for er in extra:
                                ev = str(er[0])
                                if ev not in seen_v and len(ev) <= self.link_max_val_chars:
                                    vals.append(ev)
                                    seen_v.add(ev)
                        col_samples[(st.sql_name, col.name)] = vals
                        for fv in {fold_latin_accents(v.strip()) for v in vals if v.strip()}:
                            global_val_df[fv] += 1

                for st in active_tbls:
                    tbl_col_names = {
                        fold_latin_accents(c.name) for c in st.meta.columns
                    } | {
                        fold_latin_accents(c.original) for c in st.meta.columns
                    }
                    col_vals_list: list[tuple[str, tuple[str, ...]]] = []
                    for col in st.meta.columns:
                        if col.sql_type != "TEXT" or col.name == "_row":
                            continue
                        if col.name == "_block":
                            dv = self.distinct_values(
                                st.sql_name, "_block", max_values=_LINK_MAX_BLOCK_VALS, sample_rows=sample_lim,
                            )
                            if dv:
                                dv_folded = {b.strip().casefold() for b in dv}
                                q_nums = set(re.findall(r"\b\d+\b", question))
                                scored_blk: list[tuple[int, str]] = []
                                for bval in dv:
                                    m_sfx = re.search(r"\s*\(\d+\)$", bval)
                                    cand_base = bval[:m_sfx.start()].strip() if m_sfx is not None else ""
                                    base_b = cand_base if (cand_base and cand_base.casefold() in dv_folded) else bval.strip()
                                    bfold = fold_latin_accents(base_b)
                                    bparts = [
                                        fold_latin_accents(p.strip())
                                        for p in re.split(r"\s+-\s+|\s*\(", base_b.rstrip(")")) if p.strip()
                                    ]
                                    text_hits = (2 if bfold in all_block_cands else 0) + sum(
                                        1 for p in bparts if p in all_block_cands
                                    )
                                    hits = text_hits + (sum(1 for p in bparts if p in q_nums) if text_hits > 0 else 0)
                                    if hits > 0:
                                        scored_blk.append((hits, bval))
                                if scored_blk:
                                    max_h = max(h for h, _ in scored_blk)
                                    col_vals_list.append((
                                        "_block",
                                        tuple(v for h, v in scored_blk if h == max_h)[:_LINK_MAX_VALS_PER_COL],
                                    ))
                            continue

                        vals = col_samples.get((st.sql_name, col.name), [])
                        if not vals:
                            continue
                        matched_vals: list[str] = []
                        for v in vals:
                            v_clean = v.strip()
                            if not v_clean or v_clean.isdigit():
                                continue
                            vf = fold_latin_accents(v_clean)
                            if vf in high_cands:
                                matched_vals.append(v)
                            elif len(vals) >= 2 and global_val_df[vf] == 1 and vf not in tbl_col_names:
                                v_stem = _stem_word(vf)
                                if vf in low1_cands or (len(v_stem) >= 3 and v_stem in low1_stems):
                                    matched_vals.append(v)
                            if len(matched_vals) >= _LINK_MAX_VALS_PER_COL:
                                break
                        if matched_vals:
                            col_vals_list.append((col.name, tuple(matched_vals)))

                    if col_vals_list:
                        val_groups: dict[tuple[str, ...], list[str]] = {}
                        for cname, vtup in col_vals_list:
                            val_groups.setdefault(vtup, []).append(cname)
                        t_hits: list[str] = []
                        for vtup, cnames in val_groups.items():
                            if len(cnames) > 1 and "feature_id" in cnames:
                                cnames = [c for c in cnames if c != "feature_id"]
                            vals_repr = [repr(v) for v in vtup]
                            if len(cnames) == 1:
                                cn = cnames[0]
                                if cn == "_block" and len(vals_repr) > 1:
                                    block_lines = "\n    ".join(f"- _block = {r}" for r in vals_repr)
                                    t_hits.append(
                                        f"choose ONE _block (separate sub-tables — inspect row_label per _block):\n"
                                        f"    {block_lines}"
                                    )
                                else:
                                    t_hits.append(
                                        f"{cn} IN ({', '.join(vals_repr)})" if len(vals_repr) > 1 else f"{cn} = {vals_repr[0]}"
                                    )
                            else:
                                exprs = [
                                    f"{cn} IN ({', '.join(vals_repr)})" if len(vals_repr) > 1 else f"{cn} = {vals_repr[0]}"
                                    for cn in cnames[:2]
                                ]
                                t_hits.append(f"({' OR '.join(exprs)})")
                            if len(t_hits) >= self.link_max_cols:
                                break
                        per_table[st.sql_name] = "; ".join(t_hits[:self.link_max_cols])

            # 2. Cross-table foreign-key discovery (supports same-named columns and INTEGER IDs, bounded scan).
            if 2 <= len(active_tbls) <= self.link_max_tables and self.join_min_shared > 0:
                col_sets: list[tuple[str, str, set[str]]] = []
                for st in active_tbls:
                    qtbl = _quote(st.sql_name)
                    for col in st.meta.columns:
                        cn_low = col.name.lower()
                        if cn_low in ("_row", "_block", "notes", "geom_type", "geometry_type") or cn_low.endswith(
                            ("_date", "_time", "_sec", "date", "time")
                        ):
                            continue
                        is_int_key = col.sql_type == "INTEGER" and _is_int_key_col(
                            col.name, self.key_exact_names, self.key_suffixes, self.key_prefixes,
                        )
                        if col.sql_type != "TEXT" and not is_int_key:
                            continue
                        qcol = _quote(col.name)
                        src_rel = f"(SELECT _row, {qcol} FROM {qtbl} LIMIT ?)" if sample_lim > 0 else qtbl
                        s_args_fk: tuple[object, ...] = (sample_lim,) if sample_lim > 0 else ()
                        if col.sql_type == "TEXT":
                            rows = self._conn.execute(
                                f"SELECT {qcol} FROM {src_rel} "
                                f"WHERE {qcol} IS NOT NULL AND length({qcol}) BETWEEN ? AND ? "
                                f"GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?",
                                (*s_args_fk, _JOIN_KEY_MIN_LEN, _JOIN_KEY_MAX_LEN, _JOIN_SAMPLE_DISTINCT),
                            ).fetchall()
                        else:
                            rows = self._conn.execute(
                                f"SELECT {qcol} FROM {src_rel} "
                                f"WHERE {qcol} IS NOT NULL GROUP BY {qcol} ORDER BY MIN(_row) LIMIT ?",
                                (*s_args_fk, _JOIN_SAMPLE_DISTINCT),
                            ).fetchall()
                        vals_set = {
                            s for r in rows
                            if (s := str(r[0]).strip()) and not _DATE_LIKE_VAL_RE.match(s)
                        }
                        if len(vals_set) >= max(4, self.join_min_shared):
                            col_sets.append((st.sql_name, col.name, vals_set))
                scored_joins: list[tuple[tuple[int, float, int], str]] = []
                non_id_same_cols = frozenset({
                    "name", "title", "description", "notes", "label", "address", "address_text",
                    "comment", "remarks", "status", "type", "category", "url", "document_url", "documentation_url",
                })
                for i in range(len(col_sets)):
                    t1, c1, v1 = col_sets[i]
                    for j in range(i + 1, len(col_sets)):
                        t2, c2, v2 = col_sets[j]
                        if t1 == t2:
                            continue
                        same_col = c1.lower() == c2.lower()
                        named_affinity = _has_named_join_affinity(t1, c1, t2, c2)
                        if not named_affinity and _is_dense_one_to_n(v1) and _is_dense_one_to_n(v2):
                            continue
                        if same_col:
                            if c1.lower() in non_id_same_cols or any(" " in s for s in v1) or any(" " in s for s in v2):
                                continue
                        inter = v1 & v2
                        overlap = len(inter) / min(len(v1), len(v2))
                        if len(inter) >= self.join_min_shared and overlap >= self.join_min_overlap:
                            key_prio = (2 if not same_col else 1, round(overlap, 2), len(inter))
                            scored_joins.append((key_prio, f"- {t1}.{c1} <-> {t2}.{c2} (shared foreign-key values)"))
                            continue
                        has_lz = (
                            any(len(s) > 1 and s.startswith("0") and s.isdigit() for s in v1)
                            or any(len(s) > 1 and s.startswith("0") and s.isdigit() for s in v2)
                        )
                        if not has_lz or not (same_col or named_affinity):
                            continue
                        nv1 = {s.lstrip("0") or "0" for s in v1 if s.isdigit()}
                        nv2 = {s.lstrip("0") or "0" for s in v2 if s.isdigit()}
                        if not named_affinity and _is_dense_one_to_n(nv1) and _is_dense_one_to_n(nv2):
                            continue
                        if len(nv1) >= self.join_min_shared and len(nv2) >= self.join_min_shared:
                            n_inter = nv1 & nv2
                            n_overlap = len(n_inter) / min(len(nv1), len(nv2))
                            if len(n_inter) >= self.join_min_shared and n_overlap >= self.join_min_overlap:
                                key_prio = (0, round(n_overlap, 2), len(n_inter))
                                scored_joins.append((
                                    key_prio,
                                    f"- {t1}.{c1} <-> {t2}.{c2} (shared IDs with leading zeros — "
                                    f"join via CAST({t1}.{c1} AS INTEGER) = CAST({t2}.{c2} AS INTEGER))",
                                ))
                scored_joins.sort(key=lambda item: item[0], reverse=True)
                join_lines = [line for _, line in scored_joins]
        except sqlite3.Error:
            return {}, ""
        finally:
            self._conn.set_progress_handler(None, 0)
            self._current_read, self._current_read_cols = saved_r, saved_c

        join_text = ("Shared foreign keys across tables:\n" + "\n".join(join_lines[:_JOIN_MAX_LINES])) if join_lines else ""
        return per_table, join_text

    def link_values_and_joins(self, target_tables: Sequence[SessionTable], question: str) -> str:
        """Deterministic cell-value candidate linking and cross-table foreign-key hints under timeout."""
        per_table, join_text = self.link_values_by_table(target_tables, question)
        blocks: list[str] = []
        if per_table:
            lines = [f"- {t}: {hit}" for t, hit in per_table.items()]
            blocks.append("Candidate filter values:\n" + "\n".join(lines))
        if join_text:
            blocks.append(join_text)
        return "\n\n".join(blocks)

    def execute(self, query: str) -> SqlResult:
        """Executes up to `max_statements` read-only SELECT statements under authorizer, timeout, and memory guards."""
        assert self._conn is not None
        statements = _split_statements(query)
        if not statements:
            return SqlResult(False, error_code="empty", error_message="Empty SQL query.")
        if len(statements) > self.max_statements:
            return SqlResult(False, error_code="denied",
                             error_message=f"At most {self.max_statements} SELECT statements per query are permitted.")

        vm_budget = max(0, self.execute_max_vm_steps)
        steps_done = 0

        def _progress() -> int:
            nonlocal steps_done
            steps_done += self.progress_steps
            return 1 if steps_done > vm_budget else 0

        self._conn.set_progress_handler(_progress, self.progress_steps)
        base_tables = {t.sql_name.lower(): t for t in self._tables}
        results: list[tuple[tuple[str, ...], tuple[tuple[object, ...], ...], bool]] = []
        empty_hint = ""
        current_stmt = ""
        try:
            for stmt in statements:
                current_stmt = stmt
                grp_err = _check_ungrouped_aggregate(stmt)
                if grp_err is not None:
                    return SqlResult(False, error_code="ungrouped_aggregate", error_message=grp_err)
                self._current_read.clear()
                self._current_read_cols.clear()
                exec_stmt = _ensure_file_order(stmt, base_tables)
                cursor = self._conn.execute(exec_stmt)
                columns = tuple(desc[0] for desc in (cursor.description or ()))
                fetched: list[tuple[object, ...]] = []
                total_bytes = 0
                truncated = False
                while True:
                    raw_row = cursor.fetchone()
                    if raw_row is None:
                        break
                    row_tup = tuple(raw_row)
                    if len(fetched) >= self.max_rows:
                        truncated = True
                        break
                    row_sz = _row_bytes(row_tup)
                    if fetched and total_bytes + row_sz > self.max_result_bytes:
                        truncated = True
                        break
                    fetched.append(row_tup)
                    total_bytes += row_sz
                rows = tuple(fetched)
                self._record_provenance(columns, rows, stmt)
                results.append((columns, rows, truncated))
            if len(results) == 1 and not results[0][1]:
                empty_hint = self._empty_result_hint(statements[0])
        except sqlite3.DatabaseError as error:
            return self._error_result(error, current_stmt)
        except (ValueError, UnicodeError) as error:
            return SqlResult(False, error_code="syntax", error_message=f"Invalid SQL text: {error}")
        finally:
            self._conn.set_progress_handler(None, 0)

        if len(results) == 1:
            cols, rows, truncated = results[0]
            return SqlResult(True, columns=cols, rows=rows, truncated=truncated, empty_hint=empty_hint)
        # Combine multiple SELECT results into a clean uniform table `(query_idx, result)` so every result is visible.
        combined: list[tuple[object, ...]] = []
        any_trunc = False
        for idx, (cols, rows, trunc) in enumerate(results, start=1):
            any_trunc = any_trunc or trunc
            if not rows:
                combined.append((idx, f"(0 rows; columns: {', '.join(cols)})"))
            for row in rows:
                summary = " | ".join(f"{c}={v}" for c, v in zip(cols, row))
                combined.append((idx, summary))
        return SqlResult(
            True, columns=("query_num", "result"), rows=tuple(combined[:self.max_rows]),
            truncated=any_trunc or len(combined) > self.max_rows,
        )

    def diagnose_empty(self, query: str, *, max_values: int, max_distinct: int) -> SqlEmptyDiagnosis | None:
        """Why `query`, one SELECT that returned no row, is empty (package E1, 29.11.2026): every top-level AND
        condition of its WHERE is tried alone over the same FROM; a condition `column = 'text'` on a TEXT column of one
        queried table that matches no row gets the one stored value equal to it after normalisation (casefold, trim,
        collapsed spaces, no Latin marks), and otherwise up to `max_values` stored values closest to it. Reads only,
        within one execute_max_vm_steps budget for all of it; None when the query does not split safely, no
        condition alone is empty, or the budget runs out. A column with more than `max_distinct` distinct values gets
        only the hint (review 2, 29.11.2026)."""
        assert self._conn is not None
        statements = _split_statements(query)
        if len(statements) != 1:
            return None
        split = split_where(statements[0])
        if split is None:
            return None
        vm_budget = max(0, self.execute_max_vm_steps)
        steps_done = 0

        def _progress() -> int:
            nonlocal steps_done
            steps_done += self.progress_steps
            return 1 if steps_done > vm_budget else 0

        saved_r, saved_c = list(self._current_read), set(self._current_read_cols)
        self._conn.set_progress_handler(_progress, self.progress_steps)
        try:
            return self._diagnose_split(split, max_values, max_distinct)
        except (sqlite3.Error, ValueError, UnicodeError):
            return None
        finally:
            self._conn.set_progress_handler(None, 0)
            self._current_read, self._current_read_cols = saved_r, saved_c

    def _diagnose_split(self, split: WhereSplit, max_values: int, max_distinct: int) -> SqlEmptyDiagnosis | None:
        assert self._conn is not None
        stmt = split.statement
        empty: list[tuple[int, int]] = []
        for start, end in split.conditions:
            cur = self._conn.execute(f"SELECT 1 FROM {split.from_clause} WHERE {stmt[start:end]} LIMIT 1")
            if cur.fetchone() is None:
                empty.append((start, end))
        if not empty:
            return None
        tokens = set(_IDENT_TOKEN.findall(split.from_clause.lower()))
        from_tables = [t for t in self._tables if t.sql_name.lower() in tokens]
        fixes: list[tuple[int, int, str, str, str]] = []
        hints: list[str] = []
        for start, end in empty:
            cond = stmt[start:end]
            hint = f"{cond} alone matches no row"
            eq = text_equality(cond)
            owner = self._text_column_owner(eq.qualifier, eq.column, from_tables) if eq is not None else None
            if eq is not None and owner is not None:
                table, column = owner
                qcol = _quote(column)
                qtbl = _quote(table.sql_name)
                wanted = _norm_value(eq.text)
                same = self._same_values(qcol, qtbl, wanted, max_distinct)
                if len(same) == 1:
                    fixes.append((start + eq.start, start + eq.end, eq.text, same[0], column))
                if max_values > 0:
                    # The closest values come from the first distinct_sample_rows rows only (review 1, 29.11.2026).
                    src_rel = f"(SELECT {qcol} FROM {qtbl} LIMIT ?)" if self.distinct_sample_rows > 0 else qtbl
                    params = (self.distinct_sample_rows,) if self.distinct_sample_rows > 0 else ()
                    cur = self._conn.execute(f"SELECT DISTINCT {qcol} FROM {src_rel} WHERE {qcol} IS NOT NULL",
                                             params)
                    by_norm: dict[str, str] = {}
                    for (v,) in cur.fetchall():
                        if isinstance(v, str):
                            by_norm.setdefault(_norm_value(v), v)
                    close = difflib.get_close_matches(wanted, list(by_norm), n=max_values, cutoff=0.0)
                    if close:
                        shown = ", ".join(self._fmt_hint_val(by_norm[c]) for c in close)
                        hint = f"{hint}; closest stored values of {table.sql_name}.{column}: {shown}"
            hints.append(hint)
        fixed_query, notes = "", []
        if fixes:
            fixed_query = stmt
            for lo, hi, old, new, column in sorted(fixes, reverse=True):
                fixed_query = fixed_query[:lo] + sql_text(new) + fixed_query[hi:]
                notes.append(f"replaced {sql_text(old)} with {sql_text(new)} in {column}")
            notes.reverse()
        return SqlEmptyDiagnosis(tuple(stmt[s:e] for s, e in empty), fixed_query, "; ".join(notes), "; ".join(hints))

    def _same_values(self, qcol: str, qtbl: str, wanted: str, max_distinct: int) -> list[str]:
        """Up to two distinct stored values of a column equal to `wanted` after normalisation, read row by row and
        stopped at the second (review 1, 29.11.2026); none when the column holds more than `max_distinct` distinct
        values, so that the search stays short and "exactly one" stays true (review 2, 29.11.2026)."""
        assert self._conn is not None
        distinct = f"SELECT DISTINCT {qcol} FROM {qtbl} WHERE {qcol} IS NOT NULL"
        (count,) = self._conn.execute(f"SELECT COUNT(*) FROM ({distinct} LIMIT ?)", (max_distinct + 1,)).fetchone()
        if count > max_distinct:
            return []
        same: list[str] = []
        for (v,) in self._conn.execute(distinct):
            if isinstance(v, str) and _norm_value(v) == wanted:
                same.append(v)
                if len(same) == 2:
                    break
        return same

    def _text_column_owner(self, qualifier: str, column: str,
                           from_tables: Sequence[SessionTable]) -> tuple[SessionTable, str] | None:
        """The one table of the FROM with a TEXT column named `column` (of the table `qualifier` names, when it names
        one); None when there is none or several, or the column is not TEXT."""
        tables = [t for t in from_tables if t.sql_name.lower() == qualifier.lower()] if qualifier else []
        owners = [(t, c) for t in (tables or from_tables) for c in t.meta.columns if c.name.lower() == column.lower()]
        if len(owners) != 1 or owners[0][1].sql_type != "TEXT":
            return None
        return owners[0][0], owners[0][1].name

    def repair(self, query: str, result: SqlResult, *, column_similarity: float, wide_columns: bool = False,
               wide_hint_max: int = 0) -> SqlRepair | None:
        """One unambiguous repair of `query`, which gave `result` (package B, 25.11.2026): a source's file name used
        as a table becomes its one table (with several, only a hint lists them); a syntax error loses its Markdown
        fences or a stray trailing "}", or gets the one closing parenthesis it misses at the end; an unknown column
        becomes the one column of the queried tables at least `column_similarity` alike, or, with `wide_columns`
        and none alike, the one column with the same years and quarters, else only a hint with at most
        `wide_hint_max` columns that have them (package E2, 29.11.2026). None when there is none."""
        if result.ok:
            return None
        if result.error_code == "no_such_column":
            return self._repair_column(query, result.error_message, column_similarity, wide_columns, wide_hint_max)
        files = self._repair_file_tables(query)
        if files is not None or result.error_code != "syntax":
            return files
        return _repair_syntax(query)

    def _repair_file_tables(self, query: str) -> SqlRepair | None:
        names = {t.sql_name.lower() for t in self._tables} | {v[0].lower() for v in self._helper_views}
        by_file: dict[str, list[SessionTable]] = {}
        for st in self._tables:
            by_file.setdefault(_file_key(st.original_file), []).append(st)
        changes: list[tuple[str, str]] = []
        for match in _FROM_TARGET_RE.finditer(_SQL_STRING_RE.sub("''", query)):
            target = match["target"]
            raw = target.strip('"`[]')
            if "." not in raw or raw.lower() in names:
                continue
            tables = by_file.get(_file_key(raw), [])
            if len({st.source_id for st in tables}) != 1:
                continue
            if len(tables) > 1:
                listed = ", ".join(st.sql_name for st in tables)
                return SqlRepair(hint=f"{tables[0].original_file} holds the tables {listed}; write one of them "
                                      f"instead of the file name.")
            changes.append((target, tables[0].sql_name))
        if not changes:
            return None
        new_names = dict(changes)
        repaired = _replace_outside_literals(
            query, _FROM_TARGET_RE, lambda m: m[0].replace(m["target"], new_names.get(m["target"], m["target"])))
        return SqlRepair(repaired, "; ".join(f"replaced {old} with {new}" for old, new in new_names.items()))

    def _repair_column(self, query: str, message: str, similarity: float, wide: bool = False,
                       hint_max: int = 0) -> SqlRepair | None:
        match = _NO_SUCH_COLUMN.search(message)
        # Every no_such_column result is made from a message that names the column.
        assert match is not None
        # The message of the error result ends the name with a full stop.
        bad = match.group(1).rstrip(".").strip('"`[]').split(".")[-1].strip('"`[]')
        tokens = set(_IDENT_TOKEN.findall(query.lower()))
        columns = {c.name.lower(): c.name for t in self._tables if t.sql_name.lower() in tokens for c in t.meta.columns}
        columns |= {c.lower(): c for v_name, v_cols, _ in self._helper_views if v_name.lower() in tokens
                    for c in v_cols}
        close = [name for low, name in columns.items()
                 if difflib.SequenceMatcher(None, bad.lower(), low).ratio() >= similarity]
        if len(close) == 1 and not _other_column(bad.lower(), close[0].lower()):
            return _replace_column(query, bad, close[0])
        if not wide:
            return None
        wide_match = _wide_candidates(bad, columns.values())
        # A name of only digits is never replaced: the same digits stand unquoted in the query as numbers too (review 1
        # of E2, 29.11.2026).
        if len(wide_match) == 1 and _WIDE_LETTER_RE.search(bad):
            return _replace_column(query, bad, wide_match[0])
        hint = _wide_hint(bad, list(columns.values()), hint_max)
        return SqlRepair(hint=hint) if hint else None

    def _known_schema_map(self) -> dict[str, tuple[str, tuple[str, ...]]]:
        schema: dict[str, tuple[str, tuple[str, ...]]] = {}
        for t in self._tables:
            schema[t.sql_name.lower()] = (t.sql_name, tuple(c.name for c in t.meta.columns))
        for v_name, v_cols, _ in self._helper_views:
            schema[v_name.lower()] = (v_name, v_cols)
        return schema

    def _error_result(self, error: sqlite3.Error, stmt: str = "") -> SqlResult:
        msg = str(error)
        low = msg.lower()
        if "interrupted" in low:
            return SqlResult(
                False, error_code="timeout",
                error_message=f"Query exceeded step limit ({self.execute_max_vm_steps} VM steps); add WHERE or LIMIT.",
            )
        if "too big" in low or "too large" in low:
            return SqlResult(False, error_code="limit",
                             error_message=f"Query exceeded SQLite value/expression size limit ({msg}).")
        if "not authorized" in low or "readonly" in low:
            return SqlResult(False, error_code="denied",
                             error_message="Only read-only SELECT queries are permitted.")
        if match := _NO_SUCH_TABLE.search(msg):
            wanted = match.group(1).strip('"`[]').lower()
            all_names = [t.sql_name for t in self._tables] + [v[0] for v in self._helper_views]
            substr = [n for n in all_names if wanted in n.lower() or n.lower() in wanted]
            close = difflib.get_close_matches(wanted, all_names, n=10, cutoff=0.35)
            ranked = list(dict.fromkeys([*substr, *close, *all_names[:15]]))[:15]
            return SqlResult(False, error_code="no_such_table",
                             error_message=f"{msg}. Closest/available tables: {', '.join(ranked)}")
        if match := _NO_SUCH_COLUMN.search(msg):
            raw_bad = match.group(1).strip('"`[]')
            bad_col = raw_bad.split(".")[-1].strip('"`[]').lower()
            schema = self._known_schema_map()
            refs = _extract_table_aliases(stmt)
            alias_to_tbl: dict[str, str] = {}
            tbl_to_alias: dict[str, str] = {}
            for raw_tbl, raw_al in refs:
                t_low = raw_tbl.lower()
                if t_low in schema and raw_al is not None:
                    alias_to_tbl[raw_al.lower()] = t_low
                    tbl_to_alias.setdefault(t_low, raw_al)
            tokens = set(_IDENT_TOKEN.findall(stmt.lower())) | {r[0].lower() for r in refs}
            parts: list[str] = []
            cand_cols: list[str] = []
            col_owners: dict[str, list[tuple[str, str]]] = {}
            if "_manifest" in tokens:
                parts.append(f"_manifest({_MANIFEST_COLS}) [metadata only; query actual table_name for data]")
            for v_name, v_cols, _ in self._helper_views:
                if v_name.lower() in tokens:
                    v_list = list(v_cols[:self.error_max_cols])
                    cand_cols.extend(v_list)
                    parts.append(f"{v_name}({', '.join(v_list)})")
                    for vc in v_cols:
                        col_owners.setdefault(vc.lower(), []).append((v_name, vc))
            matched = [t for t in self._tables if t.sql_name.lower() in tokens]
            target_tables = matched if matched else ([] if parts else self._tables[:6])
            for t in target_tables[:6]:
                t_cols = [c.name for c in t.meta.columns[:self.error_max_cols]]
                cand_cols.extend(t_cols)
                parts.append(f"{t.sql_name}({', '.join(t_cols)})")
                for c in t.meta.columns:
                    col_owners.setdefault(c.name.lower(), []).append((t.sql_name, c.name))
            low_to_exact = {c.lower(): c for c in reversed(cand_cols)}
            alias_hint = ""
            if "." in raw_bad:
                pfx_raw = raw_bad.rsplit(".", 1)[0].strip('"`[]')
                pfx_low = pfx_raw.lower()
                ref_t_low = alias_to_tbl.get(pfx_low) or (pfx_low if pfx_low in schema else None)
                if ref_t_low is not None:
                    ref_exact, ref_cols = schema[ref_t_low]
                    ref_col_map = {rc.lower(): rc for rc in ref_cols}
                    if bad_col in ref_col_map and pfx_low in tbl_to_alias and tbl_to_alias[pfx_low].lower() != pfx_low:
                        al = tbl_to_alias[pfx_low]
                        alias_hint = (
                            f" Hint: Table '{pfx_raw}' is aliased as '{al}'; "
                            f"write '{al}.{ref_col_map[bad_col]}' instead of '{raw_bad}'."
                        )
                    elif bad_col not in ref_col_map and bad_col in col_owners:
                        owners = col_owners[bad_col]
                        quals = list(dict.fromkeys(f"'{tbl_to_alias.get(ot.lower(), ot)}.{oc}'" for ot, oc in owners))
                        owners_str = ", ".join(f"'{ot}'" for ot, _ in owners[:4])
                        alias_hint = (
                            f" Hint: '{pfx_raw}' refers to '{ref_exact}' which has no '{bad_col}'; "
                            f"'{owners[0][1]}' is in {owners_str} (use {' or '.join(quals[:4])})."
                        )
                elif bad_col in col_owners:
                    owners = col_owners[bad_col]
                    if len(parts) <= 1 and len(owners) == 1 and owners[0][0].lower() not in tbl_to_alias:
                        alias_hint = f" Hint: '{raw_bad}' uses an undeclared table prefix; write '{owners[0][1]}' directly."
                    else:
                        quals = list(dict.fromkeys(f"'{tbl_to_alias.get(ot.lower(), ot)}.{oc}'" for ot, oc in owners))
                        alias_hint = f" Hint: '{pfx_raw}' is not a declared table/alias; use {' or '.join(quals[:4])}."
            close_low = difflib.get_close_matches(bad_col, list(low_to_exact.keys()), n=5, cutoff=0.45)
            close = [low_to_exact[k] for k in close_low]
            near = f" Closest: {', '.join(close)}." if close else ""
            return SqlResult(
                False, error_code="no_such_column",
                error_message=f"{msg}.{alias_hint}{near} Columns: {'; '.join(parts)}",
            )
        if "misuse of aggregate" in low:
            msg += (
                " Hint: Nested aggregates like SUM(... / SUM(...)) are invalid in SQL; "
                "use SUM(CASE WHEN ... THEN val ELSE 0 END) * 100.0 / SUM(val) instead."
            )
        elif amb_match := _AMBIGUOUS_COLUMN.search(msg):
            amb_col = amb_match.group(1).strip('"`[]').split(".")[-1].lower()
            schema = self._known_schema_map()
            quals: list[str] = []
            seen_q: set[str] = set()
            for raw_tbl, raw_al in _extract_table_aliases(stmt):
                t_low = raw_tbl.lower()
                if t_low in schema:
                    exact_tbl, cols = schema[t_low]
                    col_map = {c.lower(): c for c in cols}
                    if amb_col in col_map:
                        qual = f"{raw_al or exact_tbl}.{col_map[amb_col]}"
                        if qual not in seen_q:
                            seen_q.add(qual)
                            quals.append(qual)
            if len(quals) >= 2:
                msg += f" Hint: Qualify '{amb_col}' with its table/alias ({' or '.join(quals[:4])})."
            else:
                msg += " Hint: Qualify the column with its table or alias name (alias.column_name)."
        elif "syntax error" in low or "incomplete input" in low:
            stmt_low = stmt.lower()
            n_open, n_close = stmt.count("("), stmt.count(")")
            if "cast(" in stmt_low and n_open == n_close:
                msg += " Hint: CAST requires AS TYPE (e.g. CAST(x AS REAL)), or use ROUND(x)."
            elif n_open != n_close:
                msg += f" Hint: Unbalanced parentheses ({n_open} '(' vs {n_close} ')'); close every '('."
        return SqlResult(False, error_code="syntax", error_message=msg)

    def _record_provenance(self, columns: tuple[str, ...], rows: tuple[tuple[object, ...], ...], stmt: str) -> None:
        has_data = bool(rows) and any(v is not None for row in rows for v in row)
        if not self._current_read or not has_data:
            return
        batch_items: list[ProvenanceItem] = []

        def _push(source_id: str, locator: Locator, claim: str) -> None:
            key = (source_id, format_locator(locator))
            for idx, existing in enumerate(batch_items):
                if (existing.source_id, format_locator(existing.locator)) == key:
                    batch_items.pop(idx)
                    break
            batch_items.append(ProvenanceItem(source_id, locator, claim))

        parsed_sel = _split_select_from(_strip_sql_comments(stmt))
        has_top_agg = parsed_sel is not None and any(
            bool(_analyze_select_item(it)[0]) for it in parsed_sel[0]
        )
        is_exploratory = _EXPLORATORY_DISTINCT_RE.match(stmt) is not None and not has_top_agg
        real_row = (
            len(self._current_read) == 1
            and (self._current_read[0].sql_name, "_row") in self._current_read_cols
            and _has_bare_row_select(stmt, columns, expected_table=self._current_read[0].sql_name)
        )
        if real_row:
            st = self._current_read[0]
            row_idx = columns.index("_row")
            added = 0
            if st.meta.original_name == "markers" and "sheet" in columns:
                sheet_idx = columns.index("sheet")
                for row in rows:
                    r_val, s_val = row[row_idx], row[sheet_idx]
                    if isinstance(r_val, int) and not isinstance(r_val, bool) and isinstance(s_val, str) and s_val:
                        inner: InnerLocator = (
                            SheetRow(s_val, r_val) if can_format(SheetRow(s_val, r_val)) else Cell(s_val, f"A{r_val}")
                        )
                        loc: Locator = Member(st.meta.member_path, inner) if st.meta.member_path else inner
                        summary = ", ".join(
                            f"{col}={val}" for col, val in zip(columns, row) if col != "_row" and val is not None
                        ) or f"row {r_val} of {s_val}"
                        _push(st.source_id, loc, summary)
                        added += 1
                        if added >= self.max_row_cites:
                            break
            elif st.meta.original_name == "markers" and st.meta.locator_kind.removeprefix("member_") in (
                "html_table", "pdf_table",
            ):
                m_kind = st.meta.locator_kind.removeprefix("member_")
                tname_idx = columns.index("table_name") if "table_name" in columns else None
                src_data_tables = [
                    t for t in self._tables
                    if t.source_id == st.source_id and t.meta.original_name != "markers"
                ]
                tbl_by_name = {k: t for t in src_data_tables for k in (t.sql_name, t.meta.name)}
                for row in rows:
                    r_val = row[row_idx]
                    target_tbl = (
                        tbl_by_name.get(row[tname_idx])
                        if (tname_idx is not None and isinstance(row[tname_idx], str))
                        else (src_data_tables[0] if len(src_data_tables) == 1 else None)
                    )
                    if (
                        target_tbl is not None
                        and isinstance(r_val, int)
                        and not isinstance(r_val, bool)
                        and r_val >= 1
                        and self._row_exists(target_tbl.sql_name, r_val)
                    ):
                        tbl_no = target_tbl.meta.sheet_name or ("1:1" if m_kind == "pdf_table" else "1")
                        if m_kind == "pdf_table":
                            p_s, t_s = tbl_no.split(":", 1)
                            inner = PageTableRow(int(p_s), int(t_s), r_val)
                        else:
                            inner = TableRow(tbl_no, r_val)
                        loc = Member(st.meta.member_path, inner) if st.meta.member_path else inner
                        summary = ", ".join(
                            f"{col}={val}" for col, val in zip(columns, row) if col != "_row" and val is not None
                        ) or f"row {r_val} of table {tbl_no}"
                        _push(st.source_id, loc, summary)
                        added += 1
                        if added >= self.max_row_cites:
                            break
            elif st.meta.original_name != "markers":
                is_html_tbl = st.meta.locator_kind.removeprefix("member_") == "html_table"
                has_star = parsed_sel is not None and any(
                    it.strip() == "*" or it.strip().endswith(".*") for it in parsed_sel[0]
                )
                meta_col_map = {c.name.lower(): c for c in st.meta.columns if c.name != "_row"}
                orig_counts = Counter(
                    c.original.strip().casefold()
                    for c in st.meta.columns
                    if c.name != "_row" and c.original.strip()
                )
                for row in rows:
                    r_val = row[row_idx]
                    if isinstance(r_val, int) and not isinstance(r_val, bool) and self._row_exists(st.sql_name, r_val):
                        col_ref = ""
                        if is_html_tbl and not has_star:
                            tbl_no = st.meta.sheet_name or "1"
                            for c_name, c_val in reversed(list(zip(columns, row))):
                                if c_name != "_row" and c_val is not None and str(c_val).strip() != "":
                                    c_meta = meta_col_map.get(c_name.lower())
                                    if c_meta is not None:
                                        orig_s = c_meta.original.strip()
                                        cands = (
                                            (orig_s, c_meta.name)
                                            if orig_s and orig_counts[orig_s.casefold()] == 1
                                            else (c_meta.name,)
                                        )
                                        for cand_ref in cands:
                                            if cand_ref and can_format(TableCell(tbl_no, r_val, cand_ref)):
                                                col_ref = cand_ref
                                                break
                                        if col_ref:
                                            break
                        summary = ", ".join(
                            f"{col}={val}" for col, val in zip(columns, row) if col != "_row" and val is not None
                        ) or f"row {r_val} of {st.sql_name}"
                        _push(st.source_id, _make_locator(st.meta, r_val, col_ref), summary)
                        added += 1
                        if added >= self.max_row_cites:
                            break
            if added:
                self._query_batches.append((is_exploratory, batch_items))
                return
        result_brief = "; ".join(
            ", ".join(f"{col}={val}" for col, val in zip(columns, row) if val is not None)
            for row in rows[:2]
        ).strip("; ")
        for st in self._current_read:
            claim = f"{result_brief} ({st.meta.original_name})"
            _push(st.source_id, _make_locator(st.meta, None), claim)
        self._query_batches.append((is_exploratory, batch_items))

    def batch_count(self) -> int:
        return len(self._query_batches)

    def recent_provenance(self, since_batch: int = 0) -> tuple[ProvenanceItem, ...]:
        """Verified provenance items produced by data-bearing queries since `since_batch`."""
        batches = self._query_batches[max(0, since_batch):]
        if not batches:
            return ()
        primary_sources = {it.source_id for exp, items in batches if not exp for it in items}
        merged: list[ProvenanceItem] = []
        for exp, items in batches:
            for it in items:
                if exp and it.source_id in primary_sources:
                    continue
                key = (it.source_id, format_locator(it.locator))
                merged = [m for m in merged if (m.source_id, format_locator(m.locator)) != key]
                merged.append(it)
        return tuple(merged)

    def column_units(self) -> dict[str, str]:
        """Maps lowercased column names to their declared non-ambiguous table/column units."""
        out: dict[str, str] = {}
        for st in self._tables:
            t_unit = st.meta.unit.strip()
            for col in st.meta.columns:
                cu = col.unit.strip()
                if cu in ("comma_digits", "dot_digits") or cu in ISO_DATE_UNITS:
                    cu = ""
                u = cu or (t_unit if col.sql_type in ("INTEGER", "REAL") and col.name != "_row" else "")
                if u:
                    out.setdefault(col.name.lower(), u)
        return out

    def provenance(self) -> tuple[ProvenanceItem, ...]:
        """Verified source locations from data-bearing queries (superseding exploratory DISTINCT per source)."""
        return self.recent_provenance(0)

    def format_evidence(
        self,
        items: Sequence[ProvenanceItem],
        sources: Mapping[str, Source],
        *,
        max_citations: int,
        max_claim_chars: int,
    ) -> tuple[str, ...]:
        """Formats `items` into verified `SOURCE_ID | file, locator | claim` lines."""
        lines: list[str] = []
        for item in items:
            if item.source_id not in sources:
                continue
            claim = _clean_claim(item.claim, max_claim_chars) or f"Queried {sources[item.source_id].original_file}"
            lines.append(evidence_line(sources[item.source_id], format_locator(item.locator), claim))
            if len(lines) >= max_citations:
                break
        return tuple(lines)

    def evidence_lines(self, sources: Mapping[str, Source], *, max_citations: int,
                       max_claim_chars: int) -> tuple[str, ...]:
        """Builds formatted `SOURCE_ID | file, locator | claim` lines newest-first; empty if no data rows were read."""
        return self.format_evidence(
            tuple(reversed(self.provenance())), sources,
            max_citations=max_citations, max_claim_chars=max_claim_chars,
        )
