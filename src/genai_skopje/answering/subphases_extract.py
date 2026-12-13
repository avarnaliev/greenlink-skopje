"""Deterministic surface literal extraction for Phase-1 subphases P1 and P2 (package D1-P, 27.11.2026).

Extracts only literal surface facts from the question, Context, active SQL session, and lexicon.toml:
- P1: quoted literals, mentioned files/tables and top session tables, standalone numbers (masking filenames, dates,
  and accepted quotes), and all non-overlapping literal decimal-place phrases from [decimals].
- P2: 1-based indices of ?-ending sentences whose first word is in [yes_no] auxiliaries (excluding polite_requests),
  and literal matches from [both_phrases].
Never interprets temporal words, comparators, or polarity.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from genai_skopje.answering.lexicon import Lexicon, phrase_pattern
from genai_skopje.answering.prompts import EMPTY
from genai_skopje.answering.understanding import ops_text
from genai_skopje.dataset import Source
from genai_skopje.sql.engine import SessionTable
from genai_skopje.sql.store import ISO_DATE_UNITS

_QUOTE_RE = re.compile(
    r'"([^"\n]+)"|“([^”\n]+)”|„([^“”\n]+)[“”]|«([^»\n]+)»'
    r"|(?<!\w)‘(?!\s)([^‘’\n]+)(?<!\s)’(?!\w)"
    r"|(?<!\w)'(?!\s)(?!\d{2}s\b)([^'\n]+)(?<!\s)'(?!\w)"
)
_LITERAL_FILE_RE = re.compile(r"(?<![\w.\-])[A-Za-z0-9][\w.\-]*\.([A-Za-z0-9]{2,8})(?![\w\-]|\.\w)")
_SLASH_DATE_RE = re.compile(r"(?<![\w./\-])\d{1,2}([/.\-])\d{1,2}\1\d{4}(?![\w]|[./\-]\d)")
_ISO_DATE_RE = re.compile(r"(?<![\w\-])\d{4}-\d{2}-\d{2}(?![\w\-])")
_STANDALONE_NUM_RE = re.compile(
    r"(?<![\w/:.])(?<![A-Za-z]-)(?:\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)(?![\w/:]|(?:\.\d)|(?:,\d))"
)
_DECIMAL_DOT_RE = re.compile(r"\d+\.\d+")
_ABBREV_DOT_RE = re.compile(r"[A-Za-z0-9][\w.\-]*\.[A-Za-z0-9]+")
_SENTENCE_END_RE = re.compile(r"[.?!;]+(?=\s|$)")
_FIRST_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_LEADING_STRIP = " \t\r\n\"'‘“”„«(["
_TRAILING_STRIP = " \t\r\n\"'’”„»)]"
_IDENTIFIER_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ROW_COL = "_row"
_DEFAULT_QUOTE_MAX_CHARS = 80
_DEFAULT_MAX_TABLES = 4
_DEFAULT_MAX_COLS = 16


@dataclass(frozen=True)
class P1Facts:
    quoted: tuple[str, ...]
    mentioned_sources: tuple[str, ...]
    mentioned_tables: tuple[str, ...]
    numbers: tuple[str, ...]
    question_decimals: tuple[int, ...] = ()
    context_decimals: tuple[int, ...] = ()
    top_tables: tuple[str, ...] = ()


@dataclass(frozen=True)
class P2Facts:
    yes_no_sentences: tuple[int, ...]
    both_matched: tuple[str, ...]


def _boundary_pattern(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w.\-]){re.escape(name.lower())}(?![\w\-]|\.\w)", re.IGNORECASE)


def _whole_phrase_pattern(phrase: str) -> str:
    body = r"\s+".join(re.escape(word) for word in phrase.split())
    return rf"(?<!\w){body}(?!\w)"


def _extract_quotes(text: str, max_chars: int) -> tuple[tuple[str, ...], list[tuple[int, int]]]:
    found: list[str] = []
    spans: list[tuple[int, int]] = []
    for match in _QUOTE_RE.finditer(text):
        inner = next(group for group in match.groups() if group is not None)
        if len(inner) <= max_chars:
            found.append(inner)
            spans.append(match.span())
    return tuple(dict.fromkeys(found)), spans


def _extract_sources(
    question: str,
    context: str,
    sources: Sequence[Source],
    tables: Sequence[SessionTable],
    lexicon: Lexicon,
) -> tuple[tuple[str, ...], list[tuple[int, int]]]:
    candidates = tuple(dict.fromkeys(
        name for name in (*(s.original_file for s in sources), *(t.original_file for t in tables)) if name
    ))
    mentioned: list[str] = []
    seen_fold: set[str] = set()
    spans: list[tuple[int, int]] = []
    for name in candidates:
        pat = _boundary_pattern(name)
        q_hits = list(pat.finditer(question))
        if q_hits or pat.search(context) is not None:
            mentioned.append(name)
            seen_fold.add(name.casefold())
            spans.extend(hit.span() for hit in q_hits)
    ext_set = frozenset(lexicon.file_extensions)
    for is_question, text in ((True, question), (False, context)):
        for match in _LITERAL_FILE_RE.finditer(text):
            if match.group(1).lower() not in ext_set:
                continue
            if is_question:
                spans.append(match.span())
            raw_name = match.group(0)
            folded = raw_name.casefold()
            if folded not in seen_fold:
                seen_fold.add(folded)
                mentioned.append(raw_name)
    return tuple(mentioned), spans


def _table_mentioned(
    table: SessionTable, both: str, quoted_fold: set[str], mentioned_files: set[str],
    source_table_counts: dict[str, int], role_words: tuple[str, ...],
) -> bool:
    if table.original_file.casefold() in mentioned_files and source_table_counts.get(table.source_id, 0) == 1:
        return True
    names = tuple(dict.fromkeys(
        n.strip() for n in (table.sql_name, table.meta.original_name, table.meta.sheet_name, table.meta.member_path)
        if n and n.strip()
    ))
    role_alt = "|".join(re.escape(w) for w in role_words)
    for cand in names:
        if cand.casefold() in quoted_fold:
            return True
        if any(sep in cand for sep in ("_", ".", "-", " ")):
            if _boundary_pattern(cand).search(both) is not None:
                return True
        elif role_alt and re.search(
            rf"(?<!\w)(?:(?:{role_alt})\s+{re.escape(cand)}|{re.escape(cand)}\s+(?:{role_alt}))(?!\w)",
            both,
            re.IGNORECASE,
        ) is not None:
            return True
    return False


def _extract_numbers(question: str, mask_spans: Sequence[tuple[int, int]]) -> tuple[str, ...]:
    chars = list(question)
    for start, end in mask_spans:
        chars[start:end] = [" "] * (end - start)
    masked = "".join(chars)
    for pat in (_SLASH_DATE_RE, _ISO_DATE_RE):
        masked = pat.sub(lambda m: " " * len(m[0]), masked)
    return tuple(dict.fromkeys(match[0] for match in _STANDALONE_NUM_RE.finditer(masked)))


def _decimals_in(text: str, lexicon: Lexicon) -> tuple[int, ...]:
    if not text:
        return ()
    hits = sorted(
        (
            (match.start(), match.end(), places)
            for phrase, places in lexicon.decimals.items()
            for match in re.finditer(_whole_phrase_pattern(phrase), text, re.IGNORECASE)
        ),
        key=lambda item: (item[0], item[0] - item[1]),
    )
    kept: list[int] = []
    last_end = -1
    for start, end, places in hits:
        if start >= last_end:
            kept.append(places)
            last_end = end
    return tuple(dict.fromkeys(kept))


def extract_p1(
    question: str,
    context: str,
    lexicon: Lexicon,
    *,
    sources: Sequence[Source] = (),
    tables: Sequence[SessionTable] = (),
    top_source_ids: frozenset[str] = frozenset(),
    quote_max_chars: int = _DEFAULT_QUOTE_MAX_CHARS,
    max_tables: int = _DEFAULT_MAX_TABLES,
) -> P1Facts:
    """Deterministic P1 literal scan of quotes, filenames/tables, standalone numbers, and rounding phrases."""
    q_quotes, q_quote_spans = _extract_quotes(question, quote_max_chars)
    c_quotes, _ = _extract_quotes(context, quote_max_chars)
    mentioned_sources, file_spans = _extract_sources(question, context, sources, tables, lexicon)
    both = f"{question}\n{context}"
    quoted_fold = {item.casefold() for item in (*q_quotes, *c_quotes)}
    mentioned_files = {item.casefold() for item in mentioned_sources}
    counts: dict[str, int] = {}
    for tbl in tables:
        counts[tbl.source_id] = counts.get(tbl.source_id, 0) + 1
    role_words = lexicon.phrases["roles"].get("table", ())
    mentioned_tables = tuple(dict.fromkeys(
        tbl.sql_name for tbl in tables
        if _table_mentioned(tbl, both, quoted_fold, mentioned_files, counts, role_words)
    ))
    chosen = [tbl.sql_name for tbl in tables if tbl.source_id in top_source_ids] if top_source_ids else []
    top_tables = tuple(dict.fromkeys(chosen or [tbl.sql_name for tbl in tables[:max_tables]]))
    numbers = _extract_numbers(question, [*q_quote_spans, *file_spans])
    return P1Facts(
        quoted=q_quotes,
        mentioned_sources=mentioned_sources,
        mentioned_tables=mentioned_tables,
        numbers=numbers,
        question_decimals=_decimals_in(question, lexicon),
        context_decimals=_decimals_in(context, lexicon),
        top_tables=top_tables,
    )


def _split_sentences(question: str, lexicon: Lexicon) -> list[str]:
    chars = list(question)
    dotted_phrases = [p for p in (*lexicon.decimals, *lexicon.units) if "." in p]
    for pat in (_DECIMAL_DOT_RE, _ABBREV_DOT_RE, *(re.compile(_whole_phrase_pattern(p), re.I) for p in dotted_phrases)):
        for match in pat.finditer(question):
            chars[match.start():match.end()] = ["x"] * (match.end() - match.start())
    masked = "".join(chars)
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(masked):
        sentences.append(question[start:match.end()].strip())
        start = match.end()
    tail = question[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def extract_p2(question: str, context: str, lexicon: Lexicon) -> P2Facts:
    """Deterministic P2 scan of sentence-initial yes/no auxiliaries and literal 'both' phrases."""
    aux_set = frozenset(lexicon.yes_no_auxiliaries)
    polite_re = re.compile(
        r"^(?:" + "|".join(phrase_pattern(p) for p in lexicon.yes_no_polite) + r")",
        re.IGNORECASE,
    )
    yes_no: list[int] = []
    for idx, sentence in enumerate(_split_sentences(question, lexicon), start=1):
        if not sentence.rstrip(_TRAILING_STRIP).endswith("?"):
            continue
        cleaned = sentence.lstrip(_LEADING_STRIP).replace("’", "'")
        if polite_re.match(cleaned) is not None:
            continue
        first = _FIRST_WORD_RE.match(cleaned)
        if first is not None and first[0].lower() in aux_set:
            yes_no.append(idx)
    both_text = f"{question}\n{context}"
    hits = sorted(
        (match.start(), phrase)
        for phrase in lexicon.both_phrases
        for match in re.finditer(phrase_pattern(phrase), both_text, re.IGNORECASE)
    )
    return P2Facts(
        yes_no_sentences=tuple(yes_no),
        both_matched=tuple(dict.fromkeys(phrase for _, phrase in hits)),
    )


def format_p3_literals(p1: P1Facts, p2: P2Facts) -> str:
    """Compact literal summary passed to P3; EMPTY when no surface literal was found."""
    lines: list[str] = []
    if p1.quoted:
        lines.append("quoted literals: " + ", ".join(f'"{q}"' for q in p1.quoted))
    if p1.numbers:
        lines.append("standalone numbers: " + ", ".join(p1.numbers))
    if p1.question_decimals:
        lines.append("question decimals: " + ", ".join(map(str, p1.question_decimals)))
    if p1.context_decimals:
        lines.append("context decimals: " + ", ".join(map(str, p1.context_decimals)))
    if p1.mentioned_sources:
        lines.append("mentioned files: " + ", ".join(p1.mentioned_sources))
    if p1.mentioned_tables:
        lines.append("mentioned tables: " + ", ".join(p1.mentioned_tables))
    if p1.top_tables:
        lines.append("top session tables: " + ", ".join(p1.top_tables))
    if p2.yes_no_sentences:
        lines.append("yes/no question sentence(s): " + ", ".join(map(str, p2.yes_no_sentences)))
    if p2.both_matched:
        lines.append("both-values phrase(s): " + ", ".join(p2.both_matched))
    return "\n".join(lines) if lines else EMPTY


def _chosen_tables(
    tables: Sequence[SessionTable], top_source_ids: frozenset[str], max_tables: int,
) -> list[SessionTable]:
    chosen = [tbl for tbl in tables if tbl.source_id in top_source_ids] if top_source_ids else []
    return (chosen or list(tables))[:max_tables]


def format_p4_literals(
    p1: P1Facts,
    tables: Sequence[SessionTable] = (),
    top_source_ids: frozenset[str] = frozenset(),
    *,
    max_tables: int = _DEFAULT_MAX_TABLES,
    max_cols: int = _DEFAULT_MAX_COLS,
) -> str:
    """Compact literals and top session table columns passed to P4; EMPTY when empty."""
    lines: list[str] = []
    if p1.quoted:
        lines.append("quoted literals: " + ", ".join(f'"{q}"' for q in p1.quoted))
    if p1.numbers:
        lines.append("numbers: " + ", ".join(p1.numbers))
    shown = _chosen_tables(tables, top_source_ids, max_tables)
    if shown:
        rendered: list[str] = []
        for tbl in shown:
            cols = [c.name for c in tbl.meta.columns if c.name != _ROW_COL][:max_cols]
            rendered.append(f"{tbl.sql_name}({', '.join(cols)})")
        lines.append("session tables: " + "; ".join(rendered))
    return "\n".join(lines) if lines else EMPTY


def format_p4_ops(lexicon: Lexicon) -> str:
    """Lexicon cues for analytical ops, polarity, and comparators passed to P4."""
    pol_lines = [f"{name}: {', '.join(words)}" for name, words in lexicon.phrases["polarity"].items()]
    cmp_lines = [f"{name}: {', '.join(words)}" for name, words in lexicon.phrases["comparators"].items()]
    return "\n".join([ops_text(lexicon), "Polarity:", *pol_lines, "Comparators:", *cmp_lines])


def format_date_columns(
    tables: Sequence[SessionTable],
    lexicon: Lexicon,
    top_source_ids: frozenset[str] = frozenset(),
    *,
    max_tables: int = _DEFAULT_MAX_TABLES,
) -> str:
    """Candidate date/year columns in top session tables using lexicon date/year words; EMPTY when none."""
    cues = {
        tok
        for phrase in (*lexicon.date_words, *lexicon.phrases["periods"].get("year", ()))
        for tok in _IDENTIFIER_TOKEN_RE.findall(phrase.lower())
    }
    found: list[str] = []
    for tbl in _chosen_tables(tables, top_source_ids, max_tables):
        for col in tbl.meta.columns:
            if col.name == _ROW_COL:
                continue
            tokens = set(_IDENTIFIER_TOKEN_RE.findall(f"{col.name} {col.original}".lower()))
            if col.unit in ISO_DATE_UNITS or bool(tokens & cues):
                found.append(f"{tbl.sql_name}.{col.name}")
    return ", ".join(found) if found else EMPTY
