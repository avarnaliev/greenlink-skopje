"""Document passage search, exact locator narrowing, deterministic numeric verification,
and document-convention extraction for the SQL v2 agent (Round 010).

Stdlib-only (reusing existing project readers, `pypdf`, and Round 008's BM25 / multilingual folding):
1. `search_document_passages`: searches PDF pages, Markdown headings/paragraphs, plain-text paragraphs,
   workbook notes sheets, and non-tabular ZIP members via fielded Okapi BM25 (`sql/linking.py`) with
   Cyrillic/Latin folding, Latin accent folding, stemming, years, numbers, and codes.
2. `format_document_passages`: formats ranked top passages `[D1..Dk]` with exact file + page/heading
   locators within strict character and token limits.
3. `verify_document_answer` & `narrow_passage_locator`: deterministically verifies that every numeric
   value cited from a document actually stands in the cited passage BEFORE it enters the answer, and
   narrows locators to exact page + line / section line / sheet row.
4. `extract_document_conventions`: parses general edition/sheet, unit, rounding, and excluded-record
   conventions from top document passages so they apply to SQL results just like Context conventions.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from genai_skopje.dataset import Source
from genai_skopje.locators import (
    Cell,
    Description,
    InnerLocator,
    Line,
    Lines,
    Locator,
    Member,
    Note,
    Page,
    PageLine,
    PageLines,
    Section,
    SheetRow,
    can_format,
    format_locator,
)
from genai_skopje.packing import PackingSettings, SourceAlias, estimate_tokens
from genai_skopje.readers import Piece
from genai_skopje.retrieval.index import Index
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.sql.engine import ProvenanceItem
from genai_skopje.sql.linking import bm25_field_scores, tokenize_linking
from genai_skopje.sql.multipart import (
    ContextConventions,
    extract_context_conventions,
    merge_conventions,
    normalize_unit,
)
from genai_skopje.sql.store import SourceSql

_WORKBOOK_READERS = frozenset({"xlsx", "ods"})
_MINUS = "\u2212"
_CLOSE = 1e-9

# Matches decimal/code tokens such as "145.20", "pm2.5", "zn-04" for extra lexical precision.
_EXTRA_CODE_RE = re.compile(r"\b(?:[a-z]{1,6}[-_]\d{1,5}|\d+[.,]\d+|[a-z]+\d+[.,]\d+)\b", re.IGNORECASE)

# Standalone numbers (EN & EU/MK formats), avoiding alphanumeric codes like "ZN-04" or "D1".
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<sign>[+-])?"
    r"(?P<num>"
    r"\d{1,3}(?:\.\d{3})+,\d+"           # EU thousands + decimal comma: 1.250,50
    r"|\d{1,3}(?:[ \u00a0\u202f]\d{3})+,\d+"  # space thousands + decimal comma: 1 250,50
    r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?"     # EN thousands (+ optional decimal): 1,250.50
    r"|\d+,\d+"                           # decimal comma: 412,5
    r"|\d+(?:\.\d+)?"                     # plain int or decimal dot: 412.50, 10000
    r")"
    r"(?P<pct>\s*%|(?:\s+per\s*cent|\s+percent|\s+проценти)\b)?"
    r"(?![A-Za-z0-9_]*\d)",
    re.IGNORECASE,
)
_PART_LABEL_RE = re.compile(r"\b(?:part|дел|page|страница|line|ред)\s+\d+\b", re.IGNORECASE)
_NEG_DIR_RE = re.compile(
    r"\b(?:reduct\w*|decreas\w*|drop\w*|fell|fall\w*|declin\w*|loss\w*|deficit|lower|minus|намал\w*|пад\w*)\b",
    re.IGNORECASE,
)

# General convention extraction patterns for documents (zero source/dataset-specific word lists).
_UNIT_ALT = (
    r"km²|km2|m²|m2|ha|hectares?|хектари|square\s+kilomet(?:re|er)s?|square\s+met(?:re|er)s?"
    r"|kilomet(?:re|er)s?|met(?:re|er)s?|km|m|cm|mm|miles?|mi"
    r"|TWh|GWh|MWh|kWh|Wh|Mt|kt|tonnes?|tons?|kg|t"
    r"|minutes?|mins?|min|hours?|hrs?|h|seconds?|secs?|s|days?"
    r"|percent(?:age|s)?|проценти|%|EUR|USD|GBP|MKD"
)
_DOC_SOURCE_UNIT_RE = re.compile(
    rf"(?:\b(?:table|column|data|values?|figures?|areas?|lengths?|measurements?|quantities)\b[^.;\n]{{0,40}}?"
    rf"\b(?:are\s+)?(?:measured|recorded|stored|given)\s+in\s+(?:[a-z]+\s+){{0,3}}(?:\()?(?P<u>{_UNIT_ALT})(?![A-Za-z0-9_/-])"
    rf"|\b(?:вредностите|колоните|табелата)\b[^.;\n]{{0,40}}?\b(?:се\s+)?(?:мерени|дадени|запишани)\s+во\s+"
    rf"(?:[а-шѓќљњџѕ]+\s+){{0,2}}(?:\()?(?P<u2>{_UNIT_ALT})(?![A-Za-z0-9_/-]))",
    re.IGNORECASE,
)
_DOC_REPORT_UNIT_RE = re.compile(
    rf"(?:\b(?:report(?:ed)?|express(?:ed)?|present(?:ed)?|convert(?:ed)?|must\s+be\s+reported|should\s+be\s+reported"
    rf"|output\s+unit|reporting\s+unit)\b[^.;\n]{{0,40}}?(?:\bin|\bto|:)\s+(?:[a-z]+\s+){{0,3}}(?:\()?(?P<u>{_UNIT_ALT})(?![A-Za-z0-9_/-])"
    rf"|\b(?:да\s+се\s+израз\w*|се\s+изразува\w*|прикаж\w*\s+во|единица\s+за\s+известување)\b[^.;\n]{{0,30}}?"
    rf"(?:\bво|:)\s*(?:[а-шѓќљњџѕ]+\s+){{0,2}}(?:\()?(?P<u2>{_UNIT_ALT})(?![A-Za-z0-9_/-]))",
    re.IGNORECASE,
)
_DOC_EDITION_RE = re.compile(
    r"(?:\b(?:authoritative|official|latest|current|valid|use\s+(?:the\s+)?)\s*edition(?:\s*(?:is|:))?\s+"
    r"(?P<e1>\d{4}(?:[.\-]\d+)?)"
    r"|\bedition\s+(?P<e2>\d{4}(?:[.\-]\d+)?)\s+(?:supersedes|is\s+(?:the\s+)?(?:authoritative|official|final))"
    r"|\b(?:важечко|официјално|последно)\s+издание(?:\s*(?:е|:))?\s+(?P<e3>\d{4}(?:[.\-]\d+)?)"
    r"|\b(?:use|користи(?:\s+го)?)\s+(?:the\s+)?(?:sheet|tab|лист(?:от)?)\s+"
    r"['\"\u201c\u201e]?(?P<s1>[A-Za-z0-9_.\-]{2,40})['\"\u201d\u201f]?)",
    re.IGNORECASE,
)
_DOC_ROUNDING_DIRECTIVE_RE = re.compile(
    r"\b(?:round(?:ed)?\s+(?:all\s+\w+\s+)?to\s+\d+\s+decimal|nearest\s+(?:integer|whole\s+number|tenth|hundredth)"
    r"|заокруж\w*\s+на)\b",
    re.IGNORECASE,
)
_EXCL_CLAUSE_RE = re.compile(
    r"(?:\b(?:exclude|omit|ignore|do\s+not\s+include|excluding|excluded\s+from)\b[^.;\n]{0,120}"
    r"|\b(?:исклучи|исклучени\s+се|не\s+вклучувај)\b[^.;\n]{0,120})",
    re.IGNORECASE,
)
_EXCL_COL_VAL_RE = re.compile(
    r"\b(?:where|with|со)\s+(?P<col>[a-zA-Z_][a-zA-Z0-9_]{1,30}|статус|ознака|тип)\s*"
    r"(?:=|is|marked|flagged)?\s*(?P<vals>['\"`][^'\"`]{1,40}['\"`](?:\s*(?:,|or|and|или|и)\s*['\"`][^'\"`]{1,40}['\"`])*)",
    re.IGNORECASE,
)
_QUOTED_VAL_RE = re.compile(r"['\"`]([^'\"`]{1,40})['\"`]")
_BRACKET_FLAG_RE = re.compile(r"\[[A-Za-z0-9]{1,4}\]")
_BARE_EXCL_WORD_RE = re.compile(
    r"\b(?:exclude|omit|ignore|do\s+not\s+include)\s+(?:all\s+)?(?P<w>[a-zA-Z]{3,24})\s+(?:records?|rows?|entries)\b",
    re.IGNORECASE,
)
_SAFE_BARE_EXCL_WORDS = frozenset({
    "draft", "provisional", "preliminary", "cancelled", "canceled", "deleted",
    "inactive", "invalid", "test", "duplicate", "duplicates", "superseded", "archived", "obsolete",
})
_CELL_REF_PREFIX_RE = re.compile(r"(?:^|(?<=\s))[A-Z]{1,3}\d+:\s*")
_MK_COL_MAP = {"статус": "status", "ознака": "flag", "тип": "type"}


@dataclass(frozen=True)
class DocumentConfig:
    max_passages: int = 6
    max_passages_per_source: int = 3
    passage_max_chars: int = 600
    max_tokens: int = 1200
    max_source_bytes: int = 67_108_864
    max_text_chars: int = 500_000
    bm25_k1: float = 0.6
    bm25_b: float = 0.85
    head_weight: float = 2.0
    # The answering setting sql_html_tables: with it on, the line numbers of a passage never pass the last line of its
    # locator (round 019); off, they are as before (decision of 25.11.2026).
    html_tables: bool = True


@dataclass(frozen=True)
class DocumentProblem:
    source_id: str
    original_file: str
    kind: str


@dataclass(frozen=True)
class DocumentPassage:
    label: str
    source_id: str
    source_alias: str
    original_file: str
    locator: Locator
    heading: str
    text: str
    excerpt: str
    numbered_lines: tuple[tuple[int, str], ...]
    score: float


@dataclass(frozen=True)
class DocumentSearchResult:
    passages: tuple[DocumentPassage, ...]
    problems: tuple[DocumentProblem, ...]
    companion_texts: Mapping[str, tuple[str, tuple[str, ...]]]


@dataclass(frozen=True)
class DocumentCitation:
    label: str
    claim: str = ""


@dataclass(frozen=True)
class DocumentVerificationResult:
    verified: bool
    provenance: tuple[ProvenanceItem, ...]
    unverified_numbers: tuple[str, ...] = ()
    unknown_labels: tuple[str, ...] = ()


def _doc_tokens(text: str) -> list[str]:
    toks = tokenize_linking(text)
    for m in _EXTRA_CODE_RE.finditer(text):
        raw = m.group(0).lower().replace(",", ".")
        toks.append(raw)
        compact = re.sub(r"[-_]", "", raw)
        if compact != raw:
            toks.append(compact)
    return toks


def _trim_excerpt(text: str, limit: int) -> str:
    clean = "\n".join(" ".join(ln.split()) for ln in text.splitlines() if ln.strip())
    if len(clean) <= limit:
        return clean
    if limit <= 1:
        return "…"
    cut = clean[:limit].rfind(" ")
    return (clean[:cut] if cut > limit // 2 else clean[:limit - 1]).rstrip() + "…"


def _notes_sheets_for_index(idx: Index) -> set[str]:
    cat = idx.catalogue()
    if cat is None:
        return set()
    out: set[str] = set()
    if cat.notes_sheet:
        out.add(cat.notes_sheet)
    for sheet in cat.sheets:
        if not sheet.blocks:
            out.add(sheet.name)
    return out


def _is_doc_locator(loc: Locator, *, notes_sheets: set[str], member_tables: set[str]) -> bool:
    inner: Locator = loc
    if isinstance(inner, Member):
        if inner.member in member_tables:
            return False
        inner = inner.locator
    # An admitted description of an image or a scanned page is a passage too (round 013, 23.11.2026).
    if isinstance(inner, (Page, PageLine, PageLines, Section, Line, Lines, Description)):
        return True
    if isinstance(inner, (SheetRow, Cell, Note)):
        return inner.sheet in notes_sheets
    return False


def _chunk_numbered_lines(
    numbered: Sequence[tuple[int, str]],
    max_chars: int,
    *,
    split_on_blank: bool,
) -> list[tuple[tuple[int, str], ...]]:
    groups: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    cur_len = 0
    for ln_no, ln in numbered:
        stripped = ln.strip()
        if not stripped:
            if split_on_blank and cur:
                groups.append(cur)
                cur = []
                cur_len = 0
            continue
        add_len = len(stripped) + (1 if cur else 0)
        if cur and cur_len + add_len > max_chars:
            groups.append(cur)
            cur = [(ln_no, stripped)]
            cur_len = len(stripped)
        else:
            cur.append((ln_no, stripped))
            cur_len += add_len
    if cur:
        groups.append(cur)
    return [tuple(g) for g in groups]


def _make_section_or_lines(title: str, first: int, last: int) -> InnerLocator:
    sec = Section(title, first, last)
    if can_format(sec):
        return sec
    return Line(first) if first == last else Lines(first, last)


def _segment_inner_piece(
    loc: InnerLocator,
    text: str,
    max_chars: int,
    *,
    html_tables: bool = True,
) -> list[tuple[InnerLocator, str, str, tuple[tuple[int, str], ...]]]:
    raw_lines = text.splitlines()
    if isinstance(loc, Page):
        numbered = [(i, ln) for i, ln in enumerate(raw_lines, start=1) if ln.strip()]
        if not numbered:
            return []
        if len(text.strip()) <= max_chars * 2:
            full = "\n".join(ln.strip() for _, ln in numbered)
            return [(loc, "", full, tuple((n, ln.strip()) for n, ln in numbered))]
        out = []
        for grp in _chunk_numbered_lines(numbered, max_chars, split_on_blank=False):
            a, b = grp[0][0], grp[-1][0]
            sub_loc: InnerLocator = PageLine(loc.page, a) if a == b else PageLines(loc.page, a, b)
            out.append((sub_loc, "", "\n".join(ln for _, ln in grp), grp))
        return out

    if isinstance(loc, PageLine):
        clean = text.strip()
        return [(loc, "", clean, ((loc.line, clean),))] if clean else []

    if isinstance(loc, PageLines):
        numbered = [(loc.first + idx, ln) for idx, ln in enumerate(raw_lines) if ln.strip()]
        if not numbered:
            return []
        out = []
        for grp in _chunk_numbered_lines(numbered, max_chars, split_on_blank=False):
            a, b = grp[0][0], grp[-1][0]
            sub_loc = PageLine(loc.page, a) if a == b else PageLines(loc.page, a, b)
            out.append((sub_loc, "", "\n".join(ln for _, ln in grp), grp))
        return out

    # Round 019 keeps line numbers within the locator, only with the HTML tables on (decision of 25.11.2026).
    def number(first: int, last: int, idx: int) -> int:
        return min(first + idx, last) if html_tables else first + idx

    if isinstance(loc, Section):
        numbered = [(number(loc.first, loc.last, idx), ln) for idx, ln in enumerate(raw_lines)]
        groups = _chunk_numbered_lines(numbered, max_chars, split_on_blank=True)
        out = []
        for grp in groups:
            a, b = grp[0][0], grp[-1][0]
            sub_loc = _make_section_or_lines(loc.title, a, b)
            out.append((sub_loc, loc.title or "", "\n".join(ln for _, ln in grp), grp))
        return out

    if isinstance(loc, (Line, Lines)):
        start_ln = loc.line if isinstance(loc, Line) else loc.first
        end_ln = loc.line if isinstance(loc, Line) else loc.last
        numbered = [(number(start_ln, end_ln, idx), ln) for idx, ln in enumerate(raw_lines)]
        groups = _chunk_numbered_lines(numbered, max_chars, split_on_blank=True)
        out = []
        for grp in groups:
            a, b = grp[0][0], grp[-1][0]
            sub_loc = Line(a) if a == b else Lines(a, b)
            out.append((sub_loc, "", "\n".join(ln for _, ln in grp), grp))
        return out

    # SheetRow, Cell, Note, etc. — semantic sheet name only (never synthetic "row N" numbers in BM25 headings!).
    clean = text.strip()
    if not clean:
        return []
    row_no = loc.row if isinstance(loc, SheetRow) else (loc.note if isinstance(loc, Note) else 1)
    sheet_heading = loc.sheet if isinstance(loc, (SheetRow, Cell, Note)) else ""
    return [(loc, sheet_heading, clean, ((row_no, clean),))]


def _segment_piece(
    piece: Piece,
    max_chars: int,
    *,
    html_tables: bool = True,
) -> list[tuple[Locator, str, str, tuple[tuple[int, str], ...]]]:
    loc = piece.locator
    if isinstance(loc, Member):
        inner_segs = _segment_inner_piece(loc.locator, piece.text, max_chars, html_tables=html_tables)
        out: list[tuple[Locator, str, str, tuple[tuple[int, str], ...]]] = []
        for sub_loc, heading, body, nlines in inner_segs:
            wrapped: Locator = Member(loc.member, sub_loc)
            if can_format(wrapped):
                out.append((wrapped, f"{loc.member} {heading}".strip(), body, nlines))
        return out
    return [
        (sub_loc, heading, body, nlines)
        for sub_loc, heading, body, nlines in _segment_inner_piece(loc, piece.text, max_chars, html_tables=html_tables)
        if can_format(sub_loc)
    ]


def search_document_passages(
    question: str,
    aliases: Sequence[SourceAlias],
    materialized: Mapping[str, SourceSql],
    sources: Mapping[str, Source],
    index_store: IndexStore,
    packing: PackingSettings,
    *,
    guide_ids: set[str] | None = None,
    allowed_workbook_ids: set[str] | frozenset[str] | None = None,
    cfg: DocumentConfig = DocumentConfig(),
) -> DocumentSearchResult:
    """Searches all case documents (PDF, Markdown/text, workbook notes, mixed ZIP docs) via Round 008 BM25."""
    gids = guide_ids or set()
    problems: list[DocumentProblem] = []
    comp_texts: dict[str, tuple[str, tuple[str, ...]]] = {}
    # (source_id, source_alias, file, locator, heading, full_text, numbered_lines, doc_order)
    candidates: list[tuple[str, str, str, Locator, str, str, tuple[tuple[int, str], ...], int]] = []
    order = 0

    for alias in aliases:
        sid = alias.source_id
        if alias.problem is not None:
            problems.append(DocumentProblem(sid, alias.file, alias.problem))
            continue
        source = sources.get(sid)
        if source is None:
            continue
        is_g = sid in gids
        mat = materialized.get(sid)
        is_workbook = (mat is not None and mat.reader in _WORKBOOK_READERS) or (alias.reader in _WORKBOOK_READERS)
        is_pure_tabular = mat is not None and bool(mat.tables) and not mat.has_documents and not is_workbook
        if not is_g and is_pure_tabular:
            continue
        if is_workbook and allowed_workbook_ids is not None and sid not in allowed_workbook_ids:
            continue
        if not is_workbook and not is_g and source.bytes > cfg.max_source_bytes:
            problems.append(DocumentProblem(sid, alias.file, "too_large"))
            continue

        idx = index_store.get(source)
        if isinstance(idx, SourceProblem):
            problems.append(DocumentProblem(sid, alias.file, idx.kind))
            continue

        if is_g:
            # Guides are already included verbatim in packed.guides_text; keep for table linking only, never duplicate in [D1..Dk].
            guide_texts = tuple(txt for _, txt in idx.texts() if txt and txt.strip())
            if guide_texts:
                comp_texts[sid] = (alias.file, guide_texts)
            continue

        notes_sheets = _notes_sheets_for_index(idx) if is_workbook else set()
        if is_workbook and not notes_sheets:
            continue
        if not is_workbook and idx.text_chars() > cfg.max_text_chars:
            problems.append(DocumentProblem(sid, alias.file, "too_large"))
            continue

        member_tables = (
            {
                t.member_path for t in mat.tables
                if t.member_path and t.locator_kind not in ("member_html_table", "member_pdf_table")
            }
            if mat is not None else set()
        )
        raw_texts_for_comp: list[str] = []
        notes_chars = 0
        notes_overflow = False
        for piece_id, raw_txt in idx.texts():
            if not raw_txt or not raw_txt.strip():  # pragma: no cover
                continue
            if not is_workbook:
                raw_texts_for_comp.append(raw_txt)
            piece = idx.piece(piece_id)
            if not _is_doc_locator(piece.locator, notes_sheets=notes_sheets, member_tables=member_tables):
                continue
            if is_workbook:
                notes_chars += len(raw_txt)
                if notes_chars > cfg.max_text_chars:
                    notes_overflow = True
                    break
            segments = _segment_piece(piece, cfg.passage_max_chars, html_tables=cfg.html_tables)
            for seg_loc, heading, body, nlines in segments:
                candidates.append((sid, alias.alias, alias.file, seg_loc, heading, body, nlines, order))
                order += 1

        if notes_overflow:
            problems.append(DocumentProblem(sid, alias.file, "too_large"))
        if raw_texts_for_comp:
            comp_texts[sid] = (alias.file, tuple(raw_texts_for_comp))

    if not candidates or cfg.max_passages <= 0 or cfg.max_tokens <= 0:
        return DocumentSearchResult((), tuple(problems), comp_texts)

    q_toks = _doc_tokens(question)
    head_docs = [_doc_tokens(f"{fn} {hd}") for _, _, fn, _, hd, _, _, _ in candidates]
    body_docs = [
        _doc_tokens(_CELL_REF_PREFIX_RE.sub(" ", body) if isinstance(loc, (SheetRow, Cell)) else body)
        for _, _, _, loc, _, body, _, _ in candidates
    ]
    h_sc = bm25_field_scores(q_toks, head_docs, k1=cfg.bm25_k1, b=cfg.bm25_b)
    b_sc = bm25_field_scores(q_toks, body_docs, k1=cfg.bm25_k1, b=cfg.bm25_b)
    scores = [h_sc[i] * cfg.head_weight + b_sc[i] for i in range(len(candidates))]

    ranked = sorted(
        range(len(candidates)),
        key=lambda i: (round(scores[i], 6), -candidates[i][7]),
        reverse=True,
    )
    selected: list[DocumentPassage] = []
    per_source: dict[str, int] = {}
    used_tokens = 0
    seen_key: set[tuple[str, str]] = set()
    for i in ranked:
        sc = scores[i]
        sid, salias, fn, loc, heading, body, nlines, _ = candidates[i]
        if sc <= 0.0:
            break
        if cfg.max_passages_per_source > 0 and per_source.get(sid, 0) >= cfg.max_passages_per_source:
            continue
        loc_s = format_locator(loc)
        if (sid, loc_s) in seen_key:
            continue
        excerpt = _trim_excerpt(body, cfg.passage_max_chars)
        label = f"D{len(selected) + 1}"
        block_tok = estimate_tokens(f"[{label}] {salias}: {fn}, {loc_s}\n{excerpt}", packing) + 2
        if used_tokens + block_tok > cfg.max_tokens:
            if not selected:
                continue
            break
        seen_key.add((sid, loc_s))
        per_source[sid] = per_source.get(sid, 0) + 1
        used_tokens += block_tok
        selected.append(DocumentPassage(
            label=label,
            source_id=sid,
            source_alias=salias,
            original_file=fn,
            locator=loc,
            heading=heading,
            text=body,
            excerpt=excerpt,
            numbered_lines=nlines,
            score=round(sc, 6),
        ))
        if len(selected) >= cfg.max_passages:
            break

    return DocumentSearchResult(tuple(selected), tuple(problems), comp_texts)


def format_document_passages(
    passages: Sequence[DocumentPassage],
    packing: PackingSettings,
    *,
    max_tokens: int,
) -> str:
    """Formats selected labeled document passages with exact file + page/heading locators within `max_tokens`."""
    if not passages or max_tokens <= 0:
        return ""
    blocks: list[str] = []
    used = 0
    for p in passages:
        block = f"[{p.label}] {p.source_alias}: {p.original_file}, {format_locator(p.locator)}\n{p.excerpt}"
        btok = estimate_tokens(block, packing) + 2
        if used + btok > max_tokens:
            if not blocks:
                continue
            break
        blocks.append(block)
        used += btok
    return "\n\n".join(blocks)


def _parse_single_number(sign: str, num_raw: str) -> tuple[float, int] | None:
    s = num_raw.replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            # EU thousands + decimal comma: 1.250,50 -> 1250.50
            plain = s.replace(".", "").replace(",", ".")
        else:
            # EN thousands + decimal dot: 1,250.50 -> 1250.50
            plain = s.replace(",", "")
    elif "," in s:
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", s):
            plain = s.replace(",", "")
        else:
            plain = s.replace(",", ".")
    else:
        plain = s
    try:
        val = float(plain)
    except ValueError:  # pragma: no cover
        return None
    if sign == "-":
        val = -val
    dec = len(plain.partition(".")[2])
    return val, dec


def extract_numbers_from_text(text: str, *, strip_part_labels: bool = False) -> list[tuple[str, float, int, bool]]:
    """Extracts `(raw, value, decimals, is_percent)` tuples from text in EN and EU/MK formats."""
    work = text.replace(_MINUS, "-")
    if strip_part_labels:
        work = _PART_LABEL_RE.sub(" ", work)
    out: list[tuple[str, float, int, bool]] = []
    for m in _NUM_TOKEN_RE.finditer(work):
        sign = m.group("sign") or ""
        num_raw = m.group("num")
        parsed = _parse_single_number(sign, num_raw)
        if parsed is None:  # pragma: no cover
            continue
        val, dec = parsed
        is_pct = bool(m.group("pct"))
        out.append((f"{sign}{num_raw}", val, dec, is_pct))
    return out


def _matches_num(p_val: float, p_dec: int, val: float, dec: int) -> bool:
    if abs(p_val - val) <= _CLOSE or abs(round(p_val, dec) - val) <= _CLOSE:
        return True
    # Accept both half-up and half-even rounding when source number has strictly higher decimal precision.
    if p_dec > dec:
        tol = 0.5 * (10.0 ** (-dec)) + _CLOSE
        if abs(p_val - val) <= tol:
            return True
    return False


def _num_in_pool(
    val: float,
    dec: int,
    is_pct: bool,
    pool: Sequence[tuple[float, int, bool]],
    *,
    allow_neg_mag: bool = False,
) -> bool:
    for p_val, p_dec, _p_pct in pool:
        if _matches_num(p_val, p_dec, val, dec):
            return True
        if allow_neg_mag and val < 0 and p_val > 0 and _matches_num(p_val, p_dec, abs(val), dec):
            return True
        if is_pct and 0.0 < abs(p_val) < 1.0:
            scaled = p_val * 100.0
            if _matches_num(scaled, max(0, p_dec - 2), val, dec):
                return True
    return False


def _narrow_inner_locator(loc: InnerLocator, line_no: int) -> InnerLocator:
    if isinstance(loc, (Page, PageLines)):
        return PageLine(loc.page, line_no)
    if isinstance(loc, Section):
        return _make_section_or_lines(loc.title, line_no, line_no)
    if isinstance(loc, Lines):
        return Line(line_no)
    return loc


def narrow_passage_locator(
    passage: DocumentPassage,
    *,
    target_numbers: Sequence[tuple[float, int, bool]] = (),
    claim: str = "",
) -> tuple[Locator, str]:
    """Narrows a passage locator to the exact line/sentence holding the verified value or claim."""
    lines = passage.numbered_lines
    if not lines:
        return passage.locator, passage.excerpt
    claim_toks = set(_doc_tokens(claim)) if claim else set()
    best_score = (-1, -1, 0)
    best_pair = lines[0]
    for idx, (line_no, line_text) in enumerate(lines):
        line_nums = [(v, d, pct) for _, v, d, pct in extract_numbers_from_text(line_text)]
        neg_ok = _NEG_DIR_RE.search(line_text) is not None
        num_hits = sum(
            1 for v, d, pct in target_numbers if _num_in_pool(v, d, pct, line_nums, allow_neg_mag=neg_ok)
        )
        tok_hits = len(claim_toks & set(_doc_tokens(line_text))) if claim_toks else 0
        score = (num_hits, tok_hits, -idx)
        if score > best_score:
            best_score = score
            best_pair = (line_no, line_text)

    best_no, best_line = best_pair
    loc = passage.locator
    if isinstance(loc, Member):
        narrowed: Locator = Member(loc.member, _narrow_inner_locator(loc.locator, best_no))
    else:
        narrowed = _narrow_inner_locator(loc, best_no)
    if not can_format(narrowed):  # pragma: no cover
        narrowed = loc
    return narrowed, best_line


def _clean_doc_claim(text: str) -> str:
    return " ".join(text.replace("|", "/").split()).strip()


def verify_document_answer(
    answer_text: str,
    citations: Sequence[DocumentCitation],
    passages: Sequence[DocumentPassage],
    *,
    sql_allowed_numbers: Sequence[tuple[float, int, bool]] = (),
    question_allowed_numbers: Sequence[tuple[float, int, bool]] = (),
) -> DocumentVerificationResult:
    """Deterministically checks that all numbers in `answer_text` stand in cited passages (or SQL results / question)
    and produces narrowed exact-line `ProvenanceItem` citations."""
    by_label = {p.label.upper(): p for p in passages}
    cited_passages: list[tuple[DocumentPassage, str]] = []
    unknown: list[str] = []
    seen_labels: set[str] = set()
    for cite in citations:
        key = cite.label.strip().strip("[]").upper()
        if not key or key in seen_labels:
            continue
        seen_labels.add(key)
        p = by_label.get(key)
        if p is None:
            unknown.append(key)
        else:
            cited_passages.append((p, cite.claim.strip()))

    if not cited_passages:
        return DocumentVerificationResult(False, (), (), tuple(unknown))

    cited_pool: list[tuple[float, int, bool]] = []
    any_neg_dir = False
    for p, _ in cited_passages:
        cited_pool.extend((v, d, pct) for _, v, d, pct in extract_numbers_from_text(p.text))
        if _NEG_DIR_RE.search(p.text):
            any_neg_dir = True

    ans_nums = extract_numbers_from_text(answer_text, strip_part_labels=True)
    unverified: list[str] = []
    verified_targets: list[tuple[float, int, bool]] = []
    for raw, val, dec, is_pct in ans_nums:
        if sql_allowed_numbers and _num_in_pool(val, dec, is_pct, sql_allowed_numbers):
            continue
        if _num_in_pool(val, dec, is_pct, cited_pool, allow_neg_mag=any_neg_dir):
            verified_targets.append((val, dec, is_pct))
        elif question_allowed_numbers and _num_in_pool(val, dec, is_pct, question_allowed_numbers):
            continue
        else:
            unverified.append(raw)

    if unverified:
        return DocumentVerificationResult(False, (), tuple(dict.fromkeys(unverified)), tuple(unknown))

    provenance: list[ProvenanceItem] = []
    for p, claim in cited_passages:
        loc, exact_line = narrow_passage_locator(
            p, target_numbers=verified_targets, claim=claim or answer_text,
        )
        safe_claim = _clean_doc_claim(exact_line or claim or p.excerpt)
        provenance.append(ProvenanceItem(p.source_id, loc, safe_claim))
    return DocumentVerificationResult(True, tuple(provenance), (), tuple(unknown))


def _extract_exclusions_from_text(text: str) -> tuple[str, ...]:
    rules: list[str] = []
    for clause_m in _EXCL_CLAUSE_RE.finditer(text):
        clause = clause_m.group(0)
        matched_col_vals: set[str] = set()
        for cv in _EXCL_COL_VAL_RE.finditer(clause):
            col_raw = cv.group("col").strip().lower()
            col = _MK_COL_MAP.get(col_raw, col_raw)
            for v in (x.strip() for x in _QUOTED_VAL_RE.findall(cv.group("vals")) if x.strip()):
                rules.append(f"{col}={v}")
                rules.append(v)
                matched_col_vals.add(v.lower())
        for qv in _QUOTED_VAL_RE.findall(clause):
            v = qv.strip()
            if v and v.lower() not in matched_col_vals:
                rules.append(v)
        rules.extend(_BRACKET_FLAG_RE.findall(clause))
        for bm in _BARE_EXCL_WORD_RE.finditer(clause):
            w = bm.group("w").strip()
            if w and w.lower() in _SAFE_BARE_EXCL_WORDS:
                rules.append(w)
    return tuple(dict.fromkeys(rules))


def extract_document_conventions(
    passages: Sequence[DocumentPassage],
) -> tuple[ContextConventions, tuple[str, ...]]:
    """Extracts general edition/sheet, unit, rounding, and excluded-record conventions from document passages."""
    merged = ContextConventions()
    used_labels: list[str] = []

    for p in passages:
        txt = p.text
        edition = ""
        m_ed = _DOC_EDITION_RE.search(txt)
        if m_ed is not None:
            edition = (m_ed.group("e1") or m_ed.group("e2") or m_ed.group("e3") or m_ed.group("s1") or "").strip()

        src_unit = ""
        m_su = _DOC_SOURCE_UNIT_RE.search(txt)
        if m_su is not None:
            src_unit = normalize_unit(m_su.group("u") or m_su.group("u2") or "")

        rep_unit = ""
        m_ru = _DOC_REPORT_UNIT_RE.search(txt)
        if m_ru is not None:
            rep_unit = normalize_unit(m_ru.group("u") or m_ru.group("u2") or "")

        decimals: int | None = None
        rounding_mode = "half_up"
        if _DOC_ROUNDING_DIRECTIVE_RE.search(txt):
            ctx_r = extract_context_conventions(txt)
            decimals = ctx_r.decimals
            rounding_mode = ctx_r.rounding_mode

        exclusions = _extract_exclusions_from_text(txt)
        p_conv = ContextConventions(
            decimals=decimals,
            rounding_mode=rounding_mode,
            unit=rep_unit,
            source_unit=src_unit,
            edition_or_sheet=edition,
            excluded_values=exclusions,
        )
        if p_conv.has_any():
            merged = merge_conventions(merged, p_conv)
            used_labels.append(p.label)

    return merged, tuple(used_labels)
