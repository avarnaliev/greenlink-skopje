"""Deterministic pre-SQL question -> source -> table -> column linking (Round 008).

Uses Python stdlib only (zero extra dependencies, zero extra LLM calls):
1. Multilingual tokenization (`tokenize_linking`): Cyrillic <-> Latin transliteration (keeping Macedonian Ѓ/Ќ distinct
   from Г/К), Latin accent folding, CamelCase and letter/digit splitting, light stemming, preserved years/numbers/codes,
   and short bracketed flag codes (e.g. `[z]`).
2. Fielded Okapi BM25 (`rank_and_link_tables`) over filename, table/sheet/member name, title/unit, columns, sampled
   distinct values, companion-document cross-references, and optional retrieval-hit signals.
3. Twin-source disambiguation: detects near-identical-schema tables, boosts the twin whose edition/year/unit/area
   matches the question and Context, and when tied keeps the tied twins together with explicit distinguishing notes.
4. Per-table column ranking (`rank_table_columns`): selects top relevant + structural columns for full schema detail
   while preserving every remaining column by name so nothing is hidden.
5. Companion non-guide document excerpt extraction (`extract_companion_excerpts`): extracts short BM25-ranked snippets
   (edition, period, units, code meanings, exclusions) from non-tabular documents within a strict token budget.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from genai_skopje.dataset import Source
from genai_skopje.locators import Cell, Member, SheetRow, TableHeader, TableRow
from genai_skopje.packing import PackingSettings, SourceAlias, estimate_tokens
from genai_skopje.retrieval.rank import Hit
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.sql.engine import SessionTable, SqlSession, fold_latin_accents
from genai_skopje.sql.store import ColumnMeta, SourceSql

_NOTE_TAG_RE = re.compile(r"\[note[^\]]*\]", re.IGNORECASE)
_BRACKET_CODE_RE = re.compile(r"\[([a-z0-9]{1,4})\]", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\W_]+")
_SUBPART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+|[^\W_\x00-\x7f]+")
_PREFIX_CODE_RE = re.compile(r"^([a-z]{2,}\d{1,4})[a-z]*$")
_STRUCTURAL_COLS = frozenset({"_row", "_block", "geom_area_m2", "geom_length_m", "geom_type"})
_AUX_TABLE_NAMES = frozenset({"notes", "markers"})
_ARTICLE_PLURAL_SFX = ("ovite", "evite", "ovi", "evi", "ite", "ot", "ta", "to", "te")

# ISO-9 / ASCII-folded Cyrillic -> Latin mapping:
# Maps Cyrillic to canonical ASCII Latin matching fold_latin_accents() (ш->s, ч->c, ж->z) while keeping
# Macedonian ѓ->gj distinct from г->g and ќ->kj distinct from к->k.
_CYR_TO_LAT: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ѓ": "gj", "ђ": "dj", "е": "e", "ё": "e", "є": "ye",
    "ж": "z", "з": "z", "ѕ": "dz", "и": "i", "і": "i", "ї": "yi", "ј": "j", "й": "j", "к": "k", "ќ": "kj",
    "л": "l", "љ": "lj", "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "ћ": "cj", "у": "u", "ў": "u", "ф": "f", "х": "h", "ц": "c", "ч": "c", "џ": "dz", "ш": "s", "щ": "st",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "ju", "я": "ja",
}


@dataclass(frozen=True)
class LinkingConfig:
    bm25_k1: float = 0.6
    bm25_b: float = 0.85
    head_weight: float = 3.0
    col_weight: float = 0.5
    val_weight: float = 0.5
    companion_weight: float = 0.5
    hit_weight: float = 1.0
    twin_diff_weight: float = 1.5
    twin_col_jaccard: float = 0.8
    twin_tie_margin: float = 0.05
    twin_max_tied: int = 3
    meta_penalty: float = 0.5
    distinct_max_rows: int = 500
    distinct_sample_rows: int = 5000
    distinct_max_values: int = 16
    distinct_max_val_chars: int = 36
    distinct_max_cols: int = 4
    companion_max_tokens: int = 600
    companion_max_excerpts: int = 4
    companion_excerpt_chars: int = 350
    value_match_scan_max_cols: int = 40
    value_match_max_values: int = 64
    value_match_max_val_chars: int = 80
    value_match_max_cols: int = 6
    value_match_max_samples: int = 6


@dataclass(frozen=True)
class TableLinkPlan:
    ranked: tuple[SessionTable, ...]
    scores: Mapping[str, float]
    tied_twins: frozenset[str]
    twin_notes: Mapping[str, str]
    tied_twin_groups: tuple[frozenset[str], ...] = ()
    value_matched_cols: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=dict)


def _stem_ascii(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxzh":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _has_cyrillic(text: str) -> bool:
    return any("\u0400" <= ch <= "\u052f" for ch in text)


def transliterate_and_fold(raw: str) -> str:
    folded = fold_latin_accents(raw)
    if not _has_cyrillic(folded):
        return folded
    return "".join(_CYR_TO_LAT.get(ch, ch) for ch in folded)


def _norm_token(raw: str) -> list[str]:
    base = transliterate_and_fold(raw)
    if len(base) < 2:
        return []
    if base.isdigit():
        return [base]
    if base.isascii():
        stemmed = _stem_ascii(base)
        out = [stemmed]
        for sfx in _ARTICLE_PLURAL_SFX:
            if len(base) - len(sfx) >= 4 and base.endswith(sfx):
                root = base[:-len(sfx)]
                if root not in out:
                    out.append(root)
                break
        if len(stemmed) >= 6:
            p5 = stemmed[:5]
            if p5 not in out:
                out.append(p5)
        return out
    return [base[:5] if len(base) >= 6 else base]


def _fold_latin_keep_case(word: str) -> str:
    """Folds Latin diacritics while preserving ASCII upper/lower case so CamelCase splitting stays intact."""
    if word.isascii() or _has_cyrillic(word):
        return word
    out: list[str] = []
    for ch in word:
        if ord(ch) < 128:
            out.append(ch)
        elif "LATIN" in unicodedata.name(ch, ""):
            base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
            out.append(base or ch)
        else:
            out.append(ch)
    return "".join(out)


def tokenize_linking(text: str) -> list[str]:
    """Tokenizes text into normalized terms for BM25 linking (Cyrillic/Latin, accents, CamelCase, years, codes)."""
    clean = _NOTE_TAG_RE.sub(" ", text)
    out: list[str] = []
    for m_code in _BRACKET_CODE_RE.finditer(clean):
        out.append(f"[{m_code.group(1).lower()}]")
    for raw_word in _WORD_RE.findall(clean):
        if len(raw_word) < 2:
            continue
        folded_case = _fold_latin_keep_case(raw_word)
        subparts = _SUBPART_RE.findall(folded_case) if folded_case.isascii() else [folded_case]
        if len(subparts) > 1:
            # Keep the combined alphanumeric code token (e.g. "bus04aii", "no2") when digits are involved.
            if any(ch.isdigit() for ch in folded_case):
                out.extend(_norm_token(folded_case))
            for part in subparts:
                if len(part) >= 2:
                    out.extend(_norm_token(part))
        else:
            out.extend(_norm_token(raw_word))
    return out


def bm25_field_scores(
    query_terms: Sequence[str],
    docs: Sequence[Sequence[str]],
    *,
    k1: float = 1.2,
    b: float = 0.75,
    term_weights: Mapping[str, float] | None = None,
) -> list[float]:
    """Computes Okapi BM25 scores (non-negative Lucene/BM25+ IDF) for each document in `docs`."""
    n = len(docs)
    if n == 0 or not query_terms:
        return [0.0] * n
    q_unique = list(dict.fromkeys(query_terms))
    q_set = set(q_unique)
    tfs = [Counter(d) for d in docs]
    lens = [len(d) for d in docs]
    non_empty = [ln for ln in lens if ln > 0]
    avgdl = (sum(non_empty) / len(non_empty)) if non_empty else 1.0
    df: Counter[str] = Counter()
    for tf in tfs:
        for t in q_set:
            if tf.get(t, 0) > 0:
                df[t] += 1
    idfs = {
        t: (
            math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            * (1.0 - df[t] / (n + 1.0))
            * (term_weights.get(t, 1.0) if term_weights else 1.0)
        )
        for t in q_unique if df[t] > 0
    }
    if not idfs:
        return [0.0] * n
    scores: list[float] = []
    for tf, dl in zip(tfs, lens):
        if dl == 0:
            scores.append(0.0)
            continue
        denom_base = k1 * (1.0 - b + b * (dl / avgdl))
        sc = 0.0
        for t, idf in idfs.items():
            f = tf.get(t, 0)
            if f > 0:
                sc += idf * (f * (k1 + 1.0)) / (f + denom_base)
        scores.append(sc)
    return scores


def _value_match_score(
    val: str,
    q_folded: str,
    q_folded_sp: str,
    q_tok_set: set[str],
    *,
    is_low_card: bool,
) -> tuple[int, int]:
    """Returns `(exact_phrase_hit, matched_word_count)` for one cell value against the question."""
    v_clean = val.strip()
    if not v_clean:
        return 0, 0
    v_fold = transliterate_and_fold(v_clean)
    if len(v_fold) < 3:
        return 0, 0
    v_fold_sp = v_fold.replace("_", " ")
    exact = 0
    allow_phrase = (not v_fold.isdigit()) or (len(v_fold) == 4 and is_low_card)
    if allow_phrase and (
        re.search(rf"(?<!\w){re.escape(v_fold)}(?!\w)", q_folded) is not None
        or (v_fold_sp != v_fold and re.search(rf"(?<!\w){re.escape(v_fold_sp)}(?!\w)", q_folded_sp) is not None)
    ):
        exact = 1
    words = [w for w in _WORD_RE.findall(v_clean) if len(w) >= 2 and not (w.isdigit() and len(w) < 4)]
    matched_words = 0
    for w in words:
        w_toks = set(tokenize_linking(w))
        if w_toks and (w_toks & q_tok_set):
            matched_words += 1
    if exact:
        return 1, max(matched_words, 1)
    if matched_words >= 2:
        return 0, matched_words
    if len(words) == 1 and matched_words == 1 and len(v_fold) >= 4 and not v_fold.isdigit():
        return 0, 1
    return 0, 0


def match_table_column_values(
    st: SessionTable,
    question: str,
    session: SqlSession | None,
    cfg: LinkingConfig = LinkingConfig(),
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Scans TEXT columns of `st` once, returning `(low_card_distinct_map, matched_col_to_samples)`."""
    low_card: dict[str, tuple[str, ...]] = {}
    matched_out: dict[str, tuple[str, ...]] = {}
    if session is None or st.meta.row_count <= 0:
        return low_card, matched_out
    if cfg.distinct_sample_rows <= 0 and st.meta.row_count > cfg.distinct_max_rows:
        return low_card, matched_out
    s_rows = cfg.distinct_sample_rows if (cfg.distinct_sample_rows > 0 and st.meta.row_count > cfg.distinct_max_rows) else None

    q_folded = transliterate_and_fold(question)
    q_folded_sp = q_folded.replace("_", " ")
    q_tok_set = set(tokenize_linking(question))
    want_match = bool(q_tok_set) and cfg.value_match_scan_max_cols > 0 and cfg.value_match_max_cols > 0
    max_scan = max(cfg.value_match_scan_max_cols if want_match else 0, cfg.distinct_max_cols)
    if max_scan <= 0:
        return low_card, matched_out
    fetch_vals = max(cfg.value_match_max_values if want_match else 0, cfg.distinct_max_values)
    fetch_chars = max(cfg.value_match_max_val_chars if want_match else 0, cfg.distinct_max_val_chars)

    col_hits: list[tuple[tuple[int, int, int, int], str, tuple[str, ...]]] = []
    scanned = 0
    for c in st.meta.columns:
        if c.sql_type != "TEXT" or c.name == "_row":
            continue
        if scanned >= max_scan:
            break
        scanned += 1
        vals, complete = session.sample_column_values(
            st.sql_name, c.name, max_values=fetch_vals, max_val_chars=fetch_chars, sample_rows=s_rows,
        )
        if not vals:
            continue
        is_low = (
            complete
            and len(vals) <= cfg.distinct_max_values
            and all(len(v) <= cfg.distinct_max_val_chars for v in vals)
        )
        if is_low and len(low_card) < cfg.distinct_max_cols:
            low_card[c.name] = vals
        if not want_match or scanned > cfg.value_match_scan_max_cols:
            continue
        hit_vals: list[tuple[tuple[int, int], str]] = []
        for v in vals:
            ex, mw = _value_match_score(v, q_folded, q_folded_sp, q_tok_set, is_low_card=is_low)
            if ex > 0 or mw > 0:
                hit_vals.append(((ex, mw), v))
        if hit_vals:
            hit_vals.sort(key=lambda item: item[0], reverse=True)
            best_ex = sum(1 for (ex, _), _ in hit_vals if ex > 0)
            best_mw = max(mw for (_, mw), _ in hit_vals)
            ordered_vals = [v for _, v in hit_vals[:cfg.value_match_max_samples]]
            seen_v = set(ordered_vals)
            # Include up to 2 sibling sample values so the model sees context alongside the exact match.
            added_sib = 0
            for v in vals:
                if len(ordered_vals) >= cfg.value_match_max_samples or added_sib >= 2:
                    break
                if v not in seen_v:
                    ordered_vals.append(v)
                    seen_v.add(v)
                    added_sib += 1
            col_hits.append(((1 if best_ex > 0 else 0, best_mw, best_ex, -len(vals)), c.name, tuple(ordered_vals)))

    col_hits.sort(key=lambda item: item[0], reverse=True)
    for _, cname, sample_tup in col_hits[:cfg.value_match_max_cols]:
        matched_out[cname] = sample_tup
    return low_card, matched_out


def _table_ref_aliases(st: SessionTable) -> set[str]:
    """Returns compact case-folded filename/sheet/table identifiers used to match companion-doc mentions."""
    cands: set[str] = set()
    file_low = st.original_file.lower()
    stem = file_low.rsplit(".", 1)[0] if "." in file_low else file_low
    for raw in (file_low, stem, st.sql_name.lower(), st.meta.sheet_name.lower(), st.meta.original_name.lower()):
        cleaned = raw.strip()
        if len(cleaned) >= 3 and cleaned not in _AUX_TABLE_NAMES:
            cands.add(cleaned)
            compact = re.sub(r"[\W_]+", "", cleaned)
            if len(compact) >= 3:
                cands.add(compact)
            m_pfx = _PREFIX_CODE_RE.match(compact)
            if m_pfx is not None:
                cands.add(m_pfx.group(1))
    return cands


def _companion_field_docs(
    tables: Sequence[SessionTable],
    companion_texts: Mapping[str, tuple[str, Sequence[str]]] | None,
) -> list[list[str]]:
    if not companion_texts:
        return [[] for _ in tables]
    lines: list[tuple[set[str], list[str]]] = []
    for _, (_, pieces) in companion_texts.items():
        for piece in pieces:
            for ln in piece.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                low = ln_s.lower()
                raw_words = {w for w in re.findall(r"[a-z0-9][a-z0-9._-]{1,}", low)}
                raw_words.update(re.sub(r"[\W_]+", "", w) for w in list(raw_words))
                raw_words.update(w for w in _WORD_RE.findall(low) if len(w) >= 3)
                lines.append((raw_words, tokenize_linking(ln_s)))
    if not lines:
        return [[] for _ in tables]
    alias_sets = [_table_ref_aliases(st) for st in tables]
    alias_df: Counter[str] = Counter()
    for aset in alias_sets:
        alias_df.update(aset)
    max_alias_df = max(2, len(tables) // 5)
    out: list[list[str]] = []
    for aliases in alias_sets:
        distinctive = {a for a in aliases if len(a) >= 4 and alias_df[a] <= max_alias_df}
        toks: list[str] = []
        if distinctive:
            for raw_words, line_toks in lines:
                if distinctive & raw_words:
                    toks.extend(line_toks)
                    if len(toks) >= 250:
                        toks = toks[:250]
                        break
        out.append(toks)
    return out


def _hit_subtarget(hit: Hit) -> tuple[str, str]:
    loc = hit.locator
    member_sub = ""
    if isinstance(loc, Member):
        member_sub = loc.member.casefold()
        loc = loc.locator
    if isinstance(loc, (SheetRow, Cell)):
        return member_sub, loc.sheet.casefold()
    if isinstance(loc, (TableRow, TableHeader)):
        return member_sub, loc.table.casefold()
    return member_sub, ""


def _retrieval_hit_scores(
    tables: Sequence[SessionTable],
    retrieval_hits: Sequence[Hit] | None,
) -> list[float]:
    if not retrieval_hits:
        return [0.0] * len(tables)
    source_best: dict[str, float] = {}
    sub_best: dict[tuple[str, str], float] = {}
    for hit in retrieval_hits:
        sid = hit.source_id
        sc = float(hit.score)
        if sc <= 0.0:
            continue
        source_best[sid] = max(source_best.get(sid, 0.0), sc)
        member_sub, sub = _hit_subtarget(hit)
        if sub:
            sub_best[(sid, sub)] = max(sub_best.get((sid, sub), 0.0), sc)
        if member_sub:
            sub_best[(sid, member_sub)] = max(sub_best.get((sid, member_sub), 0.0), sc)
    if not source_best:
        return [0.0] * len(tables)
    max_sc = max(source_best.values())
    out: list[float] = []
    for st in tables:
        sid = st.source_id
        exact_sub = 0.0
        for key in (
            st.meta.sheet_name.casefold(),
            st.meta.original_name.casefold(),
            st.sql_name.casefold(),
            st.meta.member_path.casefold(),
        ):
            if key and (sid, key) in sub_best:
                exact_sub = max(exact_sub, sub_best[(sid, key)])
        if exact_sub > 0.0:
            out.append(exact_sub / max_sc)
        elif sid in source_best:
            out.append(0.5 * (source_best[sid] / max_sc))
        else:
            out.append(0.0)
    return out


def _detect_twin_groups(tables: Sequence[SessionTable], jaccard_min: float) -> list[list[int]]:
    n = len(tables)
    col_sets = [
        {c.name.lower() for c in st.meta.columns if c.name not in ("_row", "_block")}
        for st in tables
    ]
    is_aux = [st.meta.original_name.lower() in _AUX_TABLE_NAMES for st in tables]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        if is_aux[i] or len(col_sets[i]) < 2:
            continue
        for j in range(i + 1, n):
            if is_aux[j] or len(col_sets[j]) < 2 or tables[i].source_id == tables[j].source_id:
                continue
            union = len(col_sets[i] | col_sets[j])
            if union > 0 and (len(col_sets[i] & col_sets[j]) / union) >= jaccard_min:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [idxs for idxs in groups.values() if len(idxs) >= 2]


def _twin_distinguish(
    tables: Sequence[SessionTable],
    distinct_maps: Sequence[dict[str, tuple[str, ...]]],
    q_tok_set: set[str],
    base_scores: Sequence[float],
    cfg: LinkingConfig,
) -> tuple[list[float], set[str], dict[str, str], list[frozenset[str]]]:
    """Scores distinguishing twin attributes (edition/year/unit/area) and annotates competing tied twins."""
    n = len(tables)
    diff_boosts = [0.0] * n
    tied_twins: set[str] = set()
    twin_notes: dict[str, str] = {}
    tied_groups: list[frozenset[str]] = []
    any_pos = any(s > 0.0 for s in base_scores)
    groups = _detect_twin_groups(tables, cfg.twin_col_jaccard)
    for grp in groups:
        member_toks: list[set[str]] = []
        profiles: list[dict[str, str]] = []
        for idx in grp:
            st = tables[idx]
            title_main = st.meta.title.split("·")[0].strip()
            prof: dict[str, str] = {
                "file": st.original_file,
                "sheet": st.meta.sheet_name or st.meta.original_name,
                "unit": st.meta.unit,
                "title": title_main,
            }
            val_parts: list[str] = []
            for cname, dvals in distinct_maps[idx].items():
                if len(dvals) <= 6:
                    prof[f"col:{cname}"] = ", ".join(dvals[:4])
                    val_parts.extend(dvals)
            profiles.append(prof)
            toks = set(tokenize_linking(" ".join([
                st.original_file, st.sql_name, st.meta.sheet_name, st.meta.member_path,
                title_main, st.meta.unit, *val_parts,
            ])))
            member_toks.append(toks)

        common = set.intersection(*member_toks) if member_toks else set()
        diff_docs = [sorted(member_toks[pos] - common) for pos in range(len(grp))]
        # Use BM25 over distinguishing tokens within the twin group (bounded, IDF-weighted, never swamping non-twins).
        diff_scores = bm25_field_scores(sorted(q_tok_set), diff_docs, k1=cfg.bm25_k1, b=cfg.bm25_b)
        max_d = max(diff_scores) if diff_scores else 0.0
        for pos, idx in enumerate(grp):
            if max_d > 0.0:
                diff_boosts[idx] = (diff_scores[pos] / max_d) * cfg.twin_diff_weight

        if any_pos and not any(base_scores[idx] > 0.0 or diff_boosts[idx] > 0.0 for idx in grp):
            continue
        top_pos = [p for p, h in enumerate(diff_scores) if max_d - h <= cfg.twin_tie_margin]
        if len(top_pos) >= 2:
            keep_pos = top_pos[:cfg.twin_max_tied]
            grp_names = frozenset(tables[grp[p]].sql_name for p in keep_pos)
            tied_groups.append(grp_names)
            for p in keep_pos:
                tied_twins.add(tables[grp[p]].sql_name)
        all_pos = list(range(len(grp)))
        for p in all_pos:
            others_all = [q for q in all_pos if q != p]
            others_show = [tables[grp[q]].sql_name for q in others_all[:2]]
            more_s = f" (+{len(others_all) - 2})" if len(others_all) > 2 else ""
            prof = profiles[p]
            diff_fields: list[str] = []
            for key in ("file", "unit"):
                val = prof.get(key, "")
                if val and any(profiles[q].get(key, "") != val for q in others_all):
                    diff_fields.append(f"{key}={val}")
            for key, val in prof.items():
                if key.startswith("col:") and val and any(profiles[q].get(key, "") != val for q in others_all):
                    diff_fields.append(f"{key[4:]}={val}")
            for key in ("title", "sheet"):
                if diff_fields:
                    break
                val = prof.get(key, "")
                if val and any(profiles[q].get(key, "") != val for q in others_all):
                    diff_fields.append(f"{key}={val}")
            if diff_fields:
                twin_notes[tables[grp[p]].sql_name] = (
                    f"Differs from twin {', '.join(others_show)}{more_s}: {'; '.join(diff_fields[:2])}"
                )
    return diff_boosts, tied_twins, twin_notes, tied_groups


def rank_and_link_tables(
    tables: Sequence[SessionTable],
    question: str,
    session: SqlSession | None = None,
    *,
    companion_texts: Mapping[str, tuple[str, Sequence[str]]] | None = None,
    retrieval_hits: Sequence[Hit] | None = None,
    cfg: LinkingConfig = LinkingConfig(),
    source_boost: Mapping[str, float] | None = None,
) -> TableLinkPlan:
    """Ranks tables via fielded Okapi BM25 + companion cross-refs + retrieval hits + twin disambiguation. A table of a
    source in `source_boost` has its score raised by that share (package A, 25.11.2026); a zero score stays zero."""
    if not tables:
        return TableLinkPlan((), {}, frozenset(), {})
    parts = [p.strip() for p in question.split("\n", 1)]
    q_main_toks = tokenize_linking(parts[0])
    ctx_toks = tokenize_linking(parts[1]) if len(parts) > 1 and parts[1] else []
    q_toks = [*q_main_toks, *ctx_toks]
    q_tok_set = set(q_toks)
    main_set = set(q_main_toks)
    term_weights = {t: (1.0 if t in main_set else 0.35) for t in q_tok_set}

    head_docs: list[list[str]] = []
    col_docs: list[list[str]] = []
    val_docs: list[list[str]] = []
    distinct_maps: list[dict[str, tuple[str, ...]]] = []
    value_matched_by_tbl: dict[str, dict[str, tuple[str, ...]]] = {}
    for st in tables:
        title_main = st.meta.title.split("·")[0]
        # Always include original_file alongside table/sheet/title/unit (deduplicating repeated file/sheet stems).
        id_toks = list(dict.fromkeys(tokenize_linking(
            f"{st.original_file} {st.sql_name} {st.meta.sheet_name} {st.meta.member_path} {st.meta.unit}"
        )))
        title_toks = tokenize_linking(title_main)
        head_docs.append([*id_toks, *title_toks])
        col_str = " ".join(
            f"{c.name} {c.original if len(c.original) <= 80 else ''} {c.unit}"
            for c in st.meta.columns if c.name != "_row"
        )
        col_docs.append(tokenize_linking(col_str))
        dmap, vmatch = match_table_column_values(st, question, session, cfg)
        distinct_maps.append(dmap)
        if vmatch:
            value_matched_by_tbl[st.sql_name] = vmatch
        val_parts = [v for dv in dmap.values() for v in dv]
        for cname, mvals in vmatch.items():
            if cname not in dmap:
                val_parts.extend(mvals)
        val_docs.append(tokenize_linking(" ".join(val_parts)))

    comp_docs = _companion_field_docs(tables, companion_texts)

    h_sc = bm25_field_scores(q_toks, head_docs, k1=cfg.bm25_k1, b=cfg.bm25_b, term_weights=term_weights)
    c_sc = bm25_field_scores(q_toks, col_docs, k1=cfg.bm25_k1, b=cfg.bm25_b, term_weights=term_weights)
    v_sc = bm25_field_scores(q_toks, val_docs, k1=cfg.bm25_k1, b=cfg.bm25_b, term_weights=term_weights)
    m_sc = bm25_field_scores(q_toks, comp_docs, k1=cfg.bm25_k1, b=cfg.bm25_b, term_weights=term_weights)
    hit_sc = _retrieval_hit_scores(tables, retrieval_hits)
    base_scores = [
        h_sc[i] * cfg.head_weight
        + c_sc[i] * cfg.col_weight
        + v_sc[i] * cfg.val_weight
        + m_sc[i] * cfg.companion_weight
        + hit_sc[i] * cfg.hit_weight
        for i in range(len(tables))
    ]
    twin_boosts, tied_twins, twin_notes, tied_groups = _twin_distinguish(tables, distinct_maps, q_tok_set, base_scores, cfg)

    any_num_table = any(
        any(c.sql_type in ("INTEGER", "REAL") and c.name != "_row" for c in st.meta.columns)
        for st in tables
    )

    scored: list[tuple[tuple[float, int, int, int], SessionTable, float]] = []
    for idx, st in enumerate(tables):
        raw_sc = base_scores[idx] + twin_boosts[idx]
        has_num = any(c.sql_type in ("INTEGER", "REAL") and c.name != "_row" for c in st.meta.columns)
        is_aux = st.meta.original_name.lower() in _AUX_TABLE_NAMES
        data_rank = 1 if (not is_aux and (has_num or not any_num_table)) else 0
        meta_mult = 1.0 if data_rank == 1 else cfg.meta_penalty
        boost = 1.0 + (source_boost or {}).get(st.source_id, 0.0)
        final_sc = round(raw_sc * meta_mult * boost, 6)
        sort_key = (final_sc, data_rank, (-len(head_docs[idx]) if final_sc > 0.0 else 0), st.meta.row_count)
        scored.append((sort_key, st, final_sc))

    scored.sort(key=lambda item: item[0], reverse=True)
    ranked = tuple(st for _, st, _ in scored)
    score_map = {st.sql_name: sc for _, st, sc in scored}
    return TableLinkPlan(
        ranked, score_map, frozenset(tied_twins), twin_notes, tuple(tied_groups), value_matched_by_tbl,
    )


def rank_table_columns(
    columns: Sequence[ColumnMeta],
    question: str,
    *,
    max_full_cols: int = 12,
    must_keep_names: set[str] | None = None,
    bm25_k1: float = 1.2,
    bm25_b: float = 0.75,
) -> tuple[list[ColumnMeta], list[str]]:
    """Splits a table's columns into top relevant+structural full columns and remaining name-only columns."""
    if max_full_cols <= 0 or len(columns) <= max_full_cols:
        return list(columns), []
    must_low = {m.lower() for m in (must_keep_names or set())}
    keep_idx: set[int] = set()
    for idx, col in enumerate(columns):
        cn = col.name.lower()
        if cn in _STRUCTURAL_COLS or cn in must_low:
            keep_idx.add(idx)

    q_toks = tokenize_linking(question)
    col_docs = [tokenize_linking(f"{c.name} {c.original} {c.unit}") for c in columns]
    scores = bm25_field_scores(q_toks, col_docs, k1=bm25_k1, b=bm25_b)

    candidates = [idx for idx in range(len(columns)) if idx not in keep_idx]
    # Rank remaining columns by BM25 relevance; tie-break by TEXT/key readability then leading position.
    candidates.sort(
        key=lambda i: (
            round(scores[i], 6),
            1 if columns[i].sql_type == "TEXT" else 0,
            -i,
        ),
        reverse=True,
    )
    slots = max(0, max_full_cols - len(keep_idx))
    for idx in candidates[:slots]:
        keep_idx.add(idx)

    full_cols = [columns[i] for i in range(len(columns)) if i in keep_idx]
    other_names = [columns[i].name for i in range(len(columns)) if i not in keep_idx]
    return full_cols, other_names


def _split_doc_segments(text: str, max_chars: int) -> list[str]:
    clean = text.strip()
    if len(clean) <= max_chars * 2:
        return [clean]
    paras = [p.strip() for p in re.split(r"\n\s*\n+", clean) if p.strip()]
    if len(paras) == 1:
        paras = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    return paras


def _trim_excerpt(text: str, limit: int) -> str:
    one = " ".join(text.split())
    if len(one) <= limit:
        return one
    cut = one[:limit + 1].rfind(" ")
    return (one[:cut] if cut > limit // 2 else one[:limit - 1]).rstrip() + "…"


def extract_companion_excerpts(
    question: str,
    aliases: Sequence[SourceAlias],
    materialized: Mapping[str, SourceSql],
    sources: Mapping[str, Source],
    index_store: IndexStore,
    packing: PackingSettings,
    *,
    guide_ids: set[str],
    cfg: LinkingConfig = LinkingConfig(),
) -> tuple[str, dict[str, tuple[str, tuple[str, ...]]]]:
    """Extracts relevant excerpts from non-guide companion docs AND collects all guide/doc texts for cross-ref linking."""
    comp_texts: dict[str, tuple[str, tuple[str, ...]]] = {}
    candidate_chunks: list[tuple[str, str, str, int]] = []  # (alias, file, segment_text, seg_order)

    for alias in aliases:
        if alias.problem is not None:
            continue
        source = sources.get(alias.source_id)
        if source is None:
            continue
        is_g = alias.source_id in guide_ids
        mat = materialized.get(alias.source_id)
        is_pure_tabular = mat is not None and bool(mat.tables) and not mat.has_documents
        if not is_g and is_pure_tabular:
            continue
        idx = index_store.get(source)
        if isinstance(idx, SourceProblem):
            continue
        raw_texts = tuple(txt for _, txt in idx.texts() if txt and txt.strip())
        if not raw_texts:
            continue
        comp_texts[alias.source_id] = (alias.file, raw_texts)
        if is_g:
            continue
        seg_order = 0
        for raw_txt in raw_texts:
            for seg in _split_doc_segments(raw_txt, cfg.companion_excerpt_chars):
                candidate_chunks.append((alias.alias, alias.file, seg, seg_order))
                seg_order += 1

    if not candidate_chunks or cfg.companion_max_tokens <= 0 or cfg.companion_max_excerpts <= 0:
        return "", comp_texts

    q_toks = tokenize_linking(question)
    docs = [tokenize_linking(f"{fn} {seg}") for _, fn, seg, _ in candidate_chunks]
    scores = bm25_field_scores(q_toks, docs, k1=cfg.bm25_k1, b=cfg.bm25_b)

    ranked_idx = sorted(
        range(len(candidate_chunks)),
        key=lambda i: (round(scores[i], 6), -candidate_chunks[i][3]),
        reverse=True,
    )
    selected: list[str] = []
    used_tok = 0
    seen_snip: set[str] = set()
    for i in ranked_idx:
        if scores[i] <= 0.0 and selected:
            break
        if scores[i] <= 0.0 and candidate_chunks[i][3] > 0:
            continue
        al, fn, seg, _ = candidate_chunks[i]
        snip = _trim_excerpt(seg, cfg.companion_excerpt_chars)
        if snip in seen_snip:
            continue
        line = f"- [{al}: {fn}] {snip}"
        ltok = estimate_tokens(line, packing) + 2
        if used_tok + ltok > cfg.companion_max_tokens:
            if not selected:
                continue
            break
        seen_snip.add(snip)
        selected.append(line)
        used_tok += ltok
        if len(selected) >= cfg.companion_max_excerpts:
            break

    return "\n".join(selected), comp_texts
