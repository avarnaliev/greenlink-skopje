"""The type of a part of a question (family F02, typed-parts path, experiment): `classify(q, ctx)` gives the id of the
type function that answers it, or None.

There are nine types: `date_grid` (the rows of a named date in the fine table; with a measure, the recorded and the
padded means), `coverage` (range, records, absent pairs, blank cells, stated counts, the code-to-calendar mapping),
`record_lookup` (the row of a named date or index value, its flags and codes), `consistency` (column identities and
agreement of the tables), `totals` (totals per year, month or range, the change, the maximum month, weighted totals),
`group_stats` (counts and means by a condition, a flag or a label, both denominators), `extreme_date`,
`doc_conversion` and `docs_only`. Each is one or more members (`[merge]` in the toml): the classifier scores every member,
as below, and returns the id of the best member's type; `best_member` picks the member again for the function.

Rules (deterministic: the same part and tables always give the same scores; the numbers and the words are in
`type_words.toml`):
- Each type has a score: the sum of the weights of the entities the part names (`[types.<id>.entities]`: dates,
  date_ranges, years, two_years, numbers, columns, measures, flags, codes, labels, row_position, extreme, coefficients,
  flat_per_date, stated_counts, no_date (no date, range or year), equation (`c = a + b`), column_value (`column=value`
  of a named column, no equation), index_column (a running-number column is named), subkey_word (a word of the part
  names the sub-key of the fine table), fine_table (the tables have a fine one), none (the part names nothing); a weight
  may be negative) plus the keywords it has: a word of `words` counts `keyword_weight`, one of `strong` or a term of
  `strong_phrases` counts `strong_weight`, a two-word term of `phrases` counts `keyword_weight`.
  Words are compared after a light stemming; a word or a term counts once.
- Dates, date ranges and years count as entities only when they are in the part or in the question, never when they
  come only from the Context: a year or a date that the part does not hold and the Context does is not named.
- A type with no keyword at all scores 0, unless one of its entities is in `evidence_entities` (an equation, a code,
  a coefficient, a stated count, a running-number column, a row position, a column=value pair: they are proof alone);
  two years or a date are never proof alone.
- A type with `needs_with_codes` scores 0 when the part reads a code (that is not the measure's own column) and names
  none of those entities (a date, a range, a label): a code without them is a condition.
- The best type is returned when its score is at least `threshold` and is at least `margin` ahead of the second; in
  every other case the answer is None (the part is untyped and the question goes the SQL route).
- A part that has no type of its own and names nothing new (its dates, years, columns, measures, flags, codes and
  labels are all in the previous part's) takes the type of the previous part: `classify(q, ctx, previous=(query, type))`.
- Ties are broken by the order of the types in the file, so the result never varies.
"""

import re
from collections.abc import Sequence
from functools import cache

from genai_skopje.tables.query import _scan, running_columns, stem, subkey_words, type_words
from genai_skopje.tables.typedbase import PartQuery, TypedContext

__all__ = ["MERGED", "best_member", "classify", "classify_member", "scores"]

_EQUATION = re.compile(r"\b\w+\s*=\s*\w+\s*\+\s*\w+\b")
_TOKEN = re.compile(r"[^\W\d_]+")
_NAMED = ("dates", "date_ranges", "years", "columns", "measures", "flags", "codes", "labels", "coefficients",
          "stated_counts")


MERGED: dict[str, str] = type_words()["merge"]

_INHERITED = ("dates", "date_ranges", "years", "columns", "measures", "flags", "codes", "labels")


@cache
def _compiled() -> dict[str, dict]:
    cfg = type_words()
    out = {}
    for type_id, spec in cfg["types"].items():
        strong = {stem(w) for w in spec.get("strong", ())}
        out[type_id] = {
            "words": {stem(w) for w in spec.get("words", ())} - strong, "strong": strong,
            "phrases": {tuple(stem(w) for w in p.split()) for p in spec.get("phrases", ())},
            "strong_phrases": {tuple(stem(w) for w in p.split()) for p in spec.get("strong_phrases", ())},
            "entities": spec.get("entities", {}), "needs_with_codes": set(spec.get("needs_with_codes", ()))}
    return out


def _has_year(text: str, year: int) -> bool:
    return re.search(rf"(?<!\d){year}(?!\d)", text) is not None


def _context_only(q: PartQuery) -> tuple[set[int], set]:
    """The years and the dates that are in the Context and not in the part: they do not count as named."""
    if not q.context:
        return set(), set()
    ranges, singles, _ = _scan(q.context)
    own_ranges, own_singles, _ = _scan(q.text)
    years = {y for y in q.years if _has_year(q.context, y) and not _has_year(q.text, y)}
    return years, ({*ranges, *singles} - {*own_ranges, *own_singles})


def _entities(q: PartQuery, ctx: TypedContext, tokens: list[str]) -> set[str]:
    years, hidden = _context_only(q)
    named = {"dates": [d for d in q.dates if d not in hidden],
             "date_ranges": [r for r in q.date_ranges if r not in hidden],
             "years": [y for y in q.years if y not in years]}
    found = {name for name in _NAMED if (named[name] if name in named else getattr(q, name))}
    found |= {"row_position"} if q.row_position and q.row_table else set()
    found |= {"extreme"} if q.extreme else set()
    found |= {"flat_per_date"} if q.flat_per_date is not None else set()
    found |= {"numbers"} if q.numbers else set()
    found |= {"two_years"} if len(named["years"]) >= 2 else set()
    found |= {"equation"} if _EQUATION.search(q.text) else set()
    found |= {"column_value"} if not _EQUATION.search(q.text) and any(
        re.search(rf"\b{re.escape(c)}\s*=\s*\w", q.text, re.IGNORECASE) for c in q.columns) else set()
    found |= {"index_column"} if running_columns(ctx) & set(q.columns) else set()
    found |= {"subkey_word"} if subkey_words(ctx) & set(tokens) else set()
    flags, codes = bool(q.flags), bool(q.codes)
    found |= {"date_flag"} if named["dates"] and flags else set()
    found |= {"no_extreme"} if not q.extreme else set()
    found |= {"flag_extreme"} if flags and q.extreme else set()
    if codes and len({c for c, _ in q.codes}) == 1 and {c for c, _ in q.codes} == set(q.measures):
        found = (found - {"codes"}) | {"self_code"}
    found |= {"named_code"} if codes and q.words & set(type_words()["classify"]["naming_words"]) else set()
    found |= {"fine_table"} if ctx.fine() is not None else set()
    if not found & {"dates", "date_ranges", "years"}:
        found.add("no_date")
    if not any(name in found for name in (*_NAMED, "row_position", "flat_per_date")):
        found.add("none")
    return found


def scores(q: PartQuery, ctx: TypedContext) -> dict[str, float]:
    """The score of every type, in the order of the file."""
    cfg = type_words()["classify"]
    tokens = [stem(w) for w in _TOKEN.findall(q.text.lower())]
    present = set(tokens)
    pairs = set(zip(tokens, tokens[1:]))
    entities = _entities(q, ctx, tokens)
    out = {}
    for type_id, spec in _compiled().items():
        plain = len(spec["words"] & present) + len(spec["phrases"] & pairs)
        strong = len(spec["strong"] & present) + len(spec["strong_phrases"] & pairs)
        # Entities alone never make a type: what a part names may come from the other parts of the question.
        score = cfg["keyword_weight"] * plain + cfg["strong_weight"] * strong
        named = [weight for name, weight in spec["entities"].items() if name in entities]
        proof = entities & set(spec["entities"]) & set(cfg["evidence_entities"])
        out[type_id] = score + sum(named) if plain + strong or proof else 0.0
        if "codes" in entities and spec["needs_with_codes"] and not entities & spec["needs_with_codes"]:
            out[type_id] = 0.0
    return out


def _adds_nothing(q: PartQuery, previous: PartQuery) -> bool:
    """True when every entity the part names is already in the previous part (or it names none)."""
    return all(set(getattr(q, name)) <= set(getattr(previous, name)) for name in _INHERITED)


def classify(q: PartQuery, ctx: TypedContext, previous: tuple[PartQuery, str | None] | None = None) -> str | None:
    """The type of the part; `previous` is the query and the type of the part before it, in the same question."""
    own = _merged(classify_member(q, ctx))
    if own is not None or previous is None:
        return own
    previous_query, previous_type = previous
    return previous_type if previous_type is not None and _adds_nothing(q, previous_query) else None


def _merged(member: str | None) -> str | None:
    return None if member is None else MERGED[member]


def best_member(q: PartQuery, ctx: TypedContext, members: Sequence[str]) -> str:
    """The member with the best score; on a tie, or with no score at all, the first in the file's order."""
    found = scores(q, ctx)
    return max((m for m in found if m in members), key=lambda m: found[m], default=members[0])


def classify_member(q: PartQuery, ctx: TypedContext) -> str | None:
    """The scored type (the member) that wins for the part, or None; `classify` gives the id of its merged type."""
    cfg = type_words()["classify"]
    ranked = sorted(scores(q, ctx).items(), key=lambda item: -item[1])
    best, second = ranked[0], ranked[1]
    if best[1] < cfg["threshold"] or best[1] - second[1] < cfg["margin"]:
        return None
    return best[0]
