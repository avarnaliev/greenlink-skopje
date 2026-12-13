"""The menu of the period-series family (line K12, 1.12.2026): the kinds of facts the model may choose for a part of the
question, the kinds the program is sure of from the entities of the part, and the facts of each kind.

The kind is decided by entities (periods, columns found by their headers, numbers with comparison words, file roles)
and by general quantity words (change, per, difference, combined, highest, how many, ...); a yes/no question is found
by grammar (an auxiliary or modal verb that opens a sentence or follows a comma), and "why" or "explain". A part that
names nothing takes the entities of the whole question. The calculations are those of compute.py and the sentences of
the documents are those of docs.py; this module chooses, orders and places them.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.retrieval.guides import Guide
from genai_skopje.series import compute, docs
from genai_skopje.series.entities import (COMPARE, ColRef, Mentions, extract, inherit, row_key, row_of, stem, tokens)
from genai_skopje.series.load import Loaded
from genai_skopje.series.table import Column, Table

KINDS = (
    Kind("values", "The values of columns for periods or for the first or last record, which values are missing, how many "
                   "rows are populated, the period labels, the declared size of the sheet."),
    Kind("changes", "How columns changed between two periods: the difference, the percentage change against the "
                    "earlier period, the change in percentage points for share columns, and the direction."),
    Kind("ratios", "One column divided by another, a product of two columns, the gap between two columns of the same "
                   "unit, and the pooled share over several periods compared with the mean of the yearly shares."),
    Kind("select", "The period with the highest or lowest value of a column, and the periods that meet thresholds "
                   "above or below a number, with the boundary value counted or not."),
    Kind("catalogue", "Which resources the catalogue record lists, what each is described as, and whether a matching "
                      "file was supplied."),
    Kind("doc", "What the data dictionary, the catalogue notes and the reading guide say about the columns, units and "
                "limits of the data, and a quoted threshold rule applied to the numbers of the question."),
)

MAX_LABELS = 6
MAX_KINDS = 5
_SIGN_REACH = 24
_RANKED_FIRST = 2
_COMPUTED = frozenset({"changes", "ratios", "select"})
# When a part also has computed or named-column facts, the documents leave room in the sheet budget so interleaving
# does not drop the data facts.
_SHEET_BUDGET = 5
_DOC_SHARE = {"doc": 3, "catalogue": 1}
# A part that asks about files or inputs needs at least this many catalogue facts even then.
_FILE_CATALOGUE = 2
# The sentences of the documents that mention the label asked for, given beside its row summary.
_ABOUT_LABEL = 2

_RATIO = re.compile(r"\bper\b|divided\s+by|as\s+a\s+(?:percentage|share|fraction|proportion)\s+of|relative\s+to"
                    r"|share\s+of|ratio\s+of|\bover\b", re.IGNORECASE)
_RATIO_PLAIN = re.compile(r"\bper\b|divided\s+by|relative\s+to|share\s+of|ratio\s+of", re.IGNORECASE)
_PRODUCT = re.compile(r"×|\*|\btimes\b|\bmultipl\w*|\bproduct\b", re.IGNORECASE)
_GAP = re.compile(r"\b(?:difference|minus|gap|less|lost|remaining|between|subtract\w*|shortfall)\b|−",
                  re.IGNORECASE)
_POOLED = re.compile(r"\b(?:combined|total|pooled|overall|aggregate|average|mean)\b", re.IGNORECASE)
_AVERAGE = re.compile(r"\b(?:average|mean)\b", re.IGNORECASE)
_PERCENT = re.compile(r"%|\bpercent\w*|\bshare\b|\bper\s*cent\b", re.IGNORECASE)
_CHANGE = re.compile(r"\b(?:chang\w*|increas\w*|decreas\w*|grow\w*|growth|rise|rose|risen|fall|fell|drop\w*|declin\w*"
                     r"|move[sd]?)\b", re.IGNORECASE)
_COMPARE_WORD = re.compile(r"\bcompar\w*|\bversus\b|\bagainst\b", re.IGNORECASE)
_GROWTH = re.compile(r"\b(?:growth|grow\w*)\b", re.IGNORECASE)
_COVERAGE = re.compile(r"how\s+many\s+(?:\w+\s+){0,3}(?:record|period|row|entr|observation|label|year)\w*"
                       r"|\bpopulated\b|\blabels\b|\b(?:period|year)\s+label\b|\bdimension\b",
                       re.IGNORECASE)
_BLANK = re.compile(r"\b(?:blank|empty|missing|unreported|null)\b|\bno\s+value\b", re.IGNORECASE)
_CATALOGUE = frozenset(stem(word) for word in
                       "catalogue catalog resource supplied supply provided input inputs listed attached".split())
# Facts that state the values of the named columns in the periods they compare, so a list of values adds nothing.
_COVERING = frozenset({"change", "changes", "ratio", "product", "gap"})
_DOC = frozenset(stem(word) for word in
                 "dictionary describe described description define defined definition mean meaning explain "
                 "represent quantity document documented guide limitation limit".split())
_YES_NO = re.compile(r"(?:^|[,;.?!]\s*(?:and\s+|but\s+|or\s+)?)(?:can|could|may|might|should|would|will|do|does|did|is|"
                     r"are|was|were|has|have|had)\s+(?:we|i|you|they|it|he|she|the|this|that|these|those|a|an|[a-z]+)\b",
                     re.IGNORECASE)
_WHY = re.compile(r"\b(?:why|explain|explanation)\b", re.IGNORECASE)

@dataclass(frozen=True)
class Scene:
    """The mentions of a part (with what the whole question adds), and the whole question's own."""
    mentions: Mentions
    whole: Mentions
    text: str
    # The text the anchors of the columns index: the part, or the whole question when the part named no column.
    cue: str = ""
    # True when a follow-up part has no own entities or calculation words and asks an interpretive question.
    followup_interpretive: bool = False


def _has_calc_cue(text: str) -> bool:
    plain = _without_comparisons(text)
    return any(pat.search(plain) is not None for pat in (_RATIO, _PRODUCT, _GAP, _CHANGE, _COMPARE_WORD))


def scene_of(loaded: Loaded, question: str, part: str) -> Scene:
    whole = extract(question, loaded)
    own = extract(part, loaded)
    followup = (part.strip() != question.strip() and own.empty() and not own.extremes
                and interpretive(part) and not _has_calc_cue(part))
    cue = part if (own.columns or followup) else question
    return Scene(inherit(own, whole), whole, part, cue, followup)


def _without_comparisons(text: str) -> str:
    return COMPARE.sub(" ", text)


def interpretive(part: str) -> bool:
    return _YES_NO.search(part) is not None or _WHY.search(part) is not None


# ---------------------------------------------------------------- tables and columns

def _table(loaded: Loaded, key: str) -> Table | None:
    return next((table for table in loaded.tables if table.key == key), None)


def _column(table: Table, ref: ColRef) -> Column | None:
    return next((col for col in table.columns if col.index == ref.index), None)


def _resolved(loaded: Loaded, refs: Sequence[ColRef]) -> list[tuple[Table, Column]]:
    found = []
    for ref in refs:
        table = _table(loaded, ref.table)
        col = _column(table, ref) if table else None
        if table is not None and col is not None:
            found.append((table, col))
    return found


def _by_table(items: Sequence[tuple[Table, Column]]) -> list[tuple[Table, list[Column]]]:
    grouped: list[tuple[Table, list[Column]]] = []
    for table, col in items:
        for known, columns in grouped:
            if known.key == table.key:
                columns.append(col)
                break
        else:
            grouped.append((table, [col]))
    return grouped


def _ordered(tables: Sequence[Table], roles: Sequence[str] = ()) -> list[Table]:
    """The tables the file words name first, then the others with the most filled cells first."""
    def cells(table: Table) -> int:
        return sum(value is not None for row in table.rows for value in row.values)
    rank = {key: place for place, key in enumerate(roles)}
    return sorted(tables, key=lambda table: (rank.get(table.key, len(rank)), -cells(table)))


def _numeric_columns(table: Table) -> list[Column]:
    return [col for col in table.columns if any(row.values[col.index] is not None for row in table.rows)]


def _label(table: Table, key: tuple[int, int]) -> str | None:
    row = row_of(table, key)
    return row.label if row else None


def _labels(table: Table, mentions: Mentions, ends_only: bool = False) -> list[str]:
    """The labels of the table the part asks about: its periods, the rows of its ranges (only the two ends of a range
    when `ends_only`), its first or last record."""
    found: list[str] = []
    for first, second in mentions.ranges:
        a, b = _label(table, first), _label(table, second)
        if a and b:
            found.extend([a, b] if ends_only else compute.label_range(table, a, b)[:MAX_LABELS])
    for key in mentions.periods:
        label = _label(table, key)
        if label:
            found.append(label)
    for place in mentions.positions:
        if table.rows:
            found.append(table.rows[0].label if place == "first" else table.rows[-1].label)
    return list(dict.fromkeys(found))[:MAX_LABELS]


def _single_label(table: Table, mentions: Mentions) -> str | None:
    labels = _labels(table, replace(mentions, ranges=()))
    return labels[0] if labels else None


def _period_text(key: tuple[int, int]) -> str:
    return str(key[0]) if key[0] == key[1] else f"{key[0]}/{key[1]}"


def _unit(col: Column) -> str | None:
    return None if col.percent else col.unit


# ---------------------------------------------------------------- the kinds a part needs

def _product_cue(scene: Scene, resolved: Sequence[tuple[Table, Column]]) -> bool:
    """A product of two columns: a multiplication sign with a named column right before and right after it, or a
    word for it ("times", "multiply", "product") with two columns named."""
    if len(resolved) < 2:
        return False
    text = _without_comparisons(scene.cue)
    anchors = scene.mentions.anchors
    for found in _PRODUCT.finditer(text):
        if found.group(0) not in ("\u00d7", "*"):
            return True
        spans = [span for group in anchors for span in group]
        near_before = any(0 <= found.start() - end <= _SIGN_REACH and not re.search(r"\d", text[end:found.start()])
                          for _, end in spans)
        near_after = any(0 <= start - found.end() <= _SIGN_REACH and not re.search(r"\d", text[found.end():start])
                         for start, _ in spans)
        if near_before and near_after:
            return True
    return False


def _without_anchors(text: str, anchors: Sequence[Sequence[tuple[int, int]]]) -> str:
    """`text` with the character spans already matched to column names removed."""
    spans = sorted((start, end) for group in anchors for start, end in group)
    parts: list[str] = []
    pos = 0
    for start, end in spans:
        if start > pos:
            parts.append(text[pos:start])
        pos = max(pos, end)
    parts.append(text[pos:])
    return " ".join(parts)


def _modes(scene: Scene, loaded: Loaded) -> dict[str, bool]:
    """Which calculation of the kind `ratios` the entities and the general words of the part ask for."""
    text = _without_comparisons(scene.cue)
    mentions = scene.mentions
    pairs = _resolved(loaded, mentions.columns)
    every = _resolved(loaded, tuple(dict.fromkeys(mentions.columns + scene.whole.columns)))
    plain = [(t, c) for t, c in every if not c.percent]
    shares = [c for _, c in every if c.percent]
    has_period = bool(mentions.periods or mentions.positions)
    pooled = bool(mentions.ranges and _POOLED.search(text) and len(plain) >= 2 and shares)
    outside = _without_comparisons(_without_anchors(scene.cue, mentions.anchors))
    mean = bool(mentions.ranges and _AVERAGE.search(outside) and not pooled and not _CHANGE.search(text) and pairs)
    two = _ratio_pair(scene, loaded) is not None
    product = _product_cue(scene, pairs) and not pooled
    gap_word = _GAP.search(text) is not None
    ratio_word = (_RATIO_PLAIN if gap_word else _RATIO).search(text) is not None
    mine = [(t, c) for t, c in pairs if not c.percent]
    same_unit = (len(mine) >= 2 and mine[0][1].unit is not None and mine[0][0].key == mine[1][0].key
                 and mine[0][1].unit == mine[1][1].unit)
    one_period = len(mentions.periods) == 1 and not mentions.ranges
    bare = two and same_unit and one_period and not (gap_word or ratio_word or product or _CHANGE.search(text))
    return {
        "pooled": pooled, "mean": mean, "product": product and has_period,
        "gap": not pooled and has_period and same_unit and (gap_word or bare),
        "ratio": not pooled and not mean and not product and has_period and two and (ratio_word or bare),
    }


def sure_kinds_of(loaded: Loaded, question: str, part: str) -> list[str]:
    """Kinds the program is sure a part needs, best first: the calculations its entities allow, then values, then the
    documents for an interpretation or a question about the files."""
    scene = scene_of(loaded, question, part)
    mentions = scene.mentions
    cue = _without_comparisons(scene.cue)
    text = _without_comparisons(part)
    words = {item.stem for item in tokens(part)}
    columns = _resolved(loaded, mentions.columns)
    modes = _modes(scene, loaded)
    kinds: list[str] = []
    selects = (not scene.followup_interpretive and bool(columns)
               and bool(mentions.extremes or any(c.column is not None for c in mentions.conditions)))
    if selects:
        kinds.append("select")
    if not scene.followup_interpretive and any(modes.values()):
        kinds.append("ratios")
    anchored = len(mentions.periods) >= 1 or bool(mentions.ranges)
    said_change = _CHANGE.search(cue) is not None
    said_compare = _COMPARE_WORD.search(cue) is not None
    if not scene.followup_interpretive and columns and not modes["pooled"] and not modes["mean"] and (
            (len(mentions.periods) >= 2 and (said_change or said_compare or not mentions.ranges))
            or (len(mentions.positions) == 2 and (said_change or said_compare))
            or (said_change and anchored)
            or (said_compare and bool(mentions.ranges))):
        kinds.append("changes")
    asks_files = not selects and (_COVERAGE.search(text) is not None
                                  or (bool(mentions.roles) and not columns and not anchored))
    catalogue_first = bool(loaded.catalogue is not None and not columns and not asks_files
                           and not mentions.positions and (words & _CATALOGUE or docs.asks_about_files(part)))
    if catalogue_first:
        kinds.insert(0, "catalogue")
    elif asks_files:
        kinds.insert(0, "values")
    elif (not scene.followup_interpretive
          and (anchored or mentions.positions or (columns and _BLANK.search(text)))
          and _values_needed(loaded, scene, set(kinds))):
        kinds.append("values")
    rule_like = not selects and bool(docs.rule_facts(part, question, loaded.catalogue, loaded.entries, (), 1))
    if interpretive(part) or words & _DOC or rule_like:
        kinds.append("doc")
    if words & _CATALOGUE or (interpretive(part) and loaded.catalogue is not None):
        kinds.append("catalogue")
    return list(dict.fromkeys(kinds))[:MAX_KINDS]


# ---------------------------------------------------------------- the facts of each kind

def _interleave(groups: Sequence[Sequence[Fact]]) -> list[Fact]:
    found: list[Fact] = []
    for turn in range(max(map(len, groups), default=0)):
        found.extend(group[turn] for group in groups if turn < len(group))
    return found


def _companions(table: Table, named: Sequence[Column], loaded: Loaded) -> list[Column]:
    """A percent column of the table that the dictionary ties to one named column alone: its header or entry shares a
    content word with that column's header more than with any other column's."""
    by_title = {entry.title: entry.text for entry in loaded.entries}

    def words(text: str) -> set[str]:
        return {stem(w) for w in re.findall(r"[A-Za-z]{4,}", text)}

    found: list[Column] = []
    for col in table.columns:
        if not col.percent or col in named:
            continue
        mine = words(col.title + " " + by_title.get(col.title, ""))
        scores = [(len(mine & words(other.title)), other) for other in named if not other.percent]
        best = max((score for score, _ in scores), default=0)
        if best and sum(1 for score, _ in scores if score == best) == 1:
            others = [c for c in table.columns if not c.percent and c not in named
                      and len(mine & words(c.title)) >= best]
            if not others:
                found.append(col)
    return found


def _values_plan(loaded: Loaded, scene: Scene, ends_only: bool = False) -> list[tuple[Table, list[Column], list[str]]]:
    """The cells a list of values would give for the named columns: per table the columns (a growth column the
    dictionary ties to a named one first) and the labels asked for. A change between the ends of a range asks for
    those two periods only (`ends_only`)."""
    mentions = scene.mentions
    text = _without_comparisons(scene.text)
    plan = []
    if mentions.periods or mentions.positions or mentions.ranges:
        for table, columns in _by_table(_resolved(loaded, mentions.columns)):
            labels = _labels(table, mentions, ends_only)
            if not labels:
                continue
            if _GROWTH.search(text):
                columns = _companions(table, columns, loaded) + columns
            plan.append((table, columns, labels))
    return plan


def _covered_cells(loaded: Loaded, scene: Scene, core: set[str]) -> set[tuple[str, int | None, str]]:
    """The cells (file, sheet row, column letter) that the computed facts of `core` kinds already state."""
    facts = []
    if "changes" in core:
        facts += _changes_facts(loaded, scene)
    if "ratios" in core:
        facts += _ratios_facts(loaded, scene)
    return {(ref.file, ref.row, ref.field) for fact in facts if fact.topic in _COVERING for ref in fact.refs}


def _uncovered(plan: Sequence[tuple[Table, list[Column], list[str]]],
               covered: set) -> list[tuple[Table, list[Column], list[str]]]:
    """The part of the plan the covered cells leave out: the columns with a cell not covered and the labels of them."""
    left = []
    for table, columns, labels in plan:
        rows = {row.label: row.sheet_row for row in table.rows}
        pairs = [(col, label) for col in columns for label in labels
                 if (table.key, rows.get(label), col.letter) not in covered]
        if pairs:
            left.append((table, list(dict.fromkeys(c for c, _ in pairs)), list(dict.fromkeys(l for _, l in pairs))))
    return left


def _values_needed(loaded: Loaded, scene: Scene, kinds: set[str]) -> bool:
    """A list of values is a sure kind unless the changes or ratios of the part already state every named column in
    every period asked for."""
    core = kinds & {"changes", "ratios"}
    plan = _values_plan(loaded, scene, "changes" in core)
    if not core or not plan:
        return True
    return bool(_uncovered(plan, _covered_cells(loaded, scene, core)))


def _values_facts(loaded: Loaded, guides: Sequence[Guide], texts: Sequence[str], question: str, scene: Scene,
                  core: set[str] = frozenset()) -> list[Fact]:
    mentions = scene.mentions
    text = _without_comparisons(scene.text)
    asks_files = _COVERAGE.search(text) is not None
    named = _by_table(_resolved(loaded, mentions.columns))
    tables = _ordered([t for t in loaded.tables if t.key in mentions.roles] or loaded.tables, mentions.roles)
    value_facts: list[list[Fact]] = []
    if mentions.periods or mentions.positions or mentions.ranges:
        if named:
            plan = _values_plan(loaded, scene, "changes" in core)
            if core and (left := _uncovered(plan, _covered_cells(loaded, scene, core))):
                plan = left
            value_facts = [compute.values_at(table, columns, labels) for table, columns, labels in plan]
        else:
            asked: list[str] = []
            for table in tables:
                labels = _labels(table, mentions)
                if labels:
                    value_facts.append(_interleave([compute.row_summary(table, label) for label in labels]))
                    asked.extend(labels)
            if asked:  # what the documents say about the label or the period: the model judges what it means
                heading = " ".join(dict.fromkeys(t.label_title or " ".join(t.role_words) for t in tables if t.rows))
                said = docs.doc_facts(f"{scene.text} {heading}", question, loaded.entries, loaded.catalogue, texts,
                                      _ABOUT_LABEL, list(dict.fromkeys(asked)))
                value_facts.append([_place(fact, loaded, guides) for fact in said])
    file_facts: list[list[Fact]] = []
    if asks_files or not value_facts:
        for table in tables:
            mine = compute.coverage(table)
            file_facts.append([*mine[:1], *_label_facts(table), *_column_facts(table), *mine[1:]])
    values = _interleave(value_facts)
    files = _interleave(file_facts)
    return files + values if asks_files else values + files


def _keys(sentence: str, *items: str) -> tuple[str, ...]:
    """Up to 4 distinct non-empty key values that occur literally in `sentence`."""
    return tuple(dict.fromkeys(item for item in items if item and item in sentence))[:4]


def _label_facts(table: Table) -> list[Fact]:
    labels = ", ".join(row.label for row in table.rows)
    role = " ".join(table.role_words) or "data"
    sentence = f"In the {role} file the {len(table.rows)} rows carry the labels {labels}."
    key_items = (str(len(table.rows)), table.rows[0].label, table.rows[-1].label) if table.rows else ()
    return [Fact("values", f"labels of the {role} file", len(table.rows), "count",
                 (RowRef(file=table.key, row=table.rows[0].sheet_row, field=""),) if table.rows else (),
                 sentence=sentence, keys=_keys(sentence, *key_items))]


def _column_facts(table: Table) -> list[Fact]:
    role = " ".join(table.role_words) or "data"
    titles = "; ".join(f"{col.title} (column {col.letter})" for col in table.columns)
    sentence = f"In the {role} file the value columns are titled: {titles}."
    return [Fact("values", f"columns of the {role} file", len(table.columns), "count",
                 (RowRef(file=table.key, row=1, field=""),),
                 sentence=sentence, keys=_keys(sentence, *(col.title for col in table.columns[:4])))]


def _changes_facts(loaded: Loaded, scene: Scene) -> list[Fact]:
    mentions = scene.mentions
    groups: list[list[Fact]] = []
    for table, columns in _by_table(_resolved(loaded, mentions.columns)):
        pairs: list[tuple[str, str]] = []
        keys = [row_key(table, row.label) for row in table.rows]
        if mentions.ranges:
            first, second = mentions.ranges[0]
            pairs.append((_label(table, first), _label(table, second)))
        elif len(mentions.periods) >= 2:
            ordered = sorted(mentions.periods)
            pairs.append((_label(table, ordered[0]), _label(table, ordered[-1])))
        elif len(mentions.positions) == 2 and table.rows:
            pairs.append((table.rows[0].label, table.rows[-1].label))
        elif mentions.periods:
            key = mentions.periods[0]
            before = (key[0] - 1, key[1] - 1)
            if before in keys:
                pairs.append((_label(table, before), _label(table, key)))
            elif key in keys:
                label = _label(table, key)
                row = row_of(table, key)
                role = " ".join(table.role_words) or "data"
                shown = columns
                if _GROWTH.search(_without_comparisons(scene.text)):
                    shown = _companions(table, columns, loaded) + columns
                stored = [replace(fact, topic="changes") for fact in compute.values_at(table, shown, [label])]
                missing_sentence = (f"In the {role} file the sheet has no record of "
                                    f"{_period_text(before)}, the period before {label} (the first "
                                    f"record is {table.rows[0].label}), so {label} has nothing before it to "
                                    f"compare with.")
                groups.append([*stored, Fact("changes", f"no record before {label}", None,
                                             refs=(RowRef(file=table.key, row=row.sheet_row, field=""),),
                                             sentence=missing_sentence,
                                             keys=_keys(missing_sentence, "no record", table.rows[0].label))])
        for first, second in pairs:
            if first and second:
                per_col = compute.changes(table, columns, first, second)
                summary = compute.changes_summary(table, columns, first, second) if len(columns) >= 2 else None
                groups.append([summary, *per_col] if summary is not None else per_col)
    return _interleave(groups) if len(groups) > 1 else (groups[0] if groups else [])


def _ratio_pair(scene: Scene, loaded: Loaded) -> tuple[tuple[Table, Column], tuple[Table, Column]] | None:
    """Numerator and denominator of matching kind (both absolute or both percent; never a percent column against an
    absolute one): the columns before and after the joining word when compatible, else the first two compatible ones."""
    resolved = _resolved(loaded, scene.mentions.columns)
    if len(resolved) < 2:
        return None
    join = _RATIO_PLAIN.search(scene.cue) or _RATIO.search(scene.cue)
    anchors = scene.mentions.anchors
    if join is not None and len(anchors) == len(scene.mentions.columns):
        before = sorted(((spans[-1][1], pair) for spans, pair in zip(anchors, resolved) if spans[-1][1] <= join.start()),
                        key=lambda item: -item[0])
        after = sorted(((spans[0][0], pair) for spans, pair in zip(anchors, resolved) if spans[0][0] >= join.end()),
                       key=lambda item: item[0])
        for _, left in before:
            for _, right in after:
                if left[1].percent == right[1].percent:
                    return left, right
    plain = [pair for pair in resolved if not pair[1].percent]
    if len(plain) >= 2:
        return plain[0], plain[1]
    pct = [pair for pair in resolved if pair[1].percent]
    if len(pct) >= 2:
        return pct[0], pct[1]
    return None


def _ratios_facts(loaded: Loaded, scene: Scene) -> list[Fact]:
    modes = _modes(scene, loaded)
    mentions = scene.mentions
    text = _without_comparisons(scene.cue)
    resolved = _resolved(loaded, mentions.columns)
    groups: list[list[Fact]] = []
    if modes["pooled"]:
        every = _resolved(loaded, tuple(dict.fromkeys(mentions.columns + scene.whole.columns)))
        share = next((c for _, c in every if c.percent), None)
        plain = [(t, c) for t, c in every if not c.percent]
        table = plain[0][0]
        same = [c for t, c in plain if t.key == table.key and c.unit == plain[0][1].unit][:2]
        first, second = mentions.ranges[0]
        a, b = _label(table, first), _label(table, second)
        if share is not None and len(same) == 2 and a and b:
            total = [sum(v for row in table.rows if (v := row.values[c.index]) is not None) for c in same]
            big, small = (same[0], same[1]) if total[0] >= total[1] else (same[1], same[0])
            groups.append(compute.pooled_share(table, big, small, share, compute.label_range(table, a, b)))
    if modes["mean"]:
        first, second = mentions.ranges[0]
        for table, columns in _by_table(resolved):
            a, b = _label(table, first), _label(table, second)
            if a and b:
                labels = compute.label_range(table, a, b)
                for col in columns:
                    groups.append(compute.mean(table, col, labels, mentions.unit_out))
    if modes["product"]:
        for table, columns in _by_table(resolved):
            label = _single_label(table, mentions)
            if len(columns) >= 2 and label:
                groups.append(compute.product(table, columns[0], columns[1], label, mentions.unit_out))
                break
    if modes["gap"]:
        plain = [(t, c) for t, c in resolved if not c.percent]
        for table, columns in _by_table(plain):
            label = _single_label(table, mentions)
            same = [c for c in columns if c.unit == columns[0].unit and c.unit is not None]
            if len(same) >= 2 and label:
                sums = [row.values[c.index] if (row := row_of(table, mentions.periods[0]) if mentions.periods else None)
                        else None for c in same[:2]]
                big, small = (same[0], same[1])
                if sums[0] is not None and sums[1] is not None and sums[1] > sums[0]:
                    big, small = small, big
                groups.append(compute.gap(table, big, small, label, mentions.unit_out))
                break
    if modes["ratio"]:
        pair = _ratio_pair(scene, loaded)
        if pair is not None:
            (table_a, col_a), (table_b, col_b) = pair
            as_percent = _PERCENT.search(text) is not None
            keys = list(mentions.periods) or []
            if not keys and mentions.positions:
                keys = [row_key(table_a, (table_a.rows[0] if mentions.positions[0] == "first" else table_a.rows[-1]).label)]
            for key in keys[:2]:
                label_a, label_b = _label(table_a, key), _label(table_b, key)
                if label_a and label_b:
                    groups.append(compute.ratio(table_a, col_a, table_b, col_b, label_a, label_b, as_percent))
    return _interleave(groups) if len(groups) > 1 else (groups[0] if groups else [])


def _select_facts(loaded: Loaded, scene: Scene) -> list[Fact]:
    mentions = scene.mentions
    groups: list[list[Fact]] = []
    screens: dict[str, list[tuple[Column, str, float]]] = {}
    for cond in mentions.conditions:
        if cond.column is None:
            continue
        table = _table(loaded, cond.column.table)
        col = _column(table, cond.column) if table else None
        if table is None or col is None:
            continue
        value = cond.value / 100 if (col.percent and cond.percent) else cond.value
        screens.setdefault(table.key, []).append((col, cond.op, value))
    for key, conditions in screens.items():
        groups.append(compute.screen(_table(loaded, key), conditions))
    wanted = _resolved(loaded, mentions.columns)
    flagged = {c.column for c in mentions.conditions if c.column is not None}
    for table, col in wanted:
        if ColRef(table.key, col.index) in flagged and not mentions.extremes:
            continue
        for which in mentions.extremes:
            groups.append(compute.extremes(table, col, which, mentions.unit_out))
        if len(groups) >= 3:
            break
    return _interleave(groups) if len(groups) > 1 else (groups[0] if groups else [])


def _place(fact: Fact, loaded: Loaded, guides: Sequence[Guide]) -> Fact:
    """Give a document fact its precise place: the page of a dictionary entry, the field of a catalogue record, the
    line of the guide. A rule fact names its source in `note` and, for the guide, the sentence in the ref field."""
    rule = fact.topic == "rule"
    where = fact.note if rule else fact.name
    refs = []
    for ref in fact.refs:
        if ref.file == "guide":
            wanted = ref.field if rule and ref.field else str(fact.value)
            found = None
            for guide in guides:
                number = 0  # the line counts within one guide, as the locator of the provider does
                for chunk in guide.chunks:
                    if not chunk.piece.text.strip():
                        continue
                    number += 1
                    if found is None and wanted in " ".join(chunk.piece.text.split()):
                        found = RowRef(file=guide.source_id, row=number)
            refs.append(found or RowRef(file=ref.file))
        elif ref.file in loaded.dictionary_sources and ref.row is None:
            title = where.removeprefix("dictionary entry of ")
            entry = next((e for e in loaded.entries if e.title == title and e.source == ref.file), None)
            refs.append(RowRef(file=ref.file, row=entry.page if entry else 1))
        else:
            refs.append(ref)
    return replace(fact, refs=tuple(refs))


def _doc_facts(loaded: Loaded, guides: Sequence[Guide], texts: Sequence[str], question: str, scene: Scene,
               limit: int) -> list[Fact]:
    part = scene.text
    value_words = []
    for table, col in _resolved(loaded, scene.mentions.columns):
        value_words.append(col.title)
    titled = []
    for table, col in _resolved(loaded, scene.mentions.columns):
        if not any(entry.title == col.title for entry in loaded.entries):
            role = " ".join(table.role_words) or "data"
            sentence = (f"In the {role} file, column {col.letter} is titled {col.title}; the data "
                        f"dictionary has no entry for it.")
            titled.append(Fact("docs", f"column {col.title}", col.title,
                               refs=(RowRef(file=table.key, row=1, field=col.letter),),
                               sentence=sentence, keys=_keys(sentence, col.title, "no entry")))
    entries = []
    for table, col in _resolved(loaded, scene.mentions.columns):
        entry = next((e for e in loaded.entries if e.title == col.title), None)
        if entry is not None:
            sentence = f"From the dictionary entry of {entry.title}: {entry.text}"
            entries.append(Fact("docs", f"dictionary entry of {entry.title}", entry.text,
                                refs=(RowRef(file=entry.source, row=entry.page),),
                                sentence=sentence, keys=_keys(sentence, entry.title)))
    rules = docs.rule_facts(part, question, loaded.catalogue, loaded.entries, texts, limit)
    found = docs.doc_facts(part, question, loaded.entries, loaded.catalogue, texts, limit, value_words)
    seen = " ".join(str(fact.value) for fact in entries)
    rest = [fact for fact in found if str(fact.value) not in seen]
    placed_rules = [_place(fact, loaded, guides) for fact in rules]
    ranked = [_place(fact, loaded, guides) for fact in rest]
    return [*placed_rules, *titled[:1], *ranked[:_RANKED_FIRST], *entries[:2], *ranked[_RANKED_FIRST:]]


def facts_of_kind(loaded: Loaded, guides: Sequence[Guide], texts: Sequence[str], question: str, kind: str, part: str,
                  limit: int) -> list[Fact]:
    """At most `limit` facts of `kind` about the entities of `part`, the main fact first; [] for an unknown kind."""
    scene = scene_of(loaded, question, part)
    if kind == "values":
        found = _values_facts(loaded, guides, texts, question, scene,
                              set(sure_kinds_of(loaded, question, part)) & {"changes", "ratios"})
    elif kind == "changes":
        found = _changes_facts(loaded, scene)
    elif kind == "ratios":
        found = _ratios_facts(loaded, scene)
    elif kind == "select":
        found = _select_facts(loaded, scene)
    elif kind == "catalogue":
        found = ([] if loaded.catalogue is None else
                 [_place(f, loaded, guides) for f in docs.catalogue_facts(loaded.catalogue, loaded.supplied, part,
                                                                          limit)])
    elif kind == "doc":
        found = _doc_facts(loaded, guides, texts, question, scene, limit)
    else:
        found = []
    sure = sure_kinds_of(loaded, question, part)
    if kind in _DOC_SHARE and set(sure) & (_COMPUTED | {"values"}):
        data_count = 0
        for other in sure:
            if other == "changes":
                data_count += len(_changes_facts(loaded, scene))
            elif other == "ratios":
                data_count += len(_ratios_facts(loaded, scene))
            elif other == "select":
                data_count += len(_select_facts(loaded, scene))
            elif other == "values" and scene.mentions.columns:
                data_count += len(_values_facts(loaded, guides, texts, question, scene, set(sure) & {"changes", "ratios"}))
        if data_count:
            if kind == "catalogue":
                share = _FILE_CATALOGUE if docs.asks_about_files(part) else _DOC_SHARE["catalogue"]
            else:
                cat_slots = 1 if "catalogue" in sure else 0
                share = min(_DOC_SHARE["doc"], max(1, _SHEET_BUDGET - data_count - cat_slots))
            limit = min(limit, share)
    return found[:max(limit, 0)]
