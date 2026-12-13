"""The facts of an inventory export, one function per kind (family K19, 1.12.2026, experiment).

Every function takes the Inventory and the Entities of a part and returns Facts with a plain sentence: the program
computes every count, mean, share and difference, the model only writes the answer. Counts are whole numbers without
separators; means and percentages have two decimals, calculated from the exact decimal values before rounding.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.inventory.entities import Comparison, Entities, Value, has_word, long_coordinate_words
from genai_skopje.inventory.schema import name_tokens
from genai_skopje.inventory.schema import CODE, NUMERIC, TEXT, Inventory, is_blank, is_number

DATA = "data"
_CENT = Decimal("0.01")
MAX_KEYS = 4
_WORD = re.compile(r"[^\W_]+")
_NONBLANK_SHARE_WORDS = ("nonblank", "non-blank", "share", "percent", "percentage", "fraction", "proportion")
_RANGE_WORDS = ("range",)
_SPATIAL_ASK_WORDS = ("map", "spatial")
_COMPOUND_COORD_NAME = re.compile(
    r"^(?:[xy]|gps|geo|pt|point|site|map|wgs|utm)?(?:lat|lon|lng|coord|coords|geom|wkt|latitude|longitude|easting|northing)$"
    r"|^(?:lat|lon|lng)(?:lon|lng|lat)$",
    re.IGNORECASE,
)
_AMBIGUOUS_SPATIAL_TOKENS = frozenset({
    "x", "y", "geo", "gps", "utm", "crs", "epsg", "srid", "long",
    "breite", "laenge", "länge", "koord", "koordinate", "koordinaten",
    "latitud", "longitud", "coordonnee", "coordonnees", "coordenada", "coordenadas",
    "shirina", "dolzina", "szerokosc", "dlugosc", "latitudine", "longitudine",
    "nord", "ost", "sud", "süd", "west", "east", "north", "south",
})
_WKT_PREFIX = re.compile(
    r"^\s*(?:SRID=\d+\s*;\s*)?(?:MULTI)?(?:POINT|LINESTRING|POLYGON|GEOMETRYCOLLECTION)\s*(?:Z|M|ZM)?\s*\(",
    re.IGNORECASE,
)
_GEOJSON_TYPES = frozenset({
    "Point", "MultiPoint", "LineString", "MultiLineString",
    "Polygon", "MultiPolygon", "GeometryCollection", "Feature", "FeatureCollection",
})
_COORD_PAIR_TEXT = re.compile(
    r"^\s*\(?\s*(-?\d+(?:\.\d+)?)\s*[,;]\s*(-?\d+(?:\.\d+)?)\s*\)?\s*$"
)


def stored(value: object) -> str:
    """A value as the file holds it (a whole number, a decimal as written shortest, null)."""
    return "null" if value is None else str(value)


def two_places(value: Decimal) -> str:
    rounded = value.quantize(_CENT, rounding=ROUND_HALF_UP)
    return str(abs(rounded) if rounded == 0 else rounded)


def mean_of(values: Sequence[object]) -> Decimal:
    return sum((Decimal(str(value)) for value in values), Decimal(0)) / len(values)


def percent(part: int, whole: int) -> str:
    return two_places(Decimal(part) * 100 / Decimal(whole))


def shown_text(value: object, strip: str = " ") -> str:
    """A text value in quotes; blank text and null are written as such."""
    if value is None:
        return "null"
    if is_blank(value, strip):
        return f'blank ("{value}")'
    return f'"{value}"'


def _records(count: int) -> str:
    return f"{count} record" if count == 1 else f"{count} records"


def _fact(topic: str, name: str, value: object, sentence: str, refs: Sequence[RowRef], unit: str = "",
          keys: Sequence[str] = ()) -> Fact:
    clean = tuple(dict.fromkeys(str(k) for k in keys if k and str(k) in sentence))[:MAX_KEYS]
    return Fact(topic, name, value, unit, tuple(refs), sentence=sentence, keys=clean)


def _safe_mean(values: Sequence[object]) -> str | None:
    try:
        return two_places(mean_of(values))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def _safe_span(low: object, high: object) -> str | None:
    try:
        return two_places(Decimal(str(high)) - Decimal(str(low)))
    except (InvalidOperation, ValueError):
        return None


AGGREGATE = "agg"
KEYED = "key"
SEP = ""


def _first_row(inventory: Inventory, rows: Sequence[int], name: str) -> int:
    """The 1-based number of the first record of `rows` that has a value in the field (the first record else)."""
    return next((row + 1 for row in rows
                 if inventory.records[row][name] is not None and not inventory.blank(inventory.records[row][name])),
                rows[0] + 1 if rows else 1)


def _column_ref(inventory: Inventory, name: str) -> RowRef:
    """An aggregate over all records: cited at the field of the first record that has a value."""
    return RowRef(AGGREGATE, _first_row(inventory, range(len(inventory.records)), name), name)


def _key_ref(column: str, value: str) -> RowRef:
    """An aggregate over the records that have a text value: cited by that field and value."""
    return RowRef(KEYED, None, f"{column}{SEP}{value}")


def _scope_ref(inventory: Inventory, subset: "Subset", name: str) -> RowRef:
    if subset.key is not None:
        return _key_ref(*subset.key)
    return RowRef(AGGREGATE, _first_row(inventory, subset.rows, name), name)


@dataclass(frozen=True)
class Subset:
    scope: str  # "all records" or "records with Kind = Oak"
    label: str  # "" or "Kind = Oak"
    rows: tuple[int, ...]
    anchor: str  # a column the subset is about, for the evidence
    key: tuple[str, str] | None = None  # the first text value that defines it, as (column, value)


def _scope(label: str) -> str:
    return f"records with {label}" if label else "all records"


def _holds(inventory: Inventory, row: int, comparisons: Sequence[Comparison], included: Sequence[Value],
           excluded: Sequence[Value]) -> bool:
    record = inventory.records[row]
    return (all(item.holds(record[item.field]) for item in comparisons)
            and all(isinstance(record[item.column], str) and record[item.column].strip(inventory.strip) == item.value
                    for item in included)
            and not any(isinstance(record[item.column], str) and record[item.column].strip(inventory.strip) == item.value
                        for item in excluded))


def _label(comparisons: Sequence[Comparison], included: Sequence[Value], excluded: Sequence[Value]) -> str:
    return ", ".join([*(f"{item.column} = {item.value}" for item in included),
                      *(f"{item.column} not {item.value}" for item in excluded),
                      *(item.text() for item in comparisons)])


def subsets(inventory: Inventory, ents: Entities, split: bool = True, words: bool = True) -> list[Subset]:
    """The subsets the entities define: the comparisons and the excluded values apply to all of them; the values of the
    first column that has two or more are one subset each (a value of every other column joins each of them); with
    no such column (or `split` False) all the values together make one subset."""
    included = [item for item in ents.values if not item.excluded]
    excluded = [item for item in ents.values if item.excluded]
    # The words "positive" and "zero" filter a scope only when the caller lets them (stats do not).
    comparisons = [item for item in ents.comparisons if words or not item.word]
    by_column: dict[str, list[Value]] = {}
    for item in included:
        by_column.setdefault(item.column, []).append(item)
    axis = next((name for name, items in by_column.items() if len(items) > 1), None) if split else None
    if axis is None:
        groups = [[items[0] for items in by_column.values()]]
    else:
        others = [items[0] for name, items in by_column.items() if name != axis]
        groups = [[item, *others] for item in by_column[axis]]
    result = []
    for group in groups:
        label = _label(comparisons, group, excluded)
        rows = tuple(row for row in range(len(inventory.records))
                     if _holds(inventory, row, comparisons, group, excluded))
        anchor = (group[0].column if group else comparisons[0].field if comparisons
                  else excluded[0].column if excluded else inventory.columns[0].name)
        result.append(Subset(_scope(label), label, rows, anchor, (group[0].column, group[0].value) if group else None))
    return result


def numeric_fields(inventory: Inventory, ents: Entities) -> list[str]:
    return [name for name in ents.fields if inventory.role(name) in NUMERIC]


def _numbers(inventory: Inventory, rows: Sequence[int], name: str) -> list[object]:
    return [inventory.records[row][name] for row in rows if is_number(inventory.records[row][name])]


def stats_facts(inventory: Inventory, ents: Entities, limit: int, part: str = "",
                cfg: AnsweringSettings | None = None) -> list[Fact]:
    """Per subset and numeric field: the primary requested summary first (comparison for 2+ subsets; combined raw and
    positive-only mean when positive/removal words are asked; range when range alone is asked; else mean with record
    count), then the remaining statistics."""
    sets = subsets(inventory, ents, words=False)
    fields = numeric_fields(inventory, ents)
    facts: list[Fact] = []
    if len(sets) > 1 and fields:
        facts.extend(_comparison_facts(inventory, sets, fields))
        for subset in sets:
            phrase = "records" if not subset.label else subset.scope
            facts.append(_fact("stats", f"record count of {subset.scope}", len(subset.rows),
                               f"Number of {phrase}: {len(subset.rows)}.",
                               [_scope_ref(inventory, subset, subset.anchor)], "count", keys=(str(len(subset.rows)),)))
        for name in fields:
            for subset in sets:
                values = _numbers(inventory, subset.rows, name)
                if not values or (mean := _safe_mean(values)) is None:
                    continue
                missing = len(subset.rows) - len(values)
                note = f"; records without a value: {missing}" if missing else ""
                facts.append(_fact("stats", f"mean of all values of {name}", mean,
                                   f"Mean of {name} over {subset.scope}: {mean} (mean of all {len(values)} values, "
                                   f"zeros included{note}).", [_scope_ref(inventory, subset, name)], keys=(mean,)))
        for name in fields:
            for subset in sets:
                values = _numbers(inventory, subset.rows, name)
                if not values:
                    continue
                facts.append(_above_zero_fact(inventory, subset, name, values))
        for name in fields:
            for subset in sets:
                values = _numbers(inventory, subset.rows, name)
                if not values or (rf := _range_fact(inventory, subset, name, values)) is None:
                    continue
                facts.append(rf)
        return facts[:limit]
    if not fields:
        for subset in sets:
            phrase = "records" if not subset.label else subset.scope
            facts.append(_fact("stats", f"record count of {subset.scope}", len(subset.rows),
                               f"Number of {phrase}: {len(subset.rows)}.",
                               [_scope_ref(inventory, subset, subset.anchor)], "count", keys=(str(len(subset.rows)),)))
        return facts[:limit]
    wants_pos = bool(cfg) and (has_word(part, cfg.inventory_positive_words) or has_word(part, cfg.inventory_remove_words))
    wants_range = has_word(part, _RANGE_WORDS) and not (bool(cfg) and has_word(part, cfg.inventory_mean_words))
    for name in fields:
        for subset in sets:
            values = _numbers(inventory, subset.rows, name)
            if not values:
                phrase = "records" if not subset.label else subset.scope
                facts.append(_fact("stats", f"record count of {subset.scope}", len(subset.rows),
                                   f"Number of {phrase}: {len(subset.rows)}.",
                                   [_scope_ref(inventory, subset, subset.anchor)], "count",
                                   keys=(str(len(subset.rows)),)))
                continue
            mean = _safe_mean(values)
            if mean is None:
                continue
            missing = len(subset.rows) - len(values)
            note = f"; records without a value: {missing}" if missing else ""
            above = [value for value in values if value > 0]
            removed = len(subset.rows) - len(above)
            mean_fact = _fact("stats", f"mean of all values of {name}", mean,
                              f"Mean of {name} over {subset.scope} ({_records(len(subset.rows))}): {mean} "
                              f"(mean of all {len(values)} values, zeros included{note}).",
                              [_scope_ref(inventory, subset, name)], keys=(mean, str(len(subset.rows))))
            pos_fact = _above_zero_fact(inventory, subset, name, values)
            range_fact = _range_fact(inventory, subset, name, values)
            if wants_pos:
                pos_mean = _safe_mean(above) if above else None
                detail = _removed_detail(inventory, subset, name, ents) if removed else ""
                if pos_mean is not None:
                    combined = _fact(
                        "stats", f"mean and positive-only mean of {name}", mean,
                        f"Mean of {name} over {subset.scope} ({_records(len(subset.rows))}): {mean} "
                        f"(all {len(values)} values, including zero{note}); keeping only values above 0 gives "
                        f"mean {pos_mean} across {len(above)} values and removes {removed} of "
                        f"{len(subset.rows)} records{detail}.",
                        [_scope_ref(inventory, subset, name)], keys=(mean, pos_mean, str(removed)))
                else:
                    combined = _fact(
                        "stats", f"mean and positive-only mean of {name}", mean,
                        f"Mean of {name} over {subset.scope} ({_records(len(subset.rows))}): {mean} "
                        f"(all {len(values)} values, including zero{note}); no value is above 0, so keeping only "
                        f"values above 0 removes all {len(subset.rows)} records{detail}.",
                        [_scope_ref(inventory, subset, name)], keys=(mean, str(len(subset.rows))))
                facts.append(combined)
                if range_fact is not None:
                    facts.append(range_fact)
            elif wants_range and range_fact is not None:
                facts.extend([range_fact, mean_fact, pos_fact])
            else:
                facts.extend([mean_fact, pos_fact])
                if range_fact is not None:
                    facts.append(range_fact)
    return facts[:limit]


def _removed_detail(inventory: Inventory, subset: Subset, name: str, ents: Entities) -> str:
    """Computed breakdown of rows excluded by a > 0 filter: zero/negative/missing counts and top values in the most
    categorical non-filter text column."""
    removed_rows = [row for row in subset.rows
                    if not (is_number(inventory.records[row][name]) and inventory.records[row][name] > 0)]
    if not removed_rows:
        return ""
    zeros = sum(1 for row in removed_rows
                if is_number(inventory.records[row][name]) and inventory.records[row][name] == 0)
    negs = sum(1 for row in removed_rows
               if is_number(inventory.records[row][name]) and inventory.records[row][name] < 0)
    non_num = len(removed_rows) - zeros - negs
    parts: list[str] = []
    if zeros:
        parts.append(f"{zeros} with value 0")
    if negs:
        parts.append(f"{negs} below 0")
    if non_num:
        parts.append(f"{non_num} missing")
    used = {item.column for item in ents.values}
    if subset.key is not None:
        used.add(subset.key[0])
    text_cols = [(idx, col) for idx, col in enumerate(inventory.columns)
                 if col.role == TEXT and col.name not in used and col.distinct > 1]
    if text_cols:
        cat_col = min(text_cols, key=lambda pair: (pair[1].distinct, pair[0]))[1]
        counts: dict[str, int] = {}
        for row in removed_rows:
            raw = inventory.records[row][cat_col.name]
            label = ("null" if raw is None else "blank" if inventory.blank(raw)
                     else raw.strip(inventory.strip) if isinstance(raw, str) else str(raw))
            counts[label] = counts.get(label, 0) + 1
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:3]
        parts.append(f"top {cat_col.name} among removed: " + ", ".join(f"{label} {count}" for label, count in ranked))
    return f" ({'; '.join(parts)})" if parts else ""


def _above_zero_fact(inventory: Inventory, subset: Subset, name: str, values: Sequence[object]) -> Fact:
    above = [value for value in values if value > 0]
    removed = len(subset.rows) - len(above)
    pos_mean = _safe_mean(above) if above else None
    if pos_mean is not None:
        sentence = (f"Mean of {name} over {subset.scope} keeping only values above 0: {pos_mean} across "
                    f"{len(above)} values; keeping only values above 0 removes {removed} of "
                    f"{len(subset.rows)} records.")
        keys: tuple[str, ...] = (pos_mean, str(removed))
    else:
        sentence = (f"No value of {name} over {subset.scope} is above 0; keeping only values above 0 removes "
                    f"all {len(subset.rows)} records.")
        keys = (str(len(subset.rows)),)
    return _fact("stats", f"mean of {name} above 0", pos_mean, sentence, [_scope_ref(inventory, subset, name)],
                 keys=keys)


def _range_fact(inventory: Inventory, subset: Subset, name: str, values: Sequence[object]) -> Fact | None:
    low, high = min(values), max(values)
    span = _safe_span(low, high)
    if span is None:
        return None
    return _fact("stats", f"range of {name}", span,
                 f"{name} over {subset.scope}: minimum {low}, maximum {high}, range {span} (maximum "
                 f"minus minimum), across {len(values)} values.", [_scope_ref(inventory, subset, name)],
                 keys=(str(low), str(high), span))


def _comparison_facts(inventory: Inventory, sets: Sequence[Subset], fields: Sequence[str]) -> list[Fact]:
    """The first subset against each other one, computed here: which has the greater record count and the greater average of all values."""
    first, facts = sets[0], []
    for other in sets[1:]:
        names = f"{first.label or 'all records'} and {other.label or 'all records'}"
        a, b = len(first.rows), len(other.rows)
        keys: list[str] = [str(a), str(b)]
        if a == b:
            clauses = [f"both record counts are equal ({a})"]
        else:
            high, low = (first, other) if a > b else (other, first)
            clauses = [f"the greater record count: {high.label or 'all records'} ({max(a, b)} against "
                       f"{min(a, b)})"]
        for name in fields:
            x, y = _numbers(inventory, first.rows, name), _numbers(inventory, other.rows, name)
            if not x or not y:
                continue
            try:
                mx, my = mean_of(x), mean_of(y)
                sx, sy = two_places(mx), two_places(my)
            except (InvalidOperation, ValueError):
                continue
            keys.extend([sx, sy])
            if mx == my:
                clauses.append(f"the mean of all values of {name} is equal ({sx})")
            else:
                high = first if mx > my else other
                clauses.append(f"the greater average of all values of {name}: {high.label or 'all records'} "
                               f"({two_places(max(mx, my))} against {two_places(min(mx, my))})")
        facts.append(_fact("stats", f"comparison of {names}", None, f"Comparison of {names}: {'; '.join(clauses)}.",
                           [_scope_ref(inventory, first, fields[0])], keys=keys))
    return facts


def _text_fields(inventory: Inventory, record: dict, names: Sequence[str]) -> str:
    return ", ".join(f"{name} {shown_text(record[name], inventory.strip)}" for name in names)


def _is_text(inventory: Inventory, name: str, value: object) -> bool:
    return isinstance(value, str) or (value is None and inventory.role(name) == TEXT)


def record_facts(inventory: Inventory, ents: Entities, limit: int, part: str = "",
                 stops: Sequence[str] = ()) -> list[Fact]:
    """The values of each record the entities give: the fields the part names (all when none), numbers first."""
    facts = []
    part_words = {word.lower() for word in _WORD.findall(part)} - set(stops)
    for ref in ents.records[:limit]:
        record = inventory.records[ref.row]
        names = [name for name in (ents.own_fields or [column.name for column in inventory.columns])
                 if name != ref.column]
        if not names:
            names = [column.name for column in inventory.columns if column.name != ref.column]
        numbers = [name for name in names if not _is_text(inventory, name, record[name])]
        texts = [name for name in names if _is_text(inventory, name, record[name])]
        parts = [", ".join(f"{name} {stored(record[name])}" for name in numbers)] if numbers else []
        if texts:
            parts.append(f"text fields: {_text_fields(inventory, record, texts)}")
        head = f"Record with {ref.column}={record[ref.column]}"
        first = names[0] if names else ref.column
        keys: list[str] = []
        if ents.own_fields:
            keys.extend(stored(record[name]) for name in numbers)
            keys.extend(str(record[name]).strip(inventory.strip) for name in texts
                        if isinstance(record[name], str) and record[name].strip(inventory.strip))
        else:
            if part_words:
                scored = []
                for name in texts:
                    value = record[name]
                    if isinstance(value, str) and value.strip(inventory.strip):
                        overlap = len(part_words & {w.lower() for w in _WORD.findall(value)})
                        if overlap:
                            scored.append((-overlap, value.strip(inventory.strip)))
                scored.sort()
                keys.extend(text for _, text in scored[:2])
            if not keys:
                keys.append(str(record[ref.column]))
        facts.append(_fact("record", f"record with {ref.column}={record[ref.column]}", record[first],
                           f"{head}: {'; '.join(parts)}." if parts else f"{head}.",
                           [RowRef(DATA, ref.row + 1, ref.column)], keys=keys))
    return facts


def _direction(part: str, cfg: AnsweringSettings) -> list[str]:
    """"maximum" and "minimum" in the order the words come in the part; the maximum when neither word is there."""
    found = []
    for word in cfg.inventory_max_words + cfg.inventory_min_words:
        match = re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", part, re.IGNORECASE)
        if match:
            found.append((match.start(), "maximum" if word in cfg.inventory_max_words else "minimum"))
    ordered = [direction for _, direction in sorted(found)]
    return list(dict.fromkeys(ordered)) or ["maximum"]


def extreme_facts(inventory: Inventory, ents: Entities, part: str, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    """Per numeric field, subset and direction: the value as stored, how many records hold it and their key values; then
    one fact per such record with its text fields. When the part also names a text column and at most two records attain
    the extreme, their text fields are included in the summary fact too."""
    summaries: list[Fact] = []
    records: list[Fact] = []
    keys = [name for name in inventory.keys() if not inventory.info(name).internal] or inventory.keys()
    wants_text = any(inventory.role(name) == TEXT for name in ents.own_fields)
    for direction in _direction(part, cfg):
        for name in numeric_fields(inventory, ents):
            for subset in subsets(inventory, ents):
                values = _numbers(inventory, subset.rows, name)
                if not values:
                    continue
                best = max(values) if direction == "maximum" else min(values)
                rows = [row for row in subset.rows if inventory.records[row][name] == best]
                shown = rows[:cfg.inventory_list_max]
                who = "; ".join(f"{key} {', '.join(str(inventory.records[row][key]) for row in shown)}"
                                for key in keys)
                more = f" (and {len(rows) - len(shown)} more)" if len(rows) > len(shown) else ""
                summary_keys: list[str] = [str(best)]
                if keys:
                    summary_keys.extend(str(inventory.records[row][keys[0]]) for row in shown[:3])
                extra_text = ""
                if wants_text and 1 <= len(rows) <= 2:
                    snippets = []
                    text_keys: list[str] = []
                    for row in shown:
                        record = inventory.records[row]
                        tcols = [c.name for c in inventory.columns
                                 if isinstance(record[c.name], str) or (record[c.name] is None and c.role == TEXT)]
                        label = f"{keys[0]}={record[keys[0]]}" if keys else f"record {row + 1}"
                        snippets.append(f"{label} ({_text_fields(inventory, record, tcols)})")
                        if keys:
                            text_keys.append(str(record[keys[0]]))
                        first_nonblank = next((record[c].strip(inventory.strip) for c in tcols
                                               if isinstance(record[c], str) and record[c].strip(inventory.strip)), None)
                        if first_nonblank:
                            text_keys.append(first_nonblank)
                    extra_text = f"; text fields: {'; '.join(snippets)}"
                    summary_keys = text_keys[:MAX_KEYS] or summary_keys
                summaries.append(_fact(
                    "extreme", f"{direction} of {name}", best,
                    f"{direction.capitalize()} {name} over {subset.scope}: {best} (value as stored); records holding it: "
                    f"{len(rows)}" + (f"; their keys: {who}{more}" if who else "") + f"{extra_text}.",
                    [_scope_ref(inventory, subset, name)], keys=summary_keys))
                for row in shown:
                    record = inventory.records[row]
                    texts = [column for column in inventory.columns if isinstance(record[column.name], str)
                             or (record[column.name] is None and column.role == TEXT)]
                    head = f"Record with {keys[0]}={record[keys[0]]}" if keys else f"Record {row + 1}"
                    detail = (f"; text fields: {_text_fields(inventory, record, [c.name for c in texts])}"
                              if texts else "")
                    rec_keys = ([str(record[keys[0]])] if keys else []) + [str(best)]
                    records.append(_fact("extreme", f"record that holds the {direction} of {name}", best,
                                         f"{head} holds the {direction} {name} {best}{detail}.",
                                         [RowRef(DATA, row + 1, keys[0] if keys else "")], keys=rec_keys))
    return (summaries + records)[:limit]


def _blank_counts(inventory: Inventory, values: Sequence[object]) -> tuple[int, int, int]:
    """(null, exactly empty, only strip characters) of a text column."""
    nulls = sum(value is None for value in values)
    empty = sum(value == "" for value in values)
    spaces = sum(inventory.blank(value) and value != "" for value in values)
    return nulls, empty, spaces


def blank_facts(inventory: Inventory, ents: Entities, limit: int, part: str = "") -> list[Fact]:
    """For the text fields named: nulls, blanks (by the strip characters of the inventory), the share filled in; for
    two fields also how the blanks of the first fall in the second. When the part asks for non-blank counts or share
    (without asking about nulls), the non-blank share fact comes first."""
    names = [name for name in ents.fields if inventory.role(name) == TEXT]
    if not names:
        return []
    scope = subsets(inventory, ents, split=False)[0]
    rows, total = scope.rows, len(scope.rows)
    facts: list[Fact] = []
    if len(names) > 1:
        first, second = names[:2]
        blank_first = [row for row in rows if inventory.blank(inventory.records[row][first])]
        filled = sum(1 for row in blank_first if isinstance(inventory.records[row][second], str)
                     and not inventory.blank(inventory.records[row][second]))
        both = sum(1 for row in blank_first if inventory.blank(inventory.records[row][second]))
        nulls = sum(1 for row in blank_first if inventory.records[row][second] is None)
        facts.append(_fact(
            "blank", f"blank {first} against {second}", filled,
            f"Among the records with a blank {first} in {scope.scope} ({len(blank_first)}): non-blank {second}: "
            f"{filled}; blank {second} too: {both}; null {second}: {nulls}.",
            [_column_ref(inventory, first), _column_ref(inventory, second)],
            keys=(str(len(blank_first)), str(filled), str(both))))
    share_first = has_word(part, _NONBLANK_SHARE_WORDS) and not has_word(part, ("null", "nulls"))
    for name in names:
        values = [inventory.records[row][name] for row in rows]
        nulls, empty, spaces = _blank_counts(inventory, values)
        blank = empty + spaces
        filled = total - nulls - blank
        blank_fact = _fact(
            "blank", f"blank values of {name}", blank,
            f"{name} over {scope.scope} ({_records(total)}): {nulls} null values and {blank} blank values (empty "
            f"once its end characters are stripped: {empty} exactly empty, {spaces} only strip characters).",
            [_scope_ref(inventory, scope, name)], keys=(str(blank), str(nulls)))
        share_fact = (_fact(
            "blank", f"non-blank share of {name}", percent(filled, total),
            f"{name} is non-blank (not null and not blank) in {filled} of "
            f"{_records(total)}, {percent(filled, total)} percent; the other {total - filled} "
            f"({percent(total - filled, total)} percent) are null or blank.",
            [_scope_ref(inventory, scope, name)], keys=(str(filled), percent(filled, total))) if total else None)
        if share_first and share_fact is not None:
            facts.extend([share_fact, blank_fact])
        else:
            facts.append(blank_fact)
            if share_fact is not None:
                facts.append(share_fact)
    return facts[:limit]


def categories_facts(inventory: Inventory, ents: Entities, limit: int) -> list[Fact]:
    """Per column with matched text values: first one fact with the count of each value, the records removed and the
    records that remain; then the count of each value."""
    by_column: dict[str, list[Value]] = {}
    for item in ents.values:
        by_column.setdefault(item.column, []).append(item)
    combined: list[Fact] = []
    each: list[Fact] = []
    total = len(inventory.records)
    for column, items in sorted(by_column.items(), key=lambda pair: -len(pair[1])):
        counts = inventory.distinct_text(column)
        said = ", ".join(f"{item.value}: {counts[item.value]}" for item in items)
        removed = sum(counts[item.value] for item in items)
        comb_keys = [str(total - removed), *(str(counts[item.value]) for item in items[:3])]
        combined.append(_fact("counts", f"records remaining without the values of {column}", total - removed,
                              f"Records with {column} = {said}; removing these {_records(removed)}, "
                              f"{total - removed} of {total} records remain.", [_key_ref(column, items[0].value)],
                              "count", keys=comb_keys))
        for item in items:
            each.append(_fact("counts", f"records with {column} = {item.value}", counts[item.value],
                              f"Records with {column} = {item.value}: {counts[item.value]} of {total} records"
                              f"{' (a value the question leaves out)' if item.excluded else ''}.",
                              [_key_ref(column, item.value)], "count", keys=(str(counts[item.value]),)))
    return (combined + each)[:limit]


def threshold_facts(inventory: Inventory, ents: Entities, limit: int) -> list[Fact]:
    """The records that meet comparisons and value filters, most specific first: combined comparison + value, then the
    difference of two counts on different fields, then each single comparison."""
    total = len(inventory.records)
    single_facts: list[Fact] = []
    counts: list[tuple[Comparison, int]] = []
    count_map: dict[Comparison, int] = {}
    for item in ents.comparisons:
        count = sum(item.holds(record[item.field]) for record in inventory.records)
        counts.append((item, count))
        count_map[item] = count
        single_facts.append(_fact("counts", f"records with {item.text()}", count,
                                  f"Records with {item.text()}: {count} of {total} records.",
                                  [_column_ref(inventory, item.field)], "count", keys=(str(count),)))
    pair_facts: list[Fact] = []
    pair = next(((a, b) for a in counts for b in counts if a[0].field != b[0].field and counts.index(a) <
                 counts.index(b)), None)
    if pair:
        (one, n), (two, m) = pair
        gap = abs(n - m)
        said = (f"{one.text()} exceeds {two.text()} by {gap} records" if n > m
                else f"{two.text()} exceeds {one.text()} by {gap} records"
                if m > n else "both counts are equal")
        pair_facts.append(_fact("counts", f"difference of {one.text()} and {two.text()}", gap,
                                f"Records with {one.text()}: {n}; records with {two.text()}: {m}; the difference is "
                                f"{gap} ({said}).", [_column_ref(inventory, one.field),
                                                     _column_ref(inventory, two.field)], "count",
                                keys=(str(n), str(m), str(gap))))
    combo_facts: list[Fact] = []
    for item in ents.comparisons:
        for value in ents.values:
            own = inventory.records
            count = sum(item.holds(record[item.field]) and (isinstance(record[value.column], str)
                        and record[value.column].strip(inventory.strip) == value.value) != value.excluded
                        for record in own)
            link = f"{value.column} not {value.value}" if value.excluded else f"{value.column} = {value.value}"
            comp_count = count_map[item]
            combo_facts.append(_fact("counts", f"records with {item.text()} and {link}", count,
                                     f"Records with {item.text()} and {link}: {count} of {total} records "
                                     f"(out of {comp_count} with {item.text()}).",
                                     [_column_ref(inventory, item.field), _key_ref(value.column, value.value)],
                                     "count", keys=(str(count), str(comp_count))))
    return (combo_facts + pair_facts + single_facts)[:limit]


def codes_facts(inventory: Inventory, ents: Entities, whole: Entities, listings: Mapping[str, tuple[str, int, str]],
                limit: int) -> list[Fact]:
    """For each code field named: first the range of any other numeric field over an equality filter on the code, then
    any verified code list from the documents (never an unverified negative claim), then the distinct codes with counts."""
    range_facts: list[Fact] = []
    list_facts: list[Fact] = []
    dist_facts: list[Fact] = []
    others = [name for name in dict.fromkeys([*ents.fields, *whole.fields]) if inventory.role(name) in NUMERIC]
    for name in [item for item in ents.fields if inventory.role(item) == CODE]:
        counts: dict[object, int] = {}
        for value in inventory.values(name):
            if value is not None:
                counts[value] = counts.get(value, 0) + 1
        said = ", ".join(f"{code} ({_records(counts[code])})" for code in sorted(counts))
        dist_facts.append(_fact("codes", f"codes of {name}", len(counts),
                                f"{name} holds {len(counts)} distinct codes: {said}.",
                                [_column_ref(inventory, name)], keys=(str(len(counts)),)))
        found = listings.get(name)
        if found:
            list_facts.append(_fact("codes", f"code list of {name}", "listed",
                                    f"The supplied documents list the codes of {name}: {found[2]}",
                                    [RowRef(found[0], found[1])], keys=(name,)))
        equal = [c for c in ents.comparisons if c.field == name and c.op == "="] or [
            c for c in whole.comparisons if c.field == name and c.op == "="]
        for item in equal:
            rows = [row for row, record in enumerate(inventory.records) if record[name] == item.number]
            for other in others:
                values = _numbers(inventory, rows, other) if other != name else []
                if values:
                    low, high = min(values), max(values)
                    range_facts.append(_fact(
                        "codes", f"range of {other} where {item.text()}", len(rows),
                        f"Over the {_records(len(rows))} with {item.text()}, {other} ranges from {low} to "
                        f"{high} ({len(values)} values).", [_column_ref(inventory, other)],
                        keys=(str(len(rows)), str(low), str(high))))
    return (range_facts + list_facts + dist_facts)[:limit]


def _has_wkt_values(inventory: Inventory, name: str) -> bool:
    return any(isinstance(value, str) and bool(_WKT_PREFIX.match(value)) for value in inventory.values(name))


def _has_geojson_text_values(inventory: Inventory, name: str) -> bool:
    for value in inventory.values(name):
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not (text.startswith("{") and text.endswith("}") and '"type"' in text):
            continue
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            continue
        if (isinstance(parsed, dict) and parsed.get("type") in _GEOJSON_TYPES
                and any(key in parsed for key in ("coordinates", "geometries", "geometry", "features"))):
            return True
    return False


def _has_coord_pair_text_values(inventory: Inventory, name: str) -> bool:
    non_empty = 0
    matched = 0
    for value in inventory.values(name):
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not text:
            continue
        non_empty += 1
        m = _COORD_PAIR_TEXT.match(text)
        if not m:
            continue
        try:
            a, b = float(m.group(1)), float(m.group(2))
        except ValueError:
            continue
        in_geo = abs(a) <= 180.0 and abs(b) <= 180.0 and (abs(a) <= 90.0 or abs(b) <= 90.0)
        both_decimal = "." in m.group(1) and "." in m.group(2)
        if in_geo or both_decimal:
            matched += 1
    return matched > 0 and matched * 2 >= non_empty


def _has_latlon_numeric_pair(inventory: Inventory) -> bool:
    single_letter_numeric = 0
    lat_candidates: set[str] = set()
    lon_candidates: set[str] = set()
    for column in inventory.columns:
        present = [value for value in inventory.values(column.name) if value is not None]
        if not present or not all(is_number(value) for value in present):
            continue
        nums = [float(value) for value in present]
        if all(value == 0.0 for value in nums):
            continue
        if len(column.name) == 1:
            single_letter_numeric += 1
        in_lat = all(-90.0 <= value <= 90.0 for value in nums)
        in_lon = all(-180.0 <= value <= 180.0 for value in nums)
        if not in_lon:
            continue
        high_precision = any(isinstance(raw, float) and abs(raw * 100.0 - round(raw * 100.0)) > 1e-6 for raw in present)
        non_int = sum(1 for raw in present if isinstance(raw, float) and not raw.is_integer())
        zeros = sum(1 for value in nums if value == 0.0)
        dense_floats = (non_int * 5 >= len(present) * 4 and zeros * 20 < len(present)
                        and (any(value < 0.0 for value in nums) or max(abs(value) for value in nums) >= 1.0))
        if high_precision or dense_floats or len(column.name) == 1:
            if in_lat:
                lat_candidates.add(column.name)
            lon_candidates.add(column.name)
    if single_letter_numeric >= 2:
        return True
    return any(lat != lon for lat in lat_candidates for lon in lon_candidates)


def _geometry_columns(inventory: Inventory, cfg: AnsweringSettings) -> list[str]:
    words = set(cfg.inventory_coordinate_words)
    min_len = cfg.inventory_coordinate_min_letters
    token_map = {column.name: name_tokens(column.name) for column in inventory.columns}
    token_tuples = {tuple(tokens) for tokens in token_map.values()}
    lower_names = {column.name.lower() for column in inventory.columns}
    has_xy = "x" in words and "y" in words
    has_lat_pair = "lat" in words and "long" in words
    found: list[str] = []
    for column in inventory.columns:
        low = column.name.lower()
        tokens = token_map[column.name]
        matched = (
            (low in words and (low != "long" or bool({"lat", "latitude"} & lower_names)))
            or any(len(token) >= min_len and token in words and token != "long" for token in tokens)
            or any(len(token) >= min_len and bool(_COMPOUND_COORD_NAME.fullmatch(token)) for token in tokens)
            or _has_wkt_values(inventory, column.name)
            or _has_geojson_text_values(inventory, column.name)
        )
        if not matched and has_xy and len(tokens) > 1:
            for idx, token in enumerate(tokens):
                if token in ("x", "y"):
                    partner = (*tokens[:idx], "y" if token == "x" else "x", *tokens[idx + 1:])
                    if partner in token_tuples:
                        matched = True
                        break
        if not matched and has_lat_pair and len(tokens) > 1:
            for idx, token in enumerate(tokens):
                if token == "long":
                    partner = (*tokens[:idx], "lat", *tokens[idx + 1:])
                    if partner in token_tuples:
                        matched = True
                        break
        if matched:
            found.append(column.name)
    return found


def _has_ambiguous_spatial(inventory: Inventory, cfg: AnsweringSettings) -> bool:
    """True when any column name or value looks coordinate-like without a sure positive classification."""
    words = set(cfg.inventory_coordinate_words)
    for column in inventory.columns:
        if len(column.name) == 1:
            return True
        for token in name_tokens(column.name):
            if token in _AMBIGUOUS_SPATIAL_TOKENS or token in words:
                return True
        if _has_coord_pair_text_values(inventory, column.name):
            return True
    return _has_latlon_numeric_pair(inventory)


def fields_facts(inventory: Inventory, cfg: AnsweringSettings, limit: int, part: str = "") -> list[Fact]:
    """The columns of the export with their roles, and coordinate/geometry column status (positive when found; verified
    negative check only when names and values across all roles are checked with no suspicious spatial signal)."""
    described = []
    for column in inventory.columns:
        extra = f", {column.distinct} distinct values" if column.role == TEXT else ""
        described.append(f"{column.name} ({column.role}{extra})")
    columns_fact = _fact("fields", "columns of the export", len(inventory.columns),
                         f"The export has {len(inventory.records)} records and {len(inventory.columns)} columns: "
                         f"{', '.join(described)}.", [RowRef(DATA, None, "")],
                         keys=(str(len(inventory.records)), str(len(inventory.columns))))
    geometry = _geometry_columns(inventory, cfg)
    geom_fact: Fact | None = None
    if geometry:
        geom_fact = _fact("fields", "coordinate or geometry fields", len(geometry),
                          f"The export has these columns that look like coordinate or geometry fields: "
                          f"{', '.join(geometry)}.", [RowRef(DATA, None, "")], keys=geometry[:MAX_KEYS])
    elif not _has_ambiguous_spatial(inventory, cfg):
        geom_fact = _fact("fields", "coordinate or geometry fields", 0,
                          f"Checked all {len(inventory.columns)} columns (names, WKT, GeoJSON text, numeric coordinate "
                          f"pairs, and latitude/longitude numeric ranges across all roles): no coordinate or geometry "
                          f"column matched.", [RowRef(DATA, None, "")],
                          keys=("no coordinate or geometry",))
    wants_geom = has_word(part, (*long_coordinate_words(cfg), *_SPATIAL_ASK_WORDS))
    if geom_fact is None:
        facts = [columns_fact]
    elif wants_geom:
        facts = [geom_fact, columns_fact]
    else:
        facts = [columns_fact, geom_fact]
    return facts[:limit]


def counts_facts(inventory: Inventory, ents: Entities, part: str, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    """The records that meet conditions: the matched text values and exclusions (the combined fact first), the
    comparisons on fields, the difference of two counts and the counts with a value kept or left out. The values come
    first when the part lists values (two in a column, or removal words), else only the comparisons' facts (they
    already count the values the part names)."""
    by_column: dict[str, int] = {}
    for item in ents.values:
        if not item.excluded:
            by_column[item.column] = by_column.get(item.column, 0) + 1
    thresholds = threshold_facts(inventory, ents, limit)
    if not thresholds:
        return categories_facts(inventory, ents, limit)
    if max(by_column.values(), default=0) > 1 or (ents.values and has_word(part, cfg.inventory_remove_words)):
        listed = categories_facts(inventory, ents, limit)
        combined = [fact for fact in listed if fact.name.startswith("records remaining")]
        return (combined + thresholds + [fact for fact in listed if fact not in combined])[:limit]
    return thresholds


def records_facts(inventory: Inventory, ents: Entities, part: str, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    """The records the part picks, by a key (a named key or "record <n>") or by the maximum or minimum of a numeric
    field; the summary of an extreme comes first, then the records with their fields. When the part names a key, its
    records come first."""
    numeric = bool(numeric_fields(inventory, ents))
    by_extreme = numeric and (has_word(part, cfg.inventory_max_words) or has_word(part, cfg.inventory_min_words))
    by_key = "records" in ents.here
    if not by_extreme and not by_key:
        by_extreme = numeric
        by_key = not by_extreme
    keyed = record_facts(inventory, ents, limit, part, cfg.family_stop_words) if by_key else []
    extreme = extreme_facts(inventory, ents, part, cfg, limit) if by_extreme else []
    return (keyed + extreme if by_key else extreme + keyed)[:limit]
