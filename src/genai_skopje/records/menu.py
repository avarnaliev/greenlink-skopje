"""The kinds of facts of the record family and the facts of each kind for a part of the question (1.12.2026,
experiment). The program decides the kinds of a part from its words and the entities it names (sure_kinds); the model
only writes the answer. Every number is computed here: counts, shares, distinct values, bands, areas."""

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePath

from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Column, Key, Line, LocatorError, Pointer, format_locator
from genai_skopje.records.load import Files, Table
from genai_skopje.records.mentions import (KINDS_ORDER, Band, Cond, Part, Reader, fold, has_phrase, split_sentences,
                                           tokens)

TOPIC = "records"
KINDS = (
    Kind("rule", "the records that pass a rule stated in the documents, and the field values held by most of them"),
    Kind("fold", "the value of a text field held by the largest number of records, and the total of a named value, "
                 "both regardless of upper/lower case and spaces, split by spelling"),
    Kind("cross", "how many records meet two named conditions together, and the share within the first group"),
    Kind("value", "how many records have a named value of a field, with shares of all records and of records with a value"),
    Kind("missing", "how many records have no value (null or blank) in a field, and the share of all records"),
    Kind("distinct", "how many distinct non-null values a field has, how many values are held by two or more records, "
                     "and the records a deduplication drops"),
    Kind("rows", "the number of records of a table"),
    Kind("bands", "the mean of the lower edges of a banded field, whether its bands have no upper edge, and the "
                  "area range of a circle with a diameter in a named band"),
    Kind("fields", "the fields a table has: coordinates, dates or other columns, present or not, and the dates of "
                   "the metadata of the table"),
    Kind("profile", "the type and the values of a field in each table, to say whether fields are comparable"),
    Kind("docs", "the sentences of the documents that bear on the part"),
)
_IDS = tuple(kind.id for kind in KINDS)
MAX_KEYS = 4
_DOC_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# A file name: a word with a dot and an extension of two to five characters that starts with a letter.
_FILE_NAME = re.compile(r"(?<![\w.-])[\w-]+(?:\.[\w-]+)*\.[A-Za-z][A-Za-z0-9]{1,4}\b")


@dataclass(frozen=True)
class FactLimits:
    """The sizes of the facts (settings family_records_*): the shortest metadata text read as sentences, the characters of
    a document fact's value, how many fields a part takes for the top value, the band facts and the follow-up of a rule,
    how many places of evidence a fact lists, how many records are sampled for dates, and how deep the metadata dates
    are looked for, the most field names a sentence of the documents may name before it is a list of columns, and the
    weights of the anchors of a sentence (settings family_records_docs_*)."""
    long_text: int = 60
    fact_value: int = 60
    top_fields: int = 1
    band_fields: int = 2
    rule_followup: int = 1
    evidence_refs: int = 3
    date_sample: int = 200
    meta_depth: int = 2
    list_fields: int = 3
    anchor_weights: tuple[tuple[str, float], ...] = (("field", 2.0), ("value", 1.5), ("asked", 1.5), ("table", 1.0))


def weights_of(setting: Sequence[str]) -> tuple[tuple[str, float], ...]:
    """The anchor weights from the entries \"anchor:weight\" (an entry that is not a name and a number is left out)."""
    found: list[tuple[str, float]] = []
    for entry in setting:
        name, _, number = entry.partition(":")
        try:
            found.append((name.strip().lower(), float(number)))
        except ValueError:
            continue
    return tuple(found)


def _num(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _pct(part: int, whole: int, decimals: int) -> str:
    return _num(100 * part / whole, decimals) + "%" if whole else "not defined (no records)"


def _share_key(part: int, whole: int, decimals: int) -> tuple[str, ...]:
    """The share as a key, written as in the sentence; none when it is not defined."""
    return (_pct(part, whole, decimals),) if whole else ()


class Facts:
    """The facts of every kind for the parts of one question."""

    def __init__(self, files: Files, reader: Reader, parts: Sequence[Part], *, decimals: int, list_values: int,
                 doc_sentences: int, limits: FactLimits = FactLimits()) -> None:
        self.files, self.reader, self.parts, self.limits = files, reader, parts, limits
        self.decimals, self.list_values, self.doc_sentences = decimals, list_values, doc_sentences
        self.words = reader.words

    # ----- places
    def _ref(self, table_or_source: Table | str, locator: object, row: int | None = None) -> RowRef | None:
        source_id = table_or_source if isinstance(table_or_source, str) else table_or_source.source.source_id
        try:
            text = format_locator(locator)
        except LocatorError:
            return None
        return RowRef(source_id, row, text)

    def _refs(self, *items: RowRef | None) -> tuple[RowRef, ...]:
        return tuple(item for item in items if item is not None)

    def _cond_ref(self, table: Table, cond: Cond) -> RowRef | None:
        if cond.op == "eq" and len(cond.values) == 1:
            ref = self._ref(table, Key(cond.field, str(cond.values[0])))
            if ref is not None:
                return ref
        return self._ref(table, Column(cond.field))

    def _fact(self, name: str, value: object, sentence: str, refs: Sequence[RowRef | None], unit: str = "",
              keys: Sequence[str] = ()) -> Fact:
        """A fact; `keys` are the values that answer the part, written as in the sentence (at most four, no repeats)."""
        return Fact(TOPIC, name, value, unit, self._refs(*refs), sentence=sentence,
                    keys=tuple(dict.fromkeys(key for key in keys if key))[:MAX_KEYS])

    # ----- the kinds
    def of(self, kind: str, part: Part) -> list[Fact]:
        method: Callable[[Part], list[Fact]] | None = getattr(self, f"_k_{kind}", None)
        return method(part) if method is not None else []

    def measures(self, kind: str, part: Part) -> set[str]:
        """The measures (mean, share, range, zero, remainder) that the facts of a kind compute for a part: a mean of
        band edges, a share written as a percentage, the area range of a band, a count of a condition equal to 0, the
        records that pass a rule, and the minimum to maximum of a field for a part with no condition."""
        facts = self.of(kind, part)
        if not facts:
            return set()
        conds = [*part.conds, *part.carried]
        found: set[str] = set()
        if kind == "bands":
            found |= {"mean"} if any(fact.name.startswith("mean of") for fact in facts) else set()
            found |= {"range"} if any(fact.name.startswith("area of") for fact in facts) else set()
        if kind in ("value", "missing", "cross") and any("%" in fact.sentence for fact in facts):
            found.add("share")
        if kind == "cross":
            found.add("joint_missing")
        if kind in ("value", "cross") and any(
                cond.op == "eq" and any(_is_zero(value) for value in cond.values) for cond in conds):
            found.add("zero")
        if kind == "rule":
            found.add("remainder")
        if kind == "profile" and not conds:
            found.add("range")
        return found

    def _tables(self, part: Part) -> list[Table]:
        return [self.files.table(name) for name in part.tables]

    def _k_rows(self, part: Part) -> list[Fact]:
        return [self._fact(f"records of {table.name}", len(table.records),
                           f"{table.name} has {len(table.records)} records.", [self._ref(table, Pointer(table.pointer))],
                           keys=(str(len(table.records)),))
                for table in self._tables(part)]

    def _value_conds(self, part: Part) -> list[Cond]:
        return [cond for cond in part.conds if cond.op in ("eq", "prefix")]

    def _k_value(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        percent = has_phrase(part.text, self.words.get("percent", ()))
        for cond in self._value_conds(part):
            table = self.files.table(cond.table)
            hits = sum(1 for record in table.records if cond.test(record))
            total = len(table.records)
            share = f" ({_pct(hits, total, self.decimals)} of all {total} records)" if percent else \
                f" of {total} records"
            found.append(self._fact(f"{table.name} records with {cond.text()}", hits,
                                    f"{table.name} records with {cond.text()}: {hits}{share}.",
                                    [self._cond_ref(table, cond)],
                                    keys=(str(hits), *(_share_key(hits, total, self.decimals) if percent else ()))))
            if percent:
                given = sum(1 for record in table.records if record.get(cond.field) is not None)
                found.append(self._fact(f"{table.name} records with a value of {cond.field}", given,
                                        f"{table.name} records with a non-null {cond.field}: {given}; "
                                        f"{cond.text()} is {_pct(hits, given, self.decimals)} of them.",
                                        [self._ref(table, Column(cond.field))],
                                        keys=(str(given), *_share_key(hits, given, self.decimals))))
        return found

    def _missing_fields(self, part: Part) -> list[tuple[str, str]]:
        used = {(cond.table, cond.field) for cond in part.conds + part.carried}
        return [item for item in part.fields if item not in used]

    def _k_missing(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        for name, item in self._missing_fields(part) or part.fields:
            table = self.files.table(name)
            total = len(table.records)
            null = sum(1 for record in table.records if record.get(item) is None)
            blank = sum(1 for record in table.records if Cond(name, item, "blank").test(record))
            extra = "" if blank == null else f"; null or blank after trimming spaces: {blank}"
            found.append(self._fact(f"{name} records with {item} null", null,
                                    f"{name} records with {item} null (no value): {null} of {total} "
                                    f"({_pct(null, total, self.decimals)} of all records){extra}.",
                                    [self._ref(table, Column(item))],
                                    keys=(str(null), *_share_key(null, total, self.decimals),
                                          *(() if blank == null else (str(blank),)))))
        return found

    def _k_distinct(self, part: Part) -> list[Fact]:
        """The distinct values of each key field and the values that repeat; the repeats come first when the part
        uses a word of kind "duplicate"."""
        found: list[Fact] = []
        repeats_first = has_phrase(part.text, self.words.get("duplicate", ()))
        for name, item in part.fields or part.prev_fields:
            distinct = self._distinct_facts(name, item)
            repeated = self._duplicate_facts(name, item)
            found.extend(repeated + distinct if repeats_first else distinct + repeated)
        return found

    def _distinct_facts(self, name: str, item: str) -> list[Fact]:
        profile = self.reader.profiles[name]
        values = [value for value in profile.counts[item] if value is not None]
        null = profile.counts[item].get(None, 0)
        blank = sum(1 for value in values if isinstance(value, str) and not value.strip())
        extra = f" ({len(values) - blank} without blank text)" if blank else ""
        return [self._fact(f"distinct non-null {item} values in {name}", len(values),
                           f"{name} {item}: {len(values)} distinct non-null values{extra}; "
                           f"{null} records have {item} null.",
                           [self._ref(self.files.table(name), Column(item))], keys=(str(len(values)),))]

    def _duplicate_facts(self, name: str, item: str) -> list[Fact]:
        table = self.files.table(name)
        # A record with no value of the key (null, blank text or an empty array) is not a duplicate of another.
        counts = Counter(_key_value(record.get(item)) for record in table.records if _has_key(record.get(item)))
        keyed = sum(counts.values())
        nokey = len(table.records) - keyed
        repeated = [value for value, count in counts.items() if count > 1]
        head = (f"{name} has {len(table.records)} records, of which {nokey} have no {item} value (null or empty); "
                f"among the other {keyed} there are" if nokey else f"{name} has {keyed} records,")
        found = [self._fact(f"duplicate {item} summary in {name}", len(repeated),
                            f"{head} {len(counts)} distinct {item} values, and "
                            f"{len(repeated)} {item} values held by two or more records; keeping one record "
                            f"per {item} value would discard {keyed - len(counts)} records.",
                            [self._ref(table, Column(item))],
                            keys=(str(len(repeated)), str(keyed - len(counts)), str(len(table.records))))]
        if repeated:
            worst = max(repeated, key=lambda value: counts[value])
            found.append(self._fact(f"most repeated {item} value in {name}", counts[worst],
                                    f"The most repeated {item} value in {name} is \"{worst}\" with "
                                    f"{counts[worst]} records.", [self._ref(table, Key(item, str(worst)))],
                                    keys=(str(worst), str(counts[worst]))))
        return found

    def _groups(self, table: Table, item: str, records: Sequence[Mapping[str, object]]) -> Counter:
        return Counter(fold(record[item]) for record in records
                       if isinstance(record.get(item), str) and record[item].strip())

    def _spellings(self, table: Table, item: str, key: str) -> Counter:
        return Counter(record[item] for record in table.records
                       if isinstance(record.get(item), str) and fold(record[item]) == key)

    def _top_fields(self, part: Part) -> list[tuple[str, str]]:
        return [(name, item) for name, item in part.fields if not self.reader.profiles[name].numeric(item)]

    def _most_records(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        for name, item in self._top_fields(part)[:self.limits.top_fields]:
            table = self.files.table(name)
            groups = self._groups(table, item, table.records)
            if not groups:
                continue
            key, total = groups.most_common(1)[0]
            spellings = self._spellings(table, item, key)
            label = spellings.most_common(1)[0][0]
            found.append(self._fact(f"{item} value with the most {name} records", total,
                                    f"Regardless of upper/lower case and extra spaces, the {item} value held by the "
                                    f"largest number of {name} records is \"{label}\" with {total} records.",
                                    [self._ref(table, Key(item, label))], keys=(label, str(total))))
            found.append(self._spelling_fact(table, item, key, total, spellings, part))
            if len(groups) > 1:
                second, count = groups.most_common(2)[1]
                next_label = self._spellings(table, item, second).most_common(1)[0][0]
                found.append(self._fact(f"second {item} value in {name}", count,
                                        f"The next {item} value is \"{next_label}\" with {count} records.",
                                        [self._ref(table, Column(item))], keys=(next_label, str(count))))
        return found

    def _spelling_fact(self, table: Table, item: str, key: str, total: int, spellings: Counter, part: Part) -> Fact:
        listed = ", ".join(f"\"{value}\" {count}" for value, count in spellings.most_common(self.list_values))
        named = [cond.values[0] for cond in part.conds if cond.field == item and cond.op == "eq"
                 and isinstance(cond.values[0], str) and fold(cond.values[0]) == key]
        tail = ""
        keys = [str(total)]
        if named and len(spellings) > 1 and total > spellings.get(named[0], 0):
            exact = spellings.get(named[0], 0)
            tail = (f" A search for the exact spelling \"{named[0]}\" finds {exact} of the {total} records; the other "
                    f"{total - exact} are written with different letter case or spacing.")
            keys.append(str(exact))
        return self._fact(f"spellings of {item} \"{key}\" in {table.name}", len(spellings),
                          f"Those {total} records are written in {len(spellings)} spelling(s): {listed}.{tail}",
                          [self._ref(table, Key(item, value)) for value in spellings][:self.limits.evidence_refs],
                          keys=keys)

    def _k_fold(self, part: Part) -> list[Fact]:
        """Both groupings go regardless of upper/lower case and spaces: the value held by the largest number of
        records when the part asks for the top, then the total of each named value when the part asks about case."""
        found: list[Fact] = []
        if part.rule is None and has_phrase(part.text, self.words.get("top", ())):
            found.extend(self._most_records(part))
        if has_phrase(part.text, self.words.get("fold", ())):
            found.extend(self._named_values(part))
        return found

    def _named_values(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        keys: set[tuple[str, str, str]] = set()
        for cond in part.conds:
            value = cond.values[0] if cond.values else None
            if cond.op != "eq" or not isinstance(value, str) or (cond.table, cond.field, fold(value)) in keys:
                continue
            keys.add((cond.table, cond.field, fold(value)))
            table = self.files.table(cond.table)
            key = fold(value)
            spellings = self._spellings(table, cond.field, key)
            total = sum(spellings.values())
            listed = " and ".join(f"\"{item}\" {count}" for item, count in spellings.most_common(self.list_values))
            found.append(self._fact(f"{table.name} records with {cond.field} \"{value}\" ignoring case", total,
                                    f"{table.name} records whose {cond.field} is \"{value}\" ignoring letter case: "
                                    f"{total}, split by spelling as {listed}.",
                                    [self._ref(table, Key(cond.field, item)) for item in spellings][:self.limits.evidence_refs],
                                    keys=(str(total),)))
        return found

    def _rule_records(self, part: Part) -> tuple[Table, list[Mapping[str, object]]] | None:
        rule = part.rule
        if rule is None:
            return None
        table = self.files.table(rule.conds[0].table)
        return table, [record for record in table.records if all(cond.test(record) for cond in rule.conds)]

    def _k_rule(self, part: Part) -> list[Fact]:
        found_rule = self._rule_records(part)
        if found_rule is None:
            return []
        table, records = found_rule
        rule = part.rule
        doc_ref = self._doc_ref(rule.doc, rule.line)
        conds = "; ".join(cond.text() for cond in rule.conds)
        called = f"{rule.name} {rule.word}"
        facts = [self._fact(f"{table.name} records that pass the {called}", len(records),
                            f"{len(records)} of {len(table.records)} {table.name} records pass the {called} "
                            f"({conds}).", [self._ref(table, Pointer(table.pointer)), doc_ref],
                            keys=(str(len(records)),))]
        other = [item for item in self._missing_fields(part) if item[0] == table.name]
        for name, item in other[:self.limits.rule_followup]:
            nonblank = sum(1 for record in records if Cond(name, item, "nonblank").test(record))
            facts.append(self._fact(f"rule records with {item} not blank", nonblank,
                                    f"Of these {len(records)} records, {nonblank} have non-blank {item} text and "
                                    f"{len(records) - nonblank} have {item} blank or null.",
                                    [self._ref(table, Column(item))], keys=(str(nonblank),)))
            groups = self._groups(table, item, records)
            if groups and has_phrase(part.text, self.words.get("top", ())):
                key, count = groups.most_common(1)[0]
                label = self._spellings(table, item, key).most_common(1)[0][0]
                ties = [other_key for other_key, value in groups.items() if value == count and other_key != key]
                tie = f" (tied with {len(ties)} other value(s))" if ties else ""
                facts.insert(0, self._fact(f"{item} with the most {rule.name} records", count,
                                           f"The {item} value held by the largest number of records that pass the {called} is "
                                           f"\"{label}\" with {count} records{tie}.", [self._ref(table, Key(item, label))],
                                           keys=(label, str(count))))
                overall = self._groups(table, item, table.records)
                if overall:
                    big, size = overall.most_common(1)[0]
                    big_label = self._spellings(table, item, big).most_common(1)[0][0]
                    have = groups.get(big, 0)
                    above = sum(1 for value in groups.values() if value > have)
                    level = sum(1 for other_key, value in groups.items() if value == have and other_key != big)
                    if above:
                        verdict = f"it ranks {above + 1} in this ranking and does not lead"
                    elif level:
                        verdict = f"it ties for the largest number of records in this ranking with {level} other value(s)"
                    else:
                        verdict = "it leads this ranking"
                    facts.append(self._fact(f"rule records of the largest {item}", have,
                                            f"The {item} value held by the largest number of records overall is \"{big_label}\" "
                                            f"({size} records); it has {have} records that pass the {called}, so "
                                            f"{verdict}.",
                                            [self._ref(table, Key(item, big_label))], keys=(str(have),)))
        return facts

    def _k_cross(self, part: Part) -> list[Fact]:
        conds = part.carried + [cond for cond in part.conds if cond not in part.carried]
        found: list[Fact] = []
        if part.rule is not None:
            return found
        groups = [cond for cond in conds if cond.op in ("eq", "prefix")]
        # A group named by a prefix is the group the other conditions are counted in.
        groups.sort(key=lambda cond: cond.op != "prefix")
        if not groups:
            return found
        first = groups[0]
        table = self.files.table(first.table)
        base = [record for record in table.records if first.test(record)]
        seconds: list[Cond] = [cond for cond in groups[1:] if cond.table == first.table and cond.field != first.field]
        missing = [Cond(name, item, "null") for name, item in self._missing_fields(part)
                   if name == first.table and has_phrase(part.text, self.words.get("missing", ()))]
        if first.op == "prefix":
            found.append(self._fact(f"{table.name} records with {first.text()}", len(base),
                                    f"{table.name} records with {first.text()}: {len(base)}.",
                                    [self._cond_ref(table, first)], keys=(str(len(base)),)))
        for second in seconds + missing:
            hits = sum(1 for record in base if second.test(record))
            found.append(self._fact(f"{table.name} records with {first.text()} and {second.text()}", hits,
                                    f"{table.name} records with {first.text()} and {second.text()}: {hits} of the "
                                    f"{len(base)} with {first.text()} ({_pct(hits, len(base), self.decimals)} of that "
                                    f"group).", [self._cond_ref(table, first), self._cond_ref(table, second)],
                                    keys=(str(hits), *_share_key(hits, len(base), self.decimals))))
        if seconds or missing:
            others = Counter(record.get((seconds + missing)[0].field) for record in base)
            listed = ", ".join(f"{'null' if value is None else repr(value)} {count}"
                               for value, count in others.most_common(self.list_values))
            found.append(self._fact(f"{(seconds + missing)[0].field} of the {first.text()} records", len(others),
                                    f"{(seconds + missing)[0].field} of the {len(base)} records with {first.text()}: "
                                    f"{listed}.", [self._cond_ref(table, first)]))
        return found

    def _band_fields(self, part: Part) -> list[tuple[str, str, list[Band]]]:
        found = []
        for name, item in part.fields + [(cond.table, cond.field) for cond in part.conds] + part.prev_fields:
            bands = self.reader.profiles[name].bands(item)
            if bands and (name, item, bands) not in found:
                found.append((name, item, bands))
        return found

    def _k_bands(self, part: Part) -> list[Fact]:
        """Arithmetic on the edges of a band: the area of a circle with a diameter in a named band when the part asks
        for an area, the lower and upper edges when it asks about bands or asks no area."""
        asks_area = has_phrase(part.text, self.words.get("area", ()))
        found = self._area_facts(part) if asks_area else []
        if has_phrase(part.text, self.words.get("band", ())) or not asks_area:
            found.extend(self._edge_facts(part))
        return found

    def _edge_facts(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        for name, item, bands in self._band_fields(part)[:self.limits.band_fields]:
            table = self.files.table(name)
            lower = {band.label: band.lower for band in bands}
            values = [lower[record[item]] for record in table.records if record.get(item) in lower]
            null = len(table.records) - len(values)
            unit = bands[0].unit
            if not values:
                continue
            mean = sum(values) / len(values)
            edges = ", ".join(f"\"{band.label}\" {_trim(band.lower)}" for band in bands)
            found.append(self._fact(f"{name} records with a {item} band", len(values),
                                    f"{name} records with a {item} band: {len(values)} ({null} have no band).",
                                    [self._ref(table, Column(item))], keys=(str(len(values)),)))
            found.append(self._fact(f"mean of the {item} band lower edges in {name}", round(mean, self.decimals),
                                    f"Mean of the lower edges of the {item} bands over those {len(values)} records: "
                                    f"{_num(mean, self.decimals)} {unit} (lower edges: {edges}).",
                                    [self._ref(table, Column(item))], unit, keys=(_num(mean, self.decimals),)))
            open_bands = [band.label for band in bands if band.upper is None]
            if open_bands:
                found.append(self._fact(f"open {item} bands in {name}", len(open_bands),
                                        f"The {item} band \"{open_bands[0]}\" has no upper edge, so the bands have no "
                                        f"highest value.",
                                        [self._ref(table, Key(item, open_bands[0]))], keys=("no upper edge",)))
            else:
                upper = sum(next(b.upper for b in bands if b.label == record[item]) for record in table.records
                            if record.get(item) in lower) / len(values)
                found.append(self._fact(f"mean of the {item} band upper edges in {name}", round(upper, self.decimals),
                                        f"Mean of the upper edges of the {item} bands: {_num(upper, self.decimals)} "
                                        f"{unit}.", [self._ref(table, Column(item))], unit,
                                        keys=(_num(upper, self.decimals),)))
        return found

    def _area_facts(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        for cond in part.conds:
            if cond.op != "eq" or not self.reader.is_diameter(cond.table, cond.field):
                continue
            bands = self.reader.profiles[cond.table].bands(cond.field)
            band = next((item for item in bands or [] if item.label == cond.values[0]), None)
            if band is None or band.upper is None:
                continue
            table = self.files.table(cond.table)
            low, high = math.pi * band.lower ** 2 / 4, math.pi * band.upper ** 2 / 4
            unit = band.unit
            hits = sum(1 for record in table.records if cond.test(record))
            found.append(self._fact(f"area of a circle with diameter in \"{band.label}\"",
                                    f"{_num(low, self.decimals)}-{_num(high, self.decimals)}",
                                    f"A circle whose diameter is {_trim(band.lower)} to {_trim(band.upper)} {unit} "
                                    f"(band \"{band.label}\") has an area of {_num(low, self.decimals)} to "
                                    f"{_num(high, self.decimals)} square {unit} (pi x diameter squared / 4); "
                                    f"{hits} {table.name} records carry this band.", [self._cond_ref(table, cond)],
                                    keys=(_num(low, self.decimals), _num(high, self.decimals), str(hits))))
            found.append(self._fact(f"{table.name} records with {cond.text()}", hits,
                                    f"{table.name} records with {cond.text()}: {hits}.", [self._cond_ref(table, cond)],
                                    keys=(str(hits),)))
        return found

    def _k_fields(self, part: Part) -> list[Fact]:
        """What a table carries: its fields, coordinates and dates when the part asks about them, and the dates of its
        metadata when the part uses a word of kind "meta" or asks for a date (the metadata dates are the dates there
        are for a table)."""
        found: list[Fact] = []
        asks_date = has_phrase(part.text, self.words.get("date_ask", ()))
        if (has_phrase(part.text, self.words.get("coordinate_ask", ())) or asks_date
                or (has_phrase(part.text, self.words.get("columns", ())) and not part.fields)):
            found.extend(self._schema_facts(part))
        if asks_date or has_phrase(part.text, self.words.get("meta", ())):
            found.extend(self._meta_facts(part))
        return found

    def _schema_facts(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        # Only the fact the part asks for carries keys: the value guard must not judge an answer about dates by the
        # sentence about coordinates.
        wants_columns = has_phrase(part.text, self.words.get("columns", ()))
        wants_coords = has_phrase(part.text, self.words.get("coordinate_ask", ()))
        wants_dates = has_phrase(part.text, self.words.get("date_ask", ()))
        coordinate = set(self.words.get("coordinate", ()))
        for table in self._tables(part):
            names = [item for item in table.fields]
            parts_of = {item: {word.lower() for word in tokens(item.replace("_", " "))} for item in names}
            coords = [item for item, words in parts_of.items() if words & coordinate]
            dated = self._date_fields(table)
            # The list of fields comes first: its keys are the coordinate and date fields, or else the first fields.
            found.append(self._fact(f"fields of {table.name}", len(names),
                                    f"The fields of {table.name} are: {', '.join(names)}.",
                                    [self._ref(table, Pointer((*table.pointer, "0")))],
                                    keys=([*coords, *dated] or names) if wants_columns else ()))
            found.append(self._fact(f"coordinate fields of {table.name}", len(coords),
                                    f"{table.name} has {'coordinate fields: ' + ', '.join(coords) if coords else 'no coordinate field (no X/Y, latitude/longitude or geometry column)'}.",
                                    [self._ref(table, Pointer((*table.pointer, "0")))],
                                    keys=(coords or ["no coordinate field"]) if wants_coords else ()))
            found.append(self._fact(f"date fields of {table.name}", len(dated),
                                    f"{table.name} has {'date fields: ' + ', '.join(dated) if dated else 'no date field: no record carries its own date'}.",
                                    [self._ref(table, Pointer((*table.pointer, "0")))],
                                    keys=(dated or ["no date field"]) if wants_dates else ()))
        return found

    def _date_fields(self, table: Table) -> list[str]:
        dates = set(self.words.get("date", ()))
        return [item for item in table.fields
                if {word.lower() for word in tokens(item.replace("_", " "))} & dates or self._dated_values(table, item)]

    def _dated_values(self, table: Table, item: str) -> bool:
        sample = [record.get(item) for record in table.records[:self.limits.date_sample] if isinstance(record.get(item), str)]
        return bool(sample) and sum(bool(re.match(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}", value))
                                    for value in sample) > len(sample) / 2

    def _meta_facts(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        dates = set(self.words.get("date", ()))
        for table in self._tables(part):
            for meta in self.files.metas_of(table):
                picked = [(path, value) for path, value in meta.entries
                          if isinstance(value, str) and value.strip() and len(path) <= self.limits.meta_depth and (
                              {word.lower() for word in tokens(path[-1].replace("_", " "))} & dates
                              or re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:T[\d:.]+)?", value.strip()))]
                if not picked:
                    continue
                listed = "; ".join(f"{path[-1]} {value}" for path, value in picked[:self.list_values])
                own = "" if self._date_fields(table) else f"; {table.name} has no date field of its own"
                found.append(self._fact(f"dates of the metadata of {table.name}", len(picked),
                                        f"The metadata {meta.name} gives these dates: {listed}{own}.", [self._ref(meta.source.source_id, Pointer(path))
                                                       for path, _ in picked[:self.limits.evidence_refs]],
                                        keys=[value for _, value in picked[:self.list_values]]))
        return found

    def _k_profile(self, part: Part) -> list[Fact]:
        found: list[Fact] = []
        names = {item for _, item in part.fields or part.prev_fields}
        for table in self.files.tables:
            profile = self.reader.profiles[table.name]
            for item in table.fields:
                if item not in names and not any(item.lower() == other.lower() for other in names):
                    continue
                values = [value for value in profile.counts[item] if value is not None]
                null = profile.counts[item].get(None, 0)
                bands = profile.bands(item)
                if profile.numeric(item):
                    whole = all(isinstance(value, int) or float(value).is_integer() for value in values)
                    kind = (f"whole numbers from {_trim(min(values))} to {_trim(max(values))} ({len(values)} "
                            f"distinct values)" if whole else
                            f"numbers from {_trim(min(values))} to {_trim(max(values))}")
                    keys = (_trim(min(values)), _trim(max(values)))
                elif bands:
                    kind = f"text bands (ranges), {len(bands)} of them: " + ", ".join(
                        f"\"{band.label}\"" for band in bands[:self.list_values])
                    keys = (str(len(bands)),)
                else:
                    shown = ", ".join(f"\"{value}\"" for value, _ in Counter(
                        {value: profile.counts[item][value] for value in values}).most_common(self.list_values))
                    kind = f"{len(values)} distinct text labels, none a number (e.g. {shown})"
                    keys = (str(len(values)),)
                said = "" if self._mentioned(item) else f"; no document or metadata text mentions {item}"
                found.append(self._fact(f"{item} in {table.name}", len(values),
                                        f"{table.name} {item} holds {kind}{said}; {null} records have it null.",
                                        [self._ref(table, Column(item))], keys=keys))
        return found

    def _mentioned(self, item: str) -> bool:
        """True when a document or a text value of a metadata object names the field."""
        texts = [line for doc in self.files.docs for line in doc.lines]
        texts += [value for meta in self.files.metas for _, value in meta.entries if isinstance(value, str)]
        return any(has_phrase(text, [item.replace("_", " ")]) for text in texts)

    def _doc_ref(self, doc_name: str, line: int) -> RowRef | None:
        doc = next((item for item in self.files.docs if item.name == doc_name), None)
        return None if doc is None else self._ref(doc.source.source_id, Line(line))

    def _sentences(self, part: Part) -> list[tuple[str, str, int]]:
        """Every sentence of the documents and of the long metadata texts of the part's tables: (sentence, where,
        line)."""
        found: list[tuple[str, str, int]] = []
        for doc in self.files.docs:
            for number, line in enumerate(doc.lines, start=1):
                found.extend((sentence, doc.name, number) for sentence in _DOC_SENTENCE.split(line) if sentence.strip())
        for table in self._tables(part):
            for meta in self.files.metas_of(table):
                for path, value in meta.entries:
                    if isinstance(value, str) and len(value) > self.limits.long_text:
                        found.extend((sentence.strip(), f"meta:{meta.source.source_id}:" + "/".join(path), 0)
                                     for sentence in _DOC_SENTENCE.split(value) if sentence.strip())
        return found

    def _file_names(self) -> set[str]:
        """The names of the question's files, lower case, with and without the extension."""
        names: set[str] = set()
        for item in (*self.files.tables, *self.files.metas, *self.files.docs):
            path = PurePath(item.source.original_file or item.source.file)
            names |= {path.name.lower(), path.stem.lower(), item.name.lower()}
        return names

    def _k_docs(self, part: Part) -> list[Fact]:
        stops = set(self.words.get("stop", ()))
        sentences = self._sentences(part)
        bags = [_bases(sentence, stops) for sentence, _, _ in sentences]
        frequency = Counter(word for bag in bags for word in bag)
        wanted = _bases(part.text, stops)
        if part.carried or not (part.fields or part.conds):
            # A part that refers back ("it", "those") is about what the part before it named.
            wanted |= _bases(part.prev, stops)
        other_tables = {table.name.lower() for table in self.files.tables if table.name not in part.tables}
        field_words = {item.lower() for _, item in part.fields + part.prev_fields}
        all_fields = {item.lower() for table in self.files.tables for item in table.fields}
        values = [str(value) for cond in [*part.conds, *part.carried] for value in cond.values]
        value_words = {word for value in values for word in _bases(value, stops)}
        phrases = _value_phrases(values, stops)
        # The words of "refer" (those, such) refer back: they do not say what is asked.
        asked_words = {word for kind, entries in self.words.items() if kind not in ("stop", "refer")
                       for entry in entries for word in _bases(entry, stops)}
        table_words = {name.lower() for name in part.tables}
        weights = {"field": 2.0, "value": 1.5, "asked": 1.5, "table": 1.0} | dict(self.limits.anchor_weights)
        own_files = self._file_names()
        written = {part.rule.sentence} if part.rule is not None else set()
        scored: list[tuple[float, int, str, str, int]] = []
        for index, ((sentence, where, number), bag) in enumerate(zip(sentences, bags)):
            if sentence.strip() in written or (other_tables and (bag & other_tables)):
                continue
            if any(name.lower() not in own_files for name in _FILE_NAME.findall(sentence)):
                continue
            shared = wanted & bag
            # A sentence that names many fields is a list of columns: its field names say nothing about the part.
            listed = len(bag & all_fields) > self.limits.list_fields
            anchors = {word: weights["field"] for word in shared & field_words if not listed}
            # A value anchors a sentence only as a whole phrase (or its head before a note in brackets).
            held = _tokens_of(sentence)
            phrase_words = set().union(*(words for run, words in phrases if _has_run(held, run)))
            for kind, words in (("asked", asked_words), ("value", phrase_words)):
                for word in shared & words:
                    anchors[word] = max(anchors.get(word, 0.0), weights[kind])
            # The table's name is in almost every sentence about it: it scores, but it never qualifies a sentence.
            if not anchors:
                continue
            for word in shared & table_words:
                anchors[word] = max(anchors.get(word, 0.0), weights["table"])
            score = sum(math.log(1 + len(sentences) / frequency[word]) * anchors.get(word, 1.0) for word in shared)
            scored.append((-score, index, sentence.strip(), where, number))
        scored.sort()
        found: list[Fact] = []
        for _, _, sentence, where, number in scored[:self.doc_sentences]:
            if where.startswith("meta:"):
                _, source_id, path = where.split(":", 2)
                ref = self._ref(source_id, Pointer(tuple(path.split("/"))))
                label = "The metadata says"
            else:
                ref = self._doc_ref(where, number)
                label = f"The document {where} says"
            found.append(self._fact(f"{label.lower()}", sentence[:self.limits.fact_value], f"{label}: \"{sentence}\"", [ref]))
        return found


def _is_zero(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0


def _has_key(value: object) -> bool:
    return value is not None and not (isinstance(value, str) and not value.strip()) and value != [] and value != {}


def _key_value(value: object) -> object:
    return repr(value) if isinstance(value, (dict, list)) else value


def _trim(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _tokens_of(text: str) -> list[str]:
    """The lower-case tokens of a text in their order (the stop words stay: a phrase is contiguous tokens)."""
    return [word.lower() for word in tokens(text)]


def _value_phrases(values: Sequence[str], stops: set[str]) -> list[tuple[list[str], set[str]]]:
    """The phrases by which a value anchors a sentence: the whole value, and its head before a note in brackets when the
    head has two tokens or more, or one that is not a stop word. Each comes with the words it gives."""
    found: list[tuple[list[str], set[str]]] = []
    for value in values:
        head = re.sub(r"\s*\([^)]*\)\s*$", "", value)
        for text in dict.fromkeys((value, head)):
            run = _tokens_of(text)
            if run and (len(run) > 1 or run[0] not in stops):
                found.append((run, _bases(text, stops)))
    return found


def _has_run(held: list[str], run: list[str]) -> bool:
    return any(held[start:start + len(run)] == run for start in range(len(held) - len(run) + 1))


def _bases(text: str, stops: set[str]) -> set[str]:
    found = set()
    for word in tokens(text.lower()):
        if not word.isalpha() or word in stops or len(word) < 2:
            continue
        found.add(word[:-1] if len(word) > 2 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word)
    return found


def asks_missing(text: str, words: Mapping[str, Sequence[str]]) -> bool:
    """True when the text asks for missing values; \"non-null\" or \"nonblank\" asks for the records with a value."""
    plain = re.sub(r"\bnon-?\s?(?:null|blank|empty|missing)\b|\bnot\s+(?:null|blank|empty|missing)\b", " ", text,
                   flags=re.IGNORECASE)
    return has_phrase(plain, words.get("missing", ()))


def decide_kinds(part: Part, reader: Reader, words: Mapping[str, Sequence[str]], most: int) -> list[str]:
    """The kinds a part needs, best first, at most `most` (the sentences of the documents always among them)."""
    text = part.text
    has = lambda kind: has_phrase(text, words.get(kind, ()))  # noqa: E731
    missing = asks_missing(text, words)
    values = [cond for cond in part.conds if cond.op in ("eq", "prefix")]
    others = [item for item in part.fields if all(item != (cond.table, cond.field) for cond in part.conds)]
    found: list[str] = []
    if part.rule is not None:
        found.append("rule")
    fold_named = has("fold") and bool(values)
    if (has("top") and part.fields and part.rule is None) or fold_named:
        found.append("fold")
    if part.rule is None and ((len({cond.field for cond in values + part.carried}) >= 2)
                              or (values and others and missing)
                              or (part.carried and (values or (others and missing)))
                              or any(cond.op == "prefix" for cond in values)):
        found.append("cross")
    if values and not fold_named and "cross" not in found:
        found.append("value")
    if missing and others and "cross" not in found and part.rule is None:
        found.append("missing")
    duplicates = has("duplicate") and bool(others or part.prev_fields)
    if (has("distinct") and others) or duplicates:
        found.append("distinct")
    if has("count") and not values and part.rule is None and not part.carried and not duplicates:
        found.append("rows")
    area = has("area") and any(reader.profiles[cond.table].bands(cond.field)
                               and reader.is_diameter(cond.table, cond.field) for cond in values)
    if area or (has("band") and any(reader.profiles[name].bands(item) for name, item in part.fields + part.prev_fields)):
        found.append("bands")
    if area:
        found = [kind for kind in found if kind != "value"]
    if has("coordinate_ask") or has("date_ask") or (has("columns") and not part.fields) or has("meta"):
        found.append("fields")
    if has("compare") and (part.fields or part.prev_fields):
        found.append("profile")
    found = [kind for kind in KINDS_ORDER if kind in found]
    if len(found) >= most:
        found = found[:most - 1]
    return [*found, "docs"]
