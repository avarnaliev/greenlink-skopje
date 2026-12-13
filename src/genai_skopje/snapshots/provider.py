"""The snapshots family (1.12.2026, experiment): the provider of the generic fact sheet (families/) for questions about
several snapshots of one table (one per year, CSV or GeoJSON), a wide table with a column per year, and the GeoJSON files
themselves. It recognises the files from their structure, reads what a part of the question mentions, chooses the kinds of
facts in the program (never the model), computes the facts, and says where each comes from. It never calls the model."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Feature, Header, Line, LocatorError, Pointer, Row, format_locator
from genai_skopje.retrieval.guides import Guide
from genai_skopje.snapshots import tablefacts as tables
from genai_skopje.snapshots import widefacts as wides
from genai_skopje.snapshots.model import Signals, Snap, choose_tables, merge
from genai_skopje.snapshots.read import Table, conventions, layout_of, load_sources, parse_num

NO_SNAPSHOTS = "no_snapshots"
NO_SURE_KIND = "no_sure_kind"
TOO_MANY_ROWS = "too_many_rows"
UNREADABLE_SOURCE = "unreadable_source"
MISSING_YEAR = "missing_year"
MIN_SNAPSHOTS = 2
NOTES = ("The files are snapshots of one table by year, or a table with a column per year. A blank cell is empty, not "
         "zero. A percentage change uses the earlier period as its base. The values are from frozen snapshots; do not "
         "replace them with a live source.")

# The kinds of the menu (step 6, compaction): each kind is one family of computations with the parameters the part's
# words give (the "mode"), and the facts the words ask for come first. Six kinds serve the questions of the family:
#   entity         an anchored entity's values per snapshot: record, change between two snapshots, proxy (and a fraction)
#   rows           statistics over the rows of the snapshots: rank, cohort, aggregate (sums, means)
#   blank          empty cells, in a snapshot table or in a wide table
#   column_meaning what a column means: the unit its header holds, a serial number read as a date
#   wide_column    a year column of a wide table: column summary, peak, range
#   geometry       the GeoJSON features. It serves the one question about whether the layers can be put on a map; it stays
#                  apart because it is the only kind about the features and geometries of a file, not about its columns
#                  or rows, and it has a synthetic test with two shapes of question.
MODE_KIND = {"record": "entity", "change": "entity", "proxy": "entity",
             "rank": "rows", "cohort": "rows", "aggregate": "rows",
             "blank": "blank",
             "units": "column_meaning", "serial_date": "column_meaning",
             "column": "wide_column", "peak": "wide_column", "range": "wide_column",
             "geometry": "geometry"}
# The modes of a kind in the order tried when the part's words choose none of them (a kind chosen by the model).
DEFAULT_MODES = {"entity": ("record", "change", "proxy"), "rows": ("rank", "aggregate", "cohort"),
                 "blank": ("blank",), "column_meaning": ("serial_date", "units"),
                 "wide_column": ("column", "peak", "range"), "geometry": ("geometry",)}

KINDS = (
    Kind("entity", "a named entity in the snapshots: its row, the change between two snapshots, the annual proxy "
                   "(area times the per-area columns, or a fraction of it) per snapshot"),
    Kind("rows", "statistics over the rows of the snapshots: top row by a per-area column or by the proxy, row counts, "
                 "the common cohort, sums and means"),
    Kind("blank", "rows or cells with an empty value in a column, in a snapshot or in a wide table"),
    Kind("column_meaning", "what a column means: the unit and the rate its header holds, a serial number read as a "
                           "calendar date by the epoch of the documents"),
    Kind("wide_column", "a year column of a wide table: populated cells, blank rows, sum against the row of totals, the "
                        "highest or lowest cell, the sum over a range of row labels"),
    Kind("geometry", "per GeoJSON file: features, features with a non-null geometry, whether a crs member exists"),
)
KIND_IDS = tuple(kind.id for kind in KINDS)
MODES = tuple(MODE_KIND)


class _Recognized:
    def __init__(self, snap: Snap, question: Question, sources: Mapping[str, Source], settings: RunSettings) -> None:
        self.snap, self.question, self.sources, self.settings = snap, question, sources, settings
        self.notes = NOTES
        self._whole = snap.scan(question.question)
        self._decimals = snap.conv.decimals

    # What the part and the whole question say.

    def signals(self, part: str) -> Signals:
        return merge(self.snap.scan(part), self._whole)

    def _serial_hit(self, sig: Signals) -> bool:
        layout = self.snap.layout
        epoch = self.snap.conv.epoch
        if layout is None or epoch is None:
            return False
        pool = [col for col in (sig.columns or layout.header) if col in layout.numeric and col != layout.id_col]
        return any(tables.serial_to_date(epoch, number) is not None
                   and parse_num(value) == number for number in sig.numbers for col in pool
                   for table in self.snap.tables.values() for value in table.column(col))

    def _wide_ok(self, sig: Signals) -> bool:
        """The part is about a wide table: a label range or a year of it, or the question has no snapshots."""
        wide_years = {year for wide in self.snap.wides for year in wide.years}
        return bool(self.snap.wides) and not sig.entities and (
            sig.label_range is not None or bool(wide_years & set(sig.years)) or self.snap.layout is None)

    def select(self, sig: Signals) -> list[str]:
        """The modes a part needs, best first."""
        snap, words = self.snap, sig.words
        if self._wide_ok(sig):
            kinds: list[str] = []
            if sig.label_range is not None:
                kinds = ["range"]
            elif words & {"high", "low"}:
                kinds = ["peak"]
            elif "blank" in words:
                kinds = ["column", "blank"]
            elif words & {"total", "count", "populated", "change"} or not words - {"all"}:
                kinds = ["column"]
            return kinds + (["units"] if "unit" in words else [])
        if snap.layout is None:
            return []
        if "geo" in words and snap.geos:
            return ["geometry"]
        if "date" in words and self._serial_hit(sig):
            return ["serial_date"]
        if "blank" in words and sig.columns and not sig.entities:
            return ["blank"]
        layout = snap.layout
        per = [col for col in layout.per_area if col in sig.columns]
        numeric = [col for col in sig.columns if col in layout.numeric and col != layout.id_col]
        kinds = []
        if sig.entities:
            if per and "proxy" in words:
                kinds = ["proxy"]
            elif "change" in words or len([y for y in sig.years if y in snap.tables]) >= MIN_SNAPSHOTS:
                kinds = ["change"]
            else:
                kinds = ["record"]
            if "unit" in words:
                kinds.append("units")
        else:
            if words & {"high", "low"} and (per or numeric):
                kinds = ["rank"]
            elif per and words & {"average", "total", "proxy", "change"}:
                kinds = ["aggregate"]
            elif words & {"count", "cohort"}:
                kinds = ["cohort"]
            if "unit" in words and sig.columns:
                kinds.append("units")
        return kinds

    # The menu.

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        return list(dict.fromkeys(MODE_KIND[mode] for mode in self.select(self.signals(part))))

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """The facts of a kind: those of its modes the part's words choose (else every mode of the kind, in the order of
        DEFAULT_MODES), by turns, so that the first fact of each mode comes before the second of any."""
        if kind not in DEFAULT_MODES:
            return []
        sig = self.signals(part)
        modes = [mode for mode in self.select(sig) if MODE_KIND[mode] == kind] or list(DEFAULT_MODES[kind])
        lists = [self._mode_facts(mode, sig, limit) for mode in modes]
        found: list[Fact] = []
        for turn in range(max(map(len, lists), default=0)):
            found.extend(facts[turn] for facts in lists if turn < len(facts))
        return found[:limit]

    def _mode_facts(self, mode: str, sig: Signals, limit: int) -> list[Fact]:
        snap, d = self.snap, self._decimals
        if mode in ("column", "peak", "range") or (mode in ("blank", "units") and self._wide_ok(sig)):
            match mode:
                case "column":
                    return wides.column(snap, sig, limit, d)
                case "peak":
                    return wides.peak(snap, sig, limit, d)
                case "range":
                    return wides.range_sums(snap, sig, limit, d)
                case "blank":
                    return wides.blank(snap, sig, limit)
                case _:
                    return wides.units(snap, sig, limit)
        if mode == "geometry":
            return tables.geometry(snap, limit)
        if snap.layout is None or not snap.tables:
            return []
        match mode:
            case "record":
                return tables.record(snap, sig, limit)
            case "change":
                return tables.change(snap, sig, limit, d)
            case "proxy":
                return tables.proxy(snap, sig, limit, d)
            case "rank":
                return tables.rank(snap, sig, limit, d)
            case "cohort":
                return tables.cohort(snap, sig, limit)
            case "aggregate":
                return tables.aggregate(snap, sig, limit, d)
            case "blank":
                return tables.blank(snap, sig, limit)
            case "serial_date":
                return tables.serial_date(snap, sig, limit)
            case "units":
                return tables.units(snap, sig, limit)
        return []

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        """The one-sheet path: the facts of the kinds the whole question needs."""
        limit = self.settings.answering.family_part_facts
        found: list[Fact] = []
        for kind in self.sure_kinds(self.question.question):
            found.extend(self.facts_for(kind, self.question.question, ask, limit))
        return found[:limit]

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self.sources.get(ref.file)
        if source is None:
            return None
        snap = self.snap
        try:
            if ref.file in snap.doc_ids:
                return source, format_locator(Line(max(ref.row or 1, 1)))
            fmt = snap.formats.get(ref.file, "csv")
            if ref.row is None:
                return source, format_locator(Pointer() if fmt == "geojson" else Header())
            return source, format_locator(Feature(ref.row) if fmt == "geojson" else Row(ref.row))
        except LocatorError:
            return None


def _group(tables_: Sequence[Table]) -> list[Table]:
    """The snapshots that share one set of columns and have distinct years: of the groups, the one with most years."""
    groups: dict[frozenset[str], list[Table]] = {}
    for table in tables_:
        if table.year is not None:
            groups.setdefault(frozenset(table.header), []).append(table)
    best: list[Table] = []
    for members in groups.values():
        if len({table.year for table in members}) > len({table.year for table in best}):
            best = members
    return best if len({table.year for table in best}) >= MIN_SNAPSHOTS else []


class SnapshotsProvider:
    name = "snapshots"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_snapshots

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        loaded = load_sources(question, sources, data_dir, cache_dir)
        if loaded.truncated:
            raise NotRecognized(TOO_MANY_ROWS)
        if loaded.unreadable:
            raise NotRecognized(UNREADABLE_SOURCE)
        members = _group(loaded.tables)
        chosen = choose_tables(members, question.question) if members else {}
        layout = layout_of(list(chosen.values())) if len(chosen) >= MIN_SNAPSHOTS else None
        if layout is None:
            chosen = {}
        if not chosen and not loaded.wides:
            raise NotRecognized(NO_SNAPSHOTS)
        snap = Snap(chosen, layout, loaded.wides, loaded.geos, conventions(loaded.docs),
                    frozenset(doc.source_id for doc in loaded.docs),
                    {table.source_id: table.fmt for table in loaded.tables} | {geo.source_id: "geojson"
                                                                               for geo in loaded.geos})
        if snap.missing_years_in(question.question):
            raise NotRecognized(MISSING_YEAR)
        recognized = _Recognized(snap, question, sources, settings)
        cfg = settings.answering
        parts = split_parts(question.question, cfg.family_parts_max, cfg.family_abbreviations)
        if not any(recognized.sure_kinds(part) for part in parts):
            raise NotRecognized(NO_SURE_KIND)
        return recognized
