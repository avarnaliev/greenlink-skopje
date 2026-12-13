"""pack(): the evidence of one question for the answering model (package V2, 16.11.2026).

The pack has three texts. The source list names each source of the question by an alias S1, S2, ... in the order
of its Source_IDs, with its reader, a workbook with its sheet names (all of them within catalogue_max_tokens), or
why it cannot be read. The guides come apart, under labels G1, G2, ... in a budget of their own. The evidence, within
evidence_max_tokens with the source list, gives first an overview of each of the first overview_max_sheets sheets
in the order of the hits (overview.py), then each place among the hits under a label E1, E2, ..., round-robin by
source (overflow.py); a hit on a sheet row gives the whole row, also one shown in an overview, under its row's
number (review round 4, 16.11.2026). Only the question's own words are used, never its Context.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace

from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.locators import format_locator
from genai_skopje.packing.config import PackingSettings
from genai_skopje.packing.model import Counts, Label, Packed, SourceAlias
from genai_skopje.packing.overflow import Evidence, cut_around, fit_prefix, round_robin
from genai_skopje.packing.overview import hit_row, overview
from genai_skopje.packing.shapes import CUT, Place, columns_line, csv_line, piece_block, places, row_block
from genai_skopje.packing.tokens import estimate_tokens
from genai_skopje.packing.workbook import Block, WorkbookMap, read_workbook, row_place
from genai_skopje.readers.dispatch import resolve_source
from genai_skopje.retrieval.guides import Guide
from genai_skopje.retrieval.rank import RetrievalResult
from genai_skopje.retrieval.store import IndexStore

TABLE = "table"
WORKBOOK_READERS = ("xlsx", "ods")


def _aliases(own: list[Source], result: RetrievalResult) -> tuple[SourceAlias, ...]:
    readers = {m.source_id: m.reader for m in result.maps}
    problems = {p.source_id: p.kind for p in result.problems}
    return tuple(SourceAlias(f"S{number}", source.source_id, source.original_file, readers.get(source.source_id),
                             problems.get(source.source_id), ())
                 for number, source in enumerate(own, start=1))


def _books(aliases: tuple[SourceAlias, ...], sources: Mapping[str, Source], store: IndexStore,
           settings: PackingSettings) -> dict[str, WorkbookMap]:
    """The maps of the readable workbooks; one that cannot be read again (changed since its index) has none."""
    books = {}
    for alias in aliases:
        if alias.reader in WORKBOOK_READERS:
            try:
                books[alias.source_id] = read_workbook(store.data_dir, sources[alias.source_id],
                                                       store.reader_settings, store.cache_dir, settings)
            except DataError:
                continue
    return books


def _source_list(aliases: tuple[SourceAlias, ...], pieces: dict[str, int], settings: PackingSettings) -> str:
    lines, left = [], settings.catalogue_max_tokens
    for alias in aliases:
        if alias.problem is not None:
            lines.append(f"{alias.alias} = {alias.file}: not readable ({alias.problem})")
            continue
        line = f"{alias.alias} = {alias.file} ({alias.reader})" + ("" if pieces.get(alias.source_id) else ": empty")
        if alias.sheets:
            names = []
            for name in alias.sheets:
                cost = estimate_tokens(name + ", ", settings)
                if cost > left:
                    left = 0
                    break
                names.append(name)
                left -= cost
            rest = len(alias.sheets) - len(names)
            line += " · sheets: " + ", ".join(names + ([f"{CUT} {rest} more"] if rest else []))
        lines.append(line)
    return "".join(line + "\n" for line in lines)


def _guides(guides: tuple[Guide, ...], by_id: dict[str, str],
            settings: PackingSettings) -> tuple[list[str], list[Label], int]:
    """The blocks and labels of the guides within guide_max_tokens, and how many sections were cut or left out."""
    blocks, labels, cut, left = [], [], 0, settings.guide_max_tokens
    for chunk in (chunk for guide in guides for chunk in guide.chunks):
        label, alias = f"G{len(labels) + 1}", by_id[chunk.source_id]
        text = fit_prefix(chunk.piece.text, left, lambda part: piece_block(label, alias, chunk.citation, part),
                          settings)
        if text != chunk.piece.text:
            cut += 1
        if text is None:
            continue
        block = piece_block(label, alias, chunk.citation, text)
        left -= estimate_tokens(block, settings)
        blocks.append(block)
        labels.append(Label(label, chunk.source_id, chunk.file, chunk.piece.locator, text))
    return blocks, labels, cut


def _overview_sheets(result: RetrievalResult, books: dict[str, WorkbookMap],
                     settings: PackingSettings) -> list[tuple[str, str]]:
    """(source ID, sheet) of the first overview_max_sheets complete sheets among the hits, in their order."""
    found: list[tuple[str, str]] = []
    for hit in result.hits:
        name = getattr(hit.chunk.piece.locator, "sheet", None)
        sheet = books[hit.source_id].sheet(name) if hit.source_id in books else None
        if sheet is not None and sheet.complete and (hit.source_id, name) not in found:
            found.append((hit.source_id, name))
    return found[:settings.overview_max_sheets]


def _whole(place: Place, sources: Mapping[str, Source], store: IndexStore) -> str | None:
    """The whole text of a place of several parts, or of one part that goes on from another, read again through the
    cache when there is one; None for a place of one whole part, or when it cannot be read."""
    if len(place.parts) < 2 and not place.head.continued:
        return None
    try:
        return resolve_source(store.data_dir, sources[place.hit.source_id], place.head.locator, store.reader_settings,
                              store.cache_dir)
    except DataError:
        return None


def _hits(result: RetrievalResult, by_id: dict[str, SourceAlias], books: dict[str, WorkbookMap],
          evidence: Evidence, whole_of: Callable[[Place], str | None], settings: PackingSettings) -> None:
    """The places among the hits. A hit on any row of a mapped sheet gives the whole row, each cell under its own
    label, also a row of an overview (overview.hit_row; review round 4, 16.11.2026) and a header row, whose cells are
    their own headings (review round 5, 16.11.2026)."""
    columns: dict[str, list[str]] = {}
    blocks: dict[tuple[str, str], dict[int, Block]] = {}
    for place in round_robin(places(result.hits)):
        hit, label, alias = place.hit, evidence.peek(), by_id[place.hit.source_id]
        row = row_place(hit.chunk.piece.locator)
        sheet = books[hit.source_id].sheet(row[0]) if row and hit.source_id in books else None
        if sheet is not None and row[1] in sheet.cells:
            of_rows = blocks.setdefault((hit.source_id, sheet.name), {
                number: block for block in sheet.blocks() for number in block.rows})
            hit_row(alias, sheet, row[1], of_rows.get(row[1]), result.query, evidence, settings)
            continue
        fields = place.head.fields
        if alias.reader == TABLE and fields:
            names, whole = [name for name, _ in fields], csv_line([value for _, value in fields])
            text = cut_around(whole, hit.matched, settings)
            block = row_block(label, alias.alias, format_locator(hit.locator), text)
            shown = columns.get(hit.source_id) == names
            block = block if shown else columns_line(alias.alias, hit.chunk.file, names) + block
        else:
            whole = place.joined(whole_of(place))
            text = cut_around(whole, hit.matched, settings)
            block = piece_block(label, alias.alias, hit.citation, text)
        added = evidence.add(block, [Label(label, hit.source_id, hit.chunk.file, hit.locator, text)],
                             cut=text != whole)
        if added and fields:
            columns[hit.source_id] = [name for name, _ in fields]


def pack(question: Question, result: RetrievalResult, sources: Mapping[str, Source], *, store: IndexStore,
         settings: PackingSettings) -> Packed:
    own = [sources[source_id] for source_id in dict.fromkeys(question.source_ids)]
    aliases = _aliases(own, result)
    books = _books(aliases, sources, store, settings)
    aliases = tuple(replace(alias, sheets=books[alias.source_id].names) if alias.source_id in books else alias
                    for alias in aliases)
    sources_text = _source_list(aliases, {m.source_id: m.pieces for m in result.maps}, settings)
    by_id = {alias.source_id: alias for alias in aliases}
    guide_blocks, guide_labels, guide_cut = _guides(result.guides, {a.source_id: a.alias for a in aliases}, settings)
    guides_text = "".join(guide_blocks)
    listed = estimate_tokens(sources_text, settings)
    evidence = Evidence(settings, settings.evidence_max_tokens - listed)
    chosen = _overview_sheets(result, books, settings)
    # A sheet none of whose rows got in is not shown: a follow-up may still ask for it (review round 1, 16.11.2026).
    shown = [(source_id, name) for source_id, name in chosen
             if overview(by_id[source_id], books[source_id].sheet(name), result.query, evidence, settings)]
    _hits(result, by_id, books, evidence, lambda place: _whole(place, sources, store), settings)
    counts = Counts(evidence.included, evidence.dropped, evidence.cut + guide_cut, listed + evidence.tokens,
                    estimate_tokens(guides_text, settings))
    return Packed(question.id, result.query, sources_text, guides_text, "".join(evidence.blocks), "",
                  evidence.labels | {label.label: label for label in guide_labels}, aliases, counts, 0, 0, (),
                  _sources={s.source_id: s for s in own}, _books=books, _shown=frozenset(shown))
