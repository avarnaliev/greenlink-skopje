"""Stage 1 of the agent (#680, 20.11.2026): when the catalogues of a question's workbooks and tables would be cut to
fit their budget, the model first picks from a compact listing the sheets and tables the question needs, and the
plan's catalogues are narrowed to them.

The listing names each sheet of a workbook by a key "S2 · Sheet", with its title cut to select_title_chars and its
rows, and each table source by its alias, with its fields; a workbook's notes sheet is not listed, since it goes with
any sheet picked from its workbook. Lines go in while their tokens fit select_listing_max_tokens; at the first that
does not, the listing stops and says how many keys were left out. The schema allows only the listed keys, at most
select_max_sheets of them; the picks are read back once each, in the model's order.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from genai_skopje.answering.config import RunSettings
from genai_skopje.packing import estimate_tokens
from genai_skopje.tools.contract import SourceCatalogue

SEPARATOR = " · "
_CUT = "…"


@dataclass(frozen=True)
class Listing:
    text: str
    # The keys the model may pick, in the order listed.
    keys: tuple[str, ...]
    # Each key's source alias and sheet; None for a whole table source.
    places: Mapping[str, tuple[str, str | None]]
    # Keys left out for the budget.
    left_out: int


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1] + _CUT


def _lines(catalogue: SourceCatalogue, limit: int) -> list[tuple[str, str | None, tuple[str, str | None] | None]]:
    """(line, key, place) of a catalogue: a workbook's heading line has no key."""
    if catalogue.kind == "table":
        fields = ", ".join(field.name for table in catalogue.tables for field in table.fields)
        return [(f"- {catalogue.alias} = {catalogue.file} (table): {_cut(fields, limit)}", catalogue.alias,
                 (catalogue.alias, None))]
    lines: list[tuple[str, str | None, tuple[str, str | None] | None]] = [
        (f"{catalogue.alias} = {catalogue.file} (workbook)", None, None)]
    for sheet in catalogue.sheets:
        if sheet.name == catalogue.notes_sheet:
            continue
        key = f"{catalogue.alias}{SEPARATOR}{sheet.name}"
        title = f": {_cut(sheet.title, limit)}" if sheet.title else ""
        lines.append((f"- {key}{title} ({sheet.rows} rows)", key, (catalogue.alias, sheet.name)))
    return lines


def listing(catalogues: Sequence[SourceCatalogue], settings: RunSettings) -> Listing:
    answering = settings.answering
    entries = [entry for catalogue in catalogues for entry in _lines(catalogue, answering.select_title_chars)]
    shown: list[str] = []
    places: dict[str, tuple[str, str | None]] = {}
    left = answering.select_listing_max_tokens
    for number, (line, key, place) in enumerate(entries):
        cost = estimate_tokens(line + "\n", settings.packing)
        if cost > left:
            rest = sum(key is not None for _, key, _ in entries[number:])
            return Listing("\n".join(shown + [f"(+{rest} more not listed)"]), tuple(places), places, rest)
        left -= cost
        shown.append(line)
        if key is not None:
            places[key] = place
    return Listing("\n".join(shown), tuple(places), places, 0)


def select_schema(found: Listing, most: int) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["pick"],
            "properties": {"pick": {"type": "array", "minItems": 1, "maxItems": most,
                                    "items": {"enum": list(found.keys)}}}}


def read_picks(data: dict, found: Listing, most: int) -> tuple[str, ...]:
    items = data.get("pick")
    if not isinstance(items, list):
        return ()
    picks = dict.fromkeys(item.strip() for item in items if isinstance(item, str) and item.strip() in found.places)
    return tuple(picks)[:most]


def narrow(catalogues: Mapping[str, SourceCatalogue], picks: Sequence[str],
           found: Listing) -> dict[str, SourceCatalogue]:
    """The picked catalogues by alias, in their order: a workbook with its picked sheets and its notes sheet, a table
    source whole."""
    sheets: dict[str, set[str | None]] = {}
    for key in picks:
        alias, sheet = found.places[key]
        sheets.setdefault(alias, set()).add(sheet)
    narrowed = {}
    for alias, catalogue in catalogues.items():
        if alias not in sheets:
            continue
        if catalogue.kind == "workbook":
            catalogue = replace(catalogue, sheets=tuple(
                sheet for sheet in catalogue.sheets
                if sheet.name in sheets[alias] or sheet.name == catalogue.notes_sheet))
        narrowed[alias] = catalogue
    return narrowed
