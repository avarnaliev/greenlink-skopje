"""Helpers for the tools tests: invented catalogues of five sources and plans written as the model would write them
(#678 plan, 19.11.2026). No file is read."""

from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (ColumnLabel, FieldCatalogue, NoteEntry, RowLabel, SheetBlock,
                                         SheetCatalogue, SourceCatalogue, TableCatalogue)
from genai_skopje.tools.plan import parse_plan

SETTINGS = load_tool_settings()
_BLOCK = SheetBlock((2,), "", (ColumnLabel("B", ("2031",), "ML"), ColumnLabel("C", ("2032",), "ML")),
                    (RowLabel(3, "Total"), RowLabel(4, "Households")), "ML")
_RESULTS = SheetCatalogue("Results", "Water use (ML)", 4, (_BLOCK,), markers=("[z]",))
# A notes sheet: the number in column A, the text in column B (sheets.note_text); the catalogue lists the notes.
_NOTES = SheetCatalogue("Notes", "", 5, ())
_DATA = SheetCatalogue("Data 2024", "", 2, (_BLOCK,))
_REFERENCE = FieldCatalogue("reference", "text", 3, 3, True, ("T1", "T2"))
_STATUS = FieldCatalogue("status", "text", 3, 2, False, ("standing", "felled"))
CATALOGUES = {
    "S1": SourceCatalogue("S1", "SRC_1", "water.xlsx", "workbook", sheets=(_RESULTS, _NOTES, _DATA),
                          notes_sheet="Notes",
                          notes=(NoteEntry(1, "[z] = not applicable"), NoteEntry(4, "Estimated from a survey"))),
    "S2": SourceCatalogue("S2", "SRC_2", "trees.csv", "table",
                          tables=(TableCatalogue(None, 3, (_REFERENCE, _STATUS), None, None),)),
    "S3": SourceCatalogue("S3", "SRC_3", "zones.geojson", "table",
                          tables=(TableCatalogue(None, 2, (FieldCatalogue("properties.reference", "text", 2, 2, True,
                                                                          ("1912/A1",)),), "Polygon", "EPSG:4326"),)),
    "S4": SourceCatalogue("S4", "SRC_4", "plan.md", "text"),
    "S5": SourceCatalogue("S5", "SRC_5", "scan.pdf", "unreadable", problem="unsupported"),
}


def cell(step: str, row: str = "Total", column: str = "2032", **extra: object) -> dict:
    return {"id": step, "do": "cell", "source": "S1", "sheet": "Results", "row": row, "column": column} | extra


def field(step: str, name: str = "reference", source: str = "S2", **extra: object) -> dict:
    return {"id": step, "do": "field", "source": source, "column": name} | extra


def op(step: str, do: str, *args: object, **extra: object) -> dict:
    return {"id": step, "do": do, "args": list(args)} | extra


def plan(*steps: object, answer: object = None, values: object = "stored") -> dict:
    last = steps[-1].get("id", "a") if steps and isinstance(steps[-1], dict) else "a"
    return {"values": values, "steps": list(steps),
            "answer": {"format": "number", "steps": [last]} if answer is None else answer}


def parse(data: object, question: str = "", settings=SETTINGS, catalogues=None):
    return parse_plan(data, CATALOGUES if catalogues is None else catalogues, question, settings)


def errors(data: object, question: str = "", settings=SETTINGS, catalogues=None) -> list[tuple[str, int, str]]:
    found = parse(data, question, settings, catalogues)
    assert isinstance(found, tuple), f"a valid plan: {found}"
    return [(error.kind, error.position, error.field) for error in found]
