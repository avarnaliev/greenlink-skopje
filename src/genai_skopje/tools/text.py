"""The text of a source catalogue as the model reads it (#680, 20.11.2026): one function of the contract, so the fitter
of the catalogue package (A1) sizes the same text the agent's prompt (B3) shows (the owner's decision of 20.11.2026).
Compact and deterministic: a line per source, sheet, block and field; a block whose columns after the first repeat an
earlier block's names that block instead of listing them again.
"""

from genai_skopje.tools.contract import SheetBlock, SourceCatalogue, TableCatalogue

_INDENT = "  "


def _cut(count: int) -> str:
    return f"(+{count} cut)"


def _block(block: SheetBlock, sheet: str, seen: dict[tuple, str]) -> list[str]:
    lines = [f"{_INDENT * 2}block" + (f" {block.label}" if block.label else "")
             + (f" [{block.unit}]" if block.unit else "")]
    if block.columns:
        # The columns after the first: the first is often the row labels' own heading.
        signature = tuple((column.labels, column.unit) for column in block.columns[1:])
        if signature and signature in seen:
            first = " / ".join(block.columns[0].labels) or block.columns[0].column
            lines.append(f"{_INDENT * 3}columns: {first}; (same as {seen[signature]})")
        else:
            if signature:
                seen[signature] = f"{sheet}:{block.label}" if block.label else sheet
            names = "; ".join((" / ".join(column.labels) or column.column)
                              + (f" [{column.unit}]" if column.unit and column.unit != block.unit else "")
                              for column in block.columns)
            lines.append(f"{_INDENT * 3}columns: {names}")
    if block.rows or block.rows_cut:
        parts = ["; ".join(row.text for row in block.rows)] if block.rows else []
        parts += [_cut(block.rows_cut)] if block.rows_cut else []
        lines.append(f"{_INDENT * 3}rows: " + " ".join(parts))
    return lines


def _workbook(catalogue: SourceCatalogue) -> list[str]:
    lines: list[str] = []
    seen: dict[tuple, str] = {}
    for sheet in catalogue.sheets:
        lines.append(f"{_INDENT}sheet {sheet.name}" + ("" if sheet.complete else " [incomplete]")
                     + (f": {sheet.title}" if sheet.title else ""))
        if sheet.markers:
            lines.append(f"{_INDENT * 2}markers: {', '.join(sheet.markers)}")
        for block in sheet.blocks:
            lines += _block(block, sheet.name, seen)
    if catalogue.notes_sheet is not None:
        lines.append(f"{_INDENT}notes ({catalogue.notes_sheet}):")
        lines += [f"{_INDENT * 2}[{note.number}] {note.text}" for note in catalogue.notes]
    return lines


def _table(table: TableCatalogue) -> list[str]:
    lines = [f"{_INDENT}table {table.table or '(default)'} ({table.records} records)"
             + (f" geometry={table.geometry}" if table.geometry else "") + (f" crs={table.crs}" if table.crs else "")]
    for field in table.fields:
        lines.append(f"{_INDENT * 2}{field.name} ({field.kind}, {field.non_empty}/{field.distinct}"
                     + (", key" if field.key_like else "") + ")" + (f" [{field.unit}]" if field.unit else "")
                     + (f": {', '.join(field.samples)}" if field.samples else ""))
    return lines


def catalogue_text(catalogue: SourceCatalogue) -> str:
    lines = [f"{catalogue.alias} ({catalogue.file}) [{catalogue.kind}]"
             + (f" problem={catalogue.problem}" if catalogue.problem is not None else "")
             + (f" {_cut(catalogue.cut)}" if catalogue.cut else "")]
    if catalogue.kind == "workbook":
        lines += _workbook(catalogue)
    for table in catalogue.tables:
        lines += _table(table)
    return "\n".join(lines)
