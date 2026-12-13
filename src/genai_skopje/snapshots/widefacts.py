"""The facts of the wide tables (1.12.2026, experiment): a first column of row labels and a column per year, a summary
line that may be there, cells that may be blank. One function per kind, all computed in the program from the cells; a
blank cell is empty, never zero, and the row of totals is never one of the rows that are added or compared."""

from decimal import Decimal

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.snapshots.calc import fmt, is_whole, percent_text, signed
from genai_skopje.snapshots.model import Signals, Snap
from genai_skopje.snapshots.read import Wide, parse_num
from genai_skopje.snapshots.tablefacts import fact, num_key, unit_fact

FEW_LABELS = 12


def _wide(snap: Snap, sig: Signals) -> Wide | None:
    """The wide table a part is about: the one whose labels the range names, else the first with a year it mentions."""
    if sig.label_range is not None:
        for table in snap.wides:
            if table.source_id == sig.label_range[0]:
                return table
    wanted = set(sig.years)
    for wide in snap.wides:
        if wanted & set(wide.years):
            return wide
    return snap.wides[0] if snap.wides else None


def _years(wide: Wide, sig: Signals) -> list[int]:
    named = [year for year in sig.years if year in wide.year_cols]
    return named or wide.years


def _totals(wide: Wide) -> str:
    """How a part of a sentence names the row of totals: by its own label."""
    return f"the row labelled '{wide.label(wide.totals_row)}'" if wide.totals_row is not None else "a row of totals"


def _body(wide: Wide) -> list[int]:
    """The data rows (excluding any summary total line), in file order."""
    return [index for index in range(len(wide.rows)) if index != wide.totals_row]


def _cell(wide: Wide, row: int, year: int) -> Decimal | None:
    return parse_num(wide.rows[row][wide.year_cols[year]])


def _ref(wide: Wide, row: int | None, year: int | None = None) -> RowRef:
    return RowRef(wide.source_id, None if row is None else row + 1, "" if year is None else str(year))


def _stats(wide: Wide, year: int) -> dict:
    body = _body(wide)
    cells = [(row, _cell(wide, row, year)) for row in body]
    filled = [(row, value) for row, value in cells if value is not None]
    total = sum((value for _, value in filled), Decimal(0))
    totals = _cell(wide, wide.totals_row, year) if wide.totals_row is not None else None
    return {"filled": filled, "blank": [row for row, value in cells if value is None], "sum": total,
            "totals": totals, "has_totals": wide.totals_row is not None, "rows": len(body)}


def column(snap: Snap, sig: Signals, limit: int, decimals: int) -> list[Fact]:
    wide = _wide(snap, sig)
    if wide is None:
        return []
    summaries: list[Fact] = []
    details: list[Fact] = []
    for year in _years(wide, sig):
        s = _stats(wide, year)
        whole = all(is_whole(value) for _, value in s["filled"])
        total = fmt(s["sum"], decimals, whole)
        blanks = ", ".join(wide.label(row) for row in s["blank"]) or "none"
        named = _totals(wide)
        if not s["has_totals"]:
            totals_text, diff_text, diff_key = "there is no row whose label starts with 'total'", None, None
        elif s["totals"] is None:
            totals_text, diff_text, diff_key = "its cell is blank", None, None
        else:
            totals_text = fmt(s["totals"], decimals, is_whole(s["totals"]))
            gap = s["sum"] - s["totals"]
            signed_gap = signed(gap, decimals, whole and is_whole(s["totals"]))
            diff_key = f"difference of {signed_gap}"
            diff_text = f"{diff_key} (sum minus {named})"
        tail = f"; {diff_text}" if diff_text else ""
        if s["blank"]:
            blank_ends = [wide.label(s["blank"][0])]
            if len(s["blank"]) > 1:
                blank_ends.append(wide.label(s["blank"][-1]))
            summary_keys = (num_key(total), str(len(s["filled"])), *blank_ends,
                            *([diff_key] if diff_key else []))
        else:
            summary_keys = (num_key(total), str(len(s["filled"])),
                            *([num_key(totals_text)] if s["totals"] is not None else []),
                            *([diff_key] if diff_key else []))
        summaries.append(fact(
            f"Column {year}: {len(s['filled'])} of {s['rows']} rows hold a value, sum of the cells with a value {total}; "
            f"blank rows: {blanks}; {named}: {totals_text}{tail}.",
            f"{year} column summary", total, tuple(_ref(wide, row, year) for row, _ in s["filled"][:3]),
            summary_keys))
        details.append(fact(f"Column {year} has {len(s['filled'])} populated cells and {len(s['blank'])} blank cells "
                            f"({named} is not counted).", f"{year} populated count", len(s["filled"]),
                            (_ref(wide, None, year),), (str(len(s["filled"])), str(len(s["blank"])))))
        if s["blank"]:
            details.append(fact(f"The blank cells of column {year} are in the rows {blanks}.", f"{year} blank rows",
                                blanks, tuple(_ref(wide, row, year) for row in s["blank"][:3]),
                                tuple(wide.label(row) for row in s["blank"][:4])))
        if diff_text and s["totals"] is not None:
            details.append(fact(f"Column {year}: the sum of the rows added here is {total} and {named} says "
                                f"{totals_text}; {diff_text}.", f"{year} sum against totals", total,
                                (_ref(wide, wide.totals_row, year),), (num_key(total), num_key(totals_text))))
    return (summaries + details)[:limit]


def blank(snap: Snap, sig: Signals, limit: int) -> list[Fact]:
    wide = _wide(snap, sig)
    if wide is None:
        return []
    found = []
    for year in _years(wide, sig):
        s = _stats(wide, year)
        labels = ", ".join(wide.label(row) for row in s["blank"]) or "none"
        if s["blank"]:
            blank_labels = [wide.label(row) for row in s["blank"]]
            picked = blank_labels[:3] if len(blank_labels) <= 3 else [blank_labels[0], blank_labels[1], blank_labels[-1]]
            blank_keys = (str(len(s["blank"])), *picked)
        else:
            blank_keys = ("0", "none")
        found.append(fact(f"Column {year} has {len(s['blank'])} blank cells (an empty cell is not zero), in the rows: "
                          f"{labels}.", f"{year} blank cells", len(s["blank"]),
                          tuple(_ref(wide, row, year) for row in s["blank"][:3]) or (_ref(wide, None, year),),
                          blank_keys))
    return found[:limit]


def peak(snap: Snap, sig: Signals, limit: int, decimals: int) -> list[Fact]:
    wide = _wide(snap, sig)
    if wide is None:
        return []
    lowest = "low" in sig.words and "high" not in sig.words
    pick = min if lowest else max
    word = "lowest" if lowest else "highest"
    found = []
    for year in _years(wide, sig):
        filled = _stats(wide, year)["filled"]
        if not filled:
            continue
        best = pick(value for _, value in filled)
        tied = [row for row, value in filled if value == best]
        shown = ", ".join(wide.label(row) for row in tied)
        more = " (tied)" if len(tied) > 1 else ""
        best_text = fmt(best, decimals, is_whole(best))
        peak_keys = (wide.label(tied[0]), num_key(best_text), *(wide.label(row) for row in tied[1:3]))
        found.append(fact(f"In column {year}, the {word} populated cell ({_totals(wide)} left out) is in the row {shown}"
                          f"{more}, with the value {best_text}.", f"{year} {word} row", shown,
                          tuple(_ref(wide, row, year) for row in tied[:3]), peak_keys))
    return found[:limit]


def range_sums(snap: Snap, sig: Signals, limit: int, decimals: int) -> list[Fact]:
    wide = _wide(snap, sig)
    if wide is None or sig.label_range is None:
        return []
    _, first, last = sig.label_range
    rows = [row for row in range(first, last + 1) if row != wide.totals_row]
    found: list[Fact] = []
    sums: dict[int, Decimal] = {}
    for year in _years(wide, sig):
        cells = [value for row in rows if (value := _cell(wide, row, year)) is not None]
        total = sum(cells, Decimal(0))
        sums[year] = total
        gap = f" ({len(rows) - len(cells)} blank)" if len(cells) < len(rows) else ""
        total_text = fmt(total, decimals, all(is_whole(v) for v in cells))
        found.append(fact(f"Column {year}: the sum of the rows {wide.label(first)} to {wide.label(last)} is "
                          f"{total_text}, from {len(cells)} populated cells{gap}.",
                          f"{year} range sum", fmt(total, decimals, True),
                          tuple(_ref(wide, row, year) for row in rows[:3]), (num_key(total_text),)))
    if len(sums) >= 2:
        early, late = min(sums), max(sums)
        text = percent_text(sums[early], sums[late], decimals)
        found.append(fact(f"Percentage change of that sum from column {early} to column {late}: "
                          f"{text or 'undefined (the earlier sum is zero)'} of the earlier column.",
                          f"range change {early} to {late}", text,
                          (_ref(wide, None, early), _ref(wide, None, late)),
                          keys=(num_key(text),) if text else ("undefined",)))
    return found[:limit]


def units(snap: Snap, sig: Signals, limit: int) -> list[Fact]:
    wide = _wide(snap, sig)
    if wide is None:
        return []
    years = _years(wide, sig)
    found = [unit_fact(str(year), [], (_ref(wide, None, year),)) for year in years]
    found.append(unit_fact(wide.header[0], [], (_ref(wide, None),)))
    return found[:limit]
