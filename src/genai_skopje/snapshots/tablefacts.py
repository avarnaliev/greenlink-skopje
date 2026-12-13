"""The facts of the snapshot tables (1.12.2026, experiment): one function per kind, each computed in the program from the
cells of the snapshots, never rounded before the last step, each fact one sentence with its meaning and unit. A kind
with nothing to say gives []. Nothing here knows a name, a column or a value of a particular data set."""

from collections.abc import Sequence
from datetime import date, timedelta
from decimal import Decimal

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.snapshots.calc import fmt, is_whole, per_unit, percent_text, signed
from genai_skopje.snapshots.model import Signals, Snap
from genai_skopje.snapshots.read import denominators, header_unit, unit_tokens

FEW_NAMES = 5
DEFAULT_MAIN_COLUMNS = 3
TOP_ROWS = 3
MAX_DISTINCT = 5


def num_key(text: str) -> str:
    """The literal numeric token of a formatted value (stripping a leading '+' or an '(exactly ...)' tail)."""
    return text.split(" ", 1)[0].lstrip("+").rstrip("%")


def fact(sentence: str, name: str, value: object = None, refs: tuple[RowRef, ...] = (),
         keys: tuple[str, ...] = ()) -> Fact:
    kept = tuple(dict.fromkeys(k for k in keys if k and k in sentence))[:4]
    return Fact("snapshot", name, value if isinstance(value, (str, int, float, bool)) or value is None else str(value),
                "", refs, "", sentence, kept)


def _years(snap: Snap, sig: Signals) -> list[int]:
    chosen = sorted(year for year in sig.years if year in snap.tables)
    return chosen or snap.years


def _label(snap: Snap, year: int) -> str:
    return f"{year} snapshot"


def _cell(snap: Snap, year: int, row: int, column: str) -> str:
    return snap.tables[year].cell(row, column) or "blank"


def _ref(snap: Snap, year: int, row: int | None, column: str = "") -> RowRef:
    return RowRef(snap.tables[year].source_id, None if row is None else row + 1, column)


def _other_columns(snap: Snap, sig: Signals, wanted: int = DEFAULT_MAIN_COLUMNS) -> list[str]:
    """The columns to show: those the part mentions (not the id or the name), else the first few."""
    layout = snap.layout
    skip = (layout.name, layout.id_col)
    mentioned = [col for col in sig.columns if col not in skip]
    return mentioned or [col for col in layout.header if col not in skip][:wanted]


def _with_unit(column: str) -> str:
    unit = header_unit(column)
    return f"{column} ({unit})" if unit and unit not in column else column


def _header_unit_note(header: str, numeric_headers: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """Short clause describing what a column header states about units and rate denominators, and its key tokens."""
    tokens, rates = unit_tokens(header), denominators(header)
    if tokens:
        rate = f"the rate denominator {', '.join(rates)}" if rates else 'no rate denominator (no "/")'
        text = f'header "{header}" holds the unit-like token {", ".join(tokens)} and has {rate}'
        u_keys: tuple[str, ...] = ("unit", *(rates[:1] if rates else ("no rate denominator",)))
    else:
        text = f'header "{header}" holds no unit-like token'
        u_keys = ("no unit-like token",)
    others = sorted({item for other in numeric_headers if other != header for item in denominators(other)})
    if others:
        text += f" (other numeric headers have {', '.join(others)})"
    return text, u_keys


def record(snap: Snap, sig: Signals, limit: int) -> list[Fact]:
    layout = snap.layout
    columns = _other_columns(snap, sig)
    if sig.area_words and layout.area and layout.area not in columns:
        columns.append(layout.area)
    numeric = [col for col in layout.header if col in layout.numeric]
    unit_clause: tuple[str, tuple[str, ...]] | None = None
    if "unit" in sig.words and sig.columns and columns:
        unit_clause = _header_unit_note(columns[0], numeric)
    found: list[Fact] = []
    for name in sig.entities:
        listed: list[tuple[int, str]] = []
        for year in _years(snap, sig):
            row = snap.row_of(year, name)
            if row is None:
                found.append(fact(f"{name} does not appear in the {year} snapshot.", f"{name} {year} listing", "no",
                                  (_ref(snap, year, None),), ("does not appear",)))
                continue
            shown = ([layout.id_col] if layout.id_col else []) + columns
            body = "; ".join(f"{col}: {_cell(snap, year, row, col)}" for col in shown)
            listed.append((year, snap.tables[year].cell(row, layout.id_col) if layout.id_col else ""))
            if unit_clause is not None:
                from genai_skopje.snapshots.read import parse_num
                body = f"{body}; {unit_clause[0]}"
                given = set(sig.numbers)
                val_keys = [v for col in columns if (v := snap.tables[year].cell(row, col))
                            and parse_num(v) not in given]
                key_vals = tuple([*unit_clause[1], *val_keys])
            else:
                key_cols = (columns + ([layout.id_col] if layout.id_col else [])) if sig.columns else shown
                key_vals = tuple(v for col in key_cols if (v := snap.tables[year].cell(row, col)))
            found.append(fact(f"{name}, {year} snapshot ({snap.tables[year].fmt}, row {row + 1}): {body}.",
                              f"{name} {year} row", row + 1,
                              tuple(_ref(snap, year, row, col) for col in shown), key_vals or ("blank",)))
        if layout.id_col and len({value for _, value in listed}) > 1:
            body = ", ".join(f"{year}: {value or 'blank'}" for year, value in listed)
            id_refs = tuple(_ref(snap, year, snap.row_of(year, name), layout.id_col)
                            for year, _ in listed if snap.row_of(year, name) is not None)
            found.append(fact(f"The {layout.id_col} value of {name} differs between snapshots ({body}).",
                              f"{name} {layout.id_col} by snapshot", body, id_refs,
                              keys=tuple(value for _, value in listed if value)))
    return found[:limit]


def _pair(snap: Snap, sig: Signals) -> tuple[int, int] | None:
    if sig.missing_years or any(year not in snap.tables for year in sig.years):
        return None
    named = sorted(sig.years)
    if len(named) >= 2:
        return (named[0], named[-1]) if named[0] != named[-1] else None
    if len(named) == 1 and len(snap.years) > 2:
        return None
    return (snap.years[0], snap.years[-1]) if len(snap.years) >= 2 else None


def _numeric_pair(a: str, b: str, column: str, decimals: int) -> tuple[str, tuple[str, ...]]:
    from genai_skopje.snapshots.read import parse_num
    x, y = parse_num(a), parse_num(b)
    unit = header_unit(column)
    suffix = f" {unit}" if unit else ""
    if x is None or y is None:
        return (f"{a or 'blank'} to {b or 'blank'} (a blank cell is not zero, no difference is computed)",
                tuple(v for v in (a, b) if v) or ("blank",))
    whole = is_whole(x) and is_whole(y)
    diff = signed(y - x, decimals, whole)
    percent = percent_text(x, y, decimals)
    tail = f"; percentage change {percent} of the earlier value" if percent else "; no percentage (earlier value is zero)"
    keys = (a, b, num_key(diff), *([num_key(percent)] if percent else []))
    return (f"{a}{suffix} -> {b}{suffix}; difference {diff}{suffix}{tail}", keys)


def change(snap: Snap, sig: Signals, limit: int, decimals: int) -> list[Fact]:
    pair = _pair(snap, sig)
    if pair is None:
        return []
    first, last = pair
    layout = snap.layout
    columns = _other_columns(snap, sig, 4)
    context = [layout.area] if layout.area and layout.area not in columns else []
    found: list[Fact] = []
    details: list[Fact] = []
    for name in sig.entities:
        rows = {year: snap.row_of(year, name) for year in pair}
        missing = [year for year, row in rows.items() if row is None]
        if missing:
            found.extend(fact(f"{name} does not appear in the {year} snapshot.", f"{name} {year} listing", "no",
                              (_ref(snap, year, None),), ("does not appear",)) for year in missing)
            continue
        parts, refs, key_vals = [], [], []
        for col in [*columns, *context]:
            a, b = (_cell(snap, year, rows[year], col) for year in pair)
            refs += [_ref(snap, first, rows[first], col), _ref(snap, last, rows[last], col)]
            parts.append(f"{col}: {a} -> {b}" if col in columns else f"{col}: {a} in {first}, {b} in {last}")
            for val in (a, b):
                if val and val != "blank":
                    key_vals.append(val)
        found.append(fact(f"{name} from the {first} snapshot to the {last} snapshot: " + "; ".join(parts) + ".",
                          f"{name} {first} to {last}", "; ".join(parts), tuple(refs[:6]),
                          tuple(key_vals) or ("blank",)))
        for col in columns:
            a, b = (snap.tables[year].cell(rows[year], col) for year in pair)
            if col in layout.numeric:
                text, col_keys = _numeric_pair(a, b, col, decimals)
            else:
                text = f"{a or 'blank'} -> {b or 'blank'}"
                col_keys = tuple(v for v in (a, b) if v) or ("blank",)
            details.append(fact(f"{name}, {col}, {first} snapshot to {last} snapshot: {text}.", f"{name} {col} change",
                                text, (_ref(snap, first, rows[first], col), _ref(snap, last, rows[last], col)),
                                col_keys))
    return (found + details)[:limit]


def _proxy_parts(snap: Snap, sig: Signals) -> tuple[list[str], str | None]:
    per = [col for col in snap.layout.per_area if col in sig.columns]
    return per, snap.layout.area


def proxy_of(snap: Snap, year: int, row: int, per: list[str], area: str) -> Decimal | None:
    base = snap.num(year, row, area)
    rates = [snap.num(year, row, col) for col in per]
    if base is None or any(rate is None for rate in rates):
        return None
    return base * sum(rates, Decimal(0))


def proxy(snap: Snap, sig: Signals, limit: int, decimals: int) -> list[Fact]:
    per, area = _proxy_parts(snap, sig)
    if not per or area is None:
        return []
    unit = per_unit(header_unit(per[0])) or "per year"
    fraction = sig.fractions[0] if sig.fractions else None
    years = _years(snap, sig)
    compounds: list[Fact] = []
    details: list[Fact] = []
    by_year: dict[int, list[tuple[str, int, Decimal, list[str], str]]] = {}
    cols = " + ".join(per)
    for name in sig.entities:
        values: dict[int, tuple[int, Decimal]] = {}
        for year in years:
            row = snap.row_of(year, name)
            if row is None:
                details.append(fact(f"{name} does not appear in the {year} snapshot.", f"{name} {year} listing", "no",
                                    (_ref(snap, year, None),), ("does not appear",)))
                continue
            total = proxy_of(snap, year, row, per, area)
            if total is None:
                details.append(fact(f"{name} has a blank cell among {area} and {cols} in the {year} snapshot, so no "
                                    f"proxy is computed (a blank is not zero).", f"{name} {year} proxy", None,
                                    (_ref(snap, year, row),), ("blank",)))
                continue
            values[year] = (row, total)
            total_text = fmt(total, decimals)
            raw_rates = [snap.tables[year].cell(row, col) for col in per]
            area_raw = snap.tables[year].cell(row, area)
            by_year.setdefault(year, []).append((name, row, total, raw_rates, area_raw))
            rates = ", ".join(f"{col} {raw} {header_unit(col)}".strip() for col, raw in zip(per, raw_rates))
            extra = ""
            key_vals: list[str] = []
            if fraction is not None:
                share_text = fmt(total * fraction, decimals)
                extra = (f"; {fmt(fraction * 100, 2, True)}% of the proxy = {share_text} {unit}")
                key_vals.append(num_key(share_text))
            key_vals.append(num_key(total_text))
            key_vals.extend(raw_rates)
            key_vals.append(area_raw)
            details.append(fact(
                f"{name}, {year} snapshot: {area} {area_raw}; {rates}; "
                f"annual proxy ({area} x sum of these columns) = {total_text} {unit}{extra}.",
                f"{name} {year} proxy", total_text,
                (_ref(snap, year, row, area), *(_ref(snap, year, row, col) for col in per)), tuple(key_vals)))
        if len(values) >= 2:
            first, last = min(values), max(values)
            percent = percent_text(values[first][1], values[last][1], decimals)
            body = "; ".join(f"{year}: {fmt(values[year][1], decimals)} {unit}" for year in sorted(values))
            tail = (f"; percentage change from {first} to {last}: {percent} of the earlier snapshot" if percent
                    else "; no percentage (the earlier proxy is zero)")
            comp_keys = (*(num_key(fmt(values[y][1], decimals)) for y in sorted(values)[:3]),
                         *([num_key(percent)] if percent else []))
            compounds.append(fact(f"{name}, annual proxy of {cols}, per snapshot: {body}{tail}.",
                                  f"{name} proxy by snapshot", body,
                                  tuple(_ref(snap, y, values[y][0], area) for y in sorted(values)), comp_keys))
    lowest = "low" in sig.words and "high" not in sig.words
    expr = f"{area} x ({cols})" if len(per) > 1 else f"{area} x {cols}"
    for year in sorted(by_year):
        items = by_year[year]
        if len(items) < 2:
            continue
        ranked = sorted(items, key=lambda item: item[2], reverse=not lowest)
        tied = ranked[0][2] == ranked[1][2]
        word = ("smaller" if len(ranked) == 2 else "smallest") if lowest else (
            "larger" if len(ranked) == 2 else "largest")
        entries = []
        for ename, _, etotal, erates, earea in ranked:
            rate_txt = ", ".join(f"{col} {raw} {header_unit(col)}".strip() for col, raw in zip(per, erates))
            entries.append(f"{ename}: {area} {earea}, {rate_txt}, annual proxy {fmt(etotal, decimals)} {unit}")
        best_txt = fmt(ranked[0][2], decimals)
        lead = f"tied at {best_txt} {unit}" if tied else f"{ranked[0][0]} has the {word} annual proxy ({best_txt} {unit})"
        cmp_refs = tuple(r for _, erow, _, _, _ in ranked
                         for r in (_ref(snap, year, erow, area), _ref(snap, year, erow, per[0])))[:6]
        cmp_keys = (num_key(fmt(ranked[0][2], decimals)), num_key(fmt(ranked[1][2], decimals)),
                    ranked[0][3][0], ranked[1][3][0])
        compounds.append(fact(
            f"{year} snapshot annual proxy comparison ({expr}): {lead} — {'; '.join(entries)}.",
            f"{year} proxy comparison", ranked[0][0], cmp_refs, cmp_keys))
    return (compounds + details)[:limit]


def _ties(items: list[tuple[str, Decimal]], pick) -> list[tuple[str, Decimal]]:
    best = pick(value for _, value in items)
    return [(name, value) for name, value in items if value == best]


def rank(snap: Snap, sig: Signals, limit: int, decimals: int) -> list[Fact]:
    """The top rows of a snapshot (the latest when none is named; each of the first and the last when two or more are
    named) by the mentioned per-area column, or by the proxy (a fraction of it) when the part itself asks for an annualised
    amount: the first fact is the top row, the second the top row by the plain column, then the next places."""
    named = sorted(year for year in sig.years if year in snap.tables)
    years = [named[0], named[-1]] if len(named) >= 2 else named[:1] or snap.years[-1:]
    found: list[Fact] = []
    for year in years:
        found += _rank_year(snap, sig, year, decimals)[:max(limit // len(years), 1)]
    return found[:limit]


def _rank_year(snap: Snap, sig: Signals, year: int, decimals: int) -> list[Fact]:
    layout = snap.layout
    per = [col for col in layout.per_area if col in sig.columns]
    other = [col for col in sig.columns if col in layout.numeric and col not in per and col != layout.id_col]
    cols = per or other
    if not cols:
        return []
    lowest = "low" in sig.words and "high" not in sig.words
    pick = min if lowest else max
    word = "smallest" if lowest else "largest"
    names = snap.tables[year].column(layout.name)

    def top(measure: str, values: list[tuple[int, Decimal]], unit: str, columns: list[str]) -> list[Fact]:
        items = [(names[row], value) for row, value in values]
        if not items:
            return []
        tied = _ties(items, pick)
        best = tied[0]
        row = names.index(best[0])
        more = f" (tied with {', '.join(n for n, _ in tied[1:])})" if len(tied) > 1 else ""
        best_text = fmt(best[1], decimals)
        out = [fact(f"{year} snapshot: the {word} {measure} is {best_text} {unit}, at {best[0]}{more}.",
                    f"{year} {word} {measure}", best[0], tuple(_ref(snap, year, row, col) for col in columns),
                    (best[0], num_key(best_text), *(n for n, _ in tied[1:3])))]
        order = sorted(items, key=lambda item: item[1], reverse=not lowest)
        for place, (name, value) in enumerate(order[:TOP_ROWS], start=1):
            if place > 1:
                val_text = fmt(value, decimals)
                out.append(fact(f"{year} snapshot: place {place} by {measure} is {name} with {val_text} "
                                f"{unit}.", f"{year} place {place} {measure}", name,
                                tuple(_ref(snap, year, names.index(name), col) for col in columns),
                                (name, num_key(val_text))))
        return out

    plain = {col: [(row, value) for row in range(len(names)) if (value := snap.num(year, row, col)) is not None]
             for col in cols}
    if "proxy" in sig.own_words and per and layout.area:
        fraction = sig.fractions[0] if sig.fractions else Decimal(1)
        values = []
        for row in range(len(names)):
            total = proxy_of(snap, year, row, per, layout.area)
            if total is not None:
                values.append((row, total * fraction))
        unit = per_unit(header_unit(per[0])) or "per year"
        share = f" {fmt(fraction * 100, 2, True)}% of the" if sig.fractions else ""
        measure = f"annual proxy{share} ({layout.area} x {' + '.join(per)})"
        by_proxy = top(measure, values, unit, [layout.area, *per])
        by_plain = top(per[0], plain[per[0]], header_unit(per[0]), [per[0]])
        return by_proxy[:1] + by_plain[:1] + by_proxy[1:]
    found: list[Fact] = []
    for col in cols:
        found += top(col, plain[col], header_unit(col), [col])
    return found


def cohort(snap: Snap, sig: Signals, limit: int, over: Sequence[int] | None = None) -> list[Fact]:
    """Row counts per snapshot, the common cohort and the names in only some snapshots. The common cohort is the set of
    names present in every snapshot in `over`; by default `over` is every snapshot of the question, as the conventions
    document of this family defines it."""
    years = snap.years
    target = list(over) if over else years
    all_refs = tuple(_ref(snap, year, None) for year in years)
    target_refs = tuple(_ref(snap, year, None) for year in target)
    common = snap.common_names(over)
    everything = {key: name for key, name in snap.names.items()}
    partial = [name for key, name in everything.items() if name not in common]
    counts_text = "; ".join(f"{year} ({snap.tables[year].fmt}): {len(snap.tables[year].rows)} rows" for year in years)
    partial_tail = f"; {len(partial)} names appear in only some snapshots" if partial else ""
    summary_keys = (*(str(len(snap.tables[year].rows)) for year in years), str(len(common)), "common cohort")
    found = [fact(
        f"Snapshot row counts: {counts_text}; {len(common)} names appear in every one of the {len(target)} snapshots "
        f"(the common cohort){partial_tail}.",
        "snapshot row counts and common cohort", len(common), all_refs, summary_keys)]
    found.extend(fact(f"The {year} snapshot ({snap.tables[year].fmt}) lists {len(snap.tables[year].rows)} rows.",
                      f"{year} rows", len(snap.tables[year].rows), (_ref(snap, year, None),),
                      (str(len(snap.tables[year].rows)),)) for year in years)
    found.append(fact(f"{len(common)} names appear in every one of the {len(target)} snapshots (the common cohort).",
                      "common cohort size", len(common), target_refs, (str(len(common)),)))
    if partial:
        shown = ", ".join(f"{name} ({', '.join(str(y) for y in years if snap.row_of(y, name) is not None)})"
                          for name in partial[:FEW_NAMES])
        found.append(fact(f"{len(partial)} names are present in only some of the snapshots; a few: {shown}.",
                          "names in some snapshots", len(partial), all_refs, (str(len(partial)),)))
    for name in sig.entities:
        listed = [y for y in years if snap.row_of(y, name) is not None]
        absent = [y for y in years if y not in listed]
        ent_refs = tuple(_ref(snap, y, snap.row_of(y, name), snap.layout.name) for y in listed) or all_refs
        found.append(fact(f"{name} appears in the snapshots of {', '.join(map(str, listed)) or 'none'}"
                          f"{'; not in ' + ', '.join(map(str, absent)) if absent else ''}.",
                          f"{name} presence", len(listed), ent_refs, (name, *(str(y) for y in listed[:3]))))
    if partial:
        for year in years:
            only = [name for name in partial if snap.row_of(year, name) is not None]
            if only:
                found.append(fact(f"{len(only)} names of the {year} snapshot are not present in every snapshot.",
                                  f"{year} names outside the cohort", len(only), (_ref(snap, year, None),),
                                  (str(len(only)),)))
    return found[:limit]


def aggregate(snap: Snap, sig: Signals, limit: int, decimals: int) -> list[Fact]:
    layout = snap.layout
    per = [col for col in layout.per_area if col in sig.columns]
    if not per or layout.area is None:
        return []
    years = _years(snap, sig)
    common = {name.casefold() for name in snap.common_names()}
    scopes = [("all listed rows", None), ("the common cohort", common)]
    if "cohort" in sig.words:
        scopes.reverse()
    means = "average" in sig.words
    unit = per_unit(header_unit(per[0])) or "per year"
    compounds: list[Fact] = []
    details: list[Fact] = []
    scope_info: dict[str, dict] = {}
    for label, keep in scopes:
        series: dict[int, list[Decimal | None]] = {}
        counts: dict[int, int] = {}
        for year in years:
            rows = [row for row, name in enumerate(snap.tables[year].column(layout.name))
                    if keep is None or name.casefold() in keep]
            if means:
                col = per[0]
                col_unit = header_unit(col)
                pairs = [(snap.num(year, row, layout.area), snap.num(year, row, col)) for row in rows]
                pairs = [(a, v) for a, v in pairs if a is not None and v is not None]
                if not pairs:
                    continue
                weight = sum((a for a, _ in pairs), Decimal(0))
                simple = sum((v for _, v in pairs), Decimal(0)) / len(pairs)
                weighted = sum((a * v for a, v in pairs), Decimal(0)) / weight if weight else None
                series[year] = [simple, weighted]
                counts[year] = len(pairs)
                s_text = fmt(simple, decimals)
                w_text = fmt(weighted, decimals) if weighted is not None else "undefined"
                details.append(fact(
                    f"{year} snapshot, {label} ({len(pairs)} rows): simple mean of {col} = {s_text} "
                    f"{col_unit}; mean weighted by {layout.area} = {w_text} {col_unit}; "
                    f"{len(rows) - len(pairs)} rows skipped for a blank cell.",
                    f"{year} means {label}", s_text, (_ref(snap, year, None),),
                    (num_key(s_text), *([num_key(w_text)] if weighted is not None else []))))
            else:
                totals = [proxy_of(snap, year, row, per, layout.area) for row in rows]
                totals = [t for t in totals if t is not None]
                if not totals:
                    continue
                total = sum(totals, Decimal(0))
                series[year] = [total]
                counts[year] = len(totals)
                t_text = fmt(total, decimals)
                details.append(fact(
                    f"{year} snapshot, {label} ({len(totals)} rows): sum of the annual proxy "
                    f"({layout.area} x {' + '.join(per)}) = {t_text} {unit}; "
                    f"{len(rows) - len(totals)} rows skipped for a blank cell.",
                    f"{year} proxy sum {label}", t_text, (_ref(snap, year, None),), (num_key(t_text),)))
        if len(series) >= 2:
            ordered = sorted(series)
            first, last = ordered[0], ordered[-1]
            refs = tuple(_ref(snap, y, None) for y in ordered)
            if means:
                col = per[0]
                col_unit = header_unit(col)
                s_pct = percent_text(series[first][0], series[last][0], decimals) or "undefined"
                w_pct = (percent_text(series[first][1], series[last][1], decimals) or "undefined"
                         if series[first][1] is not None and series[last][1] is not None else "undefined")
                body = "; ".join(
                    f"{y} ({counts[y]} rows): simple {fmt(series[y][0], decimals)} {col_unit}, "
                    f"weighted by {layout.area} "
                    f"{fmt(series[y][1], decimals) if series[y][1] is not None else 'undefined'} {col_unit}"
                    for y in ordered)
                comp_keys = tuple(num_key(fmt(v, decimals))
                                  for y in (first, last) for v in series[y] if v is not None)
                scope_info[label] = {"ordered": ordered, "body": body, "s_pct": s_pct, "w_pct": w_pct,
                                     "series": series, "counts": counts}
                compounds.append(fact(
                    f"Means of {col}, {label}: {body}; percentage change from the {first} snapshot to the {last} "
                    f"snapshot: simple mean {s_pct}; mean weighted by {layout.area} {w_pct} "
                    f"(earlier snapshot as the base).",
                    f"change {label}", f"simple mean {s_pct}; mean weighted by {layout.area} {w_pct}", refs, comp_keys))
            else:
                pct = percent_text(series[first][0], series[last][0], decimals)
                body = "; ".join(f"{y} ({counts[y]} rows): {fmt(series[y][0], decimals)} {unit}" for y in ordered)
                comp_keys = (*(num_key(fmt(series[y][0], decimals)) for y in (first, last)),
                             *([num_key(pct)] if pct else []))
                scope_info[label] = {"ordered": ordered, "body": body, "pct": pct, "series": series, "counts": counts}
                compounds.append(fact(
                    f"Annual proxy sum ({layout.area} x {' + '.join(per)}), {label}: {body}; percentage change from "
                    f"the {first} snapshot to the {last} snapshot: {pct or 'undefined'} (earlier snapshot as the base).",
                    f"change {label}", f"proxy sum {pct or 'undefined'}", refs, comp_keys))
    if "all" in sig.words and "cohort" in sig.words and len(scope_info) == 2:
        a = scope_info["all listed rows"]
        c = scope_info["the common cohort"]
        span = sorted(set(a["ordered"]) | set(c["ordered"]))
        both_refs = tuple(_ref(snap, y, None) for y in span)
        if means:
            col = per[0]
            both_keys = tuple(num_key(p) for p in (a["s_pct"], a["w_pct"], c["s_pct"], c["w_pct"]) if p != "undefined")
            compounds.insert(0, fact(
                f"Means of {col}, {span[0]} to {span[-1]}: all listed rows: {a['body']}, percentage change simple "
                f"{a['s_pct']} and weighted {a['w_pct']}; the common cohort: {c['body']}, percentage change simple "
                f"{c['s_pct']} and weighted {c['w_pct']} (earlier snapshot as the base).",
                "change both scopes", f"all {a['s_pct']}/{a['w_pct']}; cohort {c['s_pct']}/{c['w_pct']}",
                both_refs, both_keys))
        else:
            a_last = num_key(fmt(a["series"][a["ordered"][-1]][0], decimals))
            c_last = num_key(fmt(c["series"][c["ordered"][-1]][0], decimals))
            expr = f"({layout.area} x ({' + '.join(per)}))" if len(per) > 1 else f"({layout.area} x {per[0]})"
            both_keys = (a_last, *([num_key(a["pct"])] if a["pct"] else []),
                         c_last, *([num_key(c["pct"])] if c["pct"] else []))
            compounds.insert(0, fact(
                f"Annual proxy sum {expr}, {span[0]} to {span[-1]}: all listed rows: {a['body']}, percentage change "
                f"{a['pct'] or 'undefined'}; the common cohort: {c['body']}, percentage change "
                f"{c['pct'] or 'undefined'} (earlier snapshot as the base).",
                "change both scopes", f"all {a['pct'] or 'undefined'}; cohort {c['pct'] or 'undefined'}",
                both_refs, both_keys))
    return (compounds + details)[:limit]


def blank(snap: Snap, sig: Signals, limit: int) -> list[Fact]:
    layout = snap.layout
    columns = [col for col in sig.columns if col not in (layout.name, layout.id_col)]
    years = _years(snap, sig)
    rows_found: list[Fact] = []
    counts: list[Fact] = []
    for col in columns:
        for year in years:
            table = snap.tables[year]
            names = table.column(layout.name)
            empty = [row for row, value in enumerate(table.column(col)) if not value]
            counts.append(fact(f"{len(empty)} of {len(names)} rows of the {year} snapshot have an empty {col} cell.",
                               f"{year} empty {col}", len(empty), (_ref(snap, year, None),), (str(len(empty)),)))
            for row in empty:
                name = names[row]
                listed = [y for y in snap.years if snap.row_of(y, name) is not None]
                absent = [y for y in snap.years if y not in listed]
                id_val = table.cell(row, layout.id_col) if layout.id_col else ""
                ident = f" ({layout.id_col} {id_val})" if layout.id_col else ""
                row_keys = (name, *(str(y) for y in absent[:2]), *([id_val] if id_val else []))
                rows_found.append(fact(
                    f"{name}{ident} has an empty {col} cell in the {year} snapshot (a blank is not zero); it appears "
                    f"in the snapshots of {', '.join(map(str, listed))}"
                    f"{' and not in ' + ', '.join(map(str, absent)) if absent else ''}.",
                    f"{name} empty {col}", name, (_ref(snap, year, row, col),), row_keys))
    return (rows_found + counts)[:limit]


def serial_to_date(epoch: date, number: Decimal) -> date | None:
    """Add `number` whole days to `epoch`; None when `number` is fractional or falls outside the calendar date range."""
    if not is_whole(number):
        return None
    try:
        return epoch + timedelta(days=int(number))
    except (OverflowError, ValueError):
        return None


def serial_date(snap: Snap, sig: Signals, limit: int) -> list[Fact]:
    from genai_skopje.snapshots.read import parse_num
    epoch = snap.conv.epoch
    if epoch is None:
        return []
    layout = snap.layout
    pool = [col for col in (sig.columns or layout.header) if col in layout.numeric and col != layout.id_col]
    found: list[Fact] = []
    doc = snap.conv.epoch_ref
    doc_ref = (RowRef(doc[0], doc[1], "line"),) if doc else ()
    hits: list[tuple[Decimal, str]] = []
    for number in sig.numbers:
        if serial_to_date(epoch, number) is None:
            continue
        for col in pool:
            if any(parse_num(v) == number for t in snap.tables.values() for v in t.column(col)):
                hits.append((number, col))
                break
    for number, col in hits:
        when = serial_to_date(epoch, number)
        if when is None:
            continue
        iso = when.isoformat()
        found.append(fact(f"The number {int(number)} read as a serial date is {iso} "
                          f"({when.day} {when.strftime('%B %Y')}): the epoch {epoch.isoformat()} plus {int(number)} days.",
                          f"serial date {int(number)}", iso, doc_ref, (iso,)))
    for number, col in hits[:1]:
        for year in snap.years:
            values = sorted({v for v in snap.tables[year].column(col) if parse_num(v) is not None},
                            key=lambda v: parse_num(v))[:MAX_DISTINCT]
            pairs: list[str] = []
            dates: list[str] = []
            for v in values:
                num = parse_num(v)
                when = None if num is None else serial_to_date(epoch, num)
                if when is not None:
                    iso = when.isoformat()
                    pairs.append(f"{v} = {iso}")
                    dates.append(iso)
            if not pairs:
                continue
            body = ", ".join(pairs)
            found.append(fact(f"In the {year} snapshot the {col} column holds these distinct values, as serial dates: "
                              f"{body}.", f"{year} {col} dates", body,
                              (_ref(snap, year, None),), tuple(dates[:4])))
    return found[:limit]


def geometry(snap: Snap, limit: int) -> list[Fact]:
    ordered = sorted(snap.geos, key=lambda info: (info.year is None, info.year or 0))
    found: list[Fact] = []
    if len(ordered) >= 2:
        parts = [
            f"{info.year if info.year else f'file {idx}'} has {info.features} features "
            f"({info.geometries} with non-null geometry, crs {'present' if info.has_crs else 'absent'})"
            for idx, info in enumerate(ordered, start=1)
        ]
        summary_keys = (*(str(info.features) for info in ordered), *(str(info.geometries) for info in ordered))
        found.append(fact(f"GeoJSON files: {'; '.join(parts)}.", "geojson geometry summary",
                          len(ordered), tuple(RowRef(info.source_id) for info in ordered[:6]), summary_keys))
    for info in ordered:
        year = f"{info.year} " if info.year else ""
        found.append(fact(f"The {year}GeoJSON file has {info.features} features, of which {info.geometries} have a "
                          f"non-null geometry; a crs member is {'present' if info.has_crs else 'absent'}.",
                          f"{year}geojson geometry", info.features, (RowRef(info.source_id),),
                          (str(info.features), str(info.geometries))))
    return found[:limit]


def unit_fact(header: str, numeric_headers: Sequence[str], refs: tuple[RowRef, ...] = ()) -> Fact:
    """What a header holds about units, computed from its text: the unit-like tokens (a known measurement unit, a token of
    letters and digits, a token with a "/"), its rate denominator if it has one, and the denominators the other numeric
    headers of the table have. "No unit-like token" is the result only when the header holds none."""
    shown = header or "(empty)"
    tokens, rates = unit_tokens(header), denominators(header)
    if tokens:
        rate = f"the rate denominator {', '.join(rates)}" if rates else 'no rate denominator (no "/")'
        text = f'The header "{shown}" holds the unit-like token {", ".join(tokens)} and has {rate}'
        keys = (*tokens[:2], *(rates[:1] if rates else ("no rate denominator",)), "unit")
    else:
        text = f'The header "{shown}" holds no unit-like token (no measurement unit, no letters-and-digits token, no "/")'
        keys = ("no unit-like token",)
    others = sorted({item for other in numeric_headers if other != header for item in denominators(other)})
    if others:
        text += f"; the other numeric headers of the table have the denominators {', '.join(others)}"
    return fact(text + ".", f"unit tokens of {shown}", ", ".join(tokens) or "none", refs, keys=keys)


def units(snap: Snap, sig: Signals, limit: int) -> list[Fact]:
    layout = snap.layout
    columns = [col for col in sig.columns if col not in (layout.name, layout.id_col)]
    if sig.area_words and layout.area and layout.area not in columns:
        columns.append(layout.area)
    numeric = [col for col in layout.header if col in layout.numeric]
    years = _years(snap, sig)[:3]
    return [unit_fact(col, numeric, tuple(_ref(snap, year, None, col) for year in years)) for col in columns][:limit]
