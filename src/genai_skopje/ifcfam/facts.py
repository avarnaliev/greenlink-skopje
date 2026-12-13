"""Deterministic fact builders for the IFC family (K11, 1.12.2026).

Each function computes facts from an IfcModel, an optional requirements Book, parsed Rules and Mentions, and returns
Fact objects with RowRef locators. A sentence says what was computed, in the form "<what> of <whom>: <value> <unit>;
...", with its own short words. A conclusion (surplus, touch, same text, equal) stands only when the code computed it
from the numbers of the same fact; the reading of a fact is left to the model. Nothing here knows any id, name, value,
or wording of a particular model or workbook.
"""

import re
from collections import Counter
from collections.abc import Sequence
from itertools import combinations

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.ifcfam.book import Book, Requirement, norm_name
from genai_skopje.ifcfam.entities import Mentions, Rules
from genai_skopje.ifcfam.geometry import bounding_rectangle, polygons_distance, union_area
from genai_skopje.ifcfam.model import IfcModel, Space, entity_name

_STANDARD_CATEGORY = ("Pset_SpaceCommon", "Category")
_TOUCH_EPS_M = 1e-6
_PLACEMENT_EPS_M = 0.005
_NAME_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_MAX_ENERGY_HITS = 8
_MAX_KEYS = 4


def _ref_ifc(eid: int | None, field: str = "") -> RowRef:
    return RowRef("ifc", eid, field)


def _ref_book(sheet: str, row: int) -> RowRef:
    return RowRef("book", row, sheet)


def _fact(topic: str, name: str, sentence: str, value=None, unit: str = "",
          refs: tuple[RowRef, ...] = (), note: str = "", keys: Sequence[str] = ()) -> Fact:
    """A fact. `keys` are the values an answer to the part needs, each cut from the same text as the sentence: empty
    ones and repeats are dropped, and no more than four stay."""
    return Fact(topic, name, value, unit, refs, note, sentence, tuple(dict.fromkeys(k for k in keys if k))[:_MAX_KEYS])


def _key(value: object) -> str:
    """A recorded value as the sentence writes it inside quotes; "" for no value."""
    return "" if value is None else str(value)


def _fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _signed(value: float, decimals: int) -> str:
    """A number with its sign: "+0.10", "-2.50" ("+0.00" when it rounds to zero)."""
    rounded = round(value, decimals)
    return f"{(rounded if rounded != 0 else 0.0):+.{decimals}f}"


def _unsigned(signed: str) -> str:
    """A signed number without its sign: "+13.40" -> "13.40", for an answer that writes the value alone."""
    return signed.lstrip("+-")


def _named_type(words: str, types: Sequence[str]) -> str | None:
    """The first of the entity `types` that the lower-case `words` name: by its whole name ("ifcroof") or by the name
    without "Ifc" ("roof", "roofs")."""
    tokens = set(re.findall(r"[a-z0-9]+", words))
    for etype in types:
        name = entity_name(etype).lower()
        base = name[3:] if name.startswith("ifc") else name
        if tokens & {name, name + "s", base, base + "s"}:
            return etype
    return None


def _quoted(value: object) -> str:
    return "no value" if value is None else f"\"{value}\""


def _space_label(space: Space) -> str:
    return f"space {space.name} ({space.long_name})" if space.long_name else f"space {space.name}"


def _footprint_area_m2(model: IfcModel, space: Space) -> float | None:
    if not space.footprint:
        return None
    lf = model.length_factor()
    return union_area(space.footprint) * lf * lf


def _bbox_area_m2(model: IfcModel, space: Space) -> float | None:
    if not space.points:
        return None
    lf = model.length_factor()
    pts = [(x * lf, y * lf) for x, y, _ in space.points]
    x0, y0, x1, y1 = bounding_rectangle(pts)
    return (x1 - x0) * (y1 - y0)


def _area_prop_value(space: Space, rules: Rules) -> tuple[str, str, object, str]:
    """Return (pset, prop_name, raw_value, ifc_type) for the configured area label property, or empty strings."""
    if rules.area is None:
        return "", "", None, ""
    pset, prop = rules.area
    raw = space.prop(pset, prop)
    ifc_type = space.types.get(pset, {}).get(prop, "")
    return pset, prop, raw, ifc_type


def _is_bool_prop(model: IfcModel, pset: str, prop: str) -> bool:
    seen = 0
    for space in model.spaces.values():
        if prop in space.psets.get(pset, {}):
            seen += 1
            if space.types.get(pset, {}).get(prop) == "IfcBoolean":
                return True
            val = space.prop(pset, prop)
            if val not in ("T", "F", True, False, None):
                return False
    return seen > 0


def _boolean_space_props(model: IfcModel) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for space in model.spaces.values():
        for pset, props in space.psets.items():
            for prop in props:
                key = (pset, prop)
                if key not in seen:
                    seen.add(key)
                    if _is_bool_prop(model, pset, prop):
                        found.append(key)
    return found


def _all_requirements(model: IfcModel, book: Book) -> list[Requirement]:
    names = [name for _, name in model.property_names]
    return book.requirements(names)


def _best_requirement(reqs: Sequence[Requirement], target_norm: str) -> list[Requirement]:
    """Matching requirements for `target_norm`, preferring rows that carry structured fields (more fields first)."""
    matched = [r for r in reqs if norm_name(r.name) == target_norm]
    matched.sort(key=lambda r: (-len(r.fields), r.row))
    return matched




def _no_geometry_fact(topic: str, space: Space, what: str) -> Fact | None:
    """A fact that says why a space has no computed Body: a limit it went over (faces, work of the space, work of the
    model) and the Body items the reader does not compute. None when the space has faces, or has neither reason."""
    if space.faces:
        return None
    ref = (_ref_ifc(space.eid, "Body"),)
    who = _space_label(space)
    unsupported = f"{', '.join(space.unsupported)} — not computed by this reader"
    reasons = {"faces": f"more than {space.over_limit} faces",
               "work": f"reading its geometry took more than {space.over_limit} steps",
               "model work": "the geometry budget of the model was used up"}
    if space.not_computed:
        sentence = f"Body of {who}: {reasons[space.not_computed]} — not computed"
        if space.unsupported:
            sentence += f"; also {', '.join(space.unsupported)}, not computed by this reader"
        sentence += f"; no {what}"
    elif space.unsupported:
        sentence = f"Body of {who}: {unsupported}; no {what}"
    else:
        return None
    return _fact(topic, f"body of {space.name} not computed", sentence, None, "", ref, sentence)


# ---------------------------------------------------------------- 1. footprint

def footprint_facts(model: IfcModel, mentions: Mentions, rules: Rules) -> list[Fact]:
    """Rate x footprint against a budget, the bounding rectangle against the footprint, and the area label."""
    facts: list[Fact] = []
    d = rules.decimals
    for eid in mentions.spaces[:3]:
        space = model.spaces.get(eid)
        if space is None:
            continue
        fp = _footprint_area_m2(model, space)
        bb = _bbox_area_m2(model, space)
        ref = (_ref_ifc(space.eid, "Body"),)
        who = _space_label(space)
        missing = _no_geometry_fact("plan_geometry", space, "footprint or Z values")
        if missing is not None:
            facts.append(missing)
            continue

        # Rate x footprint, with the budget when one is mentioned.
        if fp is not None and mentions.rate is not None:
            charge = fp * mentions.rate
            cur = mentions.currency or ""
            rate_str = f"{cur}{mentions.rate:g}"
            charge_str = f"{cur}{_fmt(charge, d)}"
            keys = (charge_str, _fmt(fp, d))
            sentence = (f"Charge at {rate_str} per m² for {who}: footprint {_fmt(fp, d)} m² × {rate_str} = "
                        f"{charge_str}")
            if mentions.budget is not None:
                diff = mentions.budget - charge
                word = "surplus" if diff >= 0 else "shortfall"
                diff_str = f"{cur}{_fmt(abs(diff), d)}"
                sentence += f"; budget {cur}{mentions.budget:g}: {word} {diff_str}"
                keys += (diff_str,)
            facts.append(_fact("plan_geometry", f"charge at rate for {space.name}", sentence, round(charge, d),
                               cur or "currency", ref, keys=keys))

        # Bounding rectangle against the footprint.
        if fp is not None and bb is not None and fp > 0:
            over_pct = (bb - fp) / fp * 100.0
            pct_str = f"{_fmt(over_pct, d)}%"
            sentence = (f"Bounding rectangle (world X/Y) of {who}: {_fmt(bb, d)} m²; footprint {_fmt(fp, d)} m²; "
                        f"rectangle minus footprint {_fmt(bb - fp, d)} m² = {pct_str} of the footprint")
            facts.append(_fact("plan_geometry", f"bounding rectangle area of {space.name}", sentence,
                               round(over_pct, d), "%", ref, keys=(pct_str, _fmt(bb, d), _fmt(fp, d))))

        # Footprint against the recorded area label.
        pset, prop, raw, ifc_type = _area_prop_value(space, rules)
        if fp is not None and raw is not None:
            parsed = rules.valid_label(raw)
            if parsed is not None:
                label = f"{_fmt(parsed, d)} m², footprint minus label {_signed(fp - parsed, d)} m²"
            else:
                label = f"not a valid {rules.mark_text()} number"
            sentence = f"Footprint of {who}: {_fmt(fp, d)} m²; area label {pset}.{prop} = \"{raw}\": {label}"
            facts.append(_fact("plan_geometry", f"footprint area and area label of {space.name}", sentence,
                               round(fp, d), "m2", ref, keys=(_fmt(fp, d), _key(raw))))
        elif fp is not None:
            facts.append(_fact("plan_geometry", f"footprint area and area label of {space.name}",
                               f"Footprint of {who}: {_fmt(fp, d)} m².", round(fp, d), "m2", ref,
                               keys=(_fmt(fp, d),)))
    return facts


# ---------------------------------------------------------------- 1b. plan geometry: the gap of two spaces

def separation_facts(model: IfcModel, mentions: Mentions, rules: Rules) -> list[Fact]:
    """The shortest planar gap between the footprints of two spaces, in metres, and whether it is within the limit."""
    facts: list[Fact] = []
    d = rules.decimals
    lf = model.length_factor()
    pairs = list(combinations(mentions.spaces[:3], 2))[:2]
    for eid_a, eid_b in pairs:
        sa, sb = model.spaces.get(eid_a), model.spaces.get(eid_b)
        if sa is None or sb is None:
            continue
        missing = [fact for sp in (sa, sb) if (fact := _no_geometry_fact("plan_geometry", sp, "footprint or Z values"))]
        if missing:
            facts.extend(missing)
            continue
        if not sa.footprint or not sb.footprint:
            continue
        dist_m = polygons_distance(sa.footprint, sb.footprint) * lf
        touch_text = "footprints touch or overlap" if dist_m <= _TOUCH_EPS_M else "footprints do not touch"
        refs = (_ref_ifc(sa.eid, "Body"), _ref_ifc(sb.eid, "Body"))
        dist_str = _fmt(dist_m, d)
        sentence = (f"Separation of spaces {sa.name} and {sb.name} (footprints in plan): {dist_str} m; "
                    f"{touch_text}.")
        facts.append(_fact("plan_geometry", f"separation of {sa.name} and {sb.name}", sentence, round(dist_m, d), "m",
                           refs, keys=(dist_str,)))
    return facts


# ---------------------------------------------------------------- 3. vertical

def vertical_facts(model: IfcModel, mentions: Mentions, rules: Rules) -> list[Fact]:
    """Storey elevations, a storey's elevation against the world Z of its placement, and the Z range of a space."""
    facts: list[Fact] = []
    d = rules.decimals
    lf = model.length_factor()
    unit_text = model.units["LENGTHUNIT"].text if "LENGTHUNIT" in model.units else "model units"

    # Two storeys: the declared elevations and their difference in metres.
    if len(mentions.storeys) >= 2:
        st_a = model.storeys.get(mentions.storeys[0])
        st_b = model.storeys.get(mentions.storeys[1])
        if st_a is not None and st_b is not None and st_a.elevation is not None and st_b.elevation is not None:
            ea_m, eb_m = st_a.elevation * lf, st_b.elevation * lf
            refs = (_ref_ifc(st_a.eid, "Elevation"), _ref_ifc(st_b.eid, "Elevation"))
            gap_str = _signed(eb_m - ea_m, d)
            sentence = (f"Declared elevation of {st_a.name}: {st_a.elevation:g} {unit_text} = {_fmt(ea_m, d)} m; "
                        f"of {st_b.name}: {st_b.elevation:g} {unit_text} = {_fmt(eb_m, d)} m; "
                        f"{st_b.name} minus {st_a.name}: {gap_str} m.")
            facts.append(_fact("vertical", f"elevation difference {st_a.name} to {st_b.name}", sentence,
                               round(abs(eb_m - ea_m), d), "m", refs,
                               keys=(_unsigned(gap_str), gap_str)))

    # A storey: the declared elevation against the world Z of its placement and of its parent's.
    for st_eid in mentions.storeys[:2]:
        st = model.storeys.get(st_eid)
        if st is None or st.elevation is None or st.world_z is None:
            continue
        elev_m, wz_m = st.elevation * lf, st.world_z * lf
        refs_list = [_ref_ifc(st.eid, "Elevation")]
        site_eids = model.step.of_type("IFCSITE")
        if site_eids:
            refs_list.append(_ref_ifc(site_eids[0], "ObjectPlacement"))
        shift_str = _signed(wz_m - elev_m, d)
        sentence = (f"Storey {st.name}: declared elevation {_fmt(elev_m, d)} m; world Z of its placement "
                    f"{_fmt(wz_m, d)} m")
        parent_m = st.parent_z * lf if st.parent_z is not None else None
        if parent_m is not None:
            sentence += f"; world Z of the parent placement {_fmt(parent_m, d)} m"
        sentence += f"; world Z minus declared elevation {shift_str} m"
        if parent_m is not None and abs(wz_m - (parent_m + elev_m)) <= _PLACEMENT_EPS_M:
            sentence += "; world Z equals parent Z plus declared elevation"
        facts.append(_fact("vertical", f"storey elevation and world placement of {st.name}", sentence,
                           round(wz_m - elev_m, d), "m", tuple(refs_list),
                           keys=(_fmt(wz_m, d), _fmt(elev_m, d), _unsigned(shift_str), shift_str)))

    # The Z range of a space body.
    for sp_eid in mentions.spaces[:2]:
        space = model.spaces.get(sp_eid)
        if space is None:
            continue
        missing = _no_geometry_fact("vertical", space, "footprint or Z values")
        if missing is not None:
            facts.append(missing)
            continue
        if not space.points:
            continue
        zs = [z * lf for _, _, z in space.points]
        z_min, z_max = min(zs), max(zs)
        range_keys = (_fmt(z_min, d), _fmt(z_max, d), _fmt(z_max - z_min, d))
        sentence = (f"Z range of {_space_label(space)} body (world): min {range_keys[0]} m, max {range_keys[1]} m, "
                    f"height {range_keys[2]} m")
        storey = model.storeys.get(space.storey) if space.storey is not None else None
        if storey is not None and storey.world_z is not None:
            sentence += f"; min minus its storey's world Z {_signed(z_min - storey.world_z * lf, d)} m"
        facts.append(_fact("vertical", f"z range of {space.name}", sentence, round(z_max - z_min, d), "m",
                           (_ref_ifc(space.eid, "Body"),), keys=range_keys))
    return facts


# ---------------------------------------------------------------- 4. storey_areas

def storey_area_facts(model: IfcModel, mentions: Mentions, rules: Rules, max_list: int = 12) -> list[Fact]:
    """The valid area labels of the spaces aggregated by a storey, their sum, and the invalid entries."""
    facts: list[Fact] = []
    if rules.area is None:
        return facts
    pset, prop = rules.area
    d = rules.decimals
    targets = mentions.storeys[:2] if mentions.storeys else ()
    for st_eid in targets:
        st = model.storeys.get(st_eid)
        if st is None:
            continue
        spaces = [model.spaces[eid] for eid in st.children if eid in model.spaces]
        valid_sum = 0.0
        valid_count = 0
        invalid: list[tuple[str, object, int]] = []
        for sp in spaces:
            raw = sp.prop(pset, prop)
            val = rules.valid_label(raw)
            if val is not None:
                valid_sum += val
                valid_count += 1
            else:
                invalid.append((sp.name, raw, sp.eid))
        refs = tuple([_ref_ifc(st.eid, "IfcRelAggregates")] +
                     [_ref_ifc(eid, prop) for _, _, eid in invalid[:4]])
        sum_str = _fmt(valid_sum, d)
        sentence = (f"Area labels {pset}.{prop} of the {len(spaces)} spaces under storey {st.name}: {valid_count} "
                    f"valid ({rules.mark_text()}), sum {sum_str} m²; ")
        if invalid:
            shown = ", ".join(f"space {name} ({_quoted(raw)})" for name, raw, _ in invalid[:max_list])
            more = f" (+{len(invalid) - max_list} more)" if len(invalid) > max_list else ""
            sentence += f"{len(invalid)} invalid: {shown}{more}"
        else:
            sentence += "0 invalid"
        keys = (sum_str, str(len(invalid)), *(name for name, _, _ in invalid[:2]))
        facts.append(_fact("storey_areas", f"labelled area sum of {st.name}", sentence, round(valid_sum, d), "m2", refs,
                           keys=keys))
    return facts


# ---------------------------------------------------------------- 5. flat_spaces

def _name_prefix(flat: str, members: Sequence[Space], separators: Sequence[str]) -> str | None:
    """The label and the separator most members use right after the label in their name, None when no member's name
    starts with the label and a separator."""
    best: tuple[int, str] | None = None
    for sep in separators:
        count = sum(1 for sp in members if sp.name.startswith(flat + sep))
        if count and (best is None or count > best[0]):
            best = (count, flat + sep)
    return best[1] if best else None


def flat_space_facts(model: IfcModel, mentions: Mentions, rules: Rules, cfg: AnsweringSettings) -> list[Fact]:
    """The spaces of a flat label, the names without its prefix, and the area-label sums with and without a category."""
    facts: list[Fact] = []
    if rules.flat is None or not mentions.flats:
        return facts
    f_pset, f_prop = rules.flat
    a_pset, a_prop = rules.area if rules.area else ("", "")
    cat_pset, cat_prop = _STANDARD_CATEGORY
    d = rules.decimals

    for flat in mentions.flats[:2]:
        members = sorted(
            [sp for sp in model.spaces.values() if str(sp.prop(f_pset, f_prop) or "").strip() == flat],
            key=lambda s: s.name,
        )
        if not members:
            facts.append(_fact("flat_spaces", f"members of flat label {flat}",
                               f"No spaces have {f_pset}.{f_prop} = \"{flat}\".", 0, "count"))
            continue
        refs = tuple(_ref_ifc(sp.eid, f_prop) for sp in members[:6])
        prefix = _name_prefix(flat, members, cfg.ifc_name_separators)
        all_names = ", ".join(sp.name for sp in members)
        member_sentence = f"Spaces with {f_pset}.{f_prop} = \"{flat}\" ({len(members)}): {all_names}"
        if prefix is not None:
            missed = ", ".join(sp.name for sp in members if not sp.name.startswith(prefix)) or "none"
            member_sentence += f"; names without the prefix \"{prefix}\": {missed}"
        facts.append(_fact("flat_spaces", f"members of flat label {flat}", member_sentence, len(members), "count", refs,
                           keys=tuple(sp.name for sp in members[:4])))

        if a_pset and a_prop:
            unfilt_vals = [(sp, rules.valid_label(sp.prop(a_pset, a_prop))) for sp in members]
            unfilt_sum = sum(v for _, v in unfilt_vals if v is not None)
            if mentions.categories:
                wanted_cat = mentions.categories[0]
                filt = [(sp, v) for sp, v in unfilt_vals if sp.prop(cat_pset, cat_prop) == wanted_cat]
                excluded = [(sp, v) for sp, v in unfilt_vals if sp.prop(cat_pset, cat_prop) != wanted_cat]
                filt_sum = sum(v for _, v in filt if v is not None)
                filt_str, unfilt_str = _fmt(filt_sum, d), _fmt(unfilt_sum, d)
                filt_desc = ", ".join(f"space {sp.name} ({_fmt(v, d)} m²)" if v is not None
                                      else f"space {sp.name} (no valid label)" for sp, v in filt)
                excl_desc = ", ".join(
                    f"space {sp.name} ({sp.long_name or 'unnamed'}, \"{sp.prop(cat_pset, cat_prop)}\""
                    + (f", {_fmt(v, d)} m²)" if v is not None else ")")
                    for sp, v in excluded
                ) or "none"
                sum_sentence = (f"Area-label sum for {f_pset}.{f_prop} = \"{flat}\" and {cat_pset}.{cat_prop} = "
                                f"\"{wanted_cat}\": {filt_str} m² over {len(filt)} spaces ({filt_desc}); "
                                f"spaces with that flat label and another category: {excl_desc}; sum over all "
                                f"{len(members)} spaces with that flat label: {unfilt_str} m²")
                facts.append(_fact("flat_spaces", f"filtered area sum of flat label {flat}", sum_sentence,
                                   round(filt_sum, d), "m2", refs, keys=(filt_str, unfilt_str)))
            else:
                unfilt_str = _fmt(unfilt_sum, d)
                detail = ", ".join(f"{sp.name} (\"{sp.prop(a_pset, a_prop)}\")" for sp, _ in unfilt_vals)
                facts.append(_fact("flat_spaces", f"area sum of flat label {flat}",
                                   f"Area-label sum for {f_pset}.{f_prop} = \"{flat}\": {unfilt_str} m² over "
                                   f"{len(members)} spaces ({detail})",
                                   round(unfilt_sum, d), "m2", refs, keys=(unfilt_str,)))
    return facts


# ---------------------------------------------------------------- 6. inventory

def inventory_facts(model: IfcModel, mentions: Mentions, rules: Rules, cfg: AnsweringSettings) -> list[Fact]:
    """Counts of spaces, flat-label values, categories, storeys with spaces, and what storeys contain by type."""
    facts: list[Fact] = []
    total_spaces = len(model.spaces)
    sample_refs = tuple(_ref_ifc(sp.eid) for sp in list(model.spaces.values())[:3])

    # 6a. Space count and the distinct non-empty flat labels other than the placeholder.
    if rules.flat is not None:
        f_pset, f_prop = rules.flat
        raw_vals = [str(sp.prop(f_pset, f_prop) or "").strip() for sp in model.spaces.values()]
        known = {v.casefold(): v for v in cfg.ifc_placeholder_values}
        named = {v.strip().casefold() for v in mentions.quoted if v.strip().casefold() in known}
        present = {v.casefold() for v in raw_vals if v.casefold() in known}
        placeholders = named or present
        distinct = sorted({v for v in raw_vals if v and v.casefold() not in placeholders})
        ph_count = sum(1 for v in raw_vals if v.casefold() in placeholders)
        blank_count = sum(1 for v in raw_vals if not v)
        if placeholders:
            ph_shown = "/".join(sorted(known[v] for v in placeholders))
            sentence = (f"IfcSpace entities: {total_spaces}; distinct non-empty values of {f_pset}.{f_prop} other "
                        f"than \"{ph_shown}\": {len(distinct)}; spaces with \"{ph_shown}\": {ph_count}; spaces "
                        f"with no value: {blank_count}")
        else:
            sentence = (f"IfcSpace entities: {total_spaces}; distinct non-empty values of {f_pset}.{f_prop}: "
                        f"{len(distinct)}; spaces with no value: {blank_count}")
        facts.append(_fact("inventory", "space count and distinct flat label count", sentence, len(distinct), "count",
                           sample_refs, keys=(str(total_spaces), str(len(distinct)))))

    # 6b. The spaces by the standard category.
    cat_pset, cat_prop = _STANDARD_CATEGORY
    cat_counts = Counter(str(sp.prop(cat_pset, cat_prop) or "(missing)") for sp in model.spaces.values())
    if cat_counts:
        breakdown = "; ".join(f"{cat}: {cnt}" for cat, cnt in cat_counts.most_common())
        cat_sentence = f"IfcSpace entities by {cat_pset}.{cat_prop} ({total_spaces} total): {breakdown}"
        top_counts = tuple(str(cnt) for _, cnt in cat_counts.most_common(3))
        facts.append(_fact("inventory", "space count by category", cat_sentence, total_spaces, "count", sample_refs,
                           keys=(str(total_spaces), *top_counts)))

    # 6c. The storeys with and without aggregated spaces, and what the mentioned ones contain by type.
    ordered = model.ordered_storeys()
    with_spaces = [st for st in ordered if st.children]
    without_spaces = [st for st in ordered if not st.children]
    storey_refs = list(_ref_ifc(st.eid) for st in ordered[:6])
    with_desc = ", ".join(f"{st.name} ({len(st.children)})" for st in with_spaces) or "none"
    without_desc = ", ".join(st.name for st in without_spaces) or "none"
    target_storeys = [model.storeys[eid] for eid in mentions.storeys if eid in model.storeys] or without_spaces[:2]
    st_sentence = (f"IfcBuildingStorey entities: {len(ordered)}; with IfcSpace by IfcRelAggregates: "
                   f"{len(with_spaces)} ({with_desc}); without: {len(without_spaces)} ({without_desc})")
    keys = [str(len(with_spaces))]
    for st in target_storeys[:2]:
        shown = st.contained.most_common(5)
        named = _named_type(mentions.words, list(st.contained)) if st is target_storeys[0] else None
        if named is not None and named not in dict(shown):
            shown.append((named, st.contained[named]))
        by_type = ", ".join(f"{entity_name(et)}: {cnt}" for et, cnt in shown)
        total = sum(st.contained.values())
        st_sentence += (f". Storey {st.name}: {len(st.children)} spaces aggregated; {total} "
                        f"elements contained by IfcRelContainedInSpatialStructure"
                        + (f" ({by_type})" if by_type else ""))
        if st is target_storeys[0]:
            keys.append(str(total if named is None else st.contained[named]))
    facts.append(_fact("inventory", "storeys with spaces and contained elements", st_sentence, len(with_spaces),
                       "count", tuple(storey_refs), keys=keys))
    return facts


# ---------------------------------------------------------------- 7. flags

def _boolean_state(space: Space, pset: str, prop: str) -> bool | None:
    value = space.prop(pset, prop)
    if value in ("T", True):
        return True
    return False if value in ("F", False) else None


def _space_head(space: Space) -> str:
    return f"Space {space.name} ({space.long_name}): " if space.long_name else f"Space {space.name}: "


def flag_facts(model: IfcModel, mentions: Mentions, rules: Rules, cfg: AnsweringSettings) -> list[Fact]:
    """The category against a property, a value looked up on a space, and the boolean properties of the spaces."""
    facts: list[Fact] = []
    unset = {value.casefold() for value in cfg.ifc_unset_values}

    # 7a. A space: the standard category against a mentioned property, and a quoted value.
    for eid in mentions.spaces[:2]:
        sp = model.spaces.get(eid)
        if sp is None:
            continue
        ref = (_ref_ifc(sp.eid),)

        cat_pset, cat_prop = _STANDARD_CATEGORY
        std_cat = sp.prop(cat_pset, cat_prop)
        for prop_name in mentions.props[:2]:
            found = sp.find(prop_name)
            if found is None:
                continue
            c_pset, c_val = found
            left, right = str(std_cat or ""), str(c_val or "")
            verdict = ("same text" if left == right else "same text ignoring case"
                       if left.casefold() == right.casefold() else "different text")
            sentence = (f"{_space_head(sp)}{cat_pset}.{cat_prop} = {_quoted(std_cat)}; {c_pset}.{prop_name} = "
                        f"{_quoted(c_val)}; {verdict}")
            facts.append(_fact("flags", f"category and custom property of {sp.name}", sentence, str(c_val), "", ref,
                               keys=(left, right)))

        for qval in mentions.quoted[:3]:
            matches = [
                (pset, pname, val)
                for pset, props in sp.psets.items()
                for pname, val in props.items()
                if str(val).casefold() == qval.casefold()
            ]
            for pset, pname, val in matches[:2]:
                holding = sum(1 for other in model.spaces.values()
                              if str(other.prop(pset, pname)).casefold() == str(val).casefold())
                sentence = (f"{_space_head(sp)}{pset}.{pname} = \"{val}\"; spaces with this value in {pset}.{pname}: "
                            f"{holding} of {len(model.spaces)}")
                if str(val).strip().casefold() in unset:
                    sentence += "; the value is in the configured list of values for an unset field"
                facts.append(_fact("flags", f"value of {pname} of {sp.name}", sentence, str(val), "", ref,
                                   keys=(str(val),)))

    # 7b. The boolean space properties over the whole inventory.
    sample_refs = tuple(_ref_ifc(sp.eid) for sp in list(model.spaces.values())[:3])
    for pset, prop in _boolean_space_props(model)[:3]:
        states = [_boolean_state(sp, pset, prop) for sp in model.spaces.values()]
        t_cnt, f_cnt = states.count(True), states.count(False)
        sentence = (f"Boolean {pset}.{prop} over {len(model.spaces)} spaces: true {t_cnt}, false {f_cnt}, not set "
                    f"{len(states) - t_cnt - f_cnt}")
        facts.append(_fact("flags", f"boolean property counts {prop}", sentence, t_cnt, "count", sample_refs,
                           keys=(str(t_cnt), str(f_cnt))))
    return facts


# ---------------------------------------------------------------- 8. requirements

def _name_difference(workbook: str, model: str) -> str:
    """Which characters make two names differ: the pairs at equal length, otherwise only that the lengths differ."""
    if len(workbook) != len(model):
        return "different lengths"
    pairs = [(a, b) for a, b in zip(workbook, model) if a != b]
    shown = "; ".join(f"\"{a}\" in the workbook where the model has \"{b}\"" for a, b in dict.fromkeys(pairs))
    return f"they differ at {len(pairs)} {'place' if len(pairs) == 1 else 'places'}: {shown}"


def requirement_facts(model: IfcModel, book: Book | None, mentions: Mentions, rules: Rules,
                      cfg: AnsweringSettings) -> list[Fact]:
    """The requirements workbook against the IFC export: names, required location and type, and the example value."""
    facts: list[Fact] = []
    if book is None:
        return facts
    reqs = _all_requirements(model, book)
    model_by_norm: dict[str, tuple[str, str]] = {}
    for pset, prop in model.property_names:
        model_by_norm.setdefault(norm_name(prop), (pset, prop))

    # 8a. Property names that the workbook and the model spell differently but that are equal when normalised.
    mismatches: list[tuple[Requirement, str, str]] = []
    seen_norm: set[str] = set()
    for req in reqs:
        key = norm_name(req.name)
        if key in seen_norm or key not in model_by_norm:
            continue
        m_pset, m_prop = model_by_norm[key]
        if req.name != m_prop:
            seen_norm.add(key)
            best = _best_requirement(reqs, key)[0]
            mismatches.append((best, m_pset, m_prop))

    space_psets = {pset for sp in model.spaces.values() for pset in sp.psets}
    mismatches.sort(key=lambda item: (0 if item[1] in space_psets else 1, item[0].row))

    for req, m_pset, m_prop in mismatches[:4]:
        refs = (_ref_book(req.sheet, req.row),)
        equal = "yes" if norm_name(req.name) == norm_name(m_prop) else "no"
        sentence = (f"Property name in workbook {req.sheet} row {req.row}: \"{req.name}\"; in model set {m_pset}: "
                    f"\"{m_prop}\"; {_name_difference(req.name, m_prop)}; equal after removing \"-\", \"_\", spaces "
                    f"and dots: {equal}")
        facts.append(_fact("requirements", f"property name in workbook and in model {m_prop}", sentence, m_prop, "",
                           refs, keys=(req.name, m_prop)))

    # 8b. The required location, reference and type against what the model holds.
    target_norms: list[str] = []
    if rules.area is not None:
        target_norms.append(norm_name(rules.area[1]))
    for prop in mentions.props:
        n = norm_name(prop)
        if n not in target_norms:
            target_norms.append(n)

    base_qty_opt = next((d for d in model.description
                         if any(word.casefold() in d.casefold() for word in cfg.ifc_quantity_option_words)), "")
    qty_spaces = sum(1 for sp in model.spaces.values() if sp.quantity_sets)

    for key in target_norms[:2]:
        matched = _best_requirement(reqs, key)
        if not matched or key not in model_by_norm:
            continue
        req = matched[0]
        m_pset, m_prop = model_by_norm[key]
        req_pset = req.field(*cfg.ifc_pset_headers)
        req_ref = req.field(*cfg.ifc_ref_headers)
        req_type = req.field(*cfg.ifc_type_headers)
        example = next(((head, value) for head, value in req.fields
                        if any(word in head.casefold() for word in cfg.ifc_example_headers)), None)
        if example is None and mentions.numbers:
            for head, val in req.fields:
                try:
                    num = float(val.replace(",", "."))
                except ValueError:
                    continue
                if any(abs(num - target) < 1e-6 for target in mentions.numbers):
                    example = (head, val)
                    break
        actual_types = sorted({sp.types.get(m_pset, {}).get(m_prop, "") for sp in model.spaces.values()
                               if m_prop in sp.psets.get(m_pset, {})} - {""})
        actual_type_str = ", ".join(actual_types) or "untyped"
        refs = (_ref_book(req.sheet, req.row), _ref_ifc(None, "header"))
        sentence = (f"Requirement for {req.name} (workbook {req.sheet} row {req.row}): property set \"{req_pset}\", "
                    f"IFC reference \"{req_ref}\", data type \"{req_type}\". In the model: {qty_spaces} of "
                    f"{len(model.spaces)} spaces have an IfcElementQuantity; {m_prop} is in property set "
                    f"\"{m_pset}\" as {actual_type_str}")
        if base_qty_opt:
            sentence += f"; file header: {base_qty_opt}"
        facts.append(_fact("requirements", f"required location and data type of {m_prop}", sentence, actual_type_str,
                           "", refs, keys=(req_type, actual_type_str)))

        # 8c. The workbook example against the value recorded on a mentioned space.
        if example is not None and mentions.spaces:
            sp = model.spaces.get(mentions.spaces[0])
            if sp is not None:
                raw = sp.prop(m_pset, m_prop)
                fp = _footprint_area_m2(model, sp)
                fp_note = f", footprint {_fmt(fp, rules.decimals)} m²" if fp is not None else ""
                ex_refs = (_ref_book(req.sheet, req.row), _ref_ifc(sp.eid, m_prop))
                ex_sentence = (f"Workbook {req.sheet} row {req.row}, column \"{example[0]}\": {example[1]}. Model: "
                               f"{_space_label(sp)} has {m_pset}.{m_prop} = {_quoted(raw)}{fp_note}.")
                facts.append(_fact("requirements", f"workbook example value and recorded value of {sp.name}",
                                   ex_sentence, str(raw), "", ex_refs, keys=(str(example[1]), _key(raw))))
    return facts


# ---------------------------------------------------------------- 9. model_info: schema and units

def schema_unit_facts(model: IfcModel, mentions: Mentions, rules: Rules) -> list[Fact]:
    """The IFC schema, the units of length and area with their factors, and the project's phase label."""
    facts: list[Fact] = []
    len_u = model.units.get("LENGTHUNIT")
    area_u = model.units.get("AREAUNIT")
    proj_ref = (_ref_ifc(model.project_eid) if model.project_eid is not None else _ref_ifc(None, "header"),)

    sentence = f"IFC schema: {model.schema}."
    sentence += f" Length unit: {len_u.text} ({len_u.factor:g} m)." if len_u else " Length unit: not declared."
    sentence += f" Area unit: {area_u.text} ({area_u.factor:g} m²)." if area_u else " Area unit: not declared."
    if len_u and area_u:
        sentence += (f" Area values need a factor of {area_u.factor:g}; lengths need a factor of {len_u.factor:g} to "
                     f"give metres.")
    facts.append(_fact("model_info", "file version and units of length and area", sentence, model.schema, "",
                       (_ref_ifc(None, "header"), *proj_ref),
                       keys=(model.schema, *(unit.text for unit in (len_u, area_u) if unit))))

    project = f"IfcProject {model.project_name}" if model.project_name else "IfcProject"
    phase = model.project_phase
    phase_sentence = f"{project}: Phase = \"{phase}\"" if phase else f"{project}: Phase is not set"
    facts.append(_fact("model_info", "project label", phase_sentence, phase or "(not set)", "", proj_ref,
                       keys=(phase or "",)))
    return facts


# ---------------------------------------------------------------- 10. model_info: energy terms

def _name_words(name: str) -> list[str]:
    """The lower-case words of a name: split at "_", "-", ".", spaces, digits and a change from lower to upper case."""
    return [word.lower() for word in _NAME_WORDS.findall(name)]


def _holds_term(name: str, terms: Sequence[Sequence[str]]) -> bool:
    words = _name_words(name)
    return any(words[at:at + len(term)] == list(term) for term in terms for at in range(len(words) - len(term) + 1))


def source_limit_facts(model: IfcModel, mentions: Mentions, rules: Rules, cfg: AnsweringSettings) -> list[Fact]:
    """Count the property names that hold one of the configured energy terms as whole words."""
    terms = [_name_words(term) for term in cfg.ifc_energy_terms]
    terms = [term for term in terms if term]
    energy_hits = [f"{pset}.{prop}" for pset, prop in model.property_names
                   if _holds_term(prop, terms) or _holds_term(pset, terms)]
    sample_psets = sorted({pset for sp in model.spaces.values() for pset in sp.psets})
    proj_ref = (_ref_ifc(model.project_eid) if model.project_eid is not None else _ref_ifc(None, "header"),)
    distinct = len({prop for _, prop in model.property_names})
    listed = f": {', '.join(energy_hits[:_MAX_ENERGY_HITS])}" if energy_hits else ""
    sentence = (f"Property names in the model: {distinct} distinct; names that hold one of the configured energy "
                f"terms: {len(energy_hits)}{listed}; property sets of spaces: {', '.join(sample_psets) or 'none'}")
    return [_fact("model_info", "energy data in property names", sentence, len(energy_hits), "count", proj_ref,
                  keys=(str(len(energy_hits)),))]
