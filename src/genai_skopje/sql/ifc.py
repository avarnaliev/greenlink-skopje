"""IFC building model (STEP ISO 10303-21) -> normalized SQLite tables materializer (Round 011).

Reuses the existing streaming standard-library parser in `genai_skopje.readers.ifc` (no external IFC libraries)
to materialize structured relational tables with explicit instance-vs-type distinction, counting-clarity table
titles, entity-level `#id` provenance locators, and configurable record caps.
"""

import sqlite3
from collections.abc import Iterator, Mapping, Sequence

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.ifc import (
    _ROOT_SCALAR_FIELDS,
    _IfcModel,
    _Ref,
    _Typed,
    _arg,
    _entity_name,
    _get_ent,
    _parse_ifc,
    _ref_list,
    _unwrap,
    _val_text,
    _visit_ref,
)
from genai_skopje.sql.store import (
    _BATCH_SIZE,
    _DEFAULT_INDEX_LARGE_MAX_COLS,
    _DEFAULT_INDEX_LARGE_ROWS,
    _DEFAULT_INDEX_MAX_COLS,
    _DEFAULT_INDEX_MIN_ROWS,
    _DEFAULT_KEY_EXACT_NAMES,
    _DEFAULT_KEY_PREFIXES,
    _DEFAULT_KEY_SUFFIXES,
    _DEFAULT_MAX_VALUE_BYTES,
    ColumnMeta,
    TableMeta,
    _create_auto_indexes,
    _quote,
    _truncate_text_bytes,
    _unique_name,
    _write_meta,
)

DEFAULT_IFC_MAX_ENTITIES = 200000
DEFAULT_IFC_MAX_PROPERTIES = 500000
DEFAULT_IFC_MAX_QUANTITIES = 500000
DEFAULT_IFC_MAX_RELATIONS = 500000

_LEGACY_TYPE_ENTITIES = frozenset({"IFCDOORSTYLE", "IFCWINDOWSTYLE"})
_LONG_NAME_ARG5 = frozenset({"IFCPROJECT", "IFCZONE"})
_LONG_NAME_ARG7 = frozenset({
    "IFCSITE", "IFCBUILDING", "IFCBUILDINGSTOREY", "IFCSPACE", "IFCSPATIALZONE",
    "IFCFACILITY", "IFCBRIDGE", "IFCROAD", "IFCRAILWAY", "IFCMARINEFACILITY", "IFCFACILITYPART",
})

_SI_PREFIX = {
    "EXA": "E", "PETA": "P", "TERA": "T", "GIGA": "G", "MEGA": "M", "KILO": "k", "HECTO": "h",
    "DECA": "da", "DECI": "d", "CENTI": "c", "MILLI": "m", "MICRO": "u", "NANO": "n", "PICO": "p",
    "FEMTO": "f", "ATTO": "a",
}
_SI_UNIT = {
    "METRE": "m", "SQUARE_METRE": "m2", "CUBIC_METRE": "m3", "GRAM": "g", "SECOND": "s",
    "KELVIN": "K", "DEGREE_CELSIUS": "degC", "RADIAN": "rad", "STERADIAN": "sr", "NEWTON": "N",
    "PASCAL": "Pa", "JOULE": "J", "WATT": "W", "AMPERE": "A", "VOLT": "V", "HERTZ": "Hz",
    "LUMEN": "lm", "LUX": "lx",
}
_MEASURE_UNIT_TYPE = {
    "IFCLENGTHMEASURE": "LENGTHUNIT",
    "IFCPOSITIVELENGTHMEASURE": "LENGTHUNIT",
    "IFCNONNEGATIVELENGTHMEASURE": "LENGTHUNIT",
    "IFCAREAMEASURE": "AREAUNIT",
    "IFCPOSITIVEAREAMEASURE": "AREAUNIT",
    "IFCNONNEGATIVEAREAMEASURE": "AREAUNIT",
    "IFCVOLUMEMEASURE": "VOLUMEUNIT",
    "IFCPOSITIVEVOLUMEMEASURE": "VOLUMEUNIT",
    "IFCNONNEGATIVEVOLUMEMEASURE": "VOLUMEUNIT",
    "IFCMASSMEASURE": "MASSUNIT",
    "IFCTIMEMEASURE": "TIMEUNIT",
    "IFCPLANEANGLEMEASURE": "PLANEANGLEUNIT",
    "IFCPOSITIVEPLANEANGLEMEASURE": "PLANEANGLEUNIT",
    "IFCTHERMODYNAMICTEMPERATUREMEASURE": "THERMODYNAMICTEMPERATUREUNIT",
    "IFCPRESSUREMEASURE": "PRESSUREUNIT",
    "IFCFORCEMEASURE": "FORCEUNIT",
    "IFCPOWERMEASURE": "POWERUNIT",
    "IFCENERGYMEASURE": "ENERGYUNIT",
}

_ENTITIES_COLS: tuple[tuple[str, str], ...] = (
    ("entity_id", "INTEGER"),
    ("ifc_type", "TEXT"),
    ("entity_kind", "TEXT"),
    ("global_id", "TEXT"),
    ("name", "TEXT"),
    ("long_name", "TEXT"),
    ("object_type", "TEXT"),
    ("storey_id", "INTEGER"),
    ("storey", "TEXT"),
    ("tag", "TEXT"),
    ("description", "TEXT"),
)
_PROPERTIES_COLS: tuple[tuple[str, str], ...] = (
    ("entity_id", "INTEGER"),
    ("pset_name", "TEXT"),
    ("prop_name", "TEXT"),
    ("value_text", "TEXT"),
    ("value_num", "REAL"),
    ("unit", "TEXT"),
)
_QUANTITIES_COLS: tuple[tuple[str, str], ...] = (
    ("entity_id", "INTEGER"),
    ("qset_name", "TEXT"),
    ("quantity_name", "TEXT"),
    ("quantity_kind", "TEXT"),
    ("value", "REAL"),
    ("unit", "TEXT"),
)
_RELATIONS_COLS: tuple[tuple[str, str], ...] = (
    ("rel_type", "TEXT"),
    ("parent_id", "INTEGER"),
    ("child_id", "INTEGER"),
    ("parent_type", "TEXT"),
    ("child_type", "TEXT"),
    ("parent_name", "TEXT"),
    ("child_name", "TEXT"),
)
_ONE_TO_MANY_RELS: dict[str, tuple[int, int]] = {
    "IFCRELCONTAINEDINSPATIALSTRUCTURE": (5, 4),
    "IFCRELAGGREGATES": (4, 5),
    "IFCRELNESTS": (4, 5),
    "IFCRELDEFINESBYTYPE": (5, 4),
}
_ONE_TO_ONE_RELS = frozenset({"IFCRELVOIDSELEMENT", "IFCRELFILLSELEMENT"})
_QUANTITY_SPECS: dict[str, tuple[str, str | None]] = {
    "IFCQUANTITYLENGTH": ("length", "LENGTHUNIT"),
    "IFCQUANTITYAREA": ("area", "AREAUNIT"),
    "IFCQUANTITYVOLUME": ("volume", "VOLUMEUNIT"),
    "IFCQUANTITYCOUNT": ("count", None),
    "IFCQUANTITYWEIGHT": ("weight", "MASSUNIT"),
    "IFCQUANTITYTIME": ("time", "TIMEUNIT"),
    "IFCQUANTITYNUMBER": ("number", None),
}


def _header_schema(model: _IfcModel) -> str:
    for kw, args in model.header:
        if kw == "FILE_SCHEMA" and (txt := _val_text(_arg(args, 0))):
            return txt
    return ""


def _numeric_val(val: object) -> float | None:
    raw = _unwrap(val)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return None


def _format_unit_pair(utype: str, uargs: tuple) -> tuple[str | None, str | None]:
    if utype == "IFCSIUNIT":
        unit_type = _val_text(_arg(uargs, 1))
        prefix = _val_text(_arg(uargs, 2))
        uname = _val_text(_arg(uargs, 3))
        if uname in _SI_UNIT and (prefix is None or prefix in _SI_PREFIX):
            label: str | None = f"{_SI_PREFIX[prefix] if prefix else ''}{_SI_UNIT[uname]}"
        else:
            label = f"{prefix} {uname}" if (prefix and uname) else (uname or prefix)
        return unit_type, label
    if utype == "IFCCONVERSIONBASEDUNIT":
        return _val_text(_arg(uargs, 1)), _val_text(_arg(uargs, 2))
    if utype == "IFCDERIVEDUNIT":
        unit_type = _val_text(_arg(uargs, 1))
        user_type = _val_text(_arg(uargs, 2))
        label = user_type or (unit_type if unit_type != "USERDEFINED" else None)
        return unit_type, label
    return None, None


def _format_unit_ref(entities: Mapping[int, tuple[str, tuple]], ref: object) -> str | None:
    if (uent := _get_ent(entities, ref)) is None:
        return None
    return _format_unit_pair(uent[0], uent[1])[1]


def _collect_units(entities: Mapping[int, tuple[str, tuple]]) -> dict[str, str]:
    unit_map: dict[str, str] = {}
    ordered_uassign: list[int] = []
    seen_ua: set[int] = set()
    for etype, args in entities.values():
        if etype == "IFCPROJECT" and isinstance(uref := _arg(args, 8), _Ref):
            if uref.eid not in seen_ua and (ua := entities.get(uref.eid)) is not None and ua[0] == "IFCUNITASSIGNMENT":
                ordered_uassign.append(uref.eid)
                seen_ua.add(uref.eid)
    for eid, (etype, _) in entities.items():
        if etype == "IFCUNITASSIGNMENT" and eid not in seen_ua:
            ordered_uassign.append(eid)
            seen_ua.add(eid)
    for ua_id in ordered_uassign:
        _, ua_args = entities[ua_id]
        for uref in _ref_list(_arg(ua_args, 0)):
            if (uent := _get_ent(entities, uref)) is None:
                continue
            unit_type, label = _format_unit_pair(uent[0], uent[1])
            if unit_type and label:
                unit_map.setdefault(unit_type, label)
    return unit_map


def _resolve_typed_unit(
    val: object,
    explicit_ref: object,
    entities: Mapping[int, tuple[str, tuple]],
    unit_map: Mapping[str, str],
) -> str | None:
    if (explicit := _format_unit_ref(entities, explicit_ref)) is not None:
        return explicit
    if isinstance(val, _Typed) and (utype := _MEASURE_UNIT_TYPE.get(val.kind)):
        return unit_map.get(utype)
    return None


def _is_type_entity(eid: int, etype: str, type_targets: set[int]) -> bool:
    return (
        eid in type_targets
        or etype.startswith("IFCTYPE")
        or (etype.startswith("IFC") and etype.endswith("TYPE"))
        or etype in _LEGACY_TYPE_ENTITIES
    )


def _iter_relation_edges(entities: Mapping[int, tuple[str, tuple]]) -> Iterator[tuple[str, int, int]]:
    for etype, args in entities.values():
        if etype in _ONE_TO_MANY_RELS:
            p_idx, c_idx = _ONE_TO_MANY_RELS[etype]
            if isinstance(pref := _arg(args, p_idx), _Ref):
                for cref in _ref_list(_arg(args, c_idx)):
                    yield etype, pref.eid, cref.eid
        elif etype in _ONE_TO_ONE_RELS:
            if isinstance(pref := _arg(args, 4), _Ref) and isinstance(cref := _arg(args, 5), _Ref):
                yield etype, pref.eid, cref.eid


def _collect_spatial_links(
    edges: Sequence[tuple[str, int, int]],
) -> tuple[dict[int, int], dict[int, int], dict[int, int], dict[int, int], set[int]]:
    containers: dict[int, int] = {}
    parents: dict[int, int] = {}
    filled_openings: dict[int, int] = {}
    voided_elements: dict[int, int] = {}
    type_targets: set[int] = set()
    for rel_type, parent_id, child_id in edges:
        if rel_type == "IFCRELCONTAINEDINSPATIALSTRUCTURE":
            containers[child_id] = parent_id
        elif rel_type in ("IFCRELAGGREGATES", "IFCRELNESTS"):
            parents[child_id] = parent_id
        elif rel_type == "IFCRELDEFINESBYTYPE":
            type_targets.add(parent_id)
        elif rel_type == "IFCRELVOIDSELEMENT":
            voided_elements[child_id] = parent_id
        else:
            filled_openings[child_id] = parent_id
    return containers, parents, filled_openings, voided_elements, type_targets


def _resolve_storey(
    eid: int,
    etype: str,
    entities: Mapping[int, tuple[str, tuple]],
    containers: Mapping[int, int],
    parents: Mapping[int, int],
    filled_openings: Mapping[int, int],
    voided_elements: Mapping[int, int],
    max_depth: int,
) -> tuple[int | None, str | None]:
    if etype == "IFCBUILDINGSTOREY":
        return None, None
    cur = eid
    visited = {eid}
    for _ in range(max_depth):
        nxt = containers.get(cur) or parents.get(cur) or filled_openings.get(cur) or voided_elements.get(cur)
        if nxt is None or nxt in visited:
            return None, None
        visited.add(nxt)
        ent = entities.get(nxt)
        if ent is None:
            return None, None
        if ent[0] == "IFCBUILDINGSTOREY":
            label = _entity_name(entities, nxt) or _val_text(_arg(ent[1], 7)) or f"#{nxt}"
            return nxt, label
        cur = nxt
    return None, None


def _clip_cell(val: object, max_value_bytes: int) -> object:
    if isinstance(val, str):
        return _truncate_text_bytes(val, max_value_bytes)
    return val


def _write_ifc_table(
    conn: sqlite3.Connection,
    raw_name: str,
    col_specs: Sequence[tuple[str, str]],
    rows: Sequence[tuple[object, ...]],
    used: set[str],
    *,
    locator_kind: str,
    member_path: str,
    default_sample_row: int,
    title: str,
    max_value_bytes: int,
    index_min_rows: int,
    index_max_cols: int,
    index_large_rows: int,
    index_large_max_cols: int,
    key_exact_names: tuple[str, ...],
    key_suffixes: tuple[str, ...],
    key_prefixes: tuple[str, ...],
    gtfs_indexes: bool = True,
) -> TableMeta:
    table_name = _unique_name(raw_name, used, raw_name)
    col_defs = ", ".join(["_row INTEGER", *(f"{_quote(c)} {t}" for c, t in col_specs)])
    conn.execute(f"CREATE TABLE {_quote(table_name)} ({col_defs})")
    insert_sql = f"INSERT INTO {_quote(table_name)} VALUES ({', '.join('?' for _ in range(len(col_specs) + 1))})"

    max_lens: dict[str, int] = {}
    text_positions = [(i + 1, name) for i, (name, sql_type) in enumerate(col_specs) if sql_type == "TEXT"]
    for start in range(0, len(rows), _BATCH_SIZE):
        batch: list[tuple[object, ...]] = []
        for row in rows[start:start + _BATCH_SIZE]:
            clipped = tuple(_clip_cell(v, max_value_bytes) for v in row)
            for pos, cname in text_positions:
                cv = clipped[pos]
                if isinstance(cv, str) and len(cv) > max_lens.get(cname, 0):
                    max_lens[cname] = len(cv)
            batch.append(clipped)
        conn.executemany(insert_sql, batch)

    sample_row = int(rows[0][0]) if rows else default_sample_row
    cols_meta = (ColumnMeta("_row", "INTEGER", "_row"),) + tuple(
        ColumnMeta(c, t, c) for c, t in col_specs
    )
    _create_auto_indexes(
        conn, table_name, cols_meta, max_lens, len(rows),
        index_min_rows=index_min_rows, index_max_cols=index_max_cols,
        index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    meta = TableMeta(
        name=table_name, original_name=raw_name, locator_kind=locator_kind, row_count=len(rows),
        columns=cols_meta, member_path=member_path, sample_row=sample_row, title=title,
    )
    _write_meta(conn, meta)
    return meta


def _extract_entities(
    model: _IfcModel,
    containers: Mapping[int, int],
    parents: Mapping[int, int],
    filled_openings: Mapping[int, int],
    voided_elements: Mapping[int, int],
    type_targets: set[int],
    *,
    filename: str,
    max_depth: int,
    max_entities: int,
) -> tuple[list[tuple[object, ...]], set[int], set[int]]:
    rows: list[tuple[object, ...]] = []
    semantic_ids: set[int] = set()
    type_ids: set[int] = set()
    for eid in model.order:
        etype, args = model.entities[eid]
        if etype.startswith("IFCREL"):
            continue
        if len(rows) >= max_entities:
            raise ReadError("too_large", f"{filename} has more than {max_entities} SQL IFC entities.")
        is_type = _is_type_entity(eid, etype, type_targets)
        if is_type:
            type_ids.add(eid)
        entity_kind = "type" if is_type else "instance"
        global_id: str | None = None
        name: str | None = None
        long_name: str | None = None
        object_type: str | None = None
        tag: str | None = None
        description: str | None = None
        if etype.startswith("IFC") and (etype in _ROOT_SCALAR_FIELDS or len(args) >= 4):
            global_id = _val_text(_arg(args, 0))
            name = _val_text(_arg(args, 2))
            description = _val_text(_arg(args, 3))
            if is_type:
                object_type = _val_text(_arg(args, 8))
                tag = _val_text(_arg(args, 7))
            else:
                object_type = _val_text(_arg(args, 4))
                if etype in _LONG_NAME_ARG5:
                    long_name = _val_text(_arg(args, 5))
                elif etype in _LONG_NAME_ARG7:
                    long_name = _val_text(_arg(args, 7))
                else:
                    tag = _val_text(_arg(args, 7))
        else:
            name = _val_text(_arg(args, 0))
        storey_id, storey = (
            (None, None) if is_type else _resolve_storey(
                eid, etype, model.entities, containers, parents, filled_openings, voided_elements, max_depth,
            )
        )
        semantic_ids.add(eid)
        rows.append((
            eid, eid, etype, entity_kind, global_id, name, long_name, object_type,
            storey_id, storey, tag, description,
        ))
    return rows, semantic_ids, type_ids


def _def_refs(val: object) -> tuple[_Ref, ...]:
    if isinstance(val, _Ref):
        return (val,)
    return _ref_list(val)


def _collect_set_assignments(
    model: _IfcModel,
    semantic_ids: set[int],
    type_ids: set[int],
    target_set_type: str,
) -> dict[int, list[int]]:
    assigned: dict[int, list[int]] = {}
    seen: set[tuple[int, int]] = set()

    def _add(eid: int, sid: int) -> None:
        if eid not in semantic_ids or (eid, sid) in seen:
            return
        ent = model.entities.get(sid)
        if ent is not None and ent[0] == target_set_type:
            seen.add((eid, sid))
            assigned.setdefault(eid, []).append(sid)

    for tid in model.order:
        if tid in type_ids:
            _, targs = model.entities[tid]
            for sref in _ref_list(_arg(targs, 5)):
                _add(tid, sref.eid)
    for etype, args in model.entities.values():
        if etype == "IFCRELDEFINESBYPROPERTIES":
            defs = _def_refs(_arg(args, 5))
            if defs:
                for ob in _ref_list(_arg(args, 4)):
                    for dref in defs:
                        _add(ob.eid, dref.eid)
    return assigned


def _walk_property_item(
    entities: Mapping[int, tuple[str, tuple]],
    ref: _Ref,
    unit_map: Mapping[str, str],
    filename: str,
    readers: ReaderSettings,
    seen: set[tuple[int, str]],
    steps: list[int],
    prefix: str,
    active: frozenset[int],
    depth: int,
) -> list[tuple[str, str, float | None, str | None]]:
    ent = entities.get(ref.eid)
    if ent is None:
        return []
    if ref.eid not in active and (ref.eid, prefix) in seen:
        return []
    next_active = _visit_ref(ref.eid, active, steps, depth, readers, filename, "property")
    seen.add((ref.eid, prefix))
    etype, args = ent
    out: list[tuple[str, str, float | None, str | None]] = []
    if etype == "IFCCOMPLEXPROPERTY":
        cname = _val_text(_arg(args, 0))
        sub_prefix = f"{prefix}{cname}." if cname else prefix
        for child in _ref_list(_arg(args, 3)):
            out.extend(_walk_property_item(
                entities, child, unit_map, filename, readers, seen, steps, sub_prefix, next_active, depth + 1,
            ))
        return out
    pname = _val_text(_arg(args, 0))
    if not pname:
        return out
    full_name = f"{prefix}{pname}"
    if etype == "IFCPROPERTYSINGLEVALUE":
        val_arg = _arg(args, 2)
        if (vtxt := _val_text(val_arg)) is not None:
            out.append((
                full_name, vtxt, _numeric_val(val_arg),
                _resolve_typed_unit(val_arg, _arg(args, 3), entities, unit_map),
            ))
    elif etype == "IFCPROPERTYBOUNDEDVALUE":
        hi, lo = _val_text(_arg(args, 2)), _val_text(_arg(args, 3))
        if lo is not None or hi is not None:
            sample_arg = _arg(args, 2) if _arg(args, 2) is not None else _arg(args, 3)
            out.append((
                full_name, f"{lo or ''}..{hi or ''}", _numeric_val(_arg(args, 5)),
                _resolve_typed_unit(sample_arg, _arg(args, 4), entities, unit_map),
            ))
    elif etype == "IFCPROPERTYENUMERATEDVALUE":
        if (vtxt := _val_text(_arg(args, 2))) is not None:
            out.append((full_name, vtxt, None, None))
    elif etype == "IFCPROPERTYLISTVALUE":
        if (vtxt := _val_text(_arg(args, 2))) is not None:
            out.append((full_name, vtxt, None, _format_unit_ref(entities, _arg(args, 3))))
    return out


def _extract_properties(
    model: _IfcModel,
    semantic_ids: set[int],
    type_ids: set[int],
    unit_map: Mapping[str, str],
    *,
    filename: str,
    readers: ReaderSettings,
    max_properties: int,
) -> list[tuple[object, ...]]:
    assigned = _collect_set_assignments(model, semantic_ids, type_ids, "IFCPROPERTYSET")
    rows: list[tuple[object, ...]] = []
    for eid in model.order:
        pset_ids = assigned.get(eid)
        if not pset_ids:
            continue
        steps = [0]
        for pid in pset_ids:
            _, pargs = model.entities[pid]
            pset_name = _val_text(_arg(pargs, 2))
            seen: set[tuple[int, str]] = set()
            active = _visit_ref(pid, frozenset(), steps, 1, readers, filename, "property")
            for child in _ref_list(_arg(pargs, 4)):
                for prop_name, vtxt, vnum, unit in _walk_property_item(
                    model.entities, child, unit_map, filename, readers, seen, steps, "", active, 2,
                ):
                    if len(rows) >= max_properties:
                        raise ReadError("too_large", f"{filename} has more than {max_properties} SQL IFC properties.")
                    rows.append((eid, eid, pset_name, prop_name, vtxt, vnum, unit))
    return rows


def _walk_quantity_item(
    entities: Mapping[int, tuple[str, tuple]],
    ref: _Ref,
    unit_map: Mapping[str, str],
    filename: str,
    readers: ReaderSettings,
    seen: set[tuple[int, str]],
    steps: list[int],
    prefix: str,
    active: frozenset[int],
    depth: int,
) -> list[tuple[str, str, float, str | None]]:
    ent = entities.get(ref.eid)
    if ent is None:
        return []
    if ref.eid not in active and (ref.eid, prefix) in seen:
        return []
    next_active = _visit_ref(ref.eid, active, steps, depth, readers, filename, "quantity")
    seen.add((ref.eid, prefix))
    etype, args = ent
    out: list[tuple[str, str, float, str | None]] = []
    if etype == "IFCPHYSICALCOMPLEXQUANTITY":
        cname = _val_text(_arg(args, 0))
        sub_prefix = f"{prefix}{cname}." if cname else prefix
        for child in _ref_list(_arg(args, 2)):
            out.extend(_walk_quantity_item(
                entities, child, unit_map, filename, readers, seen, steps, sub_prefix, next_active, depth + 1,
            ))
        return out
    spec = _QUANTITY_SPECS.get(etype)
    if spec is None:
        return out
    qname = _val_text(_arg(args, 0))
    val = _numeric_val(_arg(args, 3))
    if qname and val is not None:
        qkind, unit_type = spec
        unit = _format_unit_ref(entities, _arg(args, 2)) or (unit_map.get(unit_type) if unit_type else None)
        out.append((f"{prefix}{qname}", qkind, val, unit))
    return out


def _extract_quantities(
    model: _IfcModel,
    semantic_ids: set[int],
    type_ids: set[int],
    unit_map: Mapping[str, str],
    *,
    filename: str,
    readers: ReaderSettings,
    max_quantities: int,
) -> list[tuple[object, ...]]:
    assigned = _collect_set_assignments(model, semantic_ids, type_ids, "IFCELEMENTQUANTITY")
    rows: list[tuple[object, ...]] = []
    for eid in model.order:
        qset_ids = assigned.get(eid)
        if not qset_ids:
            continue
        steps = [0]
        for qid in qset_ids:
            _, qargs = model.entities[qid]
            qset_name = _val_text(_arg(qargs, 2))
            seen: set[tuple[int, str]] = set()
            active = _visit_ref(qid, frozenset(), steps, 1, readers, filename, "quantity")
            for child in _ref_list(_arg(qargs, 5)):
                for qname, qkind, val, unit in _walk_quantity_item(
                    model.entities, child, unit_map, filename, readers, seen, steps, "", active, 2,
                ):
                    if len(rows) >= max_quantities:
                        raise ReadError("too_large", f"{filename} has more than {max_quantities} SQL IFC quantities.")
                    rows.append((eid, eid, qset_name, qname, qkind, val, unit))
    return rows


def _extract_relations(
    entities: Mapping[int, tuple[str, tuple]],
    edges: Sequence[tuple[str, int, int]],
    semantic_ids: set[int],
    *,
    filename: str,
    max_relations: int,
) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    for rel_type, parent_id, child_id in edges:
        if child_id in semantic_ids:
            row_eid = child_id
        elif parent_id in semantic_ids:
            row_eid = parent_id
        else:
            continue
        if len(rows) >= max_relations:
            raise ReadError("too_large", f"{filename} has more than {max_relations} SQL IFC relations.")
        pent = entities.get(parent_id)
        cent = entities.get(child_id)
        rows.append((
            row_eid, rel_type, parent_id, child_id,
            pent[0] if pent is not None else None,
            cent[0] if cent is not None else None,
            _entity_name(entities, parent_id),
            _entity_name(entities, child_id),
        ))
    return rows


def materialize_ifc(
    conn: sqlite3.Connection,
    inp: Input,
    readers: ReaderSettings,
    used: set[str],
    *,
    member_path: str = "",
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    max_entities: int = DEFAULT_IFC_MAX_ENTITIES,
    max_properties: int = DEFAULT_IFC_MAX_PROPERTIES,
    max_quantities: int = DEFAULT_IFC_MAX_QUANTITIES,
    max_relations: int = DEFAULT_IFC_MAX_RELATIONS,
    gtfs_indexes: bool = True,
) -> list[TableMeta]:
    """Parses an IFC STEP source via `readers.ifc` and materializes normalized SQLite tables."""
    model = _parse_ifc(inp, readers)
    edges = list(_iter_relation_edges(model.entities))
    containers, parents, filled_openings, voided_elements, type_targets = _collect_spatial_links(edges)
    entity_rows, semantic_ids, type_ids = _extract_entities(
        model, containers, parents, filled_openings, voided_elements, type_targets,
        filename=inp.name, max_depth=readers.max_markup_depth, max_entities=max_entities,
    )
    if not entity_rows:
        return []

    unit_map = _collect_units(model.entities)
    prop_rows = _extract_properties(
        model, semantic_ids, type_ids, unit_map,
        filename=inp.name, readers=readers, max_properties=max_properties,
    )
    qty_rows = _extract_quantities(
        model, semantic_ids, type_ids, unit_map,
        filename=inp.name, readers=readers, max_quantities=max_quantities,
    )
    rel_rows = _extract_relations(
        model.entities, edges, semantic_ids, filename=inp.name, max_relations=max_relations,
    )

    schema_label = _header_schema(model)
    schema_sfx = f" · schema {schema_label}" if schema_label else ""
    ent_title = (
        f"One row per IFC entity; filter entity_kind='instance' to count objects (excludes 'type' definitions).{schema_sfx}"
    )
    prop_title = (
        "Property rows (many per entity_id); do NOT count rows as objects — COUNT(DISTINCT entity_id) or query "
        "ifc_entities. Type psets live on type entity_id."
    )
    qty_title = (
        "Quantity rows from IFCELEMENTQUANTITY (many per entity_id; absent quantities not computed from geometry). "
        "Use COUNT(DISTINCT entity_id) for object counts."
    )
    rel_title = (
        "Directed relation edges (parent_id->child_id, many per entity): containment, aggregation, typing, openings. "
        "Do NOT count edges as distinct objects."
    )
    loc_kind = "member_entity" if member_path else "entity"
    default_sample = int(entity_rows[0][0])
    common_kw = dict(
        locator_kind=loc_kind,
        member_path=member_path,
        default_sample_row=default_sample,
        max_value_bytes=max_value_bytes,
        index_min_rows=index_min_rows,
        index_max_cols=index_max_cols,
        index_large_rows=index_large_rows,
        index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names,
        key_suffixes=key_suffixes,
        key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    return [
        _write_ifc_table(conn, "ifc_entities", _ENTITIES_COLS, entity_rows, used, title=ent_title, **common_kw),
        _write_ifc_table(conn, "ifc_properties", _PROPERTIES_COLS, prop_rows, used, title=prop_title, **common_kw),
        _write_ifc_table(conn, "ifc_quantities", _QUANTITIES_COLS, qty_rows, used, title=qty_title, **common_kw),
        _write_ifc_table(conn, "ifc_relations", _RELATIONS_COLS, rel_rows, used, title=rel_title, **common_kw),
    ]
