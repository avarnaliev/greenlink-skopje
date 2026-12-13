"""GML features as SQL tables, one per feature type (round 012, 23.11.2026).

One row per feature, _row its Feature(n) number: the id, the properties, the geometry type, the area, length and
bounding box of sql.geometry, and a note when the geometry was not measured. The explicit srsName of a geometry is
its CRS; a geometry without one takes the srsName of its feature's boundedBy, then of the collection, and without
any the one CRS decision of sql.geometry.resolve_layer_crs over those geometries, with the Context CRS.
"""

import sqlite3
from collections import deque

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input
from genai_skopje.readers.gml import GmlFeature, iter_features, normalize_srs, swap_axes
from genai_skopje.readers.xml import GML
from genai_skopje.sql.geometry import geojson_metrics, merge_bboxes, resolve_layer_crs
from genai_skopje.sql.store import TableMeta, _materialize_dict_records, _unique_name

_TITLE = ("GML features of type {type} (one row per feature; geometry metrics NULL when the CRS or its unit is "
          "unknown)")
_BBOX_COLUMNS = ("bbox_min_x", "bbox_min_y", "bbox_max_x", "bbox_max_y")


def _record(
    feature: GmlFeature, geojson: dict | None, hint: str | None,
    *, spatial_geom: bool = False, max_value_bytes: int = 65536,
    suppress_metrics: bool = False,
) -> tuple[dict[str, object], bool]:
    """The row of a feature, as store._feature_record builds one, and whether its geometry was measured."""
    record: dict[str, object] = {}
    if feature.id is not None:
        record["feature_id"] = feature.id
    metrics = geojson_metrics(geojson, crs_hint=None if suppress_metrics else hint) if geojson is not None else None
    if feature.geometry is not None:
        record["geometry_type"] = feature.geometry.type_name if metrics is None else metrics.geom_type
    measured = False
    if metrics is not None:
        if metrics.area_m2 is not None:
            record["geom_area_m2"] = round(metrics.area_m2, 4)
            measured = True
        if metrics.length_m is not None:
            record["geom_length_m"] = round(metrics.length_m, 4)
            measured = True
    record.update(feature.properties)
    if spatial_geom and geojson is not None:
        from genai_skopje.sql.spatial import geojson_to_wkt
        wkt_val = geojson_to_wkt(geojson, hint, max_bytes=max_value_bytes)
        if wkt_val is not None:
            low_keys = {k.lower() for k in record}
            wkt_key = "geom" if "geom" not in low_keys else "geom_wkt"
            record.setdefault(wkt_key, wkt_val)
    if metrics is not None and metrics.bbox is not None:
        for column, value in zip(_BBOX_COLUMNS, metrics.bbox):
            record.setdefault(column, value)
    if feature.geometry is not None and feature.geometry.note is not None:
        record.setdefault("geometry_note", feature.geometry.note)
    return record, measured


def _records(
    features: list[GmlFeature], collection_srs: str | None,
    context: tuple[str, str] | None,
    *, spatial_geom: bool = False, max_value_bytes: int = 65536,
) -> tuple[list[tuple[int, dict[str, object]]], str]:
    """The rows of one layer, and the label of the Context CRS when it measured one of them, else ""."""
    placed: list[tuple[GmlFeature, dict | None, str | None]] = []
    layer_bbox = None
    for feature in features:
        geometry = feature.geometry
        geojson = geometry.geojson if geometry is not None else None
        hint, lat_lon = normalize_srs((geometry.srs if geometry is not None else None) or feature.bounded_srs
                                      or collection_srs)
        if geojson is not None and lat_lon:
            geojson = swap_axes(geojson)
        if geojson is not None and hint is None:
            layer_bbox = merge_bboxes(layer_bbox, geojson_metrics(geojson).bbox)
        placed.append((feature, geojson, hint))
    decision = resolve_layer_crs("wkt", source_crs_hint=None, layer_bbox=layer_bbox, context_crs=context)
    records: list[tuple[int, dict[str, object]]] = []
    from_context = False
    for feature, geojson, hint in placed:
        suppress = (
            resolve_layer_crs("wkt", source_crs_hint=hint, layer_bbox=layer_bbox, context_crs=context).suppress_metrics
            if hint is not None
            else False
        )
        record, measured = _record(
            feature, geojson, hint or decision.crs_hint,
            spatial_geom=spatial_geom, max_value_bytes=max_value_bytes, suppress_metrics=suppress,
        )
        from_context = from_context or (measured and hint is None and decision.used_context)
        if record:
            records.append((feature.number, record))
    return records, decision.context_label if from_context else ""


def materialize_gml(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str], *,
                    member_path: str = "", crs_override: tuple[str, str] | None = None,
                    spatial_geom: bool = False, max_value_bytes: int = 65536,
                    gtfs_indexes: bool = True) -> list[TableMeta]:
    """Creates a table per feature type of a GML FeatureCollection in `conn` and registers them in _sql_meta; no
    table for another XML document. The file is read twice, within max_xml_bytes each time: first through GML.read,
    so that a file it refuses gets no table and no name, and the error GML.read gives, and no table holds rows whose
    evidence cannot be cited (decision of 23.11.2026); then by iter_features, whose features are kept by type."""
    deque(GML.read(inp, settings), maxlen=0)
    collection = iter_features(inp, settings)
    by_type: dict[str, list[GmlFeature]] = {}
    for feature in collection:
        by_type.setdefault(feature.type_name, []).append(feature)
    metas = []
    for type_name, features in by_type.items():
        records, context_label = _records(
            features, collection.srs, crs_override,
            spatial_geom=spatial_geom, max_value_bytes=max_value_bytes,
        )
        if not records:
            continue
        title = _TITLE.format(type=type_name)
        if context_label:
            title = f"{title} · CRS from context: {context_label}"
        metas.append(_materialize_dict_records(
            conn, _unique_name(type_name, used, "features"), records, original_name=member_path or inp.name,
            locator_kind="member_feature" if member_path else "feature", member_path=member_path, title=title,
            max_value_bytes=max_value_bytes, gtfs_indexes=gtfs_indexes))
    return metas
