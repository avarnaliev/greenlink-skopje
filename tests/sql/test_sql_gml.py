"""GML features as SQL tables: one row per feature with its properties and geometry metrics (round 012,
23.11.2026). Every document is written here."""

import hashlib
import io
import sqlite3
import zipfile
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import Feature, Member, evidence_problem, parse_locator
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.xml import GML
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.geometry import geojson_metrics
from genai_skopje.sql.gml import materialize_gml
from genai_skopje.sql.store import _META_DDL, SqlStore, TableMeta
from genai_skopje.tools.config import load_tool_settings

DEFAULTS = load_reader_settings()
NAME = "plots.gml"
CONTEXT = ("CONTEXT_PROJ:EPSG:6316:1.0", "EPSG:6316")
HEAD = ('<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
        'xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:app="urn:plots"{attrs}>')


def collection(body: str, attrs: str = "") -> str:
    return HEAD.format(attrs=attrs) + body + "</wfs:FeatureCollection>"


def square(x: float, y: float, side: float, srs: str = "", lat_lon: bool = False) -> str:
    corners = [(x, y), (x + side, y), (x + side, y + side), (x, y + side), (x, y)]
    text = " ".join(f"{b} {a}" if lat_lon else f"{a} {b}" for a, b in corners)
    srs_attr = f' srsName="{srs}"' if srs else ""
    return (f"<gml:Polygon{srs_attr}><gml:exterior><gml:LinearRing><gml:posList>{text}</gml:posList>"
            "</gml:LinearRing></gml:exterior></gml:Polygon>")


def plot(geometry: str, extra: str = "", kind: str = "Plot") -> str:
    return f"<gml:featureMember><app:{kind}>{extra}<app:shape>{geometry}</app:shape></app:{kind}></gml:featureMember>"


def materialized(text: str, limits=DEFAULTS, crs_override=None, member_path: str = "",
                 used: set[str] | None = None) -> tuple[sqlite3.Connection, list[TableMeta]]:
    conn = sqlite3.connect(":memory:")
    conn.execute(_META_DDL)
    used = {"_sql_meta", "_sql_source"} if used is None else used
    metas = materialize_gml(conn, Input.from_bytes(text.encode("utf-8"), NAME), limits, used,
                            member_path=member_path, crs_override=crs_override)
    return conn, metas


def rows(conn: sqlite3.Connection, table: str) -> list[dict]:
    cursor = conn.execute(f'SELECT * FROM "{table}" ORDER BY _row')
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


def area(lon: float, lat: float, side: float, srs: str) -> float:
    ring = [[lon, lat], [lon + side, lat], [lon + side, lat + side], [lon, lat + side], [lon, lat]]
    return round(geojson_metrics({"type": "Polygon", "coordinates": [ring]}, crs_hint=srs).area_m2, 4)


# The CRS of each geometry and of a layer (step 41).
def test_each_geometry_is_measured_in_its_own_srs() -> None:
    conn, (meta,) = materialized(collection(
        plot(square(21.4, 42.0, 0.001, "EPSG:4326"))
        + plot(square(21.4, 42.0, 0.001, "urn:ogc:def:crs:EPSG::4326", lat_lon=True))
        + plot(square(0.0, 0.0, 100.0, "EPSG:3857"))
        + plot(square(0.0, 0.0, 100.0, "urn:ogc:def:crs:EPSG::3857"))
        + plot(square(500000.0, 4600000.0, 100.0, "EPSG:6316"))
        + plot(square(500000.0, 4600000.0, 100.0, "EPSG:28992"))
        + plot(square(500000.0, 4600000.0, 100.0, "local grid"))))

    got = rows(conn, meta.name)

    geographic = area(21.4, 42.0, 0.001, "EPSG:4326")
    assert [row["geom_area_m2"] for row in got] == [geographic, geographic, area(0.0, 0.0, 100.0, "EPSG:3857"),
                                                    area(0.0, 0.0, 100.0, "EPSG:3857"), 10000.0, None, None]
    assert [row["bbox_min_x"] for row in got] == [21.4, 21.4, 0.0, 0.0, 500000.0, 500000.0, 500000.0]
    assert {row["geometry_type"] for row in got} == {"Polygon"}


def test_without_their_own_srs_geometries_take_the_bounded_by_of_their_feature_then_of_the_collection() -> None:
    bounded = ('<gml:boundedBy><gml:Envelope srsName="urn:ogc:def:crs:EPSG::4326"><gml:lowerCorner>42 21.4'
               '</gml:lowerCorner><gml:upperCorner>42.001 21.401</gml:upperCorner></gml:Envelope></gml:boundedBy>')
    text = collection('<gml:boundedBy><gml:Envelope srsName="EPSG:4326"><gml:lowerCorner>21 41</gml:lowerCorner>'
                      '<gml:upperCorner>22 43</gml:upperCorner></gml:Envelope></gml:boundedBy>'
                      + plot(square(21.4, 42.0, 0.001)) + plot(square(21.4, 42.0, 0.001, lat_lon=True), bounded))

    conn, (meta,) = materialized(text)

    geographic = area(21.4, 42.0, 0.001, "EPSG:4326")
    assert [(row["geom_area_m2"], row["bbox_min_x"]) for row in rows(conn, meta.name)] == [
        (geographic, 21.4), (geographic, 21.4)]


def test_the_srs_name_of_the_root_holds_for_the_collection() -> None:
    conn, (meta,) = materialized(collection(plot(square(21.4, 42.0, 0.001)), ' srsName="EPSG:4326"'))

    assert rows(conn, meta.name)[0]["geom_area_m2"] == area(21.4, 42.0, 0.001, "EPSG:4326")


def test_without_any_srs_a_projected_context_measures_and_the_title_says_so() -> None:
    text = collection(plot(square(500000.0, 4600000.0, 100.0)))

    conn, (meta,) = materialized(text, crs_override=CONTEXT)
    bare, (bare_meta,) = materialized(text)

    assert rows(conn, meta.name)[0]["geom_area_m2"] == 10000.0
    assert meta.title.endswith(" · CRS from context: EPSG:6316")
    assert "geom_area_m2" not in rows(bare, bare_meta.name)[0] and "context" not in bare_meta.title


def test_lon_lat_coordinates_with_a_projected_context_are_not_measured() -> None:
    conn, (meta,) = materialized(collection(plot(square(21.4, 42.0, 0.001))), crs_override=CONTEXT)

    assert "geom_area_m2" not in rows(conn, meta.name)[0] and "context" not in meta.title


# Broken coordinates (step 42).
def test_broken_coordinates_leave_only_their_feature_unmeasured() -> None:
    broken = ('<gml:Polygon srsName="EPSG:4326"><gml:exterior><gml:LinearRing><gml:posList>21.4 42 21.5'
              "</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon>")
    conn, (meta,) = materialized(collection(
        plot(square(21.4, 42.0, 0.001, "EPSG:4326")) + plot(broken)
        + plot("<gml:Solid><gml:exterior/></gml:Solid>") + plot(square(21.4, 42.0, 0.001, "EPSG:4326"))))

    got = [(row["geometry_type"], row["geom_area_m2"], row["bbox_min_x"], row["geometry_note"])
           for row in rows(conn, meta.name)]

    geographic = area(21.4, 42.0, 0.001, "EPSG:4326")
    assert got == [("Polygon", geographic, 21.4, None), ("Polygon", None, None, "broken coordinates"),
                   ("Solid", None, None, "unsupported GML geometry Solid"), ("Polygon", geographic, 21.4, None)]


# Tables and the store (step 43).
LINE = '<gml:LineString srsName="EPSG:3857"><gml:posList>0 0 30 40</gml:posList></gml:LineString>'
MIXED = collection(
    plot(square(21.4, 42.0, 0.001, "EPSG:4326"), "<app:code>A1</app:code>").replace(
        "<app:Plot>", '<app:Plot gml:id="p1">')
    + plot(LINE, "<app:species>Oak</app:species>", "Tree")
    + plot(square(21.4, 42.0, 0.001, "EPSG:4326"), "<app:code>A2</app:code>")
    + "<gml:featureMember><app:Empty/></gml:featureMember>"
    + "<gml:featureMember><app:Tree><app:species>Elm</app:species></app:Tree></gml:featureMember>")


def test_a_table_per_feature_type_with_the_feature_number_as_row() -> None:
    conn, metas = materialized(MIXED)

    assert [(meta.name, meta.locator_kind, meta.original_name, meta.row_count) for meta in metas] == [
        ("plot", "feature", NAME, 2), ("tree", "feature", NAME, 2)]
    assert "type Plot" in metas[0].title and "type Tree" in metas[1].title
    plots, trees = rows(conn, "plot"), rows(conn, "tree")
    assert [(row["_row"], row["feature_id"], row["code"]) for row in plots] == [(1, "p1", "A1"), (3, None, "A2")]
    assert [(row["_row"], row["species"], row["geometry_type"], row["geom_length_m"]) for row in trees] == [
        (2, "Oak", "LineString", round(geojson_metrics({"type": "LineString", "coordinates": [[0, 0], [30, 40]]},
                                                       crs_hint="EPSG:3857").length_m, 4)),
        (5, "Elm", None, None)]
    inp = Input.from_bytes(MIXED.encode("utf-8"), NAME)
    for number in (1, 2, 3, 5):
        assert GML.resolve(inp, Feature(number), DEFAULTS) is not None


def test_table_names_stay_unique() -> None:
    _, metas = materialized(MIXED, used={"_sql_meta", "_sql_source", "plot"})

    assert [meta.name for meta in metas] == ["plot_2", "tree"]


# A guard test: step 41 already passes the member path on.
def test_guard_a_gml_in_an_archive_cites_its_member() -> None:
    _, metas = materialized(MIXED, member_path="maps/plots.gml")

    assert {(meta.locator_kind, meta.original_name, meta.member_path) for meta in metas} == {
        ("member_feature", "maps/plots.gml", "maps/plots.gml")}


# Guard test: another XML document has no tables, as steps 38 and 41 already give.
def test_guard_another_document_has_no_tables() -> None:
    assert materialized("<a><b>text</b></a>")[1] == []


def schema(conn: sqlite3.Connection) -> list[str]:
    return sorted(row[0] for row in conn.execute("SELECT name FROM sqlite_master"))


# Review 2 of round 012 (decision of 23.11.2026): a GML that GML.read refuses gets no table and no name, and the
# error GML.read gives, so the source is damaged here as it is in retrieval. An empty collection is one of them.
@pytest.mark.parametrize("text", [
    collection(plot(square(21.4, 42.0, 0.001, "EPSG:4326")) + plot(
        '<gml:Point srsName="EPSG:3857"><gml:coordinates decimal="," cs=";">1,5;2,5</gml:coordinates></gml:Point>')),
    collection(plot(square(21.4, 42.0, 0.001, "EPSG:4326"))
               + plot('<gml:Point srsName="EPSG:3857"><gml:pos>1x 2</gml:pos></gml:Point>')),
    collection(""),
    collection("<gml:featureMember><app:Empty/></gml:featureMember>"),
], ids=["decimal-comma", "not-a-number", "empty-collection", "empty-feature"])
def test_a_gml_the_reader_refuses_gets_no_table_and_the_readers_error(text: str) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(_META_DDL)
    used = {"_sql_meta", "_sql_source"}
    inp = Input.from_bytes(text.encode("utf-8"), NAME)
    with pytest.raises(ReadError) as refused:
        list(GML.read(inp, DEFAULTS))

    with pytest.raises(ReadError) as caught:
        materialize_gml(conn, inp, DEFAULTS, used)

    assert (caught.value.kind, str(caught.value)) == (refused.value.kind, str(refused.value))
    assert caught.value.kind == "damaged" and used == {"_sql_meta", "_sql_source"}
    assert schema(conn) == ["_sql_meta", "sqlite_autoindex__sql_meta_1"]
    assert conn.execute("SELECT COUNT(*) FROM _sql_meta").fetchone() == (0,)


# Through the store, a session and the evidence check, as the SQL agent uses them.
def source(data_dir: Path, name: str, raw: bytes, source_id: str = "SRC_g") -> Source:
    path = data_dir / "sources" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return Source(source_id, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def test_the_store_materializes_a_gml_source_with_and_without_the_context(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    plots = source(data_dir, NAME, collection(plot(square(500000.0, 4600000.0, 100.0))).encode("utf-8"))

    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        bare = store.materialize(plots)
        context = store.materialize(plots, crs_override=CONTEXT)

    assert bare.reader == "gml" and bare.db_path is not None
    assert [(table.name, table.row_count) for table in bare.tables] == [("plot", 1)]
    assert "context" not in bare.tables[0].title
    assert context.db_path != bare.db_path
    assert context.tables[0].title.endswith(" · CRS from context: EPSG:6316")
    with sqlite3.connect(context.db_path) as conn:
        assert conn.execute("SELECT geom_area_m2 FROM plot").fetchone() == (10000.0,)


def evidence(tmp_path: Path, found: Source, data_dir: Path, query: str) -> list[str]:
    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        with SqlSession([("G", store.materialize(found))], max_rows=50, timeout_ms=2000) as session:
            assert session.execute(query).ok
            lines = session.evidence_lines({found.source_id: found}, max_citations=6, max_claim_chars=200)
    assert lines
    for line in lines:
        assert evidence_problem(line, {found.source_id: found}, data_dir, DEFAULTS) is None, line
    return list(lines)


def locators(lines: list[str], name: str) -> list:
    return [parse_locator(line.split(" | ")[1].removeprefix(f"{name}, ")) for line in lines]


def test_a_query_cites_features_that_the_gml_reader_resolves(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    plots = source(data_dir, NAME, MIXED.encode("utf-8"))

    lines = evidence(tmp_path, plots, data_dir, "SELECT _row, geom_area_m2 FROM plot WHERE code = 'A2'")

    assert locators(lines, NAME) == [Feature(3)]


def test_a_gml_in_a_zip_cites_its_member(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("maps/plots.gml", MIXED)
    data_dir = tmp_path / "data"
    maps = source(data_dir, "maps.zip", buffer.getvalue())

    lines = evidence(tmp_path, maps, data_dir, "SELECT _row, species FROM tree WHERE species = 'Elm'")

    assert locators(lines, "maps.zip") == [Member("maps/plots.gml", Feature(5))]


def test_a_refused_gml_in_a_zip_leaves_the_next_member_its_names(tmp_path: Path) -> None:
    broken = collection(plot(square(21.4, 42.0, 0.001, "EPSG:4326"))
                        + plot('<gml:Point srsName="EPSG:3857"><gml:pos>1x 2</gml:pos></gml:Point>'))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("maps/broken.gml", broken)
        archive.writestr("maps/plots.gml", MIXED)
    data_dir = tmp_path / "data"
    maps = source(data_dir, "maps.zip", buffer.getvalue())

    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        found = store.materialize(maps)

    assert [(table.name, table.member_path) for table in found.tables] == [
        ("plot", "maps/plots.gml"), ("tree", "maps/plots.gml")]
