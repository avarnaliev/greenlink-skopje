"""Tests for Round 011 IFC building model -> SQLite tables, locators, limits, and edge cases."""

import hashlib
import io
import sqlite3
import zipfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import Entity, Member, evidence_problem
from genai_skopje.packing.config import load_packing_settings
from genai_skopje.readers import Input, ReadError
from genai_skopje.sql.engine import SqlSession, _inner_locator, _make_locator
from genai_skopje.sql.ifc import materialize_ifc
from genai_skopje.sql.schema import render_schema
from genai_skopje.sql.store import ColumnMeta, SqlStore, TableMeta, _META_DDL
from genai_skopje.tools.config import load_tool_settings


def _make_ifc_source(data_dir: Path, name: str, text: str | bytes, source_id: str = "S_IFC") -> Source:
    raw = text.encode("utf-8") if isinstance(text, str) else text
    rel_path = f"sources/{name.lstrip('/')}"
    full = data_dir / rel_path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    return Source(
        source_id=source_id, file=rel_path, source_set="test", original_file=full.name,
        publisher="pub", licence="CC0", bytes=len(raw), sha256=digest,
    )


def _sample_building_ifc() -> str:
    return (
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n"
        "FILE_NAME('civic.ifc','2026-11-23T00:00:00',(''),(''),'Prep','','');\n"
        "FILE_SCHEMA(('IFC4'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);\n"
        "#2=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);\n"
        "#3=IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.);\n"
        "#4=IFCSIUNIT(*,.MASSUNIT.,.KILO.,.GRAM.);\n"
        "#5=IFCUNITASSIGNMENT((#1,#2,#3,#4));\n"
        "#10=IFCPROJECT('0Proj1',$,'Civic Center','Pilot',$,'Civic Center Long',$,$,#5);\n"
        "#11=IFCSITE('0Site1',$,'Main Site',$,$,$,$,'Main Site Long',.ELEMENT.,$,$,$,$,$);\n"
        "#12=IFCBUILDING('0Bldg1',$,'Hall A',$,$,$,$,'Hall A Long',.ELEMENT.,$,$,$);\n"
        "#13=IFCBUILDINGSTOREY('0Stry0',$,'Ground Floor','Level 0',$,$,$,'Ground',.ELEMENT.,0.0);\n"
        "#14=IFCBUILDINGSTOREY('0Stry1',$,$,'Level 1',$,$,$,'First Floor',.ELEMENT.,3.5);\n"
        "#15=IFCSPACE('0Spc1',$,'Lobby','Main lobby',$,$,$,'Entrance Lobby',.ELEMENT.,.INTERNAL.,0.0);\n"
        "#16=IFCWALLTYPE('0WT1',$,'WallType200','Insulated',$,(#30),$,'WT-200','Masonry200',.STANDARD.);\n"
        "#17=IFCWALL('0W1',$,'North Wall','Outer wall','ExteriorWall',$,$,'W-01');\n"
        "#18=IFCOPENINGELEMENT('0O1',$,'Door Opening',$,$,$,$,'O-01');\n"
        "#19=IFCDOOR('0D1',$,'Front Door','Entry','SingleSwing',$,$,'D-01',2.1,1.0);\n"
        "#20=IFCFURNISHINGELEMENT('0F1',$,'Desk','Reception desk','OfficeDesk',$,$,'F-01');\n"
        "#21=IFCWALL('0W2',$,'Upper Wall',$,'InteriorWall',$,$,'W-02');\n"
        "#22=IFCZONE('0Z1',$,'Public Zone','Open',$,'Public Access Zone');\n"
        "#30=IFCPROPERTYSET('0PS0',$,'Pset_WallCommon',$,(#31));\n"
        "#31=IFCPROPERTYSINGLEVALUE('LoadBearing',$,IFCBOOLEAN(.T.),$);\n"
        "#40=IFCRELAGGREGATES('0R1',$,$,$,#10,(#11));\n"
        "#41=IFCRELAGGREGATES('0R2',$,$,$,#11,(#12));\n"
        "#42=IFCRELAGGREGATES('0R3',$,$,$,#12,(#13,#14));\n"
        "#43=IFCRELAGGREGATES('0R4',$,$,$,#13,(#15));\n"
        "#44=IFCRELCONTAINEDINSPATIALSTRUCTURE('0R5',$,$,$,(#17),#13);\n"
        "#45=IFCRELCONTAINEDINSPATIALSTRUCTURE('0R6',$,$,$,(#20),#15);\n"
        "#46=IFCRELCONTAINEDINSPATIALSTRUCTURE('0R7',$,$,$,(#21),#14);\n"
        "#47=IFCRELDEFINESBYTYPE('0R8',$,$,$,(#17,#21),#16);\n"
        "#48=IFCRELVOIDSELEMENT('0R9',$,$,$,#17,#18);\n"
        "#49=IFCRELFILLSELEMENT('0R10',$,$,$,#18,#19);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )


def test_engine_inner_locator_maps_entity_and_member_entity() -> None:
    meta = TableMeta(
        name="ifc_entities", original_name="ifc_entities", locator_kind="entity",
        row_count=2, columns=(ColumnMeta("_row", "INTEGER"),), sample_row=16,
    )
    assert _inner_locator(meta, 33) == Entity(33)
    assert _inner_locator(meta, None) == Entity(16)
    assert _inner_locator(meta, 0) == Entity(16)
    assert _make_locator(meta, 33) == Entity(33)

    member_meta = TableMeta(
        name="ifc_entities", original_name="ifc_entities", locator_kind="member_entity",
        row_count=2, columns=(ColumnMeta("_row", "INTEGER"),), member_path="models/hall.ifc", sample_row=21,
    )
    assert _make_locator(member_meta, 48) == Member("models/hall.ifc", Entity(48))
    assert _make_locator(member_meta, None) == Member("models/hall.ifc", Entity(21))


def test_ifc_entities_materializes_columns_and_distinguishes_instances_from_types(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    src = _make_ifc_source(data_dir, "civic.ifc", _sample_building_ifc())
    readers, tools = load_reader_settings(), load_tool_settings()

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat = store.materialize(src)

    assert mat.db_path is not None and mat.db_path.is_file()
    by_name = {t.name: t for t in mat.tables}
    assert "ifc_entities" in by_name
    ent_meta = by_name["ifc_entities"]
    assert ent_meta.locator_kind == "entity"
    assert ent_meta.sample_row == 10
    assert [c.name for c in ent_meta.columns] == [
        "_row", "entity_id", "ifc_type", "entity_kind", "global_id", "name",
        "long_name", "object_type", "storey_id", "storey", "tag", "description",
    ]
    with closing(sqlite3.connect(f"{mat.db_path.as_uri()}?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            "SELECT _row, entity_id, ifc_type, entity_kind, global_id, name, long_name, object_type, tag "
            "FROM ifc_entities ORDER BY entity_id"
        ).fetchall()
    by_id = {r[1]: r for r in rows}
    assert set(by_id) == {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22}
    # Type object is marked entity_kind='type' while wall instances are 'instance' (never double-counted).
    assert by_id[16] == (16, 16, "IFCWALLTYPE", "type", "0WT1", "WallType200", None, "Masonry200", "WT-200")
    assert by_id[17] == (17, 17, "IFCWALL", "instance", "0W1", "North Wall", None, "ExteriorWall", "W-01")
    assert by_id[10] == (10, 10, "IFCPROJECT", "instance", "0Proj1", "Civic Center", "Civic Center Long", None, None)
    assert by_id[22] == (22, 22, "IFCZONE", "instance", "0Z1", "Public Zone", "Public Access Zone", None, None)


def test_ifc_entities_resolves_storey_through_space_aggregation_and_openings(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    src = _make_ifc_source(data_dir, "civic.ifc", _sample_building_ifc())
    readers, tools = load_reader_settings(), load_tool_settings()

    with SqlStore(data_dir, readers, tools, None) as store:
        mat = store.materialize(src)
        with closing(sqlite3.connect(f"{mat.db_path.as_uri()}?mode=ro", uri=True)) as conn:
            storeys = dict(conn.execute("SELECT entity_id, storey FROM ifc_entities").fetchall())
            storey_ids = dict(conn.execute("SELECT entity_id, storey_id FROM ifc_entities").fetchall())

    # Direct containment in Ground Floor (#13), space in #13, desk in space in #13, opening & door in wall in #13.
    assert storeys[17] == "Ground Floor" and storey_ids[17] == 13
    assert storeys[15] == "Ground Floor" and storey_ids[15] == 13
    assert storeys[20] == "Ground Floor" and storey_ids[20] == 13
    assert storeys[18] == "Ground Floor" and storey_ids[18] == 13
    assert storeys[19] == "Ground Floor" and storey_ids[19] == 13
    # Unnamed storey #14 falls back to its LongName 'First Floor'.
    assert storeys[21] == "First Floor" and storey_ids[21] == 14
    # Storeys themselves, higher spatial levels, and type definitions have NULL storey (no self-counting).
    assert storeys[13] is None and storeys[14] is None and storeys[12] is None and storeys[16] is None


def test_ifc_entities_title_caches_and_auto_indexes_key_columns(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    walls = "".join(f"#{i}=IFCWALL('0W{i}',$,'Wall {i}',$,$,$,$,'W-{i}');\n" for i in range(100, 160))
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#10=IFCBUILDINGSTOREY('0S0',$,'L0',$,$,$,$,$,.ELEMENT.,0.0);\n"
        + walls
        + "#200=IFCRELCONTAINEDINSPATIALSTRUCTURE('0R',$,$,$,("
        + ",".join(f"#{i}" for i in range(100, 160))
        + "),#10);\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "many_walls.ifc", ifc_text)
    readers, tools = load_reader_settings(), load_tool_settings()

    with SqlStore(data_dir, readers, tools, cache_dir, index_min_rows=50) as store:
        first = store.materialize(src)
        second = store.materialize(src)

    assert first.db_path == second.db_path
    ent_meta = next(t for t in first.tables if t.name == "ifc_entities")
    assert "entity_kind='instance'" in ent_meta.title and "schema IFC4" in ent_meta.title
    with closing(sqlite3.connect(f"{first.db_path.as_uri()}?mode=ro", uri=True)) as conn:
        idxs = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()]
    assert any("ifc_entities" in ix and "entity_id" in ix for ix in idxs)
    assert any("ifc_entities" in ix and "storey_id" in ix for ix in idxs)


def test_ifc_properties_extracts_single_complex_bounded_enum_list_and_units(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);\n"
        "#2=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);\n"
        "#3=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);\n"
        "#4=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'foot',#1);\n"
        "#5=IFCUNITASSIGNMENT((#1,#2));\n"
        "#10=IFCPROJECT('0P',$,'Proj',$,$,$,$,$,#5);\n"
        "#16=IFCWALLTYPE('0WT1',$,'WallType200',$,$,(#20),$,'WT-200',$,.STANDARD.);\n"
        "#17=IFCWALL('0W1',$,'North Wall',$,$,$,$,'W-01');\n"
        "#20=IFCPROPERTYSET('0PS0',$,'Pset_WallCommon',$,(#21));\n"
        "#21=IFCPROPERTYSINGLEVALUE('LoadBearing',$,IFCBOOLEAN(.T.),$);\n"
        "#30=IFCPROPERTYSET('0PS1',$,'Pset_WallCommon',$,(#31,#32,#33,#34,#35,#36,#37,#39));\n"
        "#31=IFCPROPERTYSINGLEVALUE('FireRating',$,IFCLABEL('REI90'),$);\n"
        "#32=IFCPROPERTYSINGLEVALUE('Thickness',$,IFCLENGTHMEASURE(250.0),$);\n"
        "#33=IFCPROPERTYSINGLEVALUE('ImperialSpan',$,IFCLENGTHMEASURE(10.0),#4);\n"
        "#34=IFCPROPERTYENUMERATEDVALUE('Status',$,(IFCLABEL('Existing'),IFCLABEL('Protected')),$);\n"
        "#35=IFCPROPERTYBOUNDEDVALUE('ThermalLimit',$,IFCREAL(0.28),IFCREAL(0.18),$,IFCREAL(0.22));\n"
        "#36=IFCPROPERTYLISTVALUE('Inspectors',$,(IFCTEXT('Team A'),IFCTEXT('Team B')),$);\n"
        "#37=IFCCOMPLEXPROPERTY('Acoustic',$,'Sound',(#38));\n"
        "#38=IFCPROPERTYSINGLEVALUE('Rw',$,IFCINTEGER(52),$);\n"
        "#39=IFCPROPERTYSINGLEVALUE('UnsetProp',$,$,$);\n"
        "#40=IFCRELDEFINESBYPROPERTIES('0R1',$,$,$,(#17),#30);\n"
        "#41=IFCRELDEFINESBYTYPE('0R2',$,$,$,(#17),#16);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "props.ifc", ifc_text)
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        mat = store.materialize(src)
        by_name = {t.name: t for t in mat.tables}
        assert "ifc_properties" in by_name
        pmeta = by_name["ifc_properties"]
        assert "COUNT(DISTINCT entity_id)" in pmeta.title
        assert [c.name for c in pmeta.columns] == [
            "_row", "entity_id", "pset_name", "prop_name", "value_text", "value_num", "unit",
        ]
        with closing(sqlite3.connect(f"{mat.db_path.as_uri()}?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT _row, entity_id, pset_name, prop_name, value_text, value_num, unit "
                "FROM ifc_properties ORDER BY entity_id, prop_name"
            ).fetchall()

    by_key = {(r[1], r[3]): r for r in rows}
    # Type property stays on type entity_id=16 (not duplicated onto instance 17).
    assert by_key[(16, "LoadBearing")] == (16, 16, "Pset_WallCommon", "LoadBearing", "TRUE", None, None)
    assert (17, "LoadBearing") not in by_key
    # Instance properties on entity_id=17.
    assert by_key[(17, "FireRating")] == (17, 17, "Pset_WallCommon", "FireRating", "REI90", None, None)
    assert by_key[(17, "Thickness")] == (17, 17, "Pset_WallCommon", "Thickness", "250", 250.0, "mm")
    assert by_key[(17, "ImperialSpan")] == (17, 17, "Pset_WallCommon", "ImperialSpan", "10", 10.0, "foot")
    assert by_key[(17, "Status")] == (17, 17, "Pset_WallCommon", "Status", "Existing, Protected", None, None)
    assert by_key[(17, "ThermalLimit")] == (17, 17, "Pset_WallCommon", "ThermalLimit", "0.18..0.28", 0.22, None)
    assert by_key[(17, "Inspectors")] == (17, 17, "Pset_WallCommon", "Inspectors", "Team A, Team B", None, None)
    assert by_key[(17, "Acoustic.Rw")] == (17, 17, "Pset_WallCommon", "Acoustic.Rw", "52", 52.0, None)
    assert (17, "UnsetProp") not in by_key


def test_ifc_quantities_extracts_all_kinds_and_resolves_project_and_explicit_units(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
        "#2=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);\n"
        "#3=IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.);\n"
        "#4=IFCSIUNIT(*,.MASSUNIT.,.KILO.,.GRAM.);\n"
        "#5=IFCSIUNIT(*,.TIMEUNIT.,$,.SECOND.);\n"
        "#6=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);\n"
        "#7=IFCCONVERSIONBASEDUNIT(#6,.LENGTHUNIT.,'foot',#1);\n"
        "#8=IFCUNITASSIGNMENT((#1,#2,#3,#4,#5));\n"
        "#10=IFCPROJECT('0P',$,'Proj',$,$,$,$,$,#8);\n"
        "#20=IFCWALL('0W1',$,'South Wall',$,$,$,$,'W-S');\n"
        "#30=IFCELEMENTQUANTITY('0QS1',$,'Qto_WallBaseQuantities',$,$,(#31,#32,#33,#34,#35,#36,#37,#38,#40));\n"
        "#31=IFCQUANTITYLENGTH('Length',$,$,12.5,$);\n"
        "#32=IFCQUANTITYAREA('NetSideArea',$,$,37.5,$);\n"
        "#33=IFCQUANTITYVOLUME('NetVolume',$,$,7.5,$);\n"
        "#34=IFCQUANTITYCOUNT('Layers',$,$,2,$);\n"
        "#35=IFCQUANTITYWEIGHT('GrossWeight',$,$,1450.0,$);\n"
        "#36=IFCQUANTITYTIME('InstallTime',$,$,3600.0,$);\n"
        "#37=IFCQUANTITYLENGTH('AltSpan',$,#7,41.0,$);\n"
        "#38=IFCPHYSICALCOMPLEXQUANTITY('Frame',$,(#39),'Detail',$,$);\n"
        "#39=IFCQUANTITYLENGTH('Depth',$,$,0.25,$);\n"
        "#40=IFCQUANTITYNUMBER('Ratio',$,$,1.25,$);\n"
        "#50=IFCRELDEFINESBYPROPERTIES('0R1',$,$,$,(#20),#30);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "qtos.ifc", ifc_text)
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        mat = store.materialize(src)
        by_name = {t.name: t for t in mat.tables}
        assert "ifc_quantities" in by_name
        qmeta = by_name["ifc_quantities"]
        assert "not computed from geometry" in qmeta.title
        assert [c.name for c in qmeta.columns] == [
            "_row", "entity_id", "qset_name", "quantity_name", "quantity_kind", "value", "unit",
        ]
        with closing(sqlite3.connect(f"{mat.db_path.as_uri()}?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT _row, entity_id, qset_name, quantity_name, quantity_kind, value, unit "
                "FROM ifc_quantities ORDER BY quantity_name"
            ).fetchall()

    by_q = {r[3]: r for r in rows}
    assert by_q["Length"] == (20, 20, "Qto_WallBaseQuantities", "Length", "length", 12.5, "m")
    assert by_q["NetSideArea"] == (20, 20, "Qto_WallBaseQuantities", "NetSideArea", "area", 37.5, "m2")
    assert by_q["NetVolume"] == (20, 20, "Qto_WallBaseQuantities", "NetVolume", "volume", 7.5, "m3")
    assert by_q["Layers"] == (20, 20, "Qto_WallBaseQuantities", "Layers", "count", 2.0, None)
    assert by_q["GrossWeight"] == (20, 20, "Qto_WallBaseQuantities", "GrossWeight", "weight", 1450.0, "kg")
    assert by_q["InstallTime"] == (20, 20, "Qto_WallBaseQuantities", "InstallTime", "time", 3600.0, "s")
    assert by_q["AltSpan"] == (20, 20, "Qto_WallBaseQuantities", "AltSpan", "length", 41.0, "foot")
    assert by_q["Frame.Depth"] == (20, 20, "Qto_WallBaseQuantities", "Frame.Depth", "length", 0.25, "m")
    assert by_q["Ratio"] == (20, 20, "Qto_WallBaseQuantities", "Ratio", "number", 1.25, None)


def test_ifc_quantities_does_not_compute_absent_quantities_from_geometry(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#2=IFCAXIS2PLACEMENT3D(#1,$,$);\n"
        "#3=IFCRECTANGLEPROFILEDEF(.AREA.,$,#2,10.0,0.3);\n"
        "#4=IFCDIRECTION((0.,0.,1.));\n"
        "#5=IFCEXTRUDEDAREASOLID(#3,#2,#4,3.0);\n"
        "#6=IFCWALL('0W1',$,'Geometry Only Wall',$,$,$,$,'W-G');\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "geom_no_qto.ifc", ifc_text)
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        mat = store.materialize(src)
        qmeta = next(t for t in mat.tables if t.name == "ifc_quantities")
        assert qmeta.row_count == 0
        assert qmeta.sample_row == 6  # resolvable semantic wall #6, never skipped #1!
        with closing(sqlite3.connect(f"{mat.db_path.as_uri()}?mode=ro", uri=True)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM ifc_quantities").fetchone() == (0,)


def test_ifc_relations_materializes_containment_aggregation_nesting_typing_and_openings(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#10=IFCBUILDING('0B',$,'Main Hall',$,$,$,$,$,.ELEMENT.,$,$,$);\n"
        "#11=IFCBUILDINGSTOREY('0S',$,'Ground Floor',$,$,$,$,$,.ELEMENT.,0.0);\n"
        "#12=IFCSPACE('0Sp',$,'Lobby',$,$,$,$,$,.ELEMENT.,.INTERNAL.,0.0);\n"
        "#13=IFCWALLTYPE('0WT',$,'WallType200',$,$,$,$,$,$,.STANDARD.);\n"
        "#14=IFCWALL('0W',$,'North Wall',$,$,$,$,'W-1');\n"
        "#15=IFCOPENINGELEMENT('0O',$,'Door Opening',$,$,$,$,'O-1');\n"
        "#16=IFCDOOR('0D',$,'Front Door',$,$,$,$,'D-1',2.1,1.0);\n"
        "#20=IFCRELAGGREGATES('0R1',$,$,$,#10,(#11));\n"
        "#21=IFCRELNESTS('0R2',$,$,$,#11,(#12));\n"
        "#22=IFCRELCONTAINEDINSPATIALSTRUCTURE('0R3',$,$,$,(#14),#11);\n"
        "#23=IFCRELDEFINESBYTYPE('0R4',$,$,$,(#14),#13);\n"
        "#24=IFCRELVOIDSELEMENT('0R5',$,$,$,#14,#15);\n"
        "#25=IFCRELFILLSELEMENT('0R6',$,$,$,#15,#16);\n"
        "#26=IFCRELAGGREGATES('0R7',$,$,$,#99999,(#10));\n"
        "#27=IFCRELAGGREGATES('0R8',$,$,$,#10,(#99998));\n"
        "#28=IFCRELAGGREGATES('0R9',$,$,$,#99997,(#99996));\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "rels.ifc", ifc_text)
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        mat = store.materialize(src)
        by_name = {t.name: t for t in mat.tables}
        assert "ifc_relations" in by_name
        rmeta = by_name["ifc_relations"]
        assert "Do NOT count edges as distinct objects" in rmeta.title
        assert [c.name for c in rmeta.columns] == [
            "_row", "rel_type", "parent_id", "child_id", "parent_type", "child_type", "parent_name", "child_name",
        ]
        with closing(sqlite3.connect(f"{mat.db_path.as_uri()}?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT _row, rel_type, parent_id, child_id, parent_type, child_type, parent_name, child_name "
                "FROM ifc_relations ORDER BY rel_type, parent_id, child_id"
            ).fetchall()

    expected = {
        (11, "IFCRELAGGREGATES", 10, 11, "IFCBUILDING", "IFCBUILDINGSTOREY", "Main Hall", "Ground Floor"),
        (10, "IFCRELAGGREGATES", 99999, 10, None, "IFCBUILDING", None, "Main Hall"),
        (10, "IFCRELAGGREGATES", 10, 99998, "IFCBUILDING", None, "Main Hall", None),
        (12, "IFCRELNESTS", 11, 12, "IFCBUILDINGSTOREY", "IFCSPACE", "Ground Floor", "Lobby"),
        (14, "IFCRELCONTAINEDINSPATIALSTRUCTURE", 11, 14, "IFCBUILDINGSTOREY", "IFCWALL", "Ground Floor", "North Wall"),
        (14, "IFCRELDEFINESBYTYPE", 13, 14, "IFCWALLTYPE", "IFCWALL", "WallType200", "North Wall"),
        (15, "IFCRELVOIDSELEMENT", 14, 15, "IFCWALL", "IFCOPENINGELEMENT", "North Wall", "Door Opening"),
        (16, "IFCRELFILLSELEMENT", 15, 16, "IFCOPENINGELEMENT", "IFCDOOR", "Door Opening", "Front Door"),
    }
    assert set(rows) == expected


def test_ifc_broken_step_record_raises_damaged_without_corrupt_cache(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    broken = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('0W1',$,'Wall',$,$,$,$,$);\n"
        "#2=IFCWALL('unclosed_string\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "broken.ifc", broken)
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), cache_dir) as store:
        with pytest.raises(ReadError) as exc_info:
            store.materialize(src)
    assert exc_info.value.kind == "damaged"
    sql_dir = cache_dir / "sql"
    assert not list(sql_dir.glob("*.sqlite")) and not list(sql_dir.glob("*.tmp"))


def test_ifc_unknown_ifc_schema_header_materializes_and_non_ifc_step_is_unsupported(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    unknown_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC99_FUTURE'));\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('0W1',$,'Future Wall',$,$,$,$,'FW-1');\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    non_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('UNKNOWN_CAD_SCHEMA'));\nENDSEC;\nDATA;\n"
        "#1=PART('X');\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src_future = _make_ifc_source(data_dir, "future.ifc", unknown_ifc, source_id="S_FUT")
    src_other = _make_ifc_source(data_dir, "other.stp", non_ifc, source_id="S_OTH")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        mat = store.materialize(src_future)
        ent_meta = next(t for t in mat.tables if t.name == "ifc_entities")
        assert ent_meta.row_count == 1
        assert "schema IFC99_FUTURE" in ent_meta.title
        with pytest.raises(ReadError) as exc_info:
            store.materialize(src_other)
    assert exc_info.value.kind == "unsupported"


def test_ifc_exceeding_size_and_record_limits_raises_too_large(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#10=IFCBUILDINGSTOREY('0S',$,'L0',$,$,$,$,$,.ELEMENT.,0.0);\n"
        "#11=IFCWALL('0W1',$,'Wall 1',$,$,$,$,'W-1');\n"
        "#12=IFCWALL('0W2',$,'Wall 2',$,$,$,$,'W-2');\n"
        "#20=IFCPROPERTYSET('0PS',$,'Pset',$,(#21,#22));\n"
        "#21=IFCPROPERTYSINGLEVALUE('A',$,IFCLABEL('1'),$);\n"
        "#22=IFCPROPERTYSINGLEVALUE('B',$,IFCLABEL('2'),$);\n"
        "#30=IFCELEMENTQUANTITY('0QS',$,'Qto',$,$,(#31,#32));\n"
        "#31=IFCQUANTITYLENGTH('L',$,$,5.0,$);\n"
        "#32=IFCQUANTITYAREA('A',$,$,15.0,$);\n"
        "#40=IFCRELDEFINESBYPROPERTIES('0RP1',$,$,$,(#11),#20);\n"
        "#41=IFCRELDEFINESBYPROPERTIES('0RP2',$,$,$,(#11),#30);\n"
        "#42=IFCRELCONTAINEDINSPATIALSTRUCTURE('0RC',$,$,$,(#11,#12),#10);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "limited.ifc", ifc_text)
    readers = load_reader_settings()
    tools = load_tool_settings()
    answering = load_answering_settings()
    assert answering.sql_ifc_max_entities > 0

    # Reader byte limit
    small_bytes = replace(readers, max_ifc_bytes=len(ifc_text.encode("utf-8")) - 1)
    with SqlStore(data_dir, small_bytes, tools, None) as store:
        with pytest.raises(ReadError) as err_b:
            store.materialize(src)
    assert err_b.value.kind == "too_large"

    # Reader STEP entity limit
    small_step = replace(readers, max_ifc_entities=5)
    with SqlStore(data_dir, small_step, tools, None) as store:
        with pytest.raises(ReadError) as err_s:
            store.materialize(src)
    assert err_s.value.kind == "too_large"

    # SQL IFC table row limits: entities (3 > 2), properties (2 > 1), quantities (2 > 1), relations (2 > 1)
    for kw in (
        {"ifc_max_entities": 2},
        {"ifc_max_properties": 1},
        {"ifc_max_quantities": 1},
        {"ifc_max_relations": 1},
    ):
        with SqlStore(data_dir, readers, tools, None, **kw) as store:
            with pytest.raises(ReadError) as err_cap:
                store.materialize(src)
        assert err_cap.value.kind == "too_large"


def test_ifc_empty_model_raises_damaged_and_geometry_only_model_returns_no_tables(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    empty_data = "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"
    geom_only = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src_empty = _make_ifc_source(data_dir, "empty.ifc", empty_data, source_id="S_EMPTY")
    src_geom = _make_ifc_source(data_dir, "geom_only.ifc", geom_only, source_id="S_GEOM")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        with pytest.raises(ReadError) as err_empty:
            store.materialize(src_empty)
        assert err_empty.value.kind == "damaged"
        mat_geom = store.materialize(src_geom)
        assert mat_geom.db_path is None and mat_geom.tables == ()


def test_ifc_end_to_end_sql_session_schema_and_verified_evidence_lines(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
        "#2=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);\n"
        "#3=IFCUNITASSIGNMENT((#1,#2));\n"
        "#10=IFCPROJECT('0P',$,'Civic Hall',$,$,$,$,$,#3);\n"
        "#11=IFCBUILDINGSTOREY('0S0',$,'Ground Floor',$,$,$,$,'L0',.ELEMENT.,0.0);\n"
        "#12=IFCWALLTYPE('0WT1',$,'WallTypeA',$,$,(#20),$,'WT-A',$,.STANDARD.);\n"
        "#13=IFCWALL('0W1',$,'North Wall',$,$,$,$,'W-01');\n"
        "#14=IFCWALL('0W2',$,'East Wall',$,$,$,$,'W-02');\n"
        "#15=IFCOPENINGELEMENT('0O1',$,'Main Opening',$,$,$,$,'O-01');\n"
        "#16=IFCDOOR('0D1',$,'Main Door',$,$,$,$,'D-01',2.1,1.0);\n"
        "#20=IFCPROPERTYSET('0PS0',$,'Pset_WallCommon',$,(#21));\n"
        "#21=IFCPROPERTYSINGLEVALUE('LoadBearing',$,IFCBOOLEAN(.T.),$);\n"
        "#22=IFCPROPERTYSET('0PS1',$,'Pset_WallCommon',$,(#23));\n"
        "#23=IFCPROPERTYSINGLEVALUE('FireRating',$,IFCLABEL('REI90'),$);\n"
        "#30=IFCELEMENTQUANTITY('0QS1',$,'Qto_WallBaseQuantities',$,$,(#31));\n"
        "#31=IFCQUANTITYAREA('NetSideArea',$,$,37.5,$);\n"
        "#32=IFCELEMENTQUANTITY('0QS2',$,'Qto_WallBaseQuantities',$,$,(#33));\n"
        "#33=IFCQUANTITYAREA('NetSideArea',$,$,22.5,$);\n"
        "#40=IFCRELCONTAINEDINSPATIALSTRUCTURE('0R1',$,$,$,(#13,#14),#11);\n"
        "#41=IFCRELDEFINESBYTYPE('0R2',$,$,$,(#13,#14),#12);\n"
        "#42=IFCRELDEFINESBYPROPERTIES('0R3',$,$,$,(#13),#22);\n"
        "#43=IFCRELDEFINESBYPROPERTIES('0R4',$,$,$,(#13),#30);\n"
        "#44=IFCRELDEFINESBYPROPERTIES('0R5',$,$,$,(#14),#32);\n"
        "#45=IFCRELVOIDSELEMENT('0R6',$,$,$,#13,#15);\n"
        "#46=IFCRELFILLSELEMENT('0R7',$,$,$,#15,#16);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    no_qto_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#5=IFCWALL('0W9',$,'Plain Wall',$,$,$,$,'W-9');\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "civic_hall.ifc", ifc_text, source_id="S_HALL")
    src_no_qto = _make_ifc_source(data_dir, "plain.ifc", no_qto_ifc, source_id="S_PLAIN")
    readers, tools = load_reader_settings(), load_tool_settings()
    sources_map = {"S_HALL": src, "S_PLAIN": src_no_qto}

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat = store.materialize(src)
        mat_plain = store.materialize(src_no_qto)

        with SqlSession([("S1", mat)], max_rows=50, timeout_ms=2000) as session:
            schema = render_schema(
                session, "How many walls and total wall area on Ground Floor?",
                load_packing_settings(), max_tokens=4000, sample_rows=2,
            )
            assert "ifc_entities" in schema.text and "ifc_properties" in schema.text
            assert "ifc_quantities" in schema.text and "ifc_relations" in schema.text
            assert "Values of entity_kind: instance, type" in schema.text
            assert "entity_kind='instance'" in schema.text

            r_walls = session.execute(
                "SELECT _row, entity_id, global_id, name FROM ifc_entities "
                "WHERE entity_kind = 'instance' AND ifc_type = 'IFCWALL' ORDER BY entity_id"
            )
            assert r_walls.ok and r_walls.rows == ((13, 13, "0W1", "North Wall"), (14, 14, "0W2", "East Wall"))

            r_prop = session.execute(
                "SELECT _row, entity_id, prop_name, value_text FROM ifc_properties WHERE prop_name = 'FireRating'"
            )
            assert r_prop.ok and r_prop.rows == ((13, 13, "FireRating", "REI90"),)

            r_area = session.execute(
                "SELECT SUM(q.value), q.unit FROM ifc_entities e JOIN ifc_quantities q ON e.entity_id = q.entity_id "
                "WHERE e.entity_kind = 'instance' AND e.storey = 'Ground Floor' AND q.quantity_kind = 'area' "
                "GROUP BY q.unit"
            )
            assert r_area.ok and r_area.rows == ((60.0, "m2"),)

            r_rel = session.execute(
                "SELECT _row, parent_name, child_name FROM ifc_relations WHERE rel_type = 'IFCRELFILLSELEMENT'"
            )
            assert r_rel.ok and r_rel.rows == ((16, "Main Opening", "Main Door"),)

            lines = session.evidence_lines(sources_map, max_citations=6, max_claim_chars=200)
            assert len(lines) >= 3
            assert any("civic_hall.ifc, entity #13 |" in ln for ln in lines)
            assert any("civic_hall.ifc, entity #16 |" in ln for ln in lines)
            for line in lines:
                assert evidence_problem(line, sources_map, data_dir, readers) is None, line

        # Empty ifc_quantities aggregate still resolves cleanly via sample_row=5 (never skipped #1).
        with SqlSession([("S2", mat_plain)], max_rows=50, timeout_ms=2000) as session2:
            r_zero = session2.execute("SELECT COUNT(*) FROM ifc_quantities")
            assert r_zero.ok and r_zero.rows == ((0,),)
            lines2 = session2.evidence_lines(sources_map, max_citations=6, max_claim_chars=200)
            assert len(lines2) == 1 and "plain.ifc, entity #5 |" in lines2[0]
            assert evidence_problem(lines2[0], sources_map, data_dir, readers) is None, lines2[0]


def test_ifc_inside_zip_archive_materializes_and_verifies_member_entity_evidence(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#10=IFCBUILDINGSTOREY('0S',$,'Level 0',$,$,$,$,$,.ELEMENT.,0.0);\n"
        "#11=IFCWALL('0W',$,'Zip Wall',$,$,$,$,'W-Z');\n"
        "#12=IFCRELCONTAINEDINSPATIALSTRUCTURE('0R',$,$,$,(#11),#10);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("models/hall.ifc", ifc_text)
        zf.writestr("README.txt", "Model overview notes.\nSecond line.\n")
    src = _make_ifc_source(data_dir, "bundle.zip", buf.getvalue(), source_id="S_ZIP_IFC")
    readers, tools = load_reader_settings(), load_tool_settings()
    sources_map = {"S_ZIP_IFC": src}

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat = store.materialize(src)
        assert mat.has_documents is True
        assert {t.name for t in mat.tables} == {"ifc_entities", "ifc_properties", "ifc_quantities", "ifc_relations"}
        assert all(t.locator_kind == "member_entity" and t.member_path == "models/hall.ifc" for t in mat.tables)
        with SqlSession([("S1", mat)], max_rows=50, timeout_ms=2000) as session:
            res = session.execute("SELECT _row, name, storey FROM ifc_entities WHERE entity_id = 11")
            assert res.ok and res.rows == ((11, "Zip Wall", "Level 0"),)
            lines = session.evidence_lines(sources_map, max_citations=6, max_claim_chars=200)
            assert len(lines) == 1 and 'member "models/hall.ifc", entity #11' in lines[0]
            assert evidence_problem(lines[0], sources_map, data_dir, readers) is None, lines[0]


def test_ifc_unit_fallbacks_derived_units_cycles_dangling_and_misc_branches(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    # Covers: standalone IFCUNITASSIGNMENT (no IFCPROJECT link), IFCSIUNIT unknown prefix/unit fallback,
    # IFCDERIVEDUNIT (user-defined & named & empty), unknown unit entity, dangling unit ref,
    # non-root entity, extra IFCREL* filtered from ifc_entities, cyclic & deep spatial chains,
    # tuple RelatingPropertyDefinition, duplicate pset assignment, dangling/diamond/unnamed/empty/unknown props & qtos,
    # and IFCREL* with unset $ refs.
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCSIUNIT(*,.CUSTOMUNIT.,.WEIRD.,.WIDGET.);\n"
        "#2=IFCSIUNIT(*,.OTHERUNIT.,$,.GADGET.);\n"
        "#3=IFCDERIVEDUNIT((#1),.THERMALTRANSMITTANCEUNIT.,$);\n"
        "#4=IFCDERIVEDUNIT((#1),.USERDEFINED.,'W/m2K');\n"
        "#5=IFCDERIVEDUNIT((#1),.USERDEFINED.,$);\n"
        "#6=IFCMATERIAL('NotAUnit',$,$);\n"
        "#7=IFCUNITASSIGNMENT((#99991,#1,#2,#3,#4,#5,#6));\n"
        "#8=IFCPROJECT('0P',$,'NoUnitProj',$,$,$,$,$,#99992);\n"
        "#10=IFCWALL('0W1',$,'Wall A',$,$,$,$,'W-A');\n"
        "#11=IFCWALL('0W2',$,'Wall B',$,$,$,$,'W-B');\n"
        "#12=IFCWALL('0W3',$,'Wall C',$,$,$,$,'W-C');\n"
        "#13=IFCMATERIALPROFILE('ShortNonRoot',$,#6);\n"
        "#14=IFCRELSPACEBOUNDARY('0RSB',$,$,$,#10,#11,$,$,.PHYSICAL.,.INTERNAL.);\n"
        "#15=IFCWALL('0W4',$,'Wall D',$,$,$,$,'W-D');\n"
        "#16=IFCWALL('0W5',$,'Wall E',$,$,$,$,'W-E');\n"
        "#20=IFCPROPERTYSET('0PS1',$,'Pset_Edge',$,(#99993,#21,#21,#22,#23,#24,#25,#26,#27,#28,#29));\n"
        "#21=IFCPROPERTYSINGLEVALUE('UValue',$,IFCLABEL('0.22'),#4);\n"
        "#22=IFCPROPERTYSINGLEVALUE('',$,IFCLABEL('ignored'),$);\n"
        "#23=IFCPROPERTYBOUNDEDVALUE('EmptyBound',$,$,$,$,$);\n"
        "#24=IFCPROPERTYENUMERATEDVALUE('EmptyEnum',$,$,$);\n"
        "#25=IFCPROPERTYLISTVALUE('EmptyList',$,$,$);\n"
        "#26=IFCPROPERTYLISTVALUE('WithDerived',$,(IFCTEXT('x')),#3);\n"
        "#27=IFCPROPERTYSINGLEVALUE('BadUnit',$,IFCLABEL('v'),#6);\n"
        "#28=IFCMATERIAL('UnknownPropItem',$,$);\n"
        "#29=IFCPROPERTYBOUNDEDVALUE('MinOnly',$,$,IFCLENGTHMEASURE(1.5),#1,$);\n"
        "#30=IFCELEMENTQUANTITY('0QS1',$,'Qto_Edge',$,$,(#99994,#31,#31,#32,#33));\n"
        "#31=IFCQUANTITYLENGTH('ValidLen',$,#2,4.0,$);\n"
        "#32=IFCQUANTITYLENGTH('MissingVal',$,$,$,$);\n"
        "#33=IFCMATERIAL('UnknownQtyItem',$,$);\n"
        "#40=IFCRELDEFINESBYPROPERTIES('0R1',$,$,$,(#10,#99995),(#20,#30));\n"
        "#41=IFCRELDEFINESBYPROPERTIES('0R2',$,$,$,(#10),#20);\n"
        "#42=IFCRELDEFINESBYPROPERTIES('0R3',$,$,$,(#10),$);\n"
        "#43=IFCRELAGGREGATES('0RCyc1',$,$,$,#10,(#11));\n"
        "#44=IFCRELAGGREGATES('0RCyc2',$,$,$,#11,(#10));\n"
        "#45=IFCRELAGGREGATES('0RDeep1',$,$,$,#12,(#13));\n"
        "#46=IFCRELCONTAINEDINSPATIALSTRUCTURE('0RNoParent',$,$,$,(#10),$);\n"
        "#47=IFCRELVOIDSELEMENT('0RNoOpen',$,$,$,#10,$);\n"
        "#48=IFCRELAGGREGATES('0RDeep2',$,$,$,#15,(#12));\n"
        "#49=IFCRELAGGREGATES('0RDeep3',$,$,$,#16,(#15));\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    src = _make_ifc_source(data_dir, "edge_cases.ifc", ifc_text)
    readers = replace(load_reader_settings(), max_markup_depth=3)
    with SqlStore(data_dir, readers, load_tool_settings(), None) as store:
        mat = store.materialize(src)
        with closing(sqlite3.connect(f"{mat.db_path.as_uri()}?mode=ro", uri=True)) as conn:
            eids = {r[0] for r in conn.execute("SELECT entity_id FROM ifc_entities").fetchall()}
            assert 14 not in eids and 13 in eids
            non_root = conn.execute("SELECT name, global_id FROM ifc_entities WHERE entity_id = 13").fetchone()
            assert non_root == ("ShortNonRoot", None)
            props = {
                r[0]: (r[1], r[2])
                for r in conn.execute("SELECT prop_name, value_text, unit FROM ifc_properties").fetchall()
            }
            assert props == {
                "UValue": ("0.22", "W/m2K"),
                "WithDerived": ("x", "THERMALTRANSMITTANCEUNIT"),
                "BadUnit": ("v", None),
                "MinOnly": ("1.5..", "WEIRD WIDGET"),
            }
            qtos = conn.execute("SELECT quantity_name, value, unit FROM ifc_quantities").fetchall()
            assert qtos == [("ValidLen", 4.0, "GADGET")]

    # Direct materialize_ifc call on header-less STEP model (no FILE_SCHEMA) -> title omits 'schema' suffix.
    no_schema = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('0W',$,'Headerless',$,$,$,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode("utf-8")
    with closing(sqlite3.connect(":memory:")) as mem_conn:
        mem_conn.execute(_META_DDL)
        tables = materialize_ifc(mem_conn, Input.from_bytes(no_schema, "nohdr.ifc"), load_reader_settings(), set())
    assert "schema" not in tables[0].title
