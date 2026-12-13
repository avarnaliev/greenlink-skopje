"""Synthetic IFC model and requirements workbook for the tests of the IFC family (K11, 1.12.2026): invented data."""

import zipfile
from dataclasses import replace
from pathlib import Path

from genai_skopje.answering.config import load_run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.by_part import part_facts_retried, sure_kinds_of
from genai_skopje.families.parts import split_parts
from genai_skopje.ifcfam.provider import IfcProvider
from genai_skopje.locators import parse_locator

CONTEXT = (
    "Invented IFC export with a rules sheet beside it. Room ids sit in IfcSpace.Name; flat ids sit in "
    "Bldg_Room.Room_Suite. World coordinates are metres. A footprint is the XY projection of a 3D body, holes left "
    "out; a bounding rectangle follows the XY axes. A text in Bldg_Room.Room_Area is an area in m² only when digits "
    "surround one comma; any other text is invalid. Round each computed result to two decimals."
)


def _rect_brep(base_id: int, x0: float, y0: float, x1: float, y1: float, z0: float, z1: float) -> tuple[list[str], int]:
    """Emit a minimal IfcFacetedBrep box (bottom + top faces in XY) starting at `base_id`."""
    p0, p1, p2, p3 = base_id, base_id + 1, base_id + 2, base_id + 3
    p4, p5, p6, p7 = base_id + 4, base_id + 5, base_id + 6, base_id + 7
    l0, l1 = base_id + 8, base_id + 9
    b0, b1 = base_id + 10, base_id + 11
    f0, f1 = base_id + 12, base_id + 13
    sh = base_id + 14
    brep = base_id + 15
    rep = base_id + 16
    pds = base_id + 17
    lines = [
        f"#{p0}=IFCCARTESIANPOINT(({x0},{y0},{z0}));",
        f"#{p1}=IFCCARTESIANPOINT(({x1},{y0},{z0}));",
        f"#{p2}=IFCCARTESIANPOINT(({x1},{y1},{z0}));",
        f"#{p3}=IFCCARTESIANPOINT(({x0},{y1},{z0}));",
        f"#{p4}=IFCCARTESIANPOINT(({x0},{y0},{z1}));",
        f"#{p5}=IFCCARTESIANPOINT(({x1},{y0},{z1}));",
        f"#{p6}=IFCCARTESIANPOINT(({x1},{y1},{z1}));",
        f"#{p7}=IFCCARTESIANPOINT(({x0},{y1},{z1}));",
        f"#{l0}=IFCPOLYLOOP((#{p0},#{p1},#{p2},#{p3}));",
        f"#{l1}=IFCPOLYLOOP((#{p4},#{p5},#{p6},#{p7}));",
        f"#{b0}=IFCFACEOUTERBOUND(#{l0},.T.);",
        f"#{b1}=IFCFACEOUTERBOUND(#{l1},.T.);",
        f"#{f0}=IFCFACE((#{b0}));",
        f"#{f1}=IFCFACE((#{b1}));",
        f"#{sh}=IFCCLOSEDSHELL((#{f0},#{f1}));",
        f"#{brep}=IFCFACETEDBREP(#{sh});",
        f"#{rep}=IFCSHAPEREPRESENTATION(#20,'Body','Brep',(#{brep}));",
        f"#{pds}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{rep}));",
    ]
    return lines, pds


def _lshape_brep(base_id: int) -> tuple[list[str], int]:
    """L-shaped footprint in mm: 4000x3000 minus 2000x1000 = 10.00 m²; AABB = 12.00 m² (+20.00%)."""
    pts = [(0, 0, 0), (4000, 0, 0), (4000, 2000, 0), (2000, 2000, 0), (2000, 3000, 0), (0, 3000, 0)]
    pts_top = [(x, y, 2800) for x, y, _ in pts]
    lines = []
    bot_ids = []
    top_ids = []
    cur = base_id
    for x, y, z in pts:
        lines.append(f"#{cur}=IFCCARTESIANPOINT(({x},{y},{z}));")
        bot_ids.append(cur)
        cur += 1
    for x, y, z in pts_top:
        lines.append(f"#{cur}=IFCCARTESIANPOINT(({x},{y},{z}));")
        top_ids.append(cur)
        cur += 1
    l0, l1 = cur, cur + 1
    b0, b1 = cur + 2, cur + 3
    f0, f1 = cur + 4, cur + 5
    sh, brep, rep, pds = cur + 6, cur + 7, cur + 8, cur + 9
    lines.extend([
        f"#{l0}=IFCPOLYLOOP(({','.join(f'#{i}' for i in bot_ids)}));",
        f"#{l1}=IFCPOLYLOOP(({','.join(f'#{i}' for i in top_ids)}));",
        f"#{b0}=IFCFACEOUTERBOUND(#{l0},.T.);",
        f"#{b1}=IFCFACEOUTERBOUND(#{l1},.T.);",
        f"#{f0}=IFCFACE((#{b0}));",
        f"#{f1}=IFCFACE((#{b1}));",
        f"#{sh}=IFCCLOSEDSHELL((#{f0},#{f1}));",
        f"#{brep}=IFCFACETEDBREP(#{sh});",
        f"#{rep}=IFCSHAPEREPRESENTATION(#20,'Body','Brep',(#{brep}));",
        f"#{pds}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{rep}));",
    ])
    return lines, pds


def _write_synthetic_ifc(path: Path) -> None:
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('ViewDefinition [CoordinationView_V2.0]','Option [Quantities export: no]'),'2;1');",
        "FILE_NAME('synthetic.ifc','2026-01-01T00:00:00',('Author'),('Org'),'Preproc','App','');",
        "FILE_SCHEMA(('IFC2X3'));",
        "ENDSEC;",
        "DATA;",
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
        "#2=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);",
        "#3=IFCUNITASSIGNMENT((#1,#2));",
        "#10=IFCPROJECT('0001',$,'North Wing Annex',$,$,$,'ConceptDesign',$,#3);",
        "#20=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#21,$);",
        "#21=IFCAXIS2PLACEMENT3D(#22,$,$);",
        "#22=IFCCARTESIANPOINT((0.,0.,0.));",
        # Site at Z = +5000 mm (+5.00 m)
        "#30=IFCCARTESIANPOINT((0.,0.,5000.));",
        "#31=IFCAXIS2PLACEMENT3D(#30,$,$);",
        "#32=IFCLOCALPLACEMENT($,#31);",
        "#33=IFCSITE('0002',$,'Site',$,$,#32,$,$,.ELEMENT.,$,$,$,$,$);",
        "#34=IFCLOCALPLACEMENT(#32,#21);",
        "#35=IFCBUILDING('0003',$,'Annex',$,$,#34,$,$,.ELEMENT.,$,$,$);",
        # Storeys: Basement (-2500), GroundFloor (0), RoofDeck (4000)
        "#40=IFCCARTESIANPOINT((0.,0.,-2500.));",
        "#41=IFCAXIS2PLACEMENT3D(#40,$,$);",
        "#42=IFCLOCALPLACEMENT(#34,#41);",
        "#43=IFCBUILDINGSTOREY('0004',$,'Basement',$,$,#42,$,$,.ELEMENT.,-2500.);",
        "#44=IFCLOCALPLACEMENT(#34,#21);",
        "#45=IFCBUILDINGSTOREY('0005',$,'GroundFloor',$,$,#44,$,$,.ELEMENT.,0.);",
        "#46=IFCCARTESIANPOINT((0.,0.,4000.));",
        "#47=IFCAXIS2PLACEMENT3D(#46,$,$);",
        "#48=IFCLOCALPLACEMENT(#34,#47);",
        "#49=IFCBUILDINGSTOREY('0006',$,'RoofDeck',$,$,#48,$,$,.ELEMENT.,4000.);",
        # Roof elements contained in RoofDeck
        "#50=IFCROOF('0007',$,'MainRoof',$,$,#48,$,$,.FLAT_ROOF.);",
        "#51=IFCROOF('0008',$,'SideRoof',$,$,#48,$,$,.FLAT_ROOF.);",
        "#52=IFCRELCONTAINEDINSPATIALSTRUCTURE('0009',$,$,$,(#50,#51),#49);",
    ]
    # Space 1: A-1 (L-shape 10.00 m2, AABB 12.00 m2, Z 5.00..7.80 m)
    b1_lines, b1_pds = _lshape_brep(100)
    lines.extend(b1_lines)
    # Space 2: A-2 (rect 4250..6250 x 0..3000 -> 6.00 m2, gap 250 mm = 0.25 m from A-1)
    b2_lines, b2_pds = _rect_brep(200, 4250.0, 0.0, 6250.0, 3000.0, 0.0, 2800.0)
    lines.extend(b2_lines)
    # Space 3: 901 (rect 7000..10000 x 0..4000 -> 12.00 m2)
    b3_lines, b3_pds = _rect_brep(300, 7000.0, 0.0, 10000.0, 4000.0, 0.0, 2800.0)
    lines.extend(b3_lines)

    lines.extend([
        f"#60=IFCSPACE('0010',$,'A-1',$,$,#44,#{b1_pds},'CLINIC ROOM',.ELEMENT.,.INTERNAL.,$);",
        f"#61=IFCSPACE('0011',$,'A-2',$,$,#44,#{b2_pds},'EXAM ROOM',.ELEMENT.,.INTERNAL.,$);",
        f"#62=IFCSPACE('0012',$,'901',$,$,#44,#{b3_pds},'LOBBY',.ELEMENT.,.INTERNAL.,$);",
        "#63=IFCRELAGGREGATES('0013',$,$,$,#45,(#60,#61,#62));",
        # Standard categories
        "#70=IFCPROPERTYSINGLEVALUE('Category',$,IFCLABEL('Office'),$);",
        "#71=IFCPROPERTYSET('0014',$,'Pset_SpaceCommon',$,(#70));",
        "#72=IFCRELDEFINESBYPROPERTIES('0015',$,$,$,(#60,#61),#71);",
        "#73=IFCPROPERTYSINGLEVALUE('Category',$,IFCLABEL('Circulation'),$);",
        "#74=IFCPROPERTYSET('0016',$,'Pset_SpaceCommon',$,(#73));",
        "#75=IFCRELDEFINESBYPROPERTIES('0017',$,$,$,(#62),#74);",
        # Custom properties on A-1
        "#80=IFCPROPERTYSINGLEVALUE('Room_Area',$,IFCLABEL('9,9'),$);",
        "#81=IFCPROPERTYSINGLEVALUE('Room_Suite',$,IFCLABEL('S7'),$);",
        "#82=IFCPROPERTYSINGLEVALUE('Room_Heated',$,IFCBOOLEAN(.T.),$);",
        "#83=IFCPROPERTYSINGLEVALUE('Room_Zone',$,IFCLABEL('Undefined'),$);",
        "#84=IFCPROPERTYSINGLEVALUE('Room_Use',$,IFCLABEL('Consulting'),$);",
        "#85=IFCPROPERTYSET('0018',$,'Bldg_Room',$,(#80,#81,#82,#83,#84));",
        "#86=IFCRELDEFINESBYPROPERTIES('0019',$,$,$,(#60),#85);",
        # Custom properties on A-2 (invalid area label '6-0')
        "#90=IFCPROPERTYSINGLEVALUE('Room_Area',$,IFCLABEL('6-0'),$);",
        "#91=IFCPROPERTYSINGLEVALUE('Room_Suite',$,IFCLABEL('S7'),$);",
        "#92=IFCPROPERTYSINGLEVALUE('Room_Heated',$,IFCBOOLEAN(.T.),$);",
        "#93=IFCPROPERTYSET('0020',$,'Bldg_Room',$,(#90,#91,#92));",
        "#94=IFCRELDEFINESBYPROPERTIES('0021',$,$,$,(#61),#93);",
        # Custom properties on 901 (lobby carrying flat label S7, valid area '12,0')
        "#95=IFCPROPERTYSINGLEVALUE('Room_Area',$,IFCLABEL('12,0'),$);",
        "#96=IFCPROPERTYSINGLEVALUE('Room_Suite',$,IFCLABEL('S7'),$);",
        "#97=IFCPROPERTYSINGLEVALUE('Room_Heated',$,IFCBOOLEAN(.T.),$);",
        "#98=IFCPROPERTYSET('0022',$,'Bldg_Room',$,(#95,#96,#97));",
        "#99=IFCRELDEFINESBYPROPERTIES('0023',$,$,$,(#62),#98);",
        "ENDSEC;",
        "END-ISO-10303-21;",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_synthetic_xlsx(path: Path) -> None:
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    wb = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Bldg_Room" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        '</Relationships>'
    )

    def _row(num: int, vals: list[str]) -> str:
        cols = "ABCDEF"
        cells = "".join(f'<c r="{cols[i]}{num}" t="inlineStr"><is><t>{v}</t></is></c>' for i, v in enumerate(vals))
        return f'<row r="{num}">{cells}</row>'

    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        + _row(1, ["Property", "Set of properties (IFC)", "Quantity reference", "Value type", "Sample value"])
        + _row(2, ["Room_Area", "Quantity set A", "NetFloorArea", "IfcAreaMeasure", "15.0"])
        + _row(3, ["Room-Heated", "-", "-", "IfcBoolean", "TRUE"])
        + '</sheetData></worksheet>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", wb)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet)


def setup(tmp_path: Path):
    src_dir = tmp_path / "sources"
    src_dir.mkdir(exist_ok=True)
    _write_synthetic_ifc(src_dir / "SRC_IFC__model.ifc")
    _write_synthetic_xlsx(src_dir / "SRC_XLS__reqs.xlsx")
    sources = {
        "SRC_IFC": Source("SRC_IFC", "sources/SRC_IFC__model.ifc", "test", "model.ifc", "Org", "MIT", 100, "0" * 64),
        "SRC_XLS": Source("SRC_XLS", "sources/SRC_XLS__reqs.xlsx", "test", "reqs.xlsx", "Org", "MIT", 100, "0" * 64),
    }
    base = load_run_settings()
    settings = replace(base, answering=replace(base.answering, family_ifc=True))
    return tmp_path, sources, settings


def recognize(tmp_path: Path, sources, settings, question_text: str, with_book: bool = True):
    ids = ("SRC_IFC", "SRC_XLS") if with_book else ("SRC_IFC",)
    q = Question("SYN-1", "syn-case", "buildings", question_text, CONTEXT, ids)
    rec = IfcProvider().recognize(q, sources, tmp_path, (), settings)
    assert rec is not None
    return rec


def ask(tmp_path: Path, sources, settings, question_text: str):
    rec = recognize(tmp_path, sources, settings, question_text)
    ans = settings.answering
    parts = split_parts(question_text, ans.family_parts_max, ans.family_abbreviations)
    ids = [k.id for k in rec.kinds()]
    sure = sure_kinds_of(rec, parts, ids)
    out = []
    for ptxt, skinds in zip(parts, sure):
        facts, _ = part_facts_retried(rec, ptxt, skinds, lambda *a, **k: None, ans)
        for f in facts:
            for ref in f.refs:
                loc = rec.locate(ref)
                assert loc is not None
                assert parse_locator(loc[1]) is not None
        out.append((skinds, facts))
    return out
