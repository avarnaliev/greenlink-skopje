"""Tiny invented IFC models for the tests of the IFC family: a STEP text from a few lines, faces with holes, spaces,
and a workbook written from rows of text."""

import zipfile
from pathlib import Path

from genai_skopje.ifcfam.model import IfcModel
from genai_skopje.ifcfam.step import parse_step

HEADER = "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('View A'),'2;1');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
FOOTER = "ENDSEC;\nEND-ISO-10303-21;\n"
METRES = ["#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);", "#2=IFCUNITASSIGNMENT((#1));",
          "#3=IFCPROJECT('p',$,'Proj',$,$,$,'Ph',$,#2);"]


def step_text(*lines: str) -> str:
    return HEADER + "\n".join(lines) + "\n" + FOOTER


def model_of(*lines: str, max_space_faces: int | None = None, max_space_work: int | None = None,
             max_model_work: int | None = None) -> IfcModel:
    return IfcModel(parse_step(step_text(*lines)), max_space_faces, max_space_work, max_model_work)


def brep(base: int, faces: list[list[tuple[str, list[tuple[float, float, float]]]]]) -> tuple[list[str], int]:
    """A faceted Body: each face is a list of (kind, points), kind "outer" or "inner"; ids from `base` on. Returns the
    lines and the id of the IfcProductDefinitionShape."""
    lines: list[str] = []
    nid = base
    face_ids: list[int] = []
    for face in faces:
        bounds: list[int] = []
        for kind, points in face:
            ids = []
            for x, y, z in points:
                lines.append(f"#{nid}=IFCCARTESIANPOINT(({x},{y},{z}));")
                ids.append(nid)
                nid += 1
            lines.append(f"#{nid}=IFCPOLYLOOP(({','.join(f'#{i}' for i in ids)}));")
            loop, nid = nid, nid + 1
            cls = "IFCFACEOUTERBOUND" if kind == "outer" else "IFCFACEBOUND"
            lines.append(f"#{nid}={cls}(#{loop},.T.);")
            bounds.append(nid)
            nid += 1
        lines.append(f"#{nid}=IFCFACE(({','.join(f'#{b}' for b in bounds)}));")
        face_ids.append(nid)
        nid += 1
    lines.append(f"#{nid}=IFCCLOSEDSHELL(({','.join(f'#{i}' for i in face_ids)}));")
    lines.append(f"#{nid + 1}=IFCFACETEDBREP(#{nid});")
    lines.append(f"#{nid + 2}=IFCSHAPEREPRESENTATION($,'Body','Brep',(#{nid + 1}));")
    lines.append(f"#{nid + 3}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{nid + 2}));")
    return lines, nid + 3


def rect(x0: float, y0: float, x1: float, y1: float, z: float = 0.0) -> list[tuple[float, float, float]]:
    return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]


def space_line(eid: int, name: str, shape: str = "$", long_name: str = "", placement: str = "$") -> str:
    return f"#{eid}=IFCSPACE('g{eid}',$,'{name}',$,$,{placement},{shape},'{long_name}',.ELEMENT.,.INTERNAL.,$);"


def storey_line(eid: int, name: str | None, elevation: float | None, placement: str = "$") -> str:
    label = f"'{name}'" if name is not None else "$"
    height = f"{elevation}" if elevation is not None else "$"
    return f"#{eid}=IFCBUILDINGSTOREY('g{eid}',$,{label},$,$,{placement},$,$,.ELEMENT.,{height});"


def pset(base: int, name: str, props: dict[str, str], targets: list[int]) -> list[str]:
    """A property set (each value as the text of its typed value) and its IfcRelDefinesByProperties; ids from `base`."""
    lines: list[str] = []
    ids: list[int] = []
    for index, (prop, literal) in enumerate(props.items()):
        lines.append(f"#{base + index}=IFCPROPERTYSINGLEVALUE('{prop}',$,{literal},$);")
        ids.append(base + index)
    at = base + len(props)
    lines.append(f"#{at}=IFCPROPERTYSET('g{at}',$,'{name}',$,({','.join(f'#{i}' for i in ids)}));")
    refs = ",".join(f"#{target}" for target in targets)
    lines.append(f"#{at + 1}=IFCRELDEFINESBYPROPERTIES('g{at + 1}',$,$,$,({refs}),#{at});")
    return lines


def write_workbook(path: Path, rows: list[list[str]], sheet: str = "Sheet1") -> None:
    """A one-sheet .xlsx with the text of each cell inline (a cell of only white space is kept as it is)."""
    types = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/'
             'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
             'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName='
             '"/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.'
             'main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.'
             'openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/'
            '2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            'relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
    book = ('<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/'
            '2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            f'<sheet name="{sheet}" sheetId="1" r:id="rId1"/></sheets></workbook>')
    book_rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/'
                 'package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
                 'officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
    body = ""
    for number, values in enumerate(rows, 1):
        cells = "".join(f'<c r="{"ABCDEF"[index]}{number}" t="inlineStr"><is><t xml:space="preserve">{value}</t></is></c>'
                        for index, value in enumerate(values))
        body += f'<row r="{number}">{cells}</row>'
    sheet_xml = ('<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/'
                 f'spreadsheetml/2006/main"><sheetData>{body}</sheetData></worksheet>')
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("xl/workbook.xml", book)
        archive.writestr("xl/_rels/workbook.xml.rels", book_rels)
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)
