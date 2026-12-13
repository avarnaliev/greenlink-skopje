import tracemalloc

import pytest

import genai_skopje.readers.ifc as ifc_mod
from genai_skopje.locators import Entity, Key, Line, Pointer, TableHeader, format_locator
from genai_skopje.readers import ReadError
from genai_skopje.readers.encoding import detect_encoding
from genai_skopje.readers.ifc import IFC
from readerfixtures import DEFAULTS, CountingInput, given, settings


def ifc_pieces(data: bytes | str, name: str = "model.ifc", **changes: object) -> list:
    return list(IFC.read(given(data, name), settings(**changes)))


def _rich_ifc() -> str:
    return (
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n"
        "FILE_NAME('civic_hall.ifc','2026-11-18T10:00:00',(''),(''),'Preprocessor','','');\n"
        "FILE_SCHEMA(('IFC4'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#1=IFCPERSON($,$,'Arch',$,$,$,$,$);\n"
        "#2=IFCORGANIZATION($,'Council',$,$,$);\n"
        "#3=IFCPERSONANDORGANIZATION(#1,#2,$);\n"
        "#4=IFCAPPLICATION(#2,'1.0','Planner','PLN');\n"
        "#5=IFCOWNERHISTORY(#3,#4,$,.NOCHANGE.,$,$,$,1700000000);\n"
        "#6=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);\n"
        "#7=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);\n"
        "#8=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);\n"
        "#9=IFCCONVERSIONBASEDUNIT(#8,.LENGTHUNIT.,'foot',#6);\n"
        "#10=IFCUNITASSIGNMENT((#6,#7,#8,#9));\n"
        "#11=IFCPROJECTEDCRS('EPSG:27700','British National Grid','OSGB36',$,'Transverse Mercator','Zone 0',#6);\n"
        "#12=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#13,$);\n"
        "#13=IFCAXIS2PLACEMENT3D(#14,$,$);\n"
        "#14=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#15=IFCMAPCONVERSION(#12,#11,530000.,180000.,10.,1.,0.,1.);\n"
        "#16=IFCPROJECT('0Proj1',#5,'North Civic Project','Municipal pilot',$,'Long Proj','Design',(#12),#10);\n"
        "#17=IFCPOSTALADDRESS(.SITE.,$,$,$,('12 Park Lane','Central District'),'','Metro City','','M1 2AB','UK');\n"
        "#18=IFCSITE('0Site1',#5,'North Site','Park campus',$,$,$,'North Campus',.ELEMENT.,"
        "(53,24,29,0),(-2,58,40,0),42.5,'LT-88',#17);\n"
        "#19=IFCPOSTALADDRESS(.OFFICE.,$,$,$,('14 Park Lane'),$,'Metro City',$,'M1 2AC','UK');\n"
        "#20=IFCBUILDING('0Bldg1',#5,'Civic Hall','Main hall',$,$,$,'Civic Hall Long',.ELEMENT.,10.0,9.5,#19);\n"
        "#21=IFCBUILDINGSTOREY('0Stry1',#5,'Ground Floor','Level 0',$,$,$,'Ground',.ELEMENT.,0.0);\n"
        "#22=IFCSPACE('0Spc1',#5,'Atrium','Public lobby',$,$,$,'Main Atrium',.ELEMENT.,.INTERNAL.,0.2);\n"
        "#23=IFCDIRECTION((1.,0.,0.));\n"
        "#24=IFCPOLYLOOP((#14));\n"
        "#25=IFCFACEOUTERBOUND(#24,.T.);\n"
        "#26=IFCFACE((#25));\n"
        "#27=IFCSHAPEREPRESENTATION(#12,'Body','Brep',(#26));\n"
        "#28=IFCPRODUCTDEFINITIONSHAPE($,$,(#27));\n"
        "#29=IFCWALLTYPE('0WType1',#5,'BrickWall200','Insulated wall',$,(#30),$,'WT-200',$,.STANDARD.);\n"
        "#30=IFCPROPERTYSET('0PSetT',#5,'Pset_WallCommon',$,(#31,#32));\n"
        "#31=IFCPROPERTYSINGLEVALUE('FireRating',$,IFCLABEL('REI60'),$);\n"
        "#32=IFCPROPERTYSINGLEVALUE('LoadBearing',$,IFCBOOLEAN(.T.),$);\n"
        "#33=IFCWALL('0Wall1',#5,'North Exterior Wall','Outer wall',$,$,#28,'W-01');\n"
        "#34=IFCPROPERTYSET('0PSetW',#5,'Pset_WallCommon',$,(#35,#36,#37,#38,#39));\n"
        "#35=IFCPROPERTYSINGLEVALUE('FireRating',$,IFCLABEL('REI90'),$);\n"
        "#36=IFCPROPERTYENUMERATEDVALUE('Status',$,(IFCLABEL('Existing'),IFCLABEL('Protected')),$);\n"
        "#37=IFCPROPERTYBOUNDEDVALUE('ThermalLimit',$,IFCREAL(0.28),IFCREAL(0.18),$,$);\n"
        "#38=IFCPROPERTYLISTVALUE('Inspectors',$,(IFCTEXT('Team A'),IFCTEXT('Team B')),$);\n"
        "#39=IFCCOMPLEXPROPERTY('Acoustic',$,'WallSound',(#40));\n"
        "#40=IFCPROPERTYSINGLEVALUE('Rw',$,IFCINTEGER(52),$);\n"
        "#41=IFCELEMENTQUANTITY('0QSetW',#5,'Qto_WallBaseQuantities',$,$,(#42,#43,#44,#45,#46));\n"
        "#42=IFCQUANTITYLENGTH('Length',$,$,12.5,$);\n"
        "#43=IFCQUANTITYAREA('NetSideArea',$,$,37.5,$);\n"
        "#44=IFCQUANTITYVOLUME('NetVolume',$,$,7.5,$);\n"
        "#45=IFCQUANTITYCOUNT('Layers',$,$,2,$);\n"
        "#46=IFCPHYSICALCOMPLEXQUANTITY('Frame',$,(#47),'Detail',$,$);\n"
        "#47=IFCQUANTITYLENGTH('Depth',$,$,0.2,$);\n"
        "#48=IFCDOOR('0Door1',#5,'Entrance Door','Main door',$,$,$,'D-01',2.1,1.2);\n"
        "#49=IFCGEOGRAPHICELEMENT('0Geo1',#5,'Park Oak','Protected oak tree',$,$,$,'TPO-49');\n"
        "#50=IFCMATERIAL('Brick',$,'Masonry');\n"
        "#51=IFCMATERIAL('Mineral Wool',$,'Insulation');\n"
        "#52=IFCMATERIALLAYER(#50,100.,$,'Outer',$,$,$);\n"
        "#53=IFCMATERIALLAYER(#51,80.,$,'Core',$,$,$);\n"
        "#54=IFCMATERIALLAYERSET((#52,#53),'Cavity Wall',$);\n"
        "#55=IFCMATERIALLAYERSETUSAGE(#54,.AXIS2.,.POSITIVE.,0.,$);\n"
        "#56=IFCMATERIALLIST((#50,#51));\n"
        "#57=IFCMATERIALCONSTITUENT('Leaf',$,#50,$,$);\n"
        "#58=IFCMATERIALCONSTITUENTSET('DoorSet',$,(#57));\n"
        "#59=IFCCLASSIFICATION('Uniclass','2015',$,'Uniclass 2015',$,$,$);\n"
        "#60=IFCCLASSIFICATIONREFERENCE($,'EF_25_10','Walls',#59,$,$);\n"
        "#61=IFCZONE('0Zone1',#5,'Public Zone','Open access',$,'Public Access Zone');\n"
        "#62=IFCRELAGGREGATES('0Rel1',#5,$,$,#16,(#18));\n"
        "#63=IFCRELAGGREGATES('0Rel2',#5,$,$,#18,(#20));\n"
        "#64=IFCRELAGGREGATES('0Rel3',#5,$,$,#20,(#21));\n"
        "#65=IFCRELNESTS('0Rel4',#5,$,$,#21,(#22));\n"
        "#66=IFCRELCONTAINEDINSPATIALSTRUCTURE('0Rel5',#5,$,$,(#33,#48,#49),#21);\n"
        "#67=IFCRELDEFINESBYTYPE('0Rel6',#5,$,$,(#33),#29);\n"
        "#68=IFCRELDEFINESBYPROPERTIES('0Rel7',#5,$,$,(#33),#34);\n"
        "#69=IFCRELDEFINESBYPROPERTIES('0Rel8',#5,$,$,(#33),#41);\n"
        "#70=IFCRELASSOCIATESMATERIAL('0Rel9',#5,$,$,(#33),#55);\n"
        "#71=IFCRELASSOCIATESMATERIAL('0Rel10',#5,$,$,(#48),#58);\n"
        "#72=IFCRELASSOCIATESMATERIAL('0Rel11',#5,$,$,(#49),#56);\n"
        "#73=IFCRELASSOCIATESMATERIAL('0Rel12',#5,$,$,(#22),#50);\n"
        "#74=IFCRELASSOCIATESCLASSIFICATION('0Rel13',#5,$,$,(#33),#60);\n"
        "#75=IFCRELASSIGNSTOGROUP('0Rel14',#5,$,$,(#22,#48),$,#61);\n"
        "#76=IFCPROPERTYSET('0PSetDup',#5,'Pset_Duplicate',$,(#77,#78));\n"
        "#77=IFCPROPERTYSINGLEVALUE('DupKey',$,IFCLABEL('One'),$);\n"
        "#78=IFCPROPERTYSINGLEVALUE('DupKey',$,IFCLABEL('Two'),$);\n"
        "#79=IFCRELDEFINESBYPROPERTIES('0Rel15',#5,$,$,(#48),#76);\n"
        "#80=IFCWALLTYPE('0WT2',$,$,$,$,$,$,$,$,.STANDARD.);\n"
        "#81=IFCWALL('0W2',$,$,$,$,$,$,$);\n"
        "#82=IFCRELDEFINESBYTYPE('0Rel16',$,$,$,(#81),#80);\n"
        "#83=IFCSITE('0Site2',$,'Sparse Site',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);\n"
        "#84=IFCBUILDING('0Bldg2',$,'Sparse Building',$,$,$,$,$,.ELEMENT.,$,$,$);\n"
        "#85=IFCRELAGGREGATES('0Rel17',$,$,$,#99999,(#83));\n"
        "#86=IFCROOF('0Roof1',#5,'Green Roof','Vegetated roof',$,$,$,'R-01',.FLAT_ROOF.);\n"
        "#87=IFCBEAMTYPE('0BT1',#5,'HEB200','Steel beam',$,$,$,$,$,.BEAM.);\n"
        "#88=IFCSIUNIT(*,$,$,$);\n"
        "#89=IFCCONVERSIONBASEDUNIT(#8,$,$,#6);\n"
        "#90=IFCUNITASSIGNMENT((#88,#89,#107,#99998));\n"
        "#91=IFCPROJECTEDCRS($,$,$,$,$,$,$);\n"
        "#92=IFCMAPCONVERSION(#12,#11,$,$,$,$,$,$);\n"
        "#93=IFCPROPERTYSINGLEVALUE('UnsetProp',$,$,$);\n"
        "#94=IFCPROPERTYSINGLEVALUE('EmptyLabel',$,IFCLABEL(),$);\n"
        "#95=IFCPROPERTYBOUNDEDVALUE('MinOnly',$,$,IFCREAL(1.5),$,$);\n"
        "#96=IFCPROPERTYSET('0PSetSparse',$,'Pset_Sparse',$,(#93,#94,#95,#108,#99998));\n"
        "#97=IFCRELDEFINESBYPROPERTIES('0Rel18',$,$,$,(#86),#96);\n"
        "#98=IFCMATERIALLAYERSET((#52),$,$);\n"
        "#99=IFCRELASSOCIATESMATERIAL('0Rel19',$,$,$,(#86),#98);\n"
        "#100=IFCRELDEFINESBYTYPE('0Rel20',$,$,$,(#86),$);\n"
        "#101=IFCRELDEFINESBYPROPERTIES('0Rel21',$,$,$,(#86),$);\n"
        "#102=IFCRELASSOCIATESMATERIAL('0Rel22',$,$,$,(#86),#99998);\n"
        "#103=IFCRELASSOCIATESCLASSIFICATION('0Rel23',$,$,$,(#86),#99998);\n"
        "#104=IFCRELASSIGNSTOGROUP('0Rel24',$,$,$,(#86),$,#99998);\n"
        "#105=IFCRELCONTAINEDINSPATIALSTRUCTURE('0Rel25',$,$,$,(#81),#99998);\n"
        "#106=IFCWALL('0W3',$,'');\n"
        "#107=IFCDERIVEDUNIT((#6),.USERDEFINED.,$);\n"
        "#108=IFCPROPERTYBOUNDEDVALUE('EmptyBound',$,$,$,$,$);\n"
        "#109=IFCMATERIALPROFILE('Timber',$,#50);\n"
        "#110=IFCCLASSIFICATIONREFERENCE($,$,$,#59,$,$);\n"
        "#111=IFCRELASSOCIATESCLASSIFICATION('0Rel26',$,$,$,(#86),#110);\n"
        "#112=IFCRELDEFINESBYTYPE('0Rel27',$,$,$,(#87),#99998);\n"
        "#113=IFCRELASSOCIATESMATERIAL('0Rel28',$,$,$,(#87),#109);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )


def test_ifc_metadata_domain_model_and_resolution() -> None:
    assert (IFC.name, IFC.version, IFC.encoding) == ("ifc", 1, detect_encoding)
    raw = _rich_ifc()
    inp = given(raw, "civic_hall.ifc")
    got = list(IFC.read(inp, DEFAULTS))
    assert all(format_locator(p.locator) for p in got)

    top = next(p for p in got if p.locator == Pointer())
    assert "schema: IFC4" in top.text
    assert "MILLI METRE" in top.text and "SQUARE_METRE" in top.text and "foot" in top.text
    assert "EPSG:27700" in top.text and "530000" in top.text

    # Pure geometry/history entities are omitted from read() and not resolved.
    emitted_ids = {p.locator.entity for p in got if isinstance(p.locator, Entity)}
    for skipped_id in (1, 5, 14, 23, 24, 26, 27, 28, 34, 62):
        assert skipped_id not in emitted_ids
    assert IFC.resolve(inp, Entity(14), DEFAULTS) is None
    assert IFC.resolve(inp, Entity(23), DEFAULTS) is None
    assert IFC.resolve(inp, Entity(99999), DEFAULTS) is None
    assert IFC.resolve(inp, Line(1), DEFAULTS) is None
    assert IFC.resolve(inp, TableHeader("x"), DEFAULTS) is None

    site = next(p for p in got if p.locator == Entity(18))
    assert "IfcSite: North Site" in site.text
    assert "53°24'29\"" in site.text and "42.5" in site.text and "LT-88" in site.text
    assert "12 Park Lane" in site.text and "M1 2AB" in site.text

    wall = next(p for p in got if p.locator == Entity(33))
    assert wall.text.startswith("IfcWall: North Exterior Wall")
    assert "container: Ground Floor" in wall.text
    assert "type: BrickWall200" in wall.text
    assert "FireRating: REI90" in wall.text and "FireRating: REI60" not in wall.text
    assert "LoadBearing: TRUE" in wall.text
    assert "Status: Existing, Protected" in wall.text
    assert "ThermalLimit: 0.18..0.28" in wall.text
    assert "Inspectors: Team A, Team B" in wall.text
    assert "Acoustic.Rw: 52" in wall.text
    assert "Length: 12.5" in wall.text and "NetSideArea: 37.5" in wall.text
    assert "NetVolume: 7.5" in wall.text and "Layers: 2" in wall.text and "Frame.Depth: 0.2" in wall.text
    assert "Cavity Wall" in wall.text and "Brick (100)" in wall.text and "Mineral Wool (80)" in wall.text
    assert "EF_25_10 (Walls)" in wall.text
    assert ("GlobalId", "0Wall1") in wall.fields
    assert ("Tag", "W-01") in wall.fields
    assert ("FireRating", "REI90") in wall.fields
    assert ("LoadBearing", True) in wall.fields

    door = next(p for p in got if p.locator == Entity(48))
    assert "OverallHeight: 2.1" in door.text and "OverallWidth: 1.2" in door.text
    assert "DoorSet" in door.text and "Leaf: Brick" in door.text
    assert "group: Public Zone" in door.text
    # Duplicate field name "DupKey" must be excluded from Piece.fields.
    assert all(k != "DupKey" for k, _ in door.fields)

    tree = next(p for p in got if p.locator == Entity(49))
    assert "IfcGeographicElement: Park Oak" in tree.text and "Brick, Mineral Wool" in tree.text

    space = next(p for p in got if p.locator == Entity(22))
    assert "parent: Ground Floor" in space.text and "LongName: Main Atrium" in space.text

    roof = next(p for p in got if p.locator == Entity(86))
    assert "IfcRoof: Green Roof" in roof.text and "GlobalId: 0Roof1" in roof.text
    assert "Description: Vegetated roof" in roof.text and "Tag: R-01" in roof.text
    assert "MinOnly: 1.5.." in roof.text and "material: Brick (100)" in roof.text
    assert all(bad not in roof.text for bad in ("UnsetProp", "EmptyLabel", "EmptyBound", "None"))
    beam_type = next(p for p in got if p.locator == Entity(87))
    assert "IfcBeamtype: HEB200" in beam_type.text and "material: Timber" in beam_type.text
    assert "None" not in top.text

    assert "schema: IFC4" in (IFC.resolve(inp, Pointer(), DEFAULTS) or "")
    assert "North Exterior Wall" in (IFC.resolve(inp, Key("GlobalId", "0Wall1"), DEFAULTS) or "")
    assert "North Exterior Wall" in (IFC.resolve(inp, Key("LoadBearing", "true"), DEFAULTS) or "")
    assert "North Exterior Wall" in (IFC.resolve(inp, Key("LoadBearing", "TRUE"), DEFAULTS) or "")
    assert "Park Oak" in (IFC.resolve(inp, Key("Tag", "TPO-49"), DEFAULTS) or "")
    assert IFC.resolve(inp, Key("Tag", "MISSING"), DEFAULTS) is None

    float_ifc = given(
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA((SCHEMA_NAME('IFC4')));\nENDSEC;\n"
        "DATA;\n#1=IFCDOOR('0D1',$,'Main Gate',$,$,$,$,$,2.0,1.0);\nENDSEC;\nEND-ISO-10303-21;\n",
        "door.ifc",
    )
    assert ifc_mod.step_is_ifc(float_ifc, DEFAULTS) is True
    assert "Main Gate" in (IFC.resolve(float_ifc, Key("OverallHeight", "2.0"), DEFAULTS) or "")
    assert "Main Gate" in (IFC.resolve(float_ifc, Key("OverallHeight", "2"), DEFAULTS) or "")


def test_ifc_step_escapes_comments_cp1252_streaming_and_generic_step() -> None:
    step_body = (
        "ISO-10303-21;\n"
        "HEADER;\n"
        "/* multi-line\n"
        "   header comment */\n"
        "FILE_DESCRIPTION(('Note''s \\N\\Line\\T\\Tab \\\\ slash \\Z'), '2;1');\n"
        "FILE_NAME('m.ifc', '2026-11-18', (''), (''), '', '', '');\n"
        "FILE_SCHEMA(('AP203'));\n"
        "FILE_POPULATION(.GOVERNING_SCHEMA., ('AP203'), $);\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#1 = PART('Caf\xe9 ''A'' \\X2\\04170435043B0435043D\\X0\\ \\X4\\000000B2\\X0\\ "
        "temp 20\\X\\B0 \\PA\\\\S\\I\\PE\\\\S\\0', /* inline */ 12.5, .T., .F., .U.);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )
    got = ifc_pieces(step_body.encode("cp1252"), "cp1252.ifc")
    assert len(got) == 2
    assert "Note's" in got[0].text and "\\ slash \\Z" in got[0].text
    part = got[1]
    assert part.locator == Entity(1)
    assert "Café 'A' Зелен ² temp 20° ÉА" in part.text
    assert "12.5" in part.text and "TRUE" in part.text and "FALSE" in part.text

    utf8_bytes = step_body.encode("utf-8")
    counted = CountingInput(utf8_bytes, "part.ifc")
    streamed = list(IFC.read(counted, settings(sniff_bytes=19)))
    assert len(streamed) == 2
    assert "Café 'A' Зелен" in streamed[1].text
    assert counted.read_bytes <= len(utf8_bytes) * 3
    assert IFC.resolve(given(utf8_bytes, "part.ifc"), Key("arg2", "12.5"), DEFAULTS) is not None

    empty_hdr = (
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(($),'');\n"
        "FILE_NAME('', '', (''), (''), '', '', '');\nFILE_SCHEMA(($));\n"
        "ENDSEC;\nDATA('main', ('AP203'));\n#1=PART('a');\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    assert [p.locator for p in ifc_pieces(empty_hdr)] == [Entity(1)]


def test_ifc_memory_bound_damaged_encoding_and_boundary_mutants() -> None:
    many_pts = "".join(f"#{i}=IFCCARTESIANPOINT(({i}.,0.,0.));\n" for i in range(1, 25_001))
    big_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        + many_pts
        + "#25001=IFCWALL('G1',$,'Boundary Wall',$,$,$,$,'BW-1');\n"
        + "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode("utf-8")
    inp_big = given(big_ifc, "big.ifc")
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        got_big = list(IFC.read(inp_big, DEFAULTS))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 5_000_000
    assert [p.locator for p in got_big] == [Pointer(), Entity(25001)]
    assert "Boundary Wall" in got_big[1].text

    damaged_docs = [
        b"",
        b"HEADER;\nENDSEC;\nDATA;\n#1=PART('x');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nDATA;\n#1=PART('x');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nDATA;\n#1=PART('x');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART('x');\nENDSEC;\n",
        b"ISO-10303-21;\nHEADER;\n/* unclosed comment\nENDSEC;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART('unclosed);\nENDSEC;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#0=PART('x');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        b"#1=PART('a');\n#1=PART('b');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1 PART('x');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART('x')\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(('x');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART('x'));\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(/);\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(#x);\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(.BAD);\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(1.2.3);\n"
        b"ENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(1e999);\n"
        b"ENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(@);\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(FOO);\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\nBAD;\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART(1);\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA('s')\n"
        b"#1=PART(1);\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\n123;\nENDSEC;\nDATA;\n#1=PART(1);\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=PART('x');\nENDSEC;\n"
        b"END-ISO-10303-21;\nTRAILING;\n",
        b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART('\\X\\ZZ');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART('\\X2\\ZZ\\X0\\');\nENDSEC;\nEND-ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA #1=PART(1);\nENDSEC;\nEND-ISO-10303-21;\n",
    ]
    for bad in damaged_docs:
        with pytest.raises(ReadError) as err_bad:
            list(IFC.read(given(bad, "bad.ifc"), DEFAULTS))
        assert err_bad.value.kind == "damaged"
        with pytest.raises(ReadError) as err_bad_res:
            IFC.resolve(given(bad, "bad.ifc"), Entity(1), DEFAULTS)
        assert err_bad_res.value.kind == "damaged"

    geom_only = (
        b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        b"#1=IFCCARTESIANPOINT((0.,0.,0.));\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    with pytest.raises(ReadError) as err_geom_only:
        list(IFC.read(given(geom_only, "geom.ifc"), DEFAULTS))
    assert err_geom_only.value.kind == "damaged"

    bad_enc = (
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
        b"DATA;\n#1=PART('\xff\xfe');\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    with pytest.raises(ReadError) as err_enc:
        list(IFC.read(given(bad_enc, "enc.ifc"), settings(text_encodings=("utf-8",))))
    assert err_enc.value.kind == "encoding"

    two_ent = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCCARTESIANPOINT((0.,0.,0.));\n#2=IFCWALL('G',$,'Wall',$,$,$,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode("utf-8")
    assert IFC.resolve(given(two_ent, "ok.ifc"), Pointer(), DEFAULTS) is None
    exact_size = len(two_ent)
    assert len(list(IFC.read(given(two_ent, "ok.ifc"), settings(max_ifc_bytes=exact_size)))) == 1
    with pytest.raises(ReadError) as err_bytes:
        list(IFC.read(given(two_ent, "big.ifc"), settings(max_ifc_bytes=exact_size - 1)))
    assert err_bytes.value.kind == "too_large"

    assert len(list(IFC.read(given(two_ent, "ok.ifc"), settings(max_ifc_entities=2)))) == 1
    with pytest.raises(ReadError) as err_ents:
        list(IFC.read(given(two_ent, "many.ifc"), settings(max_ifc_entities=1)))
    assert err_ents.value.kind == "too_large"

    depth_three = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART(((1)));\nENDSEC;\nEND-ISO-10303-21;\n"
    ).encode("utf-8")
    assert len(list(IFC.read(given(depth_three, "d3.ifc"), settings(max_markup_depth=3)))) == 1
    with pytest.raises(ReadError) as err_depth:
        list(IFC.read(given(depth_three, "d4.ifc"), settings(max_markup_depth=2)))
    assert err_depth.value.kind == "damaged"
    typed_deep = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART(T(T(1)));\nENDSEC;\nEND-ISO-10303-21;\n"
    with pytest.raises(ReadError) as err_tdepth:
        list(IFC.read(given(typed_deep, "td.ifc"), settings(max_markup_depth=2)))
    assert err_tdepth.value.kind == "damaged"

    chunk_ifc = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G1',$,'Wall A',$,$,$,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    # Emitted text for #1: "IfcWall: Wall A\nGlobalId: G1" -> length 28.
    whole_len = len("IfcWall: Wall A\nGlobalId: G1")
    exact_chunk = ifc_pieces(chunk_ifc, max_chunk_chars=whole_len)
    assert len(exact_chunk) == 1 and exact_chunk[0].continued is False
    split_chunk = ifc_pieces(chunk_ifc, max_chunk_chars=whole_len - 1)
    assert len(split_chunk) == 2
    assert split_chunk[0].continued is False and ("GlobalId", "G1") in split_chunk[0].fields
    assert split_chunk[1].continued is True and split_chunk[1].fields == ()


def test_ifc_identical_pieces_for_every_sniff_bytes_8_to_120() -> None:
    doc = (
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_SCHEMA(('IFC4'));\n"
        "ENDSEC;\n"
        "DATA('m', ('IFC4'));\n"
        "#10=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,$,$);\n"
        "#11=IFCCARTESIANPOINT((-2,+15,-0.5));\n"
        "#12=IFCWALL('G''1',$,'Wall \\X2\\0417\\X0\\',/* c */$,'T',$,$,'W-1');\n"
        "#13=IFCDOOR('D1',$,'Door',$,$,$,$,'D-1',+2.5e+02,-0.5);\n"
        "#14=IFCSITE('S1',$,'Site',$,$,$,$,$,.ELEMENT.,(-2,58,40,0),$,2.5e+02,$,$);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    ).encode("utf-8")
    baseline = list(IFC.read(given(doc, "b.ifc"), DEFAULTS))
    for block_size in range(8, 121):
        assert list(IFC.read(given(doc, "b.ifc"), settings(sniff_bytes=block_size))) == baseline


def test_ifc_linear_time_on_eight_megabytes_of_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = (
        b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        + b" " * 1_000_000
        + b"\n#1=IFCWALL('G1',$,'Fast Wall',$,$,$,$,$);\n"
        + b"ENDSEC;\nEND-ISO-10303-21;\n"
    )
    orig_ensure = ifc_mod._StepScanner._ensure
    retained = 0
    calls = 0

    def tracked_ensure(self, count: int = 1) -> bool:
        nonlocal retained, calls
        calls += 1
        retained += len(self.buf) - self.pos
        return orig_ensure(self, count)

    monkeypatch.setattr(ifc_mod._StepScanner, "_ensure", tracked_ensure)
    got = list(IFC.read(given(buf, "ws.ifc"), settings(sniff_bytes=4096)))
    assert retained < 1024 and calls <= 300
    assert [p.locator for p in got] == [Entity(1)]
    assert "Fast Wall" in got[0].text


def test_ifc_step_s_escape_non_ascii_raises_damaged() -> None:
    raw = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART('\\S\\Ж');\nENDSEC;\nEND-ISO-10303-21;\n".encode("utf-8")
    with pytest.raises(ReadError) as err_read:
        list(IFC.read(given(raw, "bad_s.ifc"), DEFAULTS))
    assert err_read.value.kind == "damaged"
    with pytest.raises(ReadError) as err_res:
        IFC.resolve(given(raw, "bad_s.ifc"), Entity(1), DEFAULTS)
    assert err_res.value.kind == "damaged"


def test_ifc_step_s_escape_undefined_iso8859_codepoint_raises_damaged() -> None:
    raw = b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART('\\PC\\\\S\\%');\nENDSEC;\nEND-ISO-10303-21;\n"
    with pytest.raises(ReadError) as err_read:
        list(IFC.read(given(raw, "bad_iso.ifc"), DEFAULTS))
    assert err_read.value.kind == "damaged"


def test_ifc_5000_digit_number_raises_too_large() -> None:
    big_num = "1" * 5000
    raw = f"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART({big_num});\nENDSEC;\nEND-ISO-10303-21;\n".encode()
    with pytest.raises(ReadError) as err:
        list(IFC.read(given(raw, "bignum.ifc"), DEFAULTS))
    assert err.value.kind == "too_large"


def test_ifc_5000_digit_entity_ref_raises_too_large() -> None:
    big_id = "1" * 5000
    def_raw = f"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#{big_id}=PART('x');\nENDSEC;\nEND-ISO-10303-21;\n".encode()
    arg_raw = (
        f"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART(#{big_id});\nENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    for doc in (def_raw, arg_raw):
        with pytest.raises(ReadError) as err:
            list(IFC.read(given(doc, "bigref.ifc"), DEFAULTS))
        assert err.value.kind == "too_large"


def test_ifc_cyclic_material_raises_damaged() -> None:
    raw = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCMATERIALLAYERSETUSAGE(#2,.AXIS2.,.POSITIVE.,0.,$);\n"
        "#3=IFCRELASSOCIATESMATERIAL('R',$,$,$,(#1),#2);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    with pytest.raises(ReadError) as err:
        list(IFC.read(given(raw, "mat_cycle.ifc"), DEFAULTS))
    assert err.value.kind == "damaged"


def test_ifc_cyclic_property_set_raises_damaged() -> None:
    raw = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCPROPERTYSET('P',$,'Pset',$,(#2));\n"
        "#3=IFCRELDEFINESBYPROPERTIES('R',$,$,$,(#1),#2);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    with pytest.raises(ReadError) as err:
        list(IFC.read(given(raw, "pset_cycle.ifc"), DEFAULTS))
    assert err.value.kind == "damaged"


def test_ifc_diamond_material_deduplicates_and_enforces_depth() -> None:
    diamond_mat = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCMATERIAL('Brick',$,$);\n"
        "#3=IFCMATERIALLAYER(#2,100.,$,$,$,$,$);\n"
        "#4=IFCMATERIALLAYERSET((#3),'Core',$);\n"
        "#5=IFCMATERIALLIST((#4,#4));\n"
        "#6=IFCRELASSOCIATESMATERIAL('R',$,$,$,(#1),#5);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    got = list(IFC.read(given(diamond_mat, "mat_dag.ifc"), DEFAULTS))
    assert "material: Core: Brick (100)" in got[0].text
    deep_mat = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCMATERIAL('Brick',$,$);\n"
        "#3=IFCMATERIALLAYERSETUSAGE(#4,.AXIS2.,.POSITIVE.,0.,$);\n"
        "#4=IFCMATERIALLAYERSETUSAGE(#5,.AXIS2.,.POSITIVE.,0.,$);\n"
        "#5=IFCMATERIALLAYERSETUSAGE(#2,.AXIS2.,.POSITIVE.,0.,$);\n"
        "#6=IFCRELASSOCIATESMATERIAL('R',$,$,$,(#1),#3);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    with pytest.raises(ReadError) as err:
        list(IFC.read(given(deep_mat, "mat_deep.ifc"), settings(max_markup_depth=1)))
    assert err.value.kind == "damaged"


def test_ifc_diamond_complex_property_dag_depth_30_is_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = [f"#{i}=IFCCOMPLEXPROPERTY('P{i}',$,'N',(#{i + 1},#{i + 1}));\n" for i in range(10, 40)]
    dag_raw = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCPROPERTYSET('P',$,'Pset',$,(#10));\n"
        "#3=IFCRELDEFINESBYPROPERTIES('R',$,$,$,(#1),#2);\n"
        + "".join(chain)
        + "#40=IFCPROPERTYSINGLEVALUE('Leaf',$,IFCLABEL('ok'),$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    orig_extract = ifc_mod._extract_props_from_set
    calls = 0

    def tracked_extract(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(ifc_mod, "_extract_props_from_set", tracked_extract)
    got = list(IFC.read(given(dag_raw, "dag.ifc"), DEFAULTS))
    assert calls <= 100
    assert "Leaf: ok" in got[0].text

    with pytest.raises(ReadError) as err_depth:
        list(IFC.read(given(dag_raw, "dag.ifc"), settings(max_markup_depth=10)))
    assert err_depth.value.kind == "damaged"


def test_ifc_resolve_rejects_skipped_and_auxiliary_entities() -> None:
    inp = given(_rich_ifc(), "civic_hall.ifc")
    for non_emitted in (1, 5, 14, 23, 34, 41, 50, 62):
        assert IFC.resolve(inp, Entity(non_emitted), DEFAULTS) is None
    for piece in IFC.read(inp, DEFAULTS):
        if isinstance(piece.locator, Entity) and not piece.continued:
            assert IFC.resolve(inp, piece.locator, DEFAULTS) == piece.text[:DEFAULTS.max_chunk_chars]

    geom_only = (
        b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        b"#1=IFCCARTESIANPOINT((0.,0.,0.));\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    with pytest.raises(ReadError) as err_geom:
        IFC.resolve(given(geom_only, "geom.ifc"), Entity(1), DEFAULTS)
    assert err_geom.value.kind == "damaged"


def test_ifc_shared_property_under_distinct_complex_prefixes_keeps_both() -> None:
    raw = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCPROPERTYSET('P',$,'Pset',$,(#5,#6));\n"
        "#3=IFCRELDEFINESBYPROPERTIES('R',$,$,$,(#1),#2);\n"
        "#5=IFCCOMPLEXPROPERTY('A',$,'u',(#7));\n"
        "#6=IFCCOMPLEXPROPERTY('B',$,'u',(#7));\n"
        "#7=IFCPROPERTYSINGLEVALUE('Leaf',$,IFCLABEL('shared'),$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    got = list(IFC.read(given(raw, "shared_prop.ifc"), DEFAULTS))
    assert "A.Leaf: shared" in got[0].text and "B.Leaf: shared" in got[0].text
    assert ("A.Leaf", "shared") in got[0].fields and ("B.Leaf", "shared") in got[0].fields


def test_ifc_shared_material_layer_across_constituents_keeps_both() -> None:
    raw = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCMATERIAL('Brick',$,$);\n"
        "#3=IFCMATERIALLAYER(#2,100.,$,$,$,$,$);\n"
        "#4=IFCMATERIALCONSTITUENT('Inner',$,#3,$,$);\n"
        "#5=IFCMATERIALCONSTITUENT('Outer',$,#3,$,$);\n"
        "#6=IFCMATERIALCONSTITUENTSET('Set',$,(#4,#5));\n"
        "#7=IFCRELASSOCIATESMATERIAL('R',$,$,$,(#1),#6);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    got = list(IFC.read(given(raw, "shared_mat.ifc"), DEFAULTS))
    assert "Inner: Brick (100)" in got[0].text and "Outer: Brick (100)" in got[0].text


def test_ifc_token_length_exact_boundary() -> None:
    limit = DEFAULTS.max_ifc_token_chars
    ok_doc = f"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART({'1' * limit});\nENDSEC;\nEND-ISO-10303-21;\n"
    over_doc = f"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART({'1' * (limit + 1)});\nENDSEC;\nEND-ISO-10303-21;\n"
    assert len(ifc_pieces(ok_doc)) == 1
    with pytest.raises(ReadError) as err_def:
        ifc_pieces(over_doc)
    assert err_def.value.kind == "too_large"

    ok_small = f"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART({'1' * 20});\nENDSEC;\nEND-ISO-10303-21;\n"
    over_small = f"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=PART({'1' * 21});\nENDSEC;\nEND-ISO-10303-21;\n"
    assert len(ifc_pieces(ok_small, max_ifc_token_chars=20)) == 1
    with pytest.raises(ReadError) as err_small:
        ifc_pieces(over_small, max_ifc_token_chars=20)
    assert err_small.value.kind == "too_large"

    skip_over = (
        f"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=IFCCARTESIANPOINT(({'1' * 21},0.,0.));\n"
        "#2=IFCWALL('G',$,'W',$,$,$,$,$);\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    with pytest.raises(ReadError) as err_skip:
        ifc_pieces(skip_over, max_ifc_token_chars=20)
    assert err_skip.value.kind == "too_large"


def _prop_set_doc(count: int) -> bytes:
    props = [f"#{i}=IFCPROPERTYSINGLEVALUE('K{i}',$,IFCINTEGER({i}),$);\n" for i in range(10, 10 + count)]
    refs = ",".join(f"#{i}" for i in range(10, 10 + count))
    return (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        f"#2=IFCPROPERTYSET('P',$,'Pset',$,({refs}));\n"
        "#3=IFCRELDEFINESBYPROPERTIES('R',$,$,$,(#1),#2);\n"
        + "".join(props)
        + "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()


def test_ifc_followed_entities_exact_boundary_on_properties() -> None:
    limit = DEFAULTS.max_ifc_followed_entities
    ok_pieces = list(IFC.read(given(_prop_set_doc(limit - 1), "ok.ifc"), DEFAULTS))
    assert ok_pieces and ok_pieces[0].locator == Entity(1)
    with pytest.raises(ReadError) as err_def:
        list(IFC.read(given(_prop_set_doc(limit), "over.ifc"), DEFAULTS))
    assert err_def.value.kind == "too_large"
    assert len(list(IFC.read(given(_prop_set_doc(4), "ok5.ifc"), settings(max_ifc_followed_entities=5)))) == 1
    with pytest.raises(ReadError) as err_cfg:
        list(IFC.read(given(_prop_set_doc(5), "over5.ifc"), settings(max_ifc_followed_entities=5)))
    assert err_cfg.value.kind == "too_large"


def _layer_set_doc(count: int) -> bytes:
    layers = [f"#{i}=IFCMATERIALLAYER(#2,10.,$,$,$,$,$);\n" for i in range(10, 10 + count)]
    refs = ",".join(f"#{i}" for i in range(10, 10 + count))
    return (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCMATERIAL('Brick',$,$);\n"
        f"#3=IFCMATERIALLAYERSET(({refs}),'WallLayers',$);\n"
        "#4=IFCRELASSOCIATESMATERIAL('R',$,$,$,(#1),#3);\n"
        + "".join(layers)
        + "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()


def test_ifc_followed_entities_exact_boundary_on_materials() -> None:
    with pytest.raises(ReadError) as err_2100:
        list(IFC.read(given(_layer_set_doc(2100), "layers2100.ifc"), DEFAULTS))
    assert err_2100.value.kind == "too_large"
    assert len(list(IFC.read(given(_layer_set_doc(4), "okm5.ifc"), settings(max_ifc_followed_entities=5)))) == 1
    with pytest.raises(ReadError) as err_cfg:
        list(IFC.read(given(_layer_set_doc(5), "overm5.ifc"), settings(max_ifc_followed_entities=5)))
    assert err_cfg.value.kind == "too_large"


def test_ifc_reference_depth_exact_boundary() -> None:
    prop_doc = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCPROPERTYSET('P',$,'Pset',$,(#3));\n"
        "#3=IFCCOMPLEXPROPERTY('Grp',$,'u',(#4));\n"
        "#4=IFCPROPERTYSINGLEVALUE('Leaf',$,IFCLABEL('v'),$);\n"
        "#5=IFCRELDEFINESBYPROPERTIES('R',$,$,$,(#1),#2);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    assert len(list(IFC.read(given(prop_doc, "pd.ifc"), settings(max_markup_depth=3)))) == 1
    with pytest.raises(ReadError) as err_pdepth:
        list(IFC.read(given(prop_doc, "pd.ifc"), settings(max_markup_depth=2)))
    assert err_pdepth.value.kind == "damaged"

    mat_doc = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "#2=IFCMATERIAL('Brick',$,$);\n"
        "#3=IFCMATERIALLAYERSETUSAGE(#4,.AXIS2.,.POSITIVE.,0.,$);\n"
        "#4=IFCMATERIALLAYERSET((#5),'Wall',$);\n"
        "#5=IFCMATERIALLAYER(#2,50.,$,$,$,$,$);\n"
        "#6=IFCRELASSOCIATESMATERIAL('R',$,$,$,(#1),#3);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode()
    assert len(list(IFC.read(given(mat_doc, "md.ifc"), settings(max_markup_depth=3)))) == 1
    with pytest.raises(ReadError) as err_mdepth:
        list(IFC.read(given(mat_doc, "md.ifc"), settings(max_markup_depth=2)))
    assert err_mdepth.value.kind == "damaged"


def test_ifc_fast_skip_token_chars_exact_255_and_256_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    doc256 = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        f"#1=IFCCARTESIANPOINT(({'1' * 256}));\n"
        "#2=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    with pytest.raises(ReadError) as err_255:
        ifc_pieces(doc256, max_ifc_token_chars=255)
    assert err_255.value.kind == "too_large"

    orig_parse = ifc_mod._parse_list
    calls = 0

    def tracked_parse(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_parse(*args, **kwargs)

    monkeypatch.setattr(ifc_mod, "_parse_list", tracked_parse)
    got = ifc_pieces(doc256, max_ifc_token_chars=256)
    assert len(got) == 1 and calls == 1

    doc257 = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        f"#1=IFCCARTESIANPOINT(({'1' * 257}));\n"
        "#2=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    with pytest.raises(ReadError) as err_257:
        ifc_pieces(doc257, max_ifc_token_chars=256)
    assert err_257.value.kind == "too_large"
    assert ifc_mod._FAST_SKIP_CHARS == 256


def test_ifc_fast_skip_markup_depth_exact_1_and_2_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = (
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#2=IFCWALL('G',$,'W',$,$,$,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    with pytest.raises(ReadError) as err_1:
        ifc_pieces(doc, max_markup_depth=1)
    assert err_1.value.kind == "damaged"

    orig_parse = ifc_mod._parse_list
    calls = 0

    def tracked_parse(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_parse(*args, **kwargs)

    monkeypatch.setattr(ifc_mod, "_parse_list", tracked_parse)
    got = ifc_pieces(doc, max_markup_depth=2)
    assert len(got) == 1 and calls == 1


def test_ifc_opening_relations_and_unit_auxiliaries_excluded_from_semantic_order() -> None:
    doc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
        "#2=IFCMEASUREWITHUNIT(IFCLENGTHMEASURE(0.3048),#1);\n"
        "#3=IFCDERIVEDUNITELEMENT(#1,1);\n"
        "#4=IFCDERIVEDUNIT((#3),.USERDEFINED.,'custom_u');\n"
        "#5=IFCWALL('0W1',$,'Host Wall',$,$,$,$,'W-1');\n"
        "#6=IFCOPENINGELEMENT('0O1',$,'Door Opening',$,$,$,$,$);\n"
        "#7=IFCDOOR('0D1',$,'Hall Door',$,$,$,$,'D-1',2.1,0.9);\n"
        "#8=IFCRELVOIDSELEMENT('0RV1',$,$,$,#5,#6);\n"
        "#9=IFCRELFILLSELEMENT('0RF1',$,$,$,#6,#7);\n"
        "#10=IFCQUANTITYNUMBER('Factor',$,$,3.5,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    inp = given(doc, "openings.ifc")
    got = list(IFC.read(inp, DEFAULTS))
    emitted_ids = {p.locator.entity for p in got if isinstance(p.locator, Entity)}
    assert emitted_ids == {5, 6, 7}
    for aux_id in (1, 2, 3, 4, 8, 9, 10):
        assert IFC.resolve(inp, Entity(aux_id), DEFAULTS) is None
    assert "Host Wall" in (IFC.resolve(inp, Entity(5), DEFAULTS) or "")
    assert "Door Opening" in (IFC.resolve(inp, Entity(6), DEFAULTS) or "")
    assert "Hall Door" in (IFC.resolve(inp, Entity(7), DEFAULTS) or "")
