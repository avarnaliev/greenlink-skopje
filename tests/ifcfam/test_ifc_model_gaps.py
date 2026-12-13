"""Unusual input of the model reader of the IFC family (K11, 1.12.2026): units, placements, property sets, quantity
sets, Body items and the names of the properties. Invented data, a few lines each."""

import time

import pytest
from ifcmini import METRES, brep, model_of, pset, rect, space_line, storey_line

from genai_skopje.ifcfam.model import _unit_text, type_of

_SQUARE = rect(0.0, 0.0, 2.0, 1.0)


def _plain_face(base: int = 100) -> tuple[list[str], str]:
    lines, shape = brep(base, [[("outer", _SQUARE)]])
    return lines, f"#{shape}"


# ---------------------------------------------------------------- units

def test_a_unit_text_with_a_prefix_on_a_square_or_cubic_unit() -> None:
    assert _unit_text("CENTI", "SQUARE_METRE") == "square centimetre"
    assert _unit_text("KILO", "CUBIC_METRE") == "cubic kilometre"
    assert _unit_text("MILLI", "METRE") == "millimetre"
    assert _unit_text(None, "SQUARE_METRE") == "square metre"
    assert _unit_text(None, "WATT") == "watt"


def test_a_unit_assignment_with_a_missing_or_other_unit_keeps_the_rest() -> None:
    model = model_of("#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
                     "#4=IFCDERIVEDUNIT($,.THERMALTRANSMITTANCEUNIT.,$);",
                     "#2=IFCUNITASSIGNMENT((#1,#99,#4));",
                     "#3=IFCPROJECT('p',$,'Proj',$,$,$,'Ph',$,#2);")
    assert list(model.units) == ["LENGTHUNIT"] and model.length_factor() == pytest.approx(0.001)


def test_a_conversion_unit_without_its_measure_has_the_factor_one() -> None:
    model = model_of("#3=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);",
                     "#8=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'lost',#77);",
                     "#9=IFCUNITASSIGNMENT((#8));",
                     "#10=IFCPROJECT('p',$,'Proj',$,$,$,'Ph',$,#9);")
    assert model.length_factor() == 1.0


def test_a_conversion_unit_defined_by_a_derived_unit_keeps_the_value() -> None:
    model = model_of("#1=IFCDERIVEDUNIT($,.THERMALTRANSMITTANCEUNIT.,$);",
                     "#2=IFCMEASUREWITHUNIT(IFCRATIOMEASURE(3.),#1);",
                     "#3=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);",
                     "#8=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'odd',#2);",
                     "#9=IFCUNITASSIGNMENT((#8));",
                     "#10=IFCPROJECT('p',$,'Proj',$,$,$,'Ph',$,#9);")
    assert model.length_factor() == pytest.approx(3.0)


def test_conversion_units_that_define_each_other_end_at_the_depth_limit() -> None:
    model = model_of("#2=IFCMEASUREWITHUNIT(IFCRATIOMEASURE(1.),#4);",
                     "#3=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);",
                     "#4=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'loop',#2);",
                     "#9=IFCUNITASSIGNMENT((#4));",
                     "#10=IFCPROJECT('p',$,'Proj',$,$,$,'Ph',$,#9);")
    assert model.length_factor() == 1.0


def test_a_model_without_a_project_has_no_name_or_phase() -> None:
    model = model_of("#1=IFCBUILDINGSTOREY('g',$,'Lv',$,$,$,$,$,.ELEMENT.,0.);")
    assert (model.project_eid, model.project_name, model.project_phase) == (None, "", "")
    assert model.units == {} and model.length_factor() == 1.0


# ---------------------------------------------------------------- storeys and placements

def test_storey_placements_with_and_without_a_parent_or_a_local_placement() -> None:
    model = model_of(
        "#20=IFCCARTESIANPOINT((0.,0.,300.));", "#21=IFCAXIS2PLACEMENT3D(#20,$,$);",
        "#22=IFCLOCALPLACEMENT($,#21);",                       # no parent placement
        "#23=IFCLOCALPLACEMENT(#22,#21);",                     # a parent placement
        storey_line(30, "NoParent", 1.0, "#22"),
        storey_line(31, "WithParent", 1.0, "#23"),
        storey_line(32, "BareAxis", 1.0, "#21"),               # not a local placement
        storey_line(33, "Unplaced", 1.0),
        storey_line(34, None, None))
    storeys = model.storeys
    assert (storeys[30].world_z, storeys[30].parent_z) == (300.0, None)
    assert (storeys[31].world_z, storeys[31].parent_z) == (600.0, 300.0)
    assert (storeys[32].world_z, storeys[32].parent_z) == (0.0, None)
    assert (storeys[33].world_z, storeys[33].parent_z) == (None, None)
    assert storeys[34].name == "" and storeys[34].elevation is None
    assert model.ordered_storeys()[-1].eid == 34
    assert model.storey_by_name("WithParent") is storeys[31]
    assert model.storey_by_name("Nobody") is None


def test_a_placement_that_points_to_nothing_is_the_origin() -> None:
    model = model_of("#22=IFCLOCALPLACEMENT($,#99);", "#23=IFCLOCALPLACEMENT(#98,#97);",
                     storey_line(30, "Lv", 0.0, "#22"), storey_line(31, "Lw", 0.0, "#23"))
    assert model.storeys[30].world_z == 0.0 and model.storeys[31].world_z == 0.0


def test_a_contained_element_that_does_not_exist_is_not_counted() -> None:
    model = model_of("#40=IFCROOF('g',$,'R',$,$,$,$,$,.FLAT_ROOF.);", storey_line(30, "Lv", 0.0),
                     "#41=IFCRELCONTAINEDINSPATIALSTRUCTURE('g',$,$,$,(#40,#99),#30);")
    assert dict(model.storeys[30].contained) == {"IFCROOF": 1}


def test_a_two_dimensional_placement_turns_the_body() -> None:
    lines, shape = _plain_face()
    model = model_of("#40=IFCCARTESIANPOINT((1.,2.));", "#41=IFCDIRECTION((0.,1.));",
                     "#42=IFCAXIS2PLACEMENT2D(#40,#41);", "#43=IFCLOCALPLACEMENT($,#42);",
                     "#44=IFCAXIS2PLACEMENT2D(#40,$);", "#45=IFCLOCALPLACEMENT($,#44);",
                     *lines, space_line(50, "T-1", shape, placement="#43"),
                     space_line(51, "T-2", shape, placement="#45"))
    # local x runs along world Y and local y along world -X, from the origin (1, 2)
    corners = {(x, y) for x, y, _ in model.spaces[50].points}
    assert corners == {(1.0, 2.0), (1.0, 4.0), (0.0, 4.0), (0.0, 2.0)}
    # without a reference direction the axes are those of the world, moved to the origin
    assert {(x, y) for x, y, _ in model.spaces[51].points} == {(1.0, 2.0), (3.0, 2.0), (3.0, 3.0), (1.0, 3.0)}


# ---------------------------------------------------------------- property sets and quantity sets

def test_property_values_without_type_and_sets_that_cannot_be_read() -> None:
    model = model_of(
        storey_line(30, "Lv", 0.0), space_line(50, "P-1"),
        *pset(60, "Bldg_Room", {"Plain": "'bare text'", "Typed": "IFCLABEL('x')"}, [50]),
        "#70=IFCPROPERTYENUMERATEDVALUE('Listed',$,(IFCLABEL('a')),$);",
        "#71=IFCPROPERTYSET('g71',$,'Other',$,(#70,#98));",
        "#72=IFCRELDEFINESBYPROPERTIES('g72',$,$,$,(#50),#71);",
        "#73=IFCRELDEFINESBYPROPERTIES('g73',$,$,$,(#50),#99);",           # a definition that does not exist
        "#74=IFCPROPERTYSETTEMPLATE('g74',$,'Template',$,$,$,$);",
        "#75=IFCRELDEFINESBYPROPERTIES('g75',$,$,$,(#50),#74);")           # a definition of another kind
    space = model.spaces[50]
    assert space.psets == {"Bldg_Room": {"Plain": "bare text", "Typed": "x"}, "Other": {}}
    assert space.types["Bldg_Room"] == {"Plain": "", "Typed": "IfcLabel"}
    assert space.find("Typed") == ("Bldg_Room", "x") and space.find("Nothing") is None
    assert space.prop("Bldg_Room", "Typed") == "x" and space.prop("Gone", "Typed") is None
    assert type_of("text") == "" and type_of(None) == ""


def test_a_quantity_set_is_read_with_the_type_of_each_quantity() -> None:
    model = model_of(
        space_line(50, "Q-1"), space_line(51, "Q-2"),
        "#60=IFCQUANTITYAREA('NetFloorArea',$,$,12.5,$);",
        "#61=IFCQUANTITYAREA('Short');",
        "#62=IFCELEMENTQUANTITY('g62',$,'Qto_Space',$,$,(#60,#61,#99));",
        "#63=IFCRELDEFINESBYPROPERTIES('g63',$,$,$,(#50),#62);")
    space = model.spaces[50]
    assert space.quantity_sets == ("Qto_Space",)
    assert space.psets == {"Qto_Space": {"NetFloorArea": 12.5}}
    # a type without a usual spelling is written from its upper case: "Ifc" and the rest in title case
    assert space.types == {"Qto_Space": {"NetFloorArea": "IfcQuantityarea"}}
    assert model.spaces[51].quantity_sets == ()
    assert ("Qto_Space", "NetFloorArea") in model.property_names


def test_the_property_names_skip_what_has_no_name() -> None:
    model = model_of(
        space_line(50, "N-1"),
        "#60=IFCPROPERTYSINGLEVALUE($,$,IFCLABEL('x'),$);",
        "#61=IFCPROPERTYSINGLEVALUE('Kept',$,IFCLABEL('x'),$);",
        "#62=IFCPROPERTYSET('g62',$,'Set_A',$,(#60,#61,#99));",
        "#63=IFCPROPERTYSET('g63',$,$,$,(#61));")
    assert model.property_names == (("Set_A", "Kept"), ("", "Kept"))


# ---------------------------------------------------------------- Body items

def test_faces_that_lie_on_edge_are_not_in_the_footprint() -> None:
    wall = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 0.0, 3.0), (0.0, 0.0, 3.0)]
    lines, shape = brep(100, [[("outer", _SQUARE)], [("outer", wall)]])
    model = model_of(*METRES, *lines, space_line(50, "W-1", f"#{shape}"))
    space = model.spaces[50]
    assert len(space.faces) == 2 and len(space.footprint) == 1


def test_a_representation_that_is_not_a_body_or_is_missing_gives_no_faces() -> None:
    model = model_of("#40=IFCSHAPEREPRESENTATION($,'Axis','Curve2D',())",
                     "#41=IFCPRODUCTDEFINITIONSHAPE($,$,(#40,#98));",
                     "#42=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#97));",
                     "#43=IFCPRODUCTDEFINITIONSHAPE($,$,(#42));",
                     space_line(50, "E-1", "#41"), space_line(51, "E-2", "#43"), space_line(52, "E-3", "#96"))
    assert all(not space.faces and not space.unsupported for space in model.spaces.values())


def test_a_face_without_a_polygon_loop_is_left_out() -> None:
    model = model_of("#40=IFCEDGELOOP(());", "#41=IFCFACEOUTERBOUND(#40,.T.);", "#42=IFCFACE((#41,#99));",
                     "#43=IFCCLOSEDSHELL((#42,#98));", "#44=IFCFACETEDBREP(#43);",
                     "#45=IFCSHAPEREPRESENTATION($,'Body','Brep',(#44));",
                     "#46=IFCPRODUCTDEFINITIONSHAPE($,$,(#45));", space_line(50, "L-1", "#46"))
    assert model.spaces[50].faces == [] and model.spaces[50].unsupported == ()


def _mapped(source: str, inner: list[str]) -> list[str]:
    return [*inner, "#80=IFCCARTESIANPOINT((10.,0.,0.));", "#81=IFCAXIS2PLACEMENT3D(#80,$,$);",
            f"#82=IFCREPRESENTATIONMAP(#81,{source});", "#83=IFCMAPPEDITEM(#82,$);",
            "#84=IFCSHAPEREPRESENTATION($,'Body','MappedRepresentation',(#83));",
            "#85=IFCPRODUCTDEFINITIONSHAPE($,$,(#84));", space_line(50, "M-1", "#85")]


def test_a_mapped_item_is_placed_by_its_map_origin() -> None:
    lines, shape = brep(100, [[("outer", _SQUARE)]])
    model = model_of(*_mapped(f"#{int(shape) - 1}", lines))
    assert {x for x, _, _ in model.spaces[50].points} == {10.0, 12.0}


def test_a_mapped_item_without_its_source_or_going_around_in_a_circle_gives_no_faces() -> None:
    gone = model_of("#83=IFCMAPPEDITEM(#99,$);", "#84=IFCSHAPEREPRESENTATION($,'Body','M',(#83));",
                    "#85=IFCPRODUCTDEFINITIONSHAPE($,$,(#84));", space_line(50, "M-1", "#85"))
    assert gone.spaces[50].faces == []
    circle = model_of(*_mapped("#84", []))
    assert circle.spaces[50].faces == [] and circle.spaces[50].unsupported == ()


def _doubling_chain(levels: int, copies: int = 2) -> list[str]:
    """A space whose Body holds one mapped item `copies` times; the map's representation holds the next mapped item
    `copies` times, and so on `levels` times (a diamond, no circle): with two copies the visits double at each level."""
    twice = lambda ref: ",".join([ref] * copies)  # noqa: E731
    lines = ["#80=IFCCARTESIANPOINT((0.,0.,0.));", "#81=IFCAXIS2PLACEMENT3D(#80,$,$);"]
    for level in range(levels):
        item, rep, nxt = 1000 + level * 10, 1001 + level * 10, 1011 + level * 10
        lines += [f"#{item}=IFCMAPPEDITEM(#{item + 2},$);", f"#{item + 2}=IFCREPRESENTATIONMAP(#81,#{nxt});",
                  f"#{rep}=IFCSHAPEREPRESENTATION($,'Body','M',({twice(f'#{item}')}));"]
    lines += [f"#{1001 + levels * 10}=IFCSHAPEREPRESENTATION($,'Body','M',());",
              f"#90=IFCSHAPEREPRESENTATION($,'Body','M',({twice('#1000')}));",
              "#91=IFCPRODUCTDEFINITIONSHAPE($,$,(#90));", space_line(50, "D-1", "#91")]
    return lines


def test_a_mapped_item_that_holds_itself_twice_ends_fast_without_geometry() -> None:
    lines = ["#83=IFCMAPPEDITEM(#82,$);", "#80=IFCCARTESIANPOINT((0.,0.,0.));", "#81=IFCAXIS2PLACEMENT3D(#80,$,$);",
             "#82=IFCREPRESENTATIONMAP(#81,#84);",
             "#84=IFCSHAPEREPRESENTATION($,'Body','M',(#83,#83));",
             "#85=IFCPRODUCTDEFINITIONSHAPE($,$,(#84));", space_line(50, "S-1", "#85")]
    started = time.perf_counter()
    model = model_of(*lines, max_space_faces=20000, max_space_work=50000)
    assert time.perf_counter() - started < 2.0
    assert model.spaces[50].faces == [] and model.spaces[50].unsupported == ()


def test_a_body_that_doubles_its_visits_at_each_level_goes_over_the_work_limit_fast() -> None:
    started = time.perf_counter()
    model = model_of(*_doubling_chain(40), max_space_faces=20000, max_space_work=3000)
    assert time.perf_counter() - started < 2.0
    assert model.spaces[50].faces == []
    assert (model.spaces[50].not_computed, model.spaces[50].over_limit) == ("work", 3000)


def test_a_chain_of_mapped_items_deeper_than_the_depth_limit_gives_no_faces() -> None:
    """Guard test: it passed before the work limit too (the depth limit ends the chain, not the work limit)."""
    model = model_of(*_doubling_chain(70, copies=1), max_space_work=100000)
    assert model.spaces[50].faces == [] and model.spaces[50].not_computed == ""


def test_the_work_limit_of_a_space_is_exact() -> None:
    # Reads: the shape, the representation and three items.
    lines = ["#40=IFCEXTRUDEDAREASOLID($,$,$,1.);", "#41=IFCEXTRUDEDAREASOLID($,$,$,2.);",
             "#42=IFCEXTRUDEDAREASOLID($,$,$,3.);", "#43=IFCSHAPEREPRESENTATION($,'Body','S',(#40,#41,#42));",
             "#44=IFCPRODUCTDEFINITIONSHAPE($,$,(#43));", space_line(50, "B-1", "#44")]
    assert model_of(*lines, max_space_work=5).spaces[50].not_computed == ""
    over = model_of(*lines, max_space_work=4).spaces[50]
    assert (over.not_computed, over.over_limit, over.faces) == ("work", 4, [])


def _empty_face_diamond(copies: int = 10000) -> list[str]:
    """A diamond of mapped items (three levels, each holding the next twice) over a brep that is met four times; its
    shell names one empty face `copies` times (no loop, so no face is ever collected)."""
    refs = ",".join(["#10"] * copies)
    return ["#10=IFCFACE(());", f"#11=IFCCLOSEDSHELL(({refs}));", "#12=IFCFACETEDBREP(#11);",
            "#80=IFCCARTESIANPOINT((0.,0.,0.));", "#81=IFCAXIS2PLACEMENT3D(#80,$,$);",
            "#1000=IFCMAPPEDITEM(#1002,$);", "#1002=IFCREPRESENTATIONMAP(#81,#1011);",
            "#1001=IFCSHAPEREPRESENTATION($,'Body','M',(#1000,#1000));",
            "#1010=IFCMAPPEDITEM(#1012,$);", "#1012=IFCREPRESENTATIONMAP(#81,#1021);",
            "#1011=IFCSHAPEREPRESENTATION($,'Body','M',(#1010,#1010));",
            "#1020=IFCMAPPEDITEM(#1022,$);", "#1022=IFCREPRESENTATIONMAP(#81,#1031);",
            "#1021=IFCSHAPEREPRESENTATION($,'Body','M',(#1020,#1020));",
            "#1031=IFCSHAPEREPRESENTATION($,'Body','M',(#12,#12,#12,#12));",
            "#90=IFCSHAPEREPRESENTATION($,'Body','M',(#1000,#1000));",
            "#91=IFCPRODUCTDEFINITIONSHAPE($,$,(#90));", space_line(50, "E-1", "#91")]


def test_a_diamond_of_mapped_items_over_a_brep_of_empty_faces_ends_fast_with_the_work_reason() -> None:
    started = time.perf_counter()
    model = model_of(*_empty_face_diamond(), max_space_faces=20000, max_space_work=200000)
    assert time.perf_counter() - started < 2.0
    assert (model.spaces[50].faces, model.spaces[50].not_computed) == ([], "work")


def test_a_loop_of_many_points_goes_over_the_work_limit() -> None:
    points = [(float(i), 0.0, 0.0) for i in range(50)]
    lines, shape = brep(100, [[("outer", points)]])
    lines.append(space_line(50, "P-1", f"#{shape}"))
    assert model_of(*lines, max_space_work=60).spaces[50].not_computed == ""
    over = model_of(*lines, max_space_work=40).spaces[50]
    assert (over.faces, over.not_computed, over.over_limit) == ([], "work", 40)


def test_the_work_limit_of_the_model_stops_every_later_space() -> None:
    lines, shape = brep(100, [[("outer", _SQUARE)]])
    # One square costs: shape, rep, brep, shell, face, bound, loop and 4 points = 11 reads.
    both = [*lines, space_line(50, "A-1", f"#{shape}"), space_line(51, "A-2", f"#{shape}")]
    fits = model_of(*both, max_model_work=22)
    assert all(space.faces and space.not_computed == "" for space in fits.spaces.values())
    over = model_of(*both, max_model_work=21)
    assert over.spaces[50].faces and over.spaces[50].not_computed == ""
    assert (over.spaces[51].faces, over.spaces[51].not_computed, over.spaces[51].over_limit) == ([], "model work", 21)


def test_a_space_after_the_model_limit_is_not_read_at_all() -> None:
    lines, shape = brep(100, [[("outer", _SQUARE)]])
    model = model_of(*lines, space_line(50, "A-1", f"#{shape}"), space_line(51, "A-2", f"#{shape}"),
                     space_line(52, "A-3", f"#{shape}"), max_model_work=5)
    assert [model.spaces[eid].not_computed for eid in (50, 51, 52)] == ["model work"] * 3


def test_the_face_limit_is_a_reason_of_its_own() -> None:
    lines, shape = brep(100, [[("outer", _SQUARE)], [("outer", _SQUARE)]])
    over = model_of(*lines, space_line(50, "F-1", f"#{shape}"), max_space_faces=1).spaces[50]
    assert (over.faces, over.not_computed, over.over_limit) == ([], "faces", 1)


def test_a_body_item_the_reader_does_not_compute_is_named_once() -> None:
    model = model_of("#40=IFCEXTRUDEDAREASOLID($,$,$,1.);", "#41=IFCEXTRUDEDAREASOLID($,$,$,2.);",
                     "#42=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#40,#41));",
                     "#43=IFCPRODUCTDEFINITIONSHAPE($,$,(#42));", space_line(50, "X-1", "#43"))
    assert model.spaces[50].unsupported == ("IfcExtrudedAreaSolid",)
