"""The IFC model of the IFC family (K11, 1.12.2026): units, project, storeys, spaces with their property sets, their
storey by aggregation and their Body geometry in world coordinates, read from a parsed STEP model (step.py). Nothing
here knows any name or value of a particular model."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property

from genai_skopje.ifcfam.geometry import Frame, Polygon, frame_of, ring_area
from genai_skopje.ifcfam.step import Enum, StepModel, Typed

# The SI prefixes of IfcSIUnit.
PREFIX = {"EXA": 1e18, "PETA": 1e15, "TERA": 1e12, "GIGA": 1e9, "MEGA": 1e6, "KILO": 1e3, "HECTO": 1e2, "DECA": 1e1,
          "DECI": 1e-1, "CENTI": 1e-2, "MILLI": 1e-3, "MICRO": 1e-6, "NANO": 1e-9, "PICO": 1e-12, "FEMTO": 1e-15,
          "ATTO": 1e-18}
_BODY = "body"
_MIN_FACE_AREA = 1e-9
_MAX_DEPTH = 64


class _Over(Exception):
    """The collecting of a space's Body went over a limit: its reason ("faces", "work" or "model work") and the limit."""

    def __init__(self, reason: str, limit: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.limit = limit


class _Work:
    """What the collecting of the Body geometry may still spend. Every entity read is one unit of work, so the cost is
    bounded whatever the shape of the model (a diamond of mapped items, a loop of many points, empty faces). A limit
    of None is no limit. A limit that is crossed raises `_Over` at once."""

    def __init__(self, max_faces: int | None, max_space_work: int | None, max_model_work: int | None) -> None:
        self.max_faces = max_faces
        self.max_space_work = max_space_work
        self.max_model_work = max_model_work
        self.model_used = 0
        self.space_used = 0
        self.faces = 0

    def start_space(self) -> None:
        self.space_used = 0
        self.faces = 0

    def model_spent(self) -> bool:
        return self.max_model_work is not None and self.model_used > self.max_model_work

    def charge(self) -> None:
        """Count one entity read."""
        self.space_used += 1
        self.model_used += 1
        if self.max_model_work is not None and self.model_used > self.max_model_work:
            raise _Over("model work", self.max_model_work)
        if self.max_space_work is not None and self.space_used > self.max_space_work:
            raise _Over("work", self.max_space_work)

    def add_face(self) -> None:
        self.faces += 1
        if self.max_faces is not None and self.faces > self.max_faces:
            raise _Over("faces", self.max_faces)


def plain(value: object) -> object:
    """A property value without its type: IFCLABEL('x') -> 'x', IFCBOOLEAN(.T.) -> 'T'."""
    while isinstance(value, Typed):
        value = value.args[0] if value.args else None
    return str(value) if isinstance(value, Enum) else value


def type_of(value: object) -> str:
    """The IFC type of a typed value in its usual spelling (IFCLABEL -> IfcLabel), "" for an untyped one."""
    if not isinstance(value, Typed):
        return ""
    return IFC_TYPE_NAMES.get(value.type, entity_name(value.type))


# The usual spelling of the IFC value types that property sets hold.
IFC_TYPE_NAMES = {"IFCLABEL": "IfcLabel", "IFCTEXT": "IfcText", "IFCIDENTIFIER": "IfcIdentifier",
                  "IFCBOOLEAN": "IfcBoolean", "IFCLOGICAL": "IfcLogical", "IFCREAL": "IfcReal",
                  "IFCINTEGER": "IfcInteger", "IFCAREAMEASURE": "IfcAreaMeasure",
                  "IFCLENGTHMEASURE": "IfcLengthMeasure", "IFCVOLUMEMEASURE": "IfcVolumeMeasure",
                  "IFCPOSITIVELENGTHMEASURE": "IfcPositiveLengthMeasure", "IFCCOUNTMEASURE": "IfcCountMeasure",
                  "IFCPLANEANGLEMEASURE": "IfcPlaneAngleMeasure", "IFCTHERMODYNAMICTEMPERATUREMEASURE":
                      "IfcThermodynamicTemperatureMeasure", "IFCPOWERMEASURE": "IfcPowerMeasure",
                  "IFCENERGYMEASURE": "IfcEnergyMeasure"}

# The IFC entity types in their usual spelling, for the sentences (an unknown one is written from its upper case).
ENTITY_NAMES = {"IFCSPACE": "IfcSpace", "IFCROOF": "IfcRoof", "IFCSLAB": "IfcSlab", "IFCWALL": "IfcWall",
                "IFCWALLSTANDARDCASE": "IfcWallStandardCase", "IFCBEAM": "IfcBeam", "IFCCOLUMN": "IfcColumn",
                "IFCDOOR": "IfcDoor", "IFCWINDOW": "IfcWindow", "IFCSTAIR": "IfcStair", "IFCRAILING": "IfcRailing",
                "IFCCOVERING": "IfcCovering", "IFCFOOTING": "IfcFooting", "IFCPILE": "IfcPile",
                "IFCBUILDINGELEMENTPROXY": "IfcBuildingElementProxy", "IFCFURNISHINGELEMENT": "IfcFurnishingElement",
                "IFCFLOWTERMINAL": "IfcFlowTerminal", "IFCMEMBER": "IfcMember", "IFCPLATE": "IfcPlate",
                "IFCCURTAINWALL": "IfcCurtainWall", "IFCRAMP": "IfcRamp", "IFCSTAIRFLIGHT": "IfcStairFlight",
                "IFCOPENINGELEMENT": "IfcOpeningElement",
                "IFCEXTRUDEDAREASOLID": "IfcExtrudedAreaSolid", "IFCREVOLVEDAREASOLID": "IfcRevolvedAreaSolid",
                "IFCBOOLEANRESULT": "IfcBooleanResult", "IFCBOOLEANCLIPPINGRESULT": "IfcBooleanClippingResult",
                "IFCFACETEDBREPWITHVOIDS": "IfcFacetedBrepWithVoids", "IFCADVANCEDBREP": "IfcAdvancedBrep",
                "IFCTRIANGULATEDFACESET": "IfcTriangulatedFaceSet", "IFCPOLYGONALFACESET": "IfcPolygonalFaceSet",
                "IFCSHELLBASEDSURFACEMODEL": "IfcShellBasedSurfaceModel", "IFCCSGSOLID": "IfcCsgSolid",
                "IFCSWEPTDISKSOLID": "IfcSweptDiskSolid", "IFCGEOMETRICSET": "IfcGeometricSet", "IFCZONE": "IfcZone",
                "IFCBUILDINGSTOREY": "IfcBuildingStorey", "IFCSITE": "IfcSite", "IFCBUILDING": "IfcBuilding"}


def entity_name(etype: str) -> str:
    return ENTITY_NAMES.get(etype, "Ifc" + etype[3:].title() if etype.startswith("IFC") else etype)


@dataclass(frozen=True)
class Unit:
    """A unit of the project: its kind (LENGTHUNIT, ...), its text (e.g. "millimetre") and the factor to SI."""
    kind: str
    text: str
    factor: float


@dataclass
class Storey:
    eid: int
    name: str
    elevation: float | None
    children: list[int] = field(default_factory=list)
    # The Z of the origin of its placement in the world (model units).
    world_z: float | None = None
    # The Z of the origin of the placement its own is relative to, in the world (model units), None when it has none.
    parent_z: float | None = None
    # The types of the elements it contains (IfcRelContainedInSpatialStructure) and how many of each.
    contained: Counter = field(default_factory=Counter)


@dataclass
class Space:
    eid: int
    name: str
    long_name: str
    storey: int | None
    psets: dict[str, dict[str, object]]
    # The IFC type of each value (IfcLabel, IfcBoolean, ...), by property set and name.
    types: dict[str, dict[str, str]] = field(default_factory=dict)
    # The names of its property sets that are quantity sets (IfcElementQuantity).
    quantity_sets: tuple[str, ...] = ()
    # The faces of the Body in world coordinates (model units), each an outer loop and its inner loops.
    faces: list[tuple[tuple[tuple[float, float, float], ...], ...]] = field(default_factory=list)
    # The types of the Body items the reader does not compute (usual spelling), and why the Body was not computed
    # ("" when it was; "faces", "work" or "model work") with the limit that was crossed: such a space has no faces.
    unsupported: tuple[str, ...] = ()
    not_computed: str = ""
    over_limit: int = 0

    def prop(self, pset: str, name: str) -> object:
        return self.psets.get(pset, {}).get(name)

    def find(self, name: str) -> tuple[str, object] | None:
        """(property set, value) of the first property of this name in any set, None when it has none."""
        for pset, props in self.psets.items():
            if name in props:
                return pset, props[name]
        return None

    @cached_property
    def points(self) -> list[tuple[float, float, float]]:
        return [point for face in self.faces for loop in face for point in loop]

    @cached_property
    def footprint(self) -> list[Polygon]:
        """The faces projected on XY that are not on edge (each a polygon with its holes)."""
        found: list[Polygon] = []
        for face in self.faces:
            rings = tuple(tuple((x, y) for x, y, _ in loop) for loop in face)
            if rings and abs(ring_area(rings[0])) > _MIN_FACE_AREA:
                found.append(rings)
        return found


_SI_NAMES = {"METRE": "metre", "SQUARE_METRE": "square metre", "CUBIC_METRE": "cubic metre", "RADIAN": "radian"}


def _unit_text(prefix: str | None, name: str) -> str:
    base = _SI_NAMES.get(name, name.lower().replace("_", " "))
    if not prefix:
        return base
    head = prefix.lower()
    if base.startswith(("square ", "cubic ")):
        word, rest = base.split(" ", 1)
        return f"{word} {head}{rest}"
    return f"{head}{base}"


class IfcModel:
    """What the family reads of one IFC model."""

    def __init__(self, step: StepModel, max_space_faces: int | None = None, max_space_work: int | None = None,
                 max_model_work: int | None = None) -> None:
        self.step = step
        self.max_space_faces = max_space_faces
        self.max_space_work = max_space_work
        self.max_model_work = max_model_work
        self.schema = step.schema
        self.description = step.description
        self.units = self._units()
        self.project_eid, self.project_name, self.project_phase = self._project()
        self.storeys = self._storeys()
        self.spaces = self._spaces()

    # The parts of the model.

    def _ent(self, ref: object) -> tuple[str, tuple] | None:
        return self.step.get(ref)

    def _units(self) -> dict[str, Unit]:
        found: dict[str, Unit] = {}
        for eid in self.step.of_type("IFCPROJECT"):
            assignment = self._ent(self.step.entities[eid][1][8])
            for ref in (assignment[1][0] if assignment else ()):
                entity = self._ent(ref)
                if entity is None:
                    continue
                etype, args = entity
                if etype == "IFCSIUNIT":
                    kind, prefix, name = str(args[1]), args[2], str(args[3])
                    found[kind] = Unit(kind, _unit_text(str(prefix) if prefix else None, name),
                                       PREFIX.get(str(prefix), 1.0) if prefix else 1.0)
                elif etype == "IFCCONVERSIONBASEDUNIT":
                    kind = str(args[1])
                    found[kind] = Unit(kind, str(args[2]), self._conversion_factor(args[3]))
        return found

    def _conversion_factor(self, ref: object, depth: int = 0) -> float:
        """The factor of an IfcMeasureWithUnit to SI: its value times the factor of its unit component (an SI unit
        with its prefix, or another conversion based unit, followed up to a depth limit)."""
        measure = self._ent(ref)
        if measure is None or depth > _MAX_DEPTH:
            return 1.0
        value = plain(measure[1][0])
        factor = float(value) if isinstance(value, (int, float)) else 1.0
        component = self._ent(measure[1][1]) if len(measure[1]) > 1 else None
        if component is None:
            return factor
        if component[0] == "IFCSIUNIT":
            prefix = component[1][2]
            return factor * (PREFIX.get(str(prefix), 1.0) if prefix else 1.0)
        if component[0] == "IFCCONVERSIONBASEDUNIT":
            return factor * self._conversion_factor(component[1][3], depth + 1)
        return factor

    def length_factor(self) -> float:
        unit = self.units.get("LENGTHUNIT")
        return unit.factor if unit else 1.0

    def _project(self) -> tuple[int | None, str, str]:
        for eid in self.step.of_type("IFCPROJECT"):
            args = self.step.entities[eid][1]
            return eid, str(args[2] or ""), str(args[6] or "")
        return None, "", ""

    def _aggregates(self) -> dict[int, list[int]]:
        found: dict[int, list[int]] = defaultdict(list)
        for eid in self.step.of_type("IFCRELAGGREGATES"):
            args = self.step.entities[eid][1]
            found[int(args[4])].extend(int(item) for item in args[5])
        return found

    def _contained(self) -> dict[int, Counter]:
        found: dict[int, Counter] = defaultdict(Counter)
        for eid in self.step.of_type("IFCRELCONTAINEDINSPATIALSTRUCTURE"):
            args = self.step.entities[eid][1]
            for item in args[4]:
                entity = self.step.entities.get(int(item))
                if entity is not None:
                    found[int(args[5])][entity[0]] += 1
        return found

    def _storeys(self) -> dict[int, Storey]:
        aggregates = self._aggregates()
        contained = self._contained()
        found = {}
        for eid in self.step.of_type("IFCBUILDINGSTOREY"):
            args = self.step.entities[eid][1]
            elevation = float(args[9]) if isinstance(args[9], (int, float)) else None
            children = [item for item in aggregates.get(eid, []) if self.step.entities.get(item, ("",))[0] == "IFCSPACE"]
            storey = Storey(eid, str(args[2] or ""), elevation, children, contained=contained.get(eid, Counter()))
            if args[5] is not None:
                storey.world_z = self._frame(args[5]).origin[2]
                placement = self._ent(args[5])
                if placement is not None and placement[0] == "IFCLOCALPLACEMENT" and placement[1][0] is not None:
                    storey.parent_z = self._frame(placement[1][0]).origin[2]
            found[eid] = storey
        return found

    def _psets(self) -> tuple[dict, dict, dict]:
        values: dict[int, dict[str, dict[str, object]]] = defaultdict(dict)
        types: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
        quantities: dict[int, list[str]] = defaultdict(list)
        for eid in self.step.of_type("IFCRELDEFINESBYPROPERTIES"):
            args = self.step.entities[eid][1]
            definition = self._ent(args[5])
            if definition is None:
                continue
            dtype, dargs = definition
            props: dict[str, object] = {}
            kinds: dict[str, str] = {}
            if dtype == "IFCPROPERTYSET":
                for ref in dargs[4]:
                    prop = self._ent(ref)
                    if prop and prop[0] == "IFCPROPERTYSINGLEVALUE":
                        props[str(prop[1][0])] = plain(prop[1][2])
                        kinds[str(prop[1][0])] = type_of(prop[1][2])
            elif dtype == "IFCELEMENTQUANTITY":
                for ref in dargs[5]:
                    quantity = self._ent(ref)
                    if quantity and len(quantity[1]) > 3:
                        props[str(quantity[1][0])] = plain(quantity[1][3])
                        kinds[str(quantity[1][0])] = entity_name(quantity[0])
            else:
                continue
            for target in args[4]:
                values[int(target)][str(dargs[2])] = props
                types[int(target)][str(dargs[2])] = kinds
                if dtype == "IFCELEMENTQUANTITY":
                    quantities[int(target)].append(str(dargs[2]))
        return values, types, quantities

    def _frame(self, ref: object, depth: int = 0) -> Frame:
        """The world frame of an IfcLocalPlacement."""
        entity = self._ent(ref)
        if entity is None or entity[0] != "IFCLOCALPLACEMENT" or depth > _MAX_DEPTH:
            return Frame()
        parent, relative = entity[1][0], entity[1][1]
        local = self._axis(relative)
        return local.then(self._frame(parent, depth + 1)) if parent is not None else local

    def _axis(self, ref: object) -> Frame:
        entity = self._ent(ref)
        if entity is None or entity[0] not in ("IFCAXIS2PLACEMENT3D", "IFCAXIS2PLACEMENT2D"):
            return Frame()
        args = entity[1]
        origin = self._ent(args[0])[1][0]
        if entity[0] == "IFCAXIS2PLACEMENT2D":
            ref_dir = self._ent(args[1])[1][0] if args[1] is not None else None
            return frame_of(origin, None, tuple(ref_dir) + (0.0,) if ref_dir is not None else None)
        axis = self._ent(args[1])[1][0] if args[1] is not None else None
        ref_dir = self._ent(args[2])[1][0] if args[2] is not None else None
        return frame_of(origin, axis, ref_dir)

    def _body_faces(self, shape_ref: object, frame: Frame, skipped: list[str], work: _Work) -> list:
        shape = self._read(shape_ref, work)
        faces: list = []
        if shape is None:
            return faces
        for rep_ref in shape[1][2]:
            rep = self._read(rep_ref, work)
            if rep is None or str(rep[1][1] or "").lower() != _BODY:
                continue
            for item in rep[1][3]:
                faces.extend(self._item_faces(item, frame, skipped, work))
        return faces

    def _read(self, ref: object, work: _Work) -> tuple[str, tuple] | None:
        """An entity read while the Body is collected: one unit of work."""
        work.charge()
        return self.step.get(ref)

    def _item_faces(self, ref: object, frame: Frame, skipped: list[str], work: _Work, depth: int = 0,
                    path: frozenset = frozenset()) -> list:
        entity = self._read(ref, work)
        if entity is None:
            return []
        etype, args = entity
        if etype == "IFCFACETEDBREP":
            shell = self._read(args[0], work)
            found = []
            for face_ref in (shell[1][0] if shell else ()):
                face = self._read(face_ref, work)
                loops = []
                for bound_ref in (face[1][0] if face else ()):
                    bound = self._read(bound_ref, work)
                    loop = self._read(bound[1][0], work) if bound else None
                    if loop is None or loop[0] != "IFCPOLYLOOP":
                        continue
                    points = tuple(frame.apply(tuple(float(v) for v in (self._read(p, work)[1][0] + (0.0,))[:3]))
                                   for p in loop[1][0])
                    if bound[0] == "IFCFACEOUTERBOUND":
                        loops.insert(0, points)
                    else:
                        loops.append(points)
                if loops:
                    work.add_face()
                    found.append(tuple(loops))
            return found
        if etype == "IFCMAPPEDITEM":
            source = self._read(args[0], work)
            if source is None or ref in path:
                return []
            work.charge()
            inner = self._axis(source[1][0]).then(frame)
            rep = self._read(source[1][1], work)
            if depth > _MAX_DEPTH:
                return []
            inside = path | {ref}
            return [face for item in (rep[1][3] if rep else ())
                    for face in self._item_faces(item, inner, skipped, work, depth + 1, inside)]
        skipped.append(entity_name(etype))
        return []

    def _spaces(self) -> dict[int, Space]:
        values, types, quantities = self._psets()
        storey_of = {child: eid for eid, storey in self.storeys.items() for child in storey.children}
        found = {}
        work = _Work(self.max_space_faces, self.max_space_work, self.max_model_work)
        for eid in self.step.of_type("IFCSPACE"):
            args = self.step.entities[eid][1]
            space = Space(eid, str(args[2] or ""), str(args[7] or ""), storey_of.get(eid), values.get(eid, {}),
                          types.get(eid, {}), tuple(quantities.get(eid, ())))
            skipped: list[str] = []
            work.start_space()
            if work.model_spent():
                space.not_computed, space.over_limit = "model work", work.max_model_work
            else:
                try:
                    space.faces = self._body_faces(args[6], self._frame(args[5]), skipped, work)
                except _Over as over:
                    space.faces = []
                    space.not_computed, space.over_limit = over.reason, over.limit
            space.unsupported = tuple(dict.fromkeys(skipped))
            found[eid] = space
        return found

    # Questions about the whole model.

    def storey_by_name(self, name: str) -> Storey | None:
        return next((storey for storey in self.storeys.values() if storey.name == name), None)

    def ordered_storeys(self) -> list[Storey]:
        """The storeys by elevation (those without one last), then by id."""
        return sorted(self.storeys.values(), key=lambda s: (s.elevation is None, s.elevation or 0.0, s.eid))

    @cached_property
    def property_names(self) -> tuple[tuple[str, str], ...]:
        """(property set, property name) of every single value and quantity of the model, once each, in id order."""
        found: dict[tuple[str, str], None] = {}
        for eid in self.step.of_type("IFCPROPERTYSET", "IFCELEMENTQUANTITY"):
            etype, args = self.step.entities[eid]
            refs = args[4] if etype == "IFCPROPERTYSET" else args[5]
            for ref in refs:
                prop = self._ent(ref)
                if prop is not None and prop[1] and isinstance(prop[1][0], str):
                    found[(str(args[2] or ""), prop[1][0])] = None
        return tuple(found)
