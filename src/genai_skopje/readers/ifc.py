"""Streamed ISO 10303-21 (STEP / IFC) reader using the standard library (#653, 18.11.2026).

Reads input in settings.sniff_bytes chunks via readers.text_blocks so skipped entities (_SKIP_ENTITIES: pure geometry,
placements, styles, history) are discarded during scanning without retaining their arguments. Semantic and auxiliary
entities are held in model.entities to join cross-references, bounded by settings.max_ifc_bytes,
settings.max_ifc_entities, settings.max_markup_depth, settings.max_ifc_token_chars, and
settings.max_ifc_followed_entities; decodes STEP escapes (\\X2\\, \\X4\\, \\X\\HH, \\PA..-I\\\\S\\, \\N\\, \\T\\,
\\\\) and joins header/units/CRS, property sets, quantities, type properties, materials, classifications and groups
onto semantic entities.
"""

import math
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Entity, Key, Locator, Pointer
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError, Scalar
from genai_skopje.readers.encoding import detect_encoding, text_blocks
from genai_skopje.readers.jsondoc import scalar_text as json_scalar_text
from genai_skopje.readers.xlsx import scalar_text

_IFC_DISPLAY = {
    "IFCPROJECT": "IfcProject", "IFCSITE": "IfcSite", "IFCBUILDING": "IfcBuilding",
    "IFCBUILDINGSTOREY": "IfcBuildingStorey", "IFCSPACE": "IfcSpace", "IFCWALL": "IfcWall",
    "IFCWALLSTANDARDCASE": "IfcWallStandardCase", "IFCWALLTYPE": "IfcWallType",
    "IFCDOOR": "IfcDoor", "IFCWINDOW": "IfcWindow", "IFCSLAB": "IfcSlab",
    "IFCGEOGRAPHICELEMENT": "IfcGeographicElement", "IFCZONE": "IfcZone",
}
_SKIP_ENTITIES = frozenset({
    "IFCCARTESIANPOINT", "IFCCARTESIANPOINTLIST2D", "IFCCARTESIANPOINTLIST3D", "IFCDIRECTION",
    "IFCAXIS2PLACEMENT2D", "IFCAXIS2PLACEMENT3D", "IFCLOCALPLACEMENT", "IFCPOLYLINE", "IFCPOLYLOOP", "IFCFACE",
    "IFCFACEOUTERBOUND", "IFCFACEBOUND", "IFCOPENSHELL", "IFCCLOSEDSHELL", "IFCFACETEDBREP", "IFCEXTRUDEDAREASOLID",
    "IFCRECTANGLEPROFILEDEF", "IFCCIRCLEPROFILEDEF", "IFCARBITRARYCLOSEDPROFILEDEF",
    "IFCARBITRARYPROFILEDEFWITHVOIDS", "IFCTRIMMEDCURVE", "IFCCOMPOSITECURVE", "IFCCOMPOSITECURVESEGMENT",
    "IFCINDEXEDPOLYCURVE", "IFCBSPLINECURVEWITHKNOTS", "IFCTRIANGULATEDFACESET", "IFCPOLYGONALFACESET",
    "IFCBOOLEANCLIPPINGRESULT", "IFCHALFSPACESOLID", "IFCPLANE", "IFCSURFACEOFLINEAREXTRUSION",
    "IFCSHAPEREPRESENTATION", "IFCPRODUCTDEFINITIONSHAPE", "IFCREPRESENTATIONMAP", "IFCMAPPEDITEM",
    "IFCCARTESIANTRANSFORMATIONOPERATOR2D", "IFCCARTESIANTRANSFORMATIONOPERATOR3D",
    "IFCGEOMETRICREPRESENTATIONCONTEXT", "IFCGEOMETRICREPRESENTATIONSUBCONTEXT", "IFCVECTOR", "IFCBOUNDINGBOX",
    "IFCSTYLEDITEM", "IFCPRESENTATIONSTYLEASSIGNMENT", "IFCSURFACESTYLE", "IFCSURFACESTYLERENDERING",
    "IFCCOLOURRGB", "IFCCURVESTYLE", "IFCDRAUGHTINGPREDEFINEDCOLOUR", "IFCOWNERHISTORY", "IFCPERSON",
    "IFCORGANIZATION", "IFCPERSONANDORGANIZATION", "IFCAPPLICATION", "IFCDIMENSIONALEXPONENTS",
})
_AUXILIARY_ENTITIES = frozenset({
    "IFCUNITASSIGNMENT", "IFCSIUNIT", "IFCCONVERSIONBASEDUNIT", "IFCDERIVEDUNIT", "IFCDERIVEDUNITELEMENT",
    "IFCMEASUREWITHUNIT", "IFCPROJECTEDCRS", "IFCMAPCONVERSION",
    "IFCPROPERTYSET", "IFCPROPERTYSINGLEVALUE", "IFCPROPERTYENUMERATEDVALUE", "IFCPROPERTYBOUNDEDVALUE",
    "IFCPROPERTYLISTVALUE", "IFCCOMPLEXPROPERTY", "IFCELEMENTQUANTITY", "IFCQUANTITYLENGTH", "IFCQUANTITYAREA",
    "IFCQUANTITYVOLUME", "IFCQUANTITYCOUNT", "IFCQUANTITYWEIGHT", "IFCQUANTITYTIME", "IFCQUANTITYNUMBER",
    "IFCPHYSICALCOMPLEXQUANTITY",
    "IFCMATERIAL", "IFCMATERIALLAYER", "IFCMATERIALLAYERSET", "IFCMATERIALLAYERSETUSAGE", "IFCMATERIALLIST",
    "IFCMATERIALCONSTITUENT", "IFCMATERIALCONSTITUENTSET", "IFCCLASSIFICATION", "IFCCLASSIFICATIONREFERENCE",
    "IFCPOSTALADDRESS", "IFCRELAGGREGATES", "IFCRELNESTS", "IFCRELCONTAINEDINSPATIALSTRUCTURE",
    "IFCRELDEFINESBYPROPERTIES", "IFCRELDEFINESBYTYPE", "IFCRELVOIDSELEMENT", "IFCRELFILLSELEMENT",
    "IFCRELASSOCIATESMATERIAL", "IFCRELASSOCIATESCLASSIFICATION", "IFCRELASSIGNSTOGROUP",
})
_SIMPLE_ESCAPES = {"\\\\": "\\", "\\N\\": "\n", "\\T\\": "\t"}
_HEADER_NAMES = frozenset({"FILE_DESCRIPTION", "FILE_NAME", "FILE_SCHEMA"})
_ROOT_SCALAR_FIELDS: dict[str, tuple[tuple[int, str], ...]] = {
    "IFCPROJECT": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (5, "LongName")),
    "IFCSITE": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "LongName"),
                (11, "RefElevation"), (12, "LandTitleNumber")),
    "IFCBUILDING": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "LongName")),
    "IFCBUILDINGSTOREY": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "LongName"), (9, "Elevation")),
    "IFCSPACE": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "LongName")),
    "IFCWALL": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "Tag")),
    "IFCWALLSTANDARDCASE": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "Tag")),
    "IFCWALLTYPE": ((0, "GlobalId"), (3, "Description")),
    "IFCDOOR": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "Tag"),
                (8, "OverallHeight"), (9, "OverallWidth")),
    "IFCWINDOW": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "Tag"),
                  (8, "OverallHeight"), (9, "OverallWidth")),
    "IFCSLAB": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "Tag")),
    "IFCGEOGRAPHICELEMENT": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (7, "Tag")),
    "IFCZONE": ((0, "GlobalId"), (3, "Description"), (4, "ObjectType"), (5, "LongName")),
}
_GENERIC_ROOT_FIELDS = ((0, "GlobalId"), (3, "Description"))
_GENERIC_OBJECT_FIELDS = _GENERIC_ROOT_FIELDS + ((4, "ObjectType"), (7, "Tag"))
_STEP_FAST = re.compile(
    r"(?P<ws>\s+)|(?P<cmt>/\*)|(?P<str>')|(?P<punct>[(),=;*$])"
    r"|(?P<ref>#[0-9]*)|(?P<enum>\.[A-Za-z0-9_]*\.?)"
    r"|(?P<num>[+-][0-9.eE+-]*|[0-9][0-9.eE+-]*)"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_-]*)"
)
_VALID_ENUM = re.compile(r"\.[A-Za-z_][A-Za-z0-9_]*\.")
_VALID_NUM = re.compile(r"[+-]?[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?")
_EXTENDABLE = frozenset({"ref", "num", "word"})


@dataclass(frozen=True)
class _Ref:
    eid: int


@dataclass(frozen=True)
class _Enum:
    name: str


@dataclass(frozen=True)
class _Typed:
    kind: str
    value: object


@dataclass(frozen=True)
class _TypedPrefix:
    name: str


def _decode_hex_escape(raw: str, codec: str | None, name: str) -> str:
    try:
        if codec is None:
            return chr(int(raw, 16))
        return bytes.fromhex(raw).decode(codec, errors="replace")
    except ValueError as exc:
        raise ReadError("damaged", f"{name} has an invalid STEP string escape.") from exc


def _decode_step_str(text: str, name: str) -> str:
    if "\\" not in text:
        return text
    out: list[str] = []
    codepage = "iso-8859-1"
    i, n = 0, len(text)
    while i < n:
        if text[i] != "\\":
            nxt = text.find("\\", i)
            end = n if nxt == -1 else nxt
            out.append(text[i:end])
            i = end
            continue
        for seq, rep in _SIMPLE_ESCAPES.items():
            if text.startswith(seq, i):
                out.append(rep)
                i += len(seq)
                break
        else:
            if text.startswith(("\\X2\\", "\\X4\\"), i) and (end := text.find("\\X0\\", i + 4)) != -1:
                codec = "utf-16-be" if text[i + 2] == "2" else "utf-32-be"
                out.append(_decode_hex_escape(text[i + 4:end], codec, name))
                i = end + 4
            elif text.startswith("\\X\\", i) and i + 5 <= n:
                out.append(_decode_hex_escape(text[i + 3:i + 5], None, name))
                i += 5
            elif i + 4 <= n and text[i + 1] == "P" and text[i + 3] == "\\" and "A" <= text[i + 2] <= "I":
                codepage = f"iso-8859-{ord(text[i + 2]) - ord('A') + 1}"
                i += 4
            elif text.startswith("\\S\\", i) and i + 4 <= n:
                ch_ord = ord(text[i + 3])
                if not 0x20 <= ch_ord <= 0x7E:
                    raise ReadError("damaged", f"{name} has an invalid STEP string escape.")
                try:
                    out.append(bytes([ch_ord | 0x80]).decode(codepage))
                except UnicodeDecodeError as exc:
                    raise ReadError("damaged", f"{name} has an invalid STEP string escape.") from exc
                i += 4
            else:
                out.append("\\")
                i += 1
    return "".join(out)


class _StepScanner:
    def __init__(self, inp: Input, settings: ReaderSettings) -> None:
        self.name = inp.name
        self.blocks = text_blocks(inp, settings)
        self.max_token_chars = settings.max_ifc_token_chars
        self.max_chars = settings.max_ifc_bytes
        self.buf = ""
        self.pos = 0
        self.eof = False
        self.chars_read = 0

    def _ensure(self, count: int = 1) -> bool:
        while len(self.buf) - self.pos < count and not self.eof:
            chunk = next(self.blocks, None)
            if chunk is None:
                self.eof = True
                break
            self.chars_read += len(chunk)
            if self.chars_read > self.max_chars:
                raise ReadError("too_large", f"{self.name} exceeds {self.max_chars} bytes.")
            self.buf = self.buf[self.pos:] + chunk
            self.pos = 0
        return len(self.buf) - self.pos >= count

    def _skip_comment(self) -> None:
        while True:
            end = self.buf.find("*/", self.pos)
            if end != -1:
                self.pos = end + 2
                return
            self.pos = max(self.pos, len(self.buf) - 1)
            if not self._ensure(2):
                raise ReadError("damaged", f"{self.name} has an unclosed STEP comment.")

    def _read_string(self) -> str:
        parts: list[str] = []
        while True:
            quote = self.buf.find("'", self.pos)
            if quote == -1:
                parts.append(self.buf[self.pos:])
                self.pos = len(self.buf)
                if not self._ensure(1):
                    raise ReadError("damaged", f"{self.name} has an unclosed STEP string.")
                continue
            parts.append(self.buf[self.pos:quote])
            self.pos = quote + 1
            if (self.pos < len(self.buf) or self._ensure(1)) and self.buf[self.pos] == "'":
                parts.append("'")
                self.pos += 1
                continue
            return _decode_step_str("".join(parts), self.name)

    def next_token(self) -> tuple[str, object] | None:
        while self.pos < len(self.buf) or self._ensure(1):
            m = _STEP_FAST.match(self.buf, self.pos)
            if m is None:
                if (not self.eof and self.buf[self.pos] == "/" and len(self.buf) - self.pos == 1
                        and self._ensure(2)):
                    continue
                raise ReadError("damaged", f"{self.name} has invalid STEP syntax.")
            kind = m.lastgroup
            if kind == "ws":
                self.pos = m.end()
                continue
            raw = m.group(0)
            if kind == "punct":
                self.pos = m.end()
                return (raw, raw)
            if len(raw) > self.max_token_chars:
                raise ReadError("too_large",
                                f"{self.name} has a STEP token longer than {self.max_token_chars} characters.")
            if (m.end() == len(self.buf) and not self.eof
                    and (kind in _EXTENDABLE or (kind == "enum" and not (len(raw) >= 2 and raw.endswith("."))))
                    and self._ensure(len(raw) + 1)):
                continue
            self.pos = m.end()
            if kind == "cmt":
                self._skip_comment()
                continue
            if kind == "str":
                return ("STR", self._read_string())
            if kind == "ref":
                if len(raw) == 1:
                    raise ReadError("damaged", f"{self.name} has invalid STEP syntax.")
                eid = int(raw[1:])
                if eid <= 0:
                    raise ReadError("damaged", f"{self.name} has invalid entity #0.")
                return ("REF", eid)
            if kind == "enum":
                if not _VALID_ENUM.fullmatch(raw):
                    raise ReadError("damaged", f"{self.name} has invalid STEP syntax.")
                return ("ENUM", raw[1:-1].upper())
            if kind == "num":
                if not _VALID_NUM.fullmatch(raw):
                    raise ReadError("damaged", f"{self.name} has invalid STEP syntax.")
                num: int | float = float(raw) if ("." in raw or "e" in raw or "E" in raw) else int(raw)
                if isinstance(num, float) and not math.isfinite(num):
                    raise ReadError("damaged", f"{self.name} has a non-finite number.")
                return ("NUM", num)
            return ("WORD", raw.upper())
        return None


def _parse_list(scanner: _StepScanner, max_depth: int) -> tuple:
    stack: list[list] = [[]]
    while True:
        tok = scanner.next_token()
        if tok is None or tok[0] == ";":
            raise ReadError("damaged", f"{scanner.name} has an unclosed parenthesis.")
        kind, val = tok
        if kind == ")":
            done = tuple(stack.pop())
            if not stack:
                return done
            if stack[-1] and isinstance(stack[-1][-1], _TypedPrefix):
                prefix = stack[-1].pop()
                stack[-1].append(_Typed(prefix.name, done[0] if len(done) == 1 else (done or None)))
            else:
                stack[-1].append(done)
        elif kind == ",":
            continue
        elif kind == "(":
            if len(stack) >= max_depth:
                raise ReadError("damaged", f"{scanner.name} is nested deeper than {max_depth} levels.")
            stack.append([])
        elif kind == "WORD":
            nxt = scanner.next_token()
            if nxt is None or nxt[0] != "(":
                raise ReadError("damaged", f"{scanner.name} has an unexpected keyword in arguments.")
            if len(stack) >= max_depth:
                raise ReadError("damaged", f"{scanner.name} is nested deeper than {max_depth} levels.")
            stack[-1].append(_TypedPrefix(val))
            stack.append([])
        elif kind == "REF":
            stack[-1].append(_Ref(val))
        elif kind == "ENUM":
            stack[-1].append(True if val == "T" else False if val == "F" else None if val == "U" else _Enum(val))
        elif kind in ("$", "*"):
            stack[-1].append(None)
        else:
            stack[-1].append(val)


def _expect(scanner: _StepScanner, kind: str, value: object = None) -> tuple[str, object]:
    tok = scanner.next_token()
    if tok is None or tok[0] != kind or (value is not None and tok[1] != value):
        raise ReadError("damaged", f"{scanner.name} is missing expected STEP syntax.")
    return tok


@dataclass
class _IfcModel:
    header: list[tuple[str, tuple]] = field(default_factory=list)
    entities: dict[int, tuple[str, tuple]] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)


_FAST_SKIP_CHARS = 256
_FAST_ARGS = rf"[0-9A-Za-z_.,+$*#\s-]{{0,{_FAST_SKIP_CHARS}}}"
_FAST_SKIP_LIST = re.compile(rf"\(({_FAST_ARGS}(?:\({_FAST_ARGS}\){_FAST_ARGS}){{0,4}})\)\s*;")


def _skip_entity_args(scanner: _StepScanner, max_depth: int) -> None:
    if (max_depth >= 2 and scanner.max_token_chars >= _FAST_SKIP_CHARS
            and (m := _FAST_SKIP_LIST.match(scanner.buf, scanner.pos - 1)) and m.end() < len(scanner.buf)):
        scanner.pos = m.end()
        return
    _parse_list(scanner, max_depth)
    _expect(scanner, ";")


def _read_header(scanner: _StepScanner, filename: str, settings: ReaderSettings) -> list[tuple[str, tuple]]:
    header: list[tuple[str, tuple]] = []
    while True:
        tok = scanner.next_token()
        if tok is None or tok[0] != "WORD":
            raise ReadError("damaged", f"{filename} has a malformed HEADER section.")
        if tok[1] == "ENDSEC":
            _expect(scanner, ";")
            return header
        _expect(scanner, "(")
        args = _parse_list(scanner, settings.max_markup_depth)
        _expect(scanner, ";")
        if tok[1] in _HEADER_NAMES:
            header.append((tok[1], args))


def step_is_ifc(inp: Input, settings: ReaderSettings) -> bool | None:
    """Whether `inp` is an ISO 10303-21 IFC model (`True`), another STEP schema (`False`), or not STEP (`None`)."""
    scanner = _StepScanner(inp, settings)
    too_large_msg: str | None = None
    hdr_tok: tuple[str, object] | None = None
    try:
        if scanner.next_token() != ("WORD", "ISO-10303-21") or scanner.next_token() != (";", ";"):
            return None
        hdr_tok = scanner.next_token()
    except ReadError as err:
        if err.kind != "too_large":
            return None
        too_large_msg = str(err)
    if too_large_msg is not None:
        raise ReadError("too_large", too_large_msg)
    if hdr_tok is not None and hdr_tok != ("WORD", "HEADER"):
        return None
    if hdr_tok is None:
        raise ReadError("damaged", f"{inp.name} is missing expected STEP syntax.")
    _expect(scanner, ";")
    schemas: list[str] = []
    for kw, args in _read_header(scanner, inp.name, settings):
        if kw == "FILE_SCHEMA":
            raw_items = args[0] if args and isinstance(args[0], tuple) else args
            schemas.extend(s.strip() for item in raw_items if isinstance(s := _unwrap(item), str) and s.strip())
    if not schemas:
        raise ReadError("damaged", f"{inp.name} has no STEP FILE_SCHEMA.")
    return any(schema.upper().startswith("IFC") for schema in schemas)


def _parse_ifc(inp: Input, settings: ReaderSettings) -> _IfcModel:
    if inp.size > settings.max_ifc_bytes:
        raise ReadError("too_large", f"{inp.name} has {inp.size} bytes, over the limit of "
                                     f"{settings.max_ifc_bytes}.")
    scanner = _StepScanner(inp, settings)
    model = _IfcModel()
    _expect(scanner, "WORD", "ISO-10303-21")
    _expect(scanner, ";")
    _expect(scanner, "WORD", "HEADER")
    _expect(scanner, ";")
    model.header.extend(_read_header(scanner, inp.name, settings))

    _expect(scanner, "WORD", "DATA")
    nxt = scanner.next_token()
    if nxt is not None and nxt[0] == "(":
        _parse_list(scanner, settings.max_markup_depth)
        _expect(scanner, ";")
    elif nxt is None or nxt[0] != ";":
        raise ReadError("damaged", f"{inp.name} is missing expected STEP syntax.")

    seen: dict[int, int] = {}
    entity_count = 0
    while True:
        tok = scanner.next_token()
        if tok is None:
            raise ReadError("damaged", f"{inp.name} is missing ENDSEC in DATA section.")
        if tok[0] == "WORD" and tok[1] == "ENDSEC":
            _expect(scanner, ";")
            break
        if tok[0] != "REF":
            raise ReadError("damaged", f"{inp.name} has a malformed DATA entity.")
        eid = tok[1]
        bucket, mask = eid >> 6, 1 << (eid & 63)
        bits = seen.get(bucket, 0)
        if bits & mask:
            raise ReadError("damaged", f"{inp.name} has duplicate entity #{eid}.")
        seen[bucket] = bits | mask
        entity_count += 1
        if entity_count > settings.max_ifc_entities:
            raise ReadError("too_large", f"{inp.name} has more than {settings.max_ifc_entities} entities.")
        _expect(scanner, "=")
        etype = _expect(scanner, "WORD")[1]
        _expect(scanner, "(")
        if etype in _SKIP_ENTITIES:
            _skip_entity_args(scanner, settings.max_markup_depth)
            continue
        args = _parse_list(scanner, settings.max_markup_depth)
        _expect(scanner, ";")
        model.entities[eid] = (etype, args)
        if etype not in _AUXILIARY_ENTITIES:
            model.order.append(eid)

    if entity_count == 0:
        raise ReadError("damaged", f"{inp.name} has no entities.")
    _expect(scanner, "WORD", "END-ISO-10303-21")
    _expect(scanner, ";")
    if scanner.next_token() is not None:
        raise ReadError("damaged", f"{inp.name} has trailing data after END-ISO-10303-21.")
    return model


def _unwrap(val: object) -> object:
    while isinstance(val, _Typed):
        val = val.value
    return val


def _val_text(val: object) -> str | None:
    val = _unwrap(val)
    if val is None or isinstance(val, _Ref):
        return None
    if isinstance(val, _Enum):
        return val.name
    if isinstance(val, tuple):
        parts = [_val_text(item) for item in val]
        return ", ".join(p for p in parts if p is not None) or None
    if isinstance(val, str):
        return " ".join(val.split()) or None
    return scalar_text(val)


def _scalar_val(val: object) -> Scalar | None:
    val = _unwrap(val)
    if isinstance(val, str):
        return " ".join(val.split()) or None
    return val if isinstance(val, (bool, int, float)) else None


def _arg(args: tuple, idx: int) -> object:
    return args[idx] if idx < len(args) else None


def _get_ent(entities: dict[int, tuple[str, tuple]], ref: object) -> tuple[str, tuple] | None:
    return entities.get(ref.eid) if isinstance(ref, _Ref) else None


def _ref_list(val: object) -> tuple[_Ref, ...]:
    return tuple(x for x in val if isinstance(x, _Ref)) if isinstance(val, tuple) else ()


def _join_label(prefix: str | None, body: str | None) -> str | None:
    return f"{prefix}: {body}" if (prefix and body) else (body or prefix)


def _paren_label(head: str | None, note: str | None) -> str | None:
    return f"{head} ({note})" if (head and note) else (head or note)


def _entity_name(entities: dict[int, tuple[str, tuple]], eid: int) -> str | None:
    if (ent := entities.get(eid)) is None:
        return None
    etype, args = ent
    pos = 2 if (etype in _ROOT_SCALAR_FIELDS or (etype.startswith("IFC") and len(args) >= 4)) else 0
    return _val_text(_arg(args, pos))


def _format_dms(val: object) -> str | None:
    if not isinstance(val, tuple) or len(val) < 3:
        return None
    return f"{val[0]}°{val[1]}'{val[2]}\""


def _format_address(entities: dict[int, tuple[str, tuple]], ref: object) -> str | None:
    if (ent := _get_ent(entities, ref)) is None:
        return None
    _, args = ent
    parts = [txt for idx in (4, 6, 7, 8, 9) if idx < len(args) and (txt := _val_text(args[idx]))]
    return ", ".join(parts) or None


def _top_level_lines(model: _IfcModel) -> list[str]:
    lines: list[str] = []
    single_hdr = {"FILE_DESCRIPTION": "description", "FILE_SCHEMA": "schema"}
    for kw, args in model.header:
        if kw in single_hdr:
            if (txt := _val_text(_arg(args, 0))):
                lines.append(f"{single_hdr[kw]}: {txt}")
        else:
            for pos, lbl in ((0, "file"), (1, "timestamp")):
                if (txt := _val_text(_arg(args, pos))):
                    lines.append(f"{lbl}: {txt}")

    units: list[str] = []
    crs_lines: list[str] = []
    for _, (etype, args) in model.entities.items():
        if etype == "IFCUNITASSIGNMENT":
            for uref in _ref_list(_arg(args, 0)):
                if (uent := _get_ent(model.entities, uref)) is None:
                    continue
                utype, uargs = uent
                if utype == "IFCSIUNIT":
                    ut, pref, uname = _val_text(_arg(uargs, 1)), _val_text(_arg(uargs, 2)), _val_text(_arg(uargs, 3))
                    ubody = f"{pref} {uname}" if (pref and uname) else (uname or pref)
                    if (line := _join_label(ut, ubody)):
                        units.append(line)
                elif utype == "IFCCONVERSIONBASEDUNIT":
                    if (line := _join_label(_val_text(_arg(uargs, 1)), _val_text(_arg(uargs, 2)))):
                        units.append(line)
        elif etype == "IFCPROJECTEDCRS":
            if (cname := _val_text(_arg(args, 0))):
                crs_lines.append(f"crs: {cname}")
        elif etype == "IFCMAPCONVERSION":
            parts = [f"{lbl}={val}" for lbl, idx in (("eastings", 2), ("northings", 3), ("height", 4))
                     if (val := _val_text(_arg(args, idx))) is not None]
            if parts:
                crs_lines.append("map_conversion: " + ", ".join(parts))
    if units:
        lines.append("units: " + "; ".join(units))
    lines.extend(crs_lines)
    return lines


def _visit_ref(eid: int, active: frozenset[int], steps: list[int], depth: int, settings: ReaderSettings,
               filename: str, kind: str) -> frozenset[int]:
    if eid in active:
        raise ReadError("damaged", f"{filename} has a cyclic IFC {kind} reference.")
    if depth > settings.max_markup_depth:
        raise ReadError("damaged", f"{filename} exceeds IFC {kind} depth limit of {settings.max_markup_depth}.")
    steps[0] += 1
    if steps[0] > settings.max_ifc_followed_entities:
        raise ReadError("too_large",
                        f"{filename} follows more than {settings.max_ifc_followed_entities} IFC {kind} entities.")
    return active | {eid}


def _extract_props_from_set(
    entities: dict[int, tuple[str, tuple]], ref: object, filename: str, settings: ReaderSettings,
    seen: set[tuple[int, str]], steps: list[int], prefix: str = "", active: frozenset[int] = frozenset(),
    depth: int = 1,
) -> list[tuple[str, str, Scalar | None]]:
    if not isinstance(ref, _Ref) or (ent := entities.get(ref.eid)) is None:
        return []
    if ref.eid not in active and (ref.eid, prefix) in seen:
        return []
    next_active = _visit_ref(ref.eid, active, steps, depth, settings, filename, "property")
    seen.add((ref.eid, prefix))
    etype, args = ent
    items: list[tuple[str, str, Scalar | None]] = []
    if etype in ("IFCPROPERTYSET", "IFCELEMENTQUANTITY"):
        seq = _arg(args, 4 if etype == "IFCPROPERTYSET" else 5)
        for child in _ref_list(seq):
            items.extend(_extract_props_from_set(entities, child, filename, settings, seen, steps, prefix,
                                                 next_active, depth + 1))
    elif etype in ("IFCCOMPLEXPROPERTY", "IFCPHYSICALCOMPLEXQUANTITY"):
        seq = _arg(args, 3 if etype == "IFCCOMPLEXPROPERTY" else 2)
        pname = _val_text(_arg(args, 0))
        sub_prefix = f"{prefix}{pname}." if pname else prefix
        for child in _ref_list(seq):
            items.extend(_extract_props_from_set(entities, child, filename, settings, seen, steps, sub_prefix,
                                                 next_active, depth + 1))
    elif etype == "IFCPROPERTYBOUNDEDVALUE":
        name, hi, lo = _val_text(_arg(args, 0)), _val_text(_arg(args, 2)), _val_text(_arg(args, 3))
        if name and (lo is not None or hi is not None):
            rng = f"{lo or ''}..{hi or ''}"
            items.append((f"{prefix}{name}", rng, rng))
    else:
        val_idx = 3 if etype.startswith("IFCQUANTITY") else 2
        name, val_arg = _val_text(_arg(args, 0)), _arg(args, val_idx)
        if name and (txt := _val_text(val_arg)) is not None:
            scalar = _scalar_val(val_arg) if (etype == "IFCPROPERTYSINGLEVALUE" or val_idx == 3) else txt
            items.append((f"{prefix}{name}", txt, scalar))
    return items


def _format_material(
    entities: dict[int, tuple[str, tuple]], ref: object, filename: str, settings: ReaderSettings,
    steps: list[int], active: frozenset[int] = frozenset(), depth: int = 1,
) -> str | None:
    if not isinstance(ref, _Ref) or (ent := entities.get(ref.eid)) is None:
        return None
    etype, args = ent
    if etype == "IFCMATERIAL":
        return _val_text(_arg(args, 0))
    next_active = _visit_ref(ref.eid, active, steps, depth, settings, filename, "material")
    if etype == "IFCMATERIALLAYERSETUSAGE":
        return _format_material(entities, _arg(args, 0), filename, settings, steps, next_active, depth + 1)
    if etype == "IFCMATERIALLAYER":
        inner = _format_material(entities, _arg(args, 0), filename, settings, steps, next_active, depth + 1)
        return _paren_label(inner, _val_text(_arg(args, 1)))
    if etype == "IFCMATERIALCONSTITUENT":
        inner = _format_material(entities, _arg(args, 2), filename, settings, steps, next_active, depth + 1)
        return _join_label(_val_text(_arg(args, 0)), inner)
    if etype in ("IFCMATERIALLAYERSET", "IFCMATERIALCONSTITUENTSET", "IFCMATERIALLIST"):
        seq = _arg(args, 2 if etype == "IFCMATERIALCONSTITUENTSET" else 0)
        parts = [m for item in _ref_list(seq)
                 if (m := _format_material(entities, item, filename, settings, steps, next_active,
                                           depth + 1)) is not None]
        joined = ", ".join(parts) or None
        if etype == "IFCMATERIALLIST":
            return joined
        return _join_label(_val_text(_arg(args, 0 if etype == "IFCMATERIALCONSTITUENTSET" else 1)), joined)
    return _val_text(_arg(args, 0))


@dataclass
class _Relations:
    parents: dict[int, int] = field(default_factory=dict)
    containers: dict[int, int] = field(default_factory=dict)
    types: dict[int, int] = field(default_factory=dict)
    psets: dict[int, list[int]] = field(default_factory=dict)
    materials: dict[int, list[str]] = field(default_factory=dict)
    classifications: dict[int, list[str]] = field(default_factory=dict)
    groups: dict[int, list[int]] = field(default_factory=dict)


def _collect_relations(entities: dict[int, tuple[str, tuple]], filename: str, settings: ReaderSettings) -> _Relations:
    rel = _Relations()
    single = {
        "IFCRELAGGREGATES": (5, 4, rel.parents),
        "IFCRELNESTS": (5, 4, rel.parents),
        "IFCRELCONTAINEDINSPATIALSTRUCTURE": (4, 5, rel.containers),
        "IFCRELDEFINESBYTYPE": (4, 5, rel.types),
    }
    multi = {
        "IFCRELDEFINESBYPROPERTIES": (4, 5, rel.psets),
        "IFCRELASSIGNSTOGROUP": (4, 6, rel.groups),
    }
    for _, (etype, args) in entities.items():
        if etype in single:
            obj_idx, src_idx, dst = single[etype]
            if isinstance(src := _arg(args, src_idx), _Ref):
                for ob in _ref_list(_arg(args, obj_idx)):
                    dst[ob.eid] = src.eid
        elif etype in multi:
            obj_idx, src_idx, dst = multi[etype]
            if isinstance(src := _arg(args, src_idx), _Ref):
                for ob in _ref_list(_arg(args, obj_idx)):
                    dst.setdefault(ob.eid, []).append(src.eid)
        elif etype == "IFCRELASSOCIATESMATERIAL":
            if (mat := _format_material(entities, _arg(args, 5), filename, settings, [0])) is not None:
                for ob in _ref_list(_arg(args, 4)):
                    rel.materials.setdefault(ob.eid, []).append(mat)
        elif etype == "IFCRELASSOCIATESCLASSIFICATION":
            if (cent := _get_ent(entities, _arg(args, 5))) is not None:
                _, cargs = cent
                if (label := _paren_label(_val_text(_arg(cargs, 1)), _val_text(_arg(cargs, 2)))) is not None:
                    for ob in _ref_list(_arg(args, 4)):
                        rel.classifications.setdefault(ob.eid, []).append(label)
    return rel


def _display_type(etype: str) -> str:
    if etype in _IFC_DISPLAY:
        return _IFC_DISPLAY[etype]
    if etype.startswith("IFC"):
        return "Ifc" + etype[3:].capitalize()
    return etype


def _format_entity(eid: int, model: _IfcModel, rel: _Relations, filename: str,
                   settings: ReaderSettings) -> tuple[str, tuple[tuple[str, Scalar], ...]]:
    etype, args = model.entities[eid]
    label = _display_type(etype)
    lines: list[str] = []
    fields: list[tuple[str, Scalar]] = []

    def add_field(k: str, v_txt: str, f_val: Scalar | None) -> None:
        lines.append(f"{k}: {v_txt}")
        if f_val is not None:
            fields.append((k, f_val))

    if etype in _ROOT_SCALAR_FIELDS:
        scalar_spec: tuple[tuple[int, str], ...] | None = _ROOT_SCALAR_FIELDS[etype]
    elif etype.startswith("IFC") and len(args) >= 4:
        scalar_spec = _GENERIC_ROOT_FIELDS if etype.endswith("TYPE") else _GENERIC_OBJECT_FIELDS
    else:
        scalar_spec = None

    if scalar_spec is not None:
        name = _val_text(_arg(args, 2))
        lines.append(f"{label}: {name}" if name else label)
        for idx, key in scalar_spec:
            if idx < len(args) and (txt := _val_text(args[idx])) is not None:
                add_field(key, txt, _scalar_val(args[idx]))
        if etype == "IFCSITE":
            for idx, key in ((9, "RefLatitude"), (10, "RefLongitude")):
                if idx < len(args) and (dms := _format_dms(args[idx])):
                    lines.append(f"{key}: {dms}")
            if len(args) > 13 and (addr := _format_address(model.entities, args[13])):
                lines.append(f"address: {addr}")
        elif etype == "IFCBUILDING" and len(args) > 11 and (addr := _format_address(model.entities, args[11])):
            lines.append(f"address: {addr}")
    else:
        lines.append(label)
        for idx, arg in enumerate(args, start=1):
            if (txt := _val_text(arg)) is not None:
                add_field(f"arg{idx}", txt, _scalar_val(arg))

    if eid in rel.parents and (pname := _entity_name(model.entities, rel.parents[eid])):
        lines.append(f"parent: {pname}")
    if eid in rel.containers and (cname := _entity_name(model.entities, rel.containers[eid])):
        lines.append(f"container: {cname}")
    type_props: list[tuple[str, str, Scalar | None]] = []
    steps = [0]
    if eid in rel.types:
        tid = rel.types[eid]
        if (tname := _entity_name(model.entities, tid)):
            lines.append(f"type: {tname}")
        if (tent := model.entities.get(tid)) is not None:
            for pref in _ref_list(_arg(tent[1], 5)):
                type_props.extend(_extract_props_from_set(model.entities, pref, filename, settings, set(), steps))
    inst_props: list[tuple[str, str, Scalar | None]] = []
    for pset_id in rel.psets.get(eid, ()):
        inst_props.extend(_extract_props_from_set(model.entities, _Ref(pset_id), filename, settings, set(), steps))

    # Instance properties override inherited type properties of the same name; duplicate names within one source
    # are kept in text and stripped from Piece.fields.
    inst_names = {k for k, _, _ in inst_props}
    for pk, pv_txt, pv_scalar in [p for p in type_props if p[0] not in inst_names] + inst_props:
        add_field(pk, pv_txt, pv_scalar)
    for mat in rel.materials.get(eid, ()):
        lines.append(f"material: {mat}")
    for cls in rel.classifications.get(eid, ()):
        lines.append(f"classification: {cls}")
    for gid in rel.groups.get(eid, ()):
        if (gname := _entity_name(model.entities, gid)):
            lines.append(f"group: {gname}")

    counts = Counter(k for k, _ in fields)
    return "\n".join(lines), tuple((k, v) for k, v in fields if counts[k] == 1)


def _chunked(locator: Locator, text: str, fields: tuple[tuple[str, Scalar], ...], limit: int) -> Iterator[Piece]:
    for start in range(0, len(text), limit):
        yield Piece(locator, text[start:start + limit], fields if start == 0 else (), start > 0)


def _load_ifc(inp: Input, settings: ReaderSettings) -> tuple[_IfcModel, list[str], _Relations]:
    model = _parse_ifc(inp, settings)
    top_lines = _top_level_lines(model)
    if not top_lines and not model.order:
        raise ReadError("damaged", f"{inp.name} has no readable entities.")
    rel = _collect_relations(model.entities, inp.name, settings)
    return model, top_lines, rel


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    model, top_lines, rel = _load_ifc(inp, settings)
    limit = settings.max_chunk_chars
    if top_lines:
        yield from _chunked(Pointer(), "\n".join(top_lines), (), limit)
    for eid in model.order:
        text, fields = _format_entity(eid, model, rel, inp.name, settings)
        yield from _chunked(Entity(eid), text, fields, limit)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    model, top_lines, rel = _load_ifc(inp, settings)
    match locator:
        case Pointer(tokens) if not tokens:
            return "\n".join(top_lines)[:settings.max_chunk_chars] if top_lines else None
        case Entity(eid):
            if eid not in model.entities or model.entities[eid][0] in _AUXILIARY_ENTITIES:
                return None
            text, _ = _format_entity(eid, model, rel, inp.name, settings)
            return text[:settings.max_chunk_chars]
        case Key(field, value):
            for eid in model.order:
                text, fields = _format_entity(eid, model, rel, inp.name, settings)
                if any(fk == field and value in (scalar_text(fv), json_scalar_text(fv)) for fk, fv in fields):
                    return text[:settings.max_chunk_chars]
            return None
    return None


IFC = ReaderSpec("ifc", 1, _read, _resolve, detect_encoding)
