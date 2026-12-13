"""The layers of a tree register (family K02, 1.12.2026, experiment): point features of one or more layers, each layer
possibly in several formats (GeoJSON, GML, GeoPackage) that represent the same records, with the field documentation
of an XSD and the text of metadata files. Nothing here knows a layer, field or value of a particular register: the
roles of the fields come from their documentation and names through the lexicon (lexicon.toml).

The records of a layer are read from one format, the first present of GeoJSON, GeoPackage and GML (typed values and
nulls); the other formats are read for their ids, counts, timestamps and row numbers, to compare them.
"""

import json
import re
import sqlite3
import struct
import tomllib
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from xml.etree import ElementTree

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.readers import Input
from genai_skopje.readers.gml import iter_features

Value = str | int | float | None
GEOJSON, GPKG, GML = "geojson", "gpkg", "gml"
# The order in which a format gives the records of a layer.
PRIMARY_ORDER = (GEOJSON, GPKG, GML)
_HEAD_BYTES = 8192
_WORD = re.compile(r"[^\W\d_]+")
_ROOT_ATTR = re.compile(r'\b(numberMatched|numberReturned|timeStamp)="([^"]*)"')
_SRS = re.compile(r'srsName="([^"]+)"')


class RegisterError(Exception):
    """The files of a question are not a tree register; `code` is a short reason for the trace."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Lexicon:
    roles: Mapping[str, tuple[str, ...]]
    layers: Mapping[str, tuple[str, ...]]
    quantities: Mapping[str, tuple[str, ...]]  # calculation -> its general words
    kind_of: Mapping[str, str]                 # calculation -> its kind of facts
    modes: Mapping[str, tuple[str, ...]]
    formats: Mapping[str, tuple[str, ...]]
    question_roles: Mapping[str, tuple[str, ...]]    # role -> notions of which any one names it in a question
    question_notions: Mapping[str, tuple[str, ...]]  # notions read differently in a question than in a document
    quantity_roles: Mapping[str, tuple[str, ...]]    # calculation -> roles that call for it when a question names them
    comparison: Mapping[str, tuple[str, ...]]        # lt, gt, ge, le -> the words of the limit
    numbers: Mapping[str, int]
    gloss: Mapping[str, str]                   # role -> its plain English description
    status_words: tuple[str, ...]
    date_words: tuple[str, ...]
    record_nouns: tuple[str, ...]
    radius_words: tuple[str, ...]
    licence_stems: tuple[str, ...]
    shape_words: tuple[str, ...]
    time_units: tuple[str, ...]
    contains_min: int                          # letters from which a word may match inside a longer word


def load_lexicon() -> Lexicon:
    data = tomllib.loads(resources.files(__package__).joinpath("lexicon.toml").read_text(encoding="utf-8"))
    return Lexicon(roles={k: tuple(v) for k, v in data["roles"].items()},
                   layers={k: tuple(v) for k, v in data["layers"].items()},
                   quantities={sub: tuple(v) for table in data["quantities"].values() for sub, v in table.items()},
                   kind_of={sub: kind for kind, table in data["quantities"].items() for sub in table},
                   modes={k: tuple(v) for k, v in data["modes"].items()},
                   formats={k: tuple(v) for k, v in data["formats"].items()},
                   question_roles={k: tuple(v) for k, v in data["question_roles"].items()},
                   question_notions={k: tuple(v) for k, v in data["question_notions"].items()},
                   quantity_roles={k: tuple(v) for k, v in data["quantity_roles"].items()},
                   comparison={k: tuple(v) for k, v in data["comparison"].items()},
                   numbers={k: int(v) for k, v in data["numbers"].items()},
                   gloss=dict(data["gloss"]), status_words=tuple(data["words"]["status"]),
                   date_words=tuple(data["words"]["dates"]), record_nouns=tuple(data["words"]["records"]),
                   radius_words=tuple(data["words"]["radius"]), licence_stems=tuple(data["words"]["licence"]),
                   shape_words=tuple(data["words"]["shapes"]), time_units=tuple(data["words"]["time_units"]),
                   contains_min=int(data["match"]["contains_min_letters"]))


@dataclass(frozen=True)
class FieldDoc:
    name: str
    documentation: str
    type_name: str
    required: bool
    source_id: str
    line: int


@dataclass
class Record:
    layer: str
    number: int
    values: dict[str, Value]
    x: float | None
    y: float | None


@dataclass
class LayerFile:
    source_id: str
    fmt: str
    type_name: str
    file_name: str
    ids: list[str] = field(default_factory=list)
    fids: dict[str, int] = field(default_factory=dict)
    timestamp: str | None = None
    number_matched: str | None = None
    crs: str | None = None
    title: str | None = None  # the title the file gives its layer (GeoPackage identifier, GeoJSON name)
    fid_column: str | None = None  # the name of the integer key column of a GeoPackage table


@dataclass
class Layer:
    name: str
    kind: str
    records: list[Record]
    files: list[LayerFile]
    primary: LayerFile


@dataclass(frozen=True)
class TextFile:
    source_id: str
    file_name: str
    lines: tuple[str, ...]


@dataclass
class Register:
    layers: list[Layer]
    docs: dict[str, FieldDoc]
    roles: dict[str, str]
    texts: list[TextFile]
    sources: dict[str, Source]

    def layer(self, kind: str) -> Layer | None:
        return next((layer for layer in self.layers if layer.kind == kind), None)

    def records(self) -> list[Record]:
        return [record for layer in self.layers for record in layer.records]

    @property
    def key(self) -> str:
        return self.roles["key"]


def words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(text or "")]


def _spellings(word: str) -> tuple[str, str]:
    """A lower-case word in two spellings: umlauts written out (ä -> ae) and umlauts as their plain letter (ä -> a);
    "ß" is "ss" and accents are dropped in both."""
    word = word.lower().replace("ß", "ss")
    written = word.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    return tuple("".join(ch for ch in unicodedata.normalize("NFKD", form) if not unicodedata.combining(ch))
                 for form in (written, word))  # type: ignore[return-value]


def name_words(name: str) -> list[str]:
    """The words of a field name, split at "_", "-", digits and camelCase."""
    return words(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name or ""))


_ENDINGS = ("s", "es", "ed", "ing")  # a term of enough letters in a question also matches with one of these endings


def word_hit(texts: Sequence[str], terms: Sequence[str], lexicon: Lexicon, whole_words: bool = False) -> bool:
    """Whether a word of the texts is one of the terms, or contains it when the term has enough letters (a compound);
    every spelling of umlauts and accents counts. A term written "=word" matches whole words only, and so does every
    term with `whole_words` (a question): then a term of enough letters may carry an ending ("crowns", "planted")."""
    spelled = [_spellings(word) for text in texts for word in words(text)]
    for term in terms:
        exact = term.startswith("=")
        wanted = _spellings(term.lstrip("="))
        long_enough = min(len(form) for form in wanted) >= lexicon.contains_min
        inside = not exact and not whole_words and long_enough
        endings = ("", *_ENDINGS) if whole_words and not exact and long_enough else ("",)
        for forms in spelled:
            if any(form == want + end if not inside else (form == want or want in form)
                   for form, want in zip(forms, wanted) for end in endings):
                return True
    return False


def _name_of(source: Source) -> str:
    return source.original_file or Path(source.file).name


def _value(raw: object) -> Value:
    """A value as read; an empty string stays an empty string (it is not a null)."""
    if raw is None or isinstance(raw, (str, int, float)) and not isinstance(raw, bool):
        return raw
    return str(raw)


def _read_geojson(path: Path, source: Source) -> tuple[LayerFile, list[Record]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        return None
    features = data.get("features")
    if not isinstance(features, list) or not features:
        return None
    first = features[0] if isinstance(features[0], dict) else {}
    fid = str(first.get("id") or "")
    type_name = fid.rsplit(".", 1)[0] if "." in fid else Path(_name_of(source)).stem
    crs = ((data.get("crs") or {}).get("properties") or {}).get("name") if isinstance(data.get("crs"), dict) else None
    info = LayerFile(source.source_id, GEOJSON, type_name.lower(), _name_of(source),
                     timestamp=data.get("timeStamp"), number_matched=str(data.get("numberMatched") or "") or None,
                     crs=crs, title=data["name"] if isinstance(data.get("name"), str) else None)
    records = []
    for number, feature in enumerate(features, 1):
        if not isinstance(feature, dict):
            continue
        geometry = feature.get("geometry") or {}
        point = geometry.get("coordinates") if geometry.get("type") == "Point" else None
        properties = feature.get("properties") or {}
        values = {str(k): _value(v) for k, v in properties.items()}
        x, y = (float(point[0]), float(point[1])) if isinstance(point, list) and len(point) >= 2 else (None, None)
        records.append(Record(info.type_name, number, values, x, y))
    return info, records


def _gpkg_point(blob: bytes | None) -> tuple[float | None, float | None]:
    """The x and y of a GeoPackage binary point; (None, None) for anything else."""
    if not isinstance(blob, bytes) or len(blob) < 8 or blob[:2] != b"GP":
        return None, None
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get((blob[3] >> 1) & 7)
    if envelope is None:
        return None, None
    wkb = blob[8 + envelope:]
    if len(wkb) < 21:
        return None, None
    order = "<" if wkb[0] == 1 else ">"
    kind = struct.unpack(order + "I", wkb[1:5])[0] % 1000
    if kind != 1:
        return None, None
    return struct.unpack(order + "dd", wkb[5:21])


def _read_gpkg(path: Path, source: Source) -> list[tuple[LayerFile, list[Record]]]:
    try:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return []
    found = []
    try:
        tables = connection.execute("select table_name from gpkg_contents where data_type = 'features'").fetchall()
        has_identifier = any(row[1] == "identifier" for row in connection.execute("pragma table_info(gpkg_contents)"))
        for (table,) in tables:
            geometry = connection.execute("select column_name from gpkg_geometry_columns where table_name = ?",
                                          (table,)).fetchone()
            info_rows = connection.execute(f'pragma table_info("{table}")').fetchall()
            columns = [row[1] for row in info_rows]
            pk = next((row[1] for row in info_rows if row[5]), None)
            srs = connection.execute("select g.organization, g.organization_coordsys_id from gpkg_contents c join "
                                     "gpkg_spatial_ref_sys g on g.srs_id = c.srs_id where c.table_name = ?",
                                     (table,)).fetchone()
            title = connection.execute("select identifier from gpkg_contents where table_name = ?",
                                       (table,)).fetchone() if has_identifier else None
            info = LayerFile(source.source_id, GPKG, str(table).lower(), _name_of(source),
                             crs=f"{srs[0]}:{srs[1]}" if srs else None,
                             title=title[0] if title and isinstance(title[0], str) else None, fid_column=pk)
            records = []
            for number, row in enumerate(connection.execute(f'select * from "{table}"'), 1):
                values = dict(zip(columns, row))
                x, y = _gpkg_point(values.pop(geometry[0], None) if geometry else None)
                fid = values.pop(pk, None) if pk else None
                record = Record(info.type_name, number, {k: _value(v) for k, v in values.items()}, x, y)
                record.values["\0fid"] = fid
                records.append(record)
            found.append((info, records))
    except sqlite3.Error:
        return found
    finally:
        connection.close()
    return found


def _read_gml(path: Path, source: Source, readers: ReaderSettings) -> list[tuple[LayerFile, list[Record]]]:
    try:
        head = path.open("rb").read(_HEAD_BYTES).decode("utf-8", "replace")
    except OSError:
        return []
    if "FeatureCollection" not in head:
        return []
    attrs = dict(_ROOT_ATTR.findall(head))
    srs = _SRS.search(head)
    by_type: dict[str, tuple[LayerFile, list[Record]]] = {}
    try:
        for feature in iter_features(Input.from_path(path, _name_of(source)), readers):
            type_name = feature.type_name.lower()
            if type_name not in by_type:
                by_type[type_name] = (LayerFile(source.source_id, GML, type_name, _name_of(source),
                                                timestamp=attrs.get("timeStamp"),
                                                number_matched=attrs.get("numberMatched"),
                                                crs=srs[1] if srs else None), [])
            point = (feature.geometry.geojson or {}).get("coordinates") if feature.geometry else None
            x, y = (float(point[0]), float(point[1])) if isinstance(point, list) and len(point) >= 2 else (None, None)
            records = by_type[type_name][1]
            records.append(Record(type_name, len(records) + 1,
                                  {k: _value(v) for k, v in feature.properties.items()}, x, y))
    except Exception:  # noqa: BLE001 - a GML that cannot be read is only an alternate format
        return list(by_type.values())
    return list(by_type.values())


def _read_xsd(path: Path, source: Source) -> dict[str, FieldDoc]:
    try:
        text = path.read_text(encoding="utf-8")
        root = ElementTree.fromstring(text.encode("utf-8"))
    except (OSError, ValueError, ElementTree.ParseError, UnicodeDecodeError):
        return {}
    if not root.tag.endswith("schema"):
        return {}
    lines = text.splitlines()
    docs: dict[str, FieldDoc] = {}
    for element in root.iter():
        if not element.tag.endswith("}element") or "name" not in element.attrib or "type" not in element.attrib:
            continue
        name = element.attrib["name"]
        documentation = " ".join(" ".join("".join(node.itertext()).split())
                                 for node in element.iter() if node.tag.endswith("}documentation"))
        if not documentation and element.attrib.get("substitutionGroup"):
            continue
        line = next((number for number, item in enumerate(lines, 1) if f'name="{name}"' in item), 0)
        docs.setdefault(name, FieldDoc(name, documentation, element.attrib["type"],
                                       element.attrib.get("minOccurs", "1") != "0"
                                       and element.attrib.get("nillable", "false") == "false",
                                       source.source_id, line))
    return docs


def _read_text(path: Path, source: Source, limit: int) -> TextFile | None:
    try:
        if path.stat().st_size > limit:
            return None
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return TextFile(source.source_id, _name_of(source), tuple(text.splitlines()))


def layer_kind(type_name: str, title: str | None, fields_seen: Sequence[str], roles: Mapping[str, str],
               lexicon: Lexicon) -> str:
    """The kind of a layer ("park", "street", ...) by the words of its type name, else of its title, else "street"
    when it has a street-name field; "" when nothing says."""
    for text in (type_name, title or ""):
        for kind, terms in lexicon.layers.items():
            if word_hit([text], terms, lexicon):
                return kind
    if roles.get("street_name") in fields_seen:
        return "street"
    return ""


def field_roles(docs: Mapping[str, FieldDoc], names: Sequence[str], lexicon: Lexicon) -> dict[str, str]:
    """The field of each role, by the words of its documentation (else of its name), first field first."""
    r = lexicon.roles
    found: dict[str, str] = {}
    for name in names:
        doc = docs.get(name)
        text = doc.documentation if doc and doc.documentation else " ".join(name_words(name))

        def has(*groups: str) -> bool:
            return all(word_hit([text], r[group], lexicon) for group in groups)

        guesses = []
        if has("key"):
            guesses.append("key")
        if has("genus"):
            guesses.append("genus_local" if has("local") else "genus_latin")
        elif has("species"):
            guesses.append("species_local" if has("local") else "species_latin")
        if has("planting", "year"):
            guesses.append("plant_year")
        elif has("age"):
            guesses.append("age")
        if has("crown", "diameter"):
            guesses.append("crown_diameter")
        if has("trunk", "circumference"):
            guesses.append("trunk_circumference")
        if has("height"):
            guesses.append("height")
        if has("owner"):
            guesses.append("owner")
        if has("district"):
            guesses.append("district")
        if has("street") and not has("number"):
            guesses.append("street_name")
        if has("tree", "number"):
            guesses.append("tree_number")
        for role in guesses:
            found.setdefault(role, name)
    return found


def roles_in_text(text: str, lexicon: Lexicon) -> list[str]:
    """The roles of fields a question names, by the same notions as the roles of a document (lexicon [roles]); a role
    with a notion in [question_roles] is named by any one of them, "local" and "latin" tell the two genus and species
    labels apart, and a tree number is two adjacent words. A question names a role by whole words only."""
    r = {**lexicon.roles, **lexicon.question_notions}

    def has(notion: str) -> bool:
        return word_hit([text], r[notion], lexicon, whole_words=True)

    found = []
    for role, notions in (("key", ("key",)), ("genus", ("genus",)), ("species", ("species",))):
        if all(has(n) for n in notions):
            if role == "key":
                found.append(role)
                continue
            local, latin = has("local"), has("latin")
            if local:
                found.append(f"{role}_local")
            if not local or latin:
                found.append(f"{role}_latin")
    for role, notions in (("plant_year", ("planting", "year")), ("age", ("age",)), ("crown_diameter", ("crown", "diameter")),
                          ("trunk_circumference", ("trunk", "circumference")), ("height", ("height",)),
                          ("owner", ("owner",)), ("district", ("district",)), ("street_name", ("street",))):
        wanted = lexicon.question_roles.get(role)
        if any(has(n) for n in wanted) if wanted else all(has(n) for n in notions):
            found.append(role)
    tokens = words(text)
    if any(word_hit([a], r["tree"], lexicon, whole_words=True) and word_hit([b], r["number"], lexicon, whole_words=True)
           for a, b in zip(tokens, tokens[1:])):
        found.append("tree_number")
    return found


def unit_of(doc: FieldDoc | None) -> str:
    """The unit a documentation states after "in" (e.g. "in m", "in cm"); "" when none."""
    match = re.search(r"\bin\s+(m|cm|mm|km|m²|m2|ha)\b", doc.documentation) if doc else None
    return match[1] if match else ""


def load_register(question: Question, sources: Mapping[str, Source], data_dir: Path, readers: ReaderSettings,
                  lexicon: Lexicon, max_text_bytes: int = 2_000_000) -> Register:
    """The register of the question's files; RegisterError when they hold no point layer with a key field."""
    files: list[tuple[LayerFile, list[Record]]] = []
    docs: dict[str, FieldDoc] = {}
    texts: list[TextFile] = []
    own = {sid: sources[sid] for sid in question.source_ids if sid in sources}
    for source in own.values():
        path = data_dir / source.file
        suffix = Path(_name_of(source)).suffix.lower()
        if not path.is_file():
            continue
        if suffix in (".geojson", ".json"):
            got = _read_geojson(path, source)
            files.extend([got] if got else [])
        elif suffix == ".gpkg":
            files.extend(_read_gpkg(path, source))
        elif suffix == ".gml":
            files.extend(_read_gml(path, source, readers))
        elif suffix == ".xsd":
            for name, doc in _read_xsd(path, source).items():
                docs.setdefault(name, doc)
        elif suffix in (".xml", ".txt", ".md"):
            text = _read_text(path, source, max_text_bytes)
            texts.extend([text] if text else [])
    files = [(info, records) for info, records in files if any(r.x is not None for r in records)]
    if not files:
        raise RegisterError("no_point_layer")
    names = list(dict.fromkeys([*docs, *(k for _, records in files for r in records[:1] for k in r.values)]))
    names = [name for name in names if not name.startswith("\0")]
    roles = field_roles(docs, names, lexicon)
    if "key" not in roles:
        required = [name for name, doc in docs.items() if doc.required and doc.type_name.endswith("string")]
        if not required:
            raise RegisterError("no_key_field")
        roles["key"] = required[0]
    if not ({"genus_latin", "crown_diameter", "species_latin"} & set(roles)):
        raise RegisterError("not_a_tree_register")
    layers = []
    by_type: dict[str, list[tuple[LayerFile, list[Record]]]] = {}
    for info, records in files:
        info.ids = [str(r.values.get(roles["key"])) for r in records if r.values.get(roles["key"]) is not None]
        if info.fmt == GPKG:
            info.fids = {str(r.values.get(roles["key"])): r.values.get("\0fid") for r in records}
        by_type.setdefault(info.type_name, []).append((info, records))
    for type_name, group in by_type.items():
        group.sort(key=lambda item: PRIMARY_ORDER.index(item[0].fmt))
        primary, records = group[0]
        for record in records:
            record.values.pop("\0fid", None)
        seen = list(records[0].values) if records else []
        layers.append(Layer(type_name, layer_kind(type_name, next((i.title for i in (primary, *(g[0] for g in group)) if i.title), None), seen, roles,
                                   lexicon), records,
                            [info for info, _ in group], primary))
    return Register(layers, docs, roles, texts, dict(own))
