"""Roles of fields and kinds of layers of the tree register from general vocabulary (K02, C4): the roles come from the
documentation in the schema at answering time, in any of several languages, and the lexicon holds words of a language,
general dictionary words, some of which coincide with the field names of a register, as plain words do. Every name and
document here is invented."""

import re
from pathlib import Path

from genai_skopje.trees.entities import Mentions
from genai_skopje.trees.facts import SUBS, Ctx
from genai_skopje.trees.load import FieldDoc, Layer, LayerFile, Record, Register, field_roles, layer_kind, load_lexicon

LEX = load_lexicon()


def docs_of(pairs: dict[str, str]) -> dict[str, FieldDoc]:
    return {name: FieldDoc(name, text, "xsd:string", False, "SRC_x", 1) for name, text in pairs.items()}


def roles_of(pairs: dict[str, str], names: list[str] | None = None) -> dict[str, str]:
    return field_roles(docs_of(pairs), names or list(pairs), LEX)


FRENCH = {"k1": "Identifiant technique", "g1": "Genre", "g2": "Genre (français)", "e1": "Espèce botanique",
          "a1": "Année de plantation", "a2": "Âge", "c1": "Diamètre de la couronne en m",
          "t1": "Circonférence du tronc en cm", "h1": "Hauteur en m", "o1": "Propriétaire", "d1": "District",
          "s1": "Rue", "n1": "Numéro de l'arbre"}
ENGLISH = {"qq": "Primary key", "w1": "Genus", "w2": "Common genus label", "w3": "Species",
           "w4": "Year the tree was planted", "w5": "Age, years", "w6": "Diameter of the crown",
           "w7": "Girth of the trunk", "w8": "Measured height", "w9": "Owner", "w10": "Borough",
           "w11": "Street", "w12": "Tree number"}
GERMAN = {"aa": "Schlüssel", "bb": "Gattung", "cc": "Erstpflanzjahr", "dd": "Kronendurchmesser in m",
          "ee": "Stammumfang in cm", "ff": "Wuchshöhe in m", "gg": "Eigentümer der Fläche", "hh": "Baumnummer"}


def test_roles_from_french_documentation() -> None:
    assert roles_of(FRENCH) == {"key": "k1", "genus_latin": "g1", "genus_local": "g2", "species_latin": "e1",
                                "plant_year": "a1", "age": "a2", "crown_diameter": "c1",
                                "trunk_circumference": "t1", "height": "h1", "owner": "o1", "district": "d1",
                                "street_name": "s1", "tree_number": "n1"}


def test_roles_from_english_documentation_with_other_field_names() -> None:
    assert roles_of(ENGLISH) == {"key": "qq", "genus_latin": "w1", "genus_local": "w2", "species_latin": "w3",
                                 "plant_year": "w4", "age": "w5", "crown_diameter": "w6",
                                 "trunk_circumference": "w7", "height": "w8", "owner": "w9", "district": "w10",
                                 "street_name": "w11", "tree_number": "w12"}


def test_a_word_inside_a_compound_of_the_documentation_counts() -> None:
    assert roles_of(GERMAN) == {"key": "aa", "genus_latin": "bb", "plant_year": "cc", "crown_diameter": "dd",
                                "trunk_circumference": "ee", "height": "ff", "owner": "gg", "tree_number": "hh"}


def test_umlauts_and_sharp_s_match_in_any_spelling() -> None:
    expected = {"owner": "x", "height": "y", "street_name": "z"}
    assert roles_of({"x": "Eigentuemer", "y": "Hoehe in m", "z": "Straße"}) == expected
    assert roles_of({"x": "EIGENTÜMER", "y": "Höhe in m", "z": "Strasse"}) == expected


def test_a_role_with_two_notions_needs_both_in_the_same_documentation() -> None:
    assert roles_of({"a": "Crown", "b": "Diameter"}) == {}
    assert roles_of({"a": "Planting", "b": "Year"}) == {}
    assert roles_of({"a": "Street number"}) == {}


def test_short_words_match_whole_words_only() -> None:
    assert roles_of({"a": "True value", "b": "Fragment", "c": "Garage"}) == {}
    assert roles_of({"a": "Age of tree"}) == {"age": "a"}


def test_a_field_without_documentation_gets_its_role_from_its_name() -> None:
    names = ["plantYear", "crown_diameter", "trunk-circumference", "OwnerName", "treeHeight"]
    assert field_roles({}, names, LEX) == {"plant_year": "plantYear", "crown_diameter": "crown_diameter",
                                           "trunk_circumference": "trunk-circumference", "owner": "OwnerName",
                                           "height": "treeHeight"}


def test_the_name_is_not_used_when_the_field_has_a_documentation() -> None:
    assert roles_of({"owner": "Remarks"}) == {}


def test_the_first_field_of_a_role_wins() -> None:
    assert roles_of({"first": "Owner", "second": "Owner of the plot"}) == {"owner": "first"}


# Kinds of layers.

def test_layer_kind_by_a_word_inside_the_type_name_in_any_language() -> None:
    assert layer_kind("avenuestreettrees", None, [], {}, LEX) == "street"
    assert layer_kind("hauptstraßenpflanzung", None, [], {}, LEX) == "street"
    assert layer_kind("hauptstrassenpflanzung", None, [], {}, LEX) == "street"
    assert layer_kind("cityparktrees", None, [], {}, LEX) == "park"
    assert layer_kind("gartenanlagenpflanzung", None, [], {}, LEX) == "park"
    assert layer_kind("jardinsarbres", None, [], {}, LEX) == "park"


def test_layer_kind_from_the_title_of_the_metadata_when_the_name_says_nothing() -> None:
    assert layer_kind("layer7", "Public Garden Trees", [], {}, LEX) == "park"
    assert layer_kind("layer7", "Trees of the Street", [], {}, LEX) == "street"
    assert layer_kind("cityparktrees", "Street trees", [], {}, LEX) == "park"


def test_a_layer_that_says_nothing_has_no_kind() -> None:
    assert layer_kind("layer7", None, [], {}, LEX) == ""
    assert layer_kind("true", "Blue trees", [], {}, LEX) == ""


def test_a_street_field_makes_a_layer_a_street_layer_as_before() -> None:
    assert layer_kind("layer7", None, ["road"], {"street_name": "road"}, LEX) == "street"


# The words of the facts.

def _ctx(docs: dict[str, str]) -> Ctx:
    record = Record("t", 1, {"id": "1", "gen": "Oak", "cr": 3}, 0.0, 0.0)
    info = LayerFile("SRC_t", "geojson", "t", "t.geojson", ["1"], {}, None, None, None)
    register = Register([Layer("t", "", [record], [info], info)], docs_of(docs),
                        {"key": "id", "genus_latin": "gen", "crown_diameter": "cr"}, [], {})
    return Ctx(register, Mentions(), LEX, "q")


def test_status_and_date_fields_are_found_by_the_words_of_the_lexicon() -> None:
    ctx = _ctx({"id": "Key", "s1": "Zustand des Baumes", "s2": "Felling reason", "d1": "Datum der Kontrolle",
                "d2": "Last inspection", "z": "Remarks"})
    assert any("s1, s2" in fact.sentence for fact in SUBS["zero_measure"](ctx, "q"))
    assert any("d1, d2" in fact.sentence for fact in SUBS["no_date"](ctx, "q"))


def test_the_age_check_reports_the_date_fields_too() -> None:
    ctx = _ctx({"id": "Key", "d1": "Datum der Kontrolle", "d2": "Last inspection"})
    ctx.reg.roles.update({"plant_year": "y", "age": "a"})
    ctx.reg.layers[0].records[0].values.update({"y": "2000", "a": 30})
    ctx.m = Mentions(reference_year=2030)
    lines = [fact.sentence for fact in SUBS["age_check"](ctx, "q")]
    assert "differs from 2030 minus y in 0 of them" in lines[0]
    assert "d1, d2" in lines[-1]


def test_no_status_or_date_field_is_said_so() -> None:
    ctx = _ctx({"id": "Key", "z": "Remarks"})
    assert any("No field whose name or documentation mentions removal or status" in f.sentence
               for f in SUBS["zero_measure"](ctx, "q"))
    assert any("No field whose name or documentation mentions a date" in f.sentence for f in SUBS["no_date"](ctx, "q"))


def test_glosses_come_from_the_lexicon() -> None:
    assert LEX.gloss["plant_year"] == "planting year" and LEX.gloss["key"] == "record key"
    assert set(LEX.gloss) >= {"genus_latin", "crown_diameter", "owner", "tree_number"}


# The lexicon holds general dictionary words, not values of a particular register.

def _field_names_of_the_tests() -> set[str]:
    from test_trees_family import FIELDS  # noqa: PLC0415

    found = {*FRENCH, *ENGLISH, *GERMAN, *(name for name, *_ in FIELDS)}
    for path in Path(__file__).parent.glob("test_trees_*.py"):
        found |= set(re.findall(r'name="([^"]+)"', path.read_text(encoding="utf-8")))
    return {name.lower() for name in found}


def test_no_entry_of_roles_or_layers_is_the_name_of_a_field_of_the_tests() -> None:
    names = _field_names_of_the_tests()
    # A plain word of a language that is also a field name of the tests is the vocabulary itself.
    plain = {"year", "age", "crown", "trunk", "height", "owner", "street", "genus", "species"}
    for table in (LEX.roles, LEX.layers):
        for notion, entries in table.items():
            for entry in entries:
                assert entry not in names - plain, (notion, entry)
                assert re.fullmatch(r"=?[^\W\d_]+", entry), (notion, entry)


# The title a file gives its layer.

def test_the_title_of_a_geopackage_layer_and_of_a_geojson_collection_is_read(tmp_path: Path) -> None:
    import json  # noqa: PLC0415
    import sqlite3  # noqa: PLC0415

    from genai_skopje.dataset import Source  # noqa: PLC0415
    from genai_skopje.trees.load import _read_geojson, _read_gpkg  # noqa: PLC0415

    gpkg = tmp_path / "t.gpkg"
    db = sqlite3.connect(gpkg)
    db.executescript("create table gpkg_contents (table_name text, data_type text, identifier text, srs_id int);"
                     "create table gpkg_geometry_columns (table_name text, column_name text);"
                     "create table gpkg_spatial_ref_sys (srs_id int, organization text, organization_coordsys_id int);"
                     "insert into gpkg_contents values ('layer7', 'features', 'Public Garden Trees', 4326);"
                     "insert into gpkg_spatial_ref_sys values (4326, 'EPSG', 4326);"
                     "create table layer7 (fid integer primary key, id text);")
    db.commit()
    db.close()
    source = Source("SRC_t", "t.gpkg", "Test", "t.gpkg", "p", "l", 1, "0" * 64)
    assert [info.title for info, _ in _read_gpkg(gpkg, source)] == ["Public Garden Trees"]
    plain = tmp_path / "p.geojson"
    plain.write_text(json.dumps({"type": "FeatureCollection", "name": "Street Trees", "features": [
        {"type": "Feature", "properties": {"id": "1"}, "geometry": {"type": "Point", "coordinates": [1, 2]}}]}),
        encoding="utf-8")
    info, _ = _read_geojson(plain, Source("SRC_p", "p.geojson", "Test", "p.geojson", "p", "l", 1, "0" * 64))
    assert info.title == "Street Trees"
