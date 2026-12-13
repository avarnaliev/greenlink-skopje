"""Exact boundaries of the family `geocat`: every limit is tested at the limit and one step beyond it (the date shapes,
the tolerance of the coordinate fit, the 90% shares of a year and a genus column, the 99% uniqueness of a key, the
shortest value and the shortest value matched ignoring case, the sizes of the sets of kinds). Invented data only."""

import copy
import math

import pytest

from genai_skopje.geocat import kinds, menu
from genai_skopje.geocat.load import Collection
from geocatfixtures import facts, census, projected, recognized, sentences

WHOLE = "How many records does the ledger file hold?"


# --- date_text: the limits of every part ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("1900-01-01", "1900-01-01"), ("1899-12-31", None),
    ("2100-12-31", "2100-12-31"), ("2101-01-01", None),
    ("2019-12-01", "2019-12-01"), ("2019-13-01", None), ("2019-00-01", None),
    ("2019-01-31", "2019-01-31"), ("2019-01-32", None), ("2019-01-00", None),
    ("2019-03-04 23:15", "2019-03-04 23:15"), ("2019-03-04 24:15", None),
    ("2019-03-04 10:59", "2019-03-04 10:59"), ("2019-03-04 10:60", None),
    ("2019-03-04 10:15:59", "2019-03-04 10:15:59"), ("2019-03-04 10:15:60", None),
    ("20190304", "2019-03-04"), ("19000101", "1900-01-01"), ("18991231", None), ("21001231", "2100-12-31"),
    ("21010101", None), ("20191301", None), ("20190132", None),
    ("201903042359", "2019-03-04 23:59"), ("201903042400", None), ("201903041060", None),
    ("20190304235959", "2019-03-04 23:59:59"), ("20190304235960", None),
    ("2019030", None), ("not a date", None),
])
def test_a_date_is_accepted_up_to_its_limit_and_refused_one_step_beyond(text, expected) -> None:
    assert kinds.date_text(text) == expected


def test_a_number_or_a_float_with_a_whole_value_is_read_as_a_digits_only_date() -> None:
    assert kinds.date_text(20190304) == "2019-03-04"
    assert kinds.date_text(20190304.0) == "2019-03-04"
    assert kinds.date_text(20190304.5) is None
    assert kinds.date_text(True) is None and kinds.date_text(None) is None


# --- the tolerance of the coordinate fit -------------------------------------------------------------------------

def deviation() -> float:
    """The largest gap between a recorded x or y of the census and the projection of its point."""
    gaps = []
    for n, feature in enumerate(census()["features"], start=1):
        px, py = projected(n)
        gaps += [abs(feature["properties"]["x"] - px), abs(feature["properties"]["y"] - py)]
    return max(gaps)


def test_the_fields_fit_at_exactly_the_tolerance_and_not_below_it(tmp_path, monkeypatch) -> None:
    limit = deviation()
    assert 0 < limit < kinds.COORD_TOLERANCE_M
    monkeypatch.setattr(kinds, "COORD_TOLERANCE_M", limit)
    at = recognized(tmp_path / "at")
    assert kinds.coordinate_fit(at.world, at.world.by_label["S_inv"])[:2] == ("x", "y")
    monkeypatch.setattr(kinds, "COORD_TOLERANCE_M", math.nextafter(limit, 0.0))
    below = recognized(tmp_path / "below")
    assert kinds.coordinate_fit(below.world, below.world.by_label["S_inv"]) is None


# --- the 90% shares of a year column and of a genus column -------------------------------------------------------

def with_built(years: int):
    """The ledger gets a field `built` whose first `years` values are years and the rest are text."""
    def mutate(docs):
        for i, feature in enumerate(docs["Ledger_Points.geojson"]["features"]):
            feature["properties"]["built"] = 1990 + i if i < years else "n/a"
    return mutate


def test_a_column_with_exactly_ninety_percent_years_is_a_year_column(tmp_path) -> None:
    rec = recognized(tmp_path / "at", mutate=with_built(27))
    assert "built" in rec.world.by_label["S_reg"].year_columns()
    rec = recognized(tmp_path / "below", mutate=with_built(26))
    assert "built" not in rec.world.by_label["S_reg"].year_columns()


def taxa(single: int) -> Collection:
    """Ten records: `single` have a one-word genus; the others a two-word one. The species always starts with a
    value of the genus column."""
    features = []
    for n in range(10):
        genus = "Zorbia" if n % 2 else "Fictusia"
        features.append({"type": "Feature", "properties": {
            "id": f"i{n}", "g": genus if n < single else f"{genus} longa", "s": f"{genus} brevis"}, "geometry": None})
    return Collection("t", ("t",), features, "point", False, id_field="id")


def test_a_genus_column_needs_ninety_percent_single_words(tmp_path) -> None:
    world = recognized(tmp_path).world
    assert world.taxonomy(taxa(9)) == [("g", "s")]
    assert world.taxonomy(taxa(8)) == []


def test_a_species_column_needs_ninety_percent_first_words_from_the_genus_column(tmp_path) -> None:
    world = recognized(tmp_path).world

    def broken(count: int) -> Collection:
        col = taxa(10)
        for n in range(count):
            col.features[n]["properties"]["s"] = f"Other{n} brevis"
        return col
    assert world.taxonomy(broken(1)) == [("g", "s")]
    assert world.taxonomy(broken(2)) == []


# --- the 99% uniqueness of a numeric key -------------------------------------------------------------------------

def with_serials(repeats: int):
    """100 ledger rows with a numeric field `serial`; `repeats` of the values repeat an earlier one."""
    def mutate(docs):
        features = docs["Ledger_Points.geojson"]["features"]
        for i in range(len(features) + 1, 101):
            clone = copy.deepcopy(features[0])
            clone["properties"].update({"row_no": i, "tree_no": f"QX-{100 + i}"})
            features.append(clone)
        for i, feature in enumerate(features):
            feature["properties"]["serial"] = i + 1 if i < 100 - repeats else 1
    return mutate


def test_a_numeric_field_is_a_key_at_ninety_nine_percent_distinct_values(tmp_path) -> None:
    part = "Look at serial 5 in each file."
    at = recognized(tmp_path / "at", mutate=with_serials(1))
    assert menu.sure_kinds_of(at.world, part, part) == ["record_lookup"]
    below = recognized(tmp_path / "below", mutate=with_serials(2))
    assert menu.sure_kinds_of(below.world, part, part) == []


# --- the shortest value and the shortest value matched ignoring case ---------------------------------------------

def with_zones(*values: str):
    def mutate(docs):
        features = docs["Ledger_Points.geojson"]["features"]
        for i, feature in enumerate(features):
            feature["properties"]["zone"] = values[i % len(values)]
    return mutate


def texts(rec, text: str) -> list[str]:
    return [v.text for v in rec.world.extract(text).values if any(f == "zone" for _, f, _ in v.matches)]


def test_a_value_is_named_from_four_characters_on(tmp_path) -> None:
    rec = recognized(tmp_path, mutate=with_zones("Qzx", "Qzxy", "Nyx Lume"))
    assert texts(rec, "Rows in Qzx of the ledger.") == []
    assert texts(rec, "Rows in Qzxy of the ledger.") == ["Qzxy"]


def test_a_value_is_matched_in_other_case_from_eight_letters_or_two_words(tmp_path) -> None:
    rec = recognized(tmp_path, mutate=with_zones("Plumqua", "Plumquat", "Qzx Ly", "Qzxyplum"))
    assert texts(rec, "Rows in plumqua of the ledger.") == []
    assert texts(rec, "Rows in plumquat of the ledger.") == ["plumquat"]
    assert texts(rec, "Rows in qzx ly of the ledger.") == ["qzx ly"]
    assert texts(rec, "Rows in Plumqua of the ledger.") == ["Plumqua"]


# --- the number of kinds the program is sure of ------------------------------------------------------------------

JUDGED = "What is the total of the ledger file for Example Lane 7, and can I call them street trees?"


def test_the_sure_kinds_stop_at_max_sure_and_keep_the_documents(tmp_path, monkeypatch) -> None:
    rec = recognized(tmp_path, WHOLE)

    def sure(limit: int) -> list[str]:
        monkeypatch.setattr(menu, "MAX_SURE", limit)
        return menu.sure_kinds_of(rec.world, JUDGED, JUDGED)
    assert sure(5) == ["record_counts", "overview", "doc", "catalogue"]
    assert sure(4) == ["record_counts", "overview", "doc", "catalogue"]
    assert sure(3) == ["record_counts", "doc", "catalogue"]
    assert sure(2) == ["doc", "catalogue"]


def test_a_part_without_entities_of_its_own_keeps_at_most_inherited_max_kinds(tmp_path, monkeypatch) -> None:
    rec = recognized(tmp_path, WHOLE)
    whole = "How many ledger rows are on Example Lane 7? What is the total, and could I call that complete?"
    part = "What is the total, and could I call that complete?"

    def sure(limit: int) -> list[str]:
        monkeypatch.setattr(menu, "INHERITED_MAX", limit)
        return menu.sure_kinds_of(rec.world, part, whole)
    assert sure(2) == ["record_counts", "overview", "doc", "catalogue"]
    assert sure(1) == ["record_counts", "doc", "catalogue"]
    assert sure(0) == ["doc", "catalogue"]


# --- every prefix and every file with the number --------------------------------------------------------------------

def with_third_prefix(docs) -> None:
    features = docs["Census_Points.geojson"]["features"]
    for n in range(3):
        clone = copy.deepcopy(features[0])
        clone["properties"].update({"inv_id": f"ZED_QX-{300 + n}", "origin": "drone", "lot_uuid": None,
                                    "plant_year": 1990 + n})
        features.append(clone)


def test_the_groups_of_every_named_prefix_are_set_against_each_other(tmp_path) -> None:
    part = "How many census ids start with each prefix, REG_, LID_ and ZED_?"
    found = sentences(recognized(tmp_path, part, mutate=with_third_prefix), "id_keys", part, 40)
    assert found[0] == ("In the census file, the ids (field inv_id) split by prefix: 20 start with REG_; 15 start "
                        "with LID_; 3 start with ZED_ (of 38 records).")
    assert ("In the census file, field origin differs between the two groups: REG_ rows have 'survey' (20); ZED_ "
            "rows have 'drone' (3).") in found
    assert ("In the census file, field origin differs between the two groups: LID_ rows have 'laser' (15); ZED_ "
            "rows have 'drone' (3).") in found
    assert ("In the census file, field lot_uuid has no value in any of the 20 REG_ rows and a value in all 15 LID_ "
            "rows.") in found
    assert ("In the census file, field lot_uuid has a value in all 15 LID_ rows and none in any of the 3 ZED_ "
            "rows.") in found


def test_every_file_that_holds_the_number_gives_its_row_and_every_pair_its_comparison(tmp_path) -> None:
    def mutate(docs):
        for i, feature in enumerate(docs["Outline_Drawing.geojson"]["features"]):
            feature["properties"]["row_no"] = i + 1
    part = "Look at row_no 3 in each file."
    found = facts(recognized(tmp_path, part, mutate=mutate), "record_lookup", part, 40)
    rows = [f for f in found if f.name == "row with row_no 3"]
    assert sorted(f.value for f in rows) == ["QX-103", "QX-103", "REG_QX-113"]
    same = [f for f in found if f.name == "same id"]
    assert len(same) == 3 and sorted(f.value for f in same) == [False, False, True]
    assert found[0].name == "same id"
