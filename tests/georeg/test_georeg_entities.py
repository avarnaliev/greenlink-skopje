"""What a text mentions of the invented extract."""

from pathlib import Path

import pytest

from genai_skopje.georeg.entities import mentions, stem
from genai_skopje.georeg.load import find_extract
from georeg.georegfixtures import IDS, extract_sources, question


@pytest.fixture
def extract(tmp_path: Path):
    sources = extract_sources(tmp_path)
    return find_extract(question(sources), sources, tmp_path, 10_000_000)


def test_building_ids_are_whole_case_sensitive_tokens_and_a_possessive_is_fine(extract) -> None:
    found = mentions(extract, f"Take {IDS[2]}’s record and {IDS[0]}'s, not testbldg0001 or {IDS[0]}X.")
    assert found.buildings == (IDS[2], IDS[0])


def test_parcel_ids_are_read_from_the_plots(extract) -> None:
    assert mentions(extract, "Parcels PLOT-C and PLOT-A, and PLOT-Z.").parcels == ("PLOT-C", "PLOT-A")


def test_a_number_and_a_rep_before_a_street_make_one_mention_each(extract) -> None:
    found = mentions(extract, "Which buildings hold 12 and 12 TER Rue des Ormes?")
    assert [(m.number, m.rep) for m in found.addresses] == [("12", None), ("12", "ter")]
    assert found.addresses[0].buildings == (IDS[0], IDS[1], IDS[5])
    assert found.addresses[1].buildings == (IDS[0],)
    assert found.streets == ("rue des ormes",)


def test_streets_match_without_case_or_accents_and_a_rep_is_read_from_the_extract(extract) -> None:
    found = mentions(extract, "At 4 allee des cerisiers; also 6 bis ALLÉE DES CERISIERS.")
    assert [(m.number, m.rep, m.street) for m in found.addresses] == [
        ("4", None, "Allée des Cerisiers"), ("6", "bis", "Allée des Cerisiers")]
    assert found.addresses[1].hits[0][1].id == "ADDR-C2"


def test_a_street_without_a_number_is_only_a_street_and_a_missing_number_has_no_hit(extract) -> None:
    found = mentions(extract, "Somewhere on Chemin du Lac, and 99 Rue des Ormes.")
    assert found.streets == ("chemin du lac", "rue des ormes")
    assert [(m.number, m.hits) for m in found.addresses] == [("99", ())]


def test_list_fields_are_found_by_name_or_plain_word(extract) -> None:
    assert mentions(extract, "Flatten ext_ids and the parcels.").list_fields == ("ext_ids", "plots")
    assert mentions(extract, "the address list").list_fields == ("addresses",)


def test_sources_match_after_removing_spaces_and_punctuation(extract) -> None:
    found = mentions(extract, "From TopoAlpha but not REG-BETA; also SrcAlpha.")
    assert found.sources == ("Topo Alpha", "Reg Beta", "srcalpha")


def test_areas_distances_and_comparators(extract) -> None:
    found = mentions(extract, "Areas over 80 square metres, at most 1.5 km, under 20 m and at least 2 hectares.")
    assert [(q.value, q.unit, q.op) for q in found.quantities] == [
        (80.0, "m2", ">"), (1500.0, "m", "<="), (20.0, "m", "<"), (20000.0, "m2", ">=")]
    assert len(found.areas) == 2 and len(found.distances) == 2 and found.conditions == 4


def test_counts_in_digits_or_words_need_a_comparator(extract) -> None:
    found = mentions(extract, "Buildings with at least two links, more than one source, exactly 3 rows, and 7 apples.")
    assert [(q.value, q.op) for q in found.counts] == [(2.0, ">="), (1.0, ">"), (3.0, "==")]


def test_money_with_its_noun_after_per_or_for_each(extract) -> None:
    found = mentions(extract, "Charge €50.5 per building and 7 EUR for each address link, plus $3 flat.")
    assert [(m.amount, m.sign, m.noun) for m in found.money] == [
        (50.5, "€", "building"), (7.0, "EUR", "address link"), (3.0, "$", "")]


def test_percentages(extract) -> None:
    found = mentions(extract, "Covers at least 30% of it, or 12.5 percent.")
    assert [(q.value, q.unit, q.op) for q in found.percents] == [(30.0, "%", ">="), (12.5, "%", None)]


def test_decimals_and_epsg_come_from_the_text_with_defaults(extract) -> None:
    default = mentions(extract, "Nothing here.")
    assert (default.decimals, default.hectare_decimals, default.epsg) == (2, 5, None)
    found = mentions(extract, "Use EPSG:2154. Round areas to three decimals and hectares to four decimals.")
    assert (found.decimals, found.hectare_decimals, found.epsg) == (3, 4, 2154)


def test_field_names_written_literally_with_an_underscore_or_in_quotes(extract) -> None:
    found = mentions(extract, "Is `status` the same as is_active and bdg_cover_ratio? The id is fine.")
    assert found.fields == ("status", "is_active", "bdg_cover_ratio")
    assert found.plain_fields == ("id",)


def test_the_base_word_cuts_a_plural() -> None:
    assert stem("addresses") == stem("address") == "address"
    assert stem("polygons") == "polygon" and stem("ban_id") == "ban_id"


def test_number_words_are_read_with_their_comparators(extract) -> None:
    found = mentions(extract, "Buildings with exactly two links, at least two parcels or more than one reference?")
    assert [(item.value, item.op) for item in found.counts] == [(2.0, "=="), (2.0, ">="), (1.0, ">")]


def test_a_comma_before_exactly_three_digits_is_a_thousands_separator(extract) -> None:
    found = mentions(extract, "Under 4,750 m² and at least 2,340.5 m, or more than 12,345,678 links, 4,5 m².")
    assert [(item.value, item.unit, item.op) for item in found.quantities] == [
        (4750.0, "m2", "<"), (2340.5, "m", ">="), (12345678.0, "count", ">"), (5.0, "m2", None)]
    money = mentions(extract, "Charge €1,250.50 per building and 2,000 EUR per link.").money
    assert [(item.amount, item.noun) for item in money] == [(1250.5, "building"), (2000.0, "link")]


def test_the_unit_of_a_rate_is_the_first_known_count_noun_after_the_per_word_with_fillers_skipped(extract) -> None:
    def nouns(text: str) -> list[str]:
        return [item.noun for item in mentions(extract, text).money]
    assert nouns("£18 for each recorded active address link") == ["address link"]
    assert nouns("$27 per separate existing building") == ["building"]
    assert nouns("€11 for every registered parcel link") == ["link"]
    assert nouns("$14 per building and $9 for every matched address link, plus $33 per inspection") == [
        "building", "address link", "inspection"]
    assert nouns("£8 per distinct row") == ["row"]


def test_symbolic_operators_and_general_upper_bounds_parse_operator_and_value(extract) -> None:
    found = mentions(extract, "Area <= 4,500 m², ≥ 3 links, > 250 m², = 2 parcels, limited to 800 m², ceiling of 950 m².")
    assert [(q.value, q.unit, q.op) for q in found.quantities] == [
        (4500.0, "m2", "<="), (3.0, "count", ">="), (250.0, "m2", ">"),
        (2.0, "count", "=="), (800.0, "m2", "<="), (950.0, "m2", "<=")]
