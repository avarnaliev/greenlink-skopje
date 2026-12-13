"""Binding the reading of the understanding phase to the real schema after the table choice (package D1, 25.11.2026):
a filter's value is matched against the real distinct values of the candidate columns (in any case, by stem or
prefix, plural or singular), its own column first; one match is bound, several are offered, none is unknown. A column
phrase is one column when one is named so; else a yes/no column that must be true plus a date column; when both exist
both are offered with sample values; none is unknown. Invented sources."""

import hashlib
from pathlib import Path

import pytest

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.understanding import Filter, Part, Period, Understanding
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.sql.binding import (AMBIGUOUS, BOUND, CLOSEST, NOT_SAMPLED, POLARITY_MISMATCH, UNKNOWN, Binding,
                                      Candidate, Reading, bind_understanding, render_understanding)
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.store import SqlStore
from genai_skopje.tools.config import load_tool_settings

LEXICON = load_lexicon()
TREES = (b"tree,condition,district,old_district,use\n"
         b"T1,Damage,Centar,Centar,Residential\nT2,Healthy,Aerodrom,Centar,Commercial\n"
         b"T3,Undamaged,Park North,Karpos,Industrial\nT4,Healthy,Park South,Karpos,Residential\n")


def _bind(tmp_path: Path, raw: bytes, *filters: Filter, name: str = "trees.csv", session_limits: dict | None = None,
          **limits: object) -> tuple[Binding, ...]:
    data_dir = tmp_path / "data"
    full = data_dir / "sources" / name
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    source = Source("S1", f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())
    with SqlStore(data_dir, load_reader_settings(None), load_tool_settings(None), tmp_path / "cache",
                  date_iso_columns=True) as store:
        mat = store.materialize(source)
    reading = Understanding((Part("COUNT", "trees", "tree", filters=filters),), "count")
    with SqlSession([("S1", mat)], **(session_limits or {})) as session:
        return bind_understanding(reading, session, session.tables, LEXICON, **limits)


def _values(binding: Binding) -> list[tuple[str, str]]:
    return [(candidate.column, candidate.value) for candidate in binding.values]


@pytest.mark.parametrize("value", ["damage", "DAMAGE", "damaged"])
def test_a_value_is_bound_to_the_data_s_own_spelling(tmp_path: Path, value: str) -> None:
    binding = _bind(tmp_path, TREES, Filter("condition", value))[0]

    assert (binding.part, binding.filter, binding.value_status) == (1, 1, BOUND)
    assert binding.values == (Candidate("trees", "condition", "Damage"),)


# Review 1 of D1 (26.11.2026): only the same text or the same word stems bind; a subset or a prefix is only offered
# as the closest values, to check.

def test_a_phrase_with_more_words_is_only_offered_its_closest_value(tmp_path: Path) -> None:
    binding = _bind(tmp_path, TREES, Filter("land use", "residential buildings"))[0]

    assert (binding.value_status, _values(binding)) == (CLOSEST, [("use", "Residential")])


def test_a_prefix_is_only_offered(tmp_path: Path) -> None:
    binding = _bind(tmp_path, TREES, Filter("use", "commerc"))[0]

    assert (binding.value_status, _values(binding)) == (CLOSEST, [("use", "Commercial")])


def test_two_closest_values_are_both_offered(tmp_path: Path) -> None:
    binding = _bind(tmp_path, TREES, Filter("district", "parks"))[0]

    assert binding.value_status == CLOSEST
    assert _values(binding) == [("district", "Park North"), ("district", "Park South")]


def test_park_is_not_bound_to_parking(tmp_path: Path) -> None:
    raw = b"id,use\n1,Parking\n2,Forest\n"
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(Filter("use", "park"),)),), "count")

    binding = _bind(tmp_path, raw, Filter("use", "park"))[0]

    assert (binding.value_status, _values(binding)) == (CLOSEST, [("use", "Parking")])
    assert render_understanding(reading, (binding,)).splitlines()[2] == "    - closest, check: trees.use = 'Parking'"


# Review 2 of D1 (26.11.2026): polarity never matches across, either way, not even as closest; it is marked and noted.

@pytest.mark.parametrize(("raw", "value", "other"), [
    (b"id,use\n1,Non-commercial\n2,Forest\n", "commercial", "Non-commercial"),
    (b"id,use\n1,Residential\n2,Forest\n", "non-residential", "Residential"),
    (b"id,use\n1,Residential\n2,Forest\n", "other than residential", "Residential"),
])
def test_a_value_never_matches_one_of_the_other_polarity_and_is_marked(tmp_path: Path, raw: bytes, value: str,
                                                                      other: str) -> None:
    reading = Understanding((Part("COUNT", "permits", "permit", filters=(Filter("use", value),)),), "count")

    binding = _bind(tmp_path, raw, Filter("use", value))[0]

    assert (binding.value_status, binding.values) == (POLARITY_MISMATCH, ())
    assert binding.other_polarity == (Candidate("trees", "use", other),)
    assert render_understanding(reading, (binding,)).splitlines()[2] == (
        f'    - trees.use = "{value}" (note: the data has \'{other}\' with the other polarity; check include or '
        f'exclude)')


def test_guard_a_value_of_the_same_polarity_still_binds(tmp_path: Path) -> None:
    # Guard test: "non-residential" is bound to 'Non-residential' when the data has it.
    raw = b"id,use\n1,Non-residential\n2,Residential\n"

    binding = _bind(tmp_path, raw, Filter("use", "non-residential"))[0]

    assert (binding.value_status, _values(binding)) == (BOUND, [("use", "Non-residential")])


def test_several_closest_values_are_printed_as_such() -> None:
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(Filter("district", "parks"),)),), "count")
    binding = Binding(1, 1, (Reading("trees", "district"),), (Candidate("trees", "district", "Park North"),
                                                              Candidate("trees", "district", "Park South")), CLOSEST)

    assert render_understanding(reading, (binding,)).splitlines()[2] == (
        "    - closest, check one of: trees.district = 'Park North'; trees.district = 'Park South'")


def test_a_value_found_nowhere_is_unknown(tmp_path: Path) -> None:
    binding = _bind(tmp_path, TREES, Filter("district", "Gazi Baba"))[0]

    assert (binding.value_status, binding.values) == (UNKNOWN, ())


def test_the_value_is_looked_for_in_its_own_column_first(tmp_path: Path) -> None:
    own = _bind(tmp_path / "own", TREES, Filter("district", "centar"))[0]
    anywhere = _bind(tmp_path / "any", TREES, Filter("quarter", "centar"))[0]

    assert _values(own) == [("district", "Centar")]
    assert _values(anywhere) == [("district", "Centar"), ("old_district", "Centar")]


def test_the_candidates_offered_are_capped(tmp_path: Path) -> None:
    binding = _bind(tmp_path, TREES, Filter("quarter", "centar"), max_offered=1)[0]

    assert _values(binding) == [("district", "Centar")]


def test_guard_a_number_a_date_or_a_period_gets_no_value_binding(tmp_path: Path) -> None:
    # Guard test: only text is matched against the data.
    found = _bind(tmp_path, TREES, Filter("district", "120", comparator=">"), Filter("district", "2008-02-13"),
                  Filter("district", period=Period("2008-02-01", "2008-02-29")))

    assert [(binding.filter, binding.value_status, binding.values) for binding in found] == [
        (1, "", ()), (2, "", ()), (3, "", ())]
    assert all(binding.column_status == BOUND for binding in found)


ONE_COLUMN = b"case,confirmed_date,status\nC1,2008-02-03,open\nC2,2008-03-04,closed\n"
FLAG_AND_DATE = b"case,confirmed,report_date\nC1,Yes,2008-02-03\nC2,No,2008-03-04\n"
BOTH = b"case,confirmed_date,confirmed,report_date\nC1,2008-02-03,Yes,2008-02-01\nC2,2008-03-04,No,2008-03-01\n"
PERIOD = Filter("confirmed date", period=Period("2008-02-01", "2008-02-29"))


def test_a_column_phrase_is_the_one_column_named_so(tmp_path: Path) -> None:
    binding = _bind(tmp_path, ONE_COLUMN, PERIOD, name="cases.csv")[0]

    assert binding.readings == (Reading("cases", "confirmed_date"),)
    assert binding.column_status == BOUND


def test_a_column_phrase_is_a_yes_no_column_and_a_date_column_without_one_named_so(tmp_path: Path) -> None:
    binding = _bind(tmp_path, FLAG_AND_DATE, PERIOD, name="cases.csv")[0]

    assert binding.readings == (Reading("cases", "report_date", flag="confirmed", flag_true="Yes"),)
    assert binding.column_status == BOUND


def test_both_readings_are_offered_with_sample_values(tmp_path: Path) -> None:
    binding = _bind(tmp_path, BOTH, PERIOD, name="cases.csv")[0]

    assert binding.column_status == AMBIGUOUS
    assert binding.readings == (
        Reading("cases", "confirmed_date", samples=("2008-02-03", "2008-03-04")),
        Reading("cases", "report_date", flag="confirmed", flag_true="Yes", samples=("2008-02-01", "2008-03-01")))


def test_a_column_that_is_not_found_is_unknown(tmp_path: Path) -> None:
    binding = _bind(tmp_path, ONE_COLUMN, Filter("approval date", period=Period("2008-02-01", "2008-02-29")),
                    Filter("-", "open"), name="cases.csv")

    assert [(item.readings, item.column_status) for item in binding] == [((), UNKNOWN), ((), UNKNOWN)]
    assert binding[1].values == (Candidate("cases", "status", "open"),)


def test_guard_a_flag_without_a_true_value_or_a_date_column_is_no_reading(tmp_path: Path) -> None:
    # Guard test: "confirmed" holding text, or no date column, gives no flag reading.
    text_flag = _bind(tmp_path / "t", b"case,confirmed,report_date\nC1,maybe,2008-02-03\n", PERIOD, name="c.csv")[0]
    no_date = _bind(tmp_path / "d", b"case,confirmed,amount\nC1,Yes,3\n", PERIOD, name="c.csv")[0]
    all_false = _bind(tmp_path / "f", b"case,confirmed,report_date\nC1,No,2008-02-03\n", PERIOD, name="c.csv")[0]

    assert text_flag.readings == no_date.readings == all_false.readings == ()


def test_a_date_column_of_dates_written_day_first_is_read_through_its_iso_column(tmp_path: Path) -> None:
    raw = b"case,confirmed,reported\nC1,Yes,13/2/2008\nC2,No,1/3/2008\n"

    binding = _bind(tmp_path, raw, PERIOD, name="cases.csv")[0]

    assert binding.readings == (Reading("cases", "reported_iso", flag="confirmed", flag_true="Yes"),)


def test_a_period_on_a_date_column_written_day_first_goes_through_its_iso_column(tmp_path: Path) -> None:
    raw = b"case,reported,note\nC1,13/2/2008,a\nC2,1/3/2008,b\n"
    found = _bind(tmp_path, raw, Filter("reported", period=Period("2008-02-01", "2008-02-29")),
                  Filter("reported", "13/2/2008"), name="cases.csv")

    assert found[0].readings == (Reading("cases", "reported_iso"),)
    assert found[1].readings == (Reading("cases", "reported"),)


# Review 1 of D1 (26.11.2026): a value is first looked for exactly over the whole column, so a sample never makes a
# false "no such value".

MANY = "".join(f"id{index},Cat{index:03d}\n" for index in range(100))


def test_a_value_after_the_first_distinct_values_is_found(tmp_path: Path) -> None:
    raw = f"id,condition\n{MANY}id100,Damage\n".encode()

    binding = _bind(tmp_path, raw, Filter("condition", "damage"), max_values=64)[0]

    assert (binding.value_status, _values(binding)) == (BOUND, [("condition", "Damage")])


def test_a_value_after_the_sampled_rows_is_found(tmp_path: Path) -> None:
    raw = ("id,condition\n" + "".join(f"id{index},Healthy\n" for index in range(5001)) + "id5001,Damage\n").encode()

    binding = _bind(tmp_path, raw, Filter("condition", "damage"), sample_rows=5000)[0]

    assert (binding.value_status, _values(binding)) == (BOUND, [("condition", "Damage")])


def test_an_incomplete_sample_without_a_match_is_not_said_to_have_no_such_value(tmp_path: Path) -> None:
    raw = f"id,condition\n{MANY}".encode()
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(Filter("condition", "Gazi Baba"),)),), "count")

    binding = _bind(tmp_path, raw, Filter("condition", "Gazi Baba"), max_values=64)[0]

    assert binding.value_status == NOT_SAMPLED
    assert render_understanding(reading, (binding,)).splitlines()[2] == (
        '    - trees.condition = "Gazi Baba" (not among the sampled values)')


def test_an_exact_search_over_its_step_limit_counts_as_an_incomplete_sample(tmp_path: Path) -> None:
    raw = b"id,condition\nT1,Healthy\nT2,Healthy\n"

    binding = _bind(tmp_path, raw, Filter("condition", "Gazi Baba"),
                    session_limits={"link_max_vm_steps": 1, "progress_steps": 1})[0]

    assert binding.value_status == NOT_SAMPLED


def test_the_session_finds_a_value_in_any_case_with_a_parameter(tmp_path: Path) -> None:
    raw = b"id,condition\nT1,O'Hara\nT2,o'hara\nT3,Healthy\n"
    data_dir = tmp_path / "data"
    full = data_dir / "sources" / "trees.csv"
    full.parent.mkdir(parents=True)
    full.write_bytes(raw)
    source = Source("S1", "sources/trees.csv", "test", "trees.csv", "pub", "CC0", len(raw),
                    hashlib.sha256(raw).hexdigest())
    with SqlStore(data_dir, load_reader_settings(None), load_tool_settings(None), tmp_path / "cache") as store:
        mat = store.materialize(source)
    with SqlSession([("S1", mat)]) as session:
        assert session.find_values("trees", "condition", "O'HARA", limit=4) == ("O'Hara", "o'hara")
        assert session.find_values("trees", "condition", "O'HARA", limit=1) == ("O'Hara",)
        assert session.find_values("trees", "condition", "x' OR 1=1 --", limit=4) == ()
        assert session.provenance() == ()


def test_a_value_that_differs_only_by_accents_is_bound_from_the_sample(tmp_path: Path) -> None:
    binding = _bind(tmp_path, "id,district\nT1,Čair\nT2,Butel\n".encode(), Filter("district", "Cair"))[0]

    assert (binding.value_status, _values(binding)) == (BOUND, [("district", "Čair")])


# Review 1 of D1 (26.11.2026): Latin and Cyrillic meet through the transliteration of sql/linking.py.

@pytest.mark.parametrize(("raw", "value", "found"), [
    ("id,municipality\n1,Центар\n2,Карпош\n", "Centar", "Центар"),
    ("id,municipality\n1,Centar\n2,Karpos\n", "Центар", "Centar"),
])
def test_a_value_binds_across_latin_and_cyrillic(tmp_path: Path, raw: str, value: str, found: str) -> None:
    binding = _bind(tmp_path, raw.encode("utf-8"), Filter("municipality", value))[0]

    assert (binding.value_status, _values(binding)) == (BOUND, [("municipality", found)])


def test_a_column_phrase_binds_to_its_words_in_any_order(tmp_path: Path) -> None:
    # Review 1 of D1 (26.11.2026): the stems of a column phrase are a multiset.
    binding = _bind(tmp_path, b"case,date_confirmed,status\nC1,2020-01-02,open\n", PERIOD, name="cases.csv")[0]

    assert binding.readings == (Reading("cases", "date_confirmed"),)


# Review 2 of D1 (26.11.2026): Latin Macedonian digraphs meet the Cyrillic letters.

@pytest.mark.parametrize(("value", "found"), [("Chair", "Чаир"), ("Shuto Orizari", "Шуто Оризари"),
                                              ("Gjorche Petrov", "Ѓорче Петров"), ("Karposh", "Карпош"),
                                              ("Djorche Petrov", "Ѓорче Петров")])
def test_a_latin_name_with_digraphs_binds_to_its_cyrillic_value(tmp_path: Path, value: str, found: str) -> None:
    raw = "id,municipality\n1,Чаир\n2,Шуто Оризари\n3,Ѓорче Петров\n4,Карпош\n5,Центар\n".encode("utf-8")

    binding = _bind(tmp_path, raw, Filter("municipality", value))[0]

    assert (binding.value_status, _values(binding)) == (BOUND, [("municipality", found)])


def test_two_cyrillic_values_that_fold_the_same_are_offered_as_ambiguous(tmp_path: Path) -> None:
    raw = "id,municipality\n1,Шуто\n2,Суто\n3,Центар\n".encode("utf-8")

    binding = _bind(tmp_path, raw, Filter("municipality", "Shuto"))[0]

    assert (binding.value_status, _values(binding)) == (AMBIGUOUS, [("municipality", "Шуто"),
                                                                    ("municipality", "Суто")])


def test_an_exact_match_also_offers_the_same_value_in_the_other_script(tmp_path: Path) -> None:
    # Review 2 of D1 (26.11.2026): the exact search of the column never hides the same name in Cyrillic.
    raw = "id,municipality\n1,Centar\n2,Центар\n3,Karpos\n".encode("utf-8")

    binding = _bind(tmp_path, raw, Filter("municipality", "Centar"))[0]

    assert (binding.value_status, _values(binding)) == (AMBIGUOUS, [("municipality", "Centar"),
                                                                    ("municipality", "Центар")])


# Review 3 of D1 (26.11.2026): digraphs fold only when one side is Cyrillic; Latin is compared with Latin as written.

@pytest.mark.parametrize(("value", "other"), [("sell", "Shell"), ("cart", "Chart"), ("sade", "Shade"),
                                              ("sipping", "Shipping")])
def test_a_latin_value_never_meets_a_latin_value_through_a_digraph(tmp_path: Path, value: str, other: str) -> None:
    raw = f"id,name\n1,{other}\n2,Forest\n".encode()

    binding = _bind(tmp_path, raw, Filter("name", value))[0]

    assert (binding.value_status, binding.values) == (UNKNOWN, ())


@pytest.mark.parametrize(("value", "data", "found"), [("car", ("Car", "Char"), "Car"),
                                                      ("shop", ("Shop", "Sop"), "Shop"),
                                                      ("Chair", ("Чаир", "Cair"), "Чаир")])
def test_the_digraph_twin_of_a_latin_value_is_not_offered(tmp_path: Path, value: str, data: tuple[str, str],
                                                          found: str) -> None:
    raw = f"id,name\n1,{data[0]}\n2,{data[1]}\n".encode("utf-8")

    binding = _bind(tmp_path, raw, Filter("name", value))[0]

    assert (binding.value_status, _values(binding)) == (BOUND, [("name", found)])


# Review 4 of D1 (26.11.2026): Cyrillic meets Cyrillic as written; folding through Latin only joins two scripts.

@pytest.mark.parametrize(("value", "other"), [("Шара", "Сара"), ("Чаир", "Цаир"), ("Жена", "Зена")])
def test_a_cyrillic_value_never_meets_another_cyrillic_value_through_latin(tmp_path: Path, value: str,
                                                                          other: str) -> None:
    raw = f"id,name\n1,{other}\n2,Карпош\n".encode("utf-8")

    binding = _bind(tmp_path, raw, Filter("name", value))[0]

    assert (binding.value_status, binding.values) == (UNKNOWN, ())


def test_guard_a_cyrillic_value_meets_the_same_cyrillic_value_in_another_case(tmp_path: Path) -> None:
    # Guard test: case is folded for every script.
    raw = "id,name\n1,ЧАИР\n2,Карпош\n".encode("utf-8")

    binding = _bind(tmp_path, raw, Filter("name", "чаир"))[0]

    assert (binding.value_status, _values(binding)) == (BOUND, [("name", "ЧАИР")])
