import pytest

import genai_skopje.series.load as load_module
import series.seriesfixtures as sf
from genai_skopje.readers import Input
from genai_skopje.series.load import (CACHE_SIZE, FRACTION_LIMIT, MAX_UNIT_LENGTH, MAX_UNIT_WORDS, MIN_PERIODS,
                                      clear_cache, guide_texts, has_data, has_series,
                                      is_percent_header, load, read_table, unit_of)

READERS = sf.readers()


def table_of(header, rows, name="log-book.xlsx", **options):
    return read_table(Input.from_bytes(sf.simple_book(header, rows, **options), name), "K1", READERS)


PERIODS = [["2041/2042", 1.0, 2.0], ["2042/2043", 2.0, 4.0], ["2043/2044", 3.0, 6.0], ["2044/2045", 4.0, 8.0],
           ["2045/2046", 5.0, 10.0]]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return sf.loaded(tmp_path_factory.mktemp("load"))


# ---------------------------------------------------------------- units and percent headers

@pytest.mark.parametrize("text,unit", [
    ("Output (kWh) sent", "kWh"), ("Rated (MW)", "MW"), ("Capacity (GVA)", "GVA"), ("Pump power (W)", "W"),
    ("Mass (kg)", "kg"), ("Rate (R million)", "R million"), ("Area ( sq m )", "sq m"), ("Households served", None),
    ("Demand kVA", None), ("Waste share (%)", None), ("Gap (value x 100 = percent)", None),
    ("Count (12 units)", None), ("Name (a b c)", None), ("Name (abcdefghijklm)", None), ("Name (abcdefghijkl)",
                                                                                           "abcdefghijkl"),
    ("Items (3rd)", None), ("", None)])
def test_unit_of_reads_the_brackets_of_a_header_whatever_the_unit(text, unit):
    assert unit_of(text) == unit


def test_unit_of_in_a_dictionary_text_must_be_one_word():
    assert unit_of("Rated power (kW).", single_word=True) == "kW"
    assert unit_of("Area (sq m).", single_word=True) is None
    assert unit_of("Area (sq m).") == "sq m"


@pytest.mark.parametrize("title,percent", [("Waste share (%)", True), ("Percent lost", True), ("Rate in percent", True),
                                           ("Households", False), ("Percentage", True)])
def test_percent_header(title, percent):
    assert is_percent_header(title) is percent


# ---------------------------------------------------------------- read_table

def test_table_rows_columns_and_row_numbers():
    table = table_of(["Period", "Count A", "Count B"], PERIODS, "my-log-book.xlsx")
    assert (table.key, table.sheet, table.role_words) == ("K1", "Flows", ("my", "log", "book"))
    assert [(c.index, c.letter, c.title) for c in table.columns] == [(1, "B", "Count A"), (2, "C", "Count B")]
    assert [(r.label, r.sheet_row) for r in table.rows][0] == ("2041/2042", 2)
    assert table.rows[-1].sheet_row == 6
    assert table.rows[2].values == (None, 3.0, 6.0)


def test_blank_cells_are_none_and_text_cells_are_not_values():
    rows = [["2041/2042", None, 2.0], ["2042/2043", "n/a", 4.0], *PERIODS[2:]]
    table = table_of(["Period", "A", "B"], rows)
    assert table.rows[0].values == (None, None, 2.0)
    assert table.rows[1].values == (None, None, 4.0)


def test_dimension_and_last_row_come_from_the_sheet_xml():
    table = table_of(["Period", "A", "B"], PERIODS, dimension="A1:C9", empty_after=3)
    assert (table.dimension, table.last_row) == ("A1:C9", 9)
    assert len(table.rows) == 5 and table.rows[-1].sheet_row == 6


def test_no_declared_dimension_is_none_and_last_row_is_the_last_data_row():
    table = table_of(["Period", "A", "B"], PERIODS)
    assert (table.dimension, table.last_row) == (None, 6)


def test_short_labels_and_rows_without_a_period_label_are_kept_apart():
    rows = [["41/42", 1.0, 2.0], ["42/43", 2.0, 4.0], ["Total", 9.0, 9.0], ["43/44", 3.0, 6.0], ["44/45", 4.0, 8.0],
            ["45/46", 5.0, 5.0]]
    table = table_of(["Season", "A", "B"], rows)
    assert [r.label for r in table.rows] == ["41/42", "42/43", "43/44", "44/45", "45/46"]


def test_the_label_column_need_not_be_the_first():
    header = ["Note", "Season", "A"]
    rows = [["x", f"{y}/{y + 1}", float(y)] for y in range(2041, 2047)]
    book = sf.workbook({"Data": sf.sheet_xml([header, *rows], None)})
    table = read_table(Input.from_bytes(book, "t.xlsx"), "K1", READERS)
    assert [c.title for c in table.columns] == ["Note", "A"] and table.rows[0].values == (None, None, 2041.0)


@pytest.mark.parametrize("count", [MIN_PERIODS - 1, 0])
def test_fewer_period_labels_than_the_minimum_make_no_table(count):
    assert table_of(["Period", "A", "B"], PERIODS[:count]) is None


def test_exactly_the_minimum_number_of_labels_makes_a_table():
    assert len(table_of(["Period", "A", "B"], PERIODS[:MIN_PERIODS]).rows) == MIN_PERIODS


def test_a_sheet_of_words_is_no_table():
    rows = [[f"item {n}", float(n), 1.0] for n in range(8)]
    assert table_of(["Item", "A", "B"], rows) is None


def test_the_sheet_with_most_periods_is_the_table():
    few = sf.sheet_xml([["Period", "A"], *[[r[0], r[1]] for r in PERIODS[:5]]], None)
    many = sf.sheet_xml([["Period", "B"], *[[f"{y}/{y + 1}", float(y)] for y in range(2051, 2060)]], None)
    table = read_table(Input.from_bytes(sf.workbook({"Short": few, "Long": many}), "t.xlsx"), "K1", READERS)
    assert table.sheet == "Long" and len(table.rows) == 9


def test_a_percent_header_with_values_over_the_fraction_limit_is_not_a_fraction():
    big = [[label, value, 1.0] for (label, *_), value in zip(PERIODS, (1.0, 2.0, FRACTION_LIMIT + 0.5, 4.0, 5.0))]
    table = table_of(["Period", "Rate (%)", "B (%)"], big)
    assert [(c.percent, c.unit) for c in table.columns] == [(False, None), (True, "%")]
    exact = [[label, FRACTION_LIMIT, 1.0] for label, *_ in PERIODS]
    assert table_of(["Period", "Rate (%)", "B"], exact).columns[0].percent is True


def test_the_unit_comes_from_the_header():
    table = table_of(["Period", "Draw (kW)", "Moved"], PERIODS)
    assert [c.unit for c in table.columns] == ["kW", None]


def test_has_data_and_has_series():
    one = table_of(["Period", "A"], [[r[0], r[1]] for r in PERIODS])
    two = table_of(["Period", "A", "B"], PERIODS)
    assert has_data(one) and not has_series(one)
    assert has_data(two) and has_series(two)


def test_a_column_with_no_value_does_not_count_as_numeric():
    rows = [[r[0], r[1], None] for r in PERIODS]
    table = table_of(["Period", "A", "B"], rows)
    assert has_data(table) and not has_series(table)


# ---------------------------------------------------------------- load

def test_load_reads_every_kind_of_source(world):
    loaded, _, found = world
    assert [t.key for t in loaded.tables] == ["S_A", "S_B"]
    assert [e.title for e in loaded.entries][:2] == ["Active sluices", "Delivered volume (ML)"]
    assert loaded.catalogue.title == "Canal operations registry" and loaded.catalogue.key == "S_C"
    assert loaded.dictionary_sources == ("S_D",)
    assert sorted(loaded.sources) == ["S_A", "S_B", "S_C", "S_D"]


def test_supplied_files_are_the_original_names_in_source_order(world):
    loaded, _, _ = world
    assert loaded.supplied == ("canal-flow-ledger.xlsx", "lock-passages.xlsx", "registry.json", "canal-dictionary.pdf")


def test_the_dictionary_makes_a_column_percent_and_gives_it_a_unit(world):
    columns = {c.title: c for c in world[0].tables[0].columns}
    efficiency, head = columns["Pump efficiency"], columns["Turbine head"]
    assert (efficiency.percent, efficiency.unit) == (True, "%")
    assert (head.percent, head.unit) == (False, "kPa")
    assert columns["Active sluices"].unit is None and columns["Intake volume (ML)"].unit == "ML"


def test_the_geometry_of_the_workbook_is_kept(world):
    table = world[0].tables[0]
    assert (table.dimension, table.last_row, len(table.rows)) == ("A1:H11", 11, 7)
    assert table.rows[0].values[6] is None and table.rows[1].values[6] == 0.8


def test_the_load_is_cached_per_set_of_files(tmp_path):
    clear_cache()
    data, found = sf.sources(tmp_path)
    keep = {k: v for k, v in found.items() if k != "S_G"}
    first = load(keep, data, READERS)
    assert load(dict(keep), data, READERS) is first
    clear_cache()
    assert load(keep, data, READERS) is not first


def test_a_source_that_cannot_be_read_is_left_out(tmp_path):
    clear_cache()
    data, found = sf.sources(tmp_path)
    (data / "sources" / "S_B__lock-passages.xlsx").write_bytes(b"x" * found["S_B"].bytes)
    loaded = load({k: v for k, v in found.items() if k != "S_G"}, data, READERS)
    assert [t.key for t in loaded.tables] == ["S_A"] and "S_B" not in loaded.sources


def test_no_dictionary_or_catalogue_gives_none_of_them(tmp_path):
    clear_cache()
    data, found = sf.sources(tmp_path)
    loaded = load({k: found[k] for k in ("S_A", "S_B")}, data, READERS)
    assert loaded.entries == () and loaded.catalogue is None and loaded.dictionary_sources == ()


def test_a_json_file_that_is_no_catalogue_is_ignored(tmp_path):
    clear_cache()
    data, found = sf.sources(tmp_path, {"S_C": ("registry.json", b'{"a": 1}')})
    loaded = load({k: found[k] for k in ("S_A", "S_C")}, data, READERS)
    assert loaded.catalogue is None and "S_C" not in loaded.sources


def test_the_guide_texts_are_the_chunks_in_order(world):
    guide = sf.guide_of(world[2]["S_G"])
    assert guide_texts([guide]) == tuple(sf.GUIDE_LINES)
    assert guide_texts([]) == ()


# ---------------------------------------------------------------- calendar years, title rows, limits

YEARS = [[2031 + n, float(n), 2.0 * n] for n in range(6)]


def test_a_column_of_calendar_years_labels_the_rows_as_plain_years():
    table = table_of(["Year", "A", "B"], YEARS)
    assert [r.label for r in table.rows] == ["2031", "2032", "2033", "2034", "2035", "2036"]
    assert table.rows[2].values == (None, 2.0, 4.0) and table.rows[0].sheet_row == 2


def test_years_written_as_text_label_the_rows_too():
    table = table_of(["Year", "A", "B"], [[str(int(r[0])), r[1], r[2]] for r in YEARS])
    assert [r.label for r in table.rows][:2] == ["2031", "2032"]


def test_a_numeric_column_that_does_not_increase_is_not_a_column_of_years():
    mixed = [[1000.0 + 100 * (n % 3), 2031.0 + (n * 7) % 5, 1.0] for n in range(6)]
    assert table_of(["Level", "A", "B"], mixed) is None


def test_a_title_row_above_the_header_is_skipped():
    book = sf.workbook({"Data": sf.sheet_xml([["Report of the pumps"], ["Period", "A", "B"], *PERIODS], None)})
    table = read_table(Input.from_bytes(book, "t.xlsx"), "K1", READERS)
    assert [c.title for c in table.columns] == ["A", "B"] and table.rows[0].sheet_row == 3
    assert table.last_row == 7


def test_a_header_row_is_the_first_row_that_is_mostly_text():
    book = sf.workbook({"Data": sf.sheet_xml([["Note", 1.0, 2.0], ["Period", "A", "B"], *PERIODS], None)})
    table = read_table(Input.from_bytes(book, "t.xlsx"), "K1", READERS)
    assert [c.title for c in table.columns] == ["A", "B"] and len(table.rows) == 5


def test_the_spreadsheet_size_limit_is_inclusive(tmp_path, monkeypatch):
    clear_cache()
    data, found = sf.sources(tmp_path)
    keep = {k: found[k] for k in ("S_A", "S_C")}
    size = found["S_A"].bytes
    monkeypatch.setattr(load_module, "MAX_SPREADSHEET_BYTES", size)
    assert [t.key for t in load(keep, data, READERS).tables] == ["S_A"]
    clear_cache()
    monkeypatch.setattr(load_module, "MAX_SPREADSHEET_BYTES", size - 1)
    assert load(keep, data, READERS).tables == ()


def test_the_catalogue_size_limit_is_inclusive(tmp_path, monkeypatch):
    clear_cache()
    data, found = sf.sources(tmp_path)
    keep = {k: found[k] for k in ("S_A", "S_C")}
    monkeypatch.setattr(load_module, "MAX_CATALOGUE_BYTES", found["S_C"].bytes)
    assert load(keep, data, READERS).catalogue is not None
    clear_cache()
    monkeypatch.setattr(load_module, "MAX_CATALOGUE_BYTES", found["S_C"].bytes - 1)
    assert load(keep, data, READERS).catalogue is None


def test_the_cache_keeps_the_last_few_sets_of_files_only(tmp_path):
    from itertools import combinations
    clear_cache()
    data, found = sf.sources(tmp_path)
    first = load({k: found[k] for k in ("S_A", "S_B")}, data, READERS)
    others = [subset for size in (1, 2, 3) for subset in combinations(("S_A", "S_B", "S_C", "S_D"), size)
              if subset != ("S_A", "S_B")]
    assert len(others) > CACHE_SIZE
    for subset in others[:CACHE_SIZE - 1]:
        load({k: found[k] for k in subset}, data, READERS)
    assert load({k: found[k] for k in ("S_A", "S_B")}, data, READERS) is first
    assert len(load_module._CACHE) == CACHE_SIZE
    for subset in others[CACHE_SIZE - 1:CACHE_SIZE + 2]:
        load({k: found[k] for k in subset}, data, READERS)
    assert len(load_module._CACHE) == CACHE_SIZE


def test_the_exact_limits_of_the_load_module():
    assert (MAX_UNIT_WORDS, MAX_UNIT_LENGTH, CACHE_SIZE, MIN_PERIODS) == (2, 12, 8, 5)


def test_a_number_stored_as_text_is_a_number_and_other_text_is_kept_as_text():
    rows = [["2041/2042", "1,234.5", "n/a"], ["2042/2043", " 7 ", "nan"], ["2043/2044", "x", 4.0],
            *PERIODS[3:]]
    table = table_of(["Period", "A", "B"], rows)
    assert table.rows[0].values == (None, 1234.5, None) and table.rows[0].texts == ((2, "n/a"),)
    assert table.rows[1].values == (None, 7.0, None) and table.rows[1].texts == ((2, "nan"),)
    assert table.rows[2].values == (None, None, 4.0) and table.rows[2].texts == ((1, "x"),)
    assert table.rows[3].texts == ()


def test_the_label_column_heading_is_kept():
    assert table_of(["Season", "A", "B"], PERIODS).label_title == "Season"
