import pytest

import series.seriesfixtures as sf
from genai_skopje.series.entities import (_IRREGULAR, _MIN_WORD, _NEAR_WORDS, _WORDS_SIZE, MIN_RELATED, ColRef,
                                          Mentions, extract, inherit, related, row_key, row_of, stem)
from genai_skopje.series.load import clear_cache, load


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return sf.loaded(tmp_path_factory.mktemp("entities"))[0]


def periods(n=6, start=2051):
    return [f"{y}/{y + 1}" for y in range(start, start + n)]


def custom(tmp_path, books):
    """A Loaded over invented workbooks {id: (file name, header, columns)}; every column is a list of numbers."""
    clear_cache()
    files = {}
    for key, (name, header, columns) in books.items():
        labels = periods(len(columns[0]))
        rows = [[label, *(column[i] for column in columns)] for i, label in enumerate(labels)]
        files[key] = (name, sf.simple_book(["Period", *header], rows))
    data, found = sf.data_folder(tmp_path, files)
    return load(found, data, sf.readers())


def ref(loaded, key, title):
    table = next(t for t in loaded.tables if t.key == key)
    return ColRef(key, next(c.index for c in table.columns if c.title == title))


def titles(loaded, mentions):
    return [next(c.title for t in loaded.tables if t.key == r.table for c in t.columns if c.index == r.index)
            for r in mentions.columns]


# ---------------------------------------------------------------- stems

@pytest.mark.parametrize("word,expected", [
    ("sold", "sell"), ("selling", "sell"), ("storage", "stor"), ("average", "aver"), ("bought", "buy"), ("sent", "send"), ("wrote", "write"), ("seen", "see"),
    ("purchased", "purchas"), ("purchases", "purchas"), ("purchase", "purchas"), ("customers", "customer"),
    ("accounts", "account"), ("losses", "loss"), ("loss", "loss"), ("lost", "lose"), ("grew", "grow"),
    ("growth", "grow"), ("grows", "grow"), ("percentage", "percent"), ("percent", "percent"),
    ("companies", "company"), ("claimed", "claim"), ("planned", "plan"), ("kwh", "kwh"),
    ("gas", "gas"), ("analysis", "analysis"), ("bus", "bus")])
def test_stem(word, expected):
    assert stem(word) == expected


# ---------------------------------------------------------------- periods and ranges

def test_a_period_is_found_in_its_long_form(world):
    assert extract("Check seepage in 2043/2044.", world).periods == ((2043, 2044),)


def test_a_short_form_matches_a_table_of_long_labels_and_a_table_of_short_labels(world):
    found = extract("Contrast 43/44 against 2045/2046.", world)
    assert found.periods == ((2043, 2044), (2045, 2046))
    for table in world.tables:
        assert row_of(table, (2043, 2044)).label in ("2043/2044", "43/44")


def test_row_of_and_row_key_by_period_key(world):
    long, short = world.tables
    assert row_of(long, (2046, 2047)).sheet_row == 7 and row_of(short, (2046, 2047)).label == "46/47"
    assert row_key(short, "45/46") == (2045, 2046) and row_key(long, "2045/2046") == (2045, 2046)
    assert row_of(long, (2063, 2064)) is None


def test_a_period_no_table_holds_is_not_an_entity(world):
    assert extract("Review 2090/2091 alongside 2043/2044.", world).periods == ((2043, 2044),)


def test_a_pair_of_years_that_is_not_consecutive_is_not_a_period(world):
    assert extract("The ratio 2043/2046 and 43/45 mean nothing.", world).periods == ()


def test_repeated_periods_are_listed_once_in_question_order(world):
    found = extract("2044/2045, then 2042/2043, then 44/45 again", world)
    assert found.periods == ((2044, 2045), (2042, 2043))


@pytest.mark.parametrize("text", ["from 2042/2043 to 2045/2046", "2042/2043 through 2045/2046",
                                  "2042/2043 until 2045/2046", "2042/2043 - 2045/2046",
                                  "2042/2043 – 2045/2046", "2042/2043 thru 45/46"])
def test_ranges_are_found(world, text):
    assert extract(f"List figures {text}.", world).ranges == (((2042, 2043), (2045, 2046)),)


def test_two_periods_joined_by_and_are_no_range(world):
    found = extract("Compare 2042/2043 and 2045/2046.", world)
    assert found.ranges == () and len(found.periods) == 2


def test_the_opening_and_closing_record_are_found_with_a_record_noun_near(world):
    assert extract("Show me the earliest row and the latest row.", world).positions == ("first", "last")
    assert extract("Which is the closing record?", world).positions == ("last",)
    assert extract("Is the earliest row complete?", world).positions == ("first",)


def test_first_or_last_without_a_record_noun_is_nothing(world):
    assert extract("Which came first, and what was last in line?", world).positions == ()


def test_a_mention_has_no_previous_flag_the_structure_decides(world):
    assert not hasattr(extract("Is it larger than the previous value in 2043/2044?", world), "previous")


# ---------------------------------------------------------------- columns

def test_a_column_is_named_by_the_words_of_its_header(world):
    found = extract("State active sluices in 2043/2044.", world)
    assert titles(world, found) == ["Active sluices"]


def test_the_best_covering_header_wins_and_a_shared_word_alone_does_not_name_a_second(world):
    found = extract("State intake volume in 2043/2044.", world)
    assert titles(world, found) == ["Intake volume (ML)"]


def test_a_word_both_headers_have_names_both_columns_in_header_order(world):
    found = extract("List the volume in 2043/2044.", world)
    assert titles(world, found) == ["Delivered volume (ML)", "Intake volume (ML)"]


def test_two_columns_are_found_in_the_order_of_the_question(world):
    found = extract("Divide active sluices by intake volume.", world)
    assert titles(world, found) == ["Active sluices", "Intake volume (ML)"]
    assert found.anchors[0][0][0] < found.anchors[1][0][0]


def test_a_unit_word_names_a_column(world):
    assert titles(world, extract("Which term peaked in ML?", world)) == ["Delivered volume (ML)", "Intake volume (ML)"]


def test_quantity_words_alone_name_no_column(world):
    assert extract("What is the percentage change, total and average?", world).columns == ()


def test_a_quantity_word_does_not_pull_in_a_column_that_a_content_word_already_explains(world):
    found = extract("Check the growth of intake.", world)
    assert titles(world, found) == ["Intake volume (ML)"]


def test_a_short_word_alone_does_not_name_a_column(tmp_path):
    loaded = custom(tmp_path, {"K": ("book-one.xlsx", ["Gas use", "Water use"], [[1.0] * 6, [2.0] * 6])})
    assert extract("What is the gas use?", loaded).columns == ()
    assert titles(loaded, extract("What is the water?", loaded)) == ["Water use"]


def test_irregular_forms_map_questions_to_headers(tmp_path):
    loaded = custom(tmp_path, {"K": ("ledger-one.xlsx", ["Items sold", "Items bought"], [[1.0] * 6, [2.0] * 6])})
    assert titles(loaded, extract("How many were sold?", loaded)) == ["Items sold"]
    assert titles(loaded, extract("How many bought it?", loaded)) == ["Items bought"]
    assert titles(loaded, extract("What did the shoppers buy?", loaded)) == ["Items bought"]


def test_plural_questions_match_singular_headers(tmp_path):
    loaded = custom(tmp_path, {"K": ("ledger-one.xlsx", ["Visitor count", "Parking lot"], [[1.0] * 6, [2.0] * 6])})
    assert titles(loaded, extract("How many visitors came, and which parking lots filled?", loaded)) == [
        "Visitor count", "Parking lot"]


# ---------------------------------------------------------------- conditions

@pytest.mark.parametrize("phrase,op", [
    ("strictly above", ">"), ("above", ">"), ("greater than", ">"), ("more than", ">"), ("exceeding", ">"),
    ("strictly greater than", ">"), ("over", ">"), ("at least", ">="), ("not less than", ">="), ("no less than", ">="),
    ("below", "<"), ("less than", "<"), ("under", "<"), ("fewer than", "<"), ("strictly below", "<"),
    ("at most", "<="), ("not more than", "<="), ("no more than", "<="), ("up to", "<=")])
def test_comparison_words_give_the_operator(world, phrase, op):
    found = extract(f"Filter rows with active sluices {phrase} 50.", world)
    assert [(c.op, c.value, c.percent) for c in found.conditions] == [(op, 50.0, False)]
    assert found.conditions[0].column == ref(world, "S_A", "Active sluices")


def test_a_percent_threshold_is_flagged_and_tied_to_the_column_before_it(world):
    found = extract("Seepage fraction strictly above 9% while at least 60 active sluices.", world)
    first, second = found.conditions
    assert (first.op, first.value, first.percent, first.column) == (">", 9.0, True, ref(world, "S_A", "Seepage fraction (%)"))
    assert (second.op, second.value, second.percent, second.column) == (
        ">=", 60.0, False, ref(world, "S_A", "Active sluices"))


@pytest.mark.parametrize("text", ["7 percent", "7 per cent", "7%"])
def test_percent_signs_and_words(world, text):
    found = extract(f"Seepage fraction below {text}.", world)
    assert [(c.value, c.percent) for c in found.conditions] == [(7.0, True)]


def test_thousands_separators_and_decimals_in_thresholds(world):
    found = extract("Active sluices above 1,250.5 and intake volume below 3,000.", world)
    assert [c.value for c in found.conditions] == [1250.5, 3000.0]
    assert [c.column.index for c in found.conditions] == [1, 4]


def test_a_threshold_with_no_column_near_has_none(world):
    found = extract("Which is above 5?", world)
    assert [(c.op, c.value, c.column) for c in found.conditions] == [(">", 5.0, None)]


def test_a_number_without_a_comparison_word_is_no_condition(world):
    assert extract("Does 250 kL in 2043/2044 matter?", world).conditions == ()


# ---------------------------------------------------------------- units, roles, extremes

@pytest.mark.parametrize("text,unit", [("Give it in kL.", "kL"), ("Report into GL please", "GL"),
                                       ("express as MPa", "MPa"), ("in L", "L"), ("show in kPa", "kPa")])
def test_the_output_unit(world, text, unit):
    assert extract(text, world).unit_out == unit


def test_a_unit_in_a_header_phrase_is_no_output_unit(world):
    assert extract("State intake volume ML in 2043/2044.", world).unit_out is None


def test_roles_are_the_file_words_that_belong_to_one_table(world):
    assert extract("How many rows does the canal ledger hold?", world).roles == ("S_A",)
    assert extract("And the lock file?", world).roles == ("S_B",)
    assert extract("The lock and the canal flow files.", world).roles == ("S_A", "S_B")


def test_a_word_shared_by_two_file_names_names_no_role(tmp_path):
    loaded = custom(tmp_path, {"K1": ("north-ledger.xlsx", ["A one", "B one"], [[1.0] * 6, [2.0] * 6]),
                               "K2": ("south-ledger.xlsx", ["A two", "B two"], [[1.0] * 6, [2.0] * 6])})
    assert extract("Which ledger is longer?", loaded).roles == ()
    assert extract("Which north ledger is longer?", loaded).roles == ("K1",)


def test_extreme_cues_and_the_words_a_column_uses(tmp_path):
    loaded = custom(tmp_path, {"K": ("book-one.xlsx", ["Maximum head (kPa)", "Fee paid"], [[1.0] * 6, [2.0] * 6])})
    assert extract("Which period had the largest maximum head?", loaded).extremes == ("max",)
    assert extract("What was the maximum head in kPa?", loaded).extremes == ()
    assert extract("What was the lowest fee paid?", loaded).extremes == ("min",)
    assert extract("What was the highest and the lowest fee?", loaded).extremes == ("max", "min")


def test_at_least_is_not_a_lowest_cue(world):
    assert extract("Active sluices at least 50?", world).extremes == ()


# ---------------------------------------------------------------- inheritance

def test_a_part_without_entities_takes_those_of_the_whole_question(world):
    whole = extract("For 2043/2044, compute intake volume per active sluice. Is that a typical benchmark?", world)
    part = extract("Is that a typical benchmark?", world)
    assert part.empty() and not inherit(part, whole).empty()
    taken = inherit(part, whole)
    assert taken.periods == whole.periods and taken.columns == whole.columns


def test_a_part_keeps_its_own_columns_and_takes_the_missing_periods(world):
    whole = extract("From 2042/2043 through 2044/2045, list intake volume. And seepage fraction?", world)
    part = extract("And seepage fraction?", world)
    taken = inherit(part, whole)
    assert taken.columns == part.columns and taken.ranges == whole.ranges and taken.periods == whole.periods


def test_a_part_with_its_own_period_takes_no_range_from_the_whole(world):
    whole = extract("From 2042/2043 through 2044/2045 and later 2046/2047, list intake volume.", world)
    part = extract("And in 2046/2047?", world)
    taken = inherit(part, whole)
    assert taken.periods == ((2046, 2047),) and taken.ranges == ()


def test_empty_mentions():
    assert Mentions().empty()


# ---------------------------------------------------------------- the output unit is a unit of the headers

def unit_world(tmp_path):
    return custom(tmp_path, {"K": ("ledger-one.xlsx", ["Mass (kg)", "Pump rating (kW)"], [[1.0] * 6, [2.0] * 6])})


@pytest.mark.parametrize("text,unit", [("Give the mass in g.", "g"), ("Show it in kg", "kg"),
                                       ("Express the rating as MW", "MW"), ("Give it in crates", None),
                                       ("Compare it in March", None), ("Use the mass (kg) = 3", None),
                                       ("Show it in kVA", None), ("Show it in lb", None)])
def test_the_output_unit_is_a_token_with_the_base_of_a_unit_in_the_headers(tmp_path, text, unit):
    assert extract(text, unit_world(tmp_path)).unit_out == unit


# ---------------------------------------------------------------- plain calendar years

def years_world(tmp_path):
    clear_cache()
    rows = [[str(year), float(n), 1.0] for n, year in enumerate(range(2031, 2038))]
    data, found = sf.data_folder(tmp_path, {"K": ("yearly-ledger.xlsx", sf.simple_book(["Year", "Stock", "Fee"], rows))})
    return load(found, data, sf.readers())


def test_plain_years_are_periods_and_a_pair_is_not_one_in_a_table_of_years(tmp_path):
    loaded = years_world(tmp_path)
    found = extract("What was the stock in 2033?", loaded)
    assert found.periods == ((2033, 2033),) and titles(loaded, found) == ["Stock"]
    assert extract("What was the stock in 2033/2034?", loaded).periods == ()


def test_a_range_of_plain_years_joined_by_a_word_or_a_dash(tmp_path):
    loaded = years_world(tmp_path)
    assert extract("Stock from 2032 to 2035.", loaded).ranges == (((2032, 2032), (2035, 2035)),)
    assert extract("Stock 2032-2035.", loaded).ranges == (((2032, 2032), (2035, 2035)),)
    assert extract("Stock in 2031 and 2040.", loaded).periods == ((2031, 2031),)


def test_a_header_word_in_the_shape_of_a_unit_symbol_names_its_column(tmp_path):
    loaded = custom(tmp_path, {"K": ("ledger-one.xlsx", ["Peak kVA", "Fee paid"], [[1.0] * 6, [2.0] * 6])})
    assert titles(loaded, extract("What was the kVA in 2053/2054?", loaded)) == ["Peak kVA"]
    assert titles(loaded, extract("What was the Net in 2053/2054?", loaded)) == []


# ---------------------------------------------------------------- related words and the exact limits

@pytest.mark.parametrize("a,b,expected", [
    ("purchas", "purchasing", True), ("distribut", "distribution", True), ("grow", "growing", False),
    ("sale", "sell", True), ("loss", "lose", True), ("writ", "write", True), ("mak", "make", True),
    ("load", "lead", False), ("peak", "pack", False), ("sale", "sales", False),
    ("report", "report", True), ("abcde", "abcdef", True), ("abcd", "abcdef", False)])
def test_related_stems_are_equal_or_a_prefix_of_at_least_five_letters(a, b, expected):
    assert related(a, b) is expected and related(b, a) is expected


def test_irregular_verb_root_and_cognate_noun_match_the_same_column(tmp_path):
    loaded = custom(tmp_path, {"K": ("ledger-one.xlsx", ["Timber sold (m3)", "Fee paid"], [[1.0] * 6, [2.0] * 6])})
    assert titles(loaded, extract("Record total sales for 2053/2054.", loaded)) == ["Timber sold (m3)"]
    assert "sale" not in _IRREGULAR


def test_a_question_word_names_a_header_word_it_is_a_long_prefix_of(tmp_path):
    loaded = custom(tmp_path, {"K": ("ledger-one.xlsx", ["Distribution cost", "Fee paid"], [[1.0] * 6, [2.0] * 6])})
    assert titles(loaded, extract("What was distributed in 2053/2054?", loaded)) == ["Distribution cost"]
    assert titles(loaded, extract("What was dist in 2053/2054?", loaded)) == []


def test_the_derived_words_growth_and_percentage_meet_their_roots_by_suffix_not_by_table():
    assert stem("growth") == stem("grow") == "grow" and stem("percentage") == stem("percent") == "percent"
    assert "growth" not in _IRREGULAR and "percentage" not in _IRREGULAR and "lose" not in _IRREGULAR


def test_the_limits_of_the_columns_module_have_their_exact_values():
    assert (_WORDS_SIZE, _MIN_WORD, _NEAR_WORDS, MIN_RELATED) == (8, 4, 2, 5)
