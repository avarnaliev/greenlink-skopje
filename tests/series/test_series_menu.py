import pytest

import series.seriesfixtures as sf
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.series.menu import (KINDS, MAX_KINDS, MAX_LABELS, _SIGN_REACH, facts_of_kind, interpretive, scene_of,
                                      sure_kinds_of)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return sf.loaded(tmp_path_factory.mktemp("menu"))


def kinds(world, text, question=None):
    return sure_kinds_of(world[0], question or text, text)


def facts(world, kind, text, question=None, limit=8):
    loaded, _, found = world
    return facts_of_kind(loaded, [sf.guide_of(found["S_G"])], sf.GUIDE_LINES, question or text, kind, text, limit)


def sentences(world, kind, text, **options):
    return [fact.sentence for fact in facts(world, kind, text, **options)]


def first(world, kind, text, **options):
    return sentences(world, kind, text, **options)[0]


def test_the_menu_has_six_kinds_with_unique_ids_and_plain_descriptions():
    assert [kind.id for kind in KINDS] == ["values", "changes", "ratios", "select", "catalogue", "doc"]
    assert all(kind.description.endswith(".") for kind in KINDS) and MAX_KINDS == 5 == len(KINDS) - 1


def test_an_unknown_kind_has_no_facts(world):
    assert facts(world, "nonsense", "State intake volume in 2043/2044.") == []


def test_the_limit_cuts_the_facts(world):
    text = "List active sluices across 2041/2042 through 2046/2047."
    assert len(facts(world, "values", text, limit=8)) == 6
    assert len(facts(world, "values", text, limit=2)) == 2 and facts(world, "values", text, limit=0) == []


# ---------------------------------------------------------------- values

def test_values_of_a_column_at_a_period(world):
    text = "State active sluices in 2043/2044."
    assert kinds(world, text) == ["values"]
    assert first(world, "values", text) == "In the canal flow ledger file, Active sluices for 2043/2044 is 50."


def test_values_of_a_percent_column_are_shown_as_percent_and_a_blank_as_blank(world):
    assert first(world, "values", "Report pump efficiency during 2044/2045.").endswith(
        "Pump efficiency for 2044/2045 is 85.00% (stored as 0.85).")
    blank = "Inspect blank pump efficiency entries in 2041/2042."
    assert kinds(world, blank) == ["values"]
    assert first(world, "values", blank) == "In the canal flow ledger file, Pump efficiency is blank for 2041/2042."


def test_values_over_a_range_cover_both_of_its_end_periods(world):
    text = "Show active sluices for 2046/2047 through 2047/2048."
    assert kinds(world, text) == ["values"]
    assert [s.split(" is ")[-1] for s in sentences(world, "values", text)] == ["64.", "66."]
    wide = sentences(world, "values", "Active sluices from 2041/2042 to 2043/2044, values.")
    assert [s.split(" is ")[-1] for s in wide][0] == "40." and len(wide) == 3 and wide[-1].endswith("50.")


def test_values_of_the_opening_and_closing_record(world):
    text = "Extract active sluices at the first record and at the last record of the canal flow ledger."
    found = sentences(world, "values", text)
    assert found == ["In the canal flow ledger file, Active sluices for 2041/2042 is 40.",
                     "In the canal flow ledger file, Active sluices for 2047/2048 is 66."]


def test_coverage_counts_labels_and_declared_size(world):
    text = "Count the populated rows of the canal flow ledger and show its earliest and latest labels."
    assert kinds(world, text) == ["values"]
    found = sentences(world, "values", text)
    assert found[0] == ("In the canal flow ledger file, 7 of 7 labelled rows hold at least one value, from 2041/2042 "
                        "(row 2) to 2047/2048 (row 8); the data end at row 8 while the declared dimension A1:H11 "
                        "reaches row 11 and the sheet holds rows up to 11.")
    assert found[1:4] == [
        "In the canal flow ledger file the 7 rows carry the labels 2041/2042, 2042/2043, 2043/2044, 2044/2045, "
        "2045/2046, 2046/2047, 2047/2048.",
        "In the canal flow ledger file the value columns are titled: Active sluices (column B); Delivered volume (ML) "
        "(column C); Seepage fraction (%) (column D); Intake volume (ML) (column E); Annual growth (%) (column F); "
        "Pump efficiency (column G); Turbine head (column H).",
        "In the canal flow ledger file, blank cells among the 7 labelled rows, by column: Pump efficiency: 1.",
    ]


def test_coverage_of_the_file_that_the_words_name_comes_first(world):
    text = "Count rows stored in the lock passages file."
    assert kinds(world, text) == ["values"]
    assert first(world, "values", text).startswith("In the lock passages file, 6 of 6 labelled rows")


def test_a_growth_column_tied_to_the_named_column_by_the_dictionary_comes_first_for_a_growth_question(world):
    text = "Report published growth of intake volume in 2044/2045."
    assert first(world, "values", text) == (
        "In the canal flow ledger file, Annual growth (%) for 2044/2045 is 21.00% (stored as 0.21).")


# ---------------------------------------------------------------- changes

def test_changes_between_two_periods_of_a_column(world):
    text = "Track intake volume change from 2042/2043 to 2044/2045."
    assert kinds(world, text) == ["changes"]
    assert first(world, "changes", text) == (
        "In the canal flow ledger file, Intake volume (ML) went from 220 (2042/2043) to 242 (2044/2045): "
        "rose, +22, +10.00% relative to 2042/2043.")


def test_changes_for_two_columns_use_percentage_points_for_shares(world):
    text = "Contrast 2041/2042 against 2043/2044 for active sluices and seepage fraction."
    assert kinds(world, text) == ["changes"]
    found = facts(world, "changes", text)
    assert found[0].sentence == (
        "In the canal flow ledger file, from 2041/2042 to 2043/2044: Active sluices rose (+10, +25.00%); "
        "Seepage fraction (%) rose (+2.00 percentage points, +20.00%)."
    )
    assert found[0].keys == ("25.00", "2.00")
    assert found[1].sentence.endswith("rose, +10, +25.00% relative to 2041/2042.")
    assert found[2].sentence == (
        "In the canal flow ledger file, Seepage fraction (%) went from 10.00% (2041/2042) to 12.00% "
        "(2043/2044): rose, +2.00 percentage points, +20.00% relative to 2041/2042."
    )


def test_changes_are_taken_from_the_earlier_period_whatever_the_order_written(world):
    text = "Measure active sluices growth in 2044/2045 relative to 2042/2043."
    assert first(world, "changes", text).startswith(
        "In the canal flow ledger file, Active sluices went from 44 (2042/2043) to 60 (2044/2045)")


def test_changes_between_the_opening_and_closing_record(world):
    text = "Measure the change in active sluices between the opening row and the closing row."
    assert kinds(world, text) == ["changes"]
    assert first(world, "changes", text).startswith("In the canal flow ledger file, Active sluices went from 40 "
                                                    "(2041/2042) to 66 (2047/2048)")


def test_a_single_period_with_a_previous_word_changes_from_the_period_before(world):
    text = "Did active sluices move in 2043/2044?"
    assert kinds(world, text)[0] == "changes"
    assert first(world, "changes", text).startswith(
        "In the canal flow ledger file, Active sluices went from 44 (2042/2043) to 50 (2043/2044): rose, +6")


def test_the_first_record_has_no_period_before_it(world):
    text = "Verify whether intake growth in 2041/2042 has a prior year entry."
    found = sentences(world, "changes", text)
    assert found == [
        "In the canal flow ledger file, Annual growth (%) for 2041/2042 is 5.00% (stored as 0.05).",
        "In the canal flow ledger file, Intake volume (ML) for 2041/2042 is 200.",
        "In the canal flow ledger file the sheet has no record of 2040/2041, the period before 2041/2042 (the first "
        "record is 2041/2042), so 2041/2042 has nothing before it to compare with."]
    assert facts(world, "changes", text)[-1].refs == (RowRef("S_A", 2, ""),)
    assert facts(world, "changes", text)[0].refs == (RowRef("S_A", 2, "F"),)


def test_a_range_with_no_change_word_is_a_question_of_values_not_changes(world):
    assert "changes" not in kinds(world, "List active sluices from 2041/2042 through 2043/2044.")
    assert kinds(world, "Track active sluices change from 2041/2042 through 2043/2044.")[0] == "changes"


# ---------------------------------------------------------------- ratios

def test_a_ratio_of_two_columns_in_one_period(world):
    text = "Compute delivered volume per active sluice in 2044/2045."
    assert kinds(world, text) == ["ratios"]
    assert "the first divided by the second is 3.63" in first(world, "ratios", text)


def test_a_ratio_as_a_percentage_names_the_numerator_before_the_joining_words(world):
    text = "Write active sluices divided by intake volume for 2042/2043 as a percentage."
    assert "20.00%" in first(world, "ratios", text)
    swapped = "Write intake volume divided by active sluices for 2042/2043 as a percentage."
    assert "500.00%" in first(world, "ratios", swapped)


def test_a_ratio_between_two_files_matches_the_period_by_its_key(world):
    text = "Calculate delivered volume per vessel transits in 2043/2044."
    found = first(world, "ratios", text)
    assert "(in the canal flow ledger file, 2043/2044)" in found and "(in the lock passages file, 43/44)" in found
    assert "8.00" in found


def test_a_product_of_two_columns(world):
    text = "Multiply intake volume by pump efficiency for 2046/2047."
    assert kinds(world, text) == ["ratios"]
    assert first(world, "ratios", text) == (
        "In the canal flow ledger file, for 2046/2047, Intake volume (ML) (300) multiplied by Pump efficiency "
        "(stored as 0.95) is 285.00 (the product of the column in ML and the fraction; no unit is stated for the "
        "result).")


def test_a_product_takes_the_unit_the_part_writes_after_in_when_it_is_a_unit_of_the_files(world):
    worded = "Multiply intake volume by pump efficiency for 2046/2047, expressed in kPa."
    assert first(world, "ratios", worded).endswith("is 285.00 kPa.")
    other = "Multiply intake volume by pump efficiency for 2044/2045, expressed in kL."
    assert first(world, "ratios", other).endswith("is 205.70 kL.")


def test_a_product_ignores_a_unit_that_is_none_of_the_files_and_a_symbol_with_a_unit_in_brackets(world):
    unknown = "Multiply intake volume by pump efficiency for 2046/2047, in crates."
    assert first(world, "ratios", unknown).endswith("no unit is stated for the result).")
    symbol = "Evaluate Q(kPa) = intake volume times pump efficiency for 2046/2047."
    assert first(world, "ratios", symbol).endswith("no unit is stated for the result).")


def test_a_product_from_a_formula_with_a_multiplication_sign(world):
    text = "Evaluate intake volume × pump efficiency for 2043/2044."
    assert kinds(world, text)[0] == "ratios"
    assert first(world, "ratios", text).endswith("is 164.00 (the product of the column in ML and the fraction; "
                                                 "no unit is stated for the result).")


def test_a_multiplication_sign_with_a_plain_number_before_it_is_no_product(world):
    text = "Verify seepage fraction in 2043/2044 using 100×(intake−delivered)/intake."
    assert "gap is" in first(world, "ratios", text)
    assert "multiplied" not in " ".join(sentences(world, "ratios", text))


def test_the_gap_between_two_columns_with_the_same_unit(world):
    text = "Find the shortfall between intake volume and delivered volume in 2043/2044, reported in kL."
    assert kinds(world, text)[0] == "ratios"
    assert first(world, "ratios", text) == (
        "In the canal flow ledger file, for 2043/2044, Intake volume (ML) is 200000.00 kL and Delivered volume (ML) "
        "is 176000.00 kL: the gap is 24000.00 kL, 12.00% of Intake volume (ML).")


def test_the_gap_by_a_difference_word_without_the_output_unit(world):
    text = "Compute the difference between intake volume and delivered volume in 2045/2046."
    assert "the gap is 10.00 ML, 4.76% of Intake volume (ML)" in first(world, "ratios", text)


def test_two_columns_of_one_unit_in_one_period_with_no_word_give_gap_and_ratio(world):
    text = "Inspect intake volume and delivered volume in 2045/2046."
    found = sentences(world, "ratios", text)
    assert found == [
        "In the canal flow ledger file, for 2045/2046, Intake volume (ML) is 210.00 ML and Delivered volume (ML) "
        "is 200.00 ML: the gap is 10.00 ML, 4.76% of Intake volume (ML).",
        "Intake volume (ML) (in the canal flow ledger file, 2045/2046) is 210 and Delivered volume (ML) (in the "
        "canal flow ledger file, 2045/2046) is 200, so the first divided by the second is 1.05."]


def test_the_pooled_share_over_a_range_against_the_mean_of_the_shares(world):
    text = "Aggregate intake volume, delivered volume, and seepage fraction across 2042/2043 to 2046/2047."
    assert kinds(world, text)[0] == "ratios"
    found = first(world, "ratios", text)
    assert "pooled share of 11.96% of Intake volume (ML)" in found and "11.35%" in found


def test_the_pooled_share_for_a_second_part_takes_the_range_and_columns_of_the_question(world):
    question = ("Aggregate intake volume and delivered volume across 2041/2042 to 2043/2044 for seepage fraction. "
                "Contrast that aggregate with the mean of the per-term seepage fractions.")
    part = "Contrast that aggregate with the mean of the per-term seepage fractions."
    assert kinds(world, part, question)[0] == "ratios"
    found = first(world, "ratios", part, question=question)
    assert "over 3 periods (2041/2042 to 2043/2044)" in found and "pooled share of 10.65%" in found and "is 10.67%" in found


# ---------------------------------------------------------------- select

def test_the_period_with_the_highest_value_in_an_output_unit(world):
    text = "Identify the fiscal term with the highest delivered volume, converted into kL."
    assert kinds(world, text) == ["select"]
    assert first(world, "select", text) == (
        "In the canal flow ledger file, the highest Delivered volume (ML) is 320000.00 kL, in 2047/2048; "
        "7 periods have a value.")


def test_the_lowest_value_of_a_column_in_the_other_file(world):
    text = "Find the cycle with the smallest vessel transits."
    assert kinds(world, text) == ["select"]
    assert first(world, "select", text) == (
        "In the lock passages file, the lowest Vessel transits is 20, in 42/43; 6 periods have a value.")


def test_a_column_that_names_itself_maximum_is_no_extreme_cue(tmp_path):
    sf.clear_cache()
    rows = [[f"{y}/{y + 1}", float(10 * (y - 2050)), 1.0] for y in range(2051, 2057)]
    data, found = sf.data_folder(tmp_path, {"K": ("depot-ledger.xlsx", sf.simple_book(
        ["Period", "Maximum head (kPa)", "Fee paid"], rows))})
    loaded = sf.load(found, data, sf.readers())
    plain = "State maximum head in 2053/2054."
    assert sure_kinds_of(loaded, plain, plain) == ["values"]
    assert facts_of_kind(loaded, [], [], plain, "values", plain, 8)[0].sentence.endswith("is 30.")
    biggest = "Find the period with the largest maximum head."
    assert sure_kinds_of(loaded, biggest, biggest) == ["select"]
    assert "the highest Maximum head (kPa) is 60, in 2056/2057" in facts_of_kind(
        loaded, [], [], biggest, "select", biggest, 8)[0].sentence


@pytest.mark.parametrize("phrase,count,labels", [
    ("strictly above 60", 3, "2045/2046, 2046/2047, 2047/2048"),
    ("at least 60", 4, "2044/2045, 2045/2046, 2046/2047, 2047/2048"),
    ("below 50", 2, "2041/2042, 2042/2043"),
    ("at most 50", 3, "2041/2042, 2042/2043, 2043/2044")])
def test_thresholds_on_a_count_column_keep_the_boundary_value_exactly(world, phrase, count, labels):
    text = f"Filter rows with active sluices {phrase}."
    assert kinds(world, text) == ["select"]
    found = first(world, "select", text)
    assert found.startswith(f"In the canal flow ledger file, {count} of 7 periods qualify")
    assert labels in found


@pytest.mark.parametrize("phrase,count", [("strictly above 10%", 2), ("at least 10%", 5), ("below 10%", 2),
                                          ("at most 10%", 5)])
def test_percent_thresholds_are_fractions_against_a_percent_column(world, phrase, count):
    text = f"Filter rows where seepage fraction is {phrase}."
    assert first(world, "select", text).startswith(f"In the canal flow ledger file, {count} of 7 periods qualify")


def test_two_conditions_are_one_screen(world):
    text = "Screen terms meeting both seepage fraction above 10% and active sluices at least 60."
    assert kinds(world, text) == ["select"]
    assert first(world, "select", text) == (
        "In the canal flow ledger file, 1 of 7 periods qualify (Seepage fraction (%) > 10.00% and Active "
        "sluices >= 60): 2046/2047. 7 periods were tested; 0 have a blank in a tested column and cannot "
        "qualify.")


# ---------------------------------------------------------------- catalogue and doc

def test_catalogue_lists_resources_and_whether_they_were_supplied(world):
    text = "List every resource recorded in the catalogue."
    assert kinds(world, text) == ["catalogue"]
    found = sentences(world, "catalogue", text)
    assert found == [
        "Catalogue notes: Rebates apply only when a depot stores at most 250 kL per week.",
        "Catalogue resource Canal flow ledger (XLSX). Its description starts: Annual canal flow measurements. A "
        "matching file was provided: canal-flow-ledger.xlsx.",
        "Catalogue resource Lock passages (XLSX). Its description starts: Vessel counts at the canal lock. A matching "
        "file was provided: lock-passages.xlsx.",
        "Catalogue resource Dredging invoices (XLSX). Its description starts: Contractor charges per cubic metre "
        "dredged. No matching file was provided.",
        "Catalogue resource Hydrology handbook (PDF). Its description starts: Gauge calibration manual. No matching "
        "file was provided."]


def test_a_yes_no_question_about_supply_asks_the_catalogue_and_the_documents(world):
    text = "Were dredging invoices supplied?"
    assert kinds(world, text) == ["catalogue", "doc"]
    assert "Dredging invoices" in first(world, "catalogue", text)


def test_the_dictionary_entry_of_a_named_column(world):
    text = "Quote the dictionary definition of pump efficiency."
    assert kinds(world, text)[0] == "doc"
    assert first(world, "doc", text).startswith("From the dictionary entry of Pump efficiency:")
    assert facts(world, "doc", text)[0].refs == (RowRef("S_D", 1, ""),)


def test_a_column_without_a_dictionary_entry_is_said_to_be_titled_and_without_entry(world):
    text = "Describe the vessel transits column."
    found = first(world, "doc", text)
    assert found == ("In the lock passages file, column B is titled Vessel transits; the data dictionary has no "
                     "entry for it.")


def test_a_threshold_rule_of_the_catalogue_is_applied_to_the_numbers_of_the_part(world):
    text = "Check depot storage of 250 kL per week and 251 kL per week under the rebate note."
    assert kinds(world, text)[0] == "doc"
    found = sentences(world, "doc", text)
    assert found[0] == (
        "250 kL per week: meets the condition 'at most 250 kL per week' quoted from the catalogue notes.")
    assert found[1] == (
        "251 kL per week: does not meet the condition 'at most 250 kL per week' quoted from the catalogue notes.")


def test_guide_sentences_are_places_in_the_guide(world):
    text = "Where does the guide say seepage is logged?"
    found = facts(world, "doc", text)
    assert found[0].sentence == "From the guide: Seepage is logged at the main weir."
    assert found[0].refs == (RowRef("S_G", 2, ""),)


def test_a_catalogue_fact_names_its_field(world):
    found = facts(world, "catalogue", "List every resource recorded in the catalogue.")
    fields = {fact.name: fact.refs[0].field for fact in found}
    assert fields["catalogue resource Lock passages"] == "resources/1" and fields["catalogue notes"] == "notes"


# ---------------------------------------------------------------- interpretation and inheritance

@pytest.mark.parametrize("text,expected", [
    ("May we describe that as canal benchmark?", True), ("Is it zero, and does that matter?", True),
    ("Active sluices went up. Was intake unchanged?", True), ("Why is that blank?", True),
    ("Please explain the gap.", True), ("What is intake, and should we trust it?", True),
    ("What is active sluices in 2043/2044?", False), ("How many rows are populated?", False),
    ("Which period saw the most active sluices?", False), ("Give the total and the mean.", False)])
def test_interpretation_by_grammar(text, expected):
    assert interpretive(text) is expected


def test_an_interpretive_part_gets_the_computed_kinds_first_and_the_documents_after(world):
    text = "Did intake volume stay flat in 2043/2044 compared with 2042/2043?"
    found = kinds(world, text)
    assert found == ["changes", "doc", "catalogue"] and len(found) <= MAX_KINDS


def test_an_interpretive_followup_without_entities_gets_its_own_document_facts_not_part_one_calculation(world):
    question = "Compute delivered volume per active sluice in 2043/2044. Could that represent channel capacity?"
    part = "Could that represent channel capacity?"
    assert kinds(world, part, question) == ["doc", "catalogue"]
    assert scene_of(world[0], question, part).mentions.columns == scene_of(world[0], question, question).mentions.columns
    calc_q = "Compute delivered volume per active sluice in 2043/2044. Express that ratio as a percentage?"
    calc_part = "Express that ratio as a percentage?"
    assert kinds(world, calc_part, calc_q)[0] == "ratios"
    assert "352.00%" in first(world, "ratios", calc_part, question=calc_q)


def test_single_period_compare_without_change_word_gives_gap_and_values_not_prior_change(world):
    text = "For 2043/2044, compare the reported seepage fraction with 100*(intake-delivered)/intake."
    assert kinds(world, text) == ["ratios", "values"]
    assert "gap is" in first(world, "ratios", text)
    assert "Seepage fraction (%) for 2043/2044 is 12.00%" in first(world, "values", text)


def test_a_part_that_names_nothing_and_asks_nothing_has_no_sure_kind(world):
    assert kinds(world, "Tell me more.") == []


def test_the_scene_of_a_part_is_its_mentions_over_the_whole(world):
    scene = scene_of(world[0], "Report intake volume for 2043/2044. Also turbine head?", "Also turbine head?")
    assert scene.mentions.periods == ((2043, 2044),) and scene.whole.periods == ((2043, 2044),)


# ---------------------------------------------------------------- values with no named column

def test_a_period_with_no_named_column_gives_row_summaries_and_document_sentences_not_arbitrary_values(world):
    text = "Does 2047/2048 cover a full calendar year?"
    assert kinds(world, text)[0] == "values"
    found = sentences(world, "values", text)
    assert found[:2] == [
        "In the canal flow ledger file, the label 2047/2048 is on sheet row 8, the last of 7 labelled rows, and 7 of 7 "
        "columns hold a value there; its start year is 2047 and its end year is 2048.",
        "In the lock passages file, the label 47/48 is on sheet row 7, the last of 6 labelled rows, and 1 of 1 columns "
        "hold a value there; its start year is 2047 and its end year is 2048."]


def test_the_final_record_with_no_named_column_is_summarised_by_position(world):
    text = "Does the latest row of the sheet span one calendar year?"
    found = sentences(world, "values", text)
    assert found[0].startswith("In the canal flow ledger file, the label 2047/2048 is on sheet row 8, the last of 7 ")


def test_the_first_record_with_no_column_says_it_is_the_first_and_how_many_columns_hold_a_value(world):
    found = first(world, "values", "Does the first record begin a calendar year?")
    assert "the label 2041/2042 is on sheet row 2, the first of 7 labelled rows, and 6 of 7 columns hold a value" in found


def test_the_sentences_that_mention_the_label_come_with_its_row_summary_and_no_month_claim_is_made(tmp_path):
    sf.clear_cache()
    rows = [[f"{y}/{y + 1}", float(y), 1.0] for y in range(2051, 2057)]
    data, found = sf.data_folder(tmp_path, {"K": ("depot-ledger.xlsx", sf.simple_book(
        ["Period", "Head (kPa)", "Fee paid"], rows))})
    loaded = sf.load(found, data, sf.readers())
    text = "Does 2056/2057 match a calendar year?"
    said = ["The figures are read at the end of the working day.", "The label 2056/2057 runs from July to June."]
    got = [f.sentence for f in facts_of_kind(loaded, [], said, text, "values", text, 8)]
    assert got == [
        "In the depot ledger file, the label 2056/2057 is on sheet row 7, the last of 6 labelled rows, and 2 of 2 "
        "columns hold a value there; its start year is 2056 and its end year is 2057.",
        "From the guide: The label 2056/2057 runs from July to June."]
    assert not any("month" in sentence for sentence in got[:1])


# ---------------------------------------------------------------- no redundant values

def test_values_are_dropped_when_the_changes_already_state_the_named_columns_and_periods(world):
    text = "Track active sluices change from 2041/2042 to 2044/2045."
    assert kinds(world, text) == ["changes"]


def test_values_stay_for_a_column_the_computed_kind_does_not_cover(world):
    text = "Track active sluices rise from 2041/2042 to 2044/2045, and state turbine head for 2043/2044."
    assert kinds(world, text)[:2] == ["changes", "values"]
    assert sentences(world, "values", text) == [
        "In the canal flow ledger file, Active sluices for 2043/2044 is 50.",
        "In the canal flow ledger file, Turbine head for 2043/2044 is 60 kPa."]


def test_values_stay_for_a_period_between_the_ends_of_a_change(world):
    text = "Track active sluices change from 2041/2042 to 2043/2044, and state 2042/2043."
    assert kinds(world, text)[:2] == ["changes", "values"]
    assert sentences(world, "values", text) == ["In the canal flow ledger file, Active sluices for 2042/2043 is 44."]


def test_the_ratio_states_both_values_so_no_values_kind_is_added_for_those_columns(world):
    assert kinds(world, "Compute delivered volume per active sluice in 2044/2045.") == ["ratios"]


# ---------------------------------------------------------------- the missing previous period

def test_a_change_with_one_period_and_no_previous_row_gives_the_stored_value_first(world):
    text = "State the change in active sluices for 2041/2042 against the prior term."
    found = sentences(world, "changes", text)
    assert found[0] == "In the canal flow ledger file, Active sluices for 2041/2042 is 40."
    assert found[1].startswith("In the canal flow ledger file the sheet has no record of 2040/2041, the period before 2041/2042")
    assert len(found) == 2


def test_the_stored_value_of_a_growth_column_comes_before_the_no_record_fact(world):
    text = "State intake growth for 2041/2042 against the prior term."
    found = sentences(world, "changes", text)
    assert found[0] == "In the canal flow ledger file, Annual growth (%) for 2041/2042 is 5.00% (stored as 0.05)."
    assert "has no record of 2040/2041, the period before 2041/2042" in found[-1]


# ---------------------------------------------------------------- catalogue facts for a question about files

def test_a_question_about_supplied_inputs_lists_the_unsupplied_resources_first(world):
    text = "Audit which listed inputs were supplied as files."
    assert "catalogue" in kinds(world, text)
    found = sentences(world, "catalogue", text)
    assert found[0].startswith("Catalogue resource Dredging invoices (XLSX).")
    assert found[0].endswith("No matching file was provided.")
    assert found[1].startswith("Catalogue resource Hydrology handbook (PDF).")
    assert found[2].startswith("Catalogue notes:")


def test_file_words_keep_two_catalogue_facts_when_computed_facts_are_there_too(world):
    text = "Track active sluices change from 2041/2042 to 2044/2045, and check if any input file is missing."
    assert "changes" in kinds(world, text) and "catalogue" in kinds(world, text)
    found = facts(world, "catalogue", text)
    assert len(found) == 2 and found[0].sentence.startswith("Catalogue resource Dredging invoices")
    assert found[0].sentence.endswith("No matching file was provided.")
    plain = "Track active sluices change from 2041/2042 to 2044/2045, and summarize the catalogue."
    assert len(facts(world, "catalogue", plain)) == 1


# ---------------------------------------------------------------- limits and distances

def long_world(tmp_path, titles=("Motor output", "Cable length")):
    sf.clear_cache()
    rows = [[f"{y}/{y + 1}", float(y - 2000), 2.0] for y in range(2051, 2060)]
    data, found = sf.data_folder(tmp_path, {"K": ("depot-ledger.xlsx", sf.simple_book(["Period", *titles], rows))})
    return sf.load(found, data, sf.readers())


@pytest.mark.parametrize("last,count", [("2053/2054", 3), ("2055/2056", 5), ("2056/2057", 6), ("2057/2058", 6)])
def test_a_range_gives_at_most_max_labels_values_and_keeps_the_first_labels(tmp_path, last, count):
    loaded = long_world(tmp_path)
    text = f"List the motor output from 2051/2052 through {last}."
    found = facts_of_kind(loaded, [], [], text, "values", text, 8)
    assert [f.sentence.split(" for ")[1].split(" ")[0] for f in found] == [
        f"{y}/{y + 1}" for y in range(2051, 2051 + count)]
    assert count <= MAX_LABELS


@pytest.mark.parametrize("gap,expected", [(_SIGN_REACH, True), (_SIGN_REACH + 1, False)])
def test_a_multiplication_sign_counts_only_within_the_reach_of_its_column(tmp_path, gap, expected):
    loaded = long_world(tmp_path)
    text = f"For 2053/2054 find Motor output{' ' * gap}\u00d7 Cable length."
    assert ("ratios" in sure_kinds_of(loaded, text, text)) is expected
    text = f"For 2053/2054 find Motor output \u00d7{' ' * gap}Cable length."
    assert ("ratios" in sure_kinds_of(loaded, text, text)) is expected


# ---------------------------------------------------------------- rule-like parts and repeated columns

def test_a_number_with_any_unit_that_a_quoted_rule_can_match_asks_for_the_documents(world):
    assert kinds(world, "A depot stored 240 kL.") == ["doc"]
    assert kinds(world, "A depot stored 240 crates.") == []


def test_a_column_named_by_the_part_and_again_by_the_question_is_not_two_columns(world):
    text = "Combine intake volume and seepage fraction across 2042/2043 to 2046/2047."
    assert not any("pooled share" in s for s in sentences(world, "ratios", text))


def test_the_exact_limits_of_the_menu_module():
    assert (MAX_KINDS, MAX_LABELS, _SIGN_REACH) == (5, 6, 24)


def test_the_label_column_heading_decides_which_document_sentences_come_with_a_row_summary(tmp_path):
    sf.clear_cache()
    rows = [[f"{y}/{y + 1}", float(y), 1.0] for y in range(2051, 2057)]
    said = ["Each season is one row.", "Nothing else is written here."]
    text = "Does 2056/2057 span a calendar year?"
    got = {}
    for heading in ("Season", "Interval"):
        folder = tmp_path / heading
        folder.mkdir()
        data, found = sf.data_folder(folder, {"K": ("depot-ledger.xlsx", sf.simple_book(
            [heading, "Load sold", "Fee paid"], rows))})
        loaded = sf.load(found, data, sf.readers())
        got[heading] = [f.sentence for f in facts_of_kind(loaded, [], said, text, "values", text, 8)][1:]
    assert got == {"Season": ["From the guide: Each season is one row."], "Interval": []}


# ---------------------------------------------------------------- percent/absolute ratio guard and range mean (A3/A4)

def test_ratio_never_divides_a_percent_column_by_an_absolute_column(world):
    text = "Report seepage fraction divided by active sluices in 2044/2045."
    assert "ratios" not in kinds(world, text)
    assert sentences(world, "ratios", text) == []


def test_range_average_asks_for_mean_not_change(world):
    text = "Give the simple average of seepage fraction across 2042/2043 to 2045/2046."
    assert kinds(world, text) == ["ratios", "values"]
    assert "simple mean of Seepage fraction (%)" in first(world, "ratios", text)
    assert "9.19%" in first(world, "ratios", text)


def test_change_question_with_average_in_column_title_stays_change(world):
    text = "Track vessel transits change from 42/43 to 44/45."
    assert kinds(world, text) == ["changes"]


# ---------------------------------------------------------------- A5 ordering & Fact.keys

def test_threshold_rule_facts_come_before_an_undocumented_column_note(world):
    text = "Under the rebate rule, check 240 kL per week and 260 kL per week for vessel transits."
    found = facts(world, "doc", text)
    assert found[0].topic == "rule"
    assert "240 kL per week" in found[0].sentence and "at most 250 kL per week" in found[0].sentence
    assert found[0].keys and len(found[0].keys) <= 4
    assert all(k in found[0].sentence for k in found[0].keys)


def test_missing_input_question_with_period_puts_catalogue_first(world):
    text = "Can the supplied inputs compute dredging charges for 2047/2048, or is a file missing?"
    assert kinds(world, text)[0] == "catalogue"
    top = facts(world, "catalogue", text)[0]
    assert "No matching file was provided" in top.sentence
    assert "Dredging invoices" in top.keys
    assert "No matching file was provided" not in top.keys


@pytest.mark.parametrize("kind, text", [
    ("values", "State active sluices in 2043/2044."),
    ("changes", "Contrast active sluices between 2041/2042 and 2045/2046."),
    ("ratios", "Compute vessel transits per active sluice in 2047/2048."),
    ("select", "Find the fiscal term with the highest intake volume."),
    ("catalogue", "Were dredging invoices supplied?"),
    ("doc", "Check 240 kL per week under the rebate note."),
])
def test_main_fact_of_every_kind_has_literal_keys_within_limit(world, kind, text):
    found = facts(world, kind, text)
    assert found
    top = found[0]
    assert 1 <= len(top.keys) <= 4
    assert all(key in top.sentence for key in top.keys)
