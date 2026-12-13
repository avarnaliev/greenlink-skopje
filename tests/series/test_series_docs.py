"""Tests of series/docs.py with invented documents: a dictionary, a catalogue of three resources, a guide."""

import pytest

from genai_skopje.series.docs import (
    Catalogue, DictEntry, asks_about_files, catalogue_facts, doc_facts, read_catalogue, read_dictionary, rule_facts,
)

TITLES = ["Widget output (MWh) shipped", "Share lost (%)", "Crate count"]
PAGES = [
    (3, "Column  Widget output\n(MWh)   shipped\nEnergy of widgets shipped in the period. Measured at the depot gate.\n"
        "Share lost (%)\nStored as a fraction; multiply by 100 to get a percent. Share of widgets lost in transit."),
    (4, "Crate count\nNumber of crates packed. Only sites that use less than 40 MWh per week qualify."),
]
CAT = {
    "result": {
        "title": "Widget ledger",
        "notes": "Yearly ledger of widget shipments. Compiled by the depot office.",
        "resources": [
            {"name": "Ledger North", "description": "North depot figures. Updated yearly.", "format": "XLSX",
             "url": "http://example.test/files/ledger-north.xlsx?dl=1"},
            {"name": "Ledger South", "description": "South depot figures.", "format": "XLSX",
             "url": "http://example.test/files/other_name.xlsx"},
            {"name": "Dictionary", "description": "Column descriptions.", "format": "PDF",
             "url": "http://example.test/files/dict.pdf"},
        ],
    }
}
GUIDE = ["Read the ledger by period. A period label such as 2063/2064 spans two years."]
RULE = "Sites use less than 40 MWh per week."


def entries():
    return read_dictionary(PAGES, TITLES, "dict.pdf")


def cat():
    return read_catalogue(CAT, "cat.json")


# --- read_dictionary ----------------------------------------------------------------------------------------------

def test_dictionary_splits_wrapped_titles_and_keeps_order():
    got = entries()
    assert [e.title for e in got] == ["Widget output (MWh) shipped", "Share lost (%)", "Crate count"]
    assert got[0].text == "Energy of widgets shipped in the period. Measured at the depot gate."
    assert got[0].page == 3
    assert got[2].page == 4
    assert got[1].source == "dict.pdf"


def test_dictionary_entry_runs_until_next_title_only():
    got = entries()
    assert got[1].text == "Stored as a fraction; multiply by 100 to get a percent. Share of widgets lost in transit."
    assert got[2].text.startswith("Number of crates packed.")


def test_dictionary_missing_title_and_empty_pages():
    assert read_dictionary([], TITLES, "d") == []
    got = read_dictionary(PAGES, ["Crate count", "No such column"], "d")
    assert [e.title for e in got] == ["Crate count"]


def test_dictionary_longer_title_wins_over_contained_title():
    pages = [(1, "Share lost (%) adjusted\nAdjusted share.\nShare lost (%)\nPlain share.")]
    got = read_dictionary(pages, ["Share lost (%)", "Share lost (%) adjusted"], "d")
    assert [(e.title, e.text) for e in got] == [("Share lost (%) adjusted", "Adjusted share."),
                                                ("Share lost (%)", "Plain share.")]


def test_percent_flag_by_pattern():
    assert entries()[1].percent is True
    assert entries()[0].percent is False
    for text in ("value x 100 gives percent", "value ×100 = percent", "times 100 for a percent",
                 "multiplied by 100 to show %"):
        assert DictEntry("t", text, 1, "s").percent is True
    assert DictEntry("t", "multiply by 100 gives a count", 1, "s").percent is False
    assert DictEntry("t", "a percent of the total", 1, "s").percent is False


# --- read_catalogue -----------------------------------------------------------------------------------------------

def test_read_catalogue_under_result_and_top_level():
    nested = cat()
    flat = read_catalogue(CAT["result"], "k")
    assert nested.title == "Widget ledger"
    assert len(nested.resources) == 3
    assert nested.resources[0] == ("Ledger North", "North depot figures. Updated yearly.", "XLSX",
                                   "http://example.test/files/ledger-north.xlsx?dl=1")
    assert flat.resources == nested.resources
    assert flat.key == "k"


def test_read_catalogue_rejects_non_records():
    assert read_catalogue([], "k") is None
    assert read_catalogue("text", "k") is None
    assert read_catalogue({"title": "x"}, "k") is None
    assert read_catalogue({"notes": "Only notes."}, "k").resources == ()


# --- catalogue_facts ----------------------------------------------------------------------------------------------

def test_catalogue_supplied_by_url_stem_and_by_name():
    facts = catalogue_facts(cat(), ["Ledger-North.XLSX", "ledger south.xlsx"], "anything", 10)
    text = {f.name: f.sentence for f in facts}
    assert "matching file was provided: Ledger-North.XLSX" in text["catalogue resource Ledger North"]
    assert "matching file was provided: ledger south.xlsx" in text["catalogue resource Ledger South"]
    assert "No matching file was provided" in text["catalogue resource Dictionary"]
    values = {f.name: f.value for f in facts}
    assert values["catalogue resource Ledger North"] is True
    assert values["catalogue resource Ledger South"] is True
    assert values["catalogue resource Dictionary"] is False


def test_catalogue_fact_has_format_and_first_sentence_only():
    facts = catalogue_facts(cat(), [], "x", 10)
    north = [f for f in facts if f.name == "catalogue resource Ledger North"][0].sentence
    assert "(XLSX)" in north
    assert "North depot figures." in north
    assert "Updated yearly" not in north


def test_catalogue_notes_first_sentence_as_one_fact():
    facts = catalogue_facts(cat(), [], "x", 10)
    notes = [f for f in facts if f.name == "catalogue notes"]
    assert len(notes) == 1
    assert "Yearly ledger of widget shipments." in notes[0].sentence
    assert "Compiled" not in notes[0].sentence


def test_catalogue_order_overlap_first_and_limit():
    facts = catalogue_facts(cat(), [], "Which column descriptions are there?", 10)
    assert [f.name for f in facts] == ["catalogue resource Dictionary", "catalogue notes",
                                       "catalogue resource Ledger North", "catalogue resource Ledger South"]
    assert len(catalogue_facts(cat(), [], "x", 2)) == 2
    assert catalogue_facts(cat(), [], "x", 0) == []


def test_catalogue_url_stem_must_match_whole_stem():
    one = Catalogue("k", "t", "", (("Sheet", "", "", "http://e.test/a/ledger.xlsx"),))
    assert catalogue_facts(one, ["ledger2.xlsx"], "p", 5)[0].value is False
    assert catalogue_facts(one, ["LEDGER.xls"], "p", 5)[0].value is True


# --- doc_facts ----------------------------------------------------------------------------------------------------

def test_doc_facts_rank_by_shared_words_titles_and_numbers():
    part = "How many widgets were shipped in 2063/2064 and what share was lost?"
    facts = doc_facts(part, part, entries(), cat(), GUIDE, 10, value_words=["Share lost (%)"])
    names = [f.name for f in facts]
    assert names[0] == "dictionary entry of Share lost (%)"
    assert "Share of widgets lost in transit." in facts[0].sentence
    assert "dictionary entry of Widget output (MWh) shipped" in names
    assert all(f.sentence for f in facts)


def test_doc_facts_require_shared_word_and_no_duplicates():
    dup = [DictEntry("A", "Widgets arrive daily. Widgets arrive daily.", 1, "d")]
    facts = doc_facts("widgets", "widgets", dup, None, ["Nothing relevant here at all."], 10)
    assert len(facts) == 1
    assert facts[0].name == "dictionary entry of A"
    assert doc_facts("zebra", "zebra", dup, None, [], 10) == []


def test_doc_facts_plural_base_and_stop_words():
    entry = [DictEntry("A", "Each crate holds items.", 1, "d")]
    assert len(doc_facts("crates", "q", entry, None, [], 5)) == 1
    assert len(doc_facts("item", "q", entry, None, [], 5)) == 1
    assert doc_facts("with that this", "q", entry, None, [], 5) == []
    glass = [DictEntry("A", "The glass is clear.", 1, "d")]
    assert doc_facts("glas", "q", glass, None, [], 5) == []
    assert len(doc_facts("glasses", "q", glass, None, [], 5)) == 1
    assert len(doc_facts("batteries", "q", [DictEntry("A", "One battery.", 1, "d")], None, [], 5)) == 1


def test_doc_facts_numbers_and_value_words_raise_rank():
    ents = [DictEntry("A", "Widget stock rises. Widget stock fell in 2063.", 1, "d"),
            DictEntry("B", "Widget stock listed.", 1, "d")]
    plain = doc_facts("widget stock", "q", ents, None, [], 10)
    assert [f.sentence for f in plain][0].endswith("Widget stock rises.")
    boosted = doc_facts("widget stock 2063", "q", ents, None, [], 10)
    assert "fell in 2063" in boosted[0].sentence
    by_word = doc_facts("widget stock", "q", ents, None, [], 10, value_words=["listed"])
    assert by_word[0].name == "dictionary entry of B"
    assert len(doc_facts("widget stock", "q", ents, None, [], 2)) == 2


def test_doc_facts_sources_named():
    part = "ledger depot period"
    names = {f.name for f in doc_facts(part, part, entries(), cat(), GUIDE, 20)}
    assert "catalogue notes" in names
    assert "catalogue resource Ledger North" in names
    assert "guide" in names
    assert "dictionary entry of Widget output (MWh) shipped" in names


# --- rule_facts ---------------------------------------------------------------------------------------------------

def rule_for(text, part):
    return rule_facts(part, part, None, [], [text], 10)


def test_rule_boundary_less_than():
    part = "A site used 39.9 MWh per week and another 40 MWh per week."
    sentences = [f.sentence for f in rule_facts(part, "q", cat(), entries(), [], 10)]
    assert len(sentences) == 2
    assert "39.9 MWh per week: meets the condition 'less than 40 MWh per week'" in sentences[0]
    assert "40 MWh per week: does not meet the condition 'less than 40 MWh per week'" in sentences[1]
    assert "quoted from the dictionary entry of Crate count" in sentences[1]


def test_rule_boundary_all_comparators():
    part = "Reading 40 MWh."
    cases = [("at most", "meets"), ("at least", "meets"), ("less than", "does not meet"),
             ("more than", "does not meet"), ("exactly", "meets"), ("up to", "meets"),
             ("not more than", "meets"), ("fewer than", "does not meet"),
             ("greater than", "does not meet"), ("below", "does not meet"),
             ("under", "does not meet"), ("above", "does not meet"), ("over", "does not meet")]
    for phrase, verdict in cases:
        facts = rule_for(f"A site qualifies when it uses {phrase} 40 MWh.", part)
        assert len(facts) == 1, phrase
        assert f"40 MWh: {verdict} the condition '{phrase} 40 MWh'" in facts[0].sentence, phrase


def test_rule_either_side_of_boundary():
    text = "A site qualifies when it uses at most 40 MWh."
    assert "40.1 MWh: does not meet" in rule_for(text, "Used 40.1 MWh.")[0].sentence
    assert "39.9 MWh: meets" in rule_for(text, "Used 39.9 MWh.")[0].sentence
    more = "A site qualifies when it uses more than 40 MWh."
    assert "40 MWh: does not meet" in rule_for(more, "Used 40 MWh.")[0].sentence
    assert "40.1 MWh: meets" in rule_for(more, "Used 40.1 MWh.")[0].sentence


def test_rule_number_counts_only_when_it_carries_the_rules_unit_itself():
    assert rule_for(RULE, "A site used 12 crates.") == []
    assert rule_for(RULE, "A site used 12.") == []
    # The part names the unit elsewhere: that no longer makes a bare number a value of the rule's unit.
    assert rule_for(RULE, "In MWh terms, the sites used 12 and 55.") == []
    assert rule_for(RULE, "Measured in MWh per week, a site used 12.") == []


def test_rule_a_number_of_hours_is_not_tested_against_a_rule_in_energy():
    part = "A site ran its pump for 30 hours in a week and used 39 MWh per week."
    facts = rule_for(RULE, part)
    assert [f.sentence.split(":")[0] for f in facts] == ["39 MWh per week"]
    only_hours = rule_for(RULE, "A site ran its pump for 30 hours per week, with the figures in MWh.")
    assert only_hours == []


def test_rule_number_next_to_its_unit_or_in_a_list_with_a_trailing_unit_counts():
    adjacent = rule_for(RULE, "A site used 12 MWh per week.")
    assert [f.sentence.split(":")[0] for f in adjacent] == ["12 MWh per week"]
    glued = rule_for(RULE, "A site used 55MWh per week.")
    assert [f.sentence.split(":")[0] for f in glued] == ["55 MWh per week"]
    listed = rule_for(RULE, "The sites used 12 and 55 MWh.")
    assert [f.sentence.split(":")[0] for f in listed] == ["12 MWh per week", "55 MWh per week"]
    assert "meets" in listed[0].sentence and "does not meet" in listed[1].sentence


def test_rule_per_period_must_agree_and_threshold_in_part_skipped():
    assert rule_for(RULE, "A site used 12 MWh per month.") == []
    assert len(rule_for(RULE, "A site used 12 MWh per week.")) == 1
    skipped = rule_for(RULE, "Sites using less than 40 MWh per week, such as one at 30 MWh per week.")
    assert len(skipped) == 1
    assert skipped[0].sentence.startswith("30 MWh per week: meets")


def test_rule_percent_unit_and_thousands_separator():
    assert "meets" in rule_for("Valid when at most 5% is lost.", "Lost 4%.")[0].sentence
    assert "does not meet" in rule_for("Valid when at most 5% is lost.", "Lost 6%.")[0].sentence
    big = rule_for("Needs more than 1,000 crates.", "We packed 1,000 crates.")
    assert "does not meet the condition 'more than 1,000 crates'" in big[0].sentence


def test_rule_sources_limit_and_no_duplicates():
    facts = rule_facts("Used 10 MWh per week.", "q", cat(), entries(), [RULE, RULE], 10)
    assert len(facts) == 2
    assert "quoted from the dictionary entry of Crate count" in facts[0].sentence
    assert "quoted from the guide" in facts[1].sentence
    assert len(rule_facts("Used 10 MWh per week.", "q", cat(), entries(), [RULE], 1)) == 1
    assert rule_facts("Used 10 MWh per week.", "q", None, [], [], 5) == []
    assert rule_facts("No numbers here.", "q", cat(), entries(), [RULE], 5) == []


def test_rule_exactly_in_part_is_a_value_and_lists_get_each_number():
    part = "Evaluate depot loads of 3 MWh and exactly 40 MWh per week against the limit."
    facts = rule_for(RULE, part)
    assert [f.sentence.split(":")[0] for f in facts] == ["3 MWh per week", "40 MWh per week"]
    assert "3 MWh per week: meets the condition 'less than 40 MWh per week'" in facts[0].sentence
    assert "40 MWh per week: does not meet the condition 'less than 40 MWh per week'" in facts[1].sentence


def test_rule_part_repeating_the_rule_comparator_is_skipped_but_other_values_kept():
    facts = rule_for(RULE, "Sites that use less than 40 MWh per week, say 39 MWh a week.")
    assert len(facts) == 1
    assert facts[0].sentence.startswith("39 MWh per week: meets")


def test_rule_period_qualifiers_are_the_same():
    for qualifier in ("per week", "in a week", "a week", "each week", "every week", "per weeks"):
        facts = rule_for(RULE, f"A site used 40 MWh {qualifier}.")
        assert len(facts) == 1, qualifier
        assert "40 MWh per week: does not meet" in facts[0].sentence, qualifier
    assert rule_for(RULE, "A site used 40 MWh in a month.") == []
    rule_in = "Sites must use at most 40 MWh in a week."
    assert "40 MWh per week: meets" in rule_for(rule_in, "A site used 40 MWh each week.")[0].sentence
    assert "40.5 MWh per week: does not meet" in rule_for(rule_in, "A site used 40.5 MWh every week.")[0].sentence


def test_rule_trailing_unit_applies_to_every_listed_number():
    facts = rule_for(RULE, "Compare 3, 39.9 and 40 MWh with the rule.")
    assert [f.sentence.split(":")[0] for f in facts] == ["3 MWh per week", "39.9 MWh per week", "40 MWh per week"]
    verdicts = [f.value for f in facts]
    assert verdicts == [True, True, False]
    assert rule_for(RULE, "Compare 3 and 40 crates.") == []


# --- catalogue facts for a question about files -------------------------------------------------------------------

def test_a_part_that_asks_about_files_lists_the_resources_without_a_supplied_file_first():
    facts = catalogue_facts(cat(), ["ledger-north.xlsx"], "Which files were provided?", 10)
    names = [f.name for f in facts]
    assert names[:2] == ["catalogue resource Ledger South", "catalogue resource Dictionary"]
    assert all(f.sentence.endswith("No matching file was provided.") for f in facts[:2])
    assert facts[names.index("catalogue resource Ledger North")].value is True
    assert names.index("catalogue resource Ledger North") > 1


def test_without_a_word_about_files_the_order_is_unchanged_by_what_is_supplied():
    facts = catalogue_facts(cat(), ["ledger-north.xlsx"], "Which column descriptions are there?", 10)
    assert [f.name for f in facts][0] == "catalogue resource Dictionary"
    plain = catalogue_facts(cat(), ["dict.pdf"], "x", 10)
    assert [f.name for f in plain] == ["catalogue notes", "catalogue resource Ledger North",
                                       "catalogue resource Ledger South", "catalogue resource Dictionary"]


def test_the_limit_keeps_the_unsupplied_resources_of_a_file_question():
    facts = catalogue_facts(cat(), ["dict.pdf", "ledger-north.xlsx"], "Is the input missing?", 1)
    assert [f.name for f in facts] == ["catalogue resource Ledger South"]
    assert facts[0].keys == ("Ledger South",)


def test_unsupplied_catalogue_keys_require_resource_name_and_fall_back_when_unnamed():
    unnamed = read_catalogue({"resources": [{"name": "", "description": "Missing table", "format": "CSV"}]}, "cat.json")
    facts = catalogue_facts(unnamed, [], "Which input is missing?", 5)
    assert facts[0].keys == ("No matching file was provided",)


@pytest.mark.parametrize("part,expected", [
    ("Was an invoice supplied?", True), ("Which files are provided?", True), ("Is the input file here?", True),
    ("Which inputs are missing?", True), ("Is a schedule available?", True), ("What is the file name?", True),
    ("What is the largest value?", False), ("Compare the two periods.", False), ("", False),
    ("Profile of the sheet", False)])
def test_a_part_about_files_is_recognised_by_general_words(part, expected):
    assert asks_about_files(part) is expected


# --- unit words and where a rule comes from ---------------------------------------------------------------------

def test_a_unit_may_be_a_prefix_word_with_a_unit_word():
    rule = "A site qualifies when it draws less than 40 kilo watts a month."
    facts = rule_for(rule, "A site drew 39 kilo watts per month and another 41 kilo watts per month.")
    assert [f.sentence.split(":")[0] for f in facts] == ["39 kilo watts per month", "41 kilo watts per month"]
    assert [f.value for f in facts] == [True, False]
    assert "less than 40 kilo watts per month" in facts[0].sentence


def test_a_unit_with_hours_after_a_prefix_word_is_one_unit_and_other_words_are_not():
    rule = "Sites qualify when they use at most 40 kilo watt hours each week."
    facts = rule_for(rule, "A site used 40 kilo watt hours a week and ran 12 hours.")
    assert [f.sentence.split(":")[0] for f in facts] == ["40 kilo watt hours per week"]
    assert rule_for(rule, "A site used 40 kilo watts a week.") == []


def test_a_rule_fact_names_where_it_comes_from_in_its_note_and_refs():
    facts = rule_facts("Used 10 MWh per week.", "q", cat(), entries(), [RULE], 10)
    by_note = {f.note: f for f in facts}
    assert set(by_note) == {"dictionary entry of Crate count", "guide"}
    assert by_note["dictionary entry of Crate count"].refs[0].file == "dict.pdf"
    assert by_note["dictionary entry of Crate count"].refs[0].field == ""
    assert (by_note["guide"].refs[0].file, by_note["guide"].refs[0].field) == ("guide", RULE)
    notes = read_catalogue({"notes": "Billed when under 90 kWh each month.", "resources": []}, "cat.json")
    found = rule_facts("A home used 89 kWh.", "q", notes, [], [], 5)
    assert [(f.note, f.refs[0].file) for f in found] == [("catalogue notes", "cat.json")]


def test_the_sentence_limit_is_exact():
    from genai_skopje.series.docs import MAX_SENTENCE, _short
    exact = "x" * MAX_SENTENCE
    assert _short(exact) == exact
    over = "x" * (MAX_SENTENCE + 1)
    assert _short(over) == "x" * (MAX_SENTENCE - 3) + "..." and len(_short(over)) == MAX_SENTENCE


def test_a_sentence_with_a_value_word_but_no_other_shared_word_is_kept():
    guide = ["Figures here run from July to June.", "Nothing to do with it."]
    found = doc_facts("Is 2031/2032 a calendar year", "q", [], None, guide, 5, ["2031/2032"])
    assert [f.sentence for f in found] == []
    guide = ["The label 2031/2032 runs from July to June.", "Nothing to do with it."]
    found = doc_facts("calendar", "q", [], None, guide, 5, ["2031/2032"])
    assert [f.sentence for f in found] == ["From the guide: The label 2031/2032 runs from July to June."]
