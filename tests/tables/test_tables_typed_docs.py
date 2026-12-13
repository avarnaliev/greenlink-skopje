import json
from datetime import date

import pytest

from tables.fixtures import build_fixture

from genai_skopje.tables.base import Tables
from genai_skopje.tables.glossary import build_glossary
from genai_skopje.tables.typed_docs import DOC_TYPES, conversion_rules, doc_conversion, docs_only
from genai_skopje.tables.typedbase import PartQuery, TypedContext

README = """Notes on the grid files.
level: stored value divided by 50
shade: normalised, (x-x_min)/(x_max-x_min), x_min=-10, x_max=+30
mode: 1 = idle, 2 = busy
The grid keeps one reading per slot and one summary per day.
"""
META = json.dumps({"columns": [
    {"name": "level", "description": "normalised level", "t_min": 0, "t_max": 60, "units": None},
    {"name": "shade", "description": "shade divided by 40", "units": "degrees Celsius"},
    {"name": "mode", "description": "1: idle, 2: broken"},
]})
DOCS = (("readme.txt", README), ("meta.json", META))
HOURLY = ("day,slot,level,shade,mode\n2025-03-01,0,0.5,0.5,1\n2025-03-01,1,0.2,0.75,2\n"
          "2025-03-02,0,0.1,0.25,1\n2025-03-02,1,1,1,2\n")
DAILY = "day,level,shade,mode\n2025-03-01,0.3,0.4,1\n2025-03-02,0.6,0.7,2\n"


def _ctx(documents=DOCS) -> TypedContext:
    tables = Tables.from_csv_texts({"hourly": HOURLY, "daily": DAILY})
    return TypedContext(tables, documents=tuple(documents))


def _by_doc(rules):
    return {r.document: r for r in rules}


def test_rules_per_document():
    level = _by_doc(conversion_rules(DOCS, "level"))
    assert level["readme.txt"].convert(0.5) == 25 and level["readme.txt"].unit is None
    assert level["meta.json"].convert(0.5) == 30 and level["meta.json"].unit is None
    shade = _by_doc(conversion_rules(DOCS, "shade"))
    assert shade["readme.txt"].convert(0.5) == 10 and shade["readme.txt"].unit is None
    assert shade["meta.json"].convert(0.5) == 20 and shade["meta.json"].unit == "degrees Celsius"
    assert "50" in level["readme.txt"].text and "-10" in shade["readme.txt"].text


def test_rules_none_for_unknown_column_and_empty_documents():
    assert conversion_rules(DOCS, "mode") == []
    assert conversion_rules(DOCS, "nothing") == []
    assert conversion_rules((), "level") == []
    assert conversion_rules((("a.txt", ""), ("b.json", "{}"), ("c.json", "[]")), "level") == []


@pytest.mark.parametrize("text,stored,expected,unit", [
    ("level: divided to 20, degrees Celsius", 0.5, 10, "degrees Celsius"),
    ("level = x / 8 %", 0.5, 4, "%"),
    ("level: multiplied by 4 (metres)", 2, 0.5, "metres"),
    ("level is stored as (x - lo) / (hi - lo)\n  where lo = 2 and hi: 12", 0.5, 7, None),
    ("level: (x-lo)/(hi-lo), lo=−5, hi=5 kelvin", 0.25, -2.5, "kelvin"),
    ("level: divided by 10, unit: tonnes", 3, 30, "tonnes"),
    ("level: divided by 10, and then rounded", 3, 30, None),
])
def test_rule_forms(text, stored, expected, unit):
    rule = conversion_rules((("d.txt", text),), "level")[0]
    assert rule.convert(stored) == pytest.approx(expected) and rule.unit == unit


def test_rule_not_found_cases():
    assert conversion_rules((("d.txt", "level: divided by 0"),), "level") == []
    assert conversion_rules((("d.txt", "level: multiplied by 0"),), "level") == []
    assert conversion_rules((("d.txt", "level: (x-lo)/(hi-lo) with no bounds"),), "level") == []
    assert conversion_rules((("d.txt", "level: (x-lo)/(hi-lo), lo=1"),), "level") == []
    assert conversion_rules((("d.txt", "level: a plain description"),), "level") == []
    assert conversion_rules((("d.txt", "other: divided by 5"),), "level") == []


def test_rule_in_json_forms():
    nested = json.dumps({"fields": {"level": {"x_min": -5, "x_max": 5, "note": "scaled", "unit": "kelvin"}}})
    rule = conversion_rules((("m.json", nested),), "level")[0]
    assert rule.convert(0.75) == 2.5 and rule.unit == "kelvin"
    formula = json.dumps({"notes": ["level = stored x / 4"], "min": 1})
    assert conversion_rules((("m.json", formula),), "level")[0].convert(2) == 8
    plain = json.dumps({"name": "level", "min": 1, "max": 9, "description": "range of the raw readings"})
    assert conversion_rules((("m.json", plain),), "level") == []
    flagged = json.dumps({"name": "level", "min": True, "max": 9, "description": "normalised"})
    assert conversion_rules((("m.json", flagged),), "level") == []
    empty_unit = json.dumps({"name": "level", "description": "divided by 2", "unit": "  "})
    assert conversion_rules((("m.json", empty_unit),), "level")[0].unit is None


def test_doc_conversion_first_row_of_fine_table():
    facts = doc_conversion(_ctx(), PartQuery("q", columns=("level", "shade"), row_position="first"))
    sentences = [f.sentence for f in facts]
    assert [f.value for f in facts[:4]] == [25, 30, 10, 20]
    assert facts[0].sentence.startswith("By readme.txt, level in the first row of table hourly is 25 ")
    assert "20 degrees Celsius" in facts[3].sentence and facts[3].unit == "degrees Celsius"
    assert facts[0].refs[0].file == "hourly" and facts[0].refs[0].row == 1 and facts[0].refs[0].field == "level"
    assert any("difference" in f.name and f.value == 5 for f in facts)
    assert any("difference" in f.name and f.value == 10 for f in facts)
    assert any(s == "No document states a unit for level." for s in sentences)
    assert not any("unit for shade" in s for s in sentences)
    assert any(s == "The stored value of level in the first row of table hourly is 0.50." for s in sentences)


def test_doc_conversion_last_row_and_named_table():
    facts = doc_conversion(_ctx(), PartQuery("q", measures=("shade",), row_position="last"))
    assert [f.value for f in facts[:2]] == [30, 40]
    assert facts[0].refs[0].row == 4
    coarse = doc_conversion(_ctx(), PartQuery("q", columns=("shade",), row_position="last", row_table="daily"))
    assert [f.value for f in coarse[:2]] == [pytest.approx(18), pytest.approx(28)]
    assert coarse[0].refs[0].file == "daily" and coarse[0].refs[0].row == 2


def test_doc_conversion_by_date_rounded_and_full_precision():
    q = PartQuery("q", columns=("level",), dates=(date(2025, 3, 2),), decimals=1)
    facts = doc_conversion(_ctx(), q)
    assert facts[0].value == pytest.approx(30) and facts[1].value == pytest.approx(36)
    assert "in 2025-03-02 of table daily" in facts[0].sentence
    third = PartQuery("q", columns=("shade",), row_position="first", decimals=0)
    assert "is 10 " in doc_conversion(_ctx(), third)[0].sentence
    odd = (("r.txt", "level: divided by 3"),)
    precise = doc_conversion(_ctx(odd), PartQuery("q", columns=("level",), row_position="first", decimals=1))
    assert precise[0].value == pytest.approx(1.5) and "is 1.5 " in precise[0].sentence
    third_q = PartQuery("q", columns=("level",), dates=(date(2025, 3, 1),), decimals=3)
    assert doc_conversion(_ctx(odd), third_q)[0].value == pytest.approx(0.9)


def test_doc_conversion_percent_unit_and_agreeing_documents():
    docs = (("a.txt", "level: divided by 2 %"), ("b.txt", "level = x / 2 %"))
    facts = doc_conversion(_ctx(docs), PartQuery("q", columns=("level",), row_position="first"))
    assert facts[0].sentence.startswith("By a.txt, level in the first row of table hourly is 1% ")
    assert not any("difference" in f.name for f in facts)
    assert not any("No document states a unit" in f.sentence for f in facts)


def test_doc_conversion_no_rule_no_documents_and_missing_things():
    facts = doc_conversion(_ctx(()), PartQuery("q", columns=("level",), row_position="first"))
    assert [f.sentence for f in facts] == [
        "No document states a rule to convert the stored value of level.",
        "The stored value of level in the first row of table hourly is 0.50."]
    assert doc_conversion(_ctx(), PartQuery("q", columns=("level",))) == []
    assert doc_conversion(_ctx(), PartQuery("q", columns=("level",), dates=(date(2030, 1, 1),))) == []
    assert doc_conversion(_ctx(), PartQuery("q", columns=("level",), row_position="first", row_table="nope")) == []
    only_text = doc_conversion(_ctx(), PartQuery("q", columns=("absent",), row_position="first"))
    assert only_text == []
    no_tables = TypedContext(Tables.from_csv_texts({}), documents=DOCS)
    assert doc_conversion(no_tables, PartQuery("q", columns=("level",), row_position="last")) == []
    assert doc_conversion(no_tables, PartQuery("q", columns=("level",), dates=(date(2025, 3, 1),))) == []


def test_doc_conversion_skips_text_cells_and_mixed_case_column():
    tables = Tables.from_csv_texts({"hourly": "day,slot,level\n2025-03-01,0,abc\n2025-03-01,1,0.5\n"})
    ctx = TypedContext(tables, documents=DOCS)
    assert doc_conversion(ctx, PartQuery("q", columns=("level",), row_position="first")) == []
    mixed = doc_conversion(ctx, PartQuery("q", columns=("LEVEL",), row_position="last"))
    assert mixed[0].value == 25


def test_docs_only_descriptions_legends_disagreement_and_columns():
    q = PartQuery("what does mode mean", columns=("mode",))
    sentences = [f.sentence for f in docs_only(_ctx(), q)]
    assert "readme.txt describes mode as: 1 = idle, 2 = busy." in sentences
    assert "meta.json describes mode as: 1: idle, 2: broken." in sentences
    assert "The legend of mode in readme.txt: 1 = idle; 2 = busy." in sentences
    assert "The legend of mode in meta.json: 1 = idle; 2 = broken." in sentences
    clash = [s for s in sentences if "disagree" in s]
    assert clash == ['The documents (readme.txt, meta.json) disagree on the legend of mode: '
                     'for code 2, readme.txt says "busy" and meta.json says "broken".']
    assert "Table hourly has columns: day, slot, level, shade, mode." in sentences
    assert "Table daily has columns: day, level, shade, mode." in sentences
    assert sentences.index("Table hourly has columns: day, slot, level, shade, mode.") > sentences.index(clash[0])


def test_docs_only_codes_only_in_one_document_and_cap():
    docs = (("a.txt", "mode: 1 = on, 2 = off, 3 = hold"), ("b.txt", "mode: 1 = on, 2 = off, 4 = test"))
    sentences = [f.sentence for f in docs_only(_ctx(docs), PartQuery("x", columns=("mode",)))]
    clash = [s for s in sentences if "disagree" in s][0]
    assert "code 3 is only in a.txt (hold)" in clash and "code 4 is only in b.txt (test)" in clash
    same = (("a.txt", "mode: 1 = on, 2 = off"), ("b.txt", "mode: 1 = on, 2 = off"))
    assert not any("disagree" in f.sentence for f in docs_only(_ctx(same), PartQuery("x", columns=("mode",))))
    many_a = "mode: " + ", ".join(f"{i} = a{i}" for i in range(1, 9))
    many_b = "mode: " + ", ".join(f"{i} = b{i}" for i in range(1, 9))
    capped = [f.sentence for f in docs_only(_ctx((("a.txt", many_a), ("b.txt", many_b))),
                                            PartQuery("x", columns=("mode",))) if "disagree" in f.sentence][0]
    assert capped.endswith("and 3 more.")
    one = [f.sentence for f in docs_only(_ctx(docs[:1]), PartQuery("x", columns=("mode",)))]
    assert not any("disagree" in s for s in one)


def test_docs_only_picks_columns_by_description_and_lines():
    q = PartQuery("how is the shade normalised for the grid files")
    facts = docs_only(_ctx(), q)
    sentences = [f.sentence for f in facts]
    assert any(s.startswith("readme.txt describes shade as: normalised") for s in sentences)
    assert not any("describes level" in s for s in sentences)
    lines = [s for s in sentences if " says: " in s]
    assert "readme.txt says: shade: normalised, (x-x_min)/(x_max-x_min), x_min=-10, x_max=+30" in lines
    assert len(lines) <= 3


def test_docs_only_lines_limit_length_and_json_documents():
    long = "grid files notes " + "x" * 300
    docs = (("a.txt", long + "\nunrelated line"), ("b.json", json.dumps({"title": "grid files overview"})))
    facts = docs_only(_ctx(docs), PartQuery("about the grid files notes"))
    lines = [f.value for f in facts if " says: " in f.sentence]
    assert lines[0].startswith("grid files notes") and len(lines[0]) == 200
    assert "title = grid files overview" in lines
    four = tuple((f"d{i}.txt", "grid files notes here") for i in range(5))
    assert len([f for f in docs_only(_ctx(four), PartQuery("grid files notes")) if " says: " in f.sentence]) == 3
    one_word = docs_only(_ctx((("a.txt", "grid only"),)), PartQuery("grid files"))
    assert not any(" says: " in f.sentence for f in one_word)


def test_docs_only_uses_given_glossary_and_caps_column_list():
    ctx = TypedContext(_ctx().tables, documents=DOCS, glossary=build_glossary(DOCS, ["mode"]))
    sentences = [f.sentence for f in docs_only(ctx, PartQuery("x", columns=("shade",)))]
    assert any("describes shade" in s for s in sentences)
    wide = Tables.from_csv_texts({"wide": "day," + ",".join(f"c{i}" for i in range(45)) + "\n2025-03-01," + "1," * 44 + "1\n"})
    listed = [f.sentence for f in docs_only(TypedContext(wide), PartQuery("x")) if "has columns" in f.sentence]
    assert listed[0].endswith("c38, and 6 more.")


def test_nothing_raises_on_empty_input():
    empty = TypedContext(Tables.from_csv_texts({}))
    assert docs_only(empty, PartQuery("")) == []
    assert doc_conversion(empty, PartQuery("")) == []
    blank = _ctx((("a.txt", ""), ("b.json", "{}"), ("c.json", "not json {")))
    assert docs_only(blank, PartQuery("grid files", columns=("mode",)))[-1].sentence.startswith("Table daily")
    assert doc_conversion(blank, PartQuery("q", columns=("level",), row_position="first"))[0].sentence.startswith("No document")


def test_doc_types_registry():
    assert set(DOC_TYPES) == {"doc_conversion", "docs_only"}
    assert DOC_TYPES["doc_conversion"] is doc_conversion and DOC_TYPES["docs_only"] is docs_only


@pytest.mark.parametrize("text,unit", [
    ("level: divided by 8 (max)", None),
    ("level: divided by 8 (approx.), rounded", None),
    ("level: the cap (max) is divided by 8 and then used", None),
    ("level: multiplied by 2 m/s", "m/s"),
    ("level: divided by 3.6 km/h", "km/h"),
    ("level: divided by 10 degrees Fahrenheit", "degrees Fahrenheit"),
    ("level: divided by 10 °C", "°C"),
    ("level: divided by 4 (kilometres)", "kilometres"),
    ("level: divided by 4 square metres.", "square metres"),
    ("level: divided by 4 (scaled value)", None),
])
def test_a_unit_comes_only_from_an_explicit_unit_phrase_after_the_number(text, unit):
    assert conversion_rules((("d.txt", text),), "level")[0].unit == unit


def test_a_parenthesis_word_gives_no_unit_fact_in_the_answer():
    docs = (("d.txt", "level: divided by 5 (max)"),)
    facts = doc_conversion(_ctx(docs), PartQuery("q", columns=("level",), row_position="first"))
    assert facts[0].unit == "" and "(max)" not in facts[0].sentence.split("rule:")[0]
    assert any(f.sentence == "No document states a unit for level." for f in facts)


# ---------------------------------------------------------------- docs_only: what the data does not contain, clean text

PUMPS = "day,depth,state\n2025-04-01,3,1\n2025-04-02,4,2\n"
PUMP_DOCS = (("guide.txt", "Notes on the depth readings.\nstate: 1 = on, 2 = off\n"),)


def _pumps(documents=PUMP_DOCS) -> TypedContext:
    return TypedContext(Tables.from_csv_texts({"wells": PUMPS}), documents=tuple(documents))


def test_docs_only_says_which_terms_of_the_part_no_column_or_document_line_mentions():
    facts = docs_only(_pumps(), PartQuery("Does any document tell the voltage of the depth readings?"))
    missing = [f for f in facts if f.name.startswith("no mention of")]
    assert [f.name for f in missing] == ["no mention of voltage"]
    assert missing[0].sentence == "No column of any table and no document line mentions voltage."
    assert missing[0].value == "not mentioned"
    names = [f.name for f in facts]
    assert names.index("no mention of voltage") < names.index("columns of table wells")


def test_docs_only_missing_terms_are_capped_at_three_and_stem_matches_count_as_mentions():
    text = "Is the voltage, humidity, pressure, salinity or turbidity of the depths and readings in the notes?"
    missing = [f.name for f in docs_only(_pumps(), PartQuery(text)) if f.name.startswith("no mention of")]
    assert missing == ["no mention of voltage", "no mention of humidity", "no mention of pressure"]
    nothing = docs_only(_pumps(), PartQuery("Which depth readings and states are in the notes?"))
    assert not any(f.name.startswith("no mention of") for f in nothing)


def test_docs_only_text_has_no_raw_whitespace_controls():
    meta = json.dumps({"columns": [{"name": "depth", "description": "water depth\r\nbelow the\tsurface,\n measured"}]})
    docs = (("meta.json", meta), ("t.txt", "depth\tof the\twells readings\tare noted"))
    facts = docs_only(_pumps(docs), PartQuery("What are the depth readings of the wells?", columns=("depth",)))
    assert any(f.sentence == "meta.json describes depth as: water depth below the surface, measured." for f in facts)
    assert any(f.sentence == "t.txt says: depth of the wells readings are noted" for f in facts)
    assert not any(c in f.sentence or c in str(f.value) for f in facts for c in "\r\n\t")
    legend_meta = json.dumps({"name": "state", "description": "1: on\r\nline, 2: off\tline"})
    facts = docs_only(_pumps((("l.json", legend_meta),)), PartQuery("x", columns=("state",)))
    assert any(f.sentence == "The legend of state in l.json: 1 = on line; 2 = off line." for f in facts)


# ---------------------------------------------------------------- round 2: docs_only

def test_docs_only_missing_terms_skip_filler_words_and_prefer_the_nouns_the_part_asks_about():
    text = ("Do the notes still say what essential salinity the depth readings needed, "
            "and which turbidity values are supplied?")
    missing = [f.name for f in docs_only(_pumps(), PartQuery(text)) if f.name.startswith("no mention of")]
    assert missing == ["no mention of salinity", "no mention of turbidity"]
    plural = "Is anything stated about the depth readings and the pressures, or the humidity, or a voltage?"
    names = [f.name for f in docs_only(_pumps(), PartQuery(plural)) if f.name.startswith("no mention of")]
    assert names[0] == "no mention of pressures" and "no mention of voltage" in names and len(names) <= 3


def test_docs_only_a_part_without_a_column_uses_the_columns_named_in_the_question_for_every_document():
    docs = (("a.txt", "mode: 1 = idle, 2 = busy\n"),
            ("b.json", json.dumps({"name": "mode", "description": "1: standby, 2: running"})))
    ctx = TypedContext(Tables.from_csv_texts({"t": "day,mode\n2025-01-01,1\n"}), documents=docs)
    alone = docs_only(ctx, PartQuery("What does it mean?"))
    assert not any(f.name.startswith("legend of mode") for f in alone)
    seen = docs_only(ctx, PartQuery("What does it mean?", question_codes=(("mode", "1"),)))
    assert [f.name for f in seen if f.name.startswith("legend of mode")] == ["legend of mode in a.txt",
                                                                             "legend of mode in b.json"]
    named = docs_only(ctx, PartQuery("What does it mean?", question_columns=("mode",)))
    assert any(f.name == "legend of mode in b.json" for f in named)
    own = docs_only(ctx, PartQuery("What does it mean?", columns=("day",), question_columns=("mode",)))
    assert not any(f.name.startswith("legend of mode") for f in own)


GRAIN_DOCS = (("guide.txt", "Notes on the files.\nThe readings are aggregated per day.\nEach record is a daily "
                            "total by date.\nTotals are recorded each day too.\nNothing else here.\n"),)


def test_docs_only_quotes_the_statement_of_granularity_and_says_what_one_row_is():
    facts = docs_only(TypedContext(build_fixture(), documents=GRAIN_DOCS), PartQuery("Can the data answer it?"))
    quoted = [f for f in facts if f.name.startswith("granularity stated in")]
    assert [f.sentence for f in quoted] == ["guide.txt says: The readings are aggregated per day.",
                                            "guide.txt says: Each record is a daily total by date."]
    rows = {f.name: f.sentence for f in facts if f.name.startswith("one row of table")}
    assert rows == {"one row of table daily": "One row of table daily is one stamp_day.",
                    "one row of table hourly": "One row of table hourly is one stamp_day and one slot."}
    plain = docs_only(TypedContext(build_fixture(), documents=(("n.txt", "Nothing of the kind.\n"),)), PartQuery("x"))
    assert not any(f.name.startswith("granularity stated in") for f in plain)


def test_docs_only_absent_rows_use_the_date_of_the_previous_part_and_say_no_document_explains_them():
    docs = (("guide.txt", "Notes on the files.\nThe readings are in hours.\n"),)
    ctx = TypedContext(build_fixture(), documents=docs)
    asked = "Do the absent rows prove that the station was closed?"
    facts = docs_only(ctx, PartQuery(asked, previous_dates=(date(2025, 3, 4),)))
    assert facts[0].sentence == "On 2025-03-04, 2 labels are absent; no document explains absent rows."
    own = docs_only(ctx, PartQuery(asked, dates=(date(2025, 3, 8),), previous_dates=(date(2025, 3, 4),)))
    assert own[0].sentence == "On 2025-03-08, 1 label is absent; no document explains absent rows."
    assert not docs_only(ctx, PartQuery(asked))[0].sentence.startswith("On ")
    full = docs_only(ctx, PartQuery("Which labels are listed?", previous_dates=(date(2025, 3, 4),)))
    assert not any("labels are absent" in f.sentence for f in full)
    full_day = docs_only(ctx, PartQuery(asked, previous_dates=(date(2025, 3, 5),)))
    assert not any("absent; " in f.sentence for f in full_day)
    explained = (("guide.txt", "A row of table hourly is absent when the station is closed.\n"),)
    found = docs_only(TypedContext(build_fixture(), documents=explained),
                      PartQuery(asked, previous_dates=(date(2025, 3, 4),)))
    assert found[0].sentence == ("On 2025-03-04, 2 labels are absent; guide.txt says: A row of table hourly is "
                                 "absent when the station is closed.")


def test_docs_only_states_granularity_only_when_the_part_asks_whether_the_data_can_answer():
    ctx = TypedContext(build_fixture(), documents=GRAIN_DOCS)
    for text in ("Could this be known from the files?", "Is it possible to tell?", "Whether the notes suffice."):
        assert any(f.name.startswith("granularity stated in") for f in docs_only(ctx, PartQuery(text)))
    assert not any(f.name.startswith("granularity stated in") for f in docs_only(ctx, PartQuery("Which labels exist?")))


def test_docs_only_names_the_unmentioned_nouns_first_and_describes_only_the_columns_the_part_names():
    docs = (("guide.txt", "state: 1 = on, 2 = off\ndepth: water depth below the surface\n"),)
    ctx = _pumps(docs)
    facts = docs_only(ctx, PartQuery("Do the notes give the voltage readings, and what is state?"))
    names = [f.name for f in facts]
    assert names[0] == "no mention of voltage"
    assert "state described in guide.txt" in names and "depth described in guide.txt" not in names
    shared = docs_only(ctx, PartQuery("Is the water depth below the surface known?"))
    assert any(f.name == "depth described in guide.txt" for f in shared)
    other = docs_only(ctx, PartQuery("Is the water below the surface known?"))
    assert not any(f.name.startswith("depth described") for f in other)


def test_docs_only_asked_about_absent_rows_gives_the_absent_labels_before_the_unmentioned_nouns():
    ctx = TypedContext(build_fixture(), documents=(("guide.txt", "Notes on the files.\n"),))
    asked = "Is the gap in the closure of the voltage station evidence of a pause?"
    facts = docs_only(ctx, PartQuery(asked, previous_dates=(date(2025, 3, 4),)))
    assert facts[0].sentence == "On 2025-03-04, 2 labels are absent; no document explains absent rows."
    assert facts[1].name.startswith("no mention of")


# ---------------------------------------------------------------- docs_only noise (3.12.2026)

def test_docs_only_describes_only_the_columns_the_part_names_but_gives_legends_of_the_question_columns():
    docs = (("g.txt", "depth: depth below the surface\nstate: 1 = on, 2 = off\n"),)
    ctx = _pumps(docs)
    by_question = docs_only(ctx, PartQuery("What does it mean?", question_columns=("depth", "state")))
    assert not any(f.name.startswith("depth described") for f in by_question)
    assert any(f.name.startswith("legend of state") for f in by_question)
    named = docs_only(ctx, PartQuery("What does it mean?", columns=("depth",)))
    assert any(f.name == "depth described in g.txt" for f in named)
    spoken = docs_only(ctx, PartQuery("What is the state of the pumps?"))
    assert any(f.name == "state described in g.txt" for f in spoken)


def test_docs_only_guard_a_line_needs_two_shared_words_and_every_unmatched_noun_is_named_up_to_three():
    docs = (("g.txt", "Abstract: pumps drain water.\nsummary of tanks\n"),)
    facts = docs_only(_pumps(docs), PartQuery("Which turbidity, salinity, voltage and pressure readings are given?"))
    assert not any(f.name.startswith("line of") for f in facts)
    assert len([f for f in facts if f.name.startswith("no mention of")]) == 3


# --- the order of the facts by the part (1.12.2026) ---

def test_docs_only_gives_the_legend_of_each_document_then_the_disagreement_then_the_descriptions():
    q = PartQuery("what does mode mean in each document", columns=("mode",))
    names = [f.name for f in docs_only(_ctx(), q)]
    assert names[:5] == ["legend of mode in readme.txt", "legend of mode in meta.json",
                         "documents disagree on the legend of mode", "mode described in readme.txt",
                         "mode described in meta.json"]
    assert names.index("mode described in meta.json") < names.index("columns of table hourly")


def test_doc_conversion_puts_the_unit_right_after_the_converted_values_when_the_part_asks_for_it():
    q = PartQuery("What is the level in the first row, and in which unit?", columns=("level",),
                  row_position="first")
    names = [f.name for f in doc_conversion(_ctx(), q)]
    assert names[:3] == ["level in the first row of table hourly, converted by readme.txt",
                         "level in the first row of table hourly, converted by meta.json", "unit of level"]
    plain = [f.name for f in doc_conversion(_ctx(), PartQuery("What is the level in the first row?",
                                                              columns=("level",), row_position="first"))]
    assert plain[2].startswith("difference of level")


def test_doc_conversion_states_the_unit_when_a_document_gives_it_and_the_part_asks():
    q = PartQuery("What is the shade in the first row, and in which units?", columns=("shade",), row_position="first")
    facts = doc_conversion(_ctx(), q)
    assert [f.name for f in facts[:3]][2] == "unit of shade"
    assert facts[2].value == "degrees Celsius" and "degrees Celsius" in facts[2].sentence
