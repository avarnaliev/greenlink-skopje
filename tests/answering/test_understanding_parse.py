"""The JSON of analytical roles the model returns in the understanding phase (package D1, 25.11.2026): the parts of
the answer with their operation, measure, entity, source, table and filters, a share's part and whole, a change's old
and new, a yes/no comparison and the parts each depends on; the expected answer type and decimals. A reply that is not
that object is refused with a short code. Invented questions."""

import json

import pytest

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.output import OutputError
from genai_skopje.answering.understanding import (EXCLUDE, INCLUDE, Compare, Filter, Part, Period, Understanding,
                                                  parse_understanding, understanding_schema)

LEXICON = load_lexicon()


def _part(**extra: object) -> dict:
    return {"op": "COUNT", "measure": "permits", "entity": "permit", "filters": []} | extra


def _reply(*parts: dict, **top: object) -> str:
    return json.dumps({"parts": list(parts), "answer_type": "count", "decimals": None} | top)


def _code(raw: str) -> str:
    with pytest.raises(OutputError) as error:
        parse_understanding(raw, LEXICON)
    return error.value.code


def test_a_valid_reply_parses_into_parts_filters_and_dependencies() -> None:
    raw = _reply(
        _part(source="permits.csv", table="Permits 2008",
              filters=[{"column": "district", "value": "Centar", "polarity": "include", "comparator": "="},
                       {"column": "issue date", "period": {"start": "2008-02-01", "end": "2008-02-29"}},
                       {"column": "area", "value": 120, "comparator": ">="},
                       {"column": "status", "value": "damaged", "polarity": "exclude"}]),
        _part(op="SUM", measure="area", entity="permit"),
        {"op": "SHARE", "measure": "permits", "entity": "permit", "part": 1, "whole": "all permits",
         "depends_on": [1, 2]},
        {"op": "CHANGE", "measure": "area", "entity": "park", "old": "2015", "new": "2019"},
        {"op": "COMPARE", "measure": "area", "entity": "park", "compare": {"lhs": "(4)", "op": ">", "rhs": 100}},
        answer_type="percentage", decimals=2)

    found = parse_understanding(raw, LEXICON)

    assert found == Understanding(
        (Part("COUNT", "permits", "permit", "permits.csv", "Permits 2008",
              (Filter("district", "Centar"), Filter("issue date", period=Period("2008-02-01", "2008-02-29")),
               Filter("area", "120", comparator=">="), Filter("status", "damaged", polarity=EXCLUDE))),
         Part("SUM", "area", "permit"),
         Part("SHARE", "permits", "permit", part="1", whole="all permits", depends_on=(1, 2)),
         Part("CHANGE", "area", "park", old="2015", new="2019"),
         Part("COMPARE", "area", "park", compare=Compare("(4)", ">", "100"))),
        "percentage", 2)
    assert found.parts[0].filters[0].polarity == INCLUDE


def test_a_period_written_as_one_text_is_both_its_ends() -> None:
    raw = _reply(_part(filters=[{"column": "issued", "period": "February 2008"}]))

    assert parse_understanding(raw, LEXICON).parts[0].filters[0].period == Period("February 2008", "February 2008")


def test_json_inside_a_code_fence_is_extracted() -> None:
    fenced = f"Here is the reading:\n```json\n{_reply(_part())}\n```\nDone."

    assert parse_understanding(fenced, LEXICON).parts == (Part("COUNT", "permits", "permit"),)


def test_text_that_is_no_json_is_refused() -> None:
    assert _code("The question asks for a count of permits.") == "not_json"
    assert _code("```json\n{\"parts\": [\n```") == "not_json"
    assert _code("[1, 2]") == "not_object"


@pytest.mark.parametrize("raw", [
    json.dumps({"answer_type": "count"}),
    json.dumps({"parts": [_part()]}),
    _reply({"op": "COUNT", "entity": "permit"}),
    _reply({"measure": "permits", "entity": "permit"}),
    _reply({"op": "COUNT", "measure": "permits"}),
    _reply(_part(filters=[{"value": "Centar"}])),
    _reply(_part(filters=[{"column": "district"}])),
    _reply(_part(compare={"lhs": "a", "op": ">"})),
])
def test_a_missing_field_is_refused(raw: str) -> None:
    assert _code(raw) == "missing_field"


def test_a_bad_op_is_refused() -> None:
    assert _code(_reply(_part(op="MEDIAN"))) == "bad_op"
    assert _code(_reply(_part(op="count"))) == "bad_op"


@pytest.mark.parametrize("depends_on", [[3], [0], [1], [-1], ["2"], [True], 2])
def test_depends_on_a_part_that_does_not_exist_is_refused(depends_on: object) -> None:
    assert _code(_reply(_part(depends_on=depends_on), _part())) == "bad_depends_on"


@pytest.mark.parametrize(("raw", "code"), [
    (_reply(), "no_parts"),
    (json.dumps({"parts": "COUNT", "answer_type": "count"}), "no_parts"),
    (_reply(_part(), answer_type="number"), "bad_answer_type"),
    (_reply(_part(), decimals=-1), "bad_decimals"),
    (_reply(_part(), decimals=True), "bad_decimals"),
    (_reply(_part(), decimals="2"), "bad_decimals"),
    (_reply(_part(filters=[{"column": "a", "value": "b", "comparator": "~"}])), "bad_comparator"),
    (_reply(_part(compare={"lhs": "a", "op": "between", "rhs": "b"})), "bad_comparator"),
    (_reply(_part(filters=[{"column": "a", "value": "b", "polarity": "maybe"}])), "bad_polarity"),
    (_reply(_part(filters=[{"column": "a", "period": {"start": "2008"}}])), "missing_field"),
    (_reply(_part(measure=["permits"])), "bad_field"),
    (_reply(_part(filters="district = Centar")), "bad_field"),
    (_reply(_part(filters=["district"])), "bad_field"),
    (_reply("COUNT"), "bad_field"),
    (_reply(_part(compare="a > b")), "bad_field"),
    (_reply(_part(filters=[{"column": "a", "value": True}])), "bad_field"),
])
def test_a_reply_in_the_wrong_shape_is_refused(raw: str, code: str) -> None:
    assert _code(raw) == code


def test_the_schema_names_the_ops_of_the_lexicon_and_the_known_values() -> None:
    schema = understanding_schema(LEXICON)

    part = schema["properties"]["parts"]["items"]
    assert part["properties"]["op"]["enum"] == list(LEXICON.ops)
    assert part["required"] == ["op", "measure", "entity"]
    condition = part["properties"]["filters"]["items"]["properties"]
    assert condition["comparator"]["enum"] == ["=", ">=", "<=", ">", "<", "between"]
    assert condition["polarity"]["enum"] == ["include", "exclude"]
    assert schema["properties"]["answer_type"]["enum"] == ["count", "percentage", "decimal", "date", "yes_no",
                                                           "text", "list"]
    assert schema["required"] == ["parts", "answer_type"]
