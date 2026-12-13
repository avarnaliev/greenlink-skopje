"""Prompts, closed JSON schemas, and strict parsers for subphases P3, P4, and P5 (package D1-P, 27.11.2026).

Synthetic questions and replies only; verifies exact OutputError codes for every invalid shape.
"""

import json

import pytest

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.output import OutputError
from genai_skopje.answering.prompts import EMPTY, UNDERSTAND_SUBPHASE_PROMPTS, load_prompts
from genai_skopje.answering.subphases_parse import (
    P3Part,
    P3Reading,
    P4Filter,
    P4PartOp,
    P4Reading,
    P5Period,
    P5Reading,
    format_p3_parts,
    format_p5_parts,
    p3_schema,
    p4_schema,
    p5_schema,
    parse_p3,
    parse_p4,
    parse_p5,
)
from genai_skopje.answering.understanding import EXCLUDE, INCLUDE, Compare

LEXICON = load_lexicon()


def _code(fn: object, *args: object, **kwargs: object) -> str:
    with pytest.raises(OutputError) as exc_info:
        fn(*args, **kwargs)  # type: ignore[operator]
    return exc_info.value.code


def test_six_subphase_prompts_load_and_fill_expected_fields() -> None:
    prompts = load_prompts()
    assert UNDERSTAND_SUBPHASE_PROMPTS == (
        "understand_p3_system",
        "understand_p3",
        "understand_p4_system",
        "understand_p4",
        "understand_p5_system",
        "understand_p5",
    )
    assert prompts.fields("understand_p3_system") == set()
    assert prompts.fields("understand_p4_system") == set()
    assert prompts.fields("understand_p5_system") == set()
    assert "Question and Context:" in prompts.fill(
        "understand_p3", question="Q?", literals=EMPTY, attempt="1", attempts="2", previous=EMPTY,
    )
    assert "Ordered answer parts" in prompts.fill(
        "understand_p4", question="Q?", parts="(1) permits", literals=EMPTY, ops="COUNT: count",
        attempt="1", attempts="2", previous=EMPTY,
    )
    p5_sys = prompts.fill("understand_p5_system")
    assert "YYYY-MM-DD" not in p5_sys
    assert "iso_period" not in p5_sys
    assert "two separate bounds" not in p5_sys
    assert '"start": "", "end": "2015"' not in p5_sys
    assert 'Never strip "before", "after"' in p5_sys
    assert "before 2015" in p5_sys and "after 1 May 2021" in p5_sys
    assert "from June to August 2025" in p5_sys and "between 2015 and 2019" in p5_sys
    assert '"start": "2020", "end": "present", "comparator": ">="' in p5_sys
    assert "Candidate date/year columns" in prompts.fill(
        "understand_p5", question="Q?", parts="(1) COUNT", notes=EMPTY, date_columns=EMPTY,
        attempt="1", attempts="2", previous=EMPTY,
    )


def test_closed_schemas_expose_enums_item_bounds_and_forbid_extra_keys() -> None:
    s3 = p3_schema(max_parts=5, max_decimals=6)
    assert s3["additionalProperties"] is False
    assert (s3["properties"]["parts"]["minItems"], s3["properties"]["parts"]["maxItems"]) == (1, 5)
    assert s3["properties"]["parts"]["items"]["additionalProperties"] is False
    assert "yes_no" in s3["properties"]["answer_type"]["enum"]
    dec_branches = s3["properties"]["decimals"]["anyOf"]
    assert {"type": "integer", "minimum": 0, "maximum": 6} in dec_branches

    # 1-part P4 schema forces depends_on maxItems == 0 to prevent self-dependency in GBNF.
    s4_single = p4_schema(LEXICON, part_count=1)
    dep_single = s4_single["properties"]["part_ops"]["items"]["properties"]["depends_on"]
    assert dep_single["maxItems"] == 0
    assert dep_single["items"] == {"type": "integer", "minimum": 1, "maximum": 1}

    s4 = p4_schema(LEXICON, part_count=3)
    assert s4["additionalProperties"] is False
    assert (s4["properties"]["part_ops"]["minItems"], s4["properties"]["part_ops"]["maxItems"]) == (3, 3)
    item4 = s4["properties"]["part_ops"]["items"]
    assert item4["additionalProperties"] is False
    assert item4["properties"]["part_index"] == {"type": "integer", "minimum": 1, "maximum": 3}
    assert item4["properties"]["depends_on"]["maxItems"] == 2
    assert item4["properties"]["depends_on"]["items"] == {"type": "integer", "minimum": 1, "maximum": 3}
    assert item4["properties"]["op"]["enum"] == list(LEXICON.ops)
    assert item4["properties"]["filters"]["items"]["additionalProperties"] is False

    s5 = p5_schema(part_count=3)
    assert s5["additionalProperties"] is False
    item5 = s5["properties"]["periods"]["items"]
    assert item5["additionalProperties"] is False
    assert item5["properties"]["part_index"] == {"type": "integer", "minimum": 1, "maximum": 3}
    assert "kind" not in item5["properties"]
    assert item5["required"] == ["part_index", "column", "start", "end", "polarity", "comparator"]


def test_valid_p3_p4_p5_replies_parse_and_format_cleanly_including_code_fences() -> None:
    raw_p3 = (
        "Result:\n```json\n"
        + json.dumps({
            "parts": [
            {
                "measure": "permits",
                "entity": "permit",
                "source": "permits.csv",
                "table": "permits",
            },
            {"measure": "higher than target", "entity": ""},
        ],
        "answer_type": "yes_no",
        "decimals": 2,
    })
        + "\n```"
    )
    p3 = parse_p3(raw_p3, max_parts=6)
    assert p3 == P3Reading(
        parts=(
            P3Part("permits", "permit", "permits.csv", "permits"),
            P3Part("higher than target", "", "", ""),
        ),
        answer_type="yes_no",
        decimals=2,
    )
    parts_txt = format_p3_parts(p3)
    assert '(1) measure="permits", entity="permit", source="permits.csv", table="permits"' in parts_txt
    assert '(2) measure="higher than target", entity=""' in parts_txt

    # Out-of-order part_ops are sorted into 1..K order; numeric operands and filter values stringify cleanly.
    raw_p4 = json.dumps({
        "part_ops": [
            {
                "part_index": 2,
                "op": "COMPARE",
                "depends_on": [1, 1],
                "old": "2023",
                "new": "2024",
                "compare": {"lhs": "(1)", "op": ">", "rhs": 50},
                "filters": [],
            },
            {
                "part_index": 1,
                "op": "COUNT",
                "depends_on": [],
                "part": 0,
                "whole": "all",
                "filters": [
                    {"column": "district", "value": "Centar", "polarity": "include", "comparator": "="},
                    {"column": "status", "value": "cancelled", "polarity": "exclude", "comparator": "="},
                ],
            },
        ]
    })
    p4 = parse_p4(raw_p4, LEXICON, part_count=2)
    assert p4 == P4Reading((
        P4PartOp(
            1, "COUNT", (), part="0", whole="all",
            filters=(
                P4Filter("district", "Centar", INCLUDE, "="),
                P4Filter("status", "cancelled", EXCLUDE, "="),
            ),
        ),
        P4PartOp(2, "COMPARE", (1,), old="2023", new="2024", compare=Compare("(1)", ">", "50"), filters=()),
    ))
    p5_parts_txt = format_p5_parts(p3, p4)
    assert '(1) COUNT: permits (permit); part="0", whole="all"' in p5_parts_txt
    assert 'district = "Centar"' in p5_parts_txt and 'exclude status = "cancelled"' in p5_parts_txt
    assert '(2) COMPARE: higher than target; depends_on=[1]; old="2023", new="2024", compare=(1) > 50' in p5_parts_txt

    assert parse_p5(json.dumps({"has_period": False, "periods": []}), part_count=2) == P5Reading(False, ())
    raw_p5 = json.dumps({
        "has_period": True,
        "periods": [
            {
                "part_index": 1,
                "column": "issued date",
                "start": "February 2008",
                "end": "February 2008",
                "polarity": "include",
                "comparator": "=",
            },
            {
                "part_index": 1,
                "column": "fiscal span",
                "start": "in the year ending March 2020",
                "end": "in the year ending March 2020",
                "polarity": "exclude",
                "comparator": "between",
            },
        ],
    })
    p5 = parse_p5(raw_p5, part_count=2)
    assert p5 == P5Reading(
        True,
        (
            P5Period(1, "issued date", "February 2008", "February 2008", INCLUDE, "="),
            P5Period(
                1, "fiscal span",
                "in the year ending March 2020", "in the year ending March 2020", EXCLUDE, "between",
            ),
        ),
    )


@pytest.mark.parametrize(("raw", "expected"), [
    ("not json", "not_json"),
    ("```json\n{bad\n```", "not_json"),
    ("[1, 2]", "not_object"),
    (json.dumps({"answer_type": "count"}), "missing_field"),
    (json.dumps({"parts": [{"measure": "m", "entity": "e"}]}), "missing_field"),
    (json.dumps({"parts": [], "answer_type": "count"}), "no_parts"),
    (json.dumps({"parts": "none", "answer_type": "count"}), "no_parts"),
    (json.dumps({"parts": [{"measure": "m", "entity": "e"}] * 3, "answer_type": "count"}), "too_many_parts"),
    (json.dumps({"parts": ["bad"], "answer_type": "count"}), "bad_field"),
    (json.dumps({"parts": [{"measure": "", "entity": "e"}], "answer_type": "count"}), "missing_field"),
    (json.dumps({"parts": [{"measure": "m"}], "answer_type": "count"}), "missing_field"),
    (json.dumps({"parts": [{"measure": True, "entity": "e"}], "answer_type": "count"}), "bad_field"),
    (json.dumps({"parts": [{"measure": "m", "entity": "e", "source": ["a"]}], "answer_type": "count"}), "bad_field"),
    (json.dumps({"parts": [{"measure": "m", "entity": "e"}], "answer_type": "float"}), "bad_answer_type"),
    (json.dumps({"parts": [{"measure": "m", "entity": "e"}], "answer_type": "count", "decimals": True}),
     "bad_decimals"),
    (json.dumps({"parts": [{"measure": "m", "entity": "e"}], "answer_type": "count", "decimals": -1}), "bad_decimals"),
    (json.dumps({"parts": [{"measure": "m", "entity": "e"}], "answer_type": "count", "decimals": 7}), "bad_decimals"),
    (json.dumps({"parts": [{"measure": "m", "entity": "e"}], "answer_type": "count", "decimals": "2"}), "bad_decimals"),
])
def test_p3_rejects_invalid_replies_with_exact_codes(raw: str, expected: str) -> None:
    assert _code(parse_p3, raw, max_parts=2) == expected


def _p4_item(idx: int = 1, **overrides: object) -> dict:
    base = {"part_index": idx, "op": "COUNT", "depends_on": [], "filters": []}
    return base | overrides


@pytest.mark.parametrize(("payload", "count", "expected"), [
    ({}, 1, "missing_field"),
    ({"part_ops": "bad"}, 1, "bad_field"),
    ({"part_ops": [_p4_item(1)]}, 2, "wrong_part_count"),
    ({"part_ops": ["bad"]}, 1, "bad_field"),
    ({"part_ops": [{"op": "COUNT", "depends_on": [], "filters": []}]}, 1, "missing_field"),
    ({"part_ops": [_p4_item(0)]}, 1, "bad_part_index"),
    ({"part_ops": [_p4_item(1), _p4_item(3)]}, 2, "bad_part_index"),
    ({"part_ops": [{"part_index": True, "op": "COUNT", "depends_on": [], "filters": []}]}, 1, "bad_part_index"),
    ({"part_ops": [_p4_item(1), _p4_item(1)]}, 2, "bad_part_index"),
    ({"part_ops": [_p4_item(1, op="MEDIAN")]}, 1, "bad_op"),
    ({"part_ops": [{"part_index": 1, "op": "COUNT", "filters": []}]}, 1, "missing_field"),
    ({"part_ops": [_p4_item(1, depends_on="1")]}, 1, "bad_depends_on"),
    ({"part_ops": [_p4_item(1, depends_on=[1]), _p4_item(2)]}, 2, "bad_depends_on"),
    ({"part_ops": [_p4_item(1, depends_on=[3]), _p4_item(2)]}, 2, "bad_depends_on"),
    ({"part_ops": [_p4_item(1, depends_on=[True]), _p4_item(2)]}, 2, "bad_depends_on"),
    ({"part_ops": [{"part_index": 1, "op": "COUNT", "depends_on": []}]}, 1, "missing_field"),
    ({"part_ops": [_p4_item(1, filters="bad")]}, 1, "bad_field"),
    ({"part_ops": [_p4_item(1, filters=["bad"])]}, 1, "bad_field"),
    ({"part_ops": [_p4_item(1, filters=[{"column": "", "value": "x", "polarity": "include", "comparator": "="}])]},
     1, "missing_field"),
    ({"part_ops": [_p4_item(1, filters=[{"column": "c", "polarity": "include", "comparator": "="}])]},
     1, "missing_field"),
    ({"part_ops": [_p4_item(1, filters=[{"column": "c", "value": False, "polarity": "include", "comparator": "="}])]},
     1, "bad_field"),
    ({"part_ops": [_p4_item(1, filters=[{"column": "c", "value": "x", "comparator": "="}])]}, 1, "missing_field"),
    ({"part_ops": [_p4_item(1, filters=[{"column": "c", "value": "x", "polarity": "both", "comparator": "="}])]},
     1, "bad_polarity"),
    ({"part_ops": [_p4_item(1, filters=[{"column": "c", "value": "x", "polarity": "include"}])]}, 1, "missing_field"),
    ({"part_ops": [_p4_item(1, filters=[{"column": "c", "value": "x", "polarity": "include", "comparator": "~"}])]},
     1, "bad_comparator"),
    ({"part_ops": [_p4_item(1, compare="bad")]}, 1, "bad_field"),
    ({"part_ops": [_p4_item(1, compare={"lhs": "1", "op": "="})]}, 1, "missing_field"),
    ({"part_ops": [_p4_item(1, compare={"lhs": "1", "op": "between", "rhs": "2"})]}, 1, "bad_comparator"),
])
def test_p4_rejects_invalid_replies_with_exact_codes(payload: dict, count: int, expected: str) -> None:
    assert _code(parse_p4, json.dumps(payload), LEXICON, part_count=count) == expected


def _p5_item(**overrides: object) -> dict:
    base = {
        "part_index": 1,
        "column": "year",
        "start": "2024",
        "end": "2024",
        "polarity": "include",
        "comparator": "=",
    }
    return base | overrides


@pytest.mark.parametrize(("payload", "expected"), [
    ({"has_period": False}, "missing_field"),
    ({"periods": []}, "missing_field"),
    ({"has_period": 1, "periods": []}, "bad_field"),
    ({"has_period": False, "periods": "none"}, "bad_field"),
    ({"has_period": False, "periods": [_p5_item()]}, "inconsistent_periods"),
    ({"has_period": True, "periods": []}, "inconsistent_periods"),
    ({"has_period": True, "periods": ["bad"]}, "bad_field"),
    ({"has_period": True, "periods": [{k: v for k, v in _p5_item().items() if k != "part_index"}]}, "missing_field"),
    ({"has_period": True, "periods": [{k: v for k, v in _p5_item().items() if k != "start"}]}, "missing_field"),
    ({"has_period": True, "periods": [_p5_item(part_index=True)]}, "bad_part_index"),
    ({"has_period": True, "periods": [_p5_item(part_index=3)]}, "bad_part_index"),
    ({"has_period": True, "periods": [_p5_item(column="  ")]}, "missing_field"),
    ({"has_period": True, "periods": [_p5_item(start=" ", end="")]}, "bad_period"),
    ({"has_period": True, "periods": [_p5_item(polarity="maybe")]}, "bad_polarity"),
    ({"has_period": True, "periods": [_p5_item(comparator="in")]}, "bad_comparator"),
])
def test_p5_rejects_invalid_replies_with_exact_codes(payload: dict, expected: str) -> None:
    assert _code(parse_p5, json.dumps(payload), part_count=2) == expected
