"""The model's output (package D2 plan, step 1.3, 16.11.2026): the JSON schema sent with each call, and the reader
of a reply into ModelOutput(answer, citations, requests_data)."""

import json

import pytest

from answerfixtures import reply, run_settings
from genai_skopje.answering.output import ModelOutput, OutputError, output_schema, read_output
from genai_skopje.packing import RequestProblem, parse_requests


def test_a_valid_reply_is_read() -> None:
    requests = [{"kind": "cells", "source": "S3", "sheet": "Spend", "cells": ["C2"]}]

    output = read_output(reply("It is 1,300.", [{"label": "E2:C", "claim": "Parks got 1,300."}], requests))

    assert output == ModelOutput("It is 1,300.", (("E2:C", "Parks got 1,300."),), requests)


@pytest.mark.parametrize("content, code", [
    ("The park is large.", "not_json"),
    ('{"answer": "x"', "not_json"),
    ("", "not_json"),
    ('["x"]', "not_object"),
    ('"x"', "not_object"),
    ('{"citations": []}', "no_answer"),
    ('{"answer": 5}', "no_answer"),
    ('{"answer": null}', "no_answer"),
    ('{"answer": " \\n "}', "no_answer"),
])
def test_a_reply_that_cannot_be_used_is_an_error_with_a_code(content: str, code: str) -> None:
    with pytest.raises(OutputError) as raised:
        read_output(content)

    assert raised.value.code == code


@pytest.mark.parametrize("content", [
    '<think>The cell says 1,300.</think>\n{"answer": "It is 1,300."}',
    '```json\n{"answer": "It is 1,300."}\n```',
    '<THINK>\nfirst\n</THINK>```\n{"answer": "It is 1,300."}```',
    '  \n```JSON {"answer": "It is 1,300."} ```\n',
])
def test_thinking_and_code_fences_are_stripped(content: str) -> None:
    assert read_output(content).answer == "It is 1,300."


def test_thinking_that_never_ends_leaves_nothing_to_read() -> None:
    with pytest.raises(OutputError) as raised:
        read_output('<think>{"answer": "half')

    assert raised.value.code == "not_json"


def test_a_bad_citation_is_dropped_and_extra_keys_are_ignored() -> None:
    citations = [{"label": "E1", "claim": "a"}, {"label": 3, "claim": "b"}, "E2", {"label": "E3"},
                 {"claim": "c"}, {"label": "E4", "claim": "d", "page": 2}, {"label": "E5", "claim": None}]

    output = read_output(json.dumps({"answer": "x", "citations": citations, "requests": [], "note": "y"}))

    assert output.citations == (("E1", "a"), ("E4", "d"))


@pytest.mark.parametrize("citations", [None, "E1", {"label": "E1", "claim": "a"}])
def test_citations_that_are_no_list_give_none(citations: object) -> None:
    assert read_output(json.dumps({"answer": "x", "citations": citations})).citations == ()


def test_requests_go_on_as_they_are_and_none_is_an_empty_list() -> None:
    assert read_output('{"answer": "x", "requests": "S1"}').requests_data == "S1"
    assert read_output('{"answer": "x"}').requests_data == []


def test_a_row_request_comes_back_as_not_yet() -> None:
    output = read_output(reply(requests=[{"kind": "row", "source": "S3", "sheet": "Spend", "row": 2}]))

    assert parse_requests(output.requests_data, run_settings().packing) == ((), (RequestProblem(1, "not_yet"),))


def test_the_schema_holds_the_three_keys_and_the_request_kinds() -> None:
    schema = output_schema(("sheet", "cells"), requests=True)

    assert schema["type"] == "object" and schema["required"] == ["answer", "citations", "requests"]
    assert schema["properties"]["answer"] == {"type": "string"}
    citation = schema["properties"]["citations"]["items"]
    assert citation["required"] == ["label", "claim"]
    request = schema["properties"]["requests"]["items"]
    assert request["properties"]["kind"] == {"type": "string", "enum": ["sheet", "cells"]}
    assert request["required"] == ["kind", "source", "sheet"]
    assert request["properties"]["cells"] == {"type": "array", "items": {"type": "string"}}


def test_without_a_readable_source_the_schema_allows_no_request() -> None:
    schema = output_schema(("sheet", "cells"), requests=False)

    assert schema["properties"]["requests"] == {"type": "array", "maxItems": 0}
    assert json.loads(json.dumps(schema)) == schema


# The agent's replies (#680 plan, step 4, 20.11.2026): any JSON object, read as an answer is read.

@pytest.mark.parametrize("content", ['{"pick": ["S1"]}', '<think>first S2</think>{"pick": ["S1"]}',
                                     '```json\n{"pick": ["S1"]}\n```', '<think>never ends {"pick": []}\n'
                                     '{"pick": ["S1"]}'])
def test_the_agent_s_reply_is_any_json_object_without_thinking_or_fence(content: str) -> None:
    from genai_skopje.answering.output import read_json

    expected = {"pick": ["S1"]} if not content.startswith("<think>never") else None
    if expected is None:
        with pytest.raises(OutputError) as raised:
            read_json(content)
        assert raised.value.code == "not_json"
    else:
        assert read_json(content) == expected


@pytest.mark.parametrize("content, code", [("plan", "not_json"), ("[1]", "not_object"), ("", "not_json"),
                                           ("[" * 5000, "not_json")])
def test_an_agent_reply_that_is_no_json_object_is_an_error(content: str, code: str) -> None:
    from genai_skopje.answering.output import read_json

    with pytest.raises(OutputError) as raised:
        read_json(content)
    assert raised.value.code == code
