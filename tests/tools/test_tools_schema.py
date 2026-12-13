"""The JSON schema of the plan, sent to the model server as `format` (#678 plan, 19.11.2026): small, and the same
closed sets and limits as the contract and the settings."""

import json
from dataclasses import replace

from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import ANSWER_FORMATS, LOOKUP_KINDS, OPERATIONS, VALUE_MODES
from genai_skopje.tools.plan import STEP_FIELDS, plan_schema

SETTINGS = load_tool_settings()


def step_schema(schema: dict) -> dict:
    return schema["properties"]["steps"]["items"]


def test_the_schema_is_small() -> None:
    # A 1.7B model decodes under the grammar of this schema: at most 1,500 characters, as the server gets it
    # (decision of 19.11.2026).
    assert len(json.dumps(plan_schema(SETTINGS))) <= 1500


def test_the_schema_names_the_closed_sets_of_the_contract() -> None:
    schema = plan_schema(SETTINGS)
    step = step_schema(schema)

    assert schema["required"] == ["values", "steps", "answer"]
    assert schema["properties"]["values"]["enum"] == list(VALUE_MODES)
    assert step["properties"]["do"]["enum"] == list(LOOKUP_KINDS) + list(OPERATIONS)
    assert step["required"] == ["id", "do"]
    assert list(step["properties"]) == list(STEP_FIELDS)
    assert step["properties"]["unit"]["enum"] == ["m2", "ha", "km2", "m", "km"]
    assert schema["properties"]["answer"]["properties"]["format"]["enum"] == list(ANSWER_FORMATS)
    assert schema["properties"]["answer"]["required"] == ["format", "steps"]
    assert all(part.get("additionalProperties") is False
               for part in (schema, step, schema["properties"]["answer"]))


def test_the_schema_takes_its_limits_from_the_settings() -> None:
    settings = replace(SETTINGS, plan_max_steps=5, plan_max_id_chars=3, plan_max_decimals=2,
                       plan_max_answer_steps=2)
    schema = plan_schema(settings)
    step = step_schema(schema)

    assert (schema["properties"]["steps"]["minItems"], schema["properties"]["steps"]["maxItems"]) == (1, 5)
    assert step["properties"]["id"]["maxLength"] == 3
    assert step["properties"]["args"]["maxItems"] == 5
    assert step["properties"]["note"]["minimum"] == 1
    answer = schema["properties"]["answer"]["properties"]
    assert (answer["steps"]["minItems"], answer["steps"]["maxItems"]) == (1, 2)
    assert (answer["decimals"]["minimum"], answer["decimals"]["maximum"]) == (0, 2)
