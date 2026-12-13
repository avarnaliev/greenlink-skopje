"""What the model answers (package D2, 16.11.2026): one JSON object

    {"answer": "...", "citations": [{"label": "E3", "claim": "..."}], "requests": [{"kind": "cells", ...}]}

The schema goes with every call; without a readable source it allows no request. The reader takes the reply without
its thinking (<think>...</think>, also one that never ends) and without a code fence around it. A reply that is not a
JSON object with a non-empty text answer cannot be used (OutputError with a short code); a citation that is not a
label and a claim, both text, is dropped, and keys the schema does not name are ignored. The requests go on as they
are, to packing.parse_requests.

The agent's replies (#680, 20.11.2026) are read the same way into any JSON object (read_json); what they hold is for
the agent to check.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from genai_skopje.packing import RequestProblem

_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```[A-Za-z]*\s*(?P<body>.*?)\s*```", re.DOTALL)


class OutputError(Exception):
    """A reply that cannot be used; `code` says why: not_json, not_object or no_answer."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ModelOutput:
    answer: str
    citations: tuple[tuple[str, str], ...]
    # The requests as the model wrote them, for parse_requests.
    requests_data: object


def output_schema(request_kinds: Sequence[str], *, requests: bool) -> dict:
    request = {"type": "object",
               "properties": {"kind": {"type": "string", "enum": list(request_kinds)}, "source": {"type": "string"},
                              "sheet": {"type": "string"}, "cells": {"type": "array", "items": {"type": "string"}}},
               "required": ["kind", "source", "sheet"]}
    citation = {"type": "object", "properties": {"label": {"type": "string"}, "claim": {"type": "string"}},
                "required": ["label", "claim"]}
    return {"type": "object",
            "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": citation},
                           "requests": ({"type": "array", "items": request} if requests
                                        else {"type": "array", "maxItems": 0})},
            "required": ["answer", "citations", "requests"]}


def read_json(content: str) -> dict:
    """The JSON object of a reply, without its thinking or a code fence around it."""
    text = _THINK.sub("", content).strip()
    fence = _FENCE.fullmatch(text)
    if fence:
        text = fence["body"]
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        raise OutputError("not_json") from None
    if not isinstance(data, dict):
        raise OutputError("not_object")
    return data


def read_output(content: str) -> ModelOutput:
    data = read_json(content)
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise OutputError("no_answer")
    items = data.get("citations")
    citations = tuple((item["label"], item["claim"]) for item in (items if isinstance(items, list) else [])
                      if isinstance(item, dict) and isinstance(item.get("label"), str)
                      and isinstance(item.get("claim"), str))
    return ModelOutput(answer, citations, data.get("requests", []))


def problem_codes(problems: Sequence[RequestProblem]) -> list[str]:
    """The problems of requests as the answer line logs them: the code and the request's position, never content
    ("not_yet_at_2"; 0 is the whole answer)."""
    return [f"{problem.reason}_at_{problem.position}" for problem in problems]
