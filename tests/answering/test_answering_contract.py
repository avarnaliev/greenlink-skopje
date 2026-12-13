"""The contract with packing (package D2 plan, step 1.1, 16.11.2026): the names and signatures that answering calls,
the label forms, Citations, both shapes of requests, and the positions of request problems as answering logs them;
against the real genai_skopje.packing on an invented source."""

import inspect
import re
from pathlib import Path

from answerfixtures import folder, packed_for, question, run_settings
from genai_skopje import packing
from genai_skopje.answering.output import problem_codes
from genai_skopje.packing import Citations, RequestProblem, SheetRequest, evidence_lines, follow_up, parse_requests
from packing.packingfixtures import store

KEYWORD = inspect.Parameter.KEYWORD_ONLY


def parameters(function: object) -> list[tuple[str, bool]]:
    return [(name, item.kind == KEYWORD) for name, item in inspect.signature(function).parameters.items()]


def test_the_functions_answering_calls_keep_their_signatures() -> None:
    # Protective: the API of package V2 as answering uses it.
    assert parameters(packing.pack) == [("question", False), ("result", False), ("sources", False), ("store", True),
                                        ("settings", True)]
    assert parameters(packing.follow_up) == [("question", False), ("packed", False), ("requests", False),
                                             ("store", True), ("settings", True)]
    assert parameters(packing.parse_requests) == [("data", False), ("settings", False)]
    assert parameters(packing.evidence_lines) == [("cited", False), ("packed", False), ("settings", False)]
    assert parameters(packing.fallback_citations) == [("answer", False), ("packed", False), ("settings", False)]


def test_a_real_pack_has_every_label_form(tmp_path: Path) -> None:
    # Protective: the labels the prompts explain.
    data, sources = folder(tmp_path)
    settings = run_settings()
    q = question(text="How much went to Parks in 2032, and how large is the meadow park?")

    with store(data) as opened:
        packed, _ = packed_for(q, data, sources, opened, settings)

    labels = set(packed.labels)
    assert any(re.fullmatch(r"E[1-9]\d*", label) for label in labels)
    assert any(re.fullmatch(r"E[1-9]\d*:[A-Z]{1,3}", label) for label in labels)
    assert any(re.fullmatch(r"G[1-9]\d*", label) for label in labels)
    assert [alias.alias for alias in packed.aliases] == ["S1", "S2", "S3"]
    assert packed.sources_text.startswith("S1 = notes.txt")


def test_evidence_lines_give_citations_with_the_unknown_apart(tmp_path: Path) -> None:
    # Protective.
    data, sources = folder(tmp_path)
    settings = run_settings()
    with store(data) as opened:
        packed, _ = packed_for(question(), data, sources, opened, settings)
    first = next(label for label in packed.labels if label.startswith("E"))

    found = evidence_lines([(first, "The park covers 12.5 hectares."), ("E99", "x")], packed, settings.packing)

    assert isinstance(found, Citations)
    assert len(found.lines) == 1 and len(found.lines[0].split(" | ")) == 3
    assert found.unknown == ("E99",)


def test_requests_are_read_from_an_object_or_a_bare_list() -> None:
    # Protective.
    items = [{"kind": "sheet", "source": "S3", "sheet": "Spend"}]
    settings = run_settings()

    assert parse_requests({"requests": items}, settings.packing) == parse_requests(items, settings.packing)
    assert parse_requests(items, settings.packing)[0] == (SheetRequest("S3", "Spend", 1),)


def test_the_positions_of_request_problems_reach_the_log() -> None:
    settings = run_settings()
    _, problems = parse_requests([{"kind": "sheet", "source": "S3", "sheet": "Spend"}, {"kind": "row"},
                                  {"kind": "chart"}], settings.packing)

    assert problem_codes(problems) == ["not_yet_at_2", "unknown_kind_at_3"]
    assert problem_codes(parse_requests("x", settings.packing)[1]) == ["malformed_at_0"]


def test_the_problems_of_a_follow_up_round_reach_the_log_with_their_positions(tmp_path: Path) -> None:
    data, sources = folder(tmp_path)
    settings = run_settings()
    q = question()
    with store(data) as opened:
        packed, _ = packed_for(q, data, sources, opened, settings)
        after = follow_up(q, packed, [SheetRequest("S3", "Spend", 1), SheetRequest("S9", "Spend", 2)], store=opened,
                          settings=settings.packing)

    assert RequestProblem(2, "unknown_source") in after.problems
    assert "unknown_source_at_2" in problem_codes(after.problems)
